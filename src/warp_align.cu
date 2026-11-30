#include "warp_align.cuh"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <numeric>

#include <cuda_runtime.h>

#include "blosum62.h"
#include "codon.cuh"
#include "cuda_check.cuh"
#include "gputimer.h"
#include "scoring.cuh"

namespace {

constexpr int R = 5;
constexpr int BLOCK = 128;
constexpr int AA = 24;
constexpr unsigned FULL = 0xffffffffu;

struct Tasks {
    const std::int8_t* blosum;
    const std::int8_t* codons;
    const int* codon_off;
    const int* n;
    const std::int8_t* prots;
    const int* off;
    const int* len;
    Hit* out;
    int* next;
    int num_tasks;
    int strands;
    int reads;
};

__device__ __forceinline__ bool better(int s, int i, int j, const Hit& b) {
    // kinda cursed
    // we need this because in the old best_cell(), tiebreaking was just
    // whichever cell came first in the traversal
    //
    // well that was done in row-major order, but
    // in this kernel where we compute cells in a parallel
    // row fashion, it's not guaranteed
    // that the traversal is the same
    // so we need to compare not just the score, but also the indices
    // so that we can match the old code
    return s > b.score || (s == b.score && (i < b.i || (i == b.i && j < b.j)));
}

__global__ void __launch_bounds__(BLOCK) align_kernel(const Tasks t) {
    __shared__ std::int8_t sb[AA * AA];
    for (int k = threadIdx.x; k < AA * AA; k += blockDim.x)
        sb[k] = t.blosum[k];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int i0 = lane * R;

    for (;;) {
        int task = 0;
        if (lane == 0)
            task = atomicAdd(t.next, 1);
        task = __shfl_sync(FULL, task, 0);
        if (task >= t.num_tasks)
            break;

        const int strand = task % t.strands;
        const int read = task / t.strands % t.reads;
        const int slot = task / t.strands / t.reads;
        const std::int8_t* codon = t.codons + t.codon_off[read * t.strands + strand];
        const int N = t.n[read];
        const std::int8_t* prot = t.prots + t.off[slot];
        const int M = t.len[slot] + 1;

        Hit best;
        int aa[R], ins[R];
        int col_prev[4 + R], col_cur[4 + R], dcol[3 + R];
        for (int r = 0; r < R; ++r) {
            aa[r] = i0 + r < N ? codon[i0 + r] : 0;
            ins[r] = infn;
        }
        for (int k = 0; k < 4 + R; ++k)
            col_prev[k] = col_cur[k] = 0;
        for (int k = 0; k < 3 + R; ++k)
            dcol[k] = infn;

        for (int step = 0; step < M - 1 + 31; ++step) {
            const int j = step - lane + 1;

            for (int k = 0; k < 4; ++k)
                col_cur[k] = __shfl_up_sync(FULL, col_cur[R + k], 1);
            for (int k = 0; k < 3; ++k)
                dcol[k] = __shfl_up_sync(FULL, dcol[R + k], 1);

            if (lane == 0) {
                for (int k = 0; k < 4; ++k)
                    col_cur[k] = infn;
                for (int k = 0; k < 3; ++k)
                    dcol[k] = infn;
            }

            if (1 <= j && j < M) {
                const int p = prot[j - 1];
                for (int r = 0; r < R; ++r) {
                    const int i = i0 + r;
                    const int s = sb[aa[r] * AA + p];
                    int sc;
                    if (i >= N - 1) {
                        ins[r] = infn;
                        dcol[3 + r] = infn;
                        sc = 0;
                    } else {
                        ins[r] = max(ins[r] - gep, col_prev[4 + r] - gop - gep);
                        if (r < 4 && i < 4) {
                            int v = 0;
                            if (r == 1)
                                v = max(max(ins[r], -gop - gep), col_prev[4 + r - 1] + s);
                            else if (r >= 2)
                                v = max(ins[r], col_prev[4 + r - 2] + s - shift);
                            dcol[3 + r] = r == 1 ? -gop - gep : infn;
                            sc = max(v, 0);
                        } else {
                            dcol[3 + r] =
                                max(dcol[3 + r - 3] - gep, col_cur[4 + r - 3] - gop - gep);
                            int v = max(ins[r], dcol[3 + r]);
                            v = max(v, col_prev[4 + r - 3] + s);
                            v = max(v, col_prev[4 + r - 2] + s - shift);
                            v = max(v, col_prev[4 + r - 4] + s - shift);
                            sc = max(v, 0);
                        }
                    }
                    col_cur[4 + r] = sc;
                    if (better(sc, i, j, best))
                        best = {sc, i, j};
                }

                for (int k = 0; k < 4 + R; ++k)
                    col_prev[k] = col_cur[k];
            }
        }

        for (int off = 16; off > 0; off >>= 1) {
            const int s = __shfl_xor_sync(FULL, best.score, off);
            const int i = __shfl_xor_sync(FULL, best.i, off);
            const int j = __shfl_xor_sync(FULL, best.j, off);
            if (better(s, i, j, best))
                best = {s, i, j};
        }
        if (lane == 0)
            t.out[task] = best;
    }
}

std::int8_t aa_index(char c) {
    return static_cast<std::int8_t>(place(c));
}

std::vector<std::int8_t> encode_codons(const std::string& dna) {
    const std::vector<char> aa = translate_each_position(dna.data(), dna.size());
    std::vector<std::int8_t> idx(aa.size());
    std::transform(aa.begin(), aa.end(), idx.begin(), aa_index);
    return idx;
}

template <typename T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    checkCudaErrors(cudaMalloc(&d, std::max<size_t>(v.size(), 1) * sizeof(T)));
    if (!v.empty())
        checkCudaErrors(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

} // namespace

std::vector<Hit> align_all_cuda(const std::vector<std::string>& dnas,
                                const std::vector<std::string>& prots, size_t num_prots,
                                int strands, double& elapsed_ms) {
    const int reads = static_cast<int>(dnas.size());
    const int num_tasks = static_cast<int>(num_prots) * reads * strands;
    std::vector<Hit> hits(num_tasks);
    if (num_tasks == 0)
        return hits;

    std::vector<int> order(num_prots);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return prots[a].size() > prots[b].size(); });

    std::vector<int> off(num_prots), len(num_prots);
    std::vector<std::int8_t> seq;
    for (size_t k = 0; k < num_prots; k++) {
        const std::string& p = prots[order[k]];
        off[k] = static_cast<int>(seq.size());
        len[k] = static_cast<int>(p.size());
        std::transform(p.begin(), p.end(), std::back_inserter(seq), aa_index);
    }

    std::vector<std::int8_t> codons;
    std::vector<int> codon_off, n;
    for (const std::string& dna : dnas) {
        n.push_back(static_cast<int>(dna.size()));
        for (int s = 0; s < strands; s++) {
            codon_off.push_back(static_cast<int>(codons.size()));
            const std::vector<std::int8_t> c = encode_codons(s ? reverse_complement(dna) : dna);
            codons.insert(codons.end(), c.begin(), c.end());
        }
    }

    std::vector<std::int8_t> blosum(AA * AA);
    for (int a = 0; a < AA; a++)
        for (int b = 0; b < AA; b++)
            blosum[a * AA + b] = static_cast<std::int8_t>(blosum62mat[a][b]);

    int device = 0, sms = 0, per_sm = 0;
    checkCudaErrors(cudaGetDevice(&device));
    checkCudaErrors(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    checkCudaErrors(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, align_kernel, BLOCK, 0));
    const int warps_per_block = BLOCK / 32;
    const int blocks =
        std::max(1, std::min(sms * per_sm, (num_tasks + warps_per_block - 1) / warps_per_block));

    Tasks t{};
    t.blosum = upload(blosum);
    t.codons = upload(codons);
    t.codon_off = upload(codon_off);
    t.n = upload(n);
    t.prots = upload(seq);
    t.off = upload(off);
    t.len = upload(len);
    t.num_tasks = num_tasks;
    t.strands = strands;
    t.reads = reads;
    checkCudaErrors(cudaMalloc(&t.out, num_tasks * sizeof(Hit)));
    checkCudaErrors(cudaMalloc(&t.next, sizeof(int)));
    checkCudaErrors(cudaMemset(t.next, 0, sizeof(int)));

    GpuTimer timer;
    timer.Start();
    align_kernel<<<blocks, BLOCK>>>(t);
    timer.Stop();
    checkCudaErrors(cudaGetLastError());
    elapsed_ms += timer.Elapsed();

    std::vector<Hit> sorted(num_tasks);
    checkCudaErrors(
        cudaMemcpy(sorted.data(), t.out, num_tasks * sizeof(Hit), cudaMemcpyDeviceToHost));
    for (int task = 0; task < num_tasks; task++) {
        const int s = task % strands, r = task / strands % reads, k = task / strands / reads;
        hits[(r * num_prots + order[k]) * strands + s] = sorted[task];
    }

    checkCudaErrors(cudaFree(const_cast<std::int8_t*>(t.blosum)));
    checkCudaErrors(cudaFree(const_cast<std::int8_t*>(t.codons)));
    checkCudaErrors(cudaFree(const_cast<int*>(t.codon_off)));
    checkCudaErrors(cudaFree(const_cast<int*>(t.n)));
    checkCudaErrors(cudaFree(const_cast<std::int8_t*>(t.prots)));
    checkCudaErrors(cudaFree(const_cast<int*>(t.off)));
    checkCudaErrors(cudaFree(const_cast<int*>(t.len)));
    checkCudaErrors(cudaFree(t.out));
    checkCudaErrors(cudaFree(t.next));
    return hits;
}
