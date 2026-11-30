#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <algorithm>
#include <array>
#include <cuda_runtime.h>

#include "blosum62.h"
#include "cli.h"
#include "codon.cuh"
#include "cuda_check.cuh"
#include "fasta.h"
#include "mats.cuh"
#include "scoring.cuh"
#include "warp_align.cuh"

using std::string;
using std::vector;

struct Ranked {
    int score = 0;
    int prot = 0;
};

template <int N> std::array<Ranked, N> top_n(const vector<Hit>& hits) {
    std::array<Ranked, N> top{};
    for (int p = 0; p < (int)hits.size(); p++) {
        for (int x = 0; x < N; x++) {
            if (hits[p].score >= top[x].score) {
                for (int y = N - 1; y > x; y--)
                    top[y] = top[y - 1];
                top[x] = {hits[p].score, p};
                break;
            }
        }
    }
    return top;
}

void routine(int trace, int& i, int& j, const char* str, const char* ref_seq, Alignment& aln) {
    const int di = trace == TRACE_DEL ? 3 : trace == TRACE_INS ? 0 : trace;
    const int dj = trace == TRACE_DEL ? 0 : 1;
    aln.dna += di != 0 ? translate_codon(str + i - 1) : '-';
    aln.prot += dj != 0 ? ref_seq[j - 1] : '-';
    aln.frameshift += trace == TRACE_SHIFT_2 || trace == TRACE_SHIFT_4 ? '*' : ' ';
    i -= di;
    j -= dj;
}

Hit best_cell(const int* sc_mat, size_t N, size_t M) {
    Hit h;
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < M; j++) {
            if (sc_mat[i * M + j] > h.score) {
                h.score = sc_mat[i * M + j];
                h.i = (int)i;
                h.j = (int)j;
            }
        }
    }
    return h;
}

struct Traceback {
    int start_j = 0, end_j = 0;
    Alignment aln;
};

Traceback traceV2_1d_check(const char* input_seq, const char* ref_seq, const HostMats& m) {
    const size_t N = m.N, M = m.M;
    const int* sc_mat = m.sc.get();
    const int* t_sc_mat = m.t_sc.get();
    const Hit best = best_cell(sc_mat, N, M);
    int i = best.i, j = best.j;
    Traceback t;
    t.end_j = j;

    while (sc_mat[i * M + j] != 0) {
        t.start_j = j;
        routine(t_sc_mat[i * M + j], i, j, input_seq, ref_seq, t.aln);
    }

    reverse(t.aln.dna.begin(), t.aln.dna.end());
    reverse(t.aln.prot.begin(), t.aln.prot.end());
    reverse(t.aln.frameshift.begin(), t.aln.frameshift.end());
    return t;
}

Hit better_strand(Hit fwd, Hit rev) {
    if (fwd.score >= rev.score)
        return fwd;
    rev.reverse = true;
    return rev;
}

double run_cpu(string& dna, string& prot, HostMats& m) {
    scoring_init(dna, prot, m);
    const auto start = std::chrono::steady_clock::now();
    scoring_cpu(dna, prot, m);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

Traceback trace_cpu(string& dna, string& prot, double& ms) {
    HostMats m(dna.length(), prot.length() + 1);
    ms = run_cpu(dna, prot, m);
    return traceV2_1d_check(&dna[0], &prot[0], m);
}

vector<Hit> score_all_cpu(const string& dna, const vector<string>& prots, size_t num_prots,
                          int frame, double& elapsed_ms) {
    string fwd = dna, rev = reverse_complement(dna);
    const size_t N = dna.length();
    vector<Hit> hits(num_prots);

    for (size_t p = 0; p < num_prots; p++) {
        string prot = prots[p];
        const size_t M = prot.length() + 1;

        const auto score_strand = [&](string& strand) {
            HostMats m(N, M);
            elapsed_ms += run_cpu(strand, prot, m);
            return best_cell(m.sc.get(), N, M);
        };

        hits[p] = score_strand(fwd);
        if (frame == 6)
            hits[p] = better_strand(hits[p], score_strand(rev));
    }
    return hits;
}

vector<vector<Hit>> score_all_cuda(const vector<string>& dnas, const vector<string>& prots,
                                   size_t num_prots, int frame, double& elapsed_ms) {
    const int strands = frame == 6 ? 2 : 1;
    const vector<Hit> raw = align_all_cuda(dnas, prots, num_prots, strands, elapsed_ms);
    vector<vector<Hit>> hits(dnas.size(), vector<Hit>(num_prots));
    for (size_t d = 0; d < dnas.size(); d++) {
        for (size_t p = 0; p < num_prots; p++) {
            const size_t base = (d * num_prots + p) * strands;
            hits[d][p] = raw[base];
            if (strands == 2)
                hits[d][p] = better_strand(hits[d][p], raw[base + 1]);
        }
    }
    return hits;
}

int main() {
    int device;
    checkCudaErrors(cudaGetDevice(&device));
    checkCudaErrors(cudaSetDevice(device));

    const Options opt = prompt_options();
    double total_r = 0.0;
    const size_t num_prots = std::min<size_t>(opt.prots.size(), 4096);

    // HITS_DUMP=path dumps
    // "read protein score i j reverse"
    // for everything
    // need this to make sure our kernel still generates the same thing
    std::ofstream hits_dump;
    if (const char* path = std::getenv("HITS_DUMP"))
        hits_dump.open(path);

    vector<vector<Hit>> cuda_hits;
    if (opt.mode == 1)
        cuda_hits = score_all_cuda(opt.dnas, opt.prots, num_prots, opt.frame, total_r);

    for (int index_dna = 0; index_dna < opt.dnas.size(); index_dna++) {
        const vector<Hit> hits = opt.mode == 0 ? score_all_cpu(opt.dnas[index_dna], opt.prots,
                                                               num_prots, opt.frame, total_r)
                                               : cuda_hits[index_dna];
        print_runtime(total_r);

        if (hits_dump.is_open())
            for (size_t p = 0; p < hits.size(); p++)
                hits_dump << index_dna << ' ' << p << ' ' << hits[p].score << ' ' << hits[p].i
                          << ' ' << hits[p].j << ' ' << hits[p].reverse << '\n';

        const std::array<Ranked, TOP_N> best = top_n<TOP_N>(hits);
        string fwd = opt.dnas[index_dna], rev = reverse_complement(fwd);

        for (int i = 0; i < TOP_N; i++) {
            if (opt.top == 0 && best[i].score != best[0].score)
                continue;

            string prot = opt.prots[best[i].prot];
            const bool use_reverse = hits[best[i].prot].reverse;
            string& dna = use_reverse ? rev : fwd;

            // use cpu here, the cuda code is so long and we only have to iterate another TOP_N
            // times its honestly worth it saving LOC and keeping code simple to run a couple ms
            // slower
            double elapsed;
            const Traceback t = trace_cpu(dna, prot, elapsed);
            print_hit(opt.prot_ids[best[i].prot], best[i].prot, dna, use_reverse, t.aln,
                      best[i].score, t.start_j, t.end_j, elapsed);
        }
    }

    return 0;
}