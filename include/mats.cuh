#ifndef MATS_CUH
#define MATS_CUH

#include <cstddef>
#include <memory>

struct HostMats {
    size_t N, M;
    std::unique_ptr<int[]> sc, ins, del, t_sc, t_ins, t_del;

    HostMats(size_t N, size_t M)
        : N(N), M(M), sc(new int[N * M]), ins(new int[N * M]), del(new int[N * M]),
          t_sc(new int[N * M]), t_ins(new int[N * M]), t_del(new int[N * M]) {}

    size_t size() const {
        return N * M;
    }
};

#endif // MATS_CUH
