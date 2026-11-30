#ifndef WARP_ALIGN_CUH
#define WARP_ALIGN_CUH

#include <cstddef>
#include <string>
#include <vector>

struct Hit {
    int score = 0;
    int i = 0, j = 0;
    bool reverse = false;
};

std::vector<Hit> align_all_cuda(const std::vector<std::string>& dnas,
                                const std::vector<std::string>& prots, size_t num_prots,
                                int strands, double& elapsed_ms);

#endif // WARP_ALIGN_CUH
