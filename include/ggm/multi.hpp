#pragma once
#include "ggm/merge.hpp"
#include <array>

namespace ggm {
// Each pass reads the previous graph. The expansion budget includes the root.
struct MultiMergeStats {
    static constexpr unsigned batch_width = 5, expansion_budget = 16, passes = 2;
    unsigned workers = 0;
    double global_seconds = 0;
    std::array<double, passes> refinement_seconds{};
    double upper_seconds = 0, core_seconds = 0;
};

struct MultiMergeResult {
    Index index;
    MultiMergeStats stats;
};

// CPU PGIM-multi on two or more native M32/base64 shards with matching dimensions.
// Global labels concatenate dense local labels in input order. The returned index
// owns its vectors and upper layers. Set PARLAY_NUM_THREADS before first CPU use.
MultiMergeResult merge_multi(const std::vector<Index> &shards);
} // namespace ggm
