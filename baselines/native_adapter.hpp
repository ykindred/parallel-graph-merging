#pragma once
#include "../src/internal.hpp"
#include "../src/cpu/flat_internal.hpp"
#include "pipnn/memory_api.hpp"
#include <cstring>
#include <algorithm>
#include <numeric>
#include <utility>

namespace formal {
using U = unsigned;
using ggm::Index;
using ggm::IndexBuilder;
using ggm::flat::Rows;

inline void write_record(Index &g, U i, const float *x, const U *edges, U count) {
    if (count > 64)
        throw std::runtime_error("too many native neighbors");
    auto *r = IndexBuilder::mutable_row(g, i);
    r[0] = count;
    if (count)
        std::copy_n(edges, count, r + 1);
    std::memcpy(r + 65, x, size_t(g.dimension()) * 4);
    uint64_t label = i;
    std::memcpy(reinterpret_cast<char *>(r) + g.stride() - 8, &label, 8);
}
Index rnsm_layer(const Index &a, const Index &b, U capacity, U entry);
Rows rnsm_flat(const ggm::flat::Graph &a, const ggm::flat::Graph &b, const std::vector<float> &x,
               U dim, const ggm::flat::Config &cfg);
void pipnn_layer(Index &out, U degree, const PipOptions &options);
} // namespace formal
