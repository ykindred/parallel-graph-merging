#include "../internal.hpp"
#include "ggm/multi.hpp"
#include "hnswlib.h"
#include <parlay/parallel.h>
#include <cblas.h>
#include <algorithm>
#include <cstring>
#include <random>

namespace ggm {
Index IndexBuilder::assemble_multi(const std::vector<Index> &shards, std::vector<unsigned> &owner) {
    Index out;
    out.count_ = owner.size();
    out.dimension_ = shards.front().dimension();
    out.rows_.resize(size_t(out.size()) * out.stride());
    unsigned offset = 0;
    for (size_t shard = 0; shard < shards.size(); ++shard) {
        const auto &input = shards[shard];
        parlay::parallel_for(
            0, input.size(),
            [&](size_t u) {
                const unsigned id = offset + u;
                owner[id] = shard;
                const auto *src = input.row(u);
                auto *dst = mutable_row(out, id);
                std::memcpy(dst, src, input.stride());
                for (unsigned j = 1; j <= src[0]; ++j)
                    dst[j] = offset + src[j];
                std::fill(dst + 1 + src[0], dst + 65, 0u);
                const uint64_t label = id;
                std::memcpy(reinterpret_cast<char *>(dst) + out.stride() - sizeof(label), &label,
                            sizeof(label));
            },
            256);
        offset += input.size();
    }
    return out;
}

void IndexBuilder::build_multi_upper(Index &out) {
    constexpr unsigned block = 32, seed = 20261121;
    std::mt19937 rng(seed);
    std::vector<unsigned> ids;
    for (unsigned lo = 0; lo < out.size(); lo += block)
        ids.push_back(lo + rng() % std::min(block, out.size() - lo));

    hnswlib::L2Space space(out.dimension());
    hnswlib::HierarchicalNSW<float> router(&space, ids.size(), 16, 100, seed);
    for (unsigned i = 0; i < ids.size(); ++i)
        router.addPoint(out.vector(ids[i]), i);

    // The sampled router's base becomes level one above the global bottom graph.
    using UpperRow = std::array<unsigned, 33>;
    size_t bytes = size_t(out.size()) * sizeof(unsigned);
    for (int level : router.element_levels_)
        bytes += size_t(level + 1) * sizeof(UpperRow);
    out.upper_.resize(bytes, 0);
    size_t pos = 0, i = 0;
    for (unsigned u = 0; u < out.size(); ++u) {
        if (i == ids.size() || ids[i] != u) {
            pos += sizeof(unsigned);
            continue;
        }
        const unsigned len = (router.element_levels_[i] + 1) * sizeof(UpperRow);
        std::memcpy(out.upper_.data() + pos, &len, sizeof(len));
        pos += sizeof(len);
        for (int level = 0; level <= router.element_levels_[i]; ++level) {
            auto row = level ? router.get_linklist(i, level) : router.get_linklist0(i);
            UpperRow mapped{};
            mapped[0] = router.getListCount(row);
            if (mapped[0] >= mapped.size())
                throw std::logic_error("upper-layer degree exceeds native capacity");
            for (unsigned j = 1; j <= mapped[0]; ++j)
                mapped[j] = ids[row[j]];
            std::memcpy(out.upper_.data() + pos, mapped.data(), sizeof(mapped));
            pos += sizeof(mapped);
        }
        ++i;
    }
    out.entry_ = ids[router.enterpoint_node_];
    out.level_ = router.maxlevel_ + 1;
    write_header(out);
}

MultiMergeResult merge_multi(const std::vector<Index> &shards) {
    if (shards.size() < 2)
        throw std::invalid_argument("PGIM-multi requires at least two shards");
    uint64_t total = 0;
    for (const auto &shard : shards) {
        if (!shard.size() || shard.dimension() != shards.front().dimension())
            throw std::invalid_argument("need nonempty shards with matching dimensions");
        total += shard.size();
        if (total > INT32_MAX)
            throw std::invalid_argument("32-bit graph capacity exceeded");
    }

    MultiMergeResult result;
    auto &stats = result.stats;
    const double start = now();
    openblas_set_num_threads(1);
    stats.workers = parlay::num_workers();
    {
        std::vector<unsigned> owner(total);
        result.index = IndexBuilder::assemble_multi(shards, owner);
        cpu_multi_global(result.index, owner);
    }
    double last = now();
    stats.global_seconds = last - start;
    for (auto &seconds : stats.refinement_seconds) {
        cpu_multi_refine(result.index);
        const double end = now();
        seconds = end - last;
        last = end;
    }
    IndexBuilder::build_multi_upper(result.index);
    const double end = now();
    stats.upper_seconds = end - last;
    stats.core_seconds = end - start;
    return result;
}
} // namespace ggm
