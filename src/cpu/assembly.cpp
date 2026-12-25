#include "../internal.hpp"
#include <parlay/parallel.h>
#include <cblas.h>
#include <algorithm>
#include <cstring>
#include <cmath>

namespace ggm {
Index IndexBuilder::assemble_multi(const std::vector<Index> &shards, std::vector<unsigned> &owner,
                                   std::vector<Index> *consumed) {
    Index out;
    out.count_ = owner.size();
    out.dimension_ = shards.front().dimension();
    const size_t bytes = size_t(out.size()) * out.stride();
    if (consumed)
        out.rows_.reserve(bytes);
    else
        out.rows_.resize(bytes);
    unsigned offset = 0;
    for (size_t shard = 0; shard < shards.size(); ++shard) {
        const auto &input = shards[shard];
        // Only touch pages for the current range while this input shard is live.
        if (consumed)
            out.rows_.resize((size_t(offset) + input.size()) * out.stride());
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
        if (consumed)
            (*consumed)[shard] = Index{};
    }
    return out;
}

void IndexBuilder::finish_multi_layer0(Index &out, unsigned entry) {
    out.entry_ = entry;
    out.level_ = 0;
    out.upper_.assign(size_t(out.size()) * sizeof(unsigned), 0);
    write_header(out);
}

} // namespace ggm
