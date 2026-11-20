#include "internal.hpp"
#include <cmath>
#include <limits>
namespace ggm {
static MergeResult merge_impl(const Index &first, const Index &second, const MergeConfig &c,
                              OutputShards *shards) {
    if (!first.size() || !second.size() || first.dimension() != second.dimension())
        throw std::invalid_argument("need nonempty indexes with matching dimensions");
    const bool swapped = second.size() < first.size();
    auto &a = swapped ? second : first;
    auto &b = swapped ? first : second;
    if (uint64_t(a.size()) * 32 > UINT32_MAX || uint64_t(a.size()) + b.size() > INT32_MAX)
        throw std::invalid_argument("32-bit graph/nomination capacity exceeded");
    if ((c.leaf_size != 128 && c.leaf_size != 256) || c.trees < 1 || c.trees > 32 || c.rounds < 0 ||
        c.rounds > 32 || c.source_neighbors < 0 || c.source_neighbors > 8 ||
        c.target_expansions < 0 || c.target_expansions > 2 || c.threads < 1 || c.threads > 1024)
        throw std::invalid_argument("invalid merge configuration");
    if (c.pruning.forward != ForwardPruning::geometric &&
        c.pruning.forward != ForwardPruning::relaxed)
        throw std::invalid_argument("invalid forward pruning rule");
    if (c.pruning.receiver != Receiver::automatic && c.pruning.receiver != Receiver::dense &&
        c.pruning.receiver != Receiver::sparse)
        throw std::invalid_argument("invalid receiver selection");
    if (!std::isfinite(c.pruning.relaxed_squared_factor) || c.pruning.relaxed_squared_factor < 1)
        throw std::invalid_argument("invalid forward pruning factor");
    auto start = now();
    MergeResult r;
    auto &st = r.stats;
    st.active_shard = swapped ? 1 : 0;
#ifdef GGM_CPU_BACKEND
    cpu_merge(first, second, swapped, c, r, shards);
#else
    r.index = IndexBuilder::initialize(first, second, st.output_edges);
    st.initialize_seconds = now() - start;
    SelectedRows rows = gpu_select(a, b, c, st);
    auto t = now();
    IndexBuilder::apply(r.index, rows, a.size(), swapped, c.threads, st.output_edges);
    st.materialize_seconds = now() - t;
    st.stage3_seconds += st.materialize_seconds;
#endif
    st.core_seconds = now() - start;
#ifdef GGM_CPU_BACKEND
    st.algorithm_seconds = st.stage1_seconds + st.stage2_seconds + st.stage3_seconds - st.cleanup_seconds - st.materialize_seconds;
#endif
    return r;
}
MergeResult merge(const Index &first, const Index &second, const MergeConfig &c) {
    return merge_impl(first,second,c,nullptr);
}
#ifdef GGM_CPU_BACKEND
BuildStats merge_owned_to(Index first, Index second, const MergeConfig &c, const std::filesystem::path *path,
                          double &write_seconds) {
    OutputShards shards{first,second};
    auto result=merge_impl(first,second,c,&shards);
    double start=now();
    if (path) IndexBuilder::save_shards(result.index,first,second,*path);
    write_seconds=now()-start;
    return result.stats;
}
#endif
} // namespace ggm
