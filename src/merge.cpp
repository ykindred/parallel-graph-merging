#include "core_memory.hpp"
#include "diagnostic_snapshot.hpp"
#include "connectivity.hpp"
#include <cmath>
#include <limits>
namespace ggm {
static MergeResult merge_impl(const Index &first, const Index &second, const MergeConfig &c,
                              OutputShards *shards) {
    if (!first.size() || !second.size() || first.dimension() != second.dimension())
        throw std::invalid_argument("need nonempty indexes with matching dimensions");
    if (c.entry!=UINT32_MAX && c.entry>=uint64_t(first.size())+second.size()) throw std::invalid_argument("invalid output entry");
    const bool swapped = second.size() < first.size();
    auto &a = swapped ? second : first;
    auto &b = swapped ? first : second;
    if (uint64_t(a.size()) * c.forward_limit > UINT32_MAX || uint64_t(a.size()) + b.size() > INT32_MAX)
        throw std::invalid_argument("32-bit graph/nomination capacity exceeded");
    if ((c.leaf_size != 64 && c.leaf_size != 128 && c.leaf_size != 256) || c.trees < 1 || c.trees > 32 || c.rounds < 0 ||
        c.rounds > 32 || c.source_neighbors < 0 || c.source_neighbors > 8 ||
        c.target_expansions < 0 || c.target_expansions > 2 || c.threads < 1 || c.threads > 1024)
        throw std::invalid_argument("invalid merge configuration");
    if (!valid(c.nomination) || !valid(c.source_sharing)) throw std::invalid_argument("invalid nomination or source selection");
    if (!c.forward_limit || c.forward_limit>c.receiver_capacity || c.receiver_capacity>64 ||
        c.history_limit<8 || c.history_limit>64)
        throw std::invalid_argument("invalid forward, receiver or history capacity");
#ifndef GGM_CPU_BACKEND
    if (c.forward_limit>32 || c.history_limit!=40 || c.receiver_capacity!=64 ||
        c.seed_method!=SeedMethod::projection || !c.seed_fallback || c.nomination==Nomination::none ||
        c.leaf_size==64)
        throw std::invalid_argument("the requested formal ablation is CPU-only");
#endif
    if (c.pruning.forward != ForwardPruning::geometric &&
        c.pruning.forward != ForwardPruning::relaxed)
        throw std::invalid_argument("invalid forward pruning rule");
    if (c.pruning.receiver != Receiver::automatic && c.pruning.receiver != Receiver::dense &&
        c.pruning.receiver != Receiver::sparse)
        throw std::invalid_argument("invalid receiver selection");
    if (!std::isfinite(c.pruning.relaxed_squared_factor) || c.pruning.relaxed_squared_factor < 1)
        throw std::invalid_argument("invalid forward pruning factor");
    ggm_measure::CoreMemory memory;
    auto start = now();
    MergeResult r;
    auto &st = r.stats;
    st.active_shard = swapped ? 1 : 0;
    if (c.audit_topology) {
        auto reach=[](const Index &g) {
            return inspect_stages(g.size(),g.entry(),[&](unsigned u,auto see){
                auto r=g.row(u); for (unsigned j=1;j<=r[0];++j) see(r[j]);
            }).first;
        };
        st.input_reach_first=reach(first); st.input_reach_second=reach(second);
    }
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
    GGM_SNAPSHOT("reverse",first.size()+second.size(),[&](unsigned u,auto emit) {
        auto row=shards?(u<first.size()?shards->first.row(u):shards->second.row(u-first.size())):r.index.row(u);
        for(unsigned j=1;j<=row[0];++j)emit(row[j]);
    });
    GGM_SET(Connectivity);
    if (c.entry!=UINT32_MAX) IndexBuilder::set_entry(r.index,c.entry);
    if (c.ensure_reachable)
        connect_native(r.index,shards,st,c.threads,c.audit_topology?&st.before_zero:nullptr,
                       c.receiver_capacity);
    GGM_STOP();
    st.output_edges+=st.repair_edges-st.replaced_edges;
    st.stage3_seconds+=st.connectivity_seconds;
    st.core_seconds = now() - start;
    memory.finish();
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
