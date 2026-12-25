// Discover on the two original shards. Integrate into the cumulative graph.
void cpu_mos_edge(Index &graph, const Index &source, const Index &target, unsigned source_offset,
                  unsigned target_offset, const MergeConfig &cfg) {
    Context local(source, target, nullptr, nullptr);
    Context global(graph);
    TailHistory hist(local);
    BuildStats stats;
    initialize(local, cfg, hist, stats);
    prepare_sharing(local, cfg, false);
    propagate(local, cfg, hist, stats);
    std::vector<ForwardRow> forward(source.size());
    std::vector<size_t> offsets(source.size() + 1, 0);
    parlay::parallel_for(
        0, source.size(),
        [&](size_t i) {
            Entry candidates[MergeConfig::history];
            const U width = hist.width(i);
            hist.transfer<false>(i, candidates, width);
            for (U j = 0; j < width; ++j)
                candidates[j].id += target_offset;
            multi_forward(global, source_offset + i, candidates, width, 1.f, true, forward[i]);
            offsets[i + 1] = forward[i][0];
        },
        128);
    hist.release();
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    std::vector<Q> votes(offsets.back());
    parlay::parallel_for(
        0, source.size(),
        [&](size_t i) {
            const auto &row = forward[i];
            const U u = source_offset + i;
            std::copy_n(row.begin(), row[0] + 1, IndexBuilder::mutable_row(graph, u));
            for (U j = 1; j <= row[0]; ++j)
                votes[offsets[i] + j - 1] = (Q(row[j]) << 32) | u;
        },
        256);
    if (votes.empty())
        return;
    hwy::VQSort(votes.data(), votes.size(), hwy::SortAscending());
    std::vector<size_t> starts{0};
    for (size_t i = 1; i < votes.size(); ++i)
        if ((votes[i] >> 32) != (votes[i - 1] >> 32))
            starts.push_back(i);
    starts.push_back(votes.size());
    parlay::parallel_for(
        0, starts.size() - 1,
        [&](size_t group) {
            const U u = votes[starts[group]] >> 32;
            U *row = IndexBuilder::mutable_row(graph, u);
            const U degree = row[0];
            thread_local std::vector<Entry> candidates;
            candidates.clear();
            for (U j = 1; j <= degree; ++j)
                candidates.push_back({0, row[j]});
            for (size_t j = starts[group]; j < starts[group + 1]; ++j) {
                const U v = static_cast<U>(votes[j]);
                if (std::find(row + 1, row + degree + 1, v) == row + degree + 1)
                    candidates.push_back({0, v});
            }
            if (candidates.size() <= MergeConfig::final_capacity) {
                for (U j = degree; j < candidates.size(); ++j)
                    row[j + 1] = candidates[j].id;
                row[0] = candidates.size();
            } else {
                for (auto &e : candidates)
                    e.d = global.dist(u, e.id);
                std::sort(candidates.begin(), candidates.end(), geometry_less);
                Entry kept[MergeConfig::final_capacity];
                Q work = 0;
                const int n =
                    prune_sorted(global, candidates.data(), candidates.size(), kept, 64, 1.f, work);
                emit(kept, n, row);
            }
            std::fill(row + row[0] + 1, row + 65, 0u);
        },
        64);
}
