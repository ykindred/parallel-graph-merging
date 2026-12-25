// Built only in the diagnostic executables. No file access in production binaries.
void memory_mark(const char *name) {
    const char *path = std::getenv("GGM_AUDIT_PROFILE");
    if (!path)
        return;
    std::ifstream in("/proc/self/status");
    std::ofstream out(path, std::ios::app);
    unsigned long rss = 0, high = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("VmRSS:", 0) == 0)
            rss = std::stoul(line.substr(6));
        if (line.rfind("VmHWM:", 0) == 0)
            high = std::stoul(line.substr(6));
    }
    double stamp = now();
#ifdef GGM_RELEASE_COUNTERS
    timespec mono{};
    clock_gettime(CLOCK_MONOTONIC, &mono);
    stamp = mono.tv_sec + mono.tv_nsec * 1e-9;
#endif
    out << "M\t" << name << '\t' << std::setprecision(14) << stamp << '\t' << rss << '\t' << high;
#ifdef GGM_RELEASE_COUNTERS
    release_counts::mark(out);
#endif
    out << '\n';
}

// Optional separate replay only. Choose deterministic, evenly spaced physical IDs.
// Retain just their real pre-pruning groups and compare to a full scan AFTER finalization.
struct Sample {
    Id u = missing;
    std::vector<Id> seed, returned, all;
};
std::vector<Sample> samples;
void start_sample(Id n) {
    if (!std::getenv("GGM_COVERAGE"))
        return;
    samples.resize(std::min(1024u, n));
    for (size_t j = 0; j < samples.size(); ++j)
        samples[j].u = (uint64_t(2 * j + 1) * n) / (2 * samples.size());
}
void capture(Id u, Id n, const Table &seeds, const Table &hist, const std::vector<Hit> &hits) {
    if (samples.empty())
        return;
    auto &s = samples[size_t(u) * samples.size() / n];
    if (s.u != u)
        return;
    s.seed.assign(seeds.row(u), seeds.row(u) + seeds.size[u]);
    s.returned.assign(hist.row(u), hist.row(u) + hist.size[u]);
    for (const auto &h : hits)
        s.all.push_back(h.id);
}
void finish_sample(const Graph &g) {
    if (samples.empty())
        return;
    const Id k = std::min(10u, g.size() - 1);
    std::vector<std::string> lines(samples.size());
    parlay::parallel_for(
        0, samples.size(),
        [&](size_t j) {
            const auto &s = samples[j];
            Hit truth[10];
            std::fill_n(truth, k, empty_hit);
            const auto *q = g.vector(s.u);
            for (Id v = 0; v < g.size(); ++v)
                if (v != s.u)
                    insert(truth, k, {square(q, g.vector(v), g.dimension()), v});
            auto hit = [&](const auto &list, Id v) {
                return std::find(list.begin(), list.end(), v) != list.end();
            };
            Id seed = 0, offered = 0, either = 0, pool = 0, output = 0;
            const auto *row = g.row(s.u);
            std::ostringstream line;
            for (Id i = 0; i < k; ++i) {
                const Id v = truth[i].id;
                const bool a = hit(s.seed, v), b = hit(s.returned, v);
                seed += a;
                offered += b;
                either += a || b;
                pool += hit(s.all, v);
                output += std::find(row + 1, row + 1 + row[0], v) != row + 1 + row[0];
            }
            line << s.u << '\t' << k << '\t' << s.all.size() << '\t' << seed << '\t' << offered
                 << '\t' << either << '\t' << pool << '\t' << output;
            for (Id i = 0; i < k; ++i)
                line << '\t' << truth[i].id;
            lines[j] = line.str();
        },
        1);
    std::ofstream out(std::getenv("GGM_COVERAGE"));
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << "u\tk\tpool_size\tseed\toffer\tunion\tpool\tadj";
    for (Id i = 0; i < k; ++i)
        out << "\tnn" << i;
    out << '\n';
    for (const auto &s : lines)
        out << s << '\n';
}

// The holdout uses the initial, purely geometric assignment. Shard parity swaps
// train and test roles. No held-out edge can affect the centers or the rankings.
void holdout(const Graph &g, Coordinates x, const Grouped &cells, const std::vector<Id> &home,
             const std::vector<Id> &shard, const Options &o) {
    auto path = std::getenv("GGM_HOLDOUT");
    if (!path)
        return;
    auto centers = cell_means(x, cells);
    const Id n = centers.count;
    if (n < 2)
        return;
    struct Row {
        uint64_t train = 0, test = 0, used = 0, graph = 0, geo = 0, both = 0;
        double random = 0;
    };
    const Id budgets[2] = {o.ports, o.pool};
    std::vector<std::array<Row, 4>> results(n);
    parlay::parallel_for(
        0, n,
        [&](size_t a) {
            std::vector<std::array<Id, 2>> freq(n);
            std::array<uint64_t, 2> total{};
            for (Id i = cells.start[a]; i < cells.start[a + 1]; ++i) {
                const Id u = cells.members[i], side = shard[u] % 2;
                follow(g, home, u, o.fanout, [&](Id v) {
                    if (v != a) {
                        ++freq[v][side];
                        ++total[side];
                    }
                });
            }
            std::vector<Hit> near;
            const auto *q = centers.vectors.data() + a * x.dim;
            for (Id v = 0; v < n; ++v)
                if (v != a)
                    near.push_back({center_distance(q, centers, v), v});
            std::partial_sort(near.begin(), near.begin() + std::min(n - 1, o.pool), near.end(),
                              nearer);
            for (Id side = 0; side < 2; ++side) {
                std::vector<Id> order;
                for (Id v = 0; v < n; ++v)
                    if (freq[v][side])
                        order.push_back(v);
                auto earlier = [&](Id v, Id w) {
                    return freq[v][side] == freq[w][side] ? v < w : freq[v][side] > freq[w][side];
                };
                std::partial_sort(order.begin(),
                                  order.begin() + std::min<size_t>(order.size(), o.pool),
                                  order.end(), earlier);
                for (Id i = 0; i < 2; ++i) {
                    Row &r = results[a][2 * side + i];
                    r.train = total[side];
                    r.test = total[1 - side];
                    r.used = std::min<size_t>(budgets[i], order.size());
                    r.random = double(r.used) * r.test / (n - 1);
                    std::vector<bool> chosen(n);
                    for (Id j = 0; j < r.used; ++j) {
                        chosen[order[j]] = true;
                        r.graph += freq[order[j]][1 - side];
                    }
                    for (Id j = 0; j < r.used; ++j) {
                        const Id v = near[j].id;
                        r.geo += freq[v][1 - side];
                        if (chosen[v])
                            r.both += freq[v][1 - side];
                    }
                }
            }
        },
        1);
    std::ofstream out(path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << "train_side\tbudget\tleaves\ttrain\ttest\tused\tgraph\tgeo\tboth\trandom\n";
    for (Id j = 0; j < 4; ++j) {
        Row r;
        for (const auto &a : results) {
            r.train += a[j].train;
            r.test += a[j].test;
            r.used += a[j].used;
            r.graph += a[j].graph;
            r.geo += a[j].geo;
            r.both += a[j].both;
            r.random += a[j].random;
        }
        out << j / 2 << '\t' << budgets[j % 2] << '\t' << n << '\t' << r.train << '\t' << r.test
            << '\t' << r.used << '\t' << r.graph << '\t' << r.geo << '\t' << r.both << '\t'
            << std::setprecision(16) << r.random << '\n';
    }
}
