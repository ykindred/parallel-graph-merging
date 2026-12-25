#include "graph.hpp"
#include "../../connectivity.hpp"
#include "../../core_memory.hpp"
#include <parlay/parallel.h>
#include <cblas.h>
#include <hwy/contrib/sort/vqsort.h>
#include <immintrin.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>

#ifdef GGM_RELEASE_COUNTERS
#include <atomic>
#include <sstream>
#include "release_counts.hpp"
#define COUNT_DOTS(n) (release_counts::local().dot += (n))
#define COUNT_L2() (++release_counts::local().l2)
#else
#define COUNT_DOTS(n) ((void)0)
#define COUNT_L2() ((void)0)
#endif

namespace ggm::pgim_multi {

// One external request owns three slots. Even the smallest experimental
// history has space for all 36 forward edges when we reuse its rows.
struct Options {
    static constexpr unsigned seed = 20261204, seeds = 14, move = 16, fanout = 40, pool = 512;
    static constexpr unsigned forward = 36, reverse = 16, native_floor = 8, per_port = 3;
    unsigned ports = 18, leaf = 448, witness_seeds = 2;
    float alpha = 1.05f;
#ifdef GGM_MULTI_ABLATION
    const char *variant = "Full / Default";
    bool correct = true, share = true, private_paths = true, admit = true;
    bool near_move = false, near_pool = false, rebuild = false, propagate = true;
    unsigned nominate = reverse, selection = 0;
#else
    static constexpr bool correct = true, share = true, private_paths = true, admit = true;
    static constexpr bool near_move = false, near_pool = false, rebuild = false, propagate = true;
    static constexpr unsigned nominate = reverse, selection = 0;
#endif
};

#ifdef GGM_MULTI_ABLATION
void configure_control(Options &o, const char *name) {
    const std::string key(name);
    if (key == "no-correction")
        o.correct = false;
    else if (key == "centroid-pool")
        o.near_pool = true;
    else if (key == "point-only")
        o.share = false;
    else if (key == "shared-only")
        o.private_paths = false;
    else if (key == "no-native")
        o.admit = false;
    else if (key == "no-propagation")
        o.propagate = false;
    else if (key == "no-history-reverse")
        o.nominate = 0;
    else if (key == "no-seed-path")
        o.witness_seeds = 0;
    else if (key == "random")
        o.selection = 1;
    else if (key == "all-centers")
        o.selection = 2;
    else if (key == "geometry" || key == "rebuild") {
        o.near_move = o.near_pool = true;
        o.private_paths = false;
        o.rebuild = key == "rebuild";
        o.admit = !o.rebuild;
    } else if (key == "ports12")
        o.ports = 12;
    else if (key == "ports16")
        o.ports = 16;
    else if (key == "ports22")
        o.ports = 22;
    else if (key == "alpha100")
        o.alpha = 1.f;
    else if (key == "alpha110")
        o.alpha = 1.1f;
    else
        throw std::invalid_argument("unknown multi control " + key);
    o.variant = name;
}
#endif

struct Stats {
    double assembly_seconds = 0, partition_seconds = 0, seed_seconds = 0, native_route_seconds = 0,
           native_join_seconds = 0, propagate_join_seconds = 0, forward_seconds = 0,
           reverse_seconds = 0, connectivity_seconds = 0, core_seconds = 0;
    uint64_t seed_pairs = 0, seedless = 0, native_budget_sum = 0, native_above_floor = 0,
             nominations = 0, witness_requests = 0, reverse_received = 0, reverse_novel = 0,
             native_tiles = 0, native_pairs = 0, native_lanes = 0;
    unsigned reachable_before = 0, repair_edges = 0, replaced_edges = 0, cells = 0;
};
#include "graph.inc"

namespace {
#include "seed.inc"
#include "distance.inc"
#include "transpose.inc"
#include "contacts.inc"
#include "kernel.inc"
#include "score.inc"
#ifdef GGM_MULTI_PROFILE
#include "diagnostics.inc"
#define PROFILE(...) __VA_ARGS__
#else
#define PROFILE(...)
#endif
#include "refine.inc"

#ifdef GGM_MULTI_STAGE_TEST
#include "multi_stage_dump.hpp"
#define STAGE_TEST(...) __VA_ARGS__
#else
#define STAGE_TEST(...)
#endif

Graph merge(std::vector<Index> shards, unsigned entry, const Options &o, unsigned threads,
            Stats &st) {
    std::vector<Id> offsets{0};
    for (const auto &g : shards) {
        if (!g.size() || !g.dimension() || g.dimension() != shards.front().dimension() ||
            uint64_t(offsets.back()) + g.size() > INT32_MAX)
            throw std::invalid_argument("incompatible shard size or dimension");
        offsets.push_back(offsets.back() + g.size());
    }
    const Id n = offsets.back();
    if (entry >= n)
        throw std::invalid_argument("entry outside graph");
    ggm_measure::CoreMemory memory;
    PROFILE(start_sample(n); memory_mark("resident_inputs");)
    const double start = now();
    double last = start;
    auto elapsed = [&]() {
        double t = now(), s = t - last;
        last = t;
        return s;
    };
    Graph g;
    openblas_set_num_threads(1);
    if (parlay::num_workers() != threads)
        throw std::logic_error("worker count mismatch");
    std::vector<Id> owner(n);
    g.assemble(shards, owner, true, entry, !o.rebuild);
    Coordinates x{nullptr, 0, g.dimension(), &g};
    st.assembly_seconds = elapsed();
    PROFILE(memory_mark("assembly");) {
        std::vector<Id> home;
        const Id cap = std::max(1024u, 4 * o.leaf);
        auto cells = partition(x, n, o, home);
        cells = bound_cells(x, std::move(cells), home, cap, 7);
        PROFILE(holdout(g, x, cells, home, owner, o);)
        if (o.correct) {
            auto moved = reassign(g, x, cells, home, o);
            cells = bound_cells(x, std::move(moved), home, cap, 7);
        }
        st.cells = cells.start.size() - 1;
        st.partition_seconds = elapsed();
        PROFILE(memory_mark("partition");)

        std::vector<uint8_t> quota(n);
        auto seeds = seed_cells(x, cells, owner, o.seeds, st, quota, o.native_floor, o.rebuild);
        if (!o.admit)
            std::fill(quota.begin(), quota.end(), 0);
        STAGE_TEST(stage_test::values("home", home); stage_test::values("limit", quota);
                   stage_test::table("leafseed", seeds);)
        if (st.seedless)
            fallback(x, owner, offsets, seeds, home, o.seed, o.rebuild);
        STAGE_TEST(stage_test::table("seed", seeds);)
        st.seed_seconds = elapsed();
        PROFILE(memory_mark("seed");)

        Table history(n, o.ports * o.per_port);
        history.distances.reset(new float[size_t(n) * history.width]);
        {
            std::vector<float> norms(n);
            batches(n, 256, [&](Id lo, Id hi) {
                for (Id u = lo; u < hi; ++u)
                    norms[u] = norm(x[u], x.dim);
            });
            auto requests = o.propagate ? destinations(g, x, cells, home, seeds, o) : Table(n, 1);
            st.witness_requests =
                std::accumulate(requests.size.begin(), requests.size.end(), uint64_t{});
            STAGE_TEST(stage_test::table("requests", requests);)
            auto by_cell = transpose_leaf_requests(requests, st.cells);
            st.native_route_seconds = elapsed();
            PROFILE(memory_mark("requests");)
            score_cells(x, cells, owner, norms, requests, by_cell, history, st, o.rebuild);
            STAGE_TEST(stage_test::table("offers", history, &requests, o.per_port);)
            by_cell = {};
            st.native_join_seconds = elapsed();
            PROFILE(memory_mark("scored");)
            compact(history, requests);
        }
        cells = {};
        home = {};
        st.propagate_join_seconds = elapsed();
        PROFILE(memory_mark("history");)

        auto back = reverse_striped(history, n, o.nominate);
        STAGE_TEST(stage_test::table("history", history); for (Id u = 0; u < n; ++u) {
            auto &out = stage_test::stream();
            out << "reverse " << u;
            for (size_t j = back.starts[u]; j < back.starts[u + 1]; ++j)
                out << ' ' << back.src[j];
            out << '\n';
        })
        // At most 512 extra bytes per point. The output still owns the original records.
        std::unique_ptr<float[]> packed;
        if (x.dim <= 128) {
            const Id stride = (x.dim + 15u) & ~15u;
            packed.reset(new float[size_t(n) * stride + 15u]);
            auto *dst = packed.get();
            dst += ((64u - (uintptr_t(dst) & 63u)) & 63u) / sizeof(float);
            batches(n, 128, [&](Id lo, Id hi) {
                for (Id u = lo; u < hi; ++u)
                    std::copy_n(x[u], x.dim, dst + size_t(u) * stride);
            });
            x = {dst, stride, x.dim, nullptr};
        }
        if (x.dim == 96)
            select_neighbors<96>(g, x, seeds, history, back, quota, o, st);
        else if (x.dim == 128)
            select_neighbors<128>(g, x, seeds, history, back, quota, o, st);
        else
            select_neighbors<0>(g, x, seeds, history, back, quota, o, st);
        history.distances.reset();
        STAGE_TEST(stage_test::table("forward", history);)
        PROFILE(release_counts::snapshot("forward", n, [&](Id u) {
                    return std::make_pair(history.row(u), Id(history.size[u]));
                });)
        seeds = {};
        back = {};
        st.forward_seconds = elapsed();
        PROFILE(memory_mark("after_forward");)
        publish(g, x, history, st);
        STAGE_TEST(stage_test::graph("filled", g);)
        PROFILE(release_counts::snapshot("reverse", n, [&](Id u) {
                    const Id *r = g.row(u);
                    return std::make_pair(r + 1, r[0]);
                });)
        st.reverse_seconds = elapsed();
        PROFILE(memory_mark("after_publish");)
    }
    g.finish(entry, threads, st);
    STAGE_TEST(stage_test::graph("final", g);)
    g.take_owners(std::move(owner));
    st.core_seconds = now() - start;
    PROFILE(memory_mark("final");)
    memory.finish();
    return g;
}

unsigned number(const char *p) {
    unsigned v;
    const char *last = p + std::strlen(p);
    auto [end, ec] = std::from_chars(p, last, v);
    if (ec != std::errc{} || end != last)
        throw std::invalid_argument("invalid unsigned integer");
    return v;
}
int run(int argc, char **argv) {
    Options o;
    Id entry = missing, threads = 96;
    int i = 1;
    for (; i + 1 < argc && std::strncmp(argv[i], "--", 2) == 0; i += 2) {
        std::string key = argv[i];
#ifdef GGM_MULTI_ABLATION
        if (key == "--ablate" && std::string(o.variant) == "Full / Default") {
            configure_control(o, argv[i + 1]);
            continue;
        }
#endif
        const auto v = number(argv[i + 1]);
        if (key == "--entry" && entry == missing)
            entry = v;
        else if (key == "--threads")
            threads = v;
#ifdef GGM_MULTI_STAGE_TEST
        else if (key == "--leaf" || key == "--test-leaf")
            o.leaf = v;
#endif
        else
            throw std::invalid_argument("unknown or repeated option " + key);
    }
    if (entry == missing || !threads || threads > 1024 || o.ports < 12 || o.ports > 32 ||
        o.leaf < 1 || o.leaf > 1024 || o.witness_seeds > o.seeds || o.alpha < 1.f ||
        o.alpha > 1.2f || argc - i < 3)
        throw std::invalid_argument("invalid settings or missing arguments");
    const std::filesystem::path output = argv[i++];
    if (std::filesystem::exists(output))
        throw std::invalid_argument("output already exists");
    if (setenv("PARLAY_NUM_THREADS", std::to_string(threads).c_str(), 1))
        throw std::runtime_error("setenv");
    std::vector<Index> parts;
    for (; i < argc; ++i)
        parts.push_back(Index::load(argv[i]));
    Stats st;
    auto g = merge(std::move(parts), entry, o, threads, st);
    PROFILE(finish_sample(g);)
    g.save(output);
    std::cout << std::setprecision(12) << "{\"algorithm\":\"PGIM-multi\",\"precision\":\"fp32\""
              << ",\"nodes\":" << g.size() << ",\"memberships\":" << g.size()
              << ",\"history\":" << o.ports * o.per_port;
#define FIELD(obj, k) std::cout << ",\"" #k "\":" << obj.k
    FIELD(o, ports);
    FIELD(o, per_port);
    FIELD(o, leaf);
    FIELD(o, seeds);
    FIELD(o, seed);
    FIELD(o, move);
    FIELD(o, fanout);
    FIELD(o, pool);
    FIELD(o, witness_seeds);
    FIELD(o, forward);
    std::cout << ",\"formal_config\":\"pgim-multi-share-18x3-fp32\"";
#ifdef GGM_MULTI_ABLATION
    std::cout << ",\"ablation\":\"" << o.variant << "\"";
#endif
    std::cout << ",\"reverse\":" << o.nominate;
    FIELD(o, selection);
    FIELD(o, admit);
    FIELD(o, near_move);
    FIELD(o, near_pool);
    FIELD(o, share);
    FIELD(o, correct);
    FIELD(o, private_paths);
    FIELD(o, propagate);
    FIELD(o, rebuild);
    FIELD(o, native_floor);
    FIELD(o, alpha);
    FIELD(st, cells);
    FIELD(st, seed_pairs);
    FIELD(st, seedless);
    FIELD(st, nominations);
    FIELD(st, reverse_received);
    FIELD(st, reverse_novel);
    FIELD(st, witness_requests);
    FIELD(st, native_pairs);
    FIELD(st, native_lanes);
    FIELD(st, native_tiles);
    FIELD(st, reachable_before);
    FIELD(st, repair_edges);
    FIELD(st, replaced_edges);
    FIELD(st, assembly_seconds);
    FIELD(st, partition_seconds);
    FIELD(st, seed_seconds);
    FIELD(st, native_route_seconds);
    FIELD(st, native_join_seconds);
    FIELD(st, propagate_join_seconds);
    FIELD(st, forward_seconds);
    FIELD(st, reverse_seconds);
    FIELD(st, connectivity_seconds);
    FIELD(st, core_seconds);
#undef FIELD
    std::cout << "}\n";
    return 0;
}
} // namespace
} // namespace ggm::pgim_multi
int main(int argc, char **argv) {
    try {
        return ggm::pgim_multi::run(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
