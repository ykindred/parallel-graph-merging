#include "../src/core_memory.hpp"
#include "merge_options.hpp"
#include "../src/internal.hpp"
#include "ggm/flat.hpp"
#include "vecs.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <atomic>
#include <omp.h>
#include <random>
#include <sys/resource.h>

namespace flat = ggm::flat;

namespace {
void usage() {
    throw std::invalid_argument(
        "ggm_flat merge KIND BASE.fvecs A.graph B.graph OUT.graph [--degree R] [--alpha F] "
        "[--vamana-rule diskann|paper] [--candidate-limit C] [--threads T] [--leaf N] [--trees N] "
        "[--rounds N] [--seed N] "
        "[--source-neighbors N] [--target-expansions N] [--sharing default|nearest|suffix]\n"
        "ggm_flat query KIND BASE.fvecs GRAPH QUERIES.fvecs TRUTH.ivecs [--threads T] [--limit N] L [L ...]\n"
        "ggm_flat inspect KIND GRAPH [--native]");
}
flat::Kind kind(const std::string &s) {
    if (s == "nsg")
        return flat::Kind::nsg;
    if (s == "vamana")
        return flat::Kind::vamana;
    throw std::invalid_argument("KIND must be nsg or vamana");
}
void graph_fields(const flat::Graph &graph) {
    std::cout << "\"n\":" << graph.size() << ",\"entry\":" << graph.entry()
              << ",\"edges\":" << graph.edges() << ",\"max_degree\":" << graph.max_degree()
              << ",\"duplicate_edges\":" << graph.duplicate_edges()
              << ",\"self_edges\":" << graph.self_edges()
              << ",\"mean_degree\":" << double(graph.edges()) / graph.size();
}
void merge_cli(int argc, char **argv, flat::Kind type) {
    if (argc < 7 || (argc - 7) % 2)
        usage();
    flat::Config cfg(type);
    for (int i = 7; i < argc; i += 2) {
        std::string opt = argv[i];
        const char *value = argv[i + 1];
        if (opt == "--alpha" && type == flat::Kind::vamana) {
            size_t used = 0;
            cfg.alpha = std::stof(value, &used);
            if (value[used])
                usage();
        } else if (opt == "--vamana-rule" && type == flat::Kind::vamana) {
            if (std::string(value) == "paper")
                cfg.vamana_rule = flat::VamanaRule::paper;
            else if (std::string(value) == "diskann")
                cfg.vamana_rule = flat::VamanaRule::diskann;
            else
                usage();
        } else if (opt == "--degree")
            cfg.degree = parse(value);
        else if (opt == "--candidate-limit")
            cfg.candidate_limit = parse(value);
        else if (opt == "--threads")
            cfg.pipeline.threads = parse(value);
        else if (opt == "--leaf")
            cfg.pipeline.leaf_size = parse(value);
        else if (opt == "--trees")
            cfg.pipeline.trees = parse(value);
        else if (opt == "--rounds")
            cfg.pipeline.rounds = parse(value);
        else if (opt == "--source-neighbors")
            cfg.pipeline.source_neighbors = parse(value);
        else if (opt == "--target-expansions")
            cfg.pipeline.target_expansions = parse(value);
        else if (opt=="--sharing") cfg.pipeline.source_sharing=parse_sharing(value);
        else if (opt == "--seed")
            cfg.pipeline.seed = parse(value);
        else
            usage();
    }
    auto mark = ggm::now();
    auto base = read_matrix<float>(argv[3]);
    auto a = flat::Graph::load(argv[4], type), b = flat::Graph::load(argv[5], type);
    if (std::filesystem::exists(argv[6]))
        for (int i = 3; i <= 5; ++i)
            if (std::filesystem::equivalent(argv[i], argv[6]))
                throw std::invalid_argument("output aliases an input");
    double load = ggm::now() - mark;
    ggm_measure::CoreMemory memory;
    auto result = flat::merge(a, b, base.data, base.width, cfg);
    memory.finish();
    mark = ggm::now();
    result.graph.save(argv[6], type);
    auto save = ggm::now() - mark;
    auto &s = result.stats;
    auto &p = s.pipeline;
    rusage mem{};
    getrusage(RUSAGE_SELF, &mem);
    std::cout << '{';
    graph_fields(result.graph);
    std::cout << ",\"active_shard\":" << p.active_shard << ",\"threads\":" << cfg.pipeline.threads
              << ",\"degree_bound\":" << cfg.degree << ",\"load_s\":" << load
              << ",\"save_s\":" << save << ",\"merge_s\":" << p.core_seconds
              << ",\"init_s\":" << p.initialize_seconds << ",\"seed_s\":" << p.stage1_seconds
              << ",\"propagate_s\":" << p.stage2_seconds << ",\"prune_s\":" << p.stage3_seconds
              << ",\"forward_s\":" << s.forward_seconds << ",\"reverse_s\":" << s.reverse_seconds
              << ",\"entry_s\":" << s.entry_seconds
              << ",\"reach_repair_s\":" << s.reachability_seconds
              << ",\"materialize_s\":" << p.materialize_seconds
              << ",\"reach_before\":" << s.reachable_before
              << ",\"repair_edges\":" << s.repair_edges
              << ",\"replaced_edges\":" << s.replaced_edges << ",\"gemm_pairs\":" << p.gemm_pairs
              << ",\"seed_fallback_rows\":" << p.seed_fallback_rows
              << ",\"seed_fallback_pairs\":" << p.seed_fallback_pairs
              << ",\"seed_fallback_leaves\":" << p.seed_fallback_leaves
              << ",\"propagation_distances\":" << p.propagation_distances
              << ",\"peak_rss_kib\":" << mem.ru_maxrss << "}\n";
}
void query_cli(int argc, char **argv, flat::Kind type) {
    if (argc < 8)
        usage();
    auto base = read_matrix<float>(argv[3]);
    auto graph = flat::Graph::load(argv[4], type);
    auto queries = read_matrix<float>(argv[5]);
    auto truth = read_matrix<unsigned>(argv[6]);
    unsigned count = queries.rows, workers = 1;
    std::vector<unsigned> budgets;
    for (int i = 7; i < argc; ++i) {
        if (std::string(argv[i]) == "--limit" && i + 1 < argc)
            count = parse(argv[++i]);
        else if (std::string(argv[i]) == "--threads" && i + 1 < argc)
            workers = parse(argv[++i]);
        else
            budgets.push_back(parse(argv[i]));
    }
    if (!workers || workers > 1024 || !count || count > queries.rows || base.width != queries.width ||
        graph.size() != base.rows || graph.size() < 10 || truth.width < 10 ||
        truth.rows != queries.rows || budgets.empty() || *std::min_element(budgets.begin(),budgets.end())<10)
        throw std::invalid_argument("graph, query panel or truth shape mismatch");
    auto finite = [](float x) { return std::isfinite(x); };
    if (!std::all_of(base.data.begin(), base.data.end(), finite) ||
        !std::all_of(queries.data.begin(), queries.data.end(), finite))
        throw std::invalid_argument("nonfinite coordinate");
    for (U i = 0; i < count; ++i) {
        auto gt = truth.data.data() + size_t(i) * truth.width;
        for (U j = 0; j < 10; ++j)
            if (gt[j] >= graph.size() || std::find(gt, gt + j, gt[j]) != gt + j)
                throw std::invalid_argument("invalid or duplicate ground truth ID");
    }
    auto exact=[&](U qi,U v) {
        const float *q=queries.data.data()+size_t(qi)*base.width;
        const float *x=base.data.data()+size_t(v)*base.width;
        double d=0;
        for (U j=0;j<base.width;++j) {double t=double(x[j])-q[j];d+=t*t;}
        return d;
    };
    std::vector<double> radius(count);
    for (U i=0;i<count;++i) for (U j=0;j<10;++j)
        radius[i]=std::max(radius[i],exact(i,truth.data[size_t(i)*truth.width+j]));
    std::vector<U> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(20261111);
    std::shuffle(order.begin(), order.end(), rng);
    omp_set_dynamic(0);
    std::vector<flat::SearchScratch> scratch(workers);
    for (U budget : budgets) {
        auto search = [&](U i) {
            return scratch[omp_get_thread_num()].search(graph, base.data.data(), base.width,
                                  queries.data.data() + size_t(i) * base.width, 10, budget);
        };
        const U warm = std::min(count, 96u);
#pragma omp parallel for schedule(static) num_threads(workers)
        for (U j = 0; j < warm; ++j)
            search(order[j]);
        std::vector<std::array<U, 10>> ids(count);
        std::atomic<bool> incomplete{false};
        auto start = ggm::now();
#pragma omp parallel for schedule(static) num_threads(workers)
        for (U j=0; j<count; ++j) {
            const U i=order[j];
            auto ans = search(i);
            if (ans.size() != 10)
                { incomplete.store(true, std::memory_order_relaxed); continue; }
            std::copy(ans.begin(), ans.end(), ids[i].begin());
        }
        double seconds = ggm::now() - start;
        if (incomplete.load()) throw std::runtime_error("fewer than ten reachable results");
        uint64_t hits = 0,id_hits=0;
        for (U i : order) {
            auto gt = truth.data.data() + size_t(i) * truth.width;
            for (U v : ids[i]) {
                hits+=exact(i,v)<=radius[i];
                id_hits+=std::find(gt,gt+10,v)!=gt+10;
            }
        }
        std::cout << "{\"budget\":" << budget << ",\"queries\":" << count << ",\"id_hits\":" << id_hits << ",\"hits\":" << hits
                  << ",\"recall10\":" << hits / (10. * count) << ",\"qps\":" << count / seconds
                  << ",\"seconds\":" << seconds << "}\n";
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc < 4)
            usage();
        std::cout << std::setprecision(12);
        auto type = kind(argv[2]);
        std::string command = argv[1];
        if (command == "merge")
            merge_cli(argc, argv, type);
        else if (command == "query")
            query_cli(argc, argv, type);
        else if (command == "inspect" &&
                 (argc == 4 || (argc == 5 && std::string(argv[4]) == "--native"))) {
            auto graph = flat::Graph::load(argv[3], type, argc == 5);
            std::cout << '{';
            graph_fields(graph);
            std::cout << ",\"reachable\":" << graph.reachable() << "}\n";
        } else
            usage();
        return 0;
    } catch (const std::exception &ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
