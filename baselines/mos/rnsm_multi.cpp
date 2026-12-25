#include "../../src/core_memory.hpp"
#include "../rnsm/diagnostic_space.hpp"
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <fstream>
#include <queue>
#include <charconv>
#include <cmath>
#include <iostream>
#include <memory>
#include <omp.h>
#include <string>
#include <vector>

using Graph = hnswlib::HierarchicalNSW<float>;
using Merge = hnswlib::MergeHierarchicalNSW<float>;
using Clock = std::chrono::steady_clock;

#include "../../baselines/rnsm/mos_plan.hpp"

int main(int argc, char **argv) {
    try {
        int first = 1;
        unsigned max_degree = UINT32_MAX, max_diameter = 2;
        std::string order_file;
        double external_plan = 0;
        bool external_reported = false;
        auto bound = [](const std::string &s) {
            unsigned v = 0;
            const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
            if (ec != std::errc{} || end != s.data() + s.size() || !v)
                throw std::invalid_argument("invalid MOS bound");
            return v;
        };
        while (first < argc && std::string(argv[first]).rfind("--", 0) == 0) {
            std::string opt = argv[first++];
            if(first==argc)throw std::invalid_argument("missing MOS option value");
            const std::string value=argv[first++];
            if (opt == "--weighted-order")
                order_file = value;
            else if (opt == "--max-degree")
                max_degree = bound(value);
            else if (opt == "--max-diameter")
                max_diameter = bound(value);
            else if (opt == "--planning-seconds") {
                size_t end = 0;
                external_plan = std::stod(value, &end);
                if (end != value.size() || external_plan < 0 || !std::isfinite(external_plan))
                    throw std::invalid_argument("invalid external planning time");
                external_reported = true;
            } else
                throw std::invalid_argument("unknown MOS option " + opt);
        }
        if (argc < first + 5)
            throw std::invalid_argument(
                "rnsm-multi [--weighted-order FILE --max-degree R --max-diameter D "
                "--planning-seconds T] DIM THREADS OUT SHARD SHARD ...");
        const unsigned dim = std::stoul(argv[first]);
        const int threads = std::stoi(argv[first + 1]);
        std::filesystem::path output(argv[first + 2]);
        if (threads < 1 || !dim || std::filesystem::exists(output))
            throw std::invalid_argument("expected positive dimension, threads and a new output");
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
        RnsmDiagnosticSpace space(dim);
        std::vector<std::unique_ptr<Graph>> owners;
        std::vector<Graph *> shards;
        size_t n = 0;
        for (int i = first + 3; i < argc; ++i) {
            owners.emplace_back(std::make_unique<Graph>(&space, std::string(argv[i]), false));
            auto *g = owners.back().get();
            if (!g->cur_element_count || g->maxM0_ != 64 || g->maxM_ != 32 ||
                g->label_offset_ != g->offsetData_ + dim * sizeof(float))
                throw std::invalid_argument("incompatible HNSW shard");
#ifdef GGM_PAPER_LEVEL0
            if (g->maxlevel_ != 0)
                throw std::invalid_argument("paper MOS requires Layer-0 inputs and output");
#endif
            for (unsigned u = 0; u < g->cur_element_count; ++u)
                if (g->getExternalLabel(u) != u)
                    throw std::invalid_argument("canonicalize shard-local IDs before merging");
            n += g->cur_element_count;
            if (n > INT32_MAX)
                throw std::invalid_argument("32-bit graph capacity exceeded");
            shards.push_back(g);
        }
        hnswlib::Parameters params;
        params.Set<std::string>("method", "RGTM");
        params.Set<unsigned>("self_ef", 3);
        params.Set<unsigned>("local_ef", 10);
        params.Set<bool>("early_terminate", false);
        params.Set<float>("et_ratio", 1.f);
        params.Set<bool>("print", false);

        ggm_measure::CoreMemory memory;
        const auto start = Clock::now();
        GGM_SET(Planning);
        auto edges = official_plan(shards.size(), order_file, max_degree, max_diameter);
        GGM_STOP();
        const auto planned = Clock::now();
        Merge result(&space, n, 32, 40);
        result.initialize_mergeid_lookup(shards);
        result.init_merge_graph_level0(shards);
        for (const auto &[a, b] : edges)
            result.RGTM_merge_into_later(shards, a, b, params);
        const auto bottom_end = Clock::now();
        if (result.cur_element_count != n || result.enterpoint_node_ >= n || result.maxlevel_ != 0)
            throw std::runtime_error("unexpected MOS result");
        const auto bottom_entry = result.enterpoint_node_;
        size_t upper_bytes = n * sizeof(unsigned);
        const auto end=bottom_end;
        memory.finish();
        const auto seconds = [](auto d) { return std::chrono::duration<double>(d).count(); };
        result.saveIndex(output.string());
        if (std::filesystem::file_size(output) !=
            96 + n * result.size_data_per_element_ + upper_bytes)
            throw std::runtime_error("incomplete HNSW output");
        for (auto [a, b] : edges)
            std::cout << "EDGE " << a << ' ' << b << '\n';
        std::cout << std::setprecision(12) << "MOS " << (external_plan + seconds(end - start))
                  << ' ' << edges.size() << ' ' << bottom_entry << '\n'
                  << "PLANNING "
                  << (order_file.empty() ? "official-unweighted" : "official-weighted") << ' '
                  << seconds(planned - start) << ' ' << external_plan << ' ' << external_reported
                  << '\n'
                  << "ROUTING " << (external_plan + seconds(bottom_end - start)) << ' '
                  << seconds(end - bottom_end) << ' ' << result.enterpoint_node_ << ' '
                  << result.maxlevel_ << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
