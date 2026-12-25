#include "../src/core_memory.hpp"
#include "../src/connectivity.hpp"
#include "rnsm/mos_plan.hpp"
#include <cstdlib>
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
    try {
        if (argc < 6)
            throw std::invalid_argument("ggm_pgim_mos THREADS ENTRY OUTPUT SHARD SHARD ...");
        ggm::MergeConfig cfg;
        cfg.threads = std::stoi(argv[1]);
        const unsigned entry = std::stoul(argv[2]);
        if (cfg.threads < 1 || cfg.threads > 1024 || std::filesystem::exists(argv[3]))
            throw std::invalid_argument("invalid threads or output");
        setenv("PARLAY_NUM_THREADS", argv[1], 1);
        setenv("OPENBLAS_NUM_THREADS", "1", 1);
        std::vector<ggm::Index> shards;
        std::vector<unsigned> offsets{0};
        uint64_t total = 0;
        for (int i = 4; i < argc; ++i) {
            shards.emplace_back(ggm::Index::load(argv[i]));
            total += shards.back().size();
            if (shards.back().max_level() || total > INT32_MAX ||
                shards.back().dimension() != shards[0].dimension())
                throw std::invalid_argument("incompatible source shards");
            offsets.push_back(total);
        }
        if (entry >= total)
            throw std::invalid_argument("invalid query entry");
        ggm_measure::CoreMemory memory;
        const double start = ggm::now();
        auto edges = official_plan(shards.size(), "", UINT32_MAX, 2);
        const double planned = ggm::now();
        std::vector<unsigned> owner(total);
        auto graph = ggm::IndexBuilder::assemble_multi(shards, owner, nullptr);
        ggm::IndexBuilder::finish_multi_layer0(graph, entry);
        for (auto [a, b] : edges)
            ggm::cpu_mos_edge(graph, shards[a], shards[b], offsets[a], offsets[b], cfg);
        ggm::BuildStats stats;
        ggm::connect_native(graph, nullptr, stats, cfg.threads);
        const double elapsed = ggm::now() - start;
        memory.finish();
        graph.save(argv[3]);
        for (auto [a, b] : edges)
            std::cout << "EDGE " << a << ' ' << b << '\n';
        std::cout << std::setprecision(12) << "MOS " << elapsed << ' ' << edges.size() << ' '
                  << entry << '\n'
                  << "PLANNING official-unweighted " << planned - start << " 0 0\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
