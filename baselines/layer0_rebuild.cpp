#include "../src/core_memory.hpp"
#include "hnswlib.h"
#include <filesystem>
#include <chrono>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char **argv) {
    try {
        if (argc != 7 && argc != 8)
            throw std::invalid_argument("flat_shard base.fbin offset count seed threads output [levels.u8]");
        const size_t begin = std::stoull(argv[2]), n = std::stoull(argv[3]);
        unsigned seed = std::stoul(argv[4]), threads = std::stoul(argv[5]);
        const std::filesystem::path output(argv[6]);
        std::ifstream in(argv[1], std::ios::binary);
        uint32_t rows = 0, dim = 0;
        in.read(reinterpret_cast<char *>(&rows), 4);
        in.read(reinterpret_cast<char *>(&dim), 4);
        if (!in || !dim || dim > 1024 || !n || begin > rows || n > rows - begin ||
            !threads || std::filesystem::exists(output))
            throw std::invalid_argument("invalid shard span or output");
        in.seekg(8 + begin * dim * sizeof(float));
        std::vector<float> x(n * dim);
        if (!in.read(reinterpret_cast<char *>(x.data()), x.size() * sizeof(float)))
            throw std::runtime_error("truncated fbin");
        std::vector<unsigned char> levels(n,0);
        if (argc==8) {
            std::ifstream level_file(argv[7],std::ios::binary);
            if (std::filesystem::file_size(argv[7])!=rows ||
                !level_file.seekg(begin).read(reinterpret_cast<char*>(levels.data()),n))
                throw std::invalid_argument("invalid shared level assignment");
            for (auto level:levels) if (level>=64) throw std::invalid_argument("invalid HNSW height");
        }
        ggm_measure::CoreMemory memory;
        const auto start = std::chrono::steady_clock::now();
        hnswlib::L2Space space(dim);
#ifdef HNSW_BUILD_EF
        hnswlib::HierarchicalNSW<float> graph(&space, n, 32, HNSW_BUILD_EF, seed);
#else
        hnswlib::HierarchicalNSW<float> graph(&space, n, 32, 200, seed);
#endif
        graph.mult_ = 0;
        graph.addPoint(x.data(), 0, int(levels[0]));
#pragma omp parallel for num_threads(threads) schedule(static, 1)
        for (size_t i = 1; i < n; ++i)
            graph.addPoint(x.data() + i * dim, i, int(levels[i]));
        if (graph.maxlevel_ != *std::max_element(levels.begin(),levels.end()) || graph.cur_element_count != n)
            throw std::runtime_error("source is not entirely on level zero");
        const auto stop = std::chrono::steady_clock::now();
        memory.finish();
        std::cout << std::setprecision(12) << "HNSW_CORE " << std::chrono::duration<double>(stop - start).count() << std::endl;
        graph.saveIndex(output.string());
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
