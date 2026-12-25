#include "../src/core_memory.hpp"
#include "hnswlib.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <sys/resource.h>

int main(int argc, char **argv) {
    try {
        const bool full = argc == 8;
        if (!full && argc != 6)
            throw std::invalid_argument(
                "ggm_layer0_insert BASE.fbin BIG.native SMALL_COUNT THREADS OUTPUT [LEVELS.u8 GLOBAL_ENTRY]");
        const uint32_t small = std::stoul(argv[3]), threads = std::stoul(argv[4]);
        std::ifstream f(argv[1], std::ios::binary);
        uint32_t n = 0, d = 0;
        if (!f.read(reinterpret_cast<char *>(&n), 4).read(reinterpret_cast<char *>(&d), 4) || !d ||
            d > 1024 || n > INT32_MAX || !small || small > n - small || small >= n || !threads ||
            threads > 1024 || std::filesystem::exists(argv[5]))
            throw std::invalid_argument("invalid insertion sizes or output");
        std::vector<float> x(size_t(small) * d);
        if (!f.read(reinterpret_cast<char *>(x.data()), x.size() * 4))
            throw std::runtime_error("truncated vectors");
        hnswlib::L2Space space(d);
        hnswlib::HierarchicalNSW<float> h(&space, std::string(argv[2]), false);
        if ((!full && h.maxlevel_ != 0) || h.cur_element_count != n - small || h.M_ != 32 ||
            h.ef_construction_ != 200 || h.offsetData_ != 260 || h.label_offset_ != 260 + 4 * d)
            throw std::invalid_argument("expected M32/efC200 Layer-0 large shard");
        std::vector<uint8_t> heights;
        uint32_t entry = 0;
        if (full) {
            heights.resize(n);
            std::ifstream levels(argv[6], std::ios::binary);
            entry = std::stoul(argv[7]);
            if (!levels.read(reinterpret_cast<char *>(heights.data()), n) || levels.peek() != EOF ||
                entry >= n || *std::max_element(heights.begin(), heights.end()) >= 64 ||
                heights[entry] != *std::max_element(heights.begin(), heights.end()))
                throw std::invalid_argument("invalid shared multilayer assignment or entry");
        }
        ggm_measure::CoreMemory memory;
        const auto start = std::chrono::steady_clock::now();
        h.label_lookup_.clear();
        for (uint32_t i = 0; i < n - small; ++i) {
            auto original = h.getExternalLabel(i);
            if (original >= n - small || (full && heights[small+original] != h.element_levels_[i]) || !h.label_lookup_.emplace(small + original, i).second)
                throw std::invalid_argument("invalid original labels");
            h.setExternalLabel(i, small + original);
        }
        h.resizeIndex(n);
        const double multiplier = h.mult_;
        h.mult_ = 0; // Explicit zero levels must not draw a random level.
        omp_set_dynamic(0);
#pragma omp parallel for schedule(static, 1) num_threads(threads)
        for (uint32_t i = 0; i < small; ++i)
            h.addPoint(x.data() + size_t(i) * d, i, full ? static_cast<int>(heights[i]) : 0);
        if (full) {
            h.mult_ = multiplier;
            h.enterpoint_node_ = h.label_lookup_.at(entry);
        }
        if (h.cur_element_count != n || h.maxlevel_ != (full ? heights[entry] : 0))
            throw std::runtime_error("invalid insertion result");
        const auto seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        memory.finish();
        h.saveIndex(argv[5]);
        std::cout << std::setprecision(12) << "INSERT_CORE " << seconds << "\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
