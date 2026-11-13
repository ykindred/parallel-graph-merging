#include "hnswlib.h"
#include "common_output.hpp"
#include <chrono>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <sys/resource.h>
int main(int argc, char **argv) {
    try {
        if (argc != 5)
            throw std::runtime_error("FBIN GRAPH STDOUT ENTRY");
        using U = unsigned;
        using Clock = std::chrono::steady_clock;
        auto t = Clock::now();
        std::ifstream f(argv[1], std::ios::binary), g(argv[2], std::ios::binary);
        U n, d, gn, cap;
        f.read((char *)&n, 4);
        f.read((char *)&d, 4);
        g.read((char *)&gn, 4);
        g.read((char *)&cap, 4);
        if (n != gn || cap > 64)
            throw std::runtime_error("graph header");
        std::vector<U> degree(n);
        g.read((char *)degree.data(), n * 4ul);
        hnswlib::L2Space s(d);
        hnswlib::MergeHierarchicalNSW<float> h(&s, n, 32, 40);
        h.cur_element_count = n;
        h.maxlevel_ = 0;
        h.enterpoint_node_ = std::stoul(argv[4]);
        if (h.enterpoint_node_ >= n)
            throw std::runtime_error("entry");
        for (U u = 0; u < n; ++u) {
            auto row = h.get_linklist0(u);
            row[0] = 0;
            if (degree[u] > 64)
                throw std::runtime_error("bound");
            h.setListCount(row, degree[u]);
            g.read((char *)(row + 1), degree[u] * 4);
            f.read(h.getDataByInternalId(u), d * 4);
            h.setExternalLabel(u, u);
        }
        if (!f || !g || g.peek() != EOF || f.peek() != EOF)
            throw std::runtime_error("invalid length");
        auto t1 = Clock::now();
        auto edges = persist_full_result(h, argv[3]);
        auto t2 = Clock::now();
        rusage ru{};
        getrusage(RUSAGE_SELF, &ru);
        std::cout << std::setprecision(12) << "CONVERT "
                  << std::chrono::duration<double>(t1 - t).count() << ' '
                  << std::chrono::duration<double>(t2 - t1).count() << ' ' << ru.ru_maxrss << ' '
                  << edges << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
