#include "hnsw_adapter.hpp"
// 健康big PG直接逐点插入small；只匹配逐点levels，不复用small邻接。
int main(int argc, char **argv) {
    try {
        if (argc != 4)
            throw std::runtime_error("DATA SOURCES OUT");
        omp_set_num_threads(1);
        std::string D = argv[1], sources_path = argv[2], out = argv[3];
        if (!std::filesystem::create_directory(out))
            throw std::runtime_error("exists");
        auto t = audit::Clock::now();
        auto x = audit::load(D + "/base.fvecs");
        auto a = audit::read(sources_path + "/source0.cgraph"),
             b = audit::read(sources_path + "/source1.cgraph");
        if (a.n + b.n != x.n)
            throw std::runtime_error("sizes");
        CountedSpace space(x.d);
        auto h = import_graph(b, x, space, a.n, a.n);
        audit::save(export_graph(*h, x, a.n, a.n), out + "/verified_big.cgraph");
        double load = audit::seconds(t);
        auto loadndc = audit::total;
        audit::reset();
        t = audit::Clock::now();
        h->resizeIndex(x.n);
        h->mult_ = 0;
        for (unsigned u = 0; u < a.n; ++u) {
            h->addPoint(x[u], u, int(a.levels[u]));
            if (h->element_levels_[b.n + u] != int(a.levels[u]))
                throw std::runtime_error("smalllevel mismatch");
        }
        auto merge = audit::seconds(t);
        t = audit::Clock::now();
        auto g = export_graph(*h, x);
        for (unsigned u = 0; u < x.n; ++u)
            if (g.levels[u] != (u < a.n ? a.levels[u] : b.levels[u - a.n]))
                throw std::runtime_error("level identity");
        audit::save(g, out + "/merged.cgraph");
        auto serial = audit::seconds(t);
        audit::cost(out, load, loadndc, merge, audit::rss(), serial);
        std::ofstream f(out + "/protocol.json");
        f << "{\"small_size\":" << a.n << ",\"big_size\":" << b.n
          << ",\"M\":32,\"base_capacity\":64,\"efConstruction\":200,\"all_source_levels_matched\":"
             "true,\"small_adjacency_used\":false,\"resize_in_merge\":true,\"insert_order\":"
             "\"smallOriginalOrder\",\"level_method\":\"explicitpositivelevel;mult0forceszero;"
             "everyresultchecked\"}";
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}