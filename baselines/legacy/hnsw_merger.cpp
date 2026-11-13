#include "hnsw_adapter.hpp"
int main(int argc, char **argv) {
    try {
        if (argc < 5)
            throw std::runtime_error("merge DATA SOURCES OUTPUT_DIRECTORY [LAMBDA]");
        omp_set_dynamic(0);
        omp_set_num_threads(1);
        std::cout << std::setprecision(12);
        std::string op = argv[1], data = argv[2], arg = argv[3];
        auto begin = audit::Clock::now();
        auto x = audit::load(data + "/base.fvecs");
        CountedSpace space(x.d);
        unsigned n0 = 0, n1 = 0;
        std::ifstream sizes(data + "/sizes.txt");
        if (!(sizes >> n0 >> n1) || !n0 || !n1 || uint64_t(n0) + n1 != x.n)
            throw std::runtime_error("sizes");
        if (op != "merge")
            throw std::runtime_error("operation");
        std::string out = argv[4];
        if (!std::filesystem::create_directory(out))
            throw std::runtime_error("output exists");
        audit::marker(out, "load");
        auto g0 = audit::read(arg + "/source0.cgraph"), g1 = audit::read(arg + "/source1.cgraph");
        unsigned bias1 = n0;

        auto a = import_graph(g0, x, space, 0, 0), b = import_graph(g1, x, space, n0, bias1);
        audit::save(export_graph(*a, x, 0, 0), out + "/verified_source0.cgraph");
        audit::save(export_graph(*b, x, n0, bias1), out + "/verified_source1.cgraph");
        double load_s = audit::seconds(begin);
        auto load_ndc = audit::total;
        auto input_rss = audit::rss();
        audit::reset();
        audit::marker(out, "merge");
        auto t = audit::Clock::now();
        int lambda = argc > 5 ? std::stoi(argv[5]) : 4;
        std::unique_ptr<Hnsw> merged(
            hnswlib::HNSWMerger<float>(a.get(), b.get(), &space, lambda, 1.05, 32, 200));

        double sec = audit::seconds(t);
        audit::mark("done", 0);
        audit::marker(out, "serialize");
        t = audit::Clock::now();
        auto g = export_graph(*merged, x);
        audit::save(g, out + "/merged.cgraph");
        merged->saveIndex(out + "/merged.native");
        double serial = audit::seconds(t);
        audit::cost(out, load_s, load_ndc, sec, input_rss, serial);
        audit::marker(out, "done");
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
