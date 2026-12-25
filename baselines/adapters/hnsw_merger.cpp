#include "../hnsw_merger/resident.hpp"
int main(int argc, char **argv) {
    try {
        if (argc > 1) {
            const std::string mode = argv[1];
            if (mode == "full" || mode == "dual" || mode == "large-first" || mode == "mos")
                return hm::resident(argc, argv);
        }
        if (argc < 5)
            throw std::runtime_error("merge DATA SOURCES OUTPUT_DIRECTORY [LAMBDA]");
        const bool formal = argc == 7 && std::string(argv[6]) == "--formal";
        omp_set_dynamic(0);
        if (!std::getenv("OMP_NUM_THREADS")) omp_set_num_threads(1);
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

        if (g0.maxlevel || g1.maxlevel || g0.M != 32 || g1.M != 32)
            throw std::runtime_error("expected M32 Layer-0 input");
        ggm_measure::CoreMemory input_memory;
        const auto adapt = audit::Clock::now();
        auto a = import_graph(g0, x, space, 0, 0), b = import_graph(g1, x, space, n0, bias1);
        const double adaptation_s = audit::seconds(adapt);
        input_memory.finish();
        if (!formal) {
            audit::save(export_graph(*a, x, 0, 0), out + "/verified_source0.cgraph");
            audit::save(export_graph(*b, x, n0, bias1), out + "/verified_source1.cgraph");
        }
        double load_s = audit::seconds(begin);
        auto load_ndc = audit::total;
        auto input_rss = audit::rss();
        audit::reset();
        audit::marker(out, "merge");
        ggm_measure::CoreMemory merging;
        auto t = audit::Clock::now();
        int lambda = argc > 5 ? std::stoi(argv[5]) : 4;
        std::unique_ptr<Hnsw> merged(
            hnswlib::HNSWMerger<float>(a.get(), b.get(), &space, lambda, 1.05, 32, 200, false));

        double sec = audit::seconds(t);
        merging.finish();
        audit::mark("done", 0);
        audit::marker(out, "serialize");
        ggm_measure::CoreMemory exporting;
        t = audit::Clock::now();
        auto g = export_graph(*merged, x);
        const double output_adaptation = formal ? audit::seconds(t) : 0.0;
        exporting.finish();
        audit::save(g, out + "/merged.cgraph");
        if (!formal) merged->saveIndex(out + "/merged.native");
        double serial = audit::seconds(t);
        audit::cost(out, load_s - adaptation_s, load_ndc, sec, input_rss, serial - output_adaptation, adaptation_s + output_adaptation);
        audit::marker(out, "done");
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
