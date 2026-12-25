#include "../baselines/adapters/hnsw_adapter.hpp"
int main(int argc, char **argv) {
    try {
        if (argc < 5)
            throw std::runtime_error("build|rebuild DATA OUTPUT_DIRECTORY SEED");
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
        if (op == "build" || op == "rebuild") {
            std::string out = arg;
            if (!std::filesystem::create_directory(out))
                throw std::runtime_error("output exists");
            audit::marker(out, "build");
            unsigned seed = std::stoul(argv[4]);
            std::ofstream info(out + "/build_cost.csv");
            info << "graph,N,build_seconds,build_ndc,serialize_seconds\n";
            info << std::setprecision(12);
            for (unsigned shard = 0; shard < (op == "build" ? 2u : 1u); ++shard) {
                unsigned n = op == "build" ? (shard ? n1 : n0) : x.n,
                         off = (op == "build" && shard) ? n0 : 0;
                audit::reset();
                auto h = std::make_unique<Hnsw>(&space, n, 32, 200, seed + shard);
                h->mult_ = 0;
                auto t = audit::Clock::now();
                for (unsigned i = 0; i < n; ++i)
                    h->addPoint(x[i + off], i);
                double sec = audit::seconds(t);
                auto ndc = audit::total;
                t = audit::Clock::now();
                auto g = export_graph(*h, x, off);
                std::string stem = op == "build" ? "source" + std::to_string(shard) : "rebuild";
                audit::save(g, out + "/" + stem + ".cgraph");
                h->saveIndex(out + "/" + stem + ".native");
                double serial = audit::seconds(t);
                info << stem << ',' << n << ',' << sec << ',' << ndc << ',' << serial << '\n';
                std::cout << "BUILD_DONE " << stem << " seconds=" << sec << " ndc=" << ndc
                          << std::endl;
            }
            rusage usage{};
            getrusage(RUSAGE_SELF, &usage);
            std::cout << "SOURCE_RSS_KIB " << usage.ru_maxrss << std::endl;
            audit::marker(out, "done");
            return 0;
        }
        throw std::invalid_argument("expected build or rebuild");
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
