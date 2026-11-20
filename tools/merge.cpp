#include "ggm/merge.hpp"
#include "../src/internal.hpp"
#include <sys/resource.h>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace {
template <class T> T number(const std::string &s) {
    T result;
    auto [pos, error] = std::from_chars(s.data(), s.data() + s.size(), result);
    if (error != std::errc{} || pos != s.data() + s.size())
        throw std::invalid_argument("invalid number " + s);
    return result;
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc < 4)
            throw std::invalid_argument(
                "usage: ggm_merge FIRST.native SECOND.native OUTPUT.native [--rounds N --trees N "
                "--leaf N --threads N --seed N --source-neighbors N --target-expansions N "
                "--pruning geometric|relaxed --alpha X --receiver auto|dense|sparse "
                "--overflow-only 0|1 --no-save 0|1]");
        auto same = [](auto a, auto b) {
            if (std::filesystem::exists(b)) return std::filesystem::equivalent(a, b);
            return std::filesystem::weakly_canonical(a) == std::filesystem::weakly_canonical(b);
        };
        if (same(argv[1], argv[3]) || same(argv[2], argv[3]))
            throw std::invalid_argument("output aliases an input");
        ggm::MergeConfig c;
        std::string receiver = "auto", pruning = "geometric";
        bool no_save = false;
        for (int i = 4; i < argc; i += 2) {
            std::string k = argv[i];
            if (i + 1 == argc)
                throw std::invalid_argument("missing value for " + k);
            std::string v = argv[i + 1];
            if (k == "--rounds")
                c.rounds = number<int>(v);
            else if (k == "--trees")
                c.trees = number<int>(v);
            else if (k == "--leaf")
                c.leaf_size = number<int>(v);
            else if (k == "--threads")
                c.threads = number<int>(v);
            else if (k == "--no-save" && (v == "0" || v == "1"))
                no_save = v == "1";
            else if (k == "--seed")
                c.seed = number<unsigned>(v);
            else if (k == "--source-neighbors")
                c.source_neighbors = number<int>(v);
            else if (k == "--target-expansions")
                c.target_expansions = number<int>(v);
            else if (k == "--pruning") {
                if (v == "geometric")
                    c.pruning.forward = ggm::ForwardPruning::geometric;
                else if (v == "relaxed")
                    c.pruning.forward = ggm::ForwardPruning::relaxed;
                else
                    throw std::invalid_argument(k);
                pruning = v;
            } else if (k == "--alpha")
                c.pruning.relaxed_squared_factor = number<float>(v);
            else if (k == "--receiver") {
                if (v == "auto")
                    c.pruning.receiver = ggm::Receiver::automatic;
                else if (v == "dense")
                    c.pruning.receiver = ggm::Receiver::dense;
                else if (v == "sparse")
                    c.pruning.receiver = ggm::Receiver::sparse;
                else
                    throw std::invalid_argument(k);
                receiver = v;
            } else if (k == "--overflow-only" && (v == "1" || v == "0"))
                c.pruning.overflow_only = v == "1";
            else
                throw std::invalid_argument("unknown option/value " + k + " " + v);
        }
        auto t = ggm::now();
        auto first = ggm::Index::load(argv[1]), second = ggm::Index::load(argv[2]);
        auto read = ggm::now() - t;
        t = ggm::now();
        ggm::warm_up_gpu();
        auto warm = ggm::now() - t;
        const unsigned n_first=first.size(),n_second=second.size(),dim=first.dimension();
        const unsigned entry=first.max_level()>=second.max_level()?first.entry():n_first+second.entry();
#ifdef GGM_CPU_BACKEND
        double write=0;
        std::filesystem::path output=argv[3];
        auto s=ggm::merge_owned_to(std::move(first),std::move(second),c,no_save?nullptr:&output,write);
#else
        auto r = ggm::merge(first, second, c);
        t = ggm::now();
        if (!no_save) r.index.save(argv[3]);
        auto write = ggm::now() - t;
        auto &s = r.stats;
#endif
        rusage ru{};
        getrusage(RUSAGE_SELF, &ru);
        const char* algorithm = "gpu-graph-merge";
#ifdef GGM_CPU_BACKEND
        algorithm = "cpu-graph-merge";
#endif
        std::cout << std::setprecision(12)
                  << "{\"algorithm\":\"" << algorithm << "\",\"active\":8,\"history\":40,\"forward_"
                     "capacity\":32,\"capacity\":64"
#ifdef GGM_CPU_BACKEND
                  << ",\"algorithm_seconds\":" << s.algorithm_seconds << ",\"cleanup_seconds\":" << s.cleanup_seconds
                  << ",\"propagation_proposals\":" << s.propagation_proposals << ",\"propagation_unique\":" << s.propagation_unique << ",\"propagation_cache_hits\":" << s.propagation_cache_hits
#endif
                  << ",\"rounds\":" << c.rounds << ",\"leaf\":" << c.leaf_size
                  << ",\"trees\":" << c.trees << ",\"source_neighbors\":" << c.source_neighbors
                  << ",\"target_expansions\":" << c.target_expansions
                  << ",\"threads\":" << c.threads << ",\"seed\":" << c.seed << ",\"pruning\":\""
                  << pruning << "\",\"forward_squared_factor\":"
                  << (pruning == "geometric" ? 1.f : c.pruning.relaxed_squared_factor)
                  << ",\"receiver\":\"" << receiver
                  << "\",\"overflow_only\":" << (c.pruning.overflow_only ? "true" : "false")
                  << ",\"n_first\":" << n_first << ",\"n_second\":" << n_second
                  << ",\"dimension\":" << dim << ",\"entry\":" << entry
                  << ",\"read_seconds\":" << read << ",\"cuda_startup_seconds\":" << warm
                  << ",\"write_seconds\":" << write << ",\"peak_rss_kib\":"
                  << ru.ru_maxrss
#define FIELD(key) << ",\"" #key "\":" << s.key
                         FIELD(core_seconds) FIELD(initialize_seconds) FIELD(upload_seconds)
                             FIELD(stage1_seconds) FIELD(stage2_seconds) FIELD(stage3_seconds)
                                 FIELD(materialize_seconds) FIELD(gemm_pairs)
                                     FIELD(propagation_distances) FIELD(forward_distances)
                                         FIELD(reverse_distances) FIELD(output_edges) FIELD(
                                             explicit_device_peak_bytes) FIELD(input_upload_bytes)
                                             FIELD(adjacency_download_bytes)
                                                 FIELD(fallback_download_bytes) FIELD(active_shard)
                                                     FIELD(recipient_rows) FIELD(materialized_rows)
                                                         FIELD(host_fallback_rows)
                  << ",\"overflow_rows\":"
                  << (c.pruning.overflow_only ? std::to_string(s.overflow_rows) : "null")
                  << ",\"sparse\":" << (s.sparse ? "true" : "false") << "}\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
