#include "ggm/multi.hpp"
#include <charconv>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
int parse_threads(std::string_view value) {
    int n = 0;
    const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), n);
    if (ec != std::errc() || end != value.data() + value.size() || n < 1 || n > 1024)
        throw std::invalid_argument("threads must be an integer from 1 to 1024");
    return n;
}
} // namespace
int main(int argc, char **argv) {
    try {
        constexpr auto usage = "usage: ggm_merge_multi_cpu [--threads N] OUTPUT.native "
                               "SHARD.native SHARD.native [...]";
        int first = 1;
        const char *threads = std::getenv("PARLAY_NUM_THREADS");
        if (argc > 1 && std::string_view(argv[1]) == "--threads") {
            if (argc < 3)
                throw std::invalid_argument(usage);
            threads = argv[2];
            first = 3;
        }
        if (argc - first < 3)
            throw std::invalid_argument(usage);
        const auto workers = std::to_string(parse_threads(threads ? threads : "16"));
        if (setenv("PARLAY_NUM_THREADS", workers.c_str(), 1) != 0)
            throw std::runtime_error("could not set Parlay worker count");
        const std::filesystem::path output(argv[first]);
        const bool exists = std::filesystem::exists(output);
        std::vector<ggm::Index> shards;
        shards.reserve(argc - first - 1);
        for (int i = first + 1; i < argc; ++i) {
            if (exists && std::filesystem::equivalent(output, argv[i]))
                throw std::invalid_argument("output aliases an input shard");
            shards.push_back(ggm::Index::load(argv[i]));
        }
        auto result = ggm::merge_multi(shards);
        result.index.save(output);
        const auto &stats = result.stats;
        std::cout << std::setprecision(12)
                  << "{\"algorithm\":\"PGIM-multi\",\"shards\":" << shards.size()
                  << ",\"nodes\":" << result.index.size() << ",\"threads\":" << stats.workers
                  << ",\"batch_width\":" << stats.batch_width
                  << ",\"expansion_budget\":" << stats.expansion_budget
                  << ",\"refinement_passes\":" << stats.passes
                  << ",\"global_seconds\":" << stats.global_seconds << ",\"refinement_seconds\":["
                  << stats.refinement_seconds[0] << ',' << stats.refinement_seconds[1]
                  << "],\"upper_seconds\":" << stats.upper_seconds
                  << ",\"core_seconds\":" << stats.core_seconds << "}\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
