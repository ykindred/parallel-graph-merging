// Exercise the production build result after its input container and temporary ownership map die.
#define main pgim_merge_cli_for_resident_test
#include "../src/cpu/pgim_multi/main.cpp"
#undef main

namespace {
constexpr unsigned dimension = 7;
constexpr unsigned entry = 19;

ggm::pgim_multi::Graph build_resident() {
    std::vector<ggm::Index> shards;
    unsigned first = 0;
    for (unsigned size : {9u, 17u, 3u}) {
        auto part = ggm::IndexBuilder::empty_layer0(size, dimension, 0);
        for (unsigned i = 0; i < size; ++i) {
            auto *row = ggm::IndexBuilder::mutable_row(part, i);
            row[0] = 2;
            row[1] = (i + 1) % size;
            row[2] = (i + size - 1) % size;
            for (unsigned j = 0; j < dimension; ++j) {
                float value = static_cast<float>(((first + i) * (j + 3u)) % 43u);
                std::memcpy(row + 65 + j, &value, sizeof(value));
            }
            uint64_t label = i;
            std::memcpy(row + 65 + dimension, &label, sizeof(label));
        }
        first += size;
        shards.push_back(std::move(part));
    }
    ggm::pgim_multi::Stats stats;
    return ggm::pgim_multi::merge(std::move(shards), entry, {}, 3, stats);
}

// Walk the actual in-memory links from the public query entry and rank their stored vectors.
template <class Graph>
std::vector<unsigned> nearest(const Graph &graph, unsigned query) {
    std::vector<unsigned> frontier{entry};
    std::vector<bool> seen(graph.size());
    seen[entry] = true;
    std::vector<std::pair<float, unsigned>> scores;
    for (size_t j = 0; j < frontier.size(); ++j) {
        const auto u = frontier[j];
        const auto *row = graph.row(u);
        float dist = 0.f;
        for (unsigned k = 0; k < dimension; ++k) {
            float delta = graph.vector(u)[k] - graph.vector(query)[k];
            dist += delta * delta;
        }
        scores.emplace_back(dist, u);
        for (unsigned i = 1; i <= row[0]; ++i) {
            if (row[i] >= graph.size()) throw std::logic_error("invalid resident edge");
            if (!seen[row[i]]) {
                seen[row[i]] = true;
                frontier.push_back(row[i]);
            }
        }
    }
    if (scores.size() != graph.size()) throw std::logic_error("unreachable resident row");
    std::sort(scores.begin(), scores.end());
    std::vector<unsigned> ids;
    for (size_t i = 0; i < 10; ++i) ids.push_back(scores[i].second);
    return ids;
}
} // namespace

int main() {
    setenv("PARLAY_NUM_THREADS", "3", 1);
    auto graph = build_resident();
    if (!graph.segmented() || graph.size() != 29 || graph.dimension() != dimension) return 1;
    auto before = nearest(graph, 25);
    if (before.front() != 25) return 1;
    std::string pattern = (std::filesystem::temp_directory_path() / "ggm-resident-XXXXXX").string();
    if (!mkdtemp(pattern.data())) throw std::runtime_error("cannot create temporary directory");
    auto file = std::filesystem::path(pattern) / "test.native";
    struct Cleanup {
        std::filesystem::path file;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(file, ec);
            std::filesystem::remove(file.parent_path(), ec);
        }
    } cleanup{file};
    graph.save(file);
    auto disk = ggm::Index::load(file);
    if (disk.entry() != entry || before != nearest(disk, 25)) return 1;
    for (unsigned u = 0; u < disk.size(); ++u)
        if (std::memcmp(graph.row(u), disk.row(u), graph.stride()) != 0) return 1;
    std::cout << "29 rows, three consumed source blocks, entry 19; resident and serialized rows and top-10 agree\n";
}
