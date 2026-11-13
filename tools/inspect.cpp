#include "../src/internal.hpp"
#include <algorithm>
#include <iostream>
// Inspect the exact bottom-layer rows used for query measurements, including any repeated arcs.
int main(int argc, char **argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("usage: ggm_inspect INDEX.native ENTRY");
        auto index = ggm::IndexReader::load(argv[1], true);
        auto root = std::stoul(argv[2]);
        if (root >= index.size())
            throw std::invalid_argument("entry out of range");
        std::vector<bool> visited(index.size());
        std::vector<unsigned> pending{unsigned(root)}, seen(index.size(), UINT32_MAX);
        visited[root] = true;
        for (size_t i = 0; i < pending.size(); ++i) {
            auto row = index.row(pending[i]);
            for (unsigned j = 1; j <= row[0]; ++j) {
                unsigned v = row[j];
                if (!visited[v]) {
                    visited[v] = true;
                    pending.push_back(v);
                }
            }
        }
        uint64_t edges = 0, duplicates = 0, self = 0;
        unsigned maximum = 0;
        for (unsigned i = 0; i < index.size(); ++i) {
            auto row = index.row(i);
            maximum = std::max(maximum, row[0]);
            edges += row[0];
            for (unsigned j = 1; j <= row[0]; ++j) {
                auto v = row[j];
                duplicates += seen[v] == i;
                self += v == i;
                seen[v] = i;
            }
        }
        std::cout << "{\"nodes\":" << index.size() << ",\"edges\":" << edges
                  << ",\"maximum_degree\":" << maximum << ",\"entry\":" << root
                  << ",\"reachable_from_entry\":" << pending.size()
                  << ",\"duplicate_arcs\":" << duplicates << ",\"self_arcs\":" << self << "}\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
