#include "../src/internal.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
// Inspect the exact bottom-layer rows used for query measurements, including any repeated arcs.
int main(int argc, char **argv) {
    try {
        const bool full = argc >= 4 && std::string(argv[3]) == "--levels";
        const bool flat = argc == 4 && std::string(argv[3]) == "--flat";
        if (argc != 3 && !(full && (argc == 4 || argc == 5)) && !flat)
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
        if (flat && index.max_level() != 0)
            throw std::runtime_error("unexpected upper levels in flat output");
        if (full) {
            if (index.entry() != root)
                throw std::runtime_error("stored highest entry differs from protocol");
            std::vector<unsigned char> expected;
            if (argc == 5) {
                expected.resize(index.size());
                std::ifstream f(argv[4], std::ios::binary);
                if (!f.read(reinterpret_cast<char *>(expected.data()), expected.size()) ||
                    f.peek() != std::ifstream::traits_type::eof())
                    throw std::runtime_error("invalid shared level assignment");
            }
            const auto &tail = ggm::IndexBuilder::upper(index);
            std::vector<unsigned> counts(index.max_level() + 1), widths(counts.size());
            counts[0] = index.size();
            widths[0] = maximum;
            size_t pos = 0;
            for (unsigned u = 0; u < index.size(); ++u) {
                unsigned len;
                std::memcpy(&len, tail.data() + pos, 4);
                pos += 4;
                if (!expected.empty() && expected[u] != len / 132)
                    throw std::runtime_error("HNSW height differs for an individual label");
                for (unsigned l = 1; l <= len / 132; ++l) {
                    unsigned deg;
                    std::memcpy(&deg, tail.data() + pos, 4);
                    ++counts[l];
                    widths[l] = std::max(widths[l], deg & 65535);
                    pos += 132;
                }
            }
            if (pos != tail.size())
                throw std::runtime_error("incomplete upper rows");
            for (size_t l = 0; l < counts.size(); ++l)
                std::cout << "LAYER_CHECK " << l << ' ' << counts[l] << ' ' << widths[l] << '\n';
        }
        const auto zero = std::count(seen.begin(), seen.end(), UINT32_MAX);
        std::cout << "{\"nodes\":" << index.size() << ",\"edges\":" << edges
                  << ",\"zero_indegree\":" << zero
                  << ",\"mean_degree\":" << double(edges) / index.size()
                  << ",\"maximum_degree\":" << maximum << ",\"entry\":" << root
                  << ",\"reachable_from_entry\":" << pending.size()
                  << ",\"duplicate_arcs\":" << duplicates << ",\"self_arcs\":" << self << "}\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
