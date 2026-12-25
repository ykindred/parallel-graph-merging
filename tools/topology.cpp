// Exp.13 structural analysis. All indexing of concatenated edge arrays is 64-bit.
#include "../src/internal.hpp"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using U = uint32_t;
using Q = uint64_t;
constexpr U absent = UINT32_MAX;

struct Graph {
    std::vector<Q> offsets{0};
    std::vector<U> edges;
    Q self = 0, invalid = 0, duplicates = 0;
    U largest = 0;
    auto begin(U u) const {
        return edges.begin() + offsets[u];
    }
    auto end(U u) const {
        return edges.begin() + offsets[u + 1];
    }
    bool has(U u, U v) const {
        return std::binary_search(begin(u), end(u), v);
    }
};

template <class T> T read(std::istream &file) {
    T value;
    if (!file.read(reinterpret_cast<char *>(&value), sizeof value))
        throw std::runtime_error("truncated graph");
    return value;
}

// Native HNSW uses dense external labels. CAGRA rows have fixed degree 64.
Graph load(const std::string &kind, const std::string &file, U n) {
    Graph g;
    g.offsets.reserve(size_t(n) + 1);
    auto row = [&](U u, const U *data, U k) {
        if (k > 64)
            throw std::runtime_error("degree exceeds adapter capacity");
        const size_t start = g.edges.size();
        g.edges.insert(g.edges.end(), data, data + k);
        auto first = g.edges.begin() + start;
        std::sort(first, g.edges.end());
        for (auto p = first; p != g.edges.end(); ++p) {
            g.invalid += *p >= n;
            g.self += *p == u;
            g.duplicates += p != first && *p == p[-1];
        }
        g.largest = std::max(g.largest, k);
        g.offsets.push_back(g.edges.size());
    };
    if (kind == "native") {
        auto idx = ggm::IndexReader::load(file, true);
        if (idx.size() != n)
            throw std::runtime_error("native node count differs");
        for (U u = 0; u < n; ++u) {
            auto r = idx.row(u);
            row(u, r + 1, r[0]);
        }
    } else {
        std::ifstream in(file, std::ios::binary);
        if (!in)
            throw std::runtime_error("could not open adjacency: " + file);
        if (kind == "rows") {
            if (read<U>(in) != n)
                throw std::runtime_error("snapshot node count differs");
        } else if (kind == "nsg")
            in.seekg(8);
        else if (kind == "vamana")
            in.seekg(24);
        else if (kind != "cagra")
            throw std::runtime_error("unknown graph format");
        for (U u = 0; u < n; ++u) {
            U k = kind == "cagra" ? 64 : read<U>(in), r[64];
            if (k > 64 || !in.read(reinterpret_cast<char *>(r), size_t(k) * 4))
                throw std::runtime_error("invalid row");
            row(u, r, k);
        }
        if (in.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("trailing graph rows");
    }
    return g;
}

void materialize_snapshot(const std::string &snapshot, const std::string &input,
                          const std::string &output) {
    if (std::filesystem::exists(output))
        throw std::runtime_error("snapshot output exists");
    auto index = ggm::Index::load(input);
    if (index.max_level() != 0)
        throw std::runtime_error("expected a Layer-0 snapshot");
    std::ifstream in(snapshot, std::ios::binary);
    if (read<U>(in) != index.size())
        throw std::runtime_error("snapshot and vector count differ");
    for (U u = 0; u < index.size(); ++u) {
        U k = read<U>(in);
        auto *row = ggm::IndexBuilder::mutable_row(index, u);
        if (k > 64 || !in.read(reinterpret_cast<char *>(row + 1), k * 4))
            throw std::runtime_error("invalid snapshot");
        row[0] = k;
        std::fill(row + 1 + k, row + 65, 0u);
        for (U j = 1; j <= k; ++j)
            if (row[j] >= index.size() || row[j] == u ||
                std::find(row + 1, row + j, row[j]) != row + j)
                throw std::runtime_error("invalid snapshot edge");
    }
    if (in.peek() != EOF)
        throw std::runtime_error("trailing snapshot rows");
    index.save(output);
}

int main(int argc, char **argv) {
    try {
        if (argc == 5 && std::string(argv[1]) == "materialize") {
            materialize_snapshot(argv[2], argv[3], argv[4]);
            return 0;
        }
        if (argc < 10 || (argc - 8) % 2)
            throw std::invalid_argument("KIND FILE N ENTRY OUTPUT_TO_LAYOUT_MAP|- SOURCE_KIND "
                                        "ENTRY_CANONICAL n1 source1 [n2 source2 ...]");
        const U n = std::stoul(argv[3]), entry = std::stoul(argv[4]);
        if (!n || entry >= n)
            throw std::invalid_argument("invalid entry");
        auto graph = load(argv[1], argv[2], n);
        if (graph.invalid)
            throw std::invalid_argument("out-of-range output IDs: " +
                                        std::to_string(graph.invalid));
        std::vector<U> to_layout;
        if (std::string(argv[5]) != "-") {
            std::ifstream f(argv[5], std::ios::binary);
            to_layout.resize(n);
            std::vector<bool> seen(n);
            if (!f.read(reinterpret_cast<char *>(to_layout.data()), size_t(n) * 4) ||
                f.peek() != EOF)
                throw std::runtime_error("wrong mapping size");
            for (U x : to_layout) {
                if (x >= n || seen[x])
                    throw std::runtime_error("not a permutation");
                seen[x] = true;
            }
        }
        auto physical = [&](U u) { return to_layout.empty() ? u : to_layout[u]; };
        U start = 0;
        std::vector<U> owner(n), offsets;
        std::vector<Graph> shards;
        Q original = 0, kept = 0, cross = 0, reciprocal = 0, zero_out = 0;
        for (int i = 8; i < argc; i += 2) {
            U count = std::stoul(argv[i]);
            if (!count || count > n - start)
                throw std::runtime_error("invalid shard bounds");
            offsets.push_back(start);
            std::fill_n(owner.begin() + start, count, U(shards.size()));
            shards.push_back(load(argv[6], argv[i + 1], count));
            original += shards.back().edges.size();
            start += count;
        }
        if (start != n)
            throw std::runtime_error("shards do not cover output");
        std::vector<bool> incoming(n);
        for (U u = 0; u < n; ++u) {
            const U x = physical(u), s = owner[x];
            zero_out += graph.begin(u) == graph.end(u);
            for (auto p = graph.begin(u); p != graph.end(u); ++p) {
                U v = *p, y = physical(v);
                incoming[v] = true;
                reciprocal += graph.has(v, u);
                if (owner[y] != s)
                    ++cross;
                else
                    kept += shards[s].has(x - offsets[s], y - offsets[s]);
            }
        }
        shards.clear();
        // Iterative Tarjan. Starting the first DFS at the query entry also gives exact
        // reachability.
        std::vector<U> date(n, absent), low(n), stack;
        std::vector<bool> active(n);
        struct Frame {
            U u;
            Q next;
        };
        std::vector<Frame> dfs;
        U clock = 0, reachable = 0, largest = 0, entry_scc = 0;
        auto discover = [&](U u) {
            date[u] = low[u] = clock++;
            stack.push_back(u);
            active[u] = true;
            dfs.push_back({u, graph.offsets[u]});
        };
        for (Q z = 0; z <= n; ++z) {
            U root = z ? U(z - 1) : entry;
            if (date[root] != absent)
                continue;
            discover(root);
            while (!dfs.empty()) {
                auto &f = dfs.back();
                U u = f.u;
                if (f.next < graph.offsets[u + 1]) {
                    U v = graph.edges[f.next++];
                    if (date[v] == absent)
                        discover(v);
                    else if (active[v])
                        low[u] = std::min(low[u], date[v]);
                    continue;
                }
                if (low[u] == date[u]) {
                    U count = 0, v;
                    bool has_entry = false;
                    do {
                        v = stack.back();
                        stack.pop_back();
                        active[v] = false;
                        has_entry |= v == entry;
                        ++count;
                    } while (v != u);
                    largest = std::max(largest, count);
                    if (has_entry)
                        entry_scc = count;
                }
                dfs.pop_back();
                if (!dfs.empty())
                    low[dfs.back().u] = std::min(low[dfs.back().u], low[u]);
            }
            if (!z)
                reachable = clock;
        }
        Q edges = graph.edges.size();
        std::cout << "{\"nodes\":" << n << ",\"edges\":" << edges
                  << ",\"mean_degree\":" << double(edges) / n
                  << ",\"maximum_degree\":" << graph.largest << ",\"source_edges\":" << original
                  << ",\"retained\":" << kept << ",\"new_intra\":" << edges - kept - cross
                  << ",\"cross\":" << cross << ",\"reciprocal\":" << reciprocal
                  << ",\"zero_indegree\":" << std::count(incoming.begin(), incoming.end(), false)
                  << ",\"zero_outdegree\":" << zero_out << ",\"self_arcs\":" << graph.self
                  << ",\"duplicate_arcs\":" << graph.duplicates << ",\"invalid\":" << graph.invalid
                  << ",\"entry_canonical\":" << std::stoul(argv[7])
                  << ",\"reachable_from_entry\":" << reachable << ",\"largest_scc\":" << largest
                  << ",\"entry_scc\":" << entry_scc << "}\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
