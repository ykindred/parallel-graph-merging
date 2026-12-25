#pragma once
#include "diagnostics.hpp"
#ifdef GGM_FORMAL_DIAGNOSTICS
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
namespace ggm_diag {
// Packed degree-prefixed rows in physical output ID order, including isolated rows.
template <class Row> void snapshot(const char *name, uint32_t n, Row row) {
    const char *dir = std::getenv("GGM_SNAPSHOTS");
    if (!dir)
        return;
    auto path = std::filesystem::path(dir) / (std::string(name) + ".rows");
    if (std::filesystem::exists(path))
        throw std::runtime_error("duplicate diagnostic snapshot");
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(&n), sizeof n);
    for (uint32_t u = 0; u < n; ++u) {
        std::array<uint32_t, 65> out{};
        row(u, [&](uint32_t v) {
            if (v >= n || out[0] >= 64)
                throw std::runtime_error("invalid diagnostic row");
            out[++out[0]] = v;
        });
        file.write(reinterpret_cast<const char *>(out.data()), (out[0] + 1) * sizeof(uint32_t));
    }
    file.close();
    if (!file)
        throw std::runtime_error("incomplete diagnostic snapshot");
}
template <class Graph> void graph_snapshot(const char *name, const Graph &graph) {
    snapshot(name, graph.size(), [&](uint32_t u, auto emit) {
        auto row = graph.row(u);
        for (unsigned j = 1; j <= row[0]; ++j)
            emit(row[j]);
    });
}
} // namespace ggm_diag
#define GGM_SNAPSHOT(...) ::ggm_diag::snapshot(__VA_ARGS__)
#define GGM_GRAPH_SNAPSHOT(...) ::ggm_diag::graph_snapshot(__VA_ARGS__)
#else
#define GGM_SNAPSHOT(...) ((void)0)
#define GGM_GRAPH_SNAPSHOT(...) ((void)0)
#endif
