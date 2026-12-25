#pragma once
#include "hnswlib.h"
#include <fstream>
#include <cmath>
using Edges = std::vector<std::pair<unsigned, unsigned>>;

static Edges official_plan(unsigned k, const std::string &file, unsigned max_degree,
                           unsigned max_diameter) {
    Edges edges;
    if (file.empty()) {
        unweighted_graph_order(k, edges);
    } else {
        std::ifstream input(file, std::ios::binary);
        std::vector<float> row(k), matrix(size_t(k) * k);
        if (!input)
            throw std::runtime_error("cannot open official weighted order");
        for (unsigned i = 0; i < k; ++i) {
            unsigned dim = 0;
            input.read(reinterpret_cast<char *>(&dim), sizeof(dim));
            if (dim != k || !input.read(reinterpret_cast<char *>(row.data()), k * sizeof(float)))
                throw std::runtime_error("expected a square fvecs operation matrix");
            std::copy(row.begin(), row.end(), matrix.begin() + size_t(i) * k);
        }
        if (input.peek() != std::ifstream::traits_type::eof())
            throw std::runtime_error("unexpected extra order rows");
        // The pinned weighted-graph executor visits the nonzero upper triangle in this order.
        for (unsigned i = 0; i < k; ++i)
            for (unsigned j = i; j < k; ++j) {
                float v = matrix[size_t(i) * k + j];
                if (!std::isfinite(v) || v < 0 || (i == j && v != 0) ||
                    v != matrix[size_t(j) * k + i])
                    throw std::runtime_error("invalid weighted operation matrix");
                if (v != 0)
                    edges.emplace_back(i, j);
            }
    }
    std::vector<std::vector<unsigned>> adjacent(k);
    for (auto [i, j] : edges) {
        adjacent[i].push_back(j);
        adjacent[j].push_back(i);
    }
    for (unsigned start = 0; start < k; ++start) {
        if (adjacent[start].size() > max_degree)
            throw std::runtime_error("MOS degree bound not met");
        std::vector<unsigned> distance(k, UINT32_MAX), queue{start};
        distance[start] = 0;
        for (size_t i = 0; i < queue.size(); ++i)
            for (unsigned v : adjacent[queue[i]])
                if (distance[v] == UINT32_MAX) {
                    distance[v] = distance[queue[i]] + 1;
                    queue.push_back(v);
                }
        if (queue.size() != k || *std::max_element(distance.begin(), distance.end()) > max_diameter)
            throw std::runtime_error("MOS connectivity or diameter bound not met");
    }
    return edges;
}
