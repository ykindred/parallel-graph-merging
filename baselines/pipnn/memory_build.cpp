#include "memory_api.hpp"
#include "algorithms/utils/euclidian_point.h"
#include "algorithms/utils/point_range.h"
#include "algorithms/PipNN/pipnn.h"

namespace {
struct Source {
    PipInput input;
    size_t size() const {
        return input.n;
    }
    const float *operator[](size_t i) const {
        return input.vector_at(input.context, i);
    }
};
} // namespace
extern "C" void pgim_pipnn_build_v2(PipInput input) {
    using namespace parlayANN;
    using Point = Euclidian_Point<float>;
    using Points = PointRange<Point>;
    const auto &p = input.options;
    if (!input.n || !input.dimension || !input.degree || input.degree > 64 || !p.leaf_k)
        throw std::invalid_argument("invalid PiPNN in-memory configuration");
    if (input.n == 1) {
        input.put_row(input.context, 0, nullptr, 0);
        return;
    }
    Points points(Source{input}, Point::parameters(input.dimension));
    Graph<unsigned> graph;
    pipnn_index<Point, Points, unsigned> index;
    char name[] = "pipnn";
    char *argv[] = {name};
    commandLine args(1, argv, "pipnn");
    auto fanout = std::to_string(p.first) + "," + std::to_string(p.second);
    index.build_index(graph, args, points, p.clusters, p.capacity, std::min(p.leaf_k, input.n - 1),
                      true, true, p.alpha, input.degree, p.leaders, p.budget, p.per_level,
                      p.fraction, fanout, p.hash_bits, p.table_size, false, p.fixed_leaders);
    parlay::parallel_for(0, input.n, [&](size_t u) {
        auto row = graph[u];
        std::array<unsigned, 64> ids;
        if (row.size() > ids.size())
            throw std::runtime_error("PiPNN output degree overflow");
        for (size_t j = 0; j < row.size(); ++j)
            ids[j] = row[j];
        input.put_row(input.context, u, ids.data(), row.size());
    });
}
