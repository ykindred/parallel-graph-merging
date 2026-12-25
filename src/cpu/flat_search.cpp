#include "flat_internal.hpp"
#include <algorithm>
#include <queue>
#include <stdexcept>
#include <utility>

namespace ggm::flat {
float squared_l2(const float *a, const float *b, unsigned dimension) {
    float sum = 0;
#pragma omp simd reduction(+ : sum)
    for (unsigned i = 0; i < dimension; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

std::vector<unsigned> SearchScratch::search(const Graph &g, const float *vectors,
                                            unsigned dimension, const float *query, unsigned k,
                                            unsigned budget) {
    if (!g.size() || !dimension || !vectors || !query || !k || k > budget || k > g.size())
        throw std::invalid_argument("invalid graph search dimensions or budget");
    if (marks_.size() != g.size() || ++epoch_ == 0) {
        marks_.assign(g.size(), 0);
        epoch_ = 1;
    }
    using Point = std::pair<float, unsigned>;
    std::priority_queue<Point> best;
    std::priority_queue<Point, std::vector<Point>, std::greater<Point>> frontier;
    auto visit = [&](unsigned v) {
        if (marks_[v] == epoch_)
            return;
        marks_[v] = epoch_;
        Point point{squared_l2(query, vectors + size_t(v) * dimension, dimension), v};
        if (best.size() < budget || point < best.top()) {
            best.push(point);
            frontier.push(point);
            if (best.size() > budget)
                best.pop();
        }
    };
    visit(g.entry());
    while (!frontier.empty()) {
        Point current = frontier.top();
        if (best.size() == budget && best.top() < current)
            break;
        frontier.pop();
        const auto *row = g.row(current.second);
        for (unsigned j = 1; j <= *row; ++j)
            visit(row[j]);
    }
    while (best.size() > k)
        best.pop();
    std::vector<unsigned> ids(best.size());
    for (size_t i = ids.size(); i > 0; --i) {
        ids[i - 1] = best.top().second;
        best.pop();
    }
    return ids;
}
} // namespace ggm::flat
