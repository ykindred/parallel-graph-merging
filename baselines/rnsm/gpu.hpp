#pragma once
#include "gpu_api.hpp"
void gpu_cross(H &a, const std::vector<Group> &groups, const std::vector<U> &land,
               std::vector<std::vector<P>> &cross, Times &tm) {
    auto start = Clock::now();
    std::vector<U> pivots, followers, parent;
    for (auto &g : groups) {
        pivots.push_back(g.pivot);
        for (U u : g.followers) {
            followers.push_back(u);
            parent.push_back(g.pivot);
        }
    }
    U n = a.cur_element_count;
    std::vector<U> out(size_t(n) * 40);
    std::vector<float> distances(size_t(n) * 40);
    rn_cross(pivots.data(), land.data(), pivots.size(), followers.data(), parent.data(),
             followers.size(), out.data(), distances.data(), true);
    {
        std::vector<char> isp(n);
        for (U u : pivots)
            isp[u] = 1;
#pragma omp parallel for schedule(static)
        for (U u = 0; u < n; ++u) {
            U k = isp[u] ? 40 : 10;
            cross[u].resize(k);
            for (U j = 0; j < k; ++j)
                cross[u][j] = {distances[u * 40 + j], out[u * 40 + j]};
        }
    }
    tm.search = secs(start);
    rn_release();
}
