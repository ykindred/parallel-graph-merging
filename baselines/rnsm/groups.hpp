#pragma once
#include <array>
#include <queue>
#include <utility>
#include <vector>

namespace rnsm {
using U = unsigned;
inline constexpr U self_count = 3;
using Near = std::vector<std::array<U, self_count>>;
using Reverse = std::vector<std::vector<U>>;

struct Group {
    U pivot;
    std::vector<U> followers;
};
inline Reverse invert(const Near &near) {
    const U n = near.size();
    std::vector<std::vector<U>> rev(n);
    for (U u = 0; u < n; ++u)
        for (U v : near[u])
            rev[v].push_back(u);
    return rev;
}

inline std::vector<Group> select_groups(const Reverse &rev) {
    const U n = rev.size();
    std::priority_queue<std::pair<U, U>> heap;
    for (U u = 0; u < n; ++u)
        heap.emplace(1 + rev[u].size(), u);
    std::vector<char> covered(n);
    std::vector<Group> groups;
    while (!heap.empty()) {
        auto [gain, u] = heap.top();
        heap.pop();
        if (covered[u])
            continue;
        U now = 1;
        for (U v : rev[u])
            now += !covered[v];
        if (now < gain) {
            heap.emplace(now, u);
            continue;
        }
        covered[u] = 1;
        Group g{u, {}};
        for (U v : rev[u])
            if (!covered[v]) {
                covered[v] = 1;
                g.followers.push_back(v);
            }
        groups.push_back(std::move(g));
    }
    return groups;
}
} // namespace rnsm
