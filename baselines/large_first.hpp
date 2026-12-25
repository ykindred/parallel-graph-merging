#pragma once
#include <algorithm>
#include <numeric>
#include <vector>

// Input position is the original shard ID. Equal-sized shards retain that order.
template <class Shards>
std::vector<unsigned> large_first_order(const Shards &shards) {
    std::vector<unsigned> order(shards.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
        return shards[a].size() > shards[b].size();
    });
    return order;
}
