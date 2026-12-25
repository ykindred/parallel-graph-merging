#pragma once
#include "common.hpp"
#include <omp.h>
#ifdef HMERGER
#include "hnswlib.h"
#include "extension.h"
float global_counter = 0;
#else
#include "hnswlib.h"
#endif
using Hnsw = hnswlib::HierarchicalNSW<float>;
class CountedSpace : public hnswlib::L2Space {
    size_t dim_;

  public:
    explicit CountedSpace(size_t d) : hnswlib::L2Space(d), dim_(d) {}
    hnswlib::DISTFUNC<float> get_dist_func() override {
        return std::getenv("GGM_DIAGNOSTIC_DISTANCES") && omp_get_max_threads() == 1 ? audit::distance : hnswlib::L2Space::get_dist_func();
    }
    void *get_dist_func_param() override {
        return &dim_;
    }
};
template <class H>
audit::Graph export_graph(H &h, const audit::Matrix &x, unsigned data_offset = 0,
                          unsigned label_bias = 0) {
    audit::Graph g;
    g.n = h.cur_element_count;
    g.d = x.d;
    g.M = h.M_;
    g.ef = h.ef_construction_;
    g.maxlevel = h.maxlevel_;
    g.entry = h.getExternalLabel(h.enterpoint_node_) - label_bias;
    g.levels.resize(g.n);
    g.adj.resize(g.maxlevel + 1, std::vector<std::vector<uint32_t>>(g.n));
    std::vector<uint8_t> seen(g.n, 0);
    for (unsigned i = 0; i < g.n; ++i) {
        unsigned u = h.getExternalLabel(i) - label_bias;
        if (u >= g.n || seen[u]++)
            throw std::runtime_error("external ID mapping");
        if (std::memcmp(h.getDataByInternalId(i), x[u + data_offset], x.d * 4))
            throw std::runtime_error("vector identity");
        g.levels[u] = h.element_levels_[i];
        for (unsigned l = 0; l <= g.levels[u]; ++l) {
            auto p = h.get_linklist_at_level(i, l);
            unsigned n = h.getListCount(p);
            auto ids = (hnswlib::tableint *)(p + 1);
            for (unsigned j = 0; j < n; ++j)
                g.adj[l][u].push_back(h.getExternalLabel(ids[j]) - label_bias);
        }
    }
    audit::validate(g);
    return g;
}
std::unique_ptr<Hnsw> import_graph(const audit::Graph &g, const audit::Matrix &x,
                                   CountedSpace &space, unsigned offset, unsigned bias) {
    auto h = std::make_unique<Hnsw>(&space, g.n, g.M, g.ef, 11);
    h->cur_element_count = g.n;
    h->maxlevel_ = g.maxlevel;
    h->enterpoint_node_ = g.entry;
    std::memset(h->data_level0_memory_, 0, size_t(g.n) * h->size_data_per_element_);
    for (unsigned u = 0; u < g.n; ++u)
        h->label_lookup_[u + bias] = u;
    const auto distance = space.get_dist_func();
    #pragma omp parallel for schedule(static) if(omp_get_max_threads() > 1)
    for (unsigned u = 0; u < g.n; ++u) {
        h->element_levels_[u] = g.levels[u];
        h->setExternalLabel(u, u + bias);
        std::memcpy(h->getDataByInternalId(u), x[u + offset], g.d * 4);
        if (g.levels[u]) {
            h->linkLists_[u] = (char *)std::calloc(1, h->size_links_per_element_ * g.levels[u] + 1);
#ifdef HMERGER
            h->dist_linkLists_[u] =
                (char *)std::calloc(1, h->size_dist_links_per_element_ * g.levels[u] + 1);
#endif
        }
        for (unsigned l = 0; l <= g.levels[u]; ++l) {
            auto p = h->get_linklist_at_level(u, l);
            h->setListCount(p, g.adj[l][u].size());
            auto ids = (hnswlib::tableint *)(p + 1);
            for (unsigned j = 0; j < g.adj[l][u].size(); ++j) {
                ids[j] = g.adj[l][u][j];
#ifdef HMERGER
                h->get_dist_at_level(u, l)[j] =
                    distance(x[u + offset], x[ids[j] + offset], space.get_dist_func_param());
#endif
            }
        }
    }
    return h;
}
