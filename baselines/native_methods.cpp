#include "native_adapter.hpp"
#include "pipnn/memory_api.hpp"
#include "rnsm/groups.hpp"
#include "rnsm/common_output.hpp"
#include "hnswlib.h"
#include <dlfcn.h>
#include <memory>
#include <omp.h>

namespace formal {
using Space = hnswlib::L2Space;
using H = hnswlib::HierarchicalNSW<float>;
using R = hnswlib::MergeHierarchicalNSW<float>;
using Hit = std::pair<float, U>;

template <class Row, class Vec>
std::unique_ptr<H> view(Space &s, U n, U dim, U entry, Row row, Vec vec) {
    auto h = std::make_unique<H>(&s, n, 32, 200);
    h->cur_element_count = n;
    h->maxlevel_ = 0;
    h->enterpoint_node_ = entry;
#pragma omp parallel for schedule(static)
    for (U u = 0; u < n; ++u) {
        auto r = row(u), dst = h->get_linklist0(u);
        std::fill_n(dst, 65, 0u);
        std::copy_n(r, r[0] + 1, dst);
        std::memcpy(h->getDataByInternalId(u), vec(u), size_t(dim) * 4);
        h->setExternalLabel(u, u);
    }
    return h;
}
template <class Publish> void discover(H &a, H &b, Publish publish) {
    const U n = a.cur_element_count;
    std::vector<std::vector<U>> near(n);
#pragma omp parallel for schedule(dynamic, 72)
    for (U u = 0; u < n; ++u) {
        auto candidates = a.Self_search(a.getDataByInternalId(u), std::min(3u, n), u);
        while (!candidates.empty()) {
            near[u].push_back(candidates.top().second);
            candidates.pop();
        }
    }
    rnsm::Reverse reverse(n);
    for (U u = 0; u < n; ++u)
        for (auto v : near[u])
            reverse[v].push_back(u);
    auto blocks = rnsm::select_groups(reverse);
#pragma omp parallel for schedule(dynamic, 72)
    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto &block = blocks[i];
        auto pivot = b.Global_merge(a.getDataByInternalId(block.pivot), 40);
        std::vector<U> eps;
        auto copy = pivot;
        while (!copy.empty()) {
            eps.push_back(copy.top().second);
            copy.pop();
        }
        publish(block.pivot, pivot);
        for (U u : block.followers)
            publish(u, b.Local_merge(a.getDataByInternalId(u), 10, eps));
    }
}
Index rnsm_layer(const Index &first, const Index &second, U cap, U entry) {
    // Run active-to-target search on the smaller side without changing the final physical labels.
    const bool swap = second.size() < first.size();
    const auto &a = swap ? second : first, &b = swap ? first : second;
    const U na = a.size(), n = first.size() + second.size();
    Space space(first.dimension());
    auto import = [&](const Index &g) {
        return view(
            space, g.size(), g.dimension(), g.entry(), [&](U u) { return g.row(u); },
            [&](U u) { return g.vector(u); });
    };
    auto src = import(a), target = import(b);
    R result(&space, n, 32, 40);
    initialize_full_result(result, *src, *target);
    result.M_ = cap / 2;
    result.maxM0_ = cap;
    discover(*src, *target, [&](U u, auto heap) {
        using Candidates = std::priority_queue<Hit, std::vector<Hit>, R::CompareByFirst>;
        Candidates candidates;
        while (!heap.empty()) {
            auto [d, v] = heap.top();
            heap.pop();
            candidates.emplace(d, na + v);
        }
        auto q = src->getDataByInternalId(u);
        {
            std::lock_guard<std::mutex> guard(result.link_list_locks_[u]);
            auto row = result.get_linklist0(u);
            for (U j = 1; j <= result.getListCount(row); ++j)
                candidates.emplace(result.fstdistfunc_(q, result.getDataByInternalId(row[j]),
                                                       result.dist_func_param_),
                                   row[j]);
        }
        result.Pruning_InterInsert(q, u, candidates, 0);
    });
    Index out = IndexBuilder::empty_layer0(n, first.dimension(), entry);
    auto id = [&](U v) { return IndexBuilder::external(v, na, n, swap); };
#pragma omp parallel for schedule(static)
    for (U u = 0; u < n; ++u) {
        auto row = result.get_linklist0(u);
        U remapped[64], k = result.getListCount(row);
        for (U j = 0; j < k; ++j)
            remapped[j] = id(row[j + 1]);
        write_record(out, id(u), reinterpret_cast<const float *>(result.getDataByInternalId(u)),
                     remapped, k);
    }
    return out;
}
Rows rnsm_flat(const ggm::flat::Graph &first, const ggm::flat::Graph &second,
               const std::vector<float> &x, U dim, const ggm::flat::Config &cfg) {
    const bool swap = second.size() < first.size();
    const auto &a = swap ? second : first, &b = swap ? first : second;
    const U ao = swap ? first.size() : 0, bo = swap ? 0 : first.size();
    Space space(dim);
    auto vec = [&](U u) { return x.data() + size_t(u) * dim; };
    auto import = [&](const auto &g, U off) {
        return view(
            space, g.size(), dim, g.entry(), [&](U u) { return g.row(u); },
            [&](U u) { return vec(off + u); });
    };
    if (a.max_degree() > 64 || b.max_degree() > 64)
        throw std::invalid_argument("excess input degree");
    auto source = import(a, ao), target = import(b, bo);
    Rows rows(first.size() + second.size());
    for (auto [graph, off] : {std::make_pair(&a, ao), std::make_pair(&b, bo)}) {
        for (U u = 0; u < graph->size(); ++u) {
            auto r = graph->row(u);
            for (U j = 1; j <= r[0]; ++j)
                rows[off + u].push_back(off + r[j]);
        }
    }
    std::vector<std::mutex> locks(rows.size());
    auto forward_cfg = cfg;
    forward_cfg.degree = std::min(32u, cfg.degree);
    discover(*source, *target, [&](U local, auto heap) {
        U u = ao + local;
        std::vector<U> chosen;
        {
            std::lock_guard<std::mutex> guard(locks[u]);
            chosen = rows[u];
            while (!heap.empty()) {
                chosen.push_back(bo + heap.top().second);
                heap.pop();
            }
            ggm::flat::prune(chosen, u, x.data(), dim, forward_cfg, false);
            rows[u] = chosen;
        }
        for (U v : chosen) {
            std::lock_guard<std::mutex> guard(locks[v]);
            auto &row = rows[v];
            if (std::find(row.begin(), row.end(), u) != row.end())
                continue;
            row.push_back(u);
            if (row.size() > cfg.degree)
                ggm::flat::prune(row, v, x.data(), dim, cfg, true);
        }
    });
    // Native NSG connectivity edges may take source rows above R. Discovery uses
    // the full input rows. Apply the same overflow rule to any surviving wide row.
    if (a.max_degree() > cfg.degree || b.max_degree() > cfg.degree) {
#pragma omp parallel for schedule(static)
        for (U u = 0; u < rows.size(); ++u) {
            if (rows[u].size() > cfg.degree)
                ggm::flat::prune(rows[u], u, x.data(), dim, cfg, true);
        }
    }
    return rows;
}
void pipnn_layer(Index &out, U degree, const PipOptions &options) {
    static void *library = []() {
        const char *path = std::getenv("GGM_PIPNN_LIBRARY");
        void *h = dlopen(path ? path : "libggm_pipnn.so", RTLD_NOW | RTLD_LOCAL);
        if (!h)
            throw std::runtime_error(dlerror());
        return h;
    }();
    static auto build =
        reinterpret_cast<decltype(&pgim_pipnn_build_v2)>(dlsym(library, "pgim_pipnn_build_v2"));
    if (!build)
        throw std::runtime_error("PiPNN memory interface unavailable");
    build({out.size(), out.dimension(), degree, options, &out,
           [](void *g, U i) { return static_cast<Index *>(g)->vector(i); },
           [](void *g, U i, const U *neighbors, U n) {
               auto *r = IndexBuilder::mutable_row(*static_cast<Index *>(g), i);
               r[0] = n;
               if (n)
                   std::copy_n(neighbors, n, r + 1);
           }});
}
} // namespace formal
