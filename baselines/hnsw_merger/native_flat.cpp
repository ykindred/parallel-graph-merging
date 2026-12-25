#include "../adapters/hnsw_adapter.hpp"
#include "../../src/core_memory.hpp"
#include "../../src/cpu/flat_internal.hpp"
#include "../../tools/vecs.hpp"
#include <mutex>

int main(int argc, char **argv) {
    try {
        if (argc != 7 || (std::string(argv[1]) != "nsg" && std::string(argv[1]) != "vamana"))
            throw std::invalid_argument("KIND THREADS BASE.fvecs FIRST.graph SECOND.graph OUTPUT");
        if (std::getenv("GGM_DIAGNOSTIC_DISTANCES") || std::filesystem::exists(argv[6]))
            throw std::invalid_argument("expected production kernel and a fresh output");
        using namespace ggm::flat;
        Config cfg(std::string(argv[1]) == "nsg" ? Kind::nsg : Kind::vamana);
        unsigned threads = parse(argv[2]);
        if (!threads || threads > 1024)
            throw std::invalid_argument("invalid thread count");
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
        auto x = read_matrix<float>(argv[3]);
        auto first = Graph::load(argv[4], cfg.kind), second = Graph::load(argv[5], cfg.kind);
        if (uint64_t(first.size()) + second.size() != x.rows || x.rows > INT32_MAX ||
            (cfg.kind == Kind::vamana && (first.max_degree() > cfg.degree || second.max_degree() > cfg.degree)))
            throw std::invalid_argument("incompatible native input");
        ggm_measure::CoreMemory memory;
        const auto start = audit::Clock::now();
        auto a = first.without_redundant_edges(), b = second.without_redundant_edges();
        const bool swap = b.size() < a.size();
        const auto &source = swap ? b : a, &target = swap ? a : b;
        const U from = swap ? a.size() : 0, to = swap ? 0 : a.size();
        auto vec = [&](unsigned i) { return x.data.data() + size_t(i) * x.width; };
        CountedSpace space(x.width);
        // Native NSG connectivity edges may exceed the construction degree. Preserve them during search.
        const size_t search_m = std::max<size_t>(32, (size_t(target.max_degree()) + 1) / 2);
        Hnsw h(&space, target.size(), search_m, 200);
        if (target.max_degree() > h.maxM0_)
            throw std::invalid_argument("native target exceeds temporary search capacity");
        h.cur_element_count = target.size();
        h.maxlevel_ = 0;
        h.enterpoint_node_ = target.entry();
        Rows rows(x.rows);
        for (auto [g, offset] : {std::make_pair(&source, from), std::make_pair(&target, to)}) {
#pragma omp parallel for schedule(static)
            for (U i = 0; i < g->size(); ++i) {
                const auto *r = g->row(i);
                auto &row = rows[offset + i];
                for (U j = 1; j <= r[0]; ++j)
                    row.push_back(offset + r[j]);
                if (g == &target) {
                    std::fill_n(h.get_linklist0(i), h.maxM0_ + 1, 0U);
                    std::copy_n(r, r[0] + 1, h.get_linklist0(i));
                    std::memcpy(h.getDataByInternalId(i), vec(to + i), size_t(x.width) * 4);
                }
            }
        }
        Rows incoming(target.size());
        std::vector<std::mutex> locks(target.size());
        const auto kernel_start = audit::Clock::now();
#pragma omp parallel for schedule(dynamic, 64)
        for (U i = 0; i < source.size(); ++i) {
            using Hit = std::pair<float, U>;
            std::priority_queue<Hit, std::vector<Hit>, Hnsw::CompareByFirst> candidates;
            U entry = UINT32_MAX;
            h.search2Layer(vec(from + i), entry, 0, 0, 4, &candidates, 0);
            auto &row = rows[from + i];
            while (!candidates.empty()) {
                U v = candidates.top().second;
                candidates.pop();
                row.push_back(to + v);
                std::lock_guard<std::mutex> guard(locks[v]);
                incoming[v].push_back(from + i);
            }
            if (row.size() > cfg.degree)
                prune(row, from + i, x.data.data(), x.width, cfg, false);
        }
#pragma omp parallel for schedule(dynamic, 64)
        for (U i = 0; i < target.size(); ++i) {
            auto &row = rows[to + i];
            row.insert(row.end(), incoming[i].begin(), incoming[i].end());
            if (row.size() > cfg.degree)
                prune(row, to + i, x.data.data(), x.width, cfg, true);
        }
        double kernel = audit::seconds(kernel_start);
        U entry = centroid_entry(x.data.data(), x.rows, x.width);
        Stats stats;
        connect(rows, entry, cfg.degree, x.data.data(), x.width, stats);
        auto out = Graph::from_rows(entry, rows);
        double core = audit::seconds(start);
        memory.finish();
        out.save(argv[6], cfg.kind);
        std::cout << std::setprecision(15) << "NATIVE_CORE " << core << "\nHM_NATIVE_KERNEL "
                  << kernel << "\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
