#include "../../src/core_memory.hpp"
#include "common.hpp"
#include "fgim_output.hpp"
#include <limits>
#include "mgraph.h"
std::string output_dir;
unsigned dims;
std::vector<uint32_t> final_levels;
class CountOracle : public IndexOracle<float> {
    const Matrix<float> *m_;
    float calc(const float *a, const float *b) const {
        ++audit::total;
        ++audit::bins[audit::bucket];
        graph::instrumentation::record_distance();
        return std::sqrt(audit::squared(a, b, m_->dim()));
    }

  public:
    explicit CountOracle(const Matrix<float> &m) : m_(&m) {}
    unsigned size() const override {
        return m_->size();
    }
    unsigned dim() const override {
        return m_->dim();
    }
    void reset(const Matrix<float> &m) override {
        m_ = &m;
    }
    float *operator[](unsigned i) const override {
        return const_cast<float *>((*m_)[i]);
    }
    float operator()(unsigned a, unsigned b) const override {
        return calc((*m_)[a], (*m_)[b]);
    }
    float operator()(unsigned a, const float *b) const override {
        return calc((*m_)[a], b);
    }
    float operator()(const float *a, const float *b) const override {
        return calc(a, b);
    }
};
audit::Graph convert(HGraph &h, unsigned entry, const std::vector<uint32_t> &levels,
                     uint64_t *duplicate_count = nullptr) {
    audit::Graph g;
    g.n = h[0].size();
    g.d = dims;
    g.M = 32;
    g.ef = 200;
    g.entry = entry;
    g.maxlevel = h.size() - 1;
    g.levels = levels;
    g.adj.resize(h.size(), std::vector<std::vector<uint32_t>>(g.n));
    for (unsigned l = 0; l < h.size(); ++l) {
        std::vector<uint32_t> seen;
        if (duplicate_count) seen.assign(g.n, std::numeric_limits<uint32_t>::max());
        for (unsigned u = 0; u < g.n; ++u) {
            const auto &neighbors = h[l][u].candidates_;
            auto &row = g.adj[l][u];
            if (duplicate_count) {
                fgim_output::copy_distinct(neighbors, u, seen, row);
                *duplicate_count += neighbors.size() - row.size();
            } else {
                for (const auto &v : neighbors) row.push_back(v.id);
            }
        }
    }
    return g;
}
void fgim_levels(const std::vector<uint32_t> &v) {
    final_levels = v;
}
class Source : public hnsw::HNSW {
  public:
    Source(DatasetPtr &d, const audit::Graph &g) : hnsw::HNSW(d, 32, 200) {
        if (std::getenv("GGM_DIAGNOSTIC_DISTANCES") && omp_get_max_threads() == 1) oracle_ = std::make_shared<CountOracle>(d->getBase());
        else oracle_ = d->getOracle();
        graph_.clear();
        graph_.resize(g.maxlevel + 1, Graph(g.n));
        levels_ = g.levels;
        max_level_ = cur_max_level_ = g.maxlevel;
        enter_point_ = g.entry;
        cur_size_ = g.n;
        for (unsigned l = 0; l <= g.maxlevel; ++l)
            #pragma omp parallel for schedule(static) if(omp_get_max_threads() > 1)
            for (unsigned u = 0; u < g.n; ++u)
                for (auto v : g.adj[l][u])
                    graph_[l][u].candidates_.emplace_back(v, (*oracle_)(u, v), false);
        flatten_graph_ = FlattenHGraph(graph_);
        built_ = true;
    }
};
class Merged : public MGraph {
  public:
    explicit Merged(DatasetPtr &d, unsigned cap) : MGraph(d, 32, 200, .3) {
        start_iter_ = 0;
        if (std::getenv("GGM_DIAGNOSTIC_DISTANCES") && omp_get_max_threads() == 1) oracle_ = std::make_shared<CountOracle>(d->getBase());
        else oracle_ = d->getOracle();
        if (cap)
            set_max_refinement_iterations(cap);
    }
};
#ifndef FGIM_INPUTS
#define FGIM_INPUTS 2
#endif

int main(int argc, char **argv) {
    try {
        if (argc < 4)
            throw std::runtime_error("DATA SOURCES OUT [ITER_CAP]");
        const bool formal = argc == 5 && std::string(argv[4]) == "--formal";
        std::cout << std::setprecision(12);
        omp_set_dynamic(0);
        if (!std::getenv("OMP_NUM_THREADS")) omp_set_num_threads(1);
        std::srand(2024);
        Log::setVerbose(false);
        std::string data = argv[1], sources = argv[2];
        output_dir = argv[3];
        if (!std::filesystem::create_directory(output_dir))
            throw std::runtime_error("output exists");
        audit::marker(output_dir, "load");
        auto begin = audit::Clock::now();
        auto d = Dataset::getInstance(data + "/base.fvecs", data + "/queries.fvecs",
                                      data + "/truth.ivecs", DISTANCE::L2);
        dims = d->getBase().dim();
        double adaptation_s = 0;
        std::vector<IndexPtr> ss;
        for (unsigned i = 0; i < FGIM_INPUTS; ++i) {
            auto g = audit::read(sources + "/source" + std::to_string(i) + ".cgraph");
            auto sd =
                Dataset::getInstance(data + "/shard" + std::to_string(i) + ".fvecs", DISTANCE::L2);
            if (g.maxlevel != 0 || g.M != 32) throw std::runtime_error("expected M32 Layer-0 input");
            ggm_measure::CoreMemory input_memory;
            const auto adapt = audit::Clock::now();
            auto s = std::make_shared<Source>(sd, g);
            adaptation_s += audit::seconds(adapt);
            input_memory.finish();
            if (!formal) {
                auto gg = convert(s->extractHGraph(), s->enter_point_, g.levels);
                audit::validate(gg);
                audit::save(gg, output_dir + "/verified_source" + std::to_string(i) + ".cgraph");
            }
            ss.push_back(s);
        }
        double load_s = audit::seconds(begin);
        uint64_t load_ndc = audit::total, input_rss = audit::rss();
        audit::reset();
        audit::marker(output_dir, "merge");
        ggm_measure::CoreMemory merging;
        auto start = audit::Clock::now();
        Merged m(d, argc > 4 && !formal ? std::stoi(argv[4]) : 0);
        m.Combine(ss);
        double sec = audit::seconds(start);
        merging.finish();
        audit::mark("done", 0);
        audit::marker(output_dir, "serialize");
        ggm_measure::CoreMemory exporting;
        start = audit::Clock::now();
        uint64_t duplicate_entries = 0;
        auto g = convert(m.extractHGraph(), m.enter_point_, final_levels, &duplicate_entries);
        const double output_adaptation = formal ? audit::seconds(start) : 0.0;
        exporting.finish();
        std::cout << "AUDIT_FGIM duplicate_entries_removed=" << duplicate_entries << std::endl;
        audit::validate(g);
        audit::save(g, output_dir + "/merged.cgraph");
        if (!formal) graph::saveHGraph(m.extractHGraph(), output_dir + "/merged.native");
        double serial = audit::seconds(start);
        audit::cost(output_dir, load_s - adaptation_s, load_ndc, sec, input_rss, serial - output_adaptation, adaptation_s + output_adaptation);
        audit::marker(output_dir, "done");
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
