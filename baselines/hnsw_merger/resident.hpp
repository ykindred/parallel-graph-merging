#pragma once
#include "../../src/core_memory.hpp"
#include "../rnsm/common_output.hpp"
#include "ggm/merge.hpp"
#include "mos.hpp"
#include "../large_first.hpp"
#include "full.hpp"
#include <charconv>
#include <climits>
#include <set>
#include <sys/resource.h>

namespace hm {
using Graph = std::unique_ptr<Hnsw>;

inline unsigned number(const std::string &value, const char *name) {
    unsigned n;
    const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), n);
    if (ec != std::errc{} || end != value.data() + value.size())
        throw std::invalid_argument(std::string("invalid ") + name);
    return n;
}

struct Options {
    std::string mode, matrix;
    unsigned threads, entry, lambda = 4, degree = UINT32_MAX, diameter = 2;
    bool adaptive, external_reported = false;
    double external_seconds = 0;
    std::filesystem::path output;
    std::vector<std::filesystem::path> inputs;
};

inline Options options(int argc, char **argv) {
    Options o{};
    o.mode = argv[1];
    const bool mos = o.mode == "mos";
    o.adaptive = o.mode == "large-first";
    int i = 2;
    while (i < argc && std::string(argv[i]).rfind("--", 0) == 0) {
        const std::string key = argv[i++];
        if (key == "--require-uncounted") {
#ifndef HNSW_MERGER_DISABLE_GLOBAL_DISTANCE_COUNTER
            throw std::invalid_argument("formal timing requires the distance counter to be off");
#endif
            if (std::getenv("GGM_DIAGNOSTIC_DISTANCES"))
                throw std::invalid_argument(
                    "formal timing requires the production distance kernel");
            continue;
        }
        if (i == argc)
            throw std::invalid_argument("missing value for " + key);
        const std::string v = argv[i++];
        if (key == "--lambda") {
            o.adaptive = v == "adaptive" && o.mode == "large-first";
            if (!o.adaptive)
                o.lambda = number(v, "lambda");
        } else if (mos && key == "--weighted-order") {
            o.matrix = v;
        } else if (mos && key == "--max-degree") {
            o.degree = number(v, "maximum MOS degree");
        } else if (mos && key == "--max-diameter") {
            o.diameter = number(v, "maximum MOS diameter");
        } else if (mos && key == "--planning-seconds") {
            size_t end;
            o.external_seconds = std::stod(v, &end);
            if (end != v.size() || !std::isfinite(o.external_seconds) || o.external_seconds < 0)
                throw std::invalid_argument("invalid planning time");
            o.external_reported = true;
        } else
            throw std::invalid_argument("unknown option for " + o.mode + ": " + key);
    }
    if (argc - i < 5 || ((o.mode == "dual" || o.mode == "full") && argc - i != 5))
        throw std::invalid_argument("expected MODE [OPTIONS] THREADS ENTRY OUTPUT SHARD SHARD ...");
    o.threads = number(argv[i++], "thread count");
    o.entry = number(argv[i++], "global entry label");
    o.output = argv[i++];
    while (i < argc)
        o.inputs.emplace_back(argv[i++]);
    if (o.threads < 1 || o.threads > 1024 || o.lambda < 1 || o.lambda > 32 || !o.degree ||
        !o.diameter || (o.external_reported && o.matrix.empty()))
        throw std::invalid_argument("incompatible HNSW-Merger parameters");
    if (std::filesystem::exists(o.output))
        throw std::invalid_argument("output exists");
    return o;
}

// The common reader already canonicalized the shard's internal IDs. For MOS the
// immutable object is only searched. Its edge distances and global labels are
// needed on the cumulative graph, so initialize them there once, in place.
inline Graph prepare(const ggm::Index &source, unsigned offset, CountedSpace &space,
                     Hnsw *combined) {
    auto owner = std::make_unique<Hnsw>(&space, source.size(), 32, 200, 11);
    if (source.stride() != owner->size_data_per_element_ ||
        owner->offsetData_ != 260 || owner->label_offset_ != source.stride() - 8)
        throw std::invalid_argument("expected a public Layer-0 M32/base64 shard");
    owner->cur_element_count = source.size();
    owner->maxlevel_ = 0;
    owner->enterpoint_node_ = source.entry();
    const size_t bytes = size_t(source.size()) * source.stride();
    std::memcpy(owner->data_level0_memory_, source.records(), bytes);
    Hnsw &output = combined ? *combined : *owner;
    const unsigned base = combined ? offset : 0;
    if (combined)
        std::memcpy(output.data_level0_memory_ + size_t(base) * source.stride(), source.records(),
                    bytes);
    else
        output.label_lookup_.reserve(source.size());
    for (unsigned i = 0; i < source.size(); ++i) {
        output.setExternalLabel(base + i, offset + i);
        output.label_lookup_.emplace(offset + i, base + i);
    }
    const auto distance = space.get_dist_func();
    const auto param = space.get_dist_func_param();
#pragma omp parallel for schedule(static)
    for (unsigned i = 0; i < source.size(); ++i) {
        const auto *old = source.row(i);
        auto *row = output.get_linklist0(base + i);
        auto *scores = output.get_dist0(base + i);
        for (unsigned j = 0; j < old[0]; ++j) {
            const unsigned v = old[j + 1];
            scores[j] = distance(source.vector(i), source.vector(v), param);
            if (combined)
                row[j + 1] = base + v;
        }
    }
    if (source.max_level()) prepare_upper(source, *owner, space);
    return owner;
}

struct Step {
    unsigned first, second, first_size, second_size, lambda;
};

// Section 7.2 interpolates on log(target size); truncate the interpolated budget to an integer.
// Start a new interval on the merge immediately following saturation.
inline unsigned paper_lambda(unsigned target, unsigned &anchor) {
    if (anchor == 0)
        anchor = target;
    if (uint64_t(target) >= uint64_t(anchor) * 32) {
        anchor = 0;
        return 32;
    }
    const double value = 4.0 + 28.0 * std::log(double(target) / anchor) / std::log(32.0);
    return std::clamp(static_cast<unsigned>(value), 4U, 31U);
}

inline Graph chain(std::vector<Graph> &owners, const std::vector<unsigned> &order, const Options &o,
                   CountedSpace &space, std::vector<Step> &steps, double &kernel_seconds) {
    unsigned id = order.front(), anchor = 0;
    Graph current = std::move(owners[id]);
    for (size_t i = 1; i < order.size(); ++i) {
        unsigned other = order[i];
        auto next = std::move(owners[other]);
        const unsigned a = current->cur_element_count, b = next->cur_element_count;
        const unsigned lambda = o.adaptive ? paper_lambda(std::max(a, b), anchor) : o.lambda;
        steps.push_back({id, other, a, b, lambda});
        const auto tick = audit::Clock::now();
        Graph merged(hnswlib::HNSWMerger<float>(current.get(), next.get(), &space, lambda, 1.05f,
                                                32, 200, false));
        kernel_seconds += audit::seconds(tick);
        if (i + 1 == order.size()) {
            // The final pair is no longer needed for delivery. Release it after stopping the core
            // timer.
            owners[order.front()] = std::move(current);
            owners[other] = std::move(next);
            return merged;
        }
        current = std::move(merged);
        id = static_cast<unsigned>(owners.size() + i - 1);
    }
    return current;
}

// Build the file in the destination filesystem; publish only a complete, synced graph.
inline uint64_t save_output(Hnsw &graph, const std::filesystem::path &output) {
    const auto parent =
        output.has_parent_path() ? output.parent_path() : std::filesystem::path(".");
    std::string pattern = (parent / ".hnsw-merger-XXXXXX").string();
    if (!mkdtemp(pattern.data()))
        throw std::system_error(errno, std::generic_category(), "create output staging directory");
    struct Staging {
        std::filesystem::path dir, file;
        ~Staging() {
            std::error_code ec;
            std::filesystem::remove(file, ec);
            std::filesystem::remove(dir, ec);
        }
    } stage{pattern, std::filesystem::path(pattern) / "index.native"};
    const auto edges = graph.maxlevel_ ? write_full(graph, stage.file) : persist_full_result(graph, stage.file.string());
    // link is atomic and fails with EEXIST if another writer has won the race.
    if (::link(stage.file.c_str(), output.c_str()) != 0)
        throw std::system_error(errno, std::generic_category(), "publish HNSW-Merger graph");
    native_writer::Fd directory(::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    native_writer::require(::fsync(directory.id) == 0, "sync HNSW-Merger output directory");
    return edges;
}

inline int resident(int argc, char **argv) {
    const Options o = options(argc, argv);
    omp_set_dynamic(0);
    omp_set_num_threads(o.threads);
    std::vector<ggm::Index> shards;
    std::set<std::filesystem::path> files;
    for (const auto &file : o.inputs) {
        if (!files.insert(std::filesystem::canonical(file)).second)
            throw std::invalid_argument("repeated input shard path");
        shards.emplace_back(ggm::Index::load(file));
    }
    ggm_measure::CoreMemory memory;
    const auto start = audit::Clock::now();
    CountedSpace space(shards.front().dimension());
    std::vector<unsigned> offsets{0};
    for (const auto &s : shards) {
        if ((o.mode != "full" && s.max_level()) || s.dimension() != shards.front().dimension() ||
            uint64_t(offsets.back()) + s.size() > INT_MAX)
            throw std::invalid_argument("incompatible Layer-0 shards or node count");
        offsets.push_back(offsets.back() + s.size());
    }
    if (o.entry >= offsets.back())
        throw std::invalid_argument("global entry out of range");
    const bool mos = o.mode == "mos";
    const unsigned k = shards.size();
    std::vector<unsigned> order(k);
    std::iota(order.begin(), order.end(), 0);
    Edges edges;
    if (mos) {
        edges = mos_plan(k, o.matrix, o.degree, o.diameter);
    } else if (o.mode == "large-first") {
        order = large_first_order(shards);
    }
    const auto planned = audit::Clock::now();
    Graph result;
    if (mos) {
        result = std::make_unique<Hnsw>(&space, offsets.back(), 32, 200);
        result->cur_element_count = offsets.back();
        result->maxlevel_ = 0;
        result->enterpoint_node_ = o.entry;
        result->label_lookup_.reserve(offsets.back());
    }
    std::vector<Graph> owners;
    for (unsigned i = 0; i < k; ++i) {
        owners.emplace_back(prepare(shards[i], offsets[i], space, result.get()));
        shards[i] = {};
    }
    const auto ready = audit::Clock::now();
    std::vector<Step> steps;
    double kernel_seconds = 0;
    if (mos) {
        for (auto [a, b] : edges) {
            if (owners[a]->cur_element_count > owners[b]->cur_element_count)
                std::swap(a, b);
            steps.push_back({a, b, static_cast<unsigned>(owners[a]->cur_element_count),
                             static_cast<unsigned>(owners[b]->cur_element_count), o.lambda});
            const auto tick = audit::Clock::now();
            mos_edge(*result, *owners[a], *owners[b], offsets[a], offsets[b], o.lambda);
            kernel_seconds += audit::seconds(tick);
        }
    } else {
        result = chain(owners, order, o, space, steps, kernel_seconds);
    }
    const auto merged = audit::Clock::now();
    if (result->label_lookup_.size() != offsets.back() ||
        result->cur_element_count != offsets.back())
        throw std::runtime_error("incomplete output label map");
    result->enterpoint_node_ = result->label_lookup_.at(o.entry);
    if (o.mode == "full" && result->element_levels_[result->enterpoint_node_] != result->maxlevel_)
        throw std::runtime_error("shared entry is absent from the top layer");
    const auto end = audit::Clock::now();
    memory.finish();
    owners.clear();
    // The author object is queryable at 'end'. This writer persists the same rows
    // and public labels in the format consumed by the common query binary.
    const auto write_start = audit::Clock::now();
    const auto edge_count = save_output(*result, o.output);
    const double write_seconds = audit::seconds(write_start);
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage))
        throw std::runtime_error("cannot read process peak RSS");
    for (auto [a, b] : edges)
        std::cout << "EDGE " << a << ' ' << b << '\n';
    for (const auto &s : steps)
        std::cout << "HNSW_STEP " << s.first << ' ' << s.second << ' ' << s.first_size << ' '
                  << s.second_size << ' ' << s.lambda << '\n';
    auto sec = [](auto t1, auto t0) { return std::chrono::duration<double>(t1 - t0).count(); };
#ifdef HNSW_MERGER_DISABLE_GLOBAL_DISTANCE_COUNTER
    const char *counting = "false";
#else
    const char *counting = "true";
#endif
    std::cout << std::setprecision(15) << "{\"method\":\"HNSW-Merger\",\"mode\":\"" << o.mode
              << "\",\"core_seconds\":" << sec(end, start) + o.external_seconds
              << ",\"planning_seconds\":" << sec(planned, start)
              << ",\"input_preparation_seconds\":" << sec(ready, planned)
              << ",\"kernel_seconds\":" << kernel_seconds
              << ",\"execution_overhead_seconds\":" << sec(merged, ready) - kernel_seconds
              << ",\"finalize_seconds\":" << sec(end, merged)
              << ",\"external_planning_seconds\":" << o.external_seconds
              << ",\"external_planning_reported\":" << (o.external_reported ? "true" : "false")
              << ",\"operations\":" << steps.size() << ",\"entry\":" << o.entry
              << ",\"nodes\":" << offsets.back() << ",\"threads\":" << o.threads
              << ",\"global_distance_counter\":" << counting
              << ",\"write_seconds\":" << write_seconds << ",\"output_edges\":" << edge_count
              << ",\"peak_rss_kib\":" << usage.ru_maxrss
              << ",\"counter_calls\":" << Hnsw::get_dist_call_counter() << "}\n";
    return 0;
}
} // namespace hm
