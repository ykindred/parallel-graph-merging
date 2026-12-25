#include "merge_options.hpp"
#include "ggm/cagra.hpp"
#include <sstream>
#include "cagra_support.hpp"
#include <map>
#include <thread>
#include <cuda_profiler_api.h>
#include <fcntl.h>
#include <omp.h>
#include <unistd.h>
using namespace cb;
namespace {
std::map<std::string, std::string> args;
// The parent observes this PID at both boundaries. The handshake is outside the core timer.
void memory_boundary(const char *phase) {
    const char *prefix=std::getenv("GGM_MEMORY_BOUNDARY");
    if(!prefix)return;
    std::string file=std::string(prefix)+"."+phase;
    {std::ofstream marker(file);marker<<"ready";}
    for(int i=0;i<10000;++i){
        if(std::filesystem::exists(file+".ack"))return;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    throw std::runtime_error("NVML observer did not acknowledge "+file);
}
std::string arg(const std::string &k) {
    if (!args.count(k))
        throw std::runtime_error("missing --" + k);
    return args.at(k);
}
U number(const std::string &k) {
    const auto text = arg(k);
    size_t parsed = 0;
    const auto value = std::stoull(text, &parsed);
    if (parsed != text.size() || value > UINT32_MAX)
        throw std::runtime_error("invalid unsigned argument: " + k);
    return static_cast<U>(value);
}

void attach_cagra_graph(Resource &res, Index &merged, Export &d0, Export &d1, Tensor &graph_tensor,
                        U n, U cut, U dim) {
    // A contiguous temporary makes the public FromArgs contract explicit.
    Device<float> dense(size_t(n) * dim);
    ck(cudaMemcpy2D(dense.p, dim * 4, d0.data<float>(), d0.stride() * 4, dim * 4, cut,
                    cudaMemcpyDeviceToDevice));
    ck(cudaMemcpy2D(dense.p + size_t(cut) * dim, dim * 4, d1.data<float>(), d1.stride() * 4,
                    dim * 4, n - cut, cudaMemcpyDeviceToDevice));
    Tensor dt(dense.p, n, dim);
    cv(cuvsCagraIndexFromArgs(res.r, L2Expanded, &graph_tensor.t, &dt.t, merged.idx));
    if (dim % 4 == 0)
        cv(cuvsDatasetMakePaddedView(res.r, &dt.t, &merged.dataset));
    else
        cv(cuvsDatasetMakePadded(res.r, &dt.t, CUVS_DATASET_MEM_TYPE_DEVICE, &merged.dataset));
    cv(cuvsCagraUpdateDataset(res.r, merged.dataset, merged.idx));
    res.sync();
    if (dim % 4 == 0) {
        merged.storage = dense.p;
        dense.p = nullptr;
    }
}


double squared_l2(const float *a, const float *b, U dim) {
    double sum = 0;
    for (U j = 0; j < dim; ++j) {
        const double d = double(a[j]) - b[j];
        sum += d * d;
    }
    return sum;
}

void query(Resource &res, Index &index, const std::vector<float> &q, U dim,
           const std::vector<float> &x, const std::vector<U> &mapping, const std::vector<U> &gt,
           const std::vector<double> &radius, U val, U batch, std::ostream &out) {
    const size_t query_workspace = workspace_limit(res.r);
    const U nq = q.size() / dim, n = mapping.size();
    Device<float> dq(q.size()), dd(size_t(nq) * 10);
    Device<U> di(size_t(nq) * 10);
    ck(cudaMemcpy(dq.p, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    cuvsCagraSearchParams_t p = nullptr;
    cv(cuvsCagraSearchParamsCreate(&p));
    struct Destroy {
        cuvsCagraSearchParams_t p;
        ~Destroy() {
            cuvsCagraSearchParamsDestroy(p);
        }
    } cleanup{p};
    p->algo = SINGLE_CTA;
    p->max_queries = batch;
    p->search_width = 1;
    std::vector<std::pair<U, U>> grid = {{16, 1},  {16, 2},  {16, 3},  {16, 4}, {16, 8},
                                               {16, 0},  {32, 0},  {64, 0},  {96, 0}, {128, 0},
                                               {192, 0}, {256, 0}, {384, 0}, {512, 0}};
    const bool formal=args.count("formal")!=0;
    std::vector<std::string> sweeps={"validation","test"};
    if (formal) {
        if (batch!=256) throw std::invalid_argument("formal CAGRA batch must be 256");
        sweeps={"Q1","Q2","Q3"};grid.clear();
        std::istringstream budgets(args.count("budgets")?arg("budgets"):"16,32,48,64,96,128,192,256,384,512");
        std::string item;
        while(std::getline(budgets,item,',')) {
            size_t end=0;auto v=std::stoul(item,&end);
            if(end!=item.size() || v<10 || v>UINT32_MAX) throw std::invalid_argument("invalid itopk budget");
            grid.emplace_back(v,0);
        }
        if(grid.empty()) throw std::invalid_argument("empty itopk sweep");
    }
    for (const auto &split : sweeps) {
        U start=formal||split=="validation"?0:val, end=formal||split=="test"?nq:val;
        if(formal && split!="Q1") std::rotate(grid.begin(),grid.begin()+1,grid.end());
        for (auto setting : grid) {
            U itopk = setting.first;
            p->itopk_size = itopk;
            p->max_iterations = setting.second;
            auto search = [&]() {
                for (U base = start; base < end; base += batch) {
                    U count = std::min(batch, end - base);
                    Tensor qt(dq.p + size_t(base) * dim, count, dim),
                        nt(di.p + size_t(base) * 10, count, 10, kDLUInt),
                        dt(dd.p + size_t(base) * 10, count, 10);
                    cv(cuvsCagraSearch(res.r, p, index.idx, &qt.t, &nt.t, &dt.t, no_filter()));
                }
                res.sync();
            };
            search();
            std::vector<double> times;
            for (int r = 0; r < (formal?1:5); ++r) {
                double t = now();
                search();
                times.push_back(now() - t);
            }
            std::sort(times.begin(), times.end());
            std::vector<U> neighbors(size_t(nq) * 10);
            std::vector<float> distances(size_t(nq) * 10);
            ck(cudaMemcpy(neighbors.data(), di.p, neighbors.size() * 4, cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(distances.data(), dd.p, distances.size() * 4, cudaMemcpyDeviceToHost));
            uint64_t hits = 0, radius_hits = 0;
            double maxerr = 0;
            for (U i = start; i < end; ++i)
                for (U j = 0; j < 10; ++j) {
                    U id = neighbors[size_t(i) * 10 + j];
                    if (id >= n || !std::isfinite(distances[size_t(i) * 10 + j]))
                        throw std::runtime_error("invalid search result");
                    for (U k = 0; k < j; ++k)
                        if (neighbors[size_t(i) * 10 + k] == id)
                            throw std::runtime_error("duplicate search answer");
                    U original = mapping[id];
                    bool hit = false;
                    for (U k = 0; k < 10; ++k)
                        hit |= gt[size_t(i) * 10 + k] == original;
                    hits += hit;
                    double exact = squared_l2(q.data() + size_t(i) * dim,
                                              x.data() + size_t(id) * dim, dim);
                    radius_hits += exact <= radius[i];
                    double err =
                        std::abs(exact - distances[size_t(i) * 10 + j]) / std::max(1., exact);
                    maxerr = std::max(err, maxerr);
                    if (err > 2e-4)
                        throw std::runtime_error("query ID/distance mismatch");
                }
            if (split == "test" && args.count("answer-dir")) {
                auto file = std::filesystem::path(arg("answer-dir")) /
                    (std::to_string(itopk) + "-" + std::to_string(setting.second) + ".u32");
                if (std::filesystem::exists(file))
                    throw std::runtime_error("refuse to overwrite query answers");
                // Export original labels, matching the reserved panel and its ground truth.
                for (size_t pos = size_t(start) * 10; pos < size_t(end) * 10; ++pos)
                    neighbors[pos] = mapping[neighbors[pos]];
                std::ofstream stream(file, std::ios::binary);
                stream.write(reinterpret_cast<const char*>(neighbors.data() + size_t(start) * 10),
                             size_t(end - start) * 10 * sizeof(U));
                stream.close();
                if (!stream) throw std::runtime_error("cannot export native query answers");
            }
            out << "{\"type\":\"query\",\"split\":\"" << split << "\",\"itopk\":" << itopk
                << ",\"max_iterations\":" << setting.second << ",\"batch\":" << batch
                << ",\"query_workspace_limit_bytes\":" << query_workspace
                << ",\"queries\":" << (end - start) << ",\"id_hits\":" << hits << ",\"hits\":" << radius_hits
                << ",\"id_recall\":" << double(hits)/((end-start)*10) << ",\"recall\":" << double(radius_hits) / ((end - start) * 10)
                << ",\"radius_hits\":" << radius_hits
                << ",\"radius_recall\":" << double(radius_hits) / (size_t(end - start) * 10)
                << ",\"seconds\":" << times[times.size()/2] << ",\"qps\":" << (end - start) / times[times.size()/2]
                << ",\"max_distance_relative_error\":" << maxerr << ",\"samples_seconds\":";
            array(out, times);
            out << "}\n";
            out.flush();
        }
    }
}
} // namespace
int main(int argc, char **argv) try {
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc)
            throw std::runtime_error("arguments must be --key value");
        const std::string key = argv[i];
        if (key.size() <= 2 || key.compare(0, 2, "--") != 0 ||
            !args.emplace(key.substr(2), argv[i + 1]).second)
            throw std::invalid_argument("expected a distinct --key value pair");
    }
    if (arg("action") != "run" && arg("action") != "prepare" && arg("action") != "prepare-one" && arg("action") != "query")
        throw std::invalid_argument("unknown CAGRA action");
    const U n = number("n"), cut = number("cut");
    if (cut >= n || cut <= 128 || n - cut <= 128)
        throw std::runtime_error("each CAGRA source must have >128 points");
    U dim;
    auto original = fvecs(arg("base"), n, dim);
    auto mapping = ids(arg("mapping"), n);
    std::vector<float> q;
    std::vector<U> gt;
    std::vector<double> radius;
    if ((arg("action") == "run" && !args.count("skip-query")) || arg("action")=="query") {
        const U count = number("queries");
        U qdim;
        q = fvecs(arg("query"), count, qdim);
        if (qdim != dim) throw std::runtime_error("query dimension mismatch");
        gt = ids(arg("truth"), size_t(count) * 10);
        radius.resize(count, 0);
        for (U i = 0; i < count; ++i) {
            const U *truth = gt.data() + size_t(i) * 10;
            for (U j = 0; j < 10; ++j) {
                if (truth[j] >= n || std::find(truth, truth + j, truth[j]) != truth + j)
                    throw std::runtime_error("invalid ground truth ID");
                radius[i] = std::max(radius[i], squared_l2(q.data() + size_t(i) * dim,
                                      original.data() + size_t(truth[j]) * dim, dim));
            }
        }
        if (args.count("answer-dir")) std::filesystem::create_directories(arg("answer-dir"));
    }
    bool identity = true;
    for (U i = 0; i < n && identity; ++i) identity = mapping[i] == i;
    std::vector<float> x;
    if (identity) {
        x = std::move(original);
    } else {
        std::vector<bool> seen(n);
        x.resize(original.size());
        for (U i = 0; i < n; ++i) {
            const U id = mapping[i];
            if (id >= n || seen[id]) throw std::runtime_error("mapping is not a permutation");
            seen[id] = true;
            std::copy_n(original.data() + size_t(id) * dim, dim, x.data() + size_t(i) * dim);
        }
        std::vector<float>().swap(original);
    }
    Resource res;
    Index first, second;
    auto params = build_params();
    Tensor h0(x.data(), cut, dim, kDLFloat, kDLCPU),
        h1(x.data() + size_t(cut) * dim, n - cut, dim, kDLFloat, kDLCPU);
    std::filesystem::path cache = arg("cache");
    if (arg("action") == "prepare" || arg("action") == "prepare-one")
        std::filesystem::create_directories(cache);
    if (std::filesystem::exists(arg("output")))
        throw std::runtime_error("refuse overwrite output");
    std::ofstream out(arg("output"));
    if (!out)
        throw std::runtime_error("cannot create output");
    out << std::setprecision(12);
    if (arg("action")=="query") {
        Index full;
        Tensor host(x.data(),n,dim,kDLFloat,kDLCPU);
        res.sync();
        cv(cuvsDatasetMakePadded(res.r,&host.t,CUVS_DATASET_MEM_TYPE_DEVICE,&full.dataset));
            cv(cuvsCagraDeserializeGraph(res.r,arg("graph").c_str(),full.idx));
            cv(cuvsCagraUpdateDataset(res.r,full.dataset,full.idx));res.sync();
            query(res,full,q,dim,x,mapping,gt,radius,0,number("batch"),out);
        return 0;
    }
    if (arg("action") == "prepare-one") {
        U shard = number("shard");
        if (shard > 1)
            throw std::invalid_argument("invalid shard");
        auto file = cache / (shard ? "source1.cagra" : "source0.cagra");
        if (std::filesystem::exists(file))
            throw std::runtime_error("refuse overwrite input graph");
        Index &idx = shard ? second : first;
        cv(cuvsDatasetMakePadded(res.r, shard ? &h1.t : &h0.t, CUVS_DATASET_MEM_TYPE_DEVICE,
                                 &idx.dataset));
        res.sync();
        double t = now();
        cv(cuvsCagraBuild(res.r, &params, idx.dataset, idx.idx));
        res.sync();
        double elapsed = now() - t;
        U size = shard ? n - cut : cut;
        auto check = structure(graph(idx.idx, size), size);
        cv(cuvsCagraSerializeGraph(res.r, file.c_str(), idx.idx));
        out << "{\"type\":\"prepare-one\",\"size\":" << size << ",\"build_seconds\":" << elapsed
            << ",\"source_hash\":\"" << check.fingerprint << "\"}\n";
        return 0;
    }
    cv(cuvsDatasetMakePadded(res.r, &h0.t, CUVS_DATASET_MEM_TYPE_DEVICE, &first.dataset));
    cv(cuvsDatasetMakePadded(res.r, &h1.t, CUVS_DATASET_MEM_TYPE_DEVICE, &second.dataset));
    if (arg("action") == "prepare") {
        double t = now();
        cv(cuvsCagraBuild(res.r, &params, first.dataset, first.idx));
        cv(cuvsCagraBuild(res.r, &params, second.dataset, second.idx));
        res.sync();
        double seconds = now() - t;
        if (std::filesystem::exists(cache / "source0.cagra") ||
            std::filesystem::exists(cache / "source1.cagra"))
            throw std::runtime_error("refuse overwrite input graph");
        if(args.count("export-source-rows")) {
            for(unsigned shard=0;shard<2;++shard) {
                auto rows=graph(shard?second.idx:first.idx,shard?n-cut:cut);
                std::ofstream file(cache/(shard?"source1.u32":"source0.u32"),std::ios::binary);
                if(!file.write(reinterpret_cast<const char*>(rows.data()),rows.size()*sizeof(U)))
                    throw std::runtime_error("cannot save CAGRA source adjacency");
            }
        }
        cv(cuvsCagraSerializeGraph(res.r, (cache / "source0.cagra").c_str(), first.idx));
        cv(cuvsCagraSerializeGraph(res.r, (cache / "source1.cagra").c_str(), second.idx));
        auto g0 = graph(first.idx, cut), g1 = graph(second.idx, n - cut);
        auto s0 = structure(g0, cut), s1 = structure(g1, n - cut);
        out << "{\"type\":\"prepare\",\"n\":" << n << ",\"cut\":" << cut << ",\"dimension\":" << dim
            << ",\"build_seconds\":" << seconds << ",\"source_hashes\":[\"" << s0.fingerprint
            << "\",\"" << s1.fingerprint << "\"]}\n";
        return 0;
    }
    cv(cuvsCagraDeserializeGraph(res.r, (cache / "source0.cagra").c_str(), first.idx));
    cv(cuvsCagraDeserializeGraph(res.r, (cache / "source1.cagra").c_str(), second.idx));
    cv(cuvsCagraUpdateDataset(res.r, first.dataset, first.idx));
    cv(cuvsCagraUpdateDataset(res.r, second.dataset, second.idx));
    res.sync();
    auto source0 = graph(first.idx, cut), source1 = graph(second.idx, n - cut);
    auto check_source = [&](const std::vector<U> &g, U size, const std::string &key) {
        if (!args.count(key))
            return structure(g, size);
        Structure st;
        st.fingerprint = hash(g.data(), g.size());
        if (std::to_string(st.fingerprint) != arg(key))
            throw std::runtime_error("source fingerprint mismatch");
        return st;
    };
    auto s0 = check_source(source0, cut, "source0-hash"),
         s1 = check_source(source1, n - cut, "source1-hash");
    const std::string method = arg("method");
    const unsigned requested = args.count("host-threads") ? number("host-threads") : std::min(7,omp_get_max_threads());
    if (!requested || requested > 7) throw std::invalid_argument("invalid host-threads");
    const int host_threads = static_cast<int>(requested);
    if (args.count("save-graph") && std::filesystem::exists(arg("save-graph")))
        throw std::runtime_error("refuse overwrite output graph");
    const U nq = number("queries"), val = number("validation"), batch = number("batch");
    if (batch == 0 || val == 0 || val >= nq)
        throw std::runtime_error("invalid batch or validation/test split");
    cuvsCagraMergeParams_t mp = nullptr;
    cv(cuvsCagraMergeParamsCreate(&mp));
    struct MDestroy {
        cuvsCagraMergeParams_t p;
        ~MDestroy() {
            cuvsCagraMergeParamsDestroy(p);
        }
    } md{mp};
    mp->algo = CUVS_CAGRA_MERGE_FASTENER;
    for (const auto &name :
         {"levels", "root_fanout", "lower_fanout", "max_leaders", "leaf_size", "leaf_degree"})
        if (args.count(name)) {
            U v = number(name);
            if (std::string(name) == "levels")
                mp->levels = v;
            if (std::string(name) == "root_fanout")
                mp->root_fanout = v;
            if (std::string(name) == "lower_fanout")
                mp->lower_fanout = v;
            if (std::string(name) == "max_leaders")
                mp->max_leaders = v;
            if (std::string(name) == "leaf_size")
                mp->leaf_size = v;
            if (std::string(name) == "leaf_degree")
                mp->leaf_degree = v;
        }
    if (args.count("leader_fraction"))
        mp->leader_fraction = std::stod(arg("leader_fraction"));
    size_t limit = workspace_limit(res.r);
    for (int run = args.count("formal") ? 1 : 0; run < 2; ++run) {
        res.sync();
        size_t free_before, total;
        ck(cudaMemGetInfo(&free_before, &total));
        if (run == 1 && args.count("profile"))
            ck(cudaProfilerStart());
        auto log_position = [&]() -> uint64_t {
            const char *file = std::getenv("GGM_CUVS_MEMORY");
            if (!file || !args.count("profile") || run == 0)
                return 0;
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
            return std::filesystem::file_size(file);
        };
        uint64_t rmm_start = log_position();
        memory_boundary("input");
        double begin = now();
        Index merged;
        ggm::cagra::Stats stats;
        if (method == "PGIM-dual") {
            Export d0, d1, a0, a1;
            cv(cuvsCagraIndexGetDataset(first.idx, &d0.t));
            cv(cuvsCagraIndexGetDataset(second.idx, &d1.t));
            cv(cuvsCagraIndexGetGraph(first.idx, &a0.t));
            cv(cuvsCagraIndexGetGraph(second.idx, &a1.t));
            ggm::MergeConfig config;
            config.seed = number("seed");
            config.threads = host_threads;
            auto result = ggm::cagra::merge(
                {d0.data<float>(), a0.data<U>(), cut, dim, 64, d0.stride()},
                {d1.data<float>(), a1.data<U>(), n - cut, dim, 64, d1.stride()}, config,
                args.count("audit") != 0);
            stats = std::move(result.stats);
            Tensor graph_tensor(result.device_graph.get(), n, 64, kDLUInt, kDLCUDA);
            merged.graph_storage = result.device_graph;
            attach_cagra_graph(res, merged, d0, d1, graph_tensor, n, cut, dim);
        } else if (method == "Fastener") {
            cv(cuvsDatasetCreate(&merged.dataset));
            cuvsCagraIndex_t in[2] = {first.idx, second.idx};
            cv(cuvsCagraMergeWithParams(res.r, &params, mp, in, 2, no_filter(), merged.dataset,
                                        merged.idx));
        } else
            throw std::runtime_error("unknown method");
        res.sync();
        if (merged.dataset->mem_type != CUVS_DATASET_MEM_TYPE_DEVICE ||
            merged.dataset->layout != CUVS_DATASET_LAYOUT_PADDED)
            throw std::runtime_error("output is not device-padded/searchable");
        double core = now() - begin;
        memory_boundary("end");
        if (run == 1 && args.count("profile"))
            ck(cudaProfilerStop());
        uint64_t rmm_end = log_position();
        size_t free_after;
        ck(cudaMemGetInfo(&free_after, &total));
        if (run == 0)
            continue;
        struct rusage core_usage {};
        getrusage(RUSAGE_SELF, &core_usage);
        auto g = graph(merged.idx, n);
        if (args.count("raw-graph")) {
            if(std::filesystem::exists(arg("raw-graph"))) throw std::invalid_argument("raw graph exists");
            std::ofstream raw(arg("raw-graph"),std::ios::binary);
            if(!raw.write(reinterpret_cast<const char*>(g.data()),g.size()*sizeof(U)))
                throw std::runtime_error("cannot export CAGRA adjacency");
        }
        auto topology = structure(g, n);
        if (source0 != graph(first.idx, cut) || source1 != graph(second.idx, n - cut))
            throw std::runtime_error("input graph mutated");
        struct rusage usage {};
        getrusage(RUSAGE_SELF, &usage);
        out << "{\"type\":\"merge\""
            << ",\"method\":\"" << method << "\",\"n\":" << n << ",\"cut\":" << cut
            << ",\"dimension\":" << dim << ",\"core_seconds\":" << core
            << ",\"rmm_csv_start_offset\":" << rmm_start << ",\"rmm_csv_end_offset\":" << rmm_end
            << ",\"raft_workspace_limit_bytes\":" << limit
            << ",\"merge_start_after_resource_create_lo_us\":" << (begin - res.create_end) * 1e6
            << ",\"merge_start_after_resource_create_hi_us\":" << (begin - res.create_start) * 1e6
            << ",\"core_rss_highwater_bytes\":" << uint64_t(core_usage.ru_maxrss) * 1024
            << ",\"rss_peak_bytes\":" << uint64_t(usage.ru_maxrss) * 1024
            << ",\"device_free_before\":" << free_before << ",\"device_free_after\":" << free_after
            << ",\"graph_hash\":\"" << topology.fingerprint << "\",\"source_hashes\":[\""
            << s0.fingerprint << "\",\"" << s1.fingerprint
            << "\"],\"weak_components\":" << topology.weak
            << ",\"strong_components\":" << topology.strong
            << ",\"largest_scc\":" << topology.largest
            << ",\"reachable_from_0\":" << topology.reached0
            << ",\"zero_indegree\":" << topology.zero_in
            << ",\"graph_degree\":64,\"invalid_edges\":0,\"duplicates\":0,\"self_loops\":0"
            << ",\"fastener\":{\"algo\":" << int(mp->algo) << ",\"levels\":" << mp->levels
            << ",\"root_fanout\":" << mp->root_fanout << ",\"lower_fanout\":" << mp->lower_fanout
            << ",\"leader_fraction\":" << mp->leader_fraction
            << ",\"max_leaders\":" << mp->max_leaders << ",\"leaf_size\":" << mp->leaf_size
            << ",\"leaf_degree\":" << mp->leaf_degree << "}"
            << ",\"pgim\":{\"prepare_seconds\":" << stats.prepare_seconds
            << ",\"stage1_seconds\":" << stats.pgim.stage1_seconds
            << ",\"stage2_seconds\":" << stats.pgim.stage2_seconds
            << ",\"stage3_seconds\":" << stats.pgim.stage3_seconds
            << ",\"finish_seconds\":" << stats.finish_seconds << ",\"device_span_ms\":";
        array(out, stats.stage_device_span_ms);
        out << ",\"round_span_ms\":";
        array(out, stats.round_device_span_ms);
        out << ",\"round_distances\":";
        array(out, stats.round_distances);
        out << ",\"round_retained\":";
        array(out, stats.round_retained);
        out << ",\"round_history\":";
        array(out, stats.round_history);
        out << ",\"round_unique\":";
        array(out, stats.round_unique);
        out << ",\"round_history_added\":";
        array(out, stats.round_history_added);
        out << ",\"receiver_bin_rows\":";
        array(out, stats.receiver_bin_rows);
        out << ",\"receiver_bin_ms\":";
        array(out, stats.receiver_bin_ms);
        out << ",\"gemm_pairs\":" << stats.pgim.gemm_pairs
            << ",\"seed_fallback_rows\":" << stats.pgim.seed_fallback_rows
            << ",\"seed_fallback_pairs\":" << stats.pgim.seed_fallback_pairs
            << ",\"seed_fallback_leaves\":" << stats.pgim.seed_fallback_leaves
            << ",\"active_shard\":" << stats.pgim.active_shard
            << ",\"recipient_rows\":" << stats.pgim.recipient_rows
            << ",\"materialized_rows\":" << stats.pgim.materialized_rows
            << ",\"sparse\":" << (stats.pgim.sparse ? "true" : "false")
            << ",\"input_upload_bytes\":" << stats.pgim.input_upload_bytes
            << ",\"adjacency_download_bytes\":" << stats.pgim.adjacency_download_bytes
            << ",\"fallback_download_bytes\":" << stats.pgim.fallback_download_bytes;
        out << ",\"nominations\":" << stats.pgim.nominations << ",\"reachable_before\":" << stats.pgim.reachable_before
            << ",\"connectivity_seconds\":" << stats.pgim.connectivity_seconds << ",\"repair_edges\":" << stats.pgim.repair_edges
            << ",\"explicit_device_peak_bytes\":" << stats.pgim.explicit_device_peak_bytes
            << ",\"materialize_kernel_ms\":" << stats.materialize_kernel_ms
            << ",\"padded_edges\":" << stats.padded_edges
            << ",\"overflow_rows\":" << stats.pgim.overflow_rows
            << ",\"host_fallback_rows\":" << stats.pgim.host_fallback_rows
            << ",\"forward_distances\":" << stats.pgim.forward_distances
            << ",\"reverse_distances\":" << stats.pgim.reverse_distances << "}";
        out << "}\n";
        out.flush();
        if (args.count("save-graph")) {
            const std::string path = arg("save-graph");
            const int file = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            if (file < 0)
                throw std::runtime_error("cannot create new output graph");
            if (::close(file) != 0)
                throw std::runtime_error("cannot close new output graph");
            cv(cuvsCagraSerializeGraph(res.r, path.c_str(), merged.idx));
            Index reloaded;
            cv(cuvsCagraDeserializeGraph(res.r, path.c_str(), reloaded.idx));
            cv(cuvsCagraUpdateDataset(res.r, merged.dataset, reloaded.idx));
            res.sync();
            if (graph(reloaded.idx, n) != g)
                throw std::runtime_error("serialized CAGRA graph changed");
            out << "{\"type\":\"graph_roundtrip\",\"graph_hash\":\"" << topology.fingerprint
                << "\"}\n";
            if (!args.count("skip-query")) {
                Resource query_resource;
                query(query_resource, reloaded, q, dim, x, mapping, gt, radius, val, batch, out);
            }
        } else if (!args.count("skip-query")) {
            Resource query_resource;
            query(query_resource, merged, q, dim, x, mapping, gt, radius, val, batch, out);
        }
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
}
