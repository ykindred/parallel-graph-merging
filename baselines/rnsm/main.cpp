#include "hnswlib.h"
#include "common_output.hpp"
#include <omp.h>
#include <cstring>
#ifdef WITH_GPU
#include "gpu_api.hpp"
#endif
bool gpu_self_enabled = false;
#include <algorithm>
#include <numeric>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <random>
#include <sys/resource.h>
#include <fcntl.h>
#include <unistd.h>
#include <array>
#include <list>
#include <unordered_set>
using Clock = std::chrono::steady_clock;
double secs(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}
using U = unsigned;
using P = std::pair<float, U>;
using H = hnswlib::HierarchicalNSW<float>;
using R = hnswlib::MergeHierarchicalNSW<float>;
using Heap = std::priority_queue<P, std::vector<P>, H::CompareByFirst>;
using RH = std::priority_queue<P, std::vector<P>, R::CompareByFirst>;
using Space = hnswlib::L2Space;
std::vector<P> drain(Heap h) {
    std::vector<P> a;
    while (!h.empty()) {
        a.push_back(h.top());
        h.pop();
    }
    return a;
}
std::vector<U> ids(const std::vector<P> &a) {
    std::vector<U> b;
    for (auto v : a)
        b.push_back(v.second);
    return b;
}
U landing(H &h, const void *q) {
    U u = h.enterpoint_node_;
    float best = h.fstdistfunc_(q, h.getDataByInternalId(u), h.dist_func_param_);
    for (int l = h.maxlevel_; l > 0; --l) {
        bool change = true;
        while (change) {
            change = false;
            auto p = h.get_linklist(u, l);
            U n = h.getListCount(p);
            for (U j = 0; j < n; ++j) {
                U v = p[j + 1];
                float d = h.fstdistfunc_(q, h.getDataByInternalId(v), h.dist_func_param_);
                if (d < best) {
                    best = d;
                    u = v;
                    change = true;
                }
            }
        }
    }
    return u;
}
struct Group {
    U pivot;
    std::vector<U> followers;
};
struct Times {
    double init = 0, self = 0, transpose = 0, group = 0, route = 0, order = 0, pivot = 0,
           follower = 0, search = 0, post = 0;
};
std::vector<Group> grouping(H &h, Times &t) {
    U n = h.cur_element_count;
    auto tick = Clock::now();
    std::vector<std::array<U, 3>> near(n);
#ifdef WITH_GPU
    if (gpu_self_enabled)
        rn_self(reinterpret_cast<U *>(near.data()));
    else
#endif
#pragma omp parallel for schedule(dynamic, 72)
        for (U u = 0; u < n; ++u) {
            auto a = drain(h.Self_search(h.getDataByInternalId(u), 3, u));
            if (a.size() != 3)
                std::abort();
            for (U j = 0; j < 3; ++j)
                near[u][j] = a[j].second;
        }
    t.self = secs(tick);
    tick = Clock::now();
    std::vector<std::vector<U>> rev(n);
    for (U u = 0; u < n; ++u)
        for (U v : near[u])
            rev[v].push_back(u);
    t.transpose = secs(tick);
    tick = Clock::now();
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
    t.group = secs(tick);
    return groups;
}
void apply(R &r, H &src, U u, const std::vector<P> &cross, U offset) {
    RH h;
    for (auto [d, v] : cross)
        h.emplace(d, v + offset);
    U old[64], n;
    // 与官方写锁使用同一行锁；源行快照避免并发反向插入时的未同步读取。
    {
        std::lock_guard<std::mutex> lock(r.link_list_locks_[u]);
        auto row = r.get_linklist0(u);
        n = r.getListCount(row);
        std::copy(row + 1, row + 1 + n, old);
    }
    auto q = src.getDataByInternalId(u);
    for (U j = 0; j < n; ++j)
        h.emplace(r.fstdistfunc_(q, r.getDataByInternalId(old[j]), r.dist_func_param_), old[j]);
    r.Pruning_InterInsert(q, u, h, 0);
}
#ifdef WITH_GPU
#include "gpu.hpp"
#endif
int main(int argc, char **argv) {
    try {
        std::cout << std::setprecision(12);
        if (argc != 6)
            throw std::runtime_error("DATA SOURCES OUT MODE THREADS");
        std::string data = argv[1], sources = argv[2], output = argv[3], mode = argv[4];
        int threads = std::stoi(argv[5]);
        if (threads < 1 || (mode != "online" && mode != "gpu-online"))
            throw std::invalid_argument("expected online or gpu-online and positive threads");
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
#ifdef WITH_GPU
        if (mode.find("gpu") == 0 && std::getenv("RN_WARM")) {
            auto t = Clock::now();
            rn_init();
            std::cout << "CUDA_INIT " << secs(t) << '\n';
        }
#endif
        auto start = Clock::now();
        std::ifstream dims(data + "/base.fvecs", std::ios::binary);
        U d = 0;
        if (!dims.read((char *)&d, 4) || !d || d > 1024)
            throw std::invalid_argument("invalid baseline dimension");
        Space space(d);
        H a(&space, sources + "/source0.native", false),
            b(&space, sources + "/source1.native", false);
        U n = a.cur_element_count + b.cur_element_count, ns = a.cur_element_count;
        double load = secs(start);
        Times tm;
        auto corestart = Clock::now();
        auto tick = Clock::now();
        R r(&space, n, 32, 40);
        // lookup map 在此二图执行路径中从不读取；offset 保持官方定义，避免不必要的百万项哈希分配。
        initialize_full_result(r, a, b);
        tm.init = secs(tick);
#ifdef WITH_GPU
        if (mode == "gpu-online") {
            rn_prepare(a.data_level0_memory_, b.data_level0_memory_, ns, b.cur_element_count, d,
                       a.size_data_per_element_, a.offsetData_);
            gpu_self_enabled = true;
        }
#endif
        auto groups = grouping(a, tm);
        U largest = 0;
        for (auto &g : groups)
            largest = std::max<U>(largest, g.followers.size() + 1);
        std::cout << "GROUPS " << groups.size() << ' ' << ns - groups.size() << ' ' << largest
                  << '\n';
        if (mode == "online") {
            tick = Clock::now();
#pragma omp parallel for schedule(dynamic, 72)
            for (U i = 0; i < groups.size(); ++i) {
                auto &g = groups[i];
                auto c = drain(b.Global_merge(a.getDataByInternalId(g.pivot), 40));
                auto ep = ids(c);
                apply(r, a, g.pivot, c, ns);
                for (U u : g.followers) {
                    auto z = drain(b.Local_merge(a.getDataByInternalId(u), 10, ep));
                    apply(r, a, u, z, ns);
                }
            }
            tm.search = secs(tick);
        } else {
            std::vector<std::vector<P>> cross(ns);
            std::vector<U> land(groups.size());
            tick = Clock::now();
#pragma omp parallel for schedule(dynamic, 72)
            for (U i = 0; i < groups.size(); ++i) {
                land[i] = landing(b, a.getDataByInternalId(groups[i].pivot));
            }
            tm.route = secs(tick);
            tick = Clock::now();
            gpu_cross(a, groups, land, cross, tm);
            tick = Clock::now();
            // 相同图更新顺序：1线程严格匹配官方；多线程沿用同一组调度，允许原有在线更新的不确定性。
#pragma omp parallel for schedule(dynamic, 72)
            for (U i = 0; i < groups.size(); ++i) {
                auto &g = groups[i];
                apply(r, a, g.pivot, cross[g.pivot], ns);
                for (U u : g.followers)
                    apply(r, a, u, cross[u], ns);
            }
            tm.post = secs(tick);
        }
        double core = secs(corestart);
        tick = Clock::now();
        auto edges = persist_full_result(r, output);
        double write = secs(tick), total = secs(start);
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        std::cout << "RESULT " << load << ' ' << core << ' ' << write << ' ' << total << ' '
                  << usage.ru_maxrss << ' ' << edges << '\n';
        std::cout << "PHASE " << tm.init << ' ' << tm.self << ' ' << tm.transpose << ' ' << tm.group
                  << ' ' << tm.route << ' ' << tm.order << ' ' << tm.pivot << ' ' << tm.follower
                  << ' ' << tm.search << ' ' << tm.post << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
