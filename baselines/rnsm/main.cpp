#include "../../src/core_memory.hpp"
#include "../../src/diagnostics.hpp"
#include "hnswlib.h"
#include "groups.hpp"
#include "common_output.hpp"
#include <omp.h>
#include <cstring>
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
#include "diagnostic_space.hpp"
using Space = RnsmDiagnosticSpace;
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
using rnsm::Group;
struct Times {
    double init = 0, self = 0, transpose = 0, group = 0, route = 0, order = 0, pivot = 0,
           follower = 0, search = 0, post = 0;
};
std::vector<Group> grouping(H &h, Times &t) {
    U n = h.cur_element_count;
    auto tick = Clock::now();
    GGM_SET(Self);
    rnsm::Near near(n);
#pragma omp parallel for schedule(dynamic, 72)
        for (U u = 0; u < n; ++u) {
            GGM_SCOPE(Self);
            auto a = drain(h.Self_search(h.getDataByInternalId(u), 3, u));
            if (a.size() != 3)
                std::abort();
            for (U j = 0; j < 3; ++j)
                near[u][j] = a[j].second;
        }
    t.self = secs(tick);
    tick = Clock::now();
    GGM_SET(Reverse);
    auto rev = rnsm::invert(near);
    t.transpose = secs(tick);
    tick = Clock::now();
    GGM_SET(Pivot);
    auto groups = rnsm::select_groups(rev);
    t.group = secs(tick);
    GGM_STOP();
    return groups;
}
void apply(R &r, H &src, U u, const std::vector<P> &cross, U offset) {
    RH h;
    for (auto [d, v] : cross)
        h.emplace(d, v + offset);
    U old[64], n;
    // Snapshot the source under the same row lock used by reverse insertions.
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
int main(int argc, char **argv) {
    try {
        std::cout << std::setprecision(12);
        if (argc != 6 && argc != 8)
            throw std::runtime_error("DATA SOURCES OUT MODE THREADS [GLOBAL LOCAL]");
        std::string data = argv[1], sources = argv[2], output = argv[3], mode = argv[4];
        int threads = std::stoi(argv[5]);
        if (threads < 1 || (mode != "online"))
            throw std::invalid_argument("expected online and positive threads");
        const U global = argc == 8 ? std::stoul(argv[6]) : 40;
        const U local = argc == 8 ? std::stoul(argv[7]) : 10;
        if (!local || local > global || global > 1024 || (mode != "online" && argc == 8))
            throw std::invalid_argument("invalid global/local CPU search budgets");
        std::cout << "SEARCH_BUDGETS " << global << ' ' << local << '\n';
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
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
        ggm_measure::CoreMemory memory;
        auto corestart = Clock::now();
        auto tick = Clock::now();
        R r(&space, n, 32, 40);
        // Only the offset is used in this path.
        initialize_full_result(r, a, b);
        tm.init = secs(tick);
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
                GGM_SCOPE(Cross);
                auto c = drain(b.Global_merge(a.getDataByInternalId(g.pivot), global));
                auto ep = ids(c);
                GGM_SET(Update);
                apply(r, a, g.pivot, c, ns);
                for (U u : g.followers) {
                    GGM_SET(Sliding);
                    auto z = drain(b.Local_merge(a.getDataByInternalId(u), local, ep));
                    GGM_SET(Update);
                    apply(r, a, u, z, ns);
                }
            }
            tm.search = secs(tick);
        }
        double core = secs(corestart);
        memory.finish();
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
