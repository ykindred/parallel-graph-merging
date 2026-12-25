#pragma once
// Separate diagnostic builds only. Wall time is the union of intervals in which
// at least one worker executes a stage. Worker seconds may overlap across threads.
#ifdef GGM_FORMAL_DIAGNOSTICS
#include <algorithm>
#include <cstdint>
#include <ctime>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <thread>
#include <unistd.h>
namespace ggm_diag {
enum Phase {
    Other,
    Seed,
    Propagate,
    Refine,
    Connectivity,
    Repair1,
    Repair2,
    Self,
    Reverse,
    Pivot,
    Cross,
    Sliding,
    Update,
    Planning,
    Discovery,
    Partition,
    Leaf,
    Hash,
    Final,
    Count
};
inline const char *names[] = {
    "Other",        "Seed",          "Propagate",    "Refine",           "Connectivity",
    "Repair-1",     "Repair-2",      "Self Search",  "Reverse Neighbor", "Pivot Selection",
    "Cross Search", "Sliding",       "Graph Update", "MOS Planning",     "Candidate Discovery",
    "Partition",    "Leaf Building", "HashPrune",    "Final Prune"};
inline long long tick() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}
inline unsigned long rss() {
    unsigned long size = 0, resident = 0;
    FILE *f = std::fopen("/proc/self/statm", "r");
    if (!f)
        return 0;
    bool ok = std::fscanf(f, "%lu %lu", &size, &resident) == 2;
    std::fclose(f);
    return ok ? resident * (sysconf(_SC_PAGESIZE) / 1024) : 0;
}
struct Row {
    unsigned live = 0;
    unsigned long first_rss = 0, last_rss = 0, peak = 0, samples = 0;
    long long first = 0, last = 0, opened = 0, wall = 0, worker = 0;
    uint64_t calls = 0, scores = 0;
};
struct State {
    const char *file = std::getenv("GGM_STAGE_EVENTS");
    std::mutex lock;
    std::array<Row, Count> rows{};
    std::atomic<bool> stop{false};
    std::thread sampler;
    long long active_ns = 0, last_change = 0;
    unsigned live = 0;
    State() {
        if (file)
            sampler = std::thread([this] {
                while (!stop.load(std::memory_order_relaxed)) {
                    const auto value = rss();
                    {
                        std::lock_guard<std::mutex> guard(lock);
                        for (auto &r : rows)
                            if (r.live) {
                                r.peak = std::max(r.peak, value);
                                ++r.samples;
                            }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            });
    }
    ~State() {
        if (!file)
            return;
        stop = true;
        sampler.join();
        std::ofstream out(file, std::ios::app);
        out << "#union_ns\t" << active_ns << "\n";
        for (unsigned i = 0; i < Count; ++i) {
            auto &r = rows[i];
            if (!r.calls)
                continue;
            out << names[i] << '\t' << r.first << '\t' << r.last << '\t' << r.wall << '\t'
                << r.worker << '\t' << r.first_rss << '\t' << r.last_rss << '\t' << r.peak << '\t'
                << r.samples << '\t' << r.calls << '\t' << r.scores << '\n';
        }
    }
};
inline State &state() {
    static State s;
    return s;
}
inline thread_local int phase = -1;
inline thread_local long long since = 0;
inline thread_local uint64_t distance_count = 0;
inline void switch_to(int next) {
    if (next == phase)
        return;
    auto &s = state();
    if (!s.file) {
        phase = next;
        return;
    }
    std::lock_guard<std::mutex> guard(s.lock);
    const auto now = tick();
    if (s.live)
        s.active_ns += now - s.last_change;
    s.last_change = now;
    if (phase >= 0) {
        --s.live;
        auto &r = s.rows[phase];
        r.worker += now - since;
        r.scores += distance_count;
        if (--r.live == 0) {
            r.wall += now - r.opened;
            r.last = now;
            r.last_rss = rss();
            r.peak = std::max(r.peak, r.last_rss);
        }
    }
    if (next >= 0) {
        ++s.live;
        auto &r = s.rows[next];
        if (!r.first) {
            r.first = now;
            r.first_rss = rss();
            r.peak = std::max(r.peak, r.first_rss);
        }
        if (r.live++ == 0)
            r.opened = now;
        ++r.calls;
    }
    phase = next;
    since = now;
    distance_count = 0;
}
struct Scope {
    int old;
    explicit Scope(Phase p) : old(phase) {
        switch_to(p);
    }
    ~Scope() {
        switch_to(old);
    }
};
inline void scores(uint64_t n) {
    distance_count += n;
}
} // namespace ggm_diag
#define GGM_SET(p) ::ggm_diag::switch_to(::ggm_diag::p)
#define GGM_STOP() ::ggm_diag::switch_to(-1)
#define GGM_SCOPE(p) ::ggm_diag::Scope pgim_stage_scope(::ggm_diag::p)
#define GGM_SCORES(n) ::ggm_diag::scores(n)
#else
#define GGM_SET(p) ((void)0)
#define GGM_STOP() ((void)0)
#define GGM_SCOPE(p) ((void)0)
#define GGM_SCORES(n) ((void)0)
#endif
