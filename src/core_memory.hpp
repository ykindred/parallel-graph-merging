#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <unistd.h>

namespace ggm_measure {
// Record only the outermost core interval. Repeated pair merges may run inside a tree build.
class CoreMemory {
    inline static thread_local unsigned depth = 0;
    const char *path = std::getenv("GGM_CPU_MEMORY_FILE");
    int64_t start = 0;
    unsigned long initial = 0;

    static int64_t tick() {
        timespec ts{};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
    }
    static unsigned long resident() {
        unsigned long size = 0, pages = 0;
        auto *file = std::fopen("/proc/self/statm", "r");
        if (!file)
            return 0;
        int fields = std::fscanf(file, "%lu %lu", &size, &pages);
        std::fclose(file);
        return fields == 2 ? pages * (sysconf(_SC_PAGESIZE) / 1024) : 0;
    }

  public:
    CoreMemory() {
        if (path && depth++ == 0) {
            initial = resident();
            start = tick();
        }
    }
    CoreMemory(const CoreMemory &) = delete;
    CoreMemory &operator=(const CoreMemory &) = delete;
    void finish() {
        if (!path)
            return;
        if (--depth == 0) {
            const auto end = tick();
            const auto final = resident();
            std::ofstream(path, std::ios::app)
                << start << ' ' << end << ' ' << initial << ' ' << final << '\n';
        }
        path = nullptr;
    }
    ~CoreMemory() {
        finish();
    }
};
} // namespace ggm_measure
