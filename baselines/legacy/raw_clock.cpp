#include <chrono>
#include <ctime>
#include <cstdlib>
// This link-time replacement only affects the benchmark objects that request
// libstdc++ steady_clock::now(). CUDA libraries and operating system clocks
// keep their own clocks. The clock id has been checked against Windows QPC.
extern "C" std::chrono::steady_clock::time_point
audit_now() asm("__wrap__ZNSt6chrono3_V212steady_clock3nowEv");
extern "C" std::chrono::steady_clock::time_point audit_now() {
    timespec t{};
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t))
        std::abort();
    return std::chrono::steady_clock::time_point(std::chrono::seconds(t.tv_sec) +
                                                 std::chrono::nanoseconds(t.tv_nsec));
}
