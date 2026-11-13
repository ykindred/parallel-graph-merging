// 独立调用官方全量构建入口，不修改官方分区、选边与剪枝。
#include <fstream>
#include <chrono>
#include <sys/resource.h>
#include "algorithms/utils/euclidian_point.h"
#include "algorithms/utils/point_range.h"
#include "algorithms/PipNN/pipnn.h"
int main(int argc, char **argv) {
    if (argc < 3)
        return 2;
    using namespace parlayANN;
    using Point = Euclidian_Point<float>;
    using Points = PointRange<Point>;
    commandLine args(argc, argv, "BASE_BIN OUTPUT_GRAPH [-alpha VALUE]");
    auto t0 = std::chrono::steady_clock::now();
    Points points(argv[1]);
    auto t1 = std::chrono::steady_clock::now();
    Graph<unsigned> graph;
    pipnn_index<Point, Points, unsigned> index;
    double alpha = args.getOptionDoubleValue("-alpha", 1.1);
    index.build_index(graph, args, points, 1, 1024, 2, true, true, alpha, 64, 1000, 30, 0, 0.005,
                      "10,3", 12, 160, false, 0);
    auto t2 = std::chrono::steady_clock::now();
    graph.save(argv[2]);
    auto t3 = std::chrono::steady_clock::now();
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    std::cout << "OFFICIAL_COST load_seconds=" << sec(t0, t1) << " build_seconds=" << sec(t1, t2)
              << " save_seconds=" << sec(t2, t3) << " process_hwm_kib=" << usage.ru_maxrss
              << std::endl;
}
