# gpu-graph-merge

仓库提供 PGIM 双图合并和 PGIM-multi 多图合并。双图入口将两张已构建的 HNSW 子索引合并成一个可查询的底层图。向量、入口点、全局标签和邻接行都在输出文件内。工具自动选择较小的子图发起跨图发现，输出 ID 始终遵循调用者传入两张图的顺序。[CPU 多图合并](#cpu-多图合并)

论文默认配置使用联合随机投影树和 FP32 GEMM 初始化，执行四轮单向传播，活动宽度为 8，历史池为 40。前向选边最多保留 32 条，反向提名后每行最多保留 64 条。稀疏接收和仅对超容行执行几何剪枝均包含在默认实现中。[算法与剪枝扩展](docs/algorithm.md)

工程冻结版对阶段 2 的距离计算和候选写回、阶段 3 的几何比较以及主机输出初始化做了等价优化。论文默认参数为 L128、单树、四轮、A8/B2 和历史 40。构建回归可与原始版本逐图核验。[构建回归与计时](docs/benchmarks.md#构建性能回归)

## 构建

需要 x86-64 Linux、CMake 3.22 或更新版本、支持 C++17 和 OpenMP 的 GCC、CUDA Toolkit 含 cuBLAS、兼容的 NVIDIA 驱动。实验脚本和测试使用 Python 3 和 NumPy，绘图另需 Matplotlib。已验证环境为 Ubuntu 22.04 / WSL2、GCC 11.4、CUDA 12.8、RTX 4070 Laptop（SM 89）。在其他 GPU 上请使用本机的 CUDA 架构号。构建只读取本地文件。Python 依赖版本下限见 [requirements.txt](benchmarks/requirements.txt)。

```bash
# nvcc 已在 PATH 中；使用其他安装位置时也可直接指定 CUDACXX
CUDACXX="$(command -v nvcc)" cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

已有两个子索引时，直接运行 `build/ggm_merge first.native second.native merged.native`。标准输出的单行 JSON 给出核心构建、分阶段时间、距离计数、主机峰值 RSS、显式设备分配和独立的读写时间。C++ 调用方可通过 CMake 的 `add_subdirectory` 和 `target_link_libraries(<target> PRIVATE ggm)` 使用同一实现。[公开接口](include/ggm/merge.hpp) · [可编译的 C++ 示例](examples/merge.cpp)

## 从零运行一个例子

以下命令在仓库根目录执行。示例生成 768 + 2,304 个 32 维向量和 128 条独立查询。为保留原始记录，数据、子索引和实验目录使用新路径。

```bash
mkdir -p runs
python3 examples/make_demo.py runs/demo
build/ggm_sources build runs/demo runs/sources 11
build/ggm_merge runs/sources/source0.native runs/sources/source1.native runs/merged.native
build/ggm_query runs/merged.native runs/demo 10 24 48 112
python3 benchmarks/run.py --case demo --data runs/demo --sources runs/sources \
  --out runs/comparison --methods paper,rnsm-gpu --repeats 3
python3 benchmarks/plot.py runs/comparison runs/comparison/recall-qps.png
```

`ggm_query` 输出每个 ef 的查询数、Top-10 命中总数、秒数和有序答案摘要。`ggm_query_work` 另输出每条查询的距离、展开和扫描计数。两个程序调用同一个底层搜索器。[输入格式与 ID 映射](docs/formats.md) · [实验协议和配置入口](docs/benchmarks.md)

## 合并参数

| CLI 参数 | 默认值 | 作用 |
|---|---:|---|
| `--leaf`, `--trees`, `--seed` | 128、1、20261110 | 平衡分区叶容量（128 或 256）、树数、确定性投影种子 |
| `--rounds` | 4 | 同步传播轮数；0 将初始化池直接交给剪枝 |
| `--source-neighbors`, `--target-expansions` | 8、2 | 每行共享的小图旧邻居数、每轮展开的对侧活动点数 |
| `--pruning`, `--alpha` | geometric；relaxed 时为 1.15 | relaxed 只改变前向平方距离遮挡判据 |
| `--receiver` | auto | 依实测受提名行占比选择 dense / sparse，可显式固定 |
| `--overflow-only` | 1 | 先处理能直接容纳的并集，仅将超容行送入重剪枝 |
| `--threads` | 16 | 主机侧输出邻接写回的 OpenMP 线程数 |

查询始终使用平方 L2、Top-10 和单查询线程。子图容量、活动宽度和最终检索 k 分别由文件契约、算法和查询协议确定。

## 实验和目录

| 路径 | 内容 |
|---|---|
| `include/ggm`、`src` | C++ API、独立 native I/O、CUDA 三个阶段 |
| `tools`、`examples` | 构建子索引、合并、拓扑检查、查询与最小示例 |
| `benchmarks` | 数据配置、baseline 调度、配对查询、CSV/JSON、绘图 |
| `baselines`、`third_party` | 独立参考实现适配器、依赖版本与许可证 |
| `tests`、`docs` | 边界测试、冻结指纹、复现和迁移验收记录 |

默认构建包含 FGIM、HNSW-Merger、CPU/GPU RNSM、HNSW 增量插入和全量重建适配器。PiPNN 全量构建使用单独编译的官方实现，可通过 `--pipnn-builder` 接入。正式数据集和索引由调用者提供。[Baseline 来源与实测状态](baselines/README.md) · [迁移和验收](docs/migration.md)

论文题名、作者和引用信息待定。第三方代码保留各自的许可文件；本项目新增代码的发布许可待作者确定。

### CPU build

The CPU merge uses FP32 vectors and distances and 32-bit node IDs. RP leaves
retain the original query and tie order. In each synchronous round a fixed A
neighbor receives the sender's newly active IDs. Once a candidate has left the
exact Top-8 its rank cannot improve against the cumulative history. The first
round sends every GEMM seed and recomputes its propagation distance.

The CLI reuses owned native records for history and reverse nominations, spilling
only the entries that do not fit in the unused adjacency slots. It immediately
passes each query's final Top-40 into forward pruning. Both temporary vector
layout conversions are included in the merge time. The read-only library API
returns a separately owned index.
On Linux with GCC/Clang, an AVX2 CPU, OpenMP and OpenBLAS installed:

```sh
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DGGM_ENABLE_CUDA=OFF -DGGM_BASELINES=OFF
cmake --build build-cpu --target ggm_merge_cpu -j8
```

CMake fetches pinned Parlay and Highway revisions. The CPU CLI uses the same
native input/output format; `--no-save 1` skips output serialization. `algorithm_seconds`
excludes input loading/packing, native output copying/materialization and workspace
cleanup; `core_seconds` retains the broader API scope. Validation-only builds can
compare each round against a RAM reference trace; see `tests/cpu_equivalence.py`.

### CPU 多图合并

`ggm_merge_multi_cpu` 默认执行批宽 5、每个节点每轮最多展开 16 次、共 2 轮的 PGIM-multi。输入为至少两张维度相同的 FP32 HNSW 索引，格式为 M32、底层容量 64。各分片可以大小不同。输出的全局 ID 等于分片在输入序列中的累计起始偏移加上本地标签。

先在所有分片上建立一棵随机投影树，为叶内每个节点选取最多 8 个来自其他分片的最近候选。随后沿原始邻接传播 4 轮，保留最多 40 个候选，剪枝后得到第一张全局底图。

两轮细化都从每个节点自身出发，起点计入当轮的 16 次展开。每批先从按距离排序的队列中取出最多 5 个节点，再扫描它们的邻接行。该批新发现的节点从下一批起可以被展开。对每个起点，保留本轮发现的最近 40 个不同节点，与其全部旧出邻居取并集。前向剪枝使用平方距离系数 1.15，最多提名 32 条边。反向补边后，超过 64 条的行执行几何剪枝。整轮写回后才开始下一轮。最后按连续的全局 ID 每 32 个节点抽取一个代表，用固定种子构建 HNSW 上层和查询入口。

```sh
cmake -S . -B build-cpu -DGGM_ENABLE_CUDA=OFF -DGGM_BASELINES=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --target ggm_merge_multi_cpu ggm_query ggm_inspect -j8
build-cpu/ggm_merge_multi_cpu --threads 96 merged.native shard0.native shard1.native shard2.native
build-cpu/ggm_query merged.native panel/ 10 20 40 80
ctest --test-dir build-cpu -R cpu_multi_end_to_end --output-on-failure
```

第一个路径是输出文件，随后按全局标签顺序列出各输入分片。`ggm_query` 读取索引自带的入口和上层，`panel/` 包含 `queries.fvecs` 与 `truth.ivecs`。合并命令的 JSON 分别给出全局初始化、两轮细化、上层构建以及总核心耗时（秒）。核心计时在分片读入后开始，覆盖线程初始化到可查询索引构建完成的全过程，结束后才写盘。

C++ 调用方链接 `ggm_cpu`，将已加载的 `std::vector<ggm::Index>` 传给 `ggm::merge_multi(shards)`。该函数返回拥有完整索引的 `result.index` 以及分阶段耗时 `result.stats`。叶内 OpenBLAS 距离计算使用单线程，Parlay 负责分片节点间的并行。在进程首次使用 CPU 后端前设置 `PARLAY_NUM_THREADS` 可指定工作线程数。命令行优先使用 `--threads`，其次读取该环境变量，两者均省略时使用 16。[C++ 接口](include/ggm/multi.hpp)
