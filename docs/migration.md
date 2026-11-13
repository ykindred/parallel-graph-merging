# 迁移与验收记录

独立仓库放在 FGIM 工作区根目录的 `gpu-graph-merge/`，与 `research/` 平级。合并器、数据读写、查询和实验驱动分别可独立调用。研究树作为本次迁移的只读来源；下表中的来源名用于溯源，构建和运行使用本仓库文件。[历史源码 SHA-256](source-fingerprints.json)

| 原研究模块 | 新位置 | 保留与整理的内容 |
|---|---|---|
| `gpu_tuning_20261111/src/engine.cu`、`flex.cuh`、`main.cpp` | `src/cuda/partition.cuh`、`propagation.cuh`、`engine.cu`、`src/merge.cpp` | 保留冻结的投影、GEMM、warp 距离归约、CUB 排序、Top-8 展开和历史 40。用显式配置取代研究环境变量 |
| 原前向及反向 kernel，`stage3_selection_20261113/src/sparse.cuh`、`fast_union.cuh`，以及该轮生成源码 | `src/cuda/{geometry,pruning,receiver,selection,overflow}.cuh` | 保留前向、提名排序、反向容量、超大行回退。默认和前向松弛共用局部比较接口，稀疏、稠密和分流可独立核验 |
| 研究驱动的 native 初始化、完整输出和可靠性审计写入器 | `src/index.cpp`、`include/ggm/merge.hpp`、`tools/merge.cpp` | 明确 LP64 输入边界、验证层级/标签、按输入顺序输出、记录核心/传输/物化/持久化。基线保留其独立的审计写入器 |
| 审计程序 `query.cpp`、逐查询计数和 RGTM 头文件 | `tools/query.cpp`、`tools/inspect.cpp`、`third_party/rgtm` | 同一搜索路径编译两个程序，未插桩版本计时，另一版本输出逐查询工作。计时器直接使用 RAW；查询可独立运行 |
| 比较实验的 source builder、native/FGIM/HNSW-Merger adapters 及增量基线 | `tools/{sources,graphs}.cpp`、`baselines/legacy`、`third_party/{fgim,hnsw_merger}` | 保留源图身份校验、候选数边界修复、串行更新顺序，去掉额外实验快照和私有查询评测 |
| 直接 RNSM 的 `capacity8192.cu`，PiPNN 官方调用驱动与转换器 | `baselines/rnsm`、`baselines/pipnn`、`baselines/pip_convert.cpp` | 保留各自实现及计数口径。PiPNN 可选独立编译 |
| 配置、原始面板与旧图校验结果 | `benchmarks/paper.json`、`tests/frozen.json`、`tests/verify_frozen.py` | 只保留参数和指纹。外部数据、frozen 子索引、面板及构建二进制不进入 Git |

## 新旧实现对照

在 RTX 4070 Laptop 上用 nvcc 12.8、SM89、GCC 11.4 编译。另将 Git 内容独立克隆到空目录，重新配置、完整编译并从新生成的示例输入执行合并、查询、绘图与冻结验证。对 SIFT100K 和 GloVe100K 独立重编旧研究的原始 `engine.cu + main.cpp` 并重跑。同一输入下，旧程序、新程序和历史终图三者 SHA-256 相同，实际文件经 `cmp` 核验。其他四组使用迁移前已记录的原始终图及计数。两组 5:95 的源索引由新工具按原种子重新生成，逐片 SHA 与冻结输入相同。

| 冻结输入 | 默认终图 SHA-256 前 16 位 | 有向边数 | 收到提名的 B 行 | 默认接收路径 | 已核验查询数 × ef 数 |
|---|---|---:|---:|---|---:|
| SIFT100K | `7038ab90e0e013bf` | 2,212,556 | 48,532 / 50,000 | 稠密 | 941 × 7 |
| GloVe100K | `f946fc57b310b02e` | 3,984,518 | 47,751 / 50,000 | 稠密 | 1,024 × 8 |
| SIFT1M | `17c737384726f8cf` | 26,798,692 | 481,885 / 500,000 | 稠密 | 941 × 7 |
| 完整 GloVe | `4ea209fc984dfc9e` | 45,917,289 | 528,633 / 591,757 | 稠密 | 1,024 × 9 |
| SIFT100K 5:95 | `e541bda07edf89d9` | 2,507,290 | 28,296 / 95,000 | 稀疏 | 941 × 7 |
| GloVe100K 5:95 | `7da8d181734ce495` | 4,164,802 | 29,253 / 95,000 | 稀疏 | 1,024 × 8 |

每组都比较了 GEMM 点对、传播距离、前向几何距离、反向几何距离和总边数。SIFT100K 的四项距离工作量分别为 **16,777,216、25,417,892、12,485,749、487,353**。45,361 个“查询 × ef”记录的命中数、有序答案指纹、距离、展开、扫描全部匹配。查询面板在不同配置之间可复用，这个总数是比较记录数。完整的预期值、实测 ef 和有序答案摘要在[冻结验收清单](../tests/frozen.json)。

两组 100K 等分与两组 5:95 均逐一强制 dense/sparse × 开/关 overflow-only。四个组合与各自几何基准的图字节和四项计数一致。在有独立历史松弛记录的三组小规模配置（SIFT、GloVe 等分与 GloVe 5:95）另核对了 relaxed 的完整文件和计数。SIFT 5:95 无对应历史松弛指纹。百万级两组验收覆盖默认路径。

## 测试与端到端运行

CTest 的接收侧测试直接注入可控提名，用同一输入对照完整剪枝与稀疏/分流。覆盖无 B 提名、非连续接收 ID、64 与 65 的并集边界，以及 A、B 都可能触发的超过 2,048 个候选的 CPU 回退。另一个测试从生成数据开始，核验公开 API、连续两次合并、文件读写、查询、默认值、右侧较小时的全局映射、片内标签排列、等距重复提议、单点、零轮、前向松弛、坏维数/度数/标签/邻居以及失败后保持已有输出完整。

常规 CTest 还会在同一面板运行所有随仓库编译的 baseline。完整示例包含 768+2,304 个向量。论文主算法、CPU/GPU RNSM、FGIM、HNSW-Merger、增量构建、全量重建和官方 PiPNN 全部完成保存、加载、查询、工作量测量和 Recall 匹配。PiPNN 由独立 CMake 项目从固定版本源代码编译。真实 SIFT100K 另运行了主算法与直接 GPU RNSM 的三块交错查询，以及 FGIM、HNSW-Merger、增量、全量重建、PiPNN 的共同面板测试。FGIM 的底层含 169 条重复弧，公共评测按原序保留，所有这组实测终图从共同入口均可达全部 100,000 点。硬件计时可见各运行的原始 CSV，迁移验收依据是结构、查询和工作量一致性。

```bash
cmake --build build -j4
ctest --test-dir build --output-on-failure
build/example_merge runs/sources/source0.native runs/sources/source1.native runs/example.native
cmp runs/merged.native runs/example.native
python3 benchmarks/run.py --data runs/demo --sources runs/sources --out runs/all-methods \
  --threads 1 --repeats 2 --profile-memory --pipnn-builder build-pip/pipnn_build \
  --methods paper,rnsm-cpu,rnsm-gpu,hnsw-merger,incremental,full-rebuild,fgim,pipnn
```

## 保留范围

逐点 best-first、开叶、双向历史、早停、拓扑干预及各次临时查询器保存在原研究目录。它们对应不同的研究问题，本仓库只收录论文主算法和可解释的单因素消融。MRNG、τ-MNG、CRNG 等规则尚未实现。输入格式验证限定 M32/base64 和本机字节布局；跨平台、其他 CUDA 版本或 GPU 的浮点等价性尚待验证。完整的审稿平台性能表、跨硬件统计和发布许可可在后续论文定稿时补充。
