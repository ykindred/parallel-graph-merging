# 复现实验与增加实验

`benchmarks/run.py` 是统一入口，`benchmarks/paper.json` 定义数据和算法配置。`--out` 必须指向尚不存在的目录。可从 README 的临时示例开始，也可直接使用已冻结的论文输入。以下示例假设已将相应路径赋给 DATA、SOURCES、PANEL。PANEL 可以使用另一组查询，面板指纹始终写入结果。

```bash
python3 benchmarks/run.py --case sift100k --data "$DATA" --sources "$SOURCES" \
  --panel "$PANEL" --out runs/sift100k-comparison --methods paper,rnsm-gpu \
  --threads 16 --repeats 3 --profile-memory
python3 benchmarks/run.py --case sift100k --data "$DATA" --sources "$SOURCES" \
  --panel "$PANEL" --out runs/sift100k-ablation \
  --methods paper,leaf256,init-only,round2,round6,only-b,relaxed,dense,sparse,original-receiver
python3 tests/verify_frozen.py --case sift100k --sources "$SOURCES" --panel "$PANEL_A" \
  --all-paths --out runs/sift100k-equality
```

默认单查询线程绑定到本进程可用的第一个 CPU。用 `--query-cpu ID` 和 `--build-cpus LIST` 指定实际机器的 CPU。查询次数由完整面板决定，`--limit N` 适合调试。基准按方法、ef 和重复块交错；相邻两块反转方法顺序及 ef 顺序。每个 ef 先预热最多 96 条。计时批次使用未插桩的搜索，独立的工作量运行逐条记录命中、答案指纹、距离计算、展开点数和扫描的边槽数。计时批次的有序答案摘要须与计数运行一致。面板固定、统一搜索程序、同一入口、相同 CPU 和 ef 配置适用于所有方法。

## 数据配置

| case | 两张子图 | 维数 | 划分种子 |
|---|---:|---:|---:|
| sift100k | 50,000 + 50,000 | 128 | 11 |
| glove100k | 50,000 + 50,000 | 100 | 11 |
| sift1m | 500,000 + 500,000 | 128 | 43 |
| glove-full | 591,757 + 591,757 | 100 | 29 |
| sift100k-5x95、glove100k-5x95 | 5,000 + 95,000 | 128、100 | 11 |

各论文 case 对 base 文件和两个子图核验 SHA-256，避免把不同的原图当成同一次实验。查询面板也记录 SHA，但可以更换，以做独立面板复核。5:95 使用与对应 100K 相同顺序的 base，调整 sizes 为 `5000 95000` 后，按种子 11 / 12 重建两片。缺少 `--sources` 时脚本会调用本仓库子图构建工具，单列子图构建成本。如果输入是自行构建或重排的索引，为其新增 case，并登记来源和指纹。

规模和比例通过独立 case 比较；每次调用合并两个子索引。当前正式配置覆盖二图合并。可以把一轮输出作为下一轮输入，层级已变为零，多轮合并需单独记录合并顺序并验证。

## 结果文件

| 文件 | 含义 |
|---|---|
| `manifest.json` | 实际参数、原始输入和面板 SHA、二进制 SHA、提交与源码指纹、编译器、架构、硬件和亲和性 |
| `logs/commands.jsonl`、各命令日志 | 参数数组、环境覆盖、退出码、进程耗时、原始输出和每条查询的工作记录 |
| `<方法>-build.json` | 核心构建和 I/O、可用的阶段/距离/内存计数、输出文件指纹与字节数、从共同入口可达的点数 |
| `blocks.csv`、`curves.csv` | 原始重复计时、每个实测 ef 的 Recall、QPS、每查询延迟和工作量 |
| `matched.csv` | .90、.95、.98、.99；在相邻 ef 实测端点间线性内插每查询延迟和工作量，再取延迟倒数得 QPS |
| `*.native` | 加 `--keep-indexes` 时保留各方法终图；中间转换文件随临时目录一并释放 |

Recall 分母为 10 × 查询数。每个 ef 先取各重复块的每查询延迟中位数。测量范围外的目标留空；局部回折跨越同一目标时保留各个区间。主要指标为 .90、.95，.98、.99 用于观察。跨机器和面板的微小 QPS 差别需独立复测。`plot.py RUN OUT.png` 从 CSV 和构建 JSON 绘制实测曲线及 .95 的构建成本对照。

## 成本口径

主算法使用 `CLOCK_MONOTONIC_RAW`。读入与完整校验、CUDA 启动、核心构建、耐久写盘分别计时。核心从初始化完整主机输出开始，含输入 H2D、所有 kernel、所需同步、设备工作区释放、邻接 D2H、必要 CPU 超大行回退和最终主机物化。stage3 包含物化；`materialize_seconds` 是其中的子项。已存在子索引的构建和生成 ground truth 均在合并核心之外。写盘含文件 fsync 和关闭，结果以原子改名发布。

`explicit_device_peak_bytes` 是主算法显式分配的同步存量峰值。加 `--profile-memory` 会单独用 CUDA runtime 分配跟踪器重建一次，核对输出 SHA，并记录被拦截的分配、释放和 runtime 峰值。CUDA 上下文、驱动内部与绕过 runtime 的分配不在该数中。该轮不参与速度测量。
上传、邻接下载和超大行切片下载字节数列在 JSON；cuBLAS 内部流量与计数器等小型传输未计入这些字段。

基线按各原实现的算法区间计核心。层级图展开到共同底层查询表示的适配、原始持久化、共同格式的写盘以及整个进程耗时分列；共享输入准备单独留在命令账本。FGIM、HNSW-Merger、增量、重建保留参考的串行构建与计数开销。GPU RNSM 的上传、CPU 落点和在线更新属于自身核心，GPU 搜索距离分项不包括其主机阶段。缺失的指标不补零。`core_seconds` 表示各算法区间，比较产出同一可查询格式时还需查看适配和持久化列。

## 新实验入口

同一算法增加消融时，在配置的 `methods` 中新增 `{"method":"paper","options":{"rounds":2}}` 一类条目，指定新结果目录即可。新增数据在 `cases` 中登记尺寸、种子、实测 ef 网格和指纹，支持外置 JSON 通过 `--config` 加载。新 baseline 在 `benchmarks/methods.py` 增加单独的构建适配器，使其输出同一标签空间的底层图，再复用现有查询和插值流程。

## 构建性能回归

先用固定来源的二进制和当前构建比较。下面的命令预热一对，然后交替运行五对真实合并。每次检查整个索引的 SHA-256 与距离计数，输出原始 JSONL、各对的核心及整进程时间比。运行目录须为新目录。计时有波动，在安静的同一台机器上执行并保留每对结果。

```bash
python3 benchmarks/compare_builds.py --reference "$REFERENCE_MERGE" \
  --candidate build/ggm_merge --shards "$SOURCES/source0.native" "$SOURCES/source1.native" \
  --out runs/build-regression --pairs 5
```

参照提交为 `ccdaa2de1d4107fd312a2d32e233747286e443cc`。可以在单独的源码目录用相同的 CMake Release 选项编译该提交。默认 `paper` 的参数由 `MergeConfig` 统一定义；`round3` 和 `round6` 是构建预算消融。
