# 论文比较方法

各方法使用独立可执行程序或独立编译入口，避免混用 hnswlib 的多个头文件版本。合并任务读取相同的两张子索引；离线重建读取同序的完整 base。统一查询保留每个方法自己的底层边及顺序，统一入口取两源中最高层较高者的入口，全体方法使用相同的平方 L2 底层搜索。比较原生多层查询和不同原生入口属于另一项实验。

| 选项 | 实际入口与设置 | 复现边界 |
|---|---|---|
| `fgim` | `ggm_fgim`，本地 reference `def54df3de089cd037b0fcdd74b43ebaa16904b9` 的 `MGraph::Combine`。M32 / 底层容量 64，sample 0.3，start_iter 0，采用参考 refinement 收敛条件与轮数上限 | 复用已审计的实际候选数边界修复，串行且含计数。构建距离使用该版欧氏距离，底层评测统一平方 L2。三个阶段分别是 PGs to k-NNG、k-NNG Refinement、k-NNG to PG |
| `hnsw-merger` | `ggm_hnsw_merger`，`extension.h::HNSWMerger`，上游 `88f6b7179f651cf5f284bd4e52249a4b1323b5af`，λ=4、α=1.05、M32、efC200 | 以全局标签导入，按外部 ID 导出，有序保留底层边。沿用参考的串行实现 |
| `rnsm-cpu` | `ggm_rnsm online`，RGTM 的二图分组、pivot 全局搜索 40、follower 局部搜索 10、self=3、在线插边 | 来自研究中对原 RNSM 二图路径的适配。原型的安全预取和加锁规则保持；多线程在线更新可能改变输出 |
| `rnsm-gpu` | 同一程序的 `gpu-online`，移植已校验的直接 GPU 搜索，8192 个受检查的访问槽；接收侧保留在线 CPU 更新 | GPU 移植来自本项目。历史可靠性实验对 GloVe 用 8192、部分 SIFT 用较小表；本仓库统一使用 8192。容量耗尽则报错 |
| `incremental` | `ggm_incremental`，保留第二片的 HNSW，按第一片原顺序逐点插入，逐点验证复用来源层高 | 含 resize 时间，单线程。第一片需不大于第二片。只用主动片的向量、ID 和层高 |
| `full-rebuild` | `ggm_sources rebuild`，从全部向量按顺序重建一个 M32 / efC200 HNSW | 复用子图构建器的串行 FP32 距离实现，包含自身距离计数 |
| `pipnn` | 上游 `pipnn_index::build_index` 的全量离线构建 + `ggm_pip_convert`，α=1.15、度数上限 64 | 独立可选依赖。显式传入编译好的官方构建器，保留 Parlay 构建和原图持久化统计。[编译说明](pipnn/README.md) |

对需要参考图格式的算法，`ggm_graphs sources` 从本次提供的 native 子图生成对应中间表示，并用 base 向量核验外部 ID。`ggm_graphs flatten` 只提取底层，保留邻居身份、相对顺序、自环和重复。公共评测器会拒绝非法 ID、超容或无法返回十个答案的输出。

FGIM 的参考项目为 [pg-fast-merging](https://github.com/Mingle-2012/pg-fast-merging)。HNSW-Merger 来自 [Kimchuls/HNSWMerger](https://github.com/Kimchuls/HNSWMerger)。RNSM 项目内部名称为 RGTM，项目名为 [JingLiuchang/hnsw-merge](https://github.com/JingLiuchang/hnsw-merge)。文件格式和检索器沿用 [hnswlib](https://github.com/nmslib/hnswlib) 系列实现。

## 依赖和许可

`third_party/fgim` 留存本地 reference 的 src 和仓库原附 MIT 文本。安全修复、距离统计和输入适配在 `legacy/`。参考库中其他索引代码只作上游内部依赖留存。HNSW-Merger 和 RNSM 的 Apache-2.0 文本分别在各自的第三方目录；RNSM 的头文件取已审计的安全预取副本。公共检索器增加可编译掉的距离、展开和扫描计数点。上游头文件中一个未被本仓库适配器调用的通用分组函数将 TBB 排序替换为标准排序，已迁移的二图分组使用显式分组逻辑。PiPNN 的上游和依赖版本单列。独立的原始文件指纹见[来源清单](../docs/source-fingerprints.json)。
