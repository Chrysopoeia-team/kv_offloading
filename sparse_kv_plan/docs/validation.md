# SparseKvPlan 验证记录

[接口与构建](../README.md) · [请求级规划与调度](design.md) · [单算子对照](../benchmarks/results.md) · [HiSparse 集成对照](../integrations/vllm_ascend/README.md)

## 多核版本

[代码快照 e0e9e4d](https://github.com/liser0019/kv_offloading/tree/e0e9e4d03a91d15a585c99b6a1036fcae46b48e9/sparse_kv_plan) 在 `270cfa9` 上补充了测量报告和样本，未改动已测源码。该实现支持每请求 1～8 行、TopK 2048，逻辑位置上界为 1,048,576。按请求数和设备向量核数选择单核、双核或四核协作。

| 验证内容 | 结果与范围 | 复核入口 |
|---|---|---|
| 接口与状态 | ACLNN 与 PyTorch 同初态对照通过 59 项。覆盖归并单路 4095/4096 条、重复副本回收、非活跃行和失败重试 | [设备用例](../tests/check_sparse_kv_plan.py) |
| 分核 | 在 64 AIV 上对 30 组配置分别执行冷、热两轮，60 次 Block Num 均符合预期 | [分核检查](../tests/check_dispatch_grid.py) |
| 上下游串联 | 保序 QLI V1 与 Plan 连续运行两轮，两个请求合计分别产生 5378、6 条缺失记录。核对了索引、槽位和缺失清单 | [串联用例](../tests/check_ordered_to_plan.py) |
| 重构回归 | 原版与重构版分别采集 12 个工况，每个工况每版 20 次，共 480 个样本。重构版 P50 从慢 1.28% 到快 2.09%，总体持平 | [方法与结果](../benchmarks/results.md)、[逐次耗时](../benchmarks/plan_samples.csv) |

上表设备测试使用 Ascend 950DT、CANN 9.2.1。两轮串联验证止于规划输出。以下各项保留各自的版本与测试边界。

## CPU 辅助逻辑覆盖率

从该快照导出源码，以 GCC 15.2.0 对 [check_adaptive_tiling.cpp](../tests/check_adaptive_tiling.cpp) 做严格告警和 UBSan 检查，另以 `-O0 --coverage` 构建。分核、位图空间、可见区间、形状约束和末级归并分段测试均通过。

| 生产代码 | 已执行行 | 已执行函数 | 至少执行一次的分支方向 |
|---|---:|---:|---:|
| [分核与空间计算](../op_kernel/sparse_kv_plan_tiling.h) | 42/42 | 2/2 | 77/78 |
| [可见区间与归并分段](../op_kernel/sparse_kv_plan_merge_sources.h) | 46/46 | 4/4 | 26/26 |
| 合计 | 88/88 | 6/6 | 103/104 |

唯一未执行的方向是分核头文件第 68 行 `width >= 1` 为假。执行到此处时，行数和请求数已经通过正数和整除检查，商至少为 1。统计保留这一方向。覆盖率仅限这两个头文件中的 CPU 可执行逻辑，无法据此推断设备指令覆盖率或多流同步安全性。

在仓库根目录复现，可对照 [gcov 计数](gcov_summary.txt)。

```bash
set -eo pipefail
OUT=$(mktemp -d)
git archive e0e9e4d03a91d15a585c99b6a1036fcae46b48e9 | tar -x -C "$OUT"
cd "$OUT"
SRC="$PWD/sparse_kv_plan/tests/check_adaptive_tiling.cpp"
g++ -std=c++17 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all "$SRC" -o check_tiling
./check_tiling
g++ -std=c++17 -O0 --coverage -c "$SRC" -o check.o
g++ --coverage check.o -o check
./check
gcov -bc check.gcno
```

## 长上下文串联

此项使用 [ops-transformer 83a8ae7e](https://gitcode.com/lingyuehjh/ops-transformer/tree/83a8ae7ef33f41a29d114a00c7d1d7a909393b58/attention/sparse_kv_plan)。Ascend 950DT、CANN 9.2.1，MTP3，TopK 2048，每请求 8192 槽，页长 128。合成输入的每行 1843 个位置命中。每个工况预热 10 次、正式采样 20 次。每档取 Batch 8～16 的 9 个 P50 的几何平均，单位 μs。

| 上下文 | 独立 Plan | 保序 QLI 串联 Plan | 旧融合方案 | 串联耗时下降 |
|---|---:|---:|---:|---:|
| 100K | 43.782 | 233.201 | 354.578 | 34.2% |
| 350K | 44.241 | 658.193 | 894.826 | 26.4% |
| 512K | 44.890 | 934.138 | 1244.866 | 25.0% |
| 1M | 47.549 | 1807.564 | 未测 | — |

[36 个工况的逐批数据](long_context.csv) 均通过联合规划校验，无请求组回退。原版与保序 QLI 的有效 TopK 集合逐行一致。串联耗时从 Indexer 开始到 Plan 完成，包含两次设备任务间隙，未包含 KV 搬运或注意力。旧融合方案的索引打包限制使其未参加 1M 对照。

## 连续覆写与故障注入

使用同一历史版本，每组从空缓存起步，单请求连续 128 轮，每轮可见长度加一。按 NumPy 参考结果核对每个位置的槽位、LRU 与缺失清单，随后核对搬入的 BF16 KV、RoPE 和稀疏注意力输出。参考搬运和 SGLang Transfer 各完成 896 轮。下表按原槽有内容且被换入不同 token 统计替换次数。

| MTP | 初始可见长度 | 槽数 | 首次满槽轮次 | 首次替换轮次 | 累计替换 |
|---:|---:|---:|---:|---:|---:|
| 3 | 3072 | 8192 | — | — | 0 |
| 3 | 8188 | 8192 | 36 | 5 | 1313 |
| 3 | 12288 | 8192 | 4 | 5 | 250244 |
| 0 | 4092 | 4096 | 5 | 6 | 3829 |
| 1 | 4092 | 4096 | 5 | 6 | 2743 |
| 0 | 8188 | 4096 | 2 | 3 | 131739 |
| 1 | 8188 | 4096 | 2 | 3 | 226701 |

另在正常路径之外注入两类错误，检查能否区分源页缺失与目标槽漏写。

- 从可见长度 8188 起步，将位置 8192 起的源页置为无效。MTP3 在第 6 轮出现注意力输出差异，恢复页表后同轮逐元素一致。
- 从 12288 起步，保持源页表有效，跳过所有写往已占用槽的记录。MTP3 第 5 轮漏写 2118 项，注意力输出出现差异。

另测 MTP1/3 草稿改写共 384 轮。以上验证采用单请求算子链和当时的实验版 Transfer，未覆盖完整模型、图回放或多流竞争。

## 性能数据的适用范围

- [16K 槽专项](../benchmarks/wide_bitmap_history.csv) 比较单核版本 `cfe26eec` 与 `15a240ca`。固定 Batch 14，MTP4～7、6 档上下文，共 24 组热缓存。按每组旧版 P50 除以新版 P50 再取几何平均，得到 2.31 倍。该收益来自此前的位图专项，和多核重构对照分开统计。
- [HiSparse 框架记录](../integrations/vllm_ascend/README.md) 单独对照图回放和单卡减层模型。图回放统计解析、规划与结果发布或暂存的总跨度。该项依赖外部框架分支，不能直接与独立 Plan kernel 时间比较。
