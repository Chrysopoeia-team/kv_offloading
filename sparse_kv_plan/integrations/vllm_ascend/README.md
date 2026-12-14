# vLLM-Ascend HiSparse 有序规划

本目录提供 MTP3 下的历史对照入口和[实测摘要](matrix.csv)。适配代码保留在独立的 vLLM-Ascend 分支中，未随本仓分发。复现需要取得下表列出的特定框架提交和原始绑定。使用本仓 [SparseKvPlan](../../README.md) 无需安装 vLLM-Ascend。

## 输入与执行路径

```text
保序 QLI V2   →   每条 query 的逻辑 TopK，阈值同分项带 bit 30 标记
                             ↓
             按图捕获的请求数 R 选择规划实现
             ├─ 小图  Triton 解析 → SparseKvPlan → Triton 发布
             └─ 大图  HisparseOrderedResolve 融合解析、规划与发布
                             ↓
           各层按缺失清单搬运自己的 KV，数据就绪后交给 SFA
```

- 上游保持逻辑位置升序。解析时去掉同分标记，当前步 KV 按因果边界使用实际写入槽，已驻留的 KV 直接映射，其余有效历史位置按请求合并。带标记的索引不能直接传给独立 Plan。
- 同一请求的四行查询共享一个 8192 槽的 Hot 缓存。按状态编号维护逻辑位置、物理页标签及 LRU，切换图规模时复用已有状态。发布时保留原列到物理行的映射，另为 SFA 输出先高于阈值、再等于阈值的紧凑索引。
- `R` 包含图填充。外部包可用且 `4 × R ≤ AIV 数` 时，小图通过可逆的逻辑位置变换分散四个分片的负载。其余 MTP3 图使用每请求一个 AIV 的融合路径。开启预取后，融合路径还会单独暂存搬运描述符。64 AIV 上的切换点为 16/17，56 AIV 的 14/15 仅为按规则推算。

## 版本与运行

| 组件 | 固定版本与用途 |
| --- | --- |
| vLLM-Ascend | 适配提交 `780f8912b`，父提交 `1aa6c4c95`。需已有该源码及父提交历史 |
| ops-transformer | 使用 `6996a6d90` 原始 SparseKvPlan 设备包和 `cann_ops_transformer_sparsekvplan` wheel。本仓整理后的绑定与历史版本存在源码差异，不能混用 |
| 设备环境 | Ascend 950，CANN 9.2.1，Python 3.12，PyTorch 2.13.0+cpu，torch_npu 2.13.0.post1，Triton |

设置 `PLUGIN` 和 `OPS` 为上述两份 Git 工作树的根目录。以下命令从本目录执行。仅检查源码版本和合成输入时需要 Git、Python 3.11+ 和 CPU 可用的 PyTorch，无需模型权重或 NPU。

```bash
python3 reproduce.py --plugin "$PLUGIN" --ops "$OPS" --cpu-only
```

真机运行前加载 CANN 与两个算子的 vendor 环境。按插件的 `benchmarks/hisparse/README.md` 构建含 `hisparse_ordered_resolve` 的设备包与 Torch 绑定，安装外部 Plan 的设备包和 wheel。`BINDING` 指向能被 `torch.ops.load_library` 加载、注册 `_C_ascend.hisparse_ordered_resolve` 的动态库。`OUT` 指向尚不存在的结果目录。

共享设备上须在分配的作业环境内运行。下面的 `0` 是该环境中的逻辑编号。

```bash
python3 reproduce.py --plugin "$PLUGIN" --ops "$OPS" --device 0 \
  --library "$BINDING" --output "$OUT"
```

入口检查指定 Git 版本及相关已跟踪文件、外部 wheel 内的 Python 和 C++ 绑定源码，再调用插件的 `benchmark_ordered_plan.py` 和 `summarize_ordered_plan.py`。请自行保证安装的设备包由对应版本构建，源码检查无法证明设备二进制来源。

同一工作树内的 `peer` 固定原有分片策略，`auto` 自动选择后端。每次正式图回放都恢复相同初态，核对槽位、页标签、LRU、搬运清单和 SFA 索引。入口再核对实际 kernel、工况完整性、每组命中与缺失统计、样本数及分位数。成功后生成 `matrix.csv`。版本信息和绑定摘要见 `versions.json`，逐样本 JSON 和 profiler 目录保留在本地。

## 测量范围

在 64 AIV 的单卡上，每个工况每版预热 8 次、正式 20 次。计时从首个解析 kernel 开始到最后一个发布或暂存 kernel 结束，包含设备任务间隔。TopK 每行 2048 项，每请求 8174 次历史引用去重为 4124 个位置。热缓存预置命中 3299 项，缺失 825 项。

| 200K 热缓存 | 固定分片 P50（μs） | 自动调度 P50（μs） | 耗时下降 |
| --- | ---: | ---: | ---: |
| B2 | 88.503 | 53.921 | 39.07% |
| B14 | 104.132 | 70.780 | 32.03% |
| B32 | 115.487 | 88.336 | 23.51% |

[全部 17 个工况](matrix.csv) 中，15 个的 P50 下降。1M 时 B2、B14 分别慢 1.17%、0.44%。`table_tokens` 为页表预留长度，`stage_descriptors=1` 表示使用设备缓冲模拟预取描述符目标。200K 包含该阶段，350K 与 1M 不含。各行仅比较相同输入下的两版，耗时降幅按 `1 − auto P50 / peer P50` 计算。

本入口使用合成 TopK，不执行 Indexer、实际 KV 搬运或注意力计算。另在单卡 GLM-5.2 减层模型上对照了 200K、B2 的小图路径，两轮对照各 1536 个输出 token 一致。单独采集的四个 Decode 步中，规划阶段跨度中位数从 91.452 μs 降至 68.126 μs。该结果只覆盖小图，不能推断整网吞吐或大图融合路径的模型收益。
