# SparseKvPlan

[设计说明](docs/design.md) · [验证记录与复现方法](docs/validation.md) · [性能对照](benchmarks/results.md)

在 Ascend 950 上，按请求合并有序 TopK，复用已驻留的 KV，给缺失项分配槽位并更新 LRU。一次调用返回每个 TopK 位置的槽号、分页映射和待搬运清单。调用方负责完成搬运，再启动注意力计算。

## 输入约定

设 `R` 为分配的请求数，`P = MTP + 1`，`Q = R × P`，`K = 2048`。同一次调用中每个请求占连续的 P 行。按下表设置每请求槽数 `capacity = C`。

| P | MTP | C |
| ---: | ---: | ---: |
| 1、2 | 0、1 | 4096 |
| 3、4 | 2、3 | 8192 |
| 5～8 | 4～7 | 16384 |

- `max_token` 取 1～1,048,576，是逻辑 token 编号的排他上界。`block_size` 为 C 的正因数，单位为槽。
- **每行的有效 token 必须严格递增，尾部用 `-1` 填充。** 上游须保证范围和顺序，设备快路径不逐项验证。不得直接传入按分数排序、夹有无效值或带额外标志位的索引。
- 保序 QLI V1 在 TND、单 key head 下可用 `sparse_indices.squeeze(1)` 取得连续的 `[Q,K]` 视图。QLI 的源页表与本算子的设备缓存页表各自独立。
- 全部张量使用同一设备的连续 ND 存储，各缓冲区互不重叠。仅 `req_ids` 和 `last_req_ids` 为 INT64，其余为 INT32。

| 输入 | 形状 | 约定 |
| --- | --- | --- |
| `req_ids` | `[R]` | 请求身份，避免与初始值 `-1` 冲突 |
| `topk_indices` | `[Q,K]` | 请求内逻辑位置 |
| `stable_prefix_lens`、`visible_seq_lens` | `[Q]` | 前者限制历史缓存复用，后者限制本行可见的 token，均为排他上界 |
| `token_to_req` | `[Q]` | 每行对应的请求下标，范围为 `[0,R)`。组内 P 行下标相同，相邻活跃组的下标必须不同 |
| `active_rows` | `[1]` | 实际启用的前缀行数，在 0～Q 之间且为 P 的倍数 |

## 状态及输出

调用方预分配以下 11 个张量。首次初始化示例见 [new_state](tests/check_sparse_kv_plan.py)。后续轮次复用已更新的状态。

| 缓冲区 | 形状 | 初始化或读取方式 |
| --- | --- | --- |
| `last_req_ids`、`row_modes` | 各 `[Q]` | 分别初始化为 -1、0。模式 0、1、2 对应独立行、联合首行、跟随行 |
| `slot_to_token`、`lru_slots` | 各 `[Q,C]` | 前者初始化为 -1，后者每行初始化为 0 到 C−1 的升序排列 |
| `current_slots` | `[Q,K]` | 按原 TopK 位置返回槽号，无效位置为 -1 |
| `resident_rows`、`resident_block_table` | `[Q]`、`[Q,C/block_size]` | 本行实际共用的缓存行和设备页表 |
| `miss_count`、`miss_tokens`、`miss_slots` | `[Q]`、`[Q,K]`、`[Q,K]` | 逐行读取有效前缀。联合清单可能跨行，需处理组内所有行 |
| `plan_workspace` | `[Q*1024]` | 建议初始化为 INT32_MAX。仅前 Q 项是每行状态，其余为核间交换区 |

完成后检查 `plan_workspace[:Q]`。出现负值时先处理错误，勿消费失败组结果。某一组被拒绝时，其他组可能已经更新。**只读取活跃前缀的输出**，尾部非活跃行会刷新状态码，但可能保留上轮的 `miss_count` 等数据。

调用方按清单搬运真实 KV。跨流时必须保证旧 KV 读取完成后再覆写，搬运完成后再读取新 KV。详见[状态与同步](docs/design.md)。

## 构建与验证

从本仓库根目录执行。准备一份包含 [6996a6d90](https://gitcode.com/lingyuehjh/ops-transformer/tree/6996a6d90c0a3c97a45d78da91f20ae14ee48bc0/attention/sparse_kv_plan) 的 ops-transformer Git 仓库，用它提供 CANN 构建工程。脚本在空目录导出固定版本，将其中的 Plan 替换成本仓工作区源码，不切换或修改外部仓库。

```bash
OPS=/path/to/ops-transformer
OUT=$(mktemp -d)
# 先加载 CANN 9.2.1 环境。建议在独立 Python 环境中构建，打包 wheel 需 build 模块。
JOBS=8 bash sparse_kv_plan/build.sh --ops-root "$OPS" --output "$OUT" --with-wheel
PLAN_INSTALL="$OUT/install"
bash "$OUT"/artifacts/*.run --install-path="$PLAN_INSTALL"
VENDOR="$PLAN_INSTALL/vendors/sparsekvplan_transformer"
source "$VENDOR/bin/set_env.bash"
OPAPI="$VENDOR/op_api/lib/libcust_opapi.so"
python3 -m pip install --force-reinstall --no-deps "$OUT"/artifacts/*.whl
```

以下设备命令中的 `--device 0` 表示已分配环境内的逻辑卡号。受卡池管理时，先通过平台的作业入口申请资源并在租约内执行全部设备命令。例如，使用 `npu-run` 的环境可在下列命令前加 `npu-run run --cards 1 --minutes 10`，勿自行设置物理卡号。

```bash
python3 sparse_kv_plan/tests/check_sparse_kv_plan.py --device 0 --opapi "$OPAPI" \
  --package cann_ops_transformer_sparsekvplan
python3 sparse_kv_plan/tests/check_dispatch_grid.py --device 0 --opapi "$OPAPI" --trace "$OUT/grid"
```

只用 ACLNN 时，省去 `--with-wheel`、wheel 安装与测试的 `--package`。设备测试需要匹配的 PyTorch 与 torch_npu。构建目录中的 `source.txt`、`SOURCES.sha256` 和 `ARTIFACTS.sha256` 分别记录源码版本、实际输入文件和产物摘要。只检查导出过程时用 `--prepare-only`，无需 CANN。

- ACLNN 按生成头文件调用 `aclnnSparseKvPlanGetWorkspaceSize` 和 `aclnnSparseKvPlan`。即使运行时 workspace 为零，也需传入上表中的 `plan_workspace`。
- PyTorch 首次执行时编译绑定。调用原地写入上述 11 个缓冲区，返回 `None`。

```python
from cann_ops_transformer_sparsekvplan.ops import sparse_kv_plan

inputs = (req_ids, topk_indices, stable_prefix_lens, visible_seq_lens, token_to_req, active_rows)
cache = (last_req_ids, slot_to_token, lru_slots)
mapping = (current_slots, miss_count, miss_tokens, miss_slots)
metadata = (plan_workspace, row_modes, resident_rows, resident_block_table)

sparse_kv_plan(
    *inputs,
    *cache,
    *mapping,
    *metadata,
    capacity=capacity,
    max_token=max_token,
    block_size=block_size,
)
```

### 其他检查

```bash
# 无 NPU，检查分核、形状、可见区间、归并边界和构建隔离
g++ -std=c++17 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
  sparse_kv_plan/tests/check_adaptive_tiling.cpp -o "$OUT/check_tiling"
"$OUT/check_tiling"
bash sparse_kv_plan/scripts/check_build.sh "$OPS"

# 可选，另行安装并加载保序 QLI V1 的 qliorder vendor 与 wheel 后验证两轮调用
python3 sparse_kv_plan/tests/check_ordered_to_plan.py --device 0 --ops-root "$OUT/src" --opapi "$OPAPI"
```

如需查看 CPU 测试覆盖范围，可使用配套的 GCC 和 gcov。重点查看 `sparse_kv_plan_tiling.h`（分核与 UB 大小）和 `sparse_kv_plan_merge_sources.h`（有效区间与归并分段）。这两个文件的行覆盖率仅代表在 CPU 上执行的辅助逻辑，设备指令与跨核同步需要另做 NPU 验证。

```bash
COV=$(mktemp -d)
g++ -std=c++17 -O0 --coverage -c "$PWD/sparse_kv_plan/tests/check_adaptive_tiling.cpp" -o "$COV/check.o"
(cd "$COV" && g++ --coverage check.o -o check && ./check && gcov -b check.gcno)
```

[单算子基准](benchmarks/)仅依赖 Plan。另见 [HiSparse 集成记录](integrations/vllm_ascend/)，其中的框架实验有独立版本和依赖。

本模块从上述 ops-transformer 提交引入并维护。各文件沿用原许可声明，见 [CANN](LICENSE)、[Apache-2.0](docs/Apache-2.0.txt) 和 [MulanPSL-2.0](docs/MulanPSL-2.0.txt)。
