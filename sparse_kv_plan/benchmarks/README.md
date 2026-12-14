# SparseKvPlan 单算子基准

从仓库根目录运行。仅检查合成输入和 CPU 参考结果时，只需要 PyTorch。

```bash
python3 sparse_kv_plan/benchmarks/benchmark_plan.py --cpu-only
```

在 NPU 上采集前，按[构建说明](../README.md)安装算子、加载 CANN 和 vendor 环境，并准备匹配的 torch_npu。每次指定一个新输出目录。共享设备需通过卡池作业入口执行，`--device` 填分配后的逻辑编号。

```bash
python3 sparse_kv_plan/benchmarks/benchmark_plan.py \
  --opapi "$PLAN_INSTALL/vendors/sparsekvplan_transformer/op_api/lib/libcust_opapi.so" \
  --device 0 --batch 14 --mtp 3 --context 204800 --scenario both \
  --warmup 5 --repeat 20 --seed 2026 --output /tmp/plan-run-01
```

- `--mtp` 取 0 到 7，每个请求有 MTP + 1 行。每行 2048 个升序逻辑位置，相邻两行共享 1536 个。上下文长度以 token 计。
- `cold` 从空池重置，`hot` 从满池开始，每个请求去重后的 token 恰好命中 75%。`both` 让两种初态使用相同的 TopK。每次恢复同一初态，逐次校验输入、输出、缓存状态及工作区状态码。
- `summary.json` 保存配置、原始样本和 P50/P95。只统计 `kernel_details.csv` 中名称为 `SparseKvPlan` 的设备耗时（μs），数量须与正式采样次数一致。固定地址预热，不含状态恢复、校验、Indexer、KV 搬运或 Attention。
