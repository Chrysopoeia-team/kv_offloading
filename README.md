# KV Offloading

长上下文推理时，设备缓存只需保留一部分历史 KV。每一步，Indexer 选出要访问的 token，**SparseKvPlan** 查出哪些已经在设备上，给缺失项分配缓存槽，并生成搬运清单。

```text
Indexer ── 有序 TopK ──► SparseKvPlan ── 缺失项与目标槽 ──► Transfer
                             │                               │
                             └──── 每个位置的槽号 ────► 稀疏注意力 ◄── KV 就绪
```

例如，同一请求的两行 TopK 分别为 `[7, 21]` 和 `[12, 21]`。如果 7、12 已驻留，Plan 只会给 21 分配一次，两个位置指向同一个槽。实际 KV 搬运由下游完成。

| 从哪里开始 | 内容 |
| --- | --- |
| [SparseKvPlan](sparse_kv_plan/) | Ascend 950，MTP0～7，TopK 2048，最长 1M 上下文。含 ACLNN 接口、PyTorch 绑定和验证命令 |
| [设计与边界](sparse_kv_plan/docs/design.md) | 多核分工、缓存状态更新和异常处理 |
| [单算子基准](sparse_kv_plan/benchmarks/) | 合成输入、CPU 参考、设备计时和[结果](sparse_kv_plan/benchmarks/results.md) |
| [HiSparse 集成记录](sparse_kv_plan/integrations/vllm_ascend/) | 使用外部 vLLM-Ascend 适配代码的独立复现实验 |
