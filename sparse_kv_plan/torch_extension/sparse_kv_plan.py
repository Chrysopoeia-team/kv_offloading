# SPDX-License-Identifier: Apache-2.0
"""PyTorch dispatch for the caller-owned buffers of SparseKvPlan."""

import torch
from torch.library import impl

from cann_ops_transformer.op_builder import OpBuilder, get_as_library


class SparseKvPlanOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("sparse_kv_plan", category="attention")

    def sources(self):
        return [self.resolve_source("sparse_kv_plan.cpp")]

    def schema(self):
        return (
            "sparse_kv_plan(Tensor req_ids, Tensor topk_indices, Tensor stable_prefix_lens, "
            "Tensor visible_seq_lens, Tensor token_to_req, Tensor active_rows, "
            "Tensor(a!) last_req_ids, Tensor(b!) slot_to_token, Tensor(c!) lru_slots, "
            "Tensor(d!) current_slots, Tensor(e!) miss_count, Tensor(f!) miss_tokens, "
            "Tensor(g!) miss_slots, Tensor(h!) plan_workspace, Tensor(i!) row_modes, "
            "Tensor(j!) resident_rows, Tensor(k!) resident_block_table, *, "
            "int capacity, int max_token, int block_size) -> ()"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def sparse_kv_plan_meta(*buffers, capacity, max_token, block_size):
            # All outputs are supplied by the caller and keep their metadata.
            return None


_builder = SparseKvPlanOpBuilder()
_builder.ensure_initialized()


@impl(get_as_library(), _builder.name, "PrivateUse1")
def _run_sparse_kv_plan(*buffers, capacity, max_token, block_size):
    _builder.load().sparse_kv_plan(*buffers, capacity, max_token, block_size)


sparse_kv_plan = torch.ops.cann_ops_transformer.sparse_kv_plan.default
