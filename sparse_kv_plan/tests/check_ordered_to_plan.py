# SPDX-License-Identifier: Apache-2.0
"""Check the Ordered QLI V1 device view and Plan state across two causal decode steps."""

import argparse
import hashlib
import importlib
import runpy
from pathlib import Path
from types import SimpleNamespace

# Use the external FP8 fixture from ops-transformer 6996a6d90, including in a prepared tree.
QLI_TESTS = Path("attention/quant_lightning_indexer_ordered/tests/ab")
FIXTURE_SHA256 = "2e9ebfce8f898460516dc4c93a4026e7be6d67d16028ed9973b009e872d0f9e4"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ops-root", type=Path, help="ops-transformer checkout or prepared src/")
    source.add_argument("--qli-tests", type=Path, help=f"Path to {QLI_TESTS}")
    parser.add_argument("--qli-package", default="cann_ops_transformer_qliorder")
    plan = parser.add_mutually_exclusive_group()
    plan.add_argument("--plan-package", default="cann_ops_transformer_sparsekvplan")
    plan.add_argument("--opapi", help="Use the Plan vendor's libcust_opapi.so instead of a Plan wheel")
    args = parser.parse_args()

    root = args.qli_tests or args.ops_root / QLI_TESTS
    args.fixture = root / "ab_quant_lightning_indexer.py"
    if not args.fixture.is_file():
        parser.error(f"Missing {args.fixture}. Pass the src/ tree from build.sh to --ops-root.")
    if hashlib.sha256(args.fixture.read_bytes()).hexdigest() != FIXTURE_SHA256:
        parser.error(f"Unexpected QLI fixture at {args.fixture}. Use ops-transformer 6996a6d90.")
    if args.opapi and not Path(args.opapi).is_file():
        parser.error(f"Plan ACLNN library not found: {args.opapi}")
    return args


def check_step(state, expected, cache_before, stable, rows, capacity):
    import torch

    _, cache, _, slots, counts, tokens, destinations, status, modes, resident, table = state
    total, topk = expected.shape
    assert status[:total].min().item() >= 0
    assert modes.tolist() == ([1] + [2] * (rows - 1)) * (total // rows)
    owners = torch.arange(0, total, rows, dtype=torch.int32).repeat_interleave(rows)
    assert torch.equal(resident, owners)
    pages = capacity // 64
    assert torch.equal(table, owners[:, None] * pages + torch.arange(pages, dtype=torch.int32))

    for first in range(0, total, rows):
        group = slice(first, first + rows)
        valid = expected[group] >= 0
        assert (slots[group][~valid] == -1).all()
        assigned = slots[group][valid].long()
        assert ((assigned >= 0) & (assigned < capacity)).all()
        assert torch.equal(cache[first][assigned], expected[group][valid])

        # Count a shared token only once. Hits must come from the previous stable prefix.
        limit = stable[group].min().item()
        previous = {token for token in cache_before[first].tolist() if 0 <= token < limit}
        missing = sorted(set(expected[group][valid].tolist()) - previous)
        count = len(missing)
        assert counts[group].tolist() == [min(topk, max(0, count - i * topk)) for i in range(rows)]
        written = tokens[group].flatten()[:count]
        targets = destinations[group].flatten()[:count].long()
        assert written.tolist() == missing
        assert ((targets >= 0) & (targets < capacity)).all()
        assert torch.equal(cache[first][targets], written)
    return counts.sum().item()


def main():
    args = parse_args()
    try:
        import torch
        import torch_npu
        from check_sparse_kv_plan import Plan, TorchPlan, new_state, plan_capacity
    except ImportError as exc:
        raise SystemExit(f"Load the CANN, PyTorch and torch_npu environment first: {exc}") from exc

    fixture = SimpleNamespace(**runpy.run_path(str(args.fixture)))
    device = f"npu:{args.device}"
    torch_npu.npu.set_device(device)
    try:
        module_name = f"{args.qli_package}.ops.attention.quant_lightning_indexer_ordered"
        indexer = importlib.import_module(module_name).quant_lightning_indexer_ordered
        plan = Plan(args.opapi) if args.opapi else TorchPlan(args.plan_package)
    except (ImportError, OSError, AttributeError) as exc:
        raise SystemExit(f"Check the Ordered V1 and Plan vendors, wheels and --opapi: {exc}") from exc

    rows = fixture.ROWS
    requests = len(fixture.STEPS[0])
    total = requests * rows
    context = max(max(lengths) for lengths in fixture.STEPS)
    capacity = plan_capacity(rows)
    state = new_state(total, capacity, device)
    request_ids = torch.arange(requests, dtype=torch.int64, device=device)
    token_to_req = torch.arange(requests, dtype=torch.int32, device=device).repeat_interleave(rows)
    active = torch.tensor([total], dtype=torch.int32, device=device)

    cpu = fixture.Cache.allocate("cpu")
    npu = fixture.Cache.allocate(device)
    q_cpu = fixture.queries()
    query, weights, scales, ends = (tensor.to(device) for tensor in q_cpu)
    previous = (0,) * requests
    for lengths in fixture.STEPS:
        for request, (start, end) in enumerate(zip(previous, lengths)):
            cpu.append(request, start, end, cpu.table)
            npu.append(request, start, end, cpu.table)

        expected = fixture.reference(cpu, q_cpu, lengths)
        visible = torch.tensor(
            [length - rows + i + 1 for length in lengths for i in range(rows)],
            dtype=torch.int32,
        )
        previous_ends = torch.tensor(previous, dtype=torch.int32).repeat_interleave(rows)
        stable = torch.minimum(visible, previous_ends)
        cache_before = state[1].cpu()
        indices = indexer(
            query=query,
            key=npu.keys,
            weights=weights,
            query_dequant_scale=scales,
            key_dequant_scale=npu.scales,
            actual_seq_lengths_query=ends,
            actual_seq_lengths_key=torch.tensor(lengths, dtype=torch.int32, device=device),
            block_table=npu.table,
            **fixture.PARAMS,
        )
        assert indices.shape == (total, 1, fixture.K)
        topk = indices.squeeze(1)
        assert topk.data_ptr() == indices.data_ptr() and topk.is_contiguous()
        fixture.check(topk.cpu(), expected, ordered=True)
        inputs = [request_ids, topk, stable.to(device), visible.to(device), token_to_req, active]
        plan(inputs, state, capacity, context)
        fixture.check(topk.cpu(), expected, ordered=True)
        snapshot = [tensor.cpu() for tensor in state]
        misses = check_step(snapshot, expected, cache_before, stable, rows, capacity)
        previous = lengths
        print(f"PASS Ordered V1 -> Plan, lengths={lengths}, descriptors={misses}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run the verification with Python assertions enabled")
    main()
