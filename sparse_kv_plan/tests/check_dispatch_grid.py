# SPDX-License-Identifier: Apache-2.0
"""Check real launch grids and cold/hot outputs around the platform's AIV boundaries."""
import argparse
import csv
from pathlib import Path

import torch
import torch_npu

from check_sparse_kv_plan import Plan, new_state, plan_capacity


def check_case(plan, device, width, requests):
    rows = requests * width
    capacity = plan_capacity(width)
    context = 1048576
    # Each request uses all quarters of the context, with partial overlap across rows.
    group = torch.arange(width, dtype=torch.int32)[:, None] + 500 * torch.arange(2048, dtype=torch.int32)
    group[1::2, ::2] -= 1
    tokens = group.repeat(requests, 1).to(device)
    limit = torch.full((rows,), context, dtype=torch.int32, device=device)
    inputs = [torch.arange(requests, dtype=torch.int64, device=device), tokens, limit, limit,
              torch.arange(requests, dtype=torch.int32, device=device).repeat_interleave(width),
              torch.tensor([rows], dtype=torch.int32, device=device)]
    state = new_state(rows, capacity, device)
    union = torch.unique(group, sorted=True)
    expected = torch.searchsorted(union, group).int().repeat(requests, 1)
    for misses in (union.numel(), 0):
        plan(inputs, state, capacity, context)
        assert (state[7][:rows] >= 0).all().item()
        assert (state[4].reshape(requests, width).sum(1) == misses).all().item()
        torch.testing.assert_close(state[3].cpu(), expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--opapi', required=True)
    parser.add_argument('--aiv-count', required=True, type=int, help='expected AIV count of the test device')
    parser.add_argument('--trace', required=True, type=Path, help='new profiler output directory')
    args = parser.parse_args()
    args.trace.mkdir(parents=True, exist_ok=False)
    device = torch.device('npu:0')
    torch.npu.set_device(device)
    plan = Plan(args.opapi)
    n = args.aiv_count
    cases = []
    profiler = torch_npu.profiler
    with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                          on_trace_ready=profiler.tensorboard_trace_handler(str(args.trace))) as prof:
        for width in (1, 2, 3, 4, 5, 8):
            for requests in (n // 4, n // 4 + 1, n // 2, n // 2 + 1, n + 1):
                check_case(plan, device, width, requests)
                shards = 4 if width > 1 and requests <= n // 4 else (2 if requests <= n // 2 else 1)
                cases.append((width - 1, requests, min(requests * shards, n)))
                prof.step()
    raw, = args.trace.rglob('kernel_details.csv')
    with raw.open() as stream:
        blocks = [int(row['Block Num']) for row in csv.DictReader(stream) if row['Name'].strip() == 'SparseKvPlan']
    assert len(blocks) == 2 * len(cases), (len(blocks), len(cases))
    for i, (mtp, requests, expected) in enumerate(cases):
        assert blocks[2*i:2*i+2] == [expected, expected], (mtp, requests, blocks[2*i:2*i+2], expected)
        print(f'PASS MTP{mtp} batch={requests} cold/hot blocks={expected}')


if __name__ == '__main__':
    main()
