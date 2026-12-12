# SPDX-License-Identifier: Apache-2.0
"""Measure SparseKvPlan kernel duration with fixed, independently checked inputs."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from check_sparse_kv_plan import Plan, new_state, plan_capacity  # noqa: E402

TOPK = 2048
PAGE = 64  # Plan.__call__ uses 64-token pages.


def make_case(args, scenario):
    """Adjacent selections share 1536 entries. All rows are fully visible."""
    width = args.mtp + 1
    rows = args.batch * width
    capacity = plan_capacity(width)
    count = TOPK + (width - 1) * 512
    gen = torch.Generator().manual_seed(args.seed)
    cache_gen = torch.Generator().manual_seed(args.seed ^ 0xBEEF)
    ids = torch.arange(1, args.batch + 1, dtype=torch.int64)
    query = torch.empty((rows, TOPK), dtype=torch.int32)
    lengths = torch.full((rows,), args.context, dtype=torch.int32)
    inputs = [
        ids,
        query,
        lengths,
        lengths.clone(),
        torch.arange(args.batch, dtype=torch.int32).repeat_interleave(width),
        torch.tensor([rows], dtype=torch.int32),
    ]
    initial = new_state(rows, capacity, "cpu")
    for i, first in enumerate(range(0, rows, width)):
        pool = torch.randperm(args.context, generator=gen, dtype=torch.int32)
        query[first : first + width] = pool[:count].unfold(0, TOPK, 512).sort().values
        if scenario == "hot":
            hits = 3 * count // 4
            residents = torch.cat((pool[:hits], pool[count : count + capacity - hits]))
            initial[0][first] = ids[i]
            initial[1][first] = residents[torch.randperm(capacity, generator=cache_gen)]
            initial[2][first] = torch.randperm(capacity, generator=cache_gen, dtype=torch.int32)
            if width > 1:
                initial[8][first] = 1
                initial[8][first + 1 : first + width] = 2
    return inputs, initial


def reference(inputs, initial):
    """CPU oracle for full rows, distinct residents and a fully stable prefix."""
    ids, query = inputs[:2]
    width = len(query) // len(ids)
    expected = [x.clone() for x in initial]
    last, cache, lru, current, counts, tokens, slots, _, modes, resident, table = expected
    pages = cache.size(1) // PAGE
    for i, first in enumerate(range(0, len(query), width)):
        group = slice(first, first + width)
        unique, inverse = torch.unique(query[group], sorted=True, return_inverse=True)
        owner = {token: slot for slot, token in enumerate(cache[first].tolist()) if token >= 0}
        missing = [t for t in unique.tolist() if t not in owner]
        protected = {owner[t] for t in unique.tolist() if t in owner}
        order = lru[first].tolist()
        available = [s for s in order if s not in protected]
        victims = available[: len(missing)]
        owner.update(zip(missing, victims))
        cache[first, victims] = torch.tensor(missing, dtype=torch.int32)
        lru[first] = torch.tensor(available[len(missing) :] + victims + [s for s in order if s in protected])
        current[group] = torch.tensor([owner[t] for t in unique.tolist()])[inverse]
        tokens[group].view(-1)[: len(missing)] = torch.tensor(missing)
        slots[group].view(-1)[: len(missing)] = torch.tensor(victims)
        counts[group] = (tokens[group] >= 0).sum(dim=1)
        last[first] = ids[i]
        if width > 1:
            modes[group] = 2
            modes[first] = 1
        resident[group] = first
        table[group] = first * pages + torch.arange(pages)
        torch.testing.assert_close(cache[first][current[group].long()], query[group])
        torch.testing.assert_close(lru[first].sort().values, torch.arange(cache.size(1), dtype=torch.int32))
    return expected


def durations(path, repeat):
    files = list(path.rglob("kernel_details.csv"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one kernel_details.csv in {path}, found {len(files)}")
    with files[0].open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = [
            f
            for f in reader.fieldnames or ()
            if f.strip() in ("Duration(us)", "Duration(µs)", "Duration(μs)")
        ]
        if len(fields) != 1:
            raise RuntimeError(f"Missing or ambiguous microsecond duration column in {files[0]}")
        values = [float(row[fields[0]]) for row in reader if row["Name"].strip() == "SparseKvPlan"]
    if len(values) != repeat or not all(math.isfinite(t) and t > 0 for t in values):
        raise RuntimeError(f"Expected {repeat} positive SparseKvPlan samples, got {values}")
    return values, files[0]


def measure(args, plan, device, scenario, inputs, initial, expected):
    import torch_npu

    rows = len(inputs[1])
    live_inputs = [x.to(device) for x in inputs]
    saved = [x.to(device) for x in initial]
    state = [x.clone() for x in saved]

    def once():
        for target, start in zip(state, saved):
            target.copy_(start)
        plan(live_inputs, state, initial[1].size(1), args.context)
        for actual, ref in zip(live_inputs, inputs):
            torch.testing.assert_close(actual.cpu(), ref, rtol=0, atol=0)
        for index, (actual, ref) in enumerate(zip(state, expected)):
            # Only the status prefix is public. The remainder is kernel scratch.
            if index == 7:
                actual, ref = actual[:rows], ref[:rows]
            torch.testing.assert_close(actual.cpu(), ref, rtol=0, atol=0, msg=f"state[{index}] mismatch")

    for _ in range(args.warmup):
        once()
    path = args.output / scenario
    path.mkdir()
    profiler = torch_npu.profiler
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        on_trace_ready=profiler.tensorboard_trace_handler(str(path)),
    ) as prof:
        for _ in range(args.repeat):
            once()
            prof.step()
    times, source = durations(path, args.repeat)
    p50, p95 = (
        torch.tensor(times, dtype=torch.float64)
        .quantile(torch.tensor([0.50, 0.95], dtype=torch.float64))
        .tolist()
    )
    print(f"{scenario} P50/P95 = {p50:.3f}/{p95:.3f} us, n={len(times)}")
    return {"p50_us": p50, "p95_us": p95, "samples_us": times, "csv": str(source.relative_to(args.output))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true", help="check synthetic inputs and reference only")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--opapi", type=Path)
    parser.add_argument("--output", type=Path, help="new output directory")
    parser.add_argument("--batch", type=int, default=14)
    parser.add_argument("--mtp", type=int, choices=range(8), default=3)
    parser.add_argument("--context", type=int, default=204800)
    parser.add_argument("--scenario", choices=["cold", "hot", "both"], default="both")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()
    capacity = plan_capacity(args.mtp + 1)
    count = TOPK + args.mtp * 512
    minimum = count if args.scenario == "cold" else capacity + count // 4
    if not minimum <= args.context <= 1048576:
        parser.error(f"this fixture requires {minimum} <= context <= 1048576")
    if args.batch < 1 or args.repeat < 1 or args.warmup < 0:
        parser.error("batch and repeat must be positive, warmup must be nonnegative")
    if not args.cpu_only:
        if not args.opapi or not args.opapi.is_file() or not args.output:
            parser.error("device profiling requires --opapi pointing to libcust_opapi.so and --output")
        import torch_npu  # noqa: F401

        device = torch.device(f"npu:{args.device}")
        torch.npu.set_device(device)
        plan = Plan(str(args.opapi.resolve()))
        args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    for scenario in ("cold", "hot") if args.scenario == "both" else (args.scenario,):
        inputs, initial = make_case(args, scenario)
        expected = reference(inputs, initial)
        misses = expected[4].view(args.batch, -1).sum(dim=1)
        if not (misses == (count if scenario == "cold" else count // 4)).all():
            raise RuntimeError("Unexpected synthetic miss count")
        print(f"{scenario} CPU reference OK, union={count}, misses={misses[0].item()} per request")
        if not args.cpu_only:
            results[scenario] = measure(args, plan, device, scenario, inputs, initial, expected)
    if results:
        report = {"config": vars(args), "capacity": capacity, "union_per_request": count, "results": results}
        (args.output / "summary.json").write_text(json.dumps(report, default=str, indent=2) + "\n")


if __name__ == "__main__":
    main()
