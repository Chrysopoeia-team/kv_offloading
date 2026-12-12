# SPDX-License-Identifier: Apache-2.0
"""Replay the MTP3 HiSparse comparison in an existing vLLM-Ascend checkout."""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

BASE = "1aa6c4c95464f039a2291d957fe9cb53380ada10"
PLUGIN = "780f8912b54c922bc4cebe8167cf8f87bfc10855"
OPS = "6996a6d90c0a3c97a45d78da91f20ae14ee48bc0"
PACKAGE = "cann_ops_transformer_sparsekvplan"
REPEAT = 20


class Suite(NamedTuple):
    name: str
    tokens: int
    table_tokens: int
    batches: tuple[int, ...]
    scenarios: tuple[str, ...]
    stage: bool


SUITES = (
    Suite("main", 204800, 1048576, (2, 14, 32), ("hot", "cold"), True),
    Suite("boundary", 204800, 204800, (1, 8, 16, 17, 28), ("hot",), True),
    Suite("long", 358400, 1048576, (2, 14, 32), ("hot",), False),
    Suite("limit", 1048576, 1048576, (2, 14, 32), ("hot",), False),
)


def verify_checkout(root, revision, paths, parent=None):
    git = ["git", "--no-optional-locks", "-C", str(root)]
    refs = ["HEAD", "HEAD^"] if parent else ["HEAD"]
    actual = subprocess.check_output([*git, "rev-parse", *refs], text=True).splitlines()
    if actual != ([revision, parent] if parent else [revision]):
        raise ValueError(f"Expected {revision} at {root}, got {actual}")
    subprocess.run([*git, "diff", "--exit-code", "--name-only", "HEAD", "--", *paths], check=True)


def check_runtime(ops, library, device):
    import torch
    import torch_npu

    torch.npu.set_device(device)
    cores = int(torch.npu.get_device_properties(device).vector_core_num)
    if not 2 <= cores // 4 < 32:
        raise ValueError(f"Expected both MTP3 backends to be exercised, got {cores} AIVs")

    # The vendor build rewrites the Python builder import and copies its C++ source.
    spec = importlib.util.find_spec(PACKAGE)
    if not spec or not spec.origin:
        raise RuntimeError(f"Install the {PACKAGE} wheel to run the external baseline")
    installed = Path(spec.origin).parent
    src = ops / "attention/sparse_kv_plan/torch_extension"
    wrapper = installed / "ops/attention/sparse_kv_plan/sparse_kv_plan.py"
    expected = (
        (src / "sparse_kv_plan.py")
        .read_text()
        .replace("cann_ops_transformer.op_builder", PACKAGE + ".op_builder")
    )
    adapter = installed / "csrc/attention/sparse_kv_plan.cpp"
    if (
        wrapper.read_text() != expected
        or adapter.read_bytes() != (src / "csrc/sparse_kv_plan.cpp").read_bytes()
    ):
        raise ValueError(f"Historical replay requires the original SparseKvPlan bindings from {OPS}")
    with library.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "base": BASE,
        "plugin": PLUGIN,
        "ops": OPS,
        "binding_sha256": digest,
        "vector_cores": cores,
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
    }


def paired_results(suite, summaries, cores):
    pairs = {(r["batch"], r["scenario"], r["variant"]): r for r in summaries}
    keys = {(b, s, v) for b in suite.batches for s in suite.scenarios for v in ("peer", "auto")}
    if len(summaries) != len(keys) or set(pairs) != keys:
        raise ValueError(f"{suite.name}: incomplete or duplicate benchmark cases")
    for batch in suite.batches:
        for scenario in suite.scenarios:
            peer, auto = (pairs[batch, scenario, variant] for variant in ("peer", "auto"))
            for entry in (peer, auto):
                fused = entry["variant"] == "auto" and batch > cores // 4
                expected = {
                    "context": suite.tokens,
                    "table_context": suite.table_tokens,
                    "stage_descriptors": suite.stage,
                    "repeat": REPEAT,
                    "rows": batch * 4,
                    "references": batch * 8174,
                    "unique": batch * 4124,
                    "misses": batch * (825 if scenario == "hot" else 4124),
                    "fused": fused,
                }
                if any(entry[k] != value for k, value in expected.items()):
                    raise ValueError(f"Wrong case, input or backend in {entry['csv']}")
                samples = entry["samples_us"]["span"]
                if len(samples) != REPEAT or not all(math.isfinite(x) and x > 0 for x in samples):
                    raise ValueError(f"Invalid device samples in {entry['csv']}")
                percentiles = statistics.quantiles(samples, n=100, method="inclusive")
                if any(not math.isclose(entry["span"][f"p{q}_us"], percentiles[q - 1]) for q in (50, 95)):
                    raise ValueError(f"Inconsistent sample percentiles in {entry['csv']}")
                if ("HisparseOrderedResolve" if fused else "SparseKvPlan") not in entry["kernels"]:
                    raise ValueError(f"Unexpected device kernel in {entry['csv']}")
            old, new = peer["span"], auto["span"]
            yield {
                "tokens": suite.tokens,
                "table_tokens": suite.table_tokens,
                "batch": batch,
                "state": scenario,
                "stage_descriptors": int(suite.stage),
                "backend": "fused" if auto["fused"] else "split",
                "samples": REPEAT,
                "peer_p50_us": old["p50_us"],
                "peer_p95_us": old["p95_us"],
                "auto_p50_us": new["p50_us"],
                "auto_p95_us": new["p95_us"],
                "reduction_pct": round(100 * (1 - new["p50_us"] / old["p50_us"]), 3),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", required=True, type=Path, help="vLLM-Ascend checkout")
    parser.add_argument("--ops", required=True, type=Path, help="ops-transformer checkout")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--library", type=Path, help="Torch library registering _C_ascend.hisparse_ordered_resolve"
    )
    parser.add_argument("--output", type=Path, help="New output directory for NPU measurements")
    parser.add_argument(
        "--cpu-only", action="store_true", help="Check source revisions and exercise the CPU oracle"
    )
    args = parser.parse_args()
    if not args.cpu_only and (not args.library or not args.output or args.device < 0):
        parser.error("Device runs require --library, --output and a nonnegative --device")
    verify_checkout(args.plugin, PLUGIN, ["benchmarks/hisparse", "vllm_ascend", "csrc"], BASE)
    verify_checkout(args.ops, OPS, ["attention/sparse_kv_plan", "torch_extension"])
    bench = args.plugin / "benchmarks/hisparse"
    if not args.cpu_only:
        runtime = check_runtime(args.ops, args.library, args.device)
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "versions.json").write_text(json.dumps(runtime, indent=2) + "\n")
    rows = []
    for suite in SUITES:
        cmd = [
            sys.executable,
            "-B",
            str(bench / "benchmark_ordered_plan.py"),
            "--context",
            str(suite.tokens),
            "--batch",
            *map(str, suite.batches),
            "--scenarios",
            *suite.scenarios,
        ]
        if suite.tokens != suite.table_tokens:
            cmd.extend(["--table-context", str(suite.table_tokens)])
        cmd.extend(["--stage-descriptors"] if suite.stage else ["--slots32", "--strided"])
        if args.cpu_only:
            print(f"CPU reference: {suite.name}", flush=True)
            subprocess.run([*cmd, "--cpu-only"], check=True)
            continue
        trace = args.output / suite.name
        summary = trace.with_suffix(".json")
        subprocess.run(
            [
                *cmd,
                "--variants",
                "peer",
                "auto",
                "--warmup",
                "8",
                "--repeat",
                str(REPEAT),
                "--device",
                str(args.device),
                "--library",
                str(args.library.resolve()),
                "--profile-dir",
                str(trace),
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(bench / "summarize_ordered_plan.py"),
                str(trace),
                "--output",
                str(summary),
            ],
            check=True,
        )
        rows.extend(paired_results(suite, json.loads(summary.read_text()), runtime["vector_cores"]))
    if rows:
        with (args.output / "matrix.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
