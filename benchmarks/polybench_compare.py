#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors
"""Reproducible accuracy-vs-throughput Pareto benchmark using the MIT `polybench` framework.

Consumes strictly:
  - `polybench` (MIT): federated `.pbench` shards, multi-lane runner, and standard evaluators
  - `polypp` (PyPI / polypp-releases binary wheel) + NumPy baselines
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polybench as pb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters.python.numpy_adapters import NumpyBatchedEigvalsAdapter  # noqa: E402
from adapters.python.polypp_py_adapter import PolyppBatchAdapter, PolyppRealOnlyAdapter  # noqa: E402


DEFAULT_MANIFEST_URL = (
    "https://raw.githubusercontent.com/cristianburrini/polybench/master/manifests/public_manifest.json"
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run polypp vs NumPy Pareto comparison via polybench")
    ap.add_argument("--manifest", action="append", default=None, help="Path or URL to polybench manifest.json")
    ap.add_argument("--cache-dir", default=None, help="Local shard cache directory")
    ap.add_argument("--tag", action="append", dest="tags", help="Filter shards by tag")
    ap.add_argument("--dataset", action="append", dest="ids", help="Filter shards by dataset id")
    ap.add_argument("--mode", choices=["full", "sample"], default="sample")
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=0x20261213)
    ap.add_argument("--per-dataset", type=int, default=1000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--include-certified", action="store_true")
    ap.add_argument("--include-diagnosed", action="store_true")
    ap.add_argument("--include-realonly", action="store_true")
    ap.add_argument("--report-json", default="benchmarks/results/polybench_pareto.json")
    ap.add_argument("--report-md", default="")
    args = ap.parse_args()

    manifests = args.manifest or [DEFAULT_MANIFEST_URL]
    store = pb.DatasetStore.from_manifests(manifests, cache_dir=args.cache_dir)
    datasets = store.select(ids=args.ids, tags=args.tags)
    if not datasets:
        print("No matching datasets found.", file=sys.stderr)
        return 2

    adapters = [
        PolyppBatchAdapter(precision_bits=53, omp=True, certified=False),
        NumpyBatchedEigvalsAdapter(),
    ]
    if args.include_certified:
        adapters.insert(1, PolyppBatchAdapter(precision_bits=53, omp=True, certified=True))
    if args.include_diagnosed:
        adapters.insert(1, PolyppBatchAdapter(precision_bits=53, omp=True, diagnosed=True))

    runner = pb.Runner(
        evaluators=[
            pb.ForwardAccuracyEvaluator(),
            pb.BackwardStabilityEvaluator(),
            pb.RealRootEvaluator(),
            pb.CertificationSoundnessEvaluator(),
            pb.DiagnosticsCalibrationEvaluator(),
            pb.WarmStartEvaluator(),
            pb.PerformanceEvaluator(warmup=1, repeats=args.repeats),
        ]
    )
    report = runner.compare(
        adapters=adapters,
        datasets=datasets,
        mode=args.mode,
        seed=args.seed,
        per_dataset=args.per_dataset,
    )
    if args.include_realonly:
        real_runner = pb.Runner(
            evaluators=[
                pb.RealRootEvaluator(),
                pb.PerformanceEvaluator(warmup=1, repeats=args.repeats),
            ]
        )
        real_rep = real_runner.run_solver(
            PolyppRealOnlyAdapter(omp=True),
            datasets=datasets,
            mode=args.mode,
            seed=args.seed,
            per_dataset=args.per_dataset,
            eval_mode=pb.EvalMode.REAL_ONLY,
        )
        report.solvers.append(real_rep)

    if args.report_json:
        report.write_json(args.report_json)
        print(f"Wrote JSON report: {args.report_json}")
    if args.report_md:
        Path(args.report_md).write_text(report.to_markdown(), encoding="utf-8")
    report.print_pareto_table()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
