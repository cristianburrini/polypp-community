#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors
"""Reproducible accuracy-vs-throughput Market Comparison benchmark using `polybench` (MIT).

Consumes strictly:
  - `polybench` (MIT): federated `.pbench` shards, multi-lane runner, standard evaluators, dashboard engine
  - `polypp` (PyPI / polypp-releases binary wheel) + NumPy, SciPy, and closed-form Ferrari baselines
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polybench as pb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters.python.numpy_adapters import (  # noqa: E402
    FerrariNumpyAdapter,
    NumpyBatchedEigvalsAdapter,
    NumpyRootsLoopAdapter,
    ScipyCompanionAdapter,
)
from adapters.python.polypp_py_adapter import PolyppBatchAdapter, PolyppRealOnlyAdapter  # noqa: E402


DEFAULT_MANIFEST_URL = (
    "https://raw.githubusercontent.com/cristianburrini/polybench/v1.9.1/manifests/public_manifest.json"
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run polypp vs Python market baselines via polybench")
    ap.add_argument("--manifest", action="append", default=None, help="Path or URL to polybench manifest.json")
    ap.add_argument("--cache-dir", default=None, help="Local shard cache directory")
    ap.add_argument("--tag", action="append", dest="tags", help="Filter shards by tag")
    ap.add_argument("--exclude-tag", action="append", dest="exclude_tags", help="Exclude shards carrying tag")
    ap.add_argument("--recommended-for", default=None, help="Filter shards by recommended_for tier (e.g. pr_gate, soak)")
    ap.add_argument("--dataset", action="append", dest="ids", help="Filter shards by dataset id")
    ap.add_argument("--mode", choices=["full", "sample"], default="sample")
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=0x20261214)
    ap.add_argument("--per-dataset", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--min-bench-ms", type=float, default=5000.0,
                    help="Minimum sustained timed window in ms per dataset (default 5000 ms = 5s; use 30000 for 30s soak)")
    ap.add_argument("--include-certified", action="store_true")
    ap.add_argument("--include-diagnosed", action="store_true")
    ap.add_argument("--include-realonly", action="store_true")
    ap.add_argument("--include-f32", action="store_true")
    ap.add_argument("--include-scipy", action="store_true")
    ap.add_argument("--include-ferrari", action="store_true")
    ap.add_argument("--include-numpy-roots", action="store_true")
    ap.add_argument("--all-competitors", action="store_true", help="Enable all polypp modes + NumPy/SciPy/Ferrari")
    ap.add_argument("--report-json", default="benchmarks/results/polybench_pareto.json")
    ap.add_argument("--report-md", default="")
    args = ap.parse_args()

    if args.all_competitors:
        args.include_certified = True
        args.include_diagnosed = True
        args.include_realonly = True
        args.include_f32 = True
        args.include_scipy = True
        args.include_ferrari = True
        args.include_numpy_roots = True

    manifests = args.manifest or [DEFAULT_MANIFEST_URL]
    store = pb.DatasetStore.from_manifests(manifests, cache_dir=args.cache_dir)
    entries = store.query(
        ids=args.ids,
        tags=args.tags,
        exclude_tags=args.exclude_tags,
        recommended_for=args.recommended_for,
    )
    if not entries:
        print("No matching datasets found.", file=sys.stderr)
        return 2

    adapters: list[pb.SolverAdapter] = [
        PolyppBatchAdapter(precision_bits=53, omp=True, certified=False),
    ]
    if args.include_f32:
        adapters.append(PolyppBatchAdapter(precision_bits=24, omp=True, certified=False))
    if args.include_certified:
        adapters.append(PolyppBatchAdapter(precision_bits=53, omp=True, certified=True))
    if args.include_diagnosed:
        adapters.append(PolyppBatchAdapter(precision_bits=53, omp=True, diagnosed=True))

    adapters.append(NumpyBatchedEigvalsAdapter())
    if args.include_numpy_roots:
        adapters.append(NumpyRootsLoopAdapter())
    if args.include_scipy:
        adapters.append(ScipyCompanionAdapter())
    if args.include_ferrari:
        adapters.append(FerrariNumpyAdapter())

    runner = pb.Runner(
        evaluators=[
            pb.ForwardAccuracyEvaluator(),
            pb.BackwardStabilityEvaluator(),
            pb.RealRootEvaluator(),
            pb.CertificationSoundnessEvaluator(),
            pb.DiagnosticsCalibrationEvaluator(),
            pb.WarmStartEvaluator(),
            pb.PerformanceEvaluator(warmup=1, repeats=args.repeats, min_bench_ms=args.min_bench_ms),
        ]
    )
    report = runner.compare_streaming(
        store,
        entries,
        adapters=adapters,
        mode=args.mode,
        seed=args.seed,
        per_dataset=args.per_dataset,
    )
    if args.include_realonly:
        real_runner = pb.Runner(
            evaluators=[
                pb.RealRootEvaluator(),
                pb.PerformanceEvaluator(warmup=1, repeats=args.repeats, min_bench_ms=args.min_bench_ms),
            ]
        )
        real_br = real_runner.compare_streaming(
            store,
            entries,
            adapters=[PolyppRealOnlyAdapter(omp=True)],
            mode=args.mode,
            seed=args.seed,
            per_dataset=args.per_dataset,
            eval_mode=pb.EvalMode.REAL_ONLY,
        )
        report.solvers.extend(real_br.solvers)

    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        report.write_json(args.report_json)
        print(f"Wrote JSON report: {args.report_json}")
    if args.report_md:
        Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_md).write_text(report.to_markdown(), encoding="utf-8")
    report.print_pareto_table()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
