# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors
"""Automated verification tests for the polypp benchmark suite, JSON outputs, notebooks, and whitepaper."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import nbformat
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"
RESULTS_DIR = BENCH_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
NOTEBOOKS_DIR = BENCH_DIR / "notebooks"
WHITEPAPER_PATH = BENCH_DIR / "WHITEPAPER.md"

EXPECTED_DEGREES = [2, 3, 4, 6, 8, 10, 16, 32, 64]
EXPECTED_FIGURES = [
    "fig01_cpp_throughput_vs_degree.png",
    "fig02_python_vs_numpy.png",
    "fig03_domain_workloads.png",
    "fig04_isa_and_omp_scaling.png",
    "fig05_warm_start_and_high_degree.png",
    "fig06_accuracy_stress_heatmap.png",
    "fig07_mixed_batch_pareto.png",
    "fig08_certified_disks_visual.png",
    "fig09_pareto_frontier.png",
]
EXPECTED_NOTEBOOKS = [
    "01_throughput_and_scaling.ipynb",
    "02_accuracy_and_certification.ipynb",
    "03_executive_summary_and_nag_comparison.ipynb",
]


def _load_json(path: Path) -> dict:
    assert path.is_file(), f"Missing benchmark results file: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_cpp_results_schema_and_invariants() -> None:
    data = _load_json(RESULTS_DIR / "cpp_results.json")
    meta = data["metadata"]
    assert meta["polypp_version"]
    assert meta["compiler"]
    assert meta["max_threads"] >= 1
    assert meta["competitors"]["eigen"] is not None
    assert meta["competitors"]["gsl"] is not None
    assert meta["competitors"]["mpsolve"] is not None

    # 1. Throughput vs degree
    thr = data["throughput_vs_degree"]
    assert [r["degree"] for r in thr] == EXPECTED_DEGREES
    for r in thr:
        for key in ("polypp_fp64_1t", "polypp_fp64_omp", "polypp_fp32_omp", "polypp_certified_omp", "eigen_omp", "gsl_omp", "mpsolve_approx_1t"):
            assert key in r, f"Missing {key} for deg={r['degree']}"
            ns = r[key]["median_ns"]
            assert math.isfinite(ns) and ns > 0.0
        # Backward error sanity on well-conditioned random polynomials
        assert r["polypp_fp64_omp"]["max_berr"] < 1e-11
        # polypp OMP must substantially beat Eigen OMP and MPSolve across all tested degrees
        assert r["polypp_fp64_omp"]["median_ns"] < r["eigen_omp"]["median_ns"]
        assert r["polypp_fp64_omp"]["median_ns"] < r["mpsolve_approx_1t"]["median_ns"]

    # 2. Domain workloads (all 5 expected)
    doms = data["domain_workloads"]
    assert len(doms) == 5
    for d in doms:
        assert d["polypp_primary_omp"]["median_ns"] < d["eigen_omp"]["median_ns"]

    # 3. Runtime ISA dispatch & OpenMP scaling
    isa_cmp = data["isa_and_thread_scaling"]["isa_comparison"]
    assert len(isa_cmp) == 4
    for r in isa_cmp:
        assert "scalar" in r["isas"]
        if "avx2_fma" in r["isas"]:
            assert r["isas"]["avx2_fma"]["1t"]["median_ns"] < r["isas"]["scalar"]["1t"]["median_ns"]

    # 4. Warm-start continuation
    warm = data["warm_start_continuation"]
    assert len(warm) == 4
    for r in warm:
        # Small perturbation (delta=1e-6) must achieve near-100% hit rate
        d_small = r["deltas"][0]
        assert d_small["hit_rate_pct"] >= 95.0

    # 5. High-degree scalar O(D^2) vs O(D^3)
    hd = data["high_degree_scalar"]
    assert len(hd) >= 4
    assert hd[-1]["polypp_rpoly"]["median_ns"] < hd[-1]["eigen"]["median_ns"]

    # 6. Accuracy stress suite
    acc = {r["id"]: r for r in data["accuracy_stress_suite"]}
    assert len(acc) == 10
    for cid in ("near_biquadratic_q4", "toms_remark2022_c25", "wide_scale_d4", "wilkinson_10", "wilkinson_15", "mignotte_10", "shifted_triple_cluster"):
        c = acc[cid]["polypp_certified_dd106"]
        assert c["all_certified"] is True, f"{cid} should be certified"
        assert c["max_ferr"] < 1e-11, f"{cid} certified forward error too large: {c['max_ferr']}"
    # Exact multiplicity-4 root must detect cluster multiplicity 4
    assert acc["exact_mult4_root"]["polypp_certified_dd106"]["max_cluster_mult"] == 4

    # 7. Mixed-batch selective escalation
    mb = data["mixed_batch_escalation"]
    assert mb["polypp_certified_omp"]["escalated_lanes"] >= mb["n_hard_injected"]
    assert mb["polypp_certified_omp"]["certified_roots_pct"] >= 99.9
    assert mb["polypp_certified_omp"]["hard_lane_max_ferr"] < 1e-12
    assert mb["polypp_certified_omp"]["timing"]["median_ns"] < mb["mpsolve_isolate_1t"]["timing"]["median_ns"]


def test_python_results_schema_and_oracle_soundness() -> None:
    data = _load_json(RESULTS_DIR / "python_results.json")
    assert data["metadata"]["has_mpmath"] is True

    thr = data["throughput_vs_degree"]
    assert [r["degree"] for r in thr] == EXPECTED_DEGREES
    for r in thr:
        assert r["polypp_soa_fp64_omp"]["median_ns"] < r["np_eigvals_batched"]["median_ns"]
        assert r["polypp_soa_fp64_omp"]["median_ns"] < r["np_roots"]["median_ns"]
        assert r["polypp_warm_hit_pct"] >= 95.0

    # 80-digit mpmath oracle: ZERO false certifications across all 10 stress cases!
    oracle = data["accuracy_oracle_suite"]
    assert len(oracle) == 10
    for r in oracle:
        assert r["polypp_certified"]["disks_sound"] is True, f"Unsound certified disk on {r['id']}"

    mb = data["mixed_batch_escalation"]
    assert mb["polypp_certified_omp"]["hard_lane_max_ferr"] < 1e-12
    assert mb["polypp_certified_omp"]["certified_roots_pct"] >= 99.9


@pytest.mark.parametrize("nb_name", EXPECTED_NOTEBOOKS)
def test_executed_notebooks_clean_and_populated(nb_name: str) -> None:
    nb_path = NOTEBOOKS_DIR / nb_name
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"
    nb = nbformat.read(nb_path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 2
    for idx, cell in enumerate(code_cells):
        assert cell.execution_count is not None, f"{nb_name} code cell {idx} was not executed"
        assert len(cell.outputs) > 0, f"{nb_name} code cell {idx} has no outputs"
        for out in cell.outputs:
            assert out.output_type != "error", f"{nb_name} cell {idx} has error: {out.get('ename')}: {out.get('evalue')}"


@pytest.mark.parametrize("fig_name", EXPECTED_FIGURES)
def test_generated_figures_valid_png(fig_name: str) -> None:
    fig_path = FIGURES_DIR / fig_name
    assert fig_path.is_file(), f"Missing figure: {fig_path}"
    raw = fig_path.read_bytes()
    assert len(raw) > 10_000, f"Figure too small ({len(raw)} bytes): {fig_name}"
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Not a valid PNG: {fig_name}"


def test_benchmarks_use_public_sdk_only() -> None:
    """Ensure benchmarks/ has zero private source-tree references and consumes strictly released binaries."""
    forbidden = (
        "poly_batch.hpp",
        "poly_batch_omp.hpp",
        "poly_batch_warm.hpp",
        "poly_batch_certified.hpp",
        "poly_adaptive.hpp",
        "rpoly.hpp",
        "cpoly.hpp",
        "rpolyvp.hpp",
        "cpolyvp.hpp",
        "quartic.hpp",
        "polypp_core",
        "add_subdirectory",
        "bindings/python",
        "build_lib.py",
        "api/include",
    )
    check_files = (
        list((BENCH_DIR / "cpp").rglob("*"))
        + list((BENCH_DIR / "python").rglob("*.py"))
        + list((BENCH_DIR / "adapters").rglob("*.py"))
        + list((BENCH_DIR / "adapters").rglob("*.hpp"))
        + list((BENCH_DIR / "adapters").rglob("*.cpp"))
        + list((REPO_ROOT / "demos").rglob("*.hpp"))
        + list((REPO_ROOT / "demos").rglob("*.cpp"))
        + list((REPO_ROOT / "demos").rglob("CMakeLists.txt"))
        + [p for p in (REPO_ROOT / "utilities").rglob("*") if p.suffix in {".hpp", ".cpp", ".py", ".txt"}]
        + [
            p
            for p in (REPO_ROOT / "integrations").rglob("*")
            if p.is_file()
            and p.suffix in {".rs", ".c", ".h", ".m", ".jl", ".cs", ".toml", ".csproj", ".md"}
            and not any(part in {"target", "bin", "obj"} for part in p.parts)
        ]
        + [
            BENCH_DIR / "CMakeLists.txt",
            BENCH_DIR / "run_benchmarks.py",
            BENCH_DIR / "polybench_compare.py",
            BENCH_DIR / "notebooks" / "build_notebooks.py",
        ]
    )
    for path in check_files:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Private source reference {token!r} found in {path}"


def test_raytrace_showcase_readme_and_assets() -> None:
    """Verify the visual showcase demo has self-contained docs, valid PNG assets, and public SDK includes only."""
    demo_dir = REPO_ROOT / "demos" / "raytrace_showcase"
    readme = demo_dir / "README.md"
    assert readme.is_file(), f"Missing showcase README: {readme}"
    assert (demo_dir / "CMakeLists.txt").is_file()
    for src_name in ("main.cpp", "math3d.hpp", "solvers.hpp", "renderer.hpp", "hud_font.hpp", "png_writer.hpp", "sys_affinity.hpp", "ui_panel.hpp", "studio_props.hpp"):
        assert (demo_dir / "src" / src_name).is_file(), f"Missing showcase source: {src_name}"

    text = readme.read_text(encoding="utf-8")
    for match in re.finditer(r"!\[[^\]]*\]\(([^)#]+)\)", text):
        target = match.group(1).strip()
        if target.startswith(("http://", "https://")):
            continue
        resolved = (demo_dir / target).resolve()
        assert resolved.is_file(), f"Broken image link in showcase README: {target}"
        raw = resolved.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG asset: {target}"
        assert len(raw) < 1_000_000, f"Showcase PNG asset should be compressed (<1 MB): {target} ({len(raw)} bytes)"


def test_integrations_layout_spdx_and_links() -> None:
    """Verify Rust, MATLAB/Octave MEX, Julia, and C# bindings have docs, examples, tests, MIT headers, and valid links."""
    integ_dir = REPO_ROOT / "integrations"
    assert (integ_dir / "README.md").is_file()

    expected_langs = {
        "rust": ("Cargo.toml", "polypp/tests/integration.rs", "polypp/examples"),
        "matlab": ("src/polypp_mex.c", "tests/run_tests.m", "examples"),
        "julia": ("Project.toml", "test/runtests.jl", "examples"),
        "csharp": ("Polypp.sln", "tests/Polypp.Tests/PolyppSolverTests.cs", "examples"),
    }
    for lang, (entry_rel, test_rel, ex_rel) in expected_langs.items():
        lang_dir = integ_dir / lang
        assert (lang_dir / "README.md").is_file(), f"Missing README for {lang}"
        assert (lang_dir / entry_rel).is_file(), f"Missing entry file for {lang}: {entry_rel}"
        assert (lang_dir / test_rel).is_file(), f"Missing test file for {lang}: {test_rel}"
        ex_dir = lang_dir / ex_rel
        assert ex_dir.is_dir(), f"Missing examples directory for {lang}: {ex_rel}"
        ex_entries = [p for p in ex_dir.iterdir() if not p.name.startswith(".")]
        assert len(ex_entries) >= 4, f"Expected at least 4 examples for {lang}, found {len(ex_entries)}"

    # Verify relative links in all integration READMEs stay inside the repository and resolve.
    for readme in [integ_dir / "README.md", *(integ_dir / lang / "README.md" for lang in expected_langs)]:
        text = readme.read_text(encoding="utf-8")
        for match in re.finditer(r"!?\[[^\]]*\]\(([^)#]+)", text):
            target = match.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            resolved = (readme.parent / target).resolve()
            assert resolved.exists(), f"Broken link in {readme}: {target} -> {resolved}"
            resolved.relative_to(REPO_ROOT.resolve())

    # Verify MIT SPDX headers across all integration source files.
    source_suffixes = {".rs", ".c", ".m", ".jl", ".cs"}
    for path in integ_dir.rglob("*"):
        if not path.is_file() or path.suffix not in source_suffixes:
            continue
        if any(part in {"target", "bin", "obj"} for part in path.parts):
            continue
        head = path.read_text(encoding="utf-8")[:200]
        assert "SPDX-License-Identifier: MIT" in head, f"Missing MIT SPDX header in {path}"


def test_whitepaper_exists_and_links_resolve() -> None:
    assert WHITEPAPER_PATH.is_file(), f"Missing whitepaper: {WHITEPAPER_PATH}"
    text = WHITEPAPER_PATH.read_text(encoding="utf-8")
    assert len(text) > 5000
    assert "MPSolve" in text and "Eigen" in text and "NumPy" in text and "NAG" in text

    # Every relative markdown image/file link in WHITEPAPER.md must resolve inside benchmarks/ (self-contained for polypp-community)
    for match in re.finditer(r"!?\[[^\]]*\]\(([^)#]+)", text):
        target = match.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        assert not target.startswith(".."), f"Link escapes benchmarks/ directory: {target}"
        resolved = (WHITEPAPER_PATH.parent / target).resolve()
        assert resolved.exists(), f"Broken link in WHITEPAPER.md: {target} -> {resolved}"


def test_polybench_community_adapters(tmp_path: Path) -> None:
    """Verify community NumPy adapters execute cleanly under polybench."""
    pb = pytest.importorskip("polybench")
    import sys
    import numpy as np

    sys.path.insert(0, str(BENCH_DIR))
    from adapters.python.numpy_adapters import (
        FerrariNumpyAdapter,
        NumpyBatchedEigvalsAdapter,
        NumpyRootsLoopAdapter,
        ScipyCompanionAdapter,
    )

    shard = tmp_path / "quad.pbench"
    pb.write_pbench_file(
        shard,
        dataset_id="community_smoke",
        meta={"summary": "Smoke test", "tags": ["smoke"]},
        coeffs_list=[[-2.0, -1.0, 1.0], [6.0, -5.0, 1.0]],
        roots_dd_list=[
            np.array([[2.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]]),
            np.array([[2.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]]),
        ],
    )
    ds = pb.read_pbench_file(shard)
    runner = pb.Runner()
    adapters = [NumpyBatchedEigvalsAdapter(), NumpyRootsLoopAdapter()]
    try:
        import scipy  # noqa: F401
        adapters.append(ScipyCompanionAdapter())
    except ImportError:
        pass
    rep = runner.compare(
        adapters,
        [ds],
        mode="full",
        gate=pb.GatePolicy(max_bwd_err=1e-12, max_fwd_err=1e-12),
    )
    assert rep.all_passed

    # Also verify vectorized Ferrari on well-conditioned degree-4 real quartic
    # (x - 1)(x - 2)(x - 3)(x - 4) = x^4 - 10x^3 + 35x^2 - 50x + 24
    q_shard = tmp_path / "quartic.pbench"
    pb.write_pbench_file(
        q_shard,
        dataset_id="quartic_smoke",
        meta={"summary": "Quartic smoke", "tags": ["smoke", "quartic"]},
        coeffs_list=[[24.0, -50.0, 35.0, -10.0, 1.0]],
        roots_dd_list=[
            np.array([[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0]]),
        ],
    )
    q_ds = pb.read_pbench_file(q_shard)
    q_rep = runner.compare(
        [FerrariNumpyAdapter()],
        [q_ds],
        mode="full",
        gate=pb.GatePolicy(max_bwd_err=1e-10, max_fwd_err=1e-10),
    )
    assert q_rep.all_passed

    # Verify v1.9.0 gzip-compressed .pbench.gz + streaming compare_streaming path
    if hasattr(runner, "compare_streaming"):
        sdir = tmp_path / "gz_stream"
        sdir.mkdir()
        pb.write_pbench_file(
            sdir / "q_gz.pbench.gz",
            dataset_id="quartic_gz_smoke",
            meta={"summary": "Gzip quartic smoke", "tags": ["smoke", "quartic"]},
            coeffs_list=[[24.0, -50.0, 35.0, -10.0, 1.0]],
            roots_dd_list=[
                np.array([[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0]]),
            ],
        )
        man = pb.build_manifest_from_dir(sdir, name="community-gz-test")
        mpath = sdir / "manifest.json"
        mpath.write_text(json.dumps(man, indent=2), encoding="utf-8")
        store = pb.DatasetStore.from_manifests([mpath])
        srep = runner.compare_streaming(
            store,
            store.query(),
            [NumpyBatchedEigvalsAdapter(), FerrariNumpyAdapter()],
            mode="full",
            gate=pb.GatePolicy(max_bwd_err=1e-10, max_fwd_err=1e-10),
        )
        assert srep.all_passed
