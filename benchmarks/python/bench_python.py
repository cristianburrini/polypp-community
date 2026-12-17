#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors
"""Unified Python / NumPy / SciPy / optional NAG head-to-head benchmark harness.

Produces structured JSON consumed by the Jupyter benchmark notebooks and whitepaper.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
try:
    import polypp  # noqa: E402
except ImportError as exc:
    raise ImportError(
        "The 'polypp' Python package is required. Install it from PyPI or polypp-releases:\n"
        "  pip install polypp"
    ) from exc

try:
    import mpmath  # type: ignore

    HAS_MPMATH = True
except ImportError:
    mpmath = None
    HAS_MPMATH = False

try:
    from scipy.optimize import linear_sum_assignment  # type: ignore

    HAS_SCIPY = True
except ImportError:
    linear_sum_assignment = None
    HAS_SCIPY = False

try:
    from naginterfaces.library import zeros as nag_zeros  # type: ignore

    HAS_NAG = True
except Exception:
    nag_zeros = None
    HAS_NAG = False


def _clean_float(val: float) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return float(val)


def _time_fn(fn: Callable[[], Any], n_polys: int, repeats: int, warmup: int = 2) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    wt0 = time.perf_counter()
    fn()
    wt1 = time.perf_counter()
    one_s = wt1 - wt0
    inner = 1
    if one_s > 0.0 and one_s < 0.002 and n_polys >= 64:
        inner = min(64, max(1, int(math.ceil(0.002 / one_s))))
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        t1 = time.perf_counter()
        samples.append((t1 - t0) * 1e9 / max(1, n_polys * inner))
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "median_ns": float(np.percentile(arr, 50)),
        "p10_ns": float(np.percentile(arr, 10)),
        "p90_ns": float(np.percentile(arr, 90)),
        "min_ns": float(np.min(arr)),
        "n_polys": int(n_polys),
        "repeats": int(repeats),
    }


def _make_dataset(degree: int, n: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + degree)
    c0 = rng.standard_normal((degree + 1, n)).astype(np.float64)
    c0[degree, :] = rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.5, 2.5, size=n)
    c1 = c0 * (1.0 + 1e-4 * rng.standard_normal(c0.shape))
    return np.ascontiguousarray(c0), np.ascontiguousarray(c1)


def _make_cmplx_dataset(degree: int, n: int, seed: int = 142) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + degree)
    cr = rng.standard_normal((degree + 1, n)).astype(np.float64)
    ci = rng.standard_normal((degree + 1, n)).astype(np.float64)
    ang = np.arctan2(ci[degree], cr[degree])
    mag = rng.uniform(0.5, 2.5, size=n)
    cr[degree, :] = mag * np.cos(ang)
    ci[degree, :] = mag * np.sin(ang)
    return np.ascontiguousarray(cr), np.ascontiguousarray(ci)


def _matched_max_forward_error(computed: np.ndarray, ref: np.ndarray) -> float:
    comp = np.asarray(computed, dtype=np.complex128)
    exact = np.asarray(ref, dtype=np.complex128)
    if comp.shape != exact.shape or not np.all(np.isfinite(comp)):
        return float("inf")
    denom = np.maximum(1.0, np.abs(exact))[None, :]
    cost = np.abs(comp[:, None] - exact[None, :]) / denom
    if HAS_SCIPY:
        r_idx, c_idx = linear_sum_assignment(cost)
        return float(np.max(cost[r_idx, c_idx]))
    # Greedy fallback if scipy unavailable
    used = set()
    worst = 0.0
    for i in range(len(comp)):
        best_j = min((j for j in range(len(exact)) if j not in used), key=lambda j: cost[i, j])
        used.add(best_j)
        worst = max(worst, float(cost[i, best_j]))
    return worst


def _mpmath_backward_error(coeffs_asc: list[float], roots: np.ndarray) -> float:
    if not HAS_MPMATH:
        # Fallback in float64
        worst = 0.0
        c = np.asarray(coeffs_asc, dtype=np.float64)
        for z in roots:
            if not np.isfinite(z):
                return float("inf")
            az = abs(z)
            if az <= 1.0:
                p = complex(c[-1])
                s = abs(c[-1])
                for ck in c[-2::-1]:
                    p = p * z + ck
                    s = s * az + abs(ck)
            else:
                w = 1.0 / z
                aw = abs(w)
                p = complex(c[0])
                s = abs(c[0])
                for ck in c[1:]:
                    p = p * w + ck
                    s = s * aw + abs(ck)
            worst = max(worst, 0.0 if s == 0.0 else abs(p) / s)
        return float(worst)

    with mpmath.workdps(80):
        mc = [mpmath.mpf(float(v)) for v in coeffs_asc]
        worst = mpmath.mpf(0)
        for z in roots:
            if not np.isfinite(z):
                return float("inf")
            mz = mpmath.mpc(float(np.real(z)), float(np.imag(z)))
            az = abs(mz)
            if az <= 1:
                p = mc[-1]
                s = abs(mc[-1])
                for ck in reversed(mc[:-1]):
                    p = p * mz + ck
                    s = s * az + abs(ck)
            else:
                w = 1 / mz
                aw = abs(w)
                p = mc[0]
                s = abs(mc[0])
                for ck in mc[1:]:
                    p = p * w + ck
                    s = s * aw + abs(ck)
            err = mpmath.mpf(0) if s == 0 else abs(p) / s
            if err > worst:
                worst = err
        return float(worst)


def _mpmath_exact_roots(coeffs_asc: list[float]) -> np.ndarray:
    assert HAS_MPMATH, "mpmath is required for 80-digit reference roots"
    with mpmath.workdps(80):
        c_desc = [mpmath.mpf(float(v)) for v in reversed(coeffs_asc)]
        roots_mp = mpmath.polyroots(c_desc, maxsteps=500, extraprec=120)
        return np.array([complex(float(r.real), float(r.imag)) for r in roots_mp], dtype=np.complex128)


def _expand_exact_monic_asc(roots: list[complex]) -> list[float]:
    if HAS_MPMATH:
        with mpmath.workdps(80):
            c = [mpmath.mpc(1)]
            for r in roots:
                mr = mpmath.mpc(r.real, r.imag)
                nxt = [mpmath.mpc(0)] * (len(c) + 1)
                for i, v in enumerate(c):
                    nxt[i] -= v * mr
                    nxt[i + 1] += v
                c = nxt
            out = [float(v.real) for v in c]
            out[-1] = 1.0
            return out
    c_desc = np.poly(roots)
    return [float(np.real(v)) for v in c_desc[::-1]]


def run_throughput_vs_degree(quick: bool, repeats: int) -> list[dict[str, Any]]:
    degrees = [2, 3, 4, 6, 8, 10, 16, 32, 64]
    n_base = 4096 if quick else 32768
    rows: list[dict[str, Any]] = []

    for deg in degrees:
        if deg <= 10:
            n = n_base
        elif deg <= 16:
            n = max(4096, n_base // 2)
        elif deg <= 32:
            n = max(2048, n_base // 4)
        else:
            n = max(1024, n_base // 8)

        n_np_roots = min(n, (300 if quick else 1500) if deg <= 10 else ((150 if quick else 600) if deg <= 16 else (80 if quick else 250)))
        n_eig = min(n, n if deg <= 10 else ((2048 if quick else 8192) if deg <= 16 else ((512 if quick else 2048) if deg <= 32 else (256 if quick else 1024))))

        print(f"[py 1/3 throughput] deg={deg} (N={n}, N_roots={n_np_roots}, N_eig={n_eig})...", file=sys.stderr)

        c0_asc, c1_asc = _make_dataset(deg, n)
        c0_desc_aos = np.ascontiguousarray(c0_asc[::-1].T)
        c0_asc_aos = np.ascontiguousarray(c0_asc.T)
        c0_f32 = np.ascontiguousarray(c0_asc.astype(np.float32))
        cr_asc, ci_asc = _make_cmplx_dataset(deg, n)

        out_re64 = np.empty((deg, n), dtype=np.float64)
        out_im64 = np.empty((deg, n), dtype=np.float64)
        out_re32 = np.empty((deg, n), dtype=np.float32)
        out_im32 = np.empty((deg, n), dtype=np.float32)
        out_real = np.empty((deg, n), dtype=np.float64)
        out_nreal = np.empty((n,), dtype=np.int32)

        sub_desc = c0_desc_aos[:n_np_roots]
        sub_asc = c0_asc_aos[:n_np_roots]
        sub_eig = c0_desc_aos[:n_eig]

        t_np_roots = _time_fn(lambda: [np.roots(row) for row in sub_desc], n_np_roots, max(3, repeats // 2), warmup=1)
        t_np_polyroots = _time_fn(
            lambda: [np.polynomial.polynomial.polyroots(row) for row in sub_asc],
            n_np_roots,
            max(3, repeats // 2),
            warmup=1,
        )

        def _run_eigvals() -> np.ndarray:
            comp = np.zeros((n_eig, deg, deg), dtype=np.float64)
            if deg > 1:
                idx = np.arange(deg - 1)
                comp[:, idx + 1, idx] = 1.0
            comp[:, 0, :] = -sub_eig[:, 1:] / sub_eig[:, 0:1]
            return np.linalg.eigvals(comp)

        t_eigvals = _time_fn(_run_eigvals, n_eig, repeats, warmup=1)

        t_solve_poly_1t = _time_fn(lambda: polypp.solve_poly(c0_desc_aos, order="descending", num_threads=1), n, repeats)
        t_solve_poly_omp = _time_fn(lambda: polypp.solve_poly(c0_desc_aos, order="descending", num_threads=0), n, repeats)
        t_soa64_1t = _time_fn(
            lambda: polypp.solve_batch(c0_asc, order="ascending", num_threads=1, out_re=out_re64, out_im=out_im64),
            n,
            repeats,
        )
        t_soa64_omp = _time_fn(
            lambda: polypp.solve_batch(c0_asc, order="ascending", num_threads=0, out_re=out_re64, out_im=out_im64),
            n,
            repeats,
        )
        t_soa32_omp = _time_fn(
            lambda: polypp.solve_batch(c0_f32, order="ascending", num_threads=0, out_re=out_re32, out_im=out_im32),
            n,
            repeats,
        )
        t_real_omp = _time_fn(
            lambda: polypp.solve_batch_real(c0_asc, order="ascending", num_threads=0, out_roots=out_real, out_nreal=out_nreal),
            n,
            repeats,
        )
        t_cmplx_omp = _time_fn(
            lambda: polypp.solve_batch_cmplx(cr_asc, ci_asc, order="ascending", num_threads=0, out_re=out_re64, out_im=out_im64),
            n,
            repeats,
        )

        # Warm-start continuation (delta = 1e-4)
        hints = polypp.PolyWarmHints.empty(deg, n)
        polypp.solve_batch_warm(c0_asc, hints, num_threads=0, out_re=out_re64, out_im=out_im64)
        step = [0]
        last_hits = [0]

        def _warm_step() -> None:
            src = c1_asc if (step[0] & 1) == 0 else c0_asc
            step[0] += 1
            _, _, h = polypp.solve_batch_warm(src, hints, num_threads=0, out_re=out_re64, out_im=out_im64)
            last_hits[0] = h

        t_warm_omp = _time_fn(_warm_step, n, repeats, warmup=2)
        warm_hit_pct = 100.0 * last_hits[0] / n

        # Certified adaptive batch on well-conditioned data
        n_cert = min(n, n if deg <= 16 else 2048)
        c_cert = np.ascontiguousarray(c0_asc[:, :n_cert])
        cert_esc = [0]

        def _cert_step() -> None:
            res = polypp.solve_batch_certified(c_cert, rel_tol=1e-12, num_threads=0)
            cert_esc[0] = int(res.escalated)

        t_cert_omp = _time_fn(_cert_step, n_cert, repeats, warmup=1)

        row: dict[str, Any] = {
            "degree": deg,
            "n_batch": n,
            "np_roots": t_np_roots,
            "np_polyroots": t_np_polyroots,
            "np_eigvals_batched": t_eigvals,
            "polypp_solve_poly_1t": t_solve_poly_1t,
            "polypp_solve_poly_omp": t_solve_poly_omp,
            "polypp_soa_fp64_1t": t_soa64_1t,
            "polypp_soa_fp64_omp": t_soa64_omp,
            "polypp_soa_fp32_omp": t_soa32_omp,
            "polypp_real_only_omp": t_real_omp,
            "polypp_cmplx_omp": t_cmplx_omp,
            "polypp_warm_omp": t_warm_omp,
            "polypp_warm_hit_pct": warm_hit_pct,
            "polypp_certified_omp": t_cert_omp,
            "polypp_certified_escalated": cert_esc[0],
        }

        if HAS_NAG:
            n_nag = min(n, 500 if deg <= 16 else 100)
            sub_nag = c0_desc_aos[:n_nag]
            t_nag = _time_fn(
                lambda: [nag_zeros.poly_real_fpml(row) for row in sub_nag],
                n_nag,
                max(3, repeats // 2),
                warmup=1,
            )
            row["nag_poly_real_fpml"] = t_nag

        rows.append(row)
    return rows


def run_python_accuracy_oracle() -> list[dict[str, Any]]:
    print("[py 2/3 accuracy] Running 80-digit mpmath oracle verification...", file=sys.stderr)
    cases: list[tuple[str, str, list[float], list[complex] | None]] = [
        ("near_biquadratic_q4", "Near-biquadratic quartic (x^4 + 1e-14 x^2 + 1e-16 x - 7)", [-7.0, 1e-16, 1e-14, 0.0, 1.0], None),
        ("toms_remark2022_c25", "ACM TOMS Remark 2022 Case 25 (D=4)", [1.0, -17.678187643398402, -14.480985471938862, 2.2459773428819827, 1.0], None),
        ("wide_scale_d4", "Wide-scale roots {1e6, 1e3, 1, 1e-3} (D=4)", _expand_exact_monic_asc([1e6, 1e3, 1.0, 1e-3]), [1e6, 1e3, 1.0, 1e-3]),
        ("wilkinson_10", "Wilkinson W_10", _expand_exact_monic_asc([float(k) for k in range(1, 11)]), [float(k) for k in range(1, 11)]),
        ("wilkinson_15", "Wilkinson W_15", _expand_exact_monic_asc([float(k) for k in range(1, 16)]), [float(k) for k in range(1, 16)]),
        ("wilkinson_20", "Wilkinson W_20 (FP64 coeffs)", _expand_exact_monic_asc([float(k) for k in range(1, 21)]), None),
        ("mignotte_10", "Mignotte z^10 - (100z - 1)^2", [-1.0, 200.0, -10000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], None),
        ("shifted_triple_cluster", "Shifted triple cluster ((z-10)^3 - 1e-12)(z+2)(z-1)",
         [2000.0 + 2e-12, -1600.0 - 1e-12, -640.0 - 1e-12, 328.0, -29.0, 1.0], None),
        ("exact_mult4_root", "Exact multiplicity-4 root (z-2)^4 (z+3) (z^2+1)",
         _expand_exact_monic_asc([2.0, 2.0, 2.0, 2.0, -3.0, 1j, -1j]), [2.0, 2.0, 2.0, 2.0, -3.0, 1j, -1j]),
        ("harmonic_12", "Harmonic roots {1/k : k=1..12}", _expand_exact_monic_asc([1.0 / k for k in range(1, 13)]), None),
    ]

    # Fix exact expansion for shifted_triple_cluster via mpmath/polynomial convolution
    if HAS_MPMATH:
        with mpmath.workdps(80):
            a = [mpmath.mpf("-1000") - mpmath.mpf("1e-12"), mpmath.mpf("300"), mpmath.mpf("-30"), mpmath.mpf("1")]
            b = [mpmath.mpf("-2"), mpmath.mpf("1"), mpmath.mpf("1")]
            conv = [mpmath.mpf(0)] * 6
            for i, av in enumerate(a):
                for j, bv in enumerate(b):
                    conv[i + j] += av * bv
            cases[7] = (cases[7][0], cases[7][1], [float(v) for v in conv], None)

    results: list[dict[str, Any]] = []
    for cid, label, c_asc, known_exact in cases:
        deg = len(c_asc) - 1
        c_desc = np.asarray(c_asc[::-1], dtype=np.float64)

        if known_exact is not None:
            ref = np.asarray(known_exact, dtype=np.complex128)
        else:
            ref = _mpmath_exact_roots(c_asc) if HAS_MPMATH else None

        r_np = np.roots(c_desc)
        r_pp_fast = polypp.solve_poly(c_desc, order="descending", certified=False)
        cert = polypp.solve_poly(c_desc, order="descending", certified=True, rel_tol=1e-12)

        # Verify disk soundness: every CERTIFIED root has true matched root within radius (with tiny 2x FP64 display margin)
        disks_sound: bool | None = None
        if ref is not None:
            comp = cert.roots
            cost = np.abs(comp[:, None] - ref[None, :])
            if HAS_SCIPY:
                r_idx, c_idx = linear_sum_assignment(cost)
                matched_dist = cost[r_idx, c_idx]
            else:
                matched_dist = np.min(cost, axis=1)
            disks_sound = bool(np.all(matched_dist <= np.maximum(cert.radii * 1.05, 1e-15)))

        entry: dict[str, Any] = {
            "id": cid,
            "label": label,
            "degree": deg,
            "np_roots": {
                "max_berr": _clean_float(_mpmath_backward_error(c_asc, r_np)),
                "max_ferr": _clean_float(_matched_max_forward_error(r_np, ref)) if ref is not None else None,
            },
            "polypp_fp64": {
                "max_berr": _clean_float(_mpmath_backward_error(c_asc, r_pp_fast)),
                "max_ferr": _clean_float(_matched_max_forward_error(r_pp_fast, ref)) if ref is not None else None,
            },
            "polypp_certified": {
                "max_berr": _clean_float(_mpmath_backward_error(c_asc, cert.roots)),
                "max_ferr": _clean_float(_matched_max_forward_error(cert.roots, ref)) if ref is not None else None,
                "all_certified": bool(cert.all_certified),
                "escalated": int(cert.escalated),
                "max_radius": _clean_float(float(np.max(cert.radii))),
                "disks_sound": disks_sound,
                "status_counts": {
                    "certified": int(np.sum(cert.status == polypp.ROOT_CERTIFIED)),
                    "isolated": int(np.sum(cert.status == polypp.ROOT_ISOLATED)),
                    "clustered": int(np.sum(cert.status == polypp.ROOT_CLUSTERED)),
                    "unresolved": int(np.sum(cert.status == polypp.ROOT_UNRESOLVED)),
                },
            },
        }
        if HAS_NAG:
            nag_out = nag_zeros.poly_real_fpml(c_desc)
            r_nag = np.asarray(nag_out.z, dtype=np.complex128)
            entry["nag_poly_real_fpml"] = {
                "max_berr": _clean_float(_mpmath_backward_error(c_asc, r_nag)),
                "max_ferr": _clean_float(_matched_max_forward_error(r_nag, ref)) if ref is not None else None,
            }
        results.append(entry)
    return results


def run_python_mixed_batch(quick: bool, repeats: int) -> dict[str, Any]:
    print("[py 3/3 mixed_batch] Running Python mixed-batch selective DD-106 escalation...", file=sys.stderr)
    deg = 15
    n = 2000 if quick else 10000
    n_hard = n // 100
    c_asc, _ = _make_dataset(deg, n, seed=9000)
    w15_roots = np.arange(1.0, deg + 1.0, dtype=np.complex128)
    w15_asc = np.asarray(_expand_exact_monic_asc(list(w15_roots)), dtype=np.float64)

    hard_lanes = [i * 100 + 37 for i in range(n_hard)]
    for lane in hard_lanes:
        c_asc[:, lane] = w15_asc
    c_desc_aos = np.ascontiguousarray(c_asc[::-1].T)

    # Batched eigvals on 2000-sample subset (or full N if quick)
    n_eig = min(n, 2000)
    sub_eig = c_desc_aos[:n_eig]

    def _run_eig() -> np.ndarray:
        comp = np.zeros((n_eig, deg, deg), dtype=np.float64)
        idx = np.arange(deg - 1)
        comp[:, idx + 1, idx] = 1.0
        comp[:, 0, :] = -sub_eig[:, 1:] / sub_eig[:, 0:1]
        return np.linalg.eigvals(comp)

    t_eig = _time_fn(_run_eig, n_eig, repeats, warmup=1)
    eig_w15 = np.linalg.eigvals(np.vstack([-w15_asc[-2::-1] / w15_asc[-1], np.eye(deg - 1, deg)]))
    eig_ferr = _matched_max_forward_error(eig_w15, w15_roots)

    out_re = np.empty((deg, n), dtype=np.float64)
    out_im = np.empty((deg, n), dtype=np.float64)
    t_fp64 = _time_fn(
        lambda: polypp.solve_batch(c_asc, order="ascending", num_threads=0, out_re=out_re, out_im=out_im),
        n,
        repeats,
    )
    fp64_ferr = max(
        _matched_max_forward_error(out_re[:, lane] + 1j * out_im[:, lane], w15_roots)
        for lane in hard_lanes
    )

    cert_holder: list[Any] = [None]

    def _run_cert() -> None:
        cert_holder[0] = polypp.solve_batch_certified(c_asc, order="ascending", rel_tol=1e-12, num_threads=0)

    t_cert = _time_fn(_run_cert, n, repeats, warmup=1)
    cert_res = cert_holder[0]
    cert_ferr = max(
        _matched_max_forward_error(cert_res.roots[lane], w15_roots)
        for lane in hard_lanes
    )

    return {
        "degree": deg,
        "n_total": n,
        "n_hard_injected": n_hard,
        "np_eigvals_batched": {"timing": t_eig, "hard_lane_max_ferr": _clean_float(eig_ferr)},
        "polypp_fp64_omp": {"timing": t_fp64, "hard_lane_max_ferr": _clean_float(fp64_ferr)},
        "polypp_certified_omp": {
            "timing": t_cert,
            "escalated_lanes": int(cert_res.escalated),
            "certified_roots_pct": float(100.0 * np.mean(cert_res.status == polypp.ROOT_CERTIFIED)),
            "hard_lane_max_ferr": _clean_float(cert_ferr),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Head-to-head Python/NumPy/NAG benchmark suite for polypp.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results" / "python_results.json",
        help="Output JSON path",
    )
    parser.add_argument("--quick", action="store_true", help="Reduced batch sizes and repeats for fast smoke runs")
    parser.add_argument("--repeats", type=int, default=7, help="Timed repetitions per measurement (default: 7)")
    args = parser.parse_args(argv)

    # Warm up the Python ThreadPoolExecutor once so degree=2 never pays first-call thread spin-up
    _warm_c, _ = _make_dataset(4, 16384, seed=1)
    for _ in range(4):
        polypp.solve_batch(_warm_c, order="ascending", num_threads=0)

    repeats = 3 if args.quick else max(1, args.repeats)
    caps = polypp.capabilities()
    payload = {
        "metadata": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "polypp_version": polypp.__version__,
            "polypp_capabilities": caps,
            "has_mpmath": HAS_MPMATH,
            "has_scipy": HAS_SCIPY,
            "has_nag": HAS_NAG,
            "quick_mode": args.quick,
            "repeats": repeats,
        },
        "throughput_vs_degree": run_throughput_vs_degree(args.quick, repeats),
        "accuracy_oracle_suite": run_python_accuracy_oracle(),
        "mixed_batch_escalation": run_python_mixed_batch(args.quick, repeats),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote Python benchmark results to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
