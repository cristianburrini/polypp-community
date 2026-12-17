#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors
"""Example 3: Turnkey multi-core Python/NumPy batch solving with `polypp` (`num_threads`).

Demonstrates:
  - Zero-OpenMP multi-core scaling via Python's lazy, fork-safe ThreadPoolExecutor
    over GIL-releasing strided C11 calls (`num_threads=0` auto vs. `num_threads=1`).
  - Zero-copy preallocated `(D, N)` SoA output buffers (`out_re`, `out_im`).
  - Bit-for-bit identical 1T == NT results across batch, real-only, interval,
    and diagnosed solvers.
  - Global pool controls (`get_num_threads`, `set_num_threads`, `shutdown_thread_pool`).
"""

from __future__ import annotations

import time
import numpy as np
import polypp


def main() -> int:
    caps = polypp.capabilities()
    print(
        f"polypp v{polypp.__version__} | active_isa={caps['active_isa']} | "
        f"AVX2={caps['avx2']} FMA={caps['fma']} | default num_threads={polypp.get_num_threads()}"
    )

    degree = 8
    n = 65536
    rng = np.random.default_rng(20261217)
    coeffs = rng.standard_normal((degree + 1, n)).astype(np.float64)
    coeffs[degree, :] = rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.5, 2.5, size=n)
    coeffs = np.ascontiguousarray(coeffs)

    # Preallocate SoA output buffers for zero-copy execution
    out_re_1t = np.empty((degree, n), dtype=np.float64)
    out_im_1t = np.empty((degree, n), dtype=np.float64)
    out_re_mt = np.empty((degree, n), dtype=np.float64)
    out_im_mt = np.empty((degree, n), dtype=np.float64)

    # Warm up lazy ThreadPoolExecutor once
    polypp.solve_batch(coeffs, order="ascending", num_threads=0, out_re=out_re_mt, out_im=out_im_mt)

    t0 = time.perf_counter()
    polypp.solve_batch(coeffs, order="ascending", num_threads=1, out_re=out_re_1t, out_im=out_im_1t)
    t1 = time.perf_counter()

    t2 = time.perf_counter()
    polypp.solve_batch(coeffs, order="ascending", num_threads=0, out_re=out_re_mt, out_im=out_im_mt)
    t3 = time.perf_counter()

    np.testing.assert_array_equal(out_re_1t, out_re_mt)
    np.testing.assert_array_equal(out_im_1t, out_im_mt)
    ms_1t = (t1 - t0) * 1e3
    ms_mt = (t3 - t2) * 1e3
    print(
        f"[1] solve_batch (D={degree}, N={n}): 1T={ms_1t:.2f} ms, "
        f"{polypp.get_num_threads()}T={ms_mt:.2f} ms ({ms_1t / max(ms_mt, 1e-6):.2f}x) | bit-exact=YES"
    )

    # Verify bit-exact parity on real-only, bounded-interval, and diagnosed solvers
    small = np.ascontiguousarray(coeffs[:, :4096])
    r1, nr1 = polypp.solve_batch_real(small, num_threads=1)
    rm, nrm = polypp.solve_batch_real(small, num_threads=4, min_chunk=256)
    np.testing.assert_array_equal(r1, rm)
    np.testing.assert_array_equal(nr1, nrm)

    iv1, ivn1 = polypp.solve_batch_interval(small, num_threads=1)
    ivm, ivnm = polypp.solve_batch_interval(small, num_threads=4, min_chunk=256)
    np.testing.assert_array_equal(iv1, ivm)
    np.testing.assert_array_equal(ivn1, ivnm)

    d1 = polypp.solve_batch_diagnosed(small, num_threads=1)
    dm = polypp.solve_batch_diagnosed(small, num_threads=4, min_chunk=256)
    np.testing.assert_array_equal(d1.roots, dm.roots)
    np.testing.assert_array_equal(d1.radii, dm.radii)
    np.testing.assert_array_equal(d1.status, dm.status)
    assert d1.escalated == dm.escalated
    print("[2] solve_batch_real / solve_batch_interval / solve_batch_diagnosed: bit-exact=YES")

    # Explicit global thread-cap override and clean shutdown
    polypp.set_num_threads(2)
    try:
        assert polypp.get_num_threads() == 2
        polypp.solve_batch(small, num_threads=0, min_chunk=256)
    finally:
        polypp.set_num_threads(0)  # Restore auto detection
        polypp.shutdown_thread_pool()

    print("PASS: py_num_threads")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
