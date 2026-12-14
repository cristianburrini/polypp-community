# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors
"""Standard NumPy competitor adapters for polybench Pareto comparisons."""

from __future__ import annotations

import numpy as np
import polybench as pb


class NumpyBatchedEigvalsAdapter(pb.SolverAdapter):
    """Primary defensible NumPy baseline: vectorized companion matrix eigenvalues `(N, D, D)`."""

    def metadata(self) -> pb.SolverMetadata:
        return pb.SolverMetadata(
            name="numpy-batched-eigvals",
            version=np.__version__,
            isa="lapack",
            coeff_type=pb.NumericType.FP64,
            precision_bits=53,
            caps=pb.CAP_COMPLEX_COEFFS,
            ascending=True,
        )

    def solve(self, req: pb.MultiLaneRequest, resp: pb.MultiLaneResponse) -> pb.SolveStatus:
        if req.degree <= 0:
            for m in range(req.num_lanes):
                for t, c in enumerate(req.lane(m)):
                    resp.roots[resp.poly_index(m, t)] = np.roots(c[::-1])
            return pb.SolveStatus.OK

        coeffs_asc_soa = req.flat_view()
        d_plus_1, n = coeffs_asc_soa.shape
        deg = d_plus_1 - 1
        c_desc = coeffs_asc_soa[::-1].T  # (N, D+1)
        dtype = np.complex128 if req.is_complex else np.float64
        comp = np.zeros((n, deg, deg), dtype=dtype)
        if deg > 1:
            idx = np.arange(deg - 1)
            comp[:, idx + 1, idx] = 1.0
        comp[:, 0, :] = -c_desc[:, 1:] / c_desc[:, 0:1]
        resp.set_flat_roots(np.linalg.eigvals(comp))
        return pb.SolveStatus.OK


class NumpyRootsLoopAdapter(pb.ScalarLaneAdapter):
    """Reference appendix baseline: single-call `np.roots` loop."""

    def metadata(self) -> pb.SolverMetadata:
        return pb.SolverMetadata(
            name="numpy-roots-loop",
            version=np.__version__,
            isa="lapack",
            coeff_type=pb.NumericType.FP64,
            precision_bits=53,
            caps=pb.CAP_COMPLEX_COEFFS,
            ascending=True,
        )

    def solve_one(self, coeffs: np.ndarray, req: pb.MultiLaneRequest) -> np.ndarray:
        return np.roots(coeffs[::-1])
