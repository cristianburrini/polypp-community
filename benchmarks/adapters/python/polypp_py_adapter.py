# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors
"""polybench SolverAdapter wrapping the public `polypp` Python/NumPy wheel."""

from __future__ import annotations

import numpy as np
import polybench as pb
import polypp


class PolyppBatchAdapter(pb.SolverAdapter):
    """Unified multi-lane adapter wrapping released `polypp` (cold, warm, complex, certified, FP32)."""

    def __init__(self, *, precision_bits: int = 53, omp: bool = True, certified: bool = False) -> None:
        self._precision_bits = precision_bits
        self._omp = omp
        self._certified = certified

    def metadata(self) -> pb.SolverMetadata:
        caps_info = polypp.capabilities()
        is_f32 = self._precision_bits <= 24
        name = (
            "polypp-certified-f64" if self._certified else
            ("polypp-batch-f32" if is_f32 else "polypp-batch-f64")
        )
        cap_mask = pb.CAP_COMPLEX_COEFFS | pb.CAP_WARM_STATE
        if self._certified:
            cap_mask |= pb.CAP_CERTIFIED
        return pb.SolverMetadata(
            name=name,
            version=str(getattr(polypp, "__version__", "2.0.0")),
            isa=str(caps_info.get("active_isa", "auto")),
            threads=int(caps_info.get("max_threads", 1)) if self._omp else 1,
            coeff_type=pb.NumericType.FP32 if is_f32 else pb.NumericType.FP64,
            precision_bits=24 if is_f32 else 53,
            caps=cap_mask,
            ascending=True,
        )

    @staticmethod
    def _map_status_to_polybench(status_arr: np.ndarray) -> np.ndarray:
        # polypp C11/Python status: 0=CERTIFIED, 1=ISOLATED, 2=CLUSTERED, 3=UNRESOLVED, 4=INFINITE
        # polybench RootStatus:     0=UNCERTIFIED, 1=ISOLATED, 2=CLUSTER
        out = np.zeros_like(status_arr, dtype=np.uint8)
        out[(status_arr == 0) | (status_arr == 1)] = int(pb.RootStatus.ISOLATED)
        out[status_arr == 2] = int(pb.RootStatus.CLUSTER)
        return out

    def solve(self, req: pb.MultiLaneRequest, resp: pb.MultiLaneResponse) -> pb.SolveStatus:
        if req.degree <= 0:
            # Variable-degree shard: solve per-lane sequentially via 1-poly batch call
            if self._certified and not req.is_complex and self._precision_bits >= 53:
                resp.radii = []
                resp.cluster_ids = []
                resp.root_status = []
                for m in range(req.num_lanes):
                    for t, c in enumerate(req.lane(m)):
                        idx = resp.poly_index(m, t)
                        res = polypp.solve_batch_certified(
                            c[:, None], order="ascending",
                            rel_tol=req.options.rel_tol, abs_tol=req.options.abs_tol, omp=False,
                        )
                        resp.roots[idx] = res.roots[:, 0]
                        resp.radii.append(res.radii[:, 0])
                        resp.cluster_ids.append(res.cluster_ids[:, 0])
                        resp.root_status.append(self._map_status_to_polybench(res.status[:, 0]))
                return pb.SolveStatus.OK
            return pb.SolveStatus.UNSUPPORTED

        if self._certified or req.mode == pb.EvalMode.CERTIFIED:
            if self._precision_bits < 53:
                return pb.SolveStatus.UNSUPPORTED
            fv = req.flat_view()
            if req.is_complex:
                res = polypp.solve_batch_certified_cmplx(
                    fv, order="ascending",
                    rel_tol=req.options.rel_tol, abs_tol=req.options.abs_tol, omp=self._omp,
                )
            else:
                res = polypp.solve_batch_certified(
                    fv, order="ascending",
                    rel_tol=req.options.rel_tol, abs_tol=req.options.abs_tol, omp=self._omp,
                )
            resp.set_flat_certified(
                res.roots, res.radii, res.cluster_ids, self._map_status_to_polybench(res.status)
            )
            return pb.SolveStatus.OK

        if req.uniform_steps > 1 and not req.is_complex and self._precision_bits >= 53:
            hints = polypp.PolyWarmHints.empty(req.degree, req.num_lanes)
            for t in range(req.uniform_steps):
                sv = req.step_view(t)
                if t == 0:
                    roots_t = polypp.solve_batch(sv, order="ascending", omp=self._omp)
                    hints.re[...] = roots_t.real
                    hints.im[...] = roots_t.imag
                    hints.valid[...] = 1
                    resp.set_step_roots(t, roots_t, warm_hits=np.zeros(req.num_lanes, dtype=np.uint8))
                else:
                    roots_t, hits_t = polypp.try_solve_batch_warm(sv, hints, order="ascending", omp=self._omp)
                    if not np.all(hits_t):
                        roots_t = polypp.solve_batch_warm(sv, hints, order="ascending", omp=self._omp)
                    resp.set_step_roots(t, roots_t, warm_hits=hits_t.astype(np.uint8))
            return pb.SolveStatus.OK

        fv = req.flat_view()
        if req.is_complex:
            roots = polypp.solve_batch_cmplx(fv, order="ascending", omp=self._omp)
        else:
            roots = polypp.solve_batch(fv, order="ascending", omp=self._omp)
        resp.set_flat_roots(roots)
        return pb.SolveStatus.OK
