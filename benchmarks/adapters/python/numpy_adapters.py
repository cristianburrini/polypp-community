# SPDX-License-Identifier: MIT
"""Backward-compatible re-export shim for `polybench/adapters/python/numpy_adapters.py`."""

from __future__ import annotations

from ._loader import load_polybench_adapter_module

_mod = load_polybench_adapter_module("numpy_adapters")

FerrariNumpyAdapter = _mod.FerrariNumpyAdapter
NumpyBatchedEigvalsAdapter = _mod.NumpyBatchedEigvalsAdapter
NumpyRootsLoopAdapter = _mod.NumpyRootsLoopAdapter
ScipyCompanionAdapter = _mod.ScipyCompanionAdapter

__all__ = [
    "FerrariNumpyAdapter",
    "NumpyBatchedEigvalsAdapter",
    "NumpyRootsLoopAdapter",
    "ScipyCompanionAdapter",
]
