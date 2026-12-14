# SPDX-License-Identifier: MIT
"""Backward-compatible re-export shim for `polybench/adapters/python/polypp_py_adapter.py`."""

from __future__ import annotations

from ._loader import load_polybench_adapter_module

_mod = load_polybench_adapter_module("polypp_py_adapter")

PolyppBatchAdapter = _mod.PolyppBatchAdapter
PolyppRealOnlyAdapter = _mod.PolyppRealOnlyAdapter

__all__ = [
    "PolyppBatchAdapter",
    "PolyppRealOnlyAdapter",
]
