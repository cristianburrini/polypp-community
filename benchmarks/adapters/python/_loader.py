# SPDX-License-Identifier: MIT
"""Thin re-export shim resolving canonical `polybench/adapters/python/` modules."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType


def find_polybench_py_adapters_dir() -> Path:
    candidates: list[Path] = []
    env_root = os.environ.get("POLYBENCH_ROOT")
    if env_root:
        candidates.append(Path(env_root) / "adapters" / "python")
    try:
        import polybench as pb

        pb_root = Path(pb.__file__).resolve().parents[2]
        candidates.append(pb_root / "adapters" / "python")
    except Exception:
        pass
    here = Path(__file__).resolve()
    # polypp-community/_polybench/adapters/python (GitHub Actions checkout)
    candidates.append(here.parents[3] / "_polybench" / "adapters" / "python")
    # sibling ../polybench/adapters/python (local dev checkout)
    candidates.append(here.parents[4] / "polybench" / "adapters" / "python")

    for c in candidates:
        if (c / "numpy_adapters.py").is_file():
            return c
    raise FileNotFoundError(
        "Could not locate polybench/adapters/python/. "
        "Clone cristianburrini/polybench (v1.4.0+), install editable (`pip install -e _polybench`), "
        "or set POLYBENCH_ROOT=/path/to/polybench."
    )


def load_polybench_adapter_module(mod_name: str) -> ModuleType:
    src = find_polybench_py_adapters_dir() / f"{mod_name}.py"
    spec = importlib.util.spec_from_file_location(f"_polybench_adapters_{mod_name}", src)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {src}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
