#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors
"""One-command reproducible benchmark runner & notebook executor for polypp-community.

Consumes strictly the released public artifacts from polypp-releases / PyPI:
  - C/C++: unpacked polypp C11 Binary SDK via `--sdk-prefix`, `POLYPP_SDK_DIR`, or `CMAKE_PREFIX_PATH`
  - Python: installed `polypp` wheel (`pip install polypp`)

Steps:
  1. Configure & build `polypp_bench_cpp` via `find_package(polypp CONFIG REQUIRED)`.
  2. Execute `polypp_bench_cpp` -> `benchmarks/results/cpp_results.json`.
  3. Execute `benchmarks/python/bench_python.py` -> `benchmarks/results/python_results.json`.
  4. Execute all Jupyter notebooks in `benchmarks/notebooks/` in-place via `nbclient`
     so every notebook contains fresh outputs and regenerated high-DPI figures in
     `benchmarks/results/figures/`.
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
RESULTS_DIR = BENCH_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
NOTEBOOKS_DIR = BENCH_DIR / "notebooks"


def _run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def build_cpp_bench(
    build_dir: Path,
    sdk_prefix: Path | None = None,
    nag_inc: str | None = None,
    nag_lib: str | None = None,
) -> Path:
    cmake_args = [
        "cmake",
        "-S",
        str(BENCH_DIR),
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if sdk_prefix is not None:
        cmake_args.append(f"-DCMAKE_PREFIX_PATH={sdk_prefix.resolve()}")
    if nag_inc:
        cmake_args.append(f"-DNAG_INCLUDE_DIR={nag_inc}")
    if nag_lib:
        cmake_args.append(f"-DNAG_LIBRARY={nag_lib}")
    _run(cmake_args)
    _run(["cmake", "--build", str(build_dir), "--config", "Release", "--parallel"])

    exe_name = "polypp_bench_cpp.exe" if platform.system() == "Windows" else "polypp_bench_cpp"
    for cand in (build_dir / exe_name, build_dir / "Release" / exe_name):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not locate built benchmark binary {exe_name} in {build_dir}")


def execute_notebooks() -> None:
    import nbformat
    from nbclient import NotebookClient

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    nb_paths = sorted(NOTEBOOKS_DIR.glob("*.ipynb"))
    if not nb_paths:
        print("No notebooks found in", NOTEBOOKS_DIR)
        return

    for nb_path in nb_paths:
        print(f"[notebook] Executing {nb_path.name}...", flush=True)
        nb = nbformat.read(nb_path, as_version=4)
        client = NotebookClient(
            nb,
            timeout=300,
            kernel_name="python3",
            resources={"metadata": {"path": str(nb_path.parent)}},
        )
        client.execute()
        nbformat.write(nb, nb_path)
        print(f"[notebook] Saved executed {nb_path.name}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run polypp head-to-head benchmarks against released binaries and execute Jupyter reports."
    )
    parser.add_argument("--quick", action="store_true", help="Run reduced-size smoke benchmark")
    parser.add_argument("--repeats", type=int, default=7, help="Number of timed repeats (default: 7)")
    parser.add_argument("--skip-cpp", action="store_true", help="Skip building and running C++ benchmark")
    parser.add_argument("--skip-python", action="store_true", help="Skip running Python benchmark")
    parser.add_argument("--skip-notebooks", action="store_true", help="Skip executing Jupyter notebooks")
    parser.add_argument("--build-dir", type=Path, default=REPO_ROOT / "build_bench", help="CMake build dir")
    parser.add_argument(
        "--sdk-prefix",
        type=Path,
        default=Path(os.environ["POLYPP_SDK_DIR"]) if os.environ.get("POLYPP_SDK_DIR") else None,
        help="Path to unpacked polypp C11 Binary SDK (or set POLYPP_SDK_DIR / CMAKE_PREFIX_PATH)",
    )
    parser.add_argument("--nag-include", type=str, default=None, help="Optional NAG C Library include dir")
    parser.add_argument("--nag-lib", type=str, default=None, help="Optional NAG C Library path")
    args = parser.parse_args(argv)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_cpp:
        exe = build_cpp_bench(args.build_dir, args.sdk_prefix, args.nag_include, args.nag_lib)
        cpp_cmd = [str(exe), "--output", str(RESULTS_DIR / "cpp_results.json"), "--repeats", str(args.repeats)]
        if args.quick:
            cpp_cmd.append("--quick")
        env = os.environ.copy()
        if args.sdk_prefix is not None:
            lib_dirs = [
                str(p.resolve())
                for p in (args.sdk_prefix / "lib", args.sdk_prefix / "lib64")
                if p.is_dir()
            ]
            bin_dir = (args.sdk_prefix / "bin").resolve()
            if platform.system() == "Linux" and lib_dirs:
                env["LD_LIBRARY_PATH"] = f"{':'.join(lib_dirs)}:{env.get('LD_LIBRARY_PATH', '')}"
            elif platform.system() == "Darwin" and lib_dirs:
                env["DYLD_LIBRARY_PATH"] = f"{':'.join(lib_dirs)}:{env.get('DYLD_LIBRARY_PATH', '')}"
            elif platform.system() == "Windows":
                env["PATH"] = f"{bin_dir};{';'.join(lib_dirs)};{env.get('PATH', '')}"
        _run(cpp_cmd, env=env)

    if not args.skip_python:
        py_cmd = [
            sys.executable,
            str(BENCH_DIR / "python" / "bench_python.py"),
            "--output",
            str(RESULTS_DIR / "python_results.json"),
            "--repeats",
            str(args.repeats),
        ]
        if args.quick:
            py_cmd.append("--quick")
        _run(py_cmd)

    if not args.skip_notebooks:
        execute_notebooks()

    print("\nAll requested benchmark stages completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
