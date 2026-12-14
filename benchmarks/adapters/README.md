# `benchmarks/adapters` — Canonical Source in `cristianburrini/polybench`

Starting with **`polybench` v1.4.0**, all reusable C++ and Python solver adapters live in the solver-neutral MIT [`polybench/adapters/`](https://github.com/cristianburrini/polybench/tree/master/adapters) catalog (indexed by `adapters/registry.json`):

- **C++ adapters** (`eigen_adapter.hpp`, `gsl_adapter.hpp`, `market_omp_config.hpp`, `mpsolve_pb_adapter.hpp`, `polypp_sdk_adapter.hpp`, `yuksel_adapter.hpp`): consumed directly from `${POLYBENCH_ROOT}/adapters/cpp` via `benchmarks/CMakeLists.txt` when `-DPOLYBENCH_INCLUDE_DIR=/path/to/polybench/include` is set.
- **Python adapters** (`numpy_adapters.py`, `polypp_py_adapter.py`): re-exported via thin shims in `benchmarks/adapters/python/` from `polybench/adapters/python/` to preserve backward-compatible imports without duplicating solver code.

To contribute a new solver adapter or update an existing one, open a PR directly on [`cristianburrini/polybench`](https://github.com/cristianburrini/polybench/blob/master/adapters/README.md).
