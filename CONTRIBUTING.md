# Contributing to `polypp-community`

Thank you for helping grow the `polypp` open-source ecosystem! This repository hosts community-maintained benchmarks, interactive Jupyter notebooks, domain demos, case studies, and language/framework integrations.

## Golden Rule: Public Released Artifacts Only

Every piece of code in `polypp-community` **must** build and run exclusively against the publicly released artifacts from [`polypp-releases`](https://github.com/cristianburrini/polypp-releases) and PyPI:
- **C / C++:** Use `#include <polypp/polypp_capi.h>` and `find_package(polypp CONFIG REQUIRED)` (`polypp::polypp`).
- **Python:** Use `import polypp` (installed via `pip install polypp` or a release wheel).
- Never assume access to internal/private source headers or custom build trees.

## Ideas for Contributions

- **New Competitor Adapters:** Add live benchmarks against licensed NAG (`C02AGF`/`poly_real_fpml`), Boost.Math, Yuksel `cyPolynomial`, FLINT/Arb, MATLAB `roots`, or Julia `PolynomialRoots.jl`.
- **Hardware Reports:** Run `python3 benchmarks/run_benchmarks.py --sdk-prefix ...` on Apple Silicon (M2/M3/M4 NEON), AWS Graviton4, Intel Xeon, or AMD EPYC and share reproducible results.
- **Domain Demos:** Self-contained notebooks or C/C++ examples for 5-point visual SLAM, 6R inverse kinematics, CAD ray-surface intersection, Root-MUSIC DoA estimation, or MPC continuation.
- **Utilities:** Small helpers that you wrote around `polypp` in your own application. Each one has its folder under [`utilities/`](utilities/), with a README, an example and a test. The first one is [`batch_threads`](utilities/batch_threads/).
- **Ecosystem Integrations:** Safe wrappers over `polypp_capi.h` for Rust (`polypp-sys`), Julia, MATLAB MEX, C#/.NET, or differentiable PyTorch/JAX layers.

## Running Verification Checks

```bash
pytest -v tests/test_benchmarks.py
```

All contributions are licensed under the repository's [MIT License](LICENSE).
