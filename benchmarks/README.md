# `polypp` Head-to-Head Benchmark Suite & Jupyter Reports

Reproducible C++17 and Python/NumPy benchmark harnesses comparing **`polypp`** against **MPSolve 3.2 (`libmps`)**, **Eigen 3.4**, **GSL 2.8**, **NumPy (`np.roots`, `np.polynomial.polynomial.polyroots`, batched `np.linalg.eigvals`)**, and optional commercial **NAG Library (`C02AGF` / `poly_real_fpml`)**.

---

## Contents

| Path | Description |
| :--- | :--- |
| **[WHITEPAPER.md](WHITEPAPER.md)** | Publication-ready technical whitepaper with measured tables, embedded figures, methodology, and NAG architectural/diagnostics comparison |
| **[notebooks/01_throughput_and_scaling.ipynb](notebooks/01_throughput_and_scaling.ipynb)** | Executed interactive report: C++ & Python throughput ($D=2\dots 64$), 4 industrial domain workloads, runtime CPUID multi-ISA & OpenMP scaling, warm-start continuation, and high-degree $O(D^2)$ vs. $O(D^3)$ scaling ($D=32\dots 512$) |
| **[notebooks/02_accuracy_and_certification.ipynb](notebooks/02_accuracy_and_certification.ipynb)** | Executed interactive report: 10-case ill-conditioned & clustered stress suite, 80-digit `mpmath` / 256-bit oracle verification, certified inclusion disk soundness audit, mixed-batch selective DD-106 escalation, and complex-plane cluster zoom plots |
| **[notebooks/03_executive_summary_and_nag_comparison.ipynb](notebooks/03_executive_summary_and_nag_comparison.ipynb)** | Executed interactive report: Executive scorecard, Throughput vs. Accuracy Pareto frontier, full capability/diagnostics matrix (including NAG `C02AGF` / `poly_real_fpml`), and live NAG plug-in table |
| **[cpp/bench_cpp.cpp](cpp/bench_cpp.cpp)** | Self-contained C++17 benchmark binary (auto-detects Eigen3, GSL, MPSolve `libmps`, Boost/MPFR/MPC, and optional NAG C Library) |
| **[python/bench_python.py](python/bench_python.py)** | Self-contained Python/NumPy/SciPy/mpmath/optional-NAG benchmark harness |
| **[polybench_compare.py](polybench_compare.py)** | Standardized Pareto accuracy-vs-throughput runner powered by [`polybench`](https://github.com/cristianburrini/polybench) (MIT) |
| **[adapters/python/](adapters/python/)** | Pluggable `polybench.SolverAdapter` implementations for released `polypp` wheels and NumPy baselines (`np.linalg.eigvals`, `np.roots`) |
| **[run_benchmarks.py](run_benchmarks.py)** | One-command orchestrator: builds binaries, runs C++ & Python suites, executes all notebooks in place, and regenerates all high-DPI figures |
| **[results/](results/)** | Raw JSON measurements (`cpp_results.json`, `python_results.json`) and generated high-DPI figures (`results/figures/*.png`) |

---

## Quick Reproduction

### 1. Install Competitor Libraries (Optional — All Competitors Auto-Detected)

**Ubuntu / Debian / WSL2:**
```bash
sudo apt-get update
sudo apt-get install -y cmake g++ libeigen3-dev libgsl-dev libmps-dev mpsolve \
    libboost-dev libmpfr-dev libmpc-dev \
    python3-numpy python3-scipy python3-matplotlib python3-mpmath \
    python3-nbformat python3-nbclient python3-ipykernel python3-pytest
```

**macOS (Homebrew):**
```bash
brew install cmake eigen gsl boost mpfr libmpc
# MPSolve (optional): build from source or brew tap if available
pip install numpy scipy matplotlib mpmath nbformat nbclient ipykernel pytest
```

**Windows (MSVC 2022 + Python):**
- Python/NumPy benchmarks work out of the box once `pip install polypp` is installed.
- For C++ head-to-head with Eigen3/GSL/MPSolve on Windows, run inside WSL2 Ubuntu (recommended) or unpack the `windows-x64-msvc` SDK archive and supply CMake paths to vcpkg-installed Eigen3/GSL.

### 2. Download Released `polypp` Binaries

- **Python / NumPy:** Install the prebuilt wheel from PyPI or [`polypp-releases`](https://github.com/cristianburrini/polypp-releases/releases):
  ```bash
  pip install polypp
  ```
- **C / C++ Binary SDK:** Download the platform archive from [`polypp-releases`](https://github.com/cristianburrini/polypp-releases/releases) and unpack it:
  ```bash
  tar -xzf polypp-sdk-<ver>-linux-x86_64-omp.tar.gz -C ./sdk
  ```

### 3. Run the Full Suite & Regenerate Executed Notebooks

```bash
# Full publication-grade benchmark run + notebook execution + figure regeneration
python3 benchmarks/run_benchmarks.py --sdk-prefix ./sdk/polypp-sdk-<ver>-linux-x86_64-omp

# Fast smoke run (~15-30 seconds) for CI or quick verification
python3 benchmarks/run_benchmarks.py --sdk-prefix ./sdk/polypp-sdk-<ver>-linux-x86_64-omp --quick
```

### 4. Optional Commercial NAG Library Plug-In

Because the NAG Library is proprietary commercial software, live NAG timings are **never fabricated**. If you hold a licensed NAG installation:

- **Python (`naginterfaces`):** Simply install `naginterfaces` in your Python environment; `bench_python.py` automatically detects `naginterfaces.library.zeros.poly_real_fpml`, benchmarks it on the exact same polynomials, and populates the live NAG comparison table in Notebook 03.
- **C++ (`libnagc_nag`):** Pass your NAG header and library paths to the orchestrator:
  ```bash
  python3 benchmarks/run_benchmarks.py \
      --sdk-prefix ./sdk/polypp-sdk-<ver>-linux-x86_64-omp \
      --nag-include /opt/nag/cll6i28dcl/include \
      --nag-lib /opt/nag/cll6i28dcl/lib/libnagc_nag.so
  ```

---

## Benchmark Fairness & Verification Principles

1. **Identical compiler & machine**: Every C++ solver (`polypp`, Eigen3, GSL, MPSolve) is built/linked in the same C++17 `-O3 -march=native` binary and evaluated on identical deterministic polynomial batches.
2. **Real shipped SDK**: `polypp` batch benchmarks call the public C11 multi-ISA fat binary (`libpolypp`), not an unshippable private flag configuration.
3. **No CLI subprocess tax on MPSolve**: MPSolve 3.2 is called directly in-process via `<mps/mps.h>` (`libmps`, `MPS_ALGORITHM_SECULAR_GA`), with `n_threads=1` on low/medium degrees so MPSolve is not penalized by pthread pool startup overhead.
4. **Best-case competitor setups**: Eigen3 uses compile-time fixed-size `PolynomialSolver<double, D>` for $D \in \{4, 8, 10, 16\}$ and is wrapped in `#pragma omp parallel for` for multi-core parity. GSL pre-allocates `gsl_poly_complex_workspace` outside timed loops and uses thread-local workspaces under OpenMP. NumPy is benchmarked with **both** `np.roots` and vectorized batched `np.linalg.eigvals` on companion matrices.
5. **Implementation-independent accuracy metrics**: Every accuracy claim is verified via 80-bit/80-digit normwise backward error $\eta(z_i) = |P(z_i)| / \sum_k |c_k|\,|z_i|^k$ and exact Hungarian-matched forward root error against a 256-bit MPSolve / 80-digit `mpmath` oracle.

---

## Standardized Evaluation with `polybench` (MIT)

You can also evaluate released `polypp` wheels against vectorized `np.linalg.eigvals` (and your own custom solver adapters) on the federated, mathematically certified 256-bit MPSolve oracle & soak shards (`datasets-v6`, `.pbench.gz`) published in [`cristianburrini/polybench`](https://github.com/cristianburrini/polybench):

```bash
pip install polypp git+https://github.com/cristianburrini/polybench.git@v1.9.1

# Run targeted streaming Pareto evaluation across TOMS Table 1-26, Near-Biquadratic, and Samples B/F
python3 benchmarks/polybench_compare.py \
  --dataset quartic_toms_table1_26 \
  --dataset quartic_near_biquad_stress \
  --dataset quartic_sample_f \
  --mode full --include-certified
```
