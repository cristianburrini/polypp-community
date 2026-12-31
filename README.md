# `polypp` Community — Benchmarks, Notebooks, Demos & Ecosystem Integrations

Welcome to **`polypp-community`**, the open-source (MIT-licensed) hub for reproducible benchmarks, interactive Jupyter reports, technical whitepapers, domain demos, and ecosystem integrations built **strictly on top of the public [`polypp-releases`](https://github.com/cristianburrini/polypp-releases) Binary C11 SDK and Python/NumPy wheels**.

> **Zero-Source Guarantee:** Everything in this repository builds and runs exclusively against the official prebuilt C11 Binary SDK (`polypp_capi.h` + `libpolypp`) and `pip install polypp` wheels — no private source code is required or referenced.

---

## Featured Technical Material

### Interactive Real-Time Analytical Ray-Tracing & Precision Microscope Showcase (`D = 4` & `D = 6`)

- **[Explore the Cross-Platform Visual Showcase (`demos/raytrace_showcase/README.md`)](demos/raytrace_showcase/README.md)** — Native Win32 (Windows) and X11 (Linux/WSLg + optional RTX CUDA) split-screen ray tracer comparing `polypp` CPU/CUDA head-to-head against Yuksel `cyPolynomial` and Classic Ferrari FP32 across 5 speed & precision presets with a live **FP64 Oracle Diff Microscope**.
  - **Same-CPU Precision + Speed Proof:** `polypp` CPU **FP64 (53-bit)** runs **1.05×–4.84× faster** than Yuksel CPU **FP32 (24-bit)** across all 5 scenes while achieving **0 holes & 0 banding** (vs. 25,594 holes on large-world CAD zoom and triple-root equator noise on Taubin's sextic heart).
  - **GPU Throughput:** `polypp` CUDA FP32 (RTX 4060) hits **1.13 B rays/s** on `D = 4` tori (**12.1×–14.2×** vs. 8-thread CPU) and **1.06 B rays/s** on `D = 6` sextics (**40.6×** vs. 8-thread CPU).

### Head-to-Head Benchmark Whitepaper (`polypp` vs. MPSolve 3.2, Eigen 3.4, GSL 2.8, NumPy & NAG)

- **[Read the Full Whitepaper (`benchmarks/WHITEPAPER.md`)](benchmarks/WHITEPAPER.md)**
- **Inspect the Pre-Executed Interactive Jupyter Reports:**
  1. **[01 — Throughput, Domain Workloads, SIMD Scaling & Warm-Start Continuation](benchmarks/notebooks/01_throughput_and_scaling.ipynb)**
  2. **[02 — Accuracy Stress Suite, 80-Digit Oracle & Selective DD-106 Certification](benchmarks/notebooks/02_accuracy_and_certification.ipynb)**
  3. **[03 — Executive Scorecard, Pareto Frontier & NAG Library Comparison](benchmarks/notebooks/03_executive_summary_and_nag_comparison.ipynb)**

![Polynomial Solver Landscape: Throughput vs. Hard-Case Accuracy Frontier](benchmarks/results/figures/fig09_pareto_frontier.png)

### Headline Measured Results (AMD Ryzen 5 5600G, 8 threads, GCC 15.2.0 `-O3 -march=native`)

| Workload | `polypp` (Released C11 SDK) | Head-to-Head Speedup |
| :--- | :--- | :--- |
| **CAD / Ray-Tracing ($D=4$, real-only, $N=65{,}536$)** | **7.02 ns/poly** (142.4 M poly/s) | **35.2×** vs. Eigen 3.4 OMP · **18.6×** vs. GSL 2.8 OMP · **250,489×** vs. MPSolve 3.2 |
| **5-Point Visual SLAM ($D=10$, real-only, $N=32{,}768$)** | **154.8 ns/poly** (6.25 M poly/s) | **13.7×** vs. Eigen 3.4 OMP · **70.4×** vs. batched `np.linalg.eigvals` · **247×** vs. `np.roots` |
| **Robotics 6R IK ($D=16$, $N=16{,}384$)** | **343.5 ns/poly** (2.77 M poly/s) | **13.8×** vs. Eigen 3.4 OMP · **78.2×** vs. batched `np.linalg.eigvals` |
| **Radar Root-MUSIC ($D=32$, complex, $N=8{,}192$)** | **1.28 µs/poly** (687 ns FP32) | **32.8×** vs. Eigen 3.4 complex OMP (**61.2×** in FP32) |
| **Mixed-Batch Certified (10,000 $D=15$: 99% Rand + 1% $W_{15}$)** | **34.6 ms total** (100% certified, $W_{15}$ err = $7.39\times 10^{-13}$) | **1.59× faster than uncertified Eigen 3.4 OMP** (55.2 ms) · **1,047× faster than MPSolve 3.2** (36.28 s) |
| **Warm-Start Continuation ($D=32$, $\delta=10^{-6}$)** | **525 ns/poly** (100% hit rate) | **2.37×** over cold `polypp` · **50.7×** over Eigen 3.4 OMP *(unique capability)* |
| **High-Degree Scalar ($D=512$)** | **5.75 ms** ($\eta = 4.3\times 10^{-13}$) | **12.8×** vs. MPSolve 3.2 · **48.1×** vs. GSL 2.8 · **311.4×** vs. Eigen 3.4 *(Eigen fails at $\eta=0.96$)* |

---

## Quickstart: Reproduce on Your Own Hardware

1. **Install `polypp` Python wheel** (from PyPI or [polypp-releases](https://github.com/cristianburrini/polypp-releases/releases)):
   ```bash
   pip install polypp numpy scipy matplotlib mpmath nbformat nbclient ipykernel pytest
   ```
2. **Download & unpack the C11 Binary SDK** for your platform from [polypp-releases](https://github.com/cristianburrini/polypp-releases/releases):
   ```bash
   tar -xzf polypp-sdk-<ver>-linux-x86_64.tar.gz -C ./sdk
   ```
3. **Run the full C++ & Python benchmark suite and regenerate all notebooks & figures:**
   ```bash
   python3 benchmarks/run_benchmarks.py --sdk-prefix ./sdk/polypp-sdk-<ver>-linux-x86_64
   ```
   *(Or pass `--quick` for a ~20-second verification run; see [`benchmarks/README.md`](benchmarks/README.md) for competitor installation and optional NAG plug-in flags.)*

---

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| [`examples/multithreading/`](examples/multithreading/) | Copy-paste multi-core examples over the zero-OpenMP strided C11 SDK (`std::thread`, application-side OpenMP) and Python `num_threads` |
| [`utilities/batch_threads/`](utilities/batch_threads/) | C++11 header that splits one batch over several threads; the caller chooses how many |
| [`integrations/`](integrations/README.md) | Community language bindings, test suites, and runnable examples for Rust, MATLAB and GNU Octave MEX, Julia (`Polypp.jl`), and C#/.NET |
| [`benchmarks/`](benchmarks/) | Head-to-head C++ & Python harnesses, whitepaper, raw JSON data, high-DPI figures, and executed Jupyter notebooks |
| [`demos/raytrace_showcase/`](demos/raytrace_showcase/) | Native Win32 / X11 / CUDA analytical ray-tracing (`D=4`, `D=6`) & FP64 Precision Diff Microscope visual showcase |
| [`demos/window3d/`](demos/window3d/) | macOS demo: the webcam finds the eyes of the viewer, and the screen shows a ray-traced 3D room as if it were a window |
| [`tests/`](tests/) | Automated `pytest` verification suite auditing schemas, 80-digit oracle soundness, notebook execution, and public-SDK-only hygiene |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Guidelines for contributing new benchmarks, domain demos (SLAM, IK, CAD, DSP), or language integrations (Rust, Julia, MATLAB, PyTorch) |

---

## Related Repositories

- **[`cristianburrini/polybench`](https://github.com/cristianburrini/polybench)** — Open-source (MIT) solver-neutral polynomial evaluation framework, 256-bit dual-oracle `.pbench` shards, symmetric Solver Registry (`adapters/`), and 1-click Google Colab troubleshooting notebooks.
- **[`cristianburrini/polypp-releases`](https://github.com/cristianburrini/polypp-releases)** — Official prebuilt unified zero-OpenMP C11 Binary SDKs, Python wheels, SHA-256 checksums, public `polypp_capi.h`, and SDK documentation.

## License

All benchmarks, notebooks, demos, and tooling in this repository are licensed under the **[MIT License](LICENSE)**.  
The underlying `polypp` binary SDK and Python wheels distributed via [`polypp-releases`](https://github.com/cristianburrini/polypp-releases) remain governed by `polypp`'s dual license (GPL-3.0-only / Commercial SDK license).
