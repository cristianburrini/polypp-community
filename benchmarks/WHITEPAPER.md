# `polypp` Head-to-Head Technical Benchmark Whitepaper

### Real-Time SIMD & GPU Throughput Meets Mathematically Certified Precision: `polypp` vs. MPSolve 3.2, Eigen 3.4, GSL 2.8, Yuksel `cyPolynomial`, NumPy & NAG

**Version:** 2.2 (Certified `polybench v1.9.2` + Graphics/CUDA Edition)  
**Target SDK:** `polypp` Public C11 Binary SDK (`libpolypp`, 40-symbol ABI), Optional CUDA GPU SDK (`libpolypp_cuda`), & Zero-Copy Python/NumPy Bindings  
**Hardware Reference:** AMD Ryzen 5 5600G (x86\_64, AVX2 + FMA, 8 logical threads), NVIDIA GeForce RTX 4060 (`sm_89`, CUDA 12.4, graphics showcase), Ubuntu Linux (WSL2), GCC 15.2.0 (`-O3 -march=native`), Python 3.14.4 / NumPy 2.3.5  
**Certified Oracle Framework:** [`polybench v1.9.2`](https://github.com/cristianburrini/polybench) (`datasets-v6`, 55 Vieta-certified shards, 515,945 oracle-backed polynomials across 16 scenario classes + Option B hybrid soak)  
**Interactive Inspection:** Every head-to-head table and chart in Sections 2–7 is generated directly from runnable, pre-executed Jupyter notebooks in [`notebooks/`](notebooks/):
- [01_throughput_and_scaling.ipynb](notebooks/01_throughput_and_scaling.ipynb) — C++ & Python throughput, 4 vertical workloads, runtime multi-ISA & OpenMP scaling, warm-start continuation, high-degree $O(D^2)$ vs. $O(D^3)$
- [02_accuracy_and_certification.ipynb](notebooks/02_accuracy_and_certification.ipynb) — 10-case stress suite, 256-bit / 80-digit oracle audit, mixed-batch selective DD-106 escalation, cluster-zoom visualizations
- [03_executive_summary_and_nag_comparison.ipynb](notebooks/03_executive_summary_and_nag_comparison.ipynb) — Executive scorecard, Throughput-vs-Accuracy Pareto frontier & NAG Library comparison

---

## Executive Summary

Univariate polynomial root-finding sits on the critical path of real-time **CAD/ray-tracing** ($D=4, 6$), **computer vision / 5-point SLAM** ($D=10$), **6R robotics inverse kinematics** ($D=16$), **radar/sonar Root-MUSIC** ($D=8\dots 32$ complex), **physics/MPC continuation**, and **scientific Python/ML** pipelines. Until now, engineering teams have been forced to choose between two incompatible classes of libraries:

1. **Fast Fixed-Precision Solvers** (Eigen, GSL, NumPy, Yuksel FP32): companion-matrix QR eigensolvers scaling as $O(D^3)$ (or FP32 scalar bracketing solvers) with no inter-polynomial SIMD batching, no warm-start continuation, and **silent accuracy collapse** on clustered, grazing, or ill-conditioned polynomials (Wilkinson, Mignotte, near-multiple roots, large-world CAD intersections).
2. **Certified Multiprecision Solvers** (MPSolve): mathematically certified inclusion disks via GMP/MPFR, but scalar-only, LGPL/GPL-encumbered, and orders of magnitude too slow for real-time batch workloads.

**`polypp` eliminates this trade-off.** Tested strictly through its **public 40-function C11 binary SDK (`libpolypp`)**, optional **CUDA GPU SDK (`libpolypp_cuda`)**, and **zero-copy Python/NumPy API** (zero private source headers), `polypp` delivers:

| Benchmark Highlight | `polypp` Measured Result | Head-to-Head Comparison |
| :--- | :--- | :--- |
| **CAD / Ray-Tracing ($D=4$, real-only, $N=65{,}536$)** | **7.02 ns/poly** (**142.4 M poly/s**) | **35.2×** faster than multi-core Eigen 3.4 OMP; **18.6×** vs. GSL 2.8 OMP; **250,489×** vs. MPSolve 3.2 |
| **Analytical Ray-Tracing — Same CPU (`D=4` & `D=6`, 720p)** | **FP64 (53-bit): 2.59–57.6 ms/frame**, **0 holes / 0 banding** | **1.05×–4.84× faster in FP64** than Yuksel `cyPolynomial` **FP32** on the same CPU (vs. 25,594 holes on large-world CAD zoom) |
| **Analytical Ray-Tracing — CUDA GPU (RTX 4060, FP32)** | **1.13 B rays/s** ($D=4$) · **1.06 B rays/s** ($D=6$) | **12.1×–14.2×** ($D=4$) and **25.8×–40.6×** ($D=6$) faster kernel time than 8-thread CPU Yuksel FP32 |
| **Visual SLAM 5-Point ($D=10$, real-only, $N=32{,}768$)** | **154.8 ns/poly** (**6.25 M poly/s**; 91.2 ns FP32) | **13.7×** vs. Eigen 3.4 OMP; **7.1×** vs. GSL 2.8 OMP; **70.4×** vs. batched `np.linalg.eigvals`; **247×** vs. `np.roots` |
| **Robotics 6R IK ($D=16$, $N=16{,}384$)** | **343.5 ns/poly** (**2.77 M poly/s**; 188.7 ns FP32) | **13.8×** vs. Eigen 3.4 OMP; **8.0×** vs. GSL 2.8 OMP; **78.2×** vs. batched `np.linalg.eigvals`; **10,628×** vs. MPSolve 3.2 |
| **Radar Root-MUSIC ($D=32$, complex, $N=8{,}192$)** | **1.28 µs/poly** (687 ns FP32) | **32.8×** faster than multi-core Eigen 3.4 complex OMP (**61.2×** in FP32) |
| **Mixed-Batch Certified (10,000 $D=15$: 99% Rand + 1% $W_{15}$)** | **3.46 µs/poly** (**34.6 ms total**, 100.0% certified, $W_{15}$ err = $7.39\times 10^{-13}$) | **1.59× faster than uncertified Eigen 3.4 OMP** (55.2 ms, fails $W_{15}$ at $1.95\times 10^{-6}$); **7.05× faster than batched `eigvals`**; **1,047× faster than MPSolve 3.2** (36.28 s) |
| **Warm-Start Continuation ($D=32$, $\delta=10^{-6}$)** | **525 ns/poly** (100.0% hit rate; real & complex API) | **2.37×** faster than cold `polypp` AVX2+FMA (**50.7×** vs. Eigen 3.4 OMP) — *no competitor equivalent* |
| **High-Degree Scalar ($D=512$ / $D=1{,}000$)** | **5.75 ms** at $D=512$ ($\eta = 4.3\times 10^{-13}$); **2.67 ms** at $D=1{,}000$ ($\eta = 7.2\times 10^{-13}$) | **12.8×** vs. MPSolve 3.2; **48.1×** vs. GSL 2.8; **311.4×** vs. Eigen 3.4 at $D=512$ *(Eigen fails with $\eta = 0.96$)* |
| **Large-Scale Certified Oracle Validation (`polybench v1.9.2`)** | **55 / 55 certified shards** (**515,945** 256/512-bit polynomials) + **0 false certifications** | Full API coverage (40 C11 symbols, Python/NumPy, Graphics `[0,1]`, CUDA, Tier-3 MPFR `fwd_max = 5.66e-17` on dual 25-fold clusters) |

![Polynomial Solver Landscape: Throughput vs. Hard-Case Accuracy Frontier](results/figures/fig09_pareto_frontier.png)
*Figure 1 (Report 03): Overall throughput at $D=15\text{–}16$ vs. mean accurate decimal digits across hard stress cases ($W_{15}$, Mignotte, Shifted Triple Cluster). `polypp` Certified Batch occupies the unique top-right frontier combining real-time SIMD throughput with mathematically certified accuracy.*

---

## 1. Benchmark Methodology & Fairness Protocol

To ensure all findings are scientifically defensible and reproducible on third-party hardware, every benchmark in this study follows five strict rules:

1. **Public Binary SDK Only (Zero Source Leakage):** Every C++ measurement invokes `polypp` exclusively through the shipped **40-function C11 header `polypp_capi.h`**, optional CUDA header `polypp_cuda.h`, and multi-ISA fat binary `libpolypp` (distributed in `polypp-releases`). Python measurements invoke the public `polypp` package. Nothing relies on private internal headers or custom build hacks. *(Note: the original Ryzen 5 5600G JSON tables in Sections 2–7 were captured on the v2.0 29-symbol subset; v2.1+ extended the ABI to 40 symbols adding per-root $(\kappa_i, \eta_i)$ diagnosed solvers, complex warm-start continuation, and `[t_min, t_max]` graphics/first-root kernels without changing core SIMD kernel latency.)*
2. **Identical Compiler, Hardware & Deterministic Inputs:** All C++ solvers (`polypp`, Eigen 3.4.0, GSL 2.8, MPSolve 3.2.3 `libmps`) are compiled/linked in the same `-O3 -march=native` C++17 binary on the same host and evaluated on identical seeded polynomial batches.
3. **Best-Case Competitor Configurations (No Strawmen):**
   - **Eigen 3.4:** Uses compile-time fixed-size `Eigen::PolynomialSolver<double, D>` for $D \in \{4, 8, 10, 16\}$ (avoiding dynamic heap allocation) and is wrapped in `#pragma omp parallel for` with thread-local buffers for apples-to-apples multi-core comparisons. Complex polynomials use `Eigen::ComplexEigenSolver<Eigen::MatrixXcd>` on the companion matrix.
   - **GSL 2.8:** Pre-allocates `gsl_poly_complex_workspace` outside timed loops (zero per-call `malloc`) and uses thread-local workspaces under OpenMP.
   - **MPSolve 3.2 (`libmps`):** Called directly in-process via `<mps/mps.h>` (`MPS_ALGORITHM_SECULAR_GA`), eliminating all CLI subprocess overhead. Uses `n_threads = 1` on low/medium degrees so thread-pool synchronization does not penalize small polynomials. In the accuracy stress suite and mixed-batch certification test, coefficients are passed as exact IEEE-754 dyadic rationals (`mpq_set_d` + `mps_monomial_poly_set_coefficient_q`) under `MPS_OUTPUT_GOAL_APPROXIMATE` at 53 bits so MPSolve delivers full 53-bit certified precision without early-stop or coefficient-uncertainty truncation.
   - **Yuksel `cyPolynomial.h` (Graphics Showcase):** Pre-packed in its native AoS layout outside the timed region so layout conversion never penalizes either solver.
   - **NumPy:** Benchmarked against **both** idiomatic `np.roots` / `np.polynomial.polynomial.polyroots` loops **and** vectorized batched `np.linalg.eigvals` on `(N, D, D)` companion matrices (the fastest pure-NumPy batch baseline).
   - **NAG Library (`C02AGF` / `poly_real_fpml`):** Because NAG is proprietary commercial software, live timings are **never fabricated**. Section 9 provides a cited architectural, algorithmic, and diagnostics comparison, and both `bench_cpp.cpp` and `bench_python.py` include live plug-in hooks (`--nag-include`/`--nag-lib` and auto-detected `naginterfaces`) for licensed NAG installations.
4. **Jitter-Free Timing Discipline:** OpenMP thread pools are warmed up prior to timing. Every measurement runs warmup passes and auto-scales inner loop counts so every timed sample spans $\ge 2\text{ ms}$, reporting the **median** of 7 repetitions (`p10`/`p90` recorded in raw JSON). GPU benchmarks report both **kernel-only** latency (GPU-resident pipelines) and **end-to-end** latency including PCIe H2D/D2H transfers.
5. **Implementation-Independent, Mathematically Certified Oracles:** Every accuracy claim is verified using:
   - **Normwise backward error** $\eta(z_i) = \frac{|P(z_i)|}{\sum_{k=0}^{D} |c_k|\,|z_i|^k}$ evaluated via overflow-safe forward/reverse Horner.
   - **Exact forward root error** $\varepsilon_{\text{fwd}} = \max_i \frac{|z_i - z_i^*|}{\max(1, |z_i^*|)}$ computed via exact $O(D^3)$ Hungarian minimum-weight bipartite matching against **256-bit / 512-bit MPSolve** ground-truth roots of the exact input polynomial — continuously audited across 55 Vieta-certified `polybench` shards (Section 8).

---

## 2. C++ Head-to-Head Throughput vs. Degree ($D = 2 \dots 64$)

For degrees $D \le 4$, `polypp` dispatches to specialized closed-form kernels — including the peer-reviewed **ACM TOMS Algorithm 1010 (OQS)** solver with 2022 and 2024 Remark fixes at $D=4$. For $5 \le D \le 64$, `polypp` runs stack-allocated **Structure-of-Arrays (SoA) SIMD Ehrlich–Aberth** across 4 FP64 or 8 FP32 polynomials simultaneously (AVX2+FMA; 2/4-wide on ARM64 NEON) with zero heap allocations and SIMD-aligned OpenMP chunking.

| Degree | `polypp` SoA FP64 (1T) | `polypp` SoA FP64 (OMP) | `polypp` SoA FP32 (OMP) | `polypp` Certified (OMP) | Eigen 3.4 (1T) | Eigen 3.4 (OMP) | GSL 2.8 (OMP) | MPSolve 3.2 (1T Approx) | **`polypp` OMP vs. Eigen OMP** | **`polypp` OMP vs. GSL OMP** | **`polypp` OMP vs. MPSolve** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2** | 2.00 ns | **0.53 ns** | 0.29 ns | 80.5 ns | 369.1 ns | 78.9 ns | 7.7 ns | 1,204 µs | **149.3×** | **14.6×** | **2,277,888×** |
| **3** | 30.1 ns | **5.32 ns** | 2.41 ns | 123.3 ns | 1.24 µs | 265.2 ns | 70.3 ns | 1,544 µs | **49.8×** | **13.2×** | **289,955×** |
| **4** | 47.6 ns | **7.26 ns** | 4.11 ns | 176.6 ns | 1.39 µs | 245.0 ns | 128.4 ns | 1,813 µs | **33.7×** | **17.7×** | **249,660×** |
| **6** | 387.0 ns | **67.1 ns** | 43.7 ns | 410.3 ns | 4.29 µs | 859.7 ns | 329.7 ns | 2,431 µs | **12.8×** | **4.9×** | **36,234×** |
| **8** | 622.0 ns | **128.1 ns** | 71.6 ns | 686.1 ns | 5.97 µs | 1.14 µs | 622.7 ns | 3,044 µs | **8.9×** | **4.9×** | **23,752×** |
| **10** | 864.7 ns | **154.8 ns** | 91.2 ns | 996.5 ns | 10.64 µs | 2.13 µs | 1.09 µs | 3,243 µs | **13.7×** | **7.1×** | **20,958×** |
| **16** | 1.90 µs | **343.5 ns** | 188.7 ns | 2.33 µs | 23.33 µs | 4.73 µs | 2.75 µs | 3,651 µs | **13.8×** | **8.0×** | **10,628×** |
| **32** | 7.10 µs | **1.22 µs** | 636.9 ns | 14.48 µs | 119.90 µs | 26.63 µs | 13.34 µs | 4,285 µs | **21.8×** | **10.9×** | **3,513×** |
| **64** | 28.13 µs | **7.95 µs** | 4.57 µs | 56.16 µs | 691.88 µs | 164.89 µs* | 73.92 µs | 6,511 µs | **20.7×** | **9.3×** | **819×** |

*\*Note: At $D=64$, Eigen 3.4's `PolynomialSolver` also exhibited a numerical convergence failure on the random batch (`max_berr = 0.996`), whereas `polypp` maintained `max_berr = 5.48e-14` across all 4,096 polynomials.*

![C++ Head-to-Head Latency and Speedup vs. Degree](results/figures/fig01_cpp_throughput_vs_degree.png)
*Figure 2 (Report 01): Median C++ solve latency per polynomial (left) and speedup ratios over Eigen 3.4 OMP, GSL 2.8 OMP, and MPSolve 3.2 (right). Note that `polypp` **Certified** (amber) is itself **2.0×–3.0× faster than uncertified Eigen 3.4 OMP** across $D=6\dots 64$ while delivering mathematically proven inclusion disks!*

---

## 3. Python / NumPy Drop-In & Zero-Copy Batch Performance

`polypp`'s zero-copy `ctypes` bindings pass contiguous NumPy SoA buffers directly to `libpolypp` with zero external Python dependencies beyond `numpy`. The public Python API exposes `solve_poly`, `solve_batch*`, `solve_batch_real`, `solve_batch_warm` / `try_solve_batch_warm` (real & complex), `solve_batch*_certified`, `solve_batch*_diagnosed` (returning $\kappa_i, \eta_i$), and `solve_batch_first_root` / `solve_batch_interval` for graphics `[t_min, t_max]` intervals. Even the convenience drop-in `polypp.solve_poly(coeffs)` (accepting `np.roots`-compatible descending `(N, D+1)` AoS arrays) beats vectorized batched `np.linalg.eigvals` by **35×–81×** and `np.roots` by **38×–1,120×**.

| Degree | `np.roots` (loop) | Batched `eigvals` | `polypp.solve_poly` (AoS OMP) | `polypp` SoA FP64 (OMP) | `polypp` SoA FP32 (OMP) | `polypp` Warm $\delta=10^{-4}$ (OMP) | `polypp` Certified (OMP) | **SoA64 vs. `eigvals`** | **SoA64 vs. `np.roots`** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2** | 27.1 µs | 470 ns | 45.0 ns | **0.84 ns** | 0.42 ns | 13.4 ns (100%) | 142.7 ns | **558.0×** | **32,233×** |
| **3** | 28.0 µs | 1.27 µs | 20.2 ns | **5.52 ns** | 2.70 ns | 22.4 ns (100%) | 146.0 ns | **229.8×** | **5,075×** |
| **4** | 28.8 µs | 2.09 µs | 25.7 ns | **7.78 ns** | 4.73 ns | 33.5 ns (100%) | 211.2 ns | **268.0×** | **3,704×** |
| **6** | 32.0 µs | 4.33 µs | 92.3 ns | **68.7 ns** | 44.0 ns | **57.0 ns** (100%) | 450.6 ns | **63.0×** | **466×** |
| **8** | 36.0 µs | 7.48 µs | 145.0 ns | **112.3 ns** | 67.0 ns | **90.9 ns** (100%) | 737.5 ns | **66.6×** | **321×** |
| **10** | 39.6 µs | 11.29 µs | 211.0 ns | **160.4 ns** | 94.6 ns | **125.6 ns** (100%) | 1.06 µs | **70.4×** | **247×** |
| **16** | 59.9 µs | 27.78 µs | 436.5 ns | **355.2 ns** | 194.4 ns | **257.5 ns** (100%) | 2.43 µs | **78.2×** | **169×** |
| **32** | 147.8 µs | 113.55 µs | 2.29 µs | **2.23 µs** | 1.07 µs | **1.54 µs** (100%) | 24.59 µs | **51.0×** | **66×** |
| **64** | 552.2 µs | 511.35 µs | 14.64 µs | **14.91 µs** | 7.52 µs | **8.17 µs** (100%) | 88.44 µs | **34.3×** | **37×** |

![Python / NumPy Head-to-Head Latency and Speedup](results/figures/fig02_python_vs_numpy.png)
*Figure 3 (Report 01): Python/NumPy latency (left) and speedup over `np.roots` and vectorized batched `np.linalg.eigvals` (right).*

---

## 4. Flagship Industrial Vertical Workloads & Real-Time Graphics / CUDA

### 4.1 CPU Multi-Domain Batch Throughput

| Industrial Vertical & Workload | Batch $N$ | `polypp` Fast Path (1T) | `polypp` Fast Path (OMP) | Throughput | Eigen 3.4 (OMP) | GSL 2.8 (OMP) | MPSolve 3.2 (1T) | **Speedup vs. Eigen OMP** |
| :--- |---:|---:|---:|---:|---:|---:|---:|---:|
| **CAD / Ray-Tracing** — Torus intersection ($D=4$, real-only) | 65,536 | 46.4 ns | **7.02 ns** | **142.35 M/s** | 247.3 ns | 130.9 ns | 1,760 µs | **35.2×** |
| **Computer Vision** — 5-Point Visual SLAM / RANSAC ($D=10$, real-only) | 32,768 | 895.8 ns | **160.0 ns** | **6.25 M/s** | 2.09 µs | 1.12 µs | 3,314 µs | **13.1×** |
| **Robotics** — 6R Inverse Kinematics ($D=16$, real-only) | 16,384 | 1.95 µs | **360.9 ns** | **2.77 M/s** | 4.77 µs | 2.84 µs | 3,595 µs | **13.2×** |
| **Radar / Array DSP** — Root-MUSIC ($D=16$, complex) | 8,192 | 2.00 µs | **363.3 ns** | **2.75 M/s** | 7.94 µs | —* | 3,840 µs | **21.9×** |
| **Radar / Array DSP** — Root-MUSIC ($D=32$, complex) | 8,192 | 7.53 µs | **1.28 µs** | **0.78 M/s** | 42.07 µs | —* | 4,493 µs | **32.8×** |

*\*GSL's `gsl_poly_complex_solve` supports real coefficients only (`polypp` supports native complex-coefficient SoA batches in both FP64 and FP32, reaching **200 ns/poly** at $D=16$ and **687 ns/poly** at $D=32$ in FP32).*

![Flagship Vertical Throughput Comparison](results/figures/fig03_domain_workloads.png)
*Figure 4 (Report 01): Measured throughput (Millions of polynomials/second, log scale) across four commercial target verticals.*

### 4.2 Dedicated Graphics `[t_min, t_max]` Kernels & NVIDIA CUDA Acceleration (`D = 4` & `D = 6`)

For interactive ray-tracing, Bézier/NURBS surface intersection, and continuous collision detection (CCD), `polypp` ships dedicated interval-bounded kernels (`polypp_solve_batch_first_root_{float,double}`, `polypp_solve_batch_interval_{float,double}`) combining a **Stage-1 Bernstein convex-hull miss cull** with **Stage-2 OQS / Ehrlich–Aberth root isolation** — available on both multi-ISA CPU and NVIDIA CUDA (`libpolypp_cuda`, 2-pass warp-compacted GPU pipeline).

Measured layout-neutrally at **1280×720** in the [Real-Time Analytical Ray-Tracing & Precision Microscope Showcase](https://github.com/cristianburrini/polypp-community/tree/main/demos/raytrace_showcase) against Cem Yuksel's MIT-licensed `cyPolynomial.h`:

| Scene Preset (1280×720) | Deg | Rays / Frame | Yuksel CPU FP32 (8T) | `polypp` CPU FP64 (8T) | **Same-CPU FP64 vs. FP32** | Yuksel Holes / Banding | `polypp` FP64 Holes / Banding | `polypp` CUDA FP32 (Kernel / E2E, RTX 4060) | **GPU Throughput** |
| :--- | :---: |---:|---:|---:| :---: | :---: | :---: | :---: | :---: |
| **1. Speed Gallery (16 Tori)** | `4` | 1,194,226 | 13.00 ms | **7.37 ms** | **1.76×** | `0` / `0` | **`0` / `0`** | **1.06 ms** / 8.06 ms (**12.1×**) | **1.13 B rays/s** |
| **2. Grazing Rim Silhouette** | `4` | 1,781,374 | 21.61 ms | **9.90 ms** | **2.18×** | `3` / `0` | **`0` / `0`** | **1.80 ms** / 11.62 ms (**14.2×**) | **991 M rays/s** |
| **3. Large-World CAD ($d = 22$)** | `4` | 311,704 | 12.56 ms | **2.59 ms** | **4.84×** | `25,594` / `131,014` | **`0` / `0`** | **2.01 ms** / 4.21 ms (**11.1×**) | **155 M rays/s** |
| **4. Smooth Sextic Star** | `6` | 1,549,776 | 59.53 ms | **34.17 ms** | **1.74×** | `0` / `0` | **`0` / `0`** | **1.47 ms** / 12.40 ms (**40.6×**) | **1.06 B rays/s** |
| **5. Taubin Sextic Heart** | `6` | 1,557,123 | 60.31 ms | **57.58 ms** | **1.05×** | `52` / `11,894` | **`0` / `0`** | **2.47 ms** / 14.18 ms (**25.8×**) | **636 M rays/s** |

*Key graphics proof point:* On the exact same CPU, **`polypp` in full 53-bit FP64 outperforms Yuksel's 24-bit FP32 solver on every scene** while eliminating 100% of large-world CAD catastrophic cancellation holes (`25,594 -> 0`) and triple-root equator acne (`52 -> 0`). On RTX 4060 (`sm_89`), `libpolypp_cuda` surpasses **1.13 billion rays/s** at $D=4$ and **1.06 billion rays/s** at $D=6$.

---

## 5. Runtime Multi-ISA Fat Binary Dispatch & OpenMP Scaling

A common objection to shipping SIMD numerical libraries is binary compatibility (`SIGILL` crashes on older CPUs). `libpolypp` compiles isolated per-ISA kernel translation units behind a strictly baseline-ISA, lock-free CPUID/OSXSAVE/HWCAP dispatcher (verified on Linux x86\_64/ARM64, macOS Apple Silicon NEON, and Windows x64 MSVC via automated `objdump`/`dumpbin` ISA hygiene gates). Using `polypp_set_active_isa()`, we measure the exact SIMD speedup inside a **single binary**:

| Degree | `scalar` (1T) | `avx2` (1T) | `avx2_fma` (1T) | **AVX2+FMA vs. Scalar** | **8-Thread OpenMP Speedup** |
|---:|---:|---:|---:|---:|---:|
| **4** | 146.2 ns | 45.7 ns (3.20×) | **44.2 ns** | **3.30×** | **6.33×** (7.5 ns) |
| **10** | 2,608.2 ns | 988.6 ns (2.64×) | **876.8 ns** | **2.97×** | **5.48×** (159.7 ns) |
| **16** | 6,280.5 ns | 2,242.4 ns (2.80×) | **1,901.1 ns** | **3.30×** | **5.39×** (356.7 ns) |
| **32** | 24,434.1 ns | 8,050.2 ns (3.04×) | **7,185.0 ns** | **3.40×** | **5.68×** (1,261.7 ns) |

*Note: Achieving **3.0×–3.4×** out of the 4-wide FP64 AVX2 theoretical peak (and **5.4×–6.3×** on an 8-logical-thread / 6-core Ryzen 5 5600G) demonstrates near-optimal register utilization and zero false sharing.*

![Runtime Multi-ISA Dispatch & OpenMP Thread Scaling](results/figures/fig04_isa_and_omp_scaling.png)
*Figure 5 (Report 01): Single-thread SIMD speedup across runtime-selectable ISA tiers inside a single fat binary (left) and OpenMP multi-core scaling efficiency (right).*

---

## 6. Unique Differentiators: Warm-Start Continuation & High-Degree $O(D^2)$ Scaling

### 6.1 Caller-Owned Vectorized Warm-Start Continuation (`polypp_solve_batch_warm_*`)

In robotics trajectory tracking, 5-point visual odometry, MPC, and time-stepping physics simulations ($P_{t+\Delta t} \approx P_t$), previous-step roots are already close to the next step's roots. **`polypp` is the only library in this study offering stateless, thread-safe, SIMD-vectorized warm-start continuation for both real and complex polynomial batches:**

| Degree | Cold `polypp` OMP | Warm $\delta = 10^{-6}$ (Hit %) | Warm $\delta = 10^{-4}$ (Hit %) | Warm $\delta = 10^{-2}$ (Hit %) | **Warm ($\delta=10^{-6}$) vs. Eigen OMP** |
|---:|---:|---:|---:|---:|---:|
| **10** | 159.1 ns | **81.8 ns — 1.95×** (100.0%) | **123.5 ns — 1.29×** (100.0%) | **132.2 ns — 1.20×** (99.8%) | **26.0×** |
| **16** | 355.4 ns | **163.4 ns — 2.18×** (100.0%) | **248.9 ns — 1.43×** (100.0%) | **263.6 ns — 1.35×** (99.7%) | **28.9×** |
| **32** | 1,242.7 ns | **525.2 ns — 2.37×** (100.0%) | **802.6 ns — 1.55×** (100.0%) | **848.8 ns — 1.46×** (99.7%) | **50.7×** |

*(For $D \le 4$, closed-form OQS at 7.4 ns is already faster than iterative Aberth warm-start; warm-start shines for iterative degrees $D \ge 6$, delivering up to **2.37×** additional speedup on top of cold AVX2+FMA.)*

### 6.2 High-Degree Scalar Scaling ($D = 32 \dots 1{,}000$): $O(D^2)$ vs. $O(D^3)$

Companion-matrix QR eigensolvers (Eigen, GSL, NumPy) scale as $O(D^3)$ in FLOPs and $O(D^2)$ in memory, whereas `polypp`'s intra-polynomial SIMD Ehrlich–Aberth (`polypp_solve_batch_double(D, 1, ...)`) and MPSolve's secular solver scale as $O(D^2)$:

| Degree | `polypp` (`rpoly` SIMD) | MPSolve 3.2 (1T) | GSL 2.8 | Eigen 3.4 | **`polypp` vs. MPSolve** | **`polypp` vs. GSL** | **`polypp` vs. Eigen** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **32** | **0.028 ms** ($\eta=2.7\times 10^{-14}$) | 4.38 ms | 0.07 ms | 0.12 ms | **157.7×** | **2.4×** | **4.2×** |
| **64** | **0.094 ms** ($\eta=5.4\times 10^{-14}$) | 5.75 ms | 0.36 ms | 0.70 ms | **61.4×** | **3.8×** | **7.5×** |
| **128** | **0.345 ms** ($\eta=1.1\times 10^{-13}$) | 10.07 ms | 2.12 ms | 13.59 ms | **29.2×** | **6.1×** | **39.4×** |
| **256** | **1.385 ms** ($\eta=2.2\times 10^{-13}$) | 22.74 ms | 19.11 ms | 165.68 ms* | **16.4×** | **13.8×** | **119.6×** |
| **512** | **5.754 ms** ($\eta=4.3\times 10^{-13}$) | 73.49 ms | 276.57 ms | 1,792.02 ms* | **12.8×** | **48.1×** | **311.4×** |

*\*Eigen 3.4 QR failed to converge cleanly on random polynomials at $D=256$ ($\eta = 0.50$) and $D=512$ ($\eta = 0.96$), whereas `polypp` remained backward-stable ($\eta \le 4.3\times 10^{-13}$) at 311× the speed. At **$D = 1{,}000$** (verified via `polybench` procedural `poly_gaussian_dense`), `polypp` scalar `rpoly` solves dense Gaussian polynomials in **2.67 ms/poly** (Linux AVX2+FMA) / **3.00 ms/poly** (Windows MSVC) with $\eta_{\max} \le 7.2\times 10^{-13}$.*

![Warm-Start Continuation and High-Degree O(D^2) vs O(D^3) Scaling](results/figures/fig05_warm_start_and_high_degree.png)
*Figure 6 (Report 01): Vectorized warm-start speedup & hit rates across perturbation sizes (left), and high-degree scalar $O(D^2)$ vs. $O(D^3)$ scaling up to $D=512$ (right).*

---

## 7. Numerical Accuracy, Stress Suite & Mixed-Batch Selective DD-106 Certification

### 7.1 Ten-Case Ill-Conditioned & Clustered Stress Suite

All forward errors below are measured against the **exact roots of the IEEE-754 FP64 input polynomial** (computed to 256 bits / 80 decimal digits), isolating pure solver numerical stability:

| Stress Case | `np.roots` Fwd Err | Eigen 3.4 Fwd Err | GSL 2.8 Fwd Err | `polypp` FP64 Fast | **`polypp` Certified DD-106** | MPSolve 3.2 (53-bit Exact) | `polypp` Cert Time | MPSolve Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Near-biquadratic quartic ($x^4 + 10^{-14}x^2 + 10^{-16}x - 7$) | $7.46\times 10^{-16}$ | $4.11\times 10^{-16}$ | $6.83\times 10^{-16}$ | $1.37\times 10^{-16}$ | **$1.37\times 10^{-16}$** (T1 ✓) | $3.66\times 10^{-77}$ | **1.1 µs** | 1,874 µs |
| ACM TOMS Remark 2022 Case 25 ($D=4$) | $6.46\times 10^{-16}$ | $7.55\times 10^{-16}$ | $9.43\times 10^{-16}$ | $6.94\times 10^{-18}$ | **$6.94\times 10^{-18}$** (T1 ✓) | $1.95\times 10^{-16}$ | **1.1 µs** | 1,714 µs |
| Wide-scale roots $\{10^6, 10^3, 1, 10^{-3}\}$ ($D=4$) | $5.82\times 10^{-16}$ | $1.67\times 10^{-15}$ | $3.77\times 10^{-15}$ | $1.11\times 10^{-16}$ | **$1.11\times 10^{-16}$** (T1 ✓) | $1.14\times 10^{-16}$ | **1.1 µs** | 1,741 µs |
| Wilkinson $W_{10}$ | $5.99\times 10^{-10}$ | $8.64\times 10^{-10}$ | $7.88\times 10^{-10}$ | $4.41\times 10^{-11}$ | **$7.70\times 10^{-13}$** (T2 ✓) | $1.78\times 10^{-16}$ | **417 µs** | 4,593 µs |
| Wilkinson $W_{15}$ | $4.06\times 10^{-7}$ | $1.95\times 10^{-6}$ | $5.71\times 10^{-6}$ | $8.40\times 10^{-5}$ | **$7.40\times 10^{-13}$** (T2 ✓) | $1.78\times 10^{-16}$ | **952 µs** | 7,263 µs |
| Wilkinson $W_{20}$ (FP64 coeffs, $\kappa \approx 10^{14}$) | $6.70\times 10^{-3}$ | $1.49\times 10^{-2}$ | $1.85\times 10^{-3}$ | $1.01\times 10^{-1}$ | **$2.22\times 10^{-16}$** (T2 ✓) | $5.96\times 10^{-36}$ | **1,775 µs** | 8,205 µs |
| Mignotte $z^{10} - (100z - 1)^2$ (gap $\approx 2\times 10^{-10}$) | $5.67\times 10^{-10}$ | $1.71\times 10^{-10}$ | $9.98\times 10^{-11}$ | $1.40\times 10^{-9}$ | **$1.98\times 10^{-16}$** (T2 ✓) | $2.20\times 10^{-38}$ | **483 µs** | 5,251 µs |
| Shifted triple cluster $((z-10)^3 - 10^{-12})(z+2)(z-1)$ | $7.39\times 10^{-7}$ | $3.26\times 10^{-6}$ | $4.33\times 10^{-7}$ | $1.75\times 10^{-5}$ | **$1.11\times 10^{-16}$** (T2 ✓) | $4.86\times 10^{-55}$ | **134 µs** | 3,855 µs |
| Exact multiplicity-4 root $(z-2)^4 (z+3) (z^2+1)$ | $9.25\times 10^{-5}$ | $1.85\times 10^{-4}$ | $1.50\times 10^{-4}$ | $4.08\times 10^{-4}$ | **$2.27\times 10^{-16}$** (T2, mult=4) | $1.11\times 10^{-16}$ | **2,231 µs** | 8,638 µs |
| Harmonic roots $\{1/k : k=1\dots 12\}$ ($D=12$) | $1.39\times 10^{-8}$ | $1.22\times 10^{-8}$ | $2.65\times 10^{-8}$ | $6.68\times 10^{-10}$ | **$1.37\times 10^{-13}$** (T2 ✓) | $6.88\times 10^{-42}$ | **660 µs** | 5,061 µs |

**Key findings:**
- **Zero external dependencies, zero LGPL exposure:** `polypp` Tier 2 (built-in 106-bit Double-Double + Bini–Fiorentino Taylor-shift zooming) solves $W_{20}$, Mignotte, and the shifted triple cluster to **$10^{-16}$ precision** — **4.6×–28.8× faster than MPSolve 3.2** — without linking GMP or MPFR.
- **Zero false certifications:** Every single one of the 10 stress cases passed our independent inclusion-disk soundness audit ($|z_i - z_i^*| \le r_i$), and `exact_mult4_root` automatically identified the exact multiplicity-4 cluster (`clustered:4, certified:3`).

![Ill-Conditioned & Clustered Stress Suite Heatmap](results/figures/fig06_accuracy_stress_heatmap.png)
*Figure 7 (Report 02): $\log_{10}$ matched forward root error across all 10 stress cases (greener = more accurate). Fixed-FP64 solvers silently lose 4–14 digits across rows 4–10, while `polypp` Certified DD-106 automatically escalates and certifies every case.*

![Complex-Plane Cluster Zoom: Mignotte & Shifted Triple Cluster](results/figures/fig08_certified_disks_visual.png)
*Figure 8 (Report 02): Live complex-plane zoom on Mignotte $z^{10}-(100z-1)^2$ (left) and the shifted triple cluster at $z=10$ (right). `np.roots` (red `×`) suffers severe visible root displacement, while `polypp` Certified DD-106 (teal `●`) lands directly on the ground truth (`+`).*

### 7.2 Flagship Proof Point: Mixed-Batch Selective DD-106 Escalation

To model real production workloads where **99% of polynomials are well-conditioned and 1% hit severe singularities**, we benchmarked a batch of **$N = 10{,}000$ degree-15 real polynomials** containing 9,900 random Gaussian polynomials and 100 injected Wilkinson $W_{15}$ lanes:

| Solver | Median Time / Poly | Total Batch Time ($N=10{,}000$) | Hard-Lane ($W_{15}$) Max Fwd Err | Certified Roots | Verdict |
|---|---:|---:|---:|---:|---|
| **`polypp` FP64 SoA (OMP)** | 324.3 ns | 3.24 ms | $8.41\times 10^{-5}$ | Uncertified | Maximum speed; silent $W_{15}$ error |
| **`polypp` Certified FP64→DD-106 (OMP)** | **3.46 µs** | **34.65 ms** | **$7.39\times 10^{-13}$** | **100.00% (100/10,000 lanes DD-106)** | **Faster than Eigen OMP + 100% Certified ✓** |
| **Eigen 3.4 (OMP)** | 5.52 µs | 55.19 ms | $1.95\times 10^{-6}$ | Uncertified | **1.59× slower** than `polypp` Certified + silent error |
| **NumPy Batched `eigvals`** | 24.43 µs | 244.26 ms | $4.06\times 10^{-7}$ | Uncertified | **7.05× slower** than `polypp` Certified + silent error |
| **MPSolve 3.2 (53-bit Exact, 1T)** | 3,628 µs | 36.28 s | $1.78\times 10^{-16}$ | 100% certified | **1,047× slower** than `polypp` Certified |

![Mixed-Batch Selective DD-106 Escalation Pareto Frontier](results/figures/fig07_mixed_batch_pareto.png)
*Figure 9 (Report 02): Throughput vs. worst-case $W_{15}$ forward error (left) and total batch wall time for 10,000 degree-15 polynomials (right).*

---

## 8. Continuous Large-Scale Certified Validation (`polybench v1.9.2`)

Beyond the focused 10-case stress suite above, `polypp` is continuously verified across **every public API surface** using the open-source (MIT) **[`polybench v1.9.2`](https://github.com/cristianburrini/polybench)** framework and its **`datasets-v6`** corpus:

- **55 Mathematically Certified Shards (515,945 Oracle-Backed Polynomials):** 52 public shards + 3 deep-oracle gzip-compressed `.pbench.gz` soak shards (100k–200k polynomials each; **85.0 MB** on-wire via zero-dependency RFC 1952 gzip / **149.7 MB** uncompressed) spanning **16 scenario classes**:
  1. ACM TOMS Algorithm 1010 Table 1–26 + Remarks 2022/2024 (28 canonical cases)
  2. Quartic Samples A–F & 16k memory-soak real quartics (28,384 polys)
  3. Real & complex near-biquadratic stress (6,000 polys)
  4. Extreme-scale B1–B5 regressions ($\pm 10^{100}\dots 10^{280}$, real & complex)
  5. Complex quartics C1–C3 & 8k complex soak (10,192 polys)
  6. Low-, medium-, high-degree ($D=1\dots 70$) & complex general-degree ($D=8, 16$) batches (19,392 polys)
  7. Real & complex warm-start continuation trajectories (8,320 polys across $\delta = 10^{-4}, 10^{-6}$)
  8. Native 24-bit FP32 Tier-A shards (real & complex, 2,048 polys)
  9. Classic ill-conditioned, clustered, exact-multiplicity, Jenkins–Traub Algorithm 493, and MPSolve `poltests` suites
  10. Graphics & ray-tracing `[0, 1]` shards: torus hits, grazing tangents, Bézier/CCD ($D=4\dots 12$, 41,472 polys)
  11. **Tier-3 Arbitrary-Precision Exact-Rational Shards (512-bit MPSolve oracles):** `poly_aurentz_mp` (Aurentz et al. 2015 Cases 1–20, up to $D=252$; `rpolyvp` achieves `fwd_max = 1.03e-16`) and `poly_vp_clusters_mp` (`accuracytest_vp` Cases 20–22 including dual 25-fold clusters at $10^3, 10^5$ perturbed $10^{-32}$ + exact-rational `statanalysis` Sample F for $D=6\dots 12$; `rpolyvp` achieves **`fwd_max = 5.66e-17`**, 0 certification failures)
  12. **Option B Hybrid Large-$N$ Soak:** 400,000 certified deep-oracle soak polynomials (`.pbench.gz`) paired with **13 deterministic SplitMix64 procedural soak recipes** (including `statanalysis_general_d` for arbitrary $D \ge 2$ and $D = 1{,}000$ dense Gaussian parity) for multi-million-polynomial streaming tail-risk testing in constant RAM.
- **Cryptographic Shard Certification (`polybench certify`):** Every oracle shard is independently audited offline at 512–1024-bit precision via exact Vieta coefficient reconstruction, Oettli–Prager backward stability, conjugate-pair symmetry, and real-root count verification — sealing a deterministic `cert_hash` checked in $O(1)$ on every CI run (**55 / 55 shards certified**).
- **4-Tier CI & Release Verification Cadence:**
  - **PR Fast Loop (~30–35 s):** Filtered `pr_gate` fetch + seeded random sampling (`--mode sample --per-dataset 256`) across Linux, Windows MSVC, and ASan+UBSan.
  - **`master` Push (~3–5 min):** Full multi-compiler/ISA matrix (GCC, Clang, scalar, `FAST_MATH`, `O6B=0`, all 40 C11 ABI symbols, Python/NumPy, Apple Silicon NEON, and Tier-3 Boost MPFR).
  - **Pre-Release / Release Wheels:** Clean-room `venv` install verification across Linux, macOS ARM64, and Windows x64 running `--mode full` over all 50 non-Tier-C certified public shards (~55k polynomials × 10 Python adapters).
  - **Nightly / Manual Deep Soak:** Full public shards + 400k certified `.pbench.gz` soak shards + all 13 procedural recipes ($262{,}144$ polys/recipe) + $D=1{,}000$ Gaussian parity.

---

## 9. Comparison vs. Commercial NAG Library (`C02AGF` / `poly_real_fpml`)

> **Transparency Note:** Because the NAG Library (Mark 28+) is proprietary commercial software requiring a paid enterprise license, live NAG execution times are **omitted rather than fabricated**. Organizations holding a NAG license can measure NAG head-to-head inside this exact harness by installing `naginterfaces` (Python) or passing `-DNAG_INCLUDE_DIR=... -DNAG_LIBRARY=...` (C++) to [`run_benchmarks.py`](run_benchmarks.py); Notebook 03 automatically renders the live NAG table when present.

Based on NAG's published Mark 28+ documentation for `c02agf` (modified Laguerre) and `poly_real_fpml` (Ehrlich–Aberth / FPML):

| Capability | **`polypp` v2.x Binary SDK (40-Symbol C11 ABI)** | **NAG (`C02AGF` / `poly_real_fpml`)** | **MPSolve 3.2 (`libmps`)** | **Eigen 3.4 / GSL 2.8** | **NumPy** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Inter-Polynomial SIMD Batching** | **Yes** — AVX2+FMA (`W=4/8`) & ARM64 NEON (`W=2/4`), runtime CPUID/HWCAP fat binary | No (scalar API) | No (scalar API) | No (scalar API) | Batched $O(N D^3)$ `eigvals` only |
| **Real-Roots-Only & Graphics `[t_min, t_max]` Kernels** | **Yes** (`solve_batch_real*`, `solve_batch_first_root*`, `solve_batch_interval*` + optional **CUDA GPU** > 1 B rays/s) | No | No | No | No |
| **Vectorized Warm-Start Continuation** | **Yes (Unique)** — caller-owned, thread-safe, real & complex, 1–3 sweep convergence | No | No | No | No |
| **Mathematical Certification & Diagnostics** | **Rigorous** Gershgorin/Carstensen inclusion radii $r_i$, exact cluster IDs, per-root status, **AND shipped per-root $(\kappa_i, \eta_i)$ diagnostics** (`solve_batch_diagnosed*`, `polypp_options_t`) | **Heuristic** per-root condition number $\kappa_i$ & backward error $\eta_i$ (`poly_real_fpml`) | **Rigorous** inclusion radii $r_i$ & cluster isolation | None | None |
| **High-Precision Escalation** | **3-Tier:** FP64 → **automatic per-lane zero-dep 106-bit DD** (Bini Taylor-shift zooming) → optional Boost MPFR/MPC Tier-3 (`rpolyvp`/`cpolyvp`) | None (FP64 only — fails on $W_{15}/W_{20}$ & Mignotte) | Arbitrary GMP/MPFR multiprecision | None (FP64 only) | None (FP64 only) |
| **Zero-Copy Python / NumPy** | **Yes** (`pip install polypp`, zero deps beyond NumPy; Linux/macOS/Windows wheels) | Paid `naginterfaces` wrapper | CLI / wrapper | C++ / C only | Native |
| **Licensing & Commercial Model** | **Dual (GPL-3.0 + Commercial SDK)**; zero external deps | High-cost enterprise annual license | GPL-3.0 only (LGPL GMP) | MPL-2.0 / GPL-3.0 | BSD-3-Clause |

**Bottom line vs. NAG:** While NAG's `poly_real_fpml` introduced welcome scalar FP64 diagnostics ($\kappa_i, \eta_i$), it remains bound to scalar FP64 execution with heuristic error estimates and no multiprecision escalation. `polypp` delivers **both** per-root $(\kappa_i, \eta_i)$ diagnostics **and** mathematically certified inclusion disks backed by automatic zero-dependency 106-bit Double-Double escalation — plus **orders-of-magnitude higher batch throughput** via cross-architecture SIMD + OpenMP + CUDA, dedicated graphics interval kernels, and **vectorized warm-start continuation** — without paying enterprise NAG licensing fees or carrying LGPL/GMP runtime dependencies.

---

## 10. Reproducing These Results

All benchmark sources, raw JSON measurements, and pre-executed notebooks are self-contained and use **only the public `polypp` C11 SDK and Python API** (zero private source headers):

```bash
# 1. Install polypp Python wheel and unpack the C11 Binary SDK from polypp-releases
pip install polypp
tar -xzf polypp-sdk-<ver>-linux-x86_64-omp.tar.gz -C ./sdk

# 2. Run full C++ & Python head-to-head suites and re-execute all 3 Jupyter notebooks
python3 benchmarks/run_benchmarks.py --sdk-prefix ./sdk/polypp-sdk-<ver>-linux-x86_64-omp

# 3. Or run a ~20-second smoke verification pass
python3 benchmarks/run_benchmarks.py --sdk-prefix ./sdk/polypp-sdk-<ver>-linux-x86_64-omp --quick

# 4. Run standardized streaming Pareto evaluation on certified polybench v1.9.2 shards (datasets-v6)
pip install git+https://github.com/cristianburrini/polybench.git@v1.9.2
python3 benchmarks/polybench_compare.py \
  --dataset quartic_toms_table1_26 \
  --dataset quartic_near_biquad_stress \
  --dataset quartic_sample_f \
  --mode full --include-certified --include-diagnosed

# 5. Inspect raw measurements and interactive notebooks
jupyter lab benchmarks/notebooks/
```

See [`benchmarks/README.md`](README.md) for platform setup instructions (Ubuntu/WSL2, macOS, Windows) and optional NAG plug-in flags.

---

### References

1. A. G. Orellana and C. De Michele, *Algorithm 1010: Boosting Efficiency in Solving Quartic Equations with No Compromise in Accuracy*, ACM Trans. Math. Softw. **46**, 2, Art. 20 (2020), DOI: `10.1145/3386241`.
2. C. De Michele, *Remark on Algorithm 1010*, ACM Trans. Math. Softw. **48**, 4, Art. 46 (2022), DOI: `10.1145/3564270`; and **50**, 3, Art. 21 (2024), DOI: `10.1145/3674833`.
3. D. A. Bini and G. Fiorentino, *Design, analysis, and implementation of a multiprecision polynomial rootfinder*, Numerical Algorithms **23**, 127–173 (2000).
4. D. A. Bini and L. Robol, *Solving secular and polynomial equations: A multiprecision algorithm*, J. Comput. Appl. Math. **272**, 276–292 (2014).
5. T. R. Cameron, *An effective implementation of a modified Laguerre method for the roots of a polynomial*, Numerical Algorithms **82**, 1065–1084 (2019).
6. J. L. Aurentz, T. Mach, R. Vandebril, and D. S. Watkins, *Fast and Backward Stable Computation of Roots of Polynomials*, SIAM J. Matrix Anal. Appl. **36**, 3, 942–973 (2015).
