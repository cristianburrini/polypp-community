# `polypp` Technical Benchmark Report

### Measuring Throughput, Numerical Accuracy, and Trade-Offs Against Eigen, GSL, MPSolve, Yuksel `cyPolynomial`, NumPy, and NAG

**Version:** 2.4  
**Libraries Tested:** `polypp` zero-OpenMP C11 binary library and Python/NumPy package; Eigen 3.4.0; GNU Scientific Library (GSL) 2.8; MPSolve 3.2.3; Yuksel `cyPolynomial`; NumPy 2.3.5; NAG Library (architectural comparison only; live timings omitted because NAG is proprietary).  
**Test Hardware:** AMD Ryzen 5 5600G (6 cores / 8 logical threads enabled in Linux, AVX2 with fused multiply-add), NVIDIA GeForce RTX 4060 (GPU benchmarks only), Ubuntu Linux, GCC 15.2.0 (`-O3 -march=native`), Python 3.14.4.  
**Interactive Reports:** Raw measurements and runnable Jupyter notebooks are included in [`notebooks/`](notebooks/):
- [01_throughput_and_scaling.ipynb](notebooks/01_throughput_and_scaling.ipynb) — Throughput, domain workloads, vectorization, thread scaling, warm starts, and high-degree scaling
- [02_accuracy_and_certification.ipynb](notebooks/02_accuracy_and_certification.ipynb) — Stress cases, error-bound verification, and mixed-batch escalation
- [03_executive_summary_and_nag_comparison.ipynb](notebooks/03_executive_summary_and_nag_comparison.ipynb) — Summary charts and NAG comparison

---

## 1. Purpose, Scope, and Evaluation Criteria

Many engineering applications—such as ray-surface intersection in computer graphics, camera pose estimation in computer vision, joint-angle solving in robotics, and signal direction finding—need to find the roots of thousands of univariate polynomials:

$$P(x) = c_0 + c_1 x + c_2 x^2 + \dots + c_D x^D = 0$$

where $c_0, \dots, c_D$ are known real or complex coefficients and $D$ is the polynomial degree.

Existing polynomial solvers generally fall into two categories:

1. **Fixed-precision solvers** (such as Eigen, GSL, NumPy, and Yuksel `cyPolynomial`) compute roots using standard 32-bit or 64-bit hardware floating-point arithmetic. They are fast on well-behaved inputs, but they do not verify their output and can silently lose accuracy on clustered or sensitive roots.
2. **Certified variable-precision solvers** (such as MPSolve) dynamically increase arithmetic precision until every root is enclosed in a mathematically guaranteed error bound (an *inclusion disk*). They remain accurate on extremely sensitive polynomials, but they are orders of magnitude slower on large batches.

`polypp` provides **both modes in one library**: a fast fixed-precision batch mode for well-behaved inputs, and an adaptive certified mode that starts in 64-bit floating-point arithmetic and automatically upgrades only the difficult polynomials in a batch to extended internal precision.

### Evaluation Criteria

To compare libraries consistently and avoid mixing unrelated properties, every solver in this report is evaluated on four explicit criteria:

1. **Execution speed:** Median wall-clock time per polynomial, separated strictly by execution model (single-threaded CPU, multithreaded CPU, and GPU) and by start mode (cold start vs. warm start).
2. **Numerical accuracy and error guarantees:** Forward root error against high-precision reference roots, backward residual error, and whether the library reports guaranteed error bounds or fails silently.
3. **Workload support:** Supported coefficient types (real and complex), degree range, bounded real intervals $[t_{\min}, t_{\max}]$, and sequential warm-start solving.
4. **Integration and licensing:** Runtime dependencies, supported languages and platforms, and software license terms.

### Key Concepts Used in This Report

- **Backward error ($\eta$):** Measures how small a relative perturbation to the polynomial's coefficients would make the computed root exact. A small backward error ($\sim 10^{-15}$ in 64-bit math) means the solver did its job well in fixed precision.
- **Forward error ($\varepsilon_{\text{fwd}}$):** The actual relative distance between a computed root and the exact mathematical root. On sensitive (*ill-conditioned*) polynomials, a tiny backward error of $10^{-15}$ can still cause a large forward error of $10^{-3}$ or worse in 64-bit math.
- **Certified inclusion disk:** A radius $r_i$ returned alongside each root $z_i$ with a mathematical guarantee that a true root lies within distance $r_i$ of $z_i$.
- **Cold start vs. warm start:** A cold start solves each polynomial from scratch. A warm start reuses the roots from a previous, slightly different polynomial (common in frame-by-frame simulation or control loops) to converge in fewer iterations.
- **Vectorization (SIMD):** Hardware CPU instructions (such as AVX2 on x86 and NEON on ARM) that apply the same arithmetic operation to multiple polynomials simultaneously on a single CPU core.

### Benchmark Discipline

All C++ libraries (`polypp`, Eigen, GSL, and MPSolve via its in-process C library `libmps`) were compiled with GCC 15.2.0 (`-O3 -march=native`) on the same machine and evaluated on identical seeded inputs. Eigen uses compile-time fixed-size solvers for $D \in \{4, 8, 10, 16\}$ and thread-local buffers under multithreading; GSL pre-allocates workspaces outside timed loops. Every timing measurement warms up the CPU and thread pool, scales inner iterations so each sample lasts at least 2 milliseconds, and reports the median of 7 repetitions.

---

## 2. Fixed-Precision Cold-Start Benchmarks (Well-Conditioned Polynomials)

This section compares fixed-precision solvers solving batches of well-conditioned random polynomials from scratch (cold start). On these inputs, all 64-bit solvers reach similar accuracy ($\eta \le 10^{-13}$, except where Eigen fails to converge at $D \ge 64$), so execution speed is the primary differentiator.

### 2.1 Single-Threaded CPU Throughput (C++, 64-Bit)

Each library runs on exactly **1 CPU thread**. `polypp` uses CPU vector instructions (AVX2 with fused multiply-add) to solve 4 polynomials in parallel inside that single thread, while Eigen and GSL solve polynomials one at a time.

| Degree | `polypp` (1 thread) | GSL 2.8 (1 thread) | Eigen 3.4 (1 thread) | `polypp` vs. GSL | `polypp` vs. Eigen |
|---:|---:|---:|---:|---:|---:|
| **2** | **2.00 ns** | 47.7 ns | 369.1 ns | **23.9×** | **184.7×** |
| **3** | **30.1 ns** | 489.5 ns | 1,240 ns | **16.2×** | **41.2×** |
| **4** | **47.6 ns** | 843.3 ns | 1,393 ns | **17.7×** | **29.3×** |
| **6** | **386.9 ns** | 2,029 ns | 4,290 ns | **5.2×** | **11.1×** |
| **8** | **622.0 ns** | 3,676 ns | 5,971 ns | **5.9×** | **9.6×** |
| **10** | **864.7 ns** | 5,832 ns | 10,640 ns | **6.7×** | **12.3×** |
| **16** | **1.90 µs** | 14.98 µs | 23.33 µs | **7.9×** | **12.3×** |
| **32** | **7.10 µs** | 67.80 µs | 119.90 µs | **9.6×** | **16.9×** |
| **64** | **28.13 µs** | 380.62 µs | 691.88 µs* | **13.5×** | **24.6×** |

*\*At $D = 64$, Eigen's solver failed to converge cleanly on the batch (maximum backward error $0.996$). `polypp` maintained backward error $\le 5.48 \times 10^{-14}$ across all 4,096 polynomials.*

### 2.2 Multithreaded CPU Throughput (C++, 8 Threads)

Here, all three libraries distribute the same batch across **8 CPU threads** from the benchmark harness. Because `libpolypp` is stateless and single-threaded with zero OpenMP runtime dependencies, caller threads partition the shared buffer without copies via the strided C11 interface (`row_stride = N`, aligned to multiples of 8 for bit-exact single-thread equivalence; copy-paste `std::thread` and application-side OpenMP examples are available in [`examples/multithreading/`](https://github.com/cristianburrini/polypp-community/tree/main/examples/multithreading)). Both 64-bit and 32-bit `polypp` batch modes are shown.

| Degree | `polypp` 64-bit (8 threads) | `polypp` 32-bit (8 threads) | GSL 2.8 (8 threads) | Eigen 3.4 (8 threads) | `polypp` 64-bit vs. GSL | `polypp` 64-bit vs. Eigen |
|---:|---:|---:|---:|---:|---:|---:|
| **2** | **0.53 ns** | 0.29 ns | 7.7 ns | 78.9 ns | **14.6×** | **149.3×** |
| **3** | **5.32 ns** | 2.41 ns | 70.3 ns | 265.2 ns | **13.2×** | **49.8×** |
| **4** | **7.26 ns** | 4.11 ns | 128.4 ns | 245.0 ns | **17.7×** | **33.7×** |
| **6** | **67.1 ns** | 43.7 ns | 329.7 ns | 859.7 ns | **4.9×** | **12.8×** |
| **8** | **128.1 ns** | 71.6 ns | 622.7 ns | 1,145 ns | **4.9×** | **8.9×** |
| **10** | **154.8 ns** | 91.2 ns | 1,093 ns | 2,125 ns | **7.1×** | **13.7×** |
| **16** | **343.5 ns** | 188.7 ns | 2,751 ns | 4,729 ns | **8.0×** | **13.8×** |
| **32** | **1.22 µs** | 636.9 ns | 13.34 µs | 26.63 µs | **10.9×** | **21.8×** |
| **64** | **7.95 µs** | 4.57 µs | 73.92 µs | 164.89 µs* | **9.3×** | **20.7×** |

![C++ Throughput and Speedup vs. Degree](results/figures/fig01_cpp_throughput_vs_degree.png)
*Figure 1: Median C++ latency per polynomial across degrees $D = 2 \dots 64$ (left) and speedup ratios over multithreaded Eigen, multithreaded GSL, and single-threaded MPSolve (right).*

**Where the speedup comes from (vectorization vs. threads):** Inside `polypp`, turning on AVX2 + fused multiply-add vectorization accounts for a **3.0×–3.4×** single-thread speedup over scalar execution (`44.2 ns` vs. `146.2 ns` at $D=4$; `7.18 µs` vs. `24.43 µs` at $D=32$). Scaling from 1 to 8 threads adds another **5.4×–6.3×** on this 6-core CPU. Runtime CPU detection selects the fastest supported instruction set automatically at startup.

![Vectorization and Thread Scaling](results/figures/fig04_isa_and_omp_scaling.png)
*Figure 2: Single-thread vectorization speedup across CPU instruction sets (left) and multithreaded scaling from 1 to 8 threads (right).*

### 2.3 Application-Specific Fixed-Precision Workloads (8 Threads, 64-Bit)

To verify performance on realistic batch sizes and coefficient types (real-roots-only and complex-coefficient batches), we measured five representative workloads:

| Application Workload | Degree | Batch Size | `polypp` (8 threads) | GSL 2.8 (8 threads) | Eigen 3.4 (8 threads) | `polypp` vs. Eigen |
| :--- |---:|---:|---:|---:|---:|---:|
| Ray–torus intersection (real roots only) | 4 | 65,536 | **7.02 ns** | 130.9 ns | 247.3 ns | **35.2×** |
| Camera 5-point pose estimation (real roots only) | 10 | 32,768 | **160.0 ns** | 1,119 ns | 2,091 ns | **13.1×** |
| 6-joint robot arm kinematics (real roots only) | 16 | 16,384 | **360.9 ns** | 2,844 ns | 4,766 ns | **13.2×** |
| Radio array direction finding (complex coefficients) | 16 | 8,192 | **363.3 ns** | Not supported | 7,945 ns | **21.9×** |
| Radio array direction finding (complex coefficients) | 32 | 8,192 | **1.28 µs** | Not supported | 42.07 µs | **32.8×** |

*(In 32-bit complex mode, `polypp` reaches 198.6 ns/poly at $D=16$ and 709.7 ns/poly at $D=32$.)*

![Application Workload Throughput](results/figures/fig03_domain_workloads.png)
*Figure 3: Measured multithreaded throughput (millions of polynomials per second, log scale) across representative real and complex workloads.*

### 2.4 High-Degree Single-Polynomial Scaling ($D = 32 \dots 512$, Single-Threaded)

Eigen, GSL, and NumPy solve polynomials by computing eigenvalues of a $D \times D$ companion matrix, which scales as $O(D^3)$ in arithmetic operations. `polypp` and MPSolve use iterative root-finding methods that scale as $O(D^2)$. The table below compares **single-threaded** execution on individual high-degree random polynomials:

| Degree | `polypp` (64-bit) | GSL 2.8 (64-bit) | Eigen 3.4 (64-bit) | MPSolve 3.2 (certified) | `polypp` vs. GSL | `polypp` vs. Eigen |
|---:|---:|---:|---:|---:|---:|---:|
| **32** | **0.028 ms** | 0.067 ms | 0.118 ms | 4.38 ms | **2.4×** | **4.2×** |
| **64** | **0.094 ms** | 0.357 ms | 0.700 ms | 5.75 ms | **3.8×** | **7.5×** |
| **128** | **0.345 ms** | 2.115 ms | 13.59 ms | 10.07 ms | **6.1×** | **39.4×** |
| **256** | **1.385 ms** | 19.11 ms | 165.68 ms* | 22.74 ms | **13.8×** | **119.6×** |
| **512** | **5.754 ms** | 276.57 ms | 1,792.02 ms* | 73.49 ms | **48.1×** | **311.4×** |

*\*Eigen failed to converge cleanly at $D = 256$ ($\eta = 0.50$) and $D = 512$ ($\eta = 0.96$). `polypp` maintained $\eta \le 4.3 \times 10^{-13}$ through $D = 512$, and solves dense random polynomials at $D = 1{,}000$ in **2.67 ms** ($\eta \le 7.2 \times 10^{-13}$).*

### 2.5 Python / NumPy Cold-Start Throughput (8 Threads)

In Python, `polypp` passes contiguous NumPy arrays directly to the compiled C library without copying and distributes slices across CPU cores automatically via `num_threads` using Python's standard-library thread pool over GIL-releasing strided C calls (with zero OpenMP dependency). We compare against both a standard `np.roots` loop and batched `np.linalg.eigvals` on companion matrices (the fastest pure-NumPy batch approach).

| Degree | `polypp` batch 64-bit | `polypp` batch 32-bit | `polypp.solve_poly` (drop-in) | NumPy batched `eigvals` | `np.roots` loop | Batch 64-bit vs. `eigvals` |
|---:|---:|---:|---:|---:|---:|---:|
| **2** | **0.84 ns** | 0.42 ns | 45.0 ns | 470 ns | 27.1 µs | **558×** |
| **3** | **5.52 ns** | 2.70 ns | 20.2 ns | 1.27 µs | 28.0 µs | **230×** |
| **4** | **7.78 ns** | 4.73 ns | 25.7 ns | 2.09 µs | 28.8 µs | **268×** |
| **6** | **68.7 ns** | 44.0 ns | 92.3 ns | 4.33 µs | 32.0 µs | **63×** |
| **8** | **112.3 ns** | 67.0 ns | 145.0 ns | 7.48 µs | 36.0 µs | **67×** |
| **10** | **160.4 ns** | 94.6 ns | 211.0 ns | 11.29 µs | 39.6 µs | **70×** |
| **16** | **355.2 ns** | 194.4 ns | 436.5 ns | 27.78 µs | 59.9 µs | **78×** |
| **32** | **2.23 µs** | 1.07 µs | 2.29 µs | 113.55 µs | 147.8 µs | **51×** |
| **64** | **14.91 µs** | 7.52 µs | 14.64 µs | 511.35 µs | 552.2 µs | **34×** |

![Python / NumPy Latency and Speedup](results/figures/fig02_python_vs_numpy.png)
*Figure 4: Python median latency per polynomial (left) and speedup over `np.roots` and batched `np.linalg.eigvals` (right).*

---

## 3. Warm-Start Continuation (Sequential Time-Stepping)

In time-stepping simulations, robotics control loops, and video tracking, the polynomial coefficients at step $t + \Delta t$ differ only slightly from step $t$. Passing the previous step's roots as starting hints lets `polypp` skip cold initialization and converge in fewer iterations.

To test this reproducibly, each coefficient $c_k^{(t)}$ is perturbed multiplicatively by independent standard-normal noise with standard deviation $\delta$:

$$c_k^{(t+\Delta t)} = c_k^{(t)} \cdot \bigl(1 + \delta \, \epsilon_k\bigr), \qquad \epsilon_k \sim \mathcal{N}(0, 1)$$

where $c_k^{(t)}$ is the $k$-th coefficient at step $t$, $\epsilon_k$ is drawn independently from a zero-mean, unit-variance Gaussian distribution, and $\delta$ sets the typical relative change per step. To map these numbers to your own application, compute the relative coefficient change between consecutive steps:

$$\delta_{\text{app}} \approx \max_{k} \frac{\bigl|c_k^{(t+\Delta t)} - c_k^{(t)}\bigr|}{|c_k^{(t)}|}$$

For example, $\delta = 10^{-6}$ represents a ~0.0001% step change (fine physics sub-steps or kilohertz control loops), $\delta = 10^{-4}$ represents a ~0.01% step change (60–120 Hz tracking or kinematics), and $\delta = 10^{-2}$ represents a ~1% coarse step change.

None of the other tested libraries (Eigen, GSL, NumPy, MPSolve, or NAG) expose a batch warm-start interface, so the table below compares **`polypp` warm start vs. `polypp` cold start** on identical 64-bit batches (measured on 8 threads; single-threaded warm-vs.-cold speedup ratios match within 3% because each thread converges independently without extra synchronization).

| Degree | Cold Start (8 threads) | Warm Start ($\delta = 10^{-6}$) | Warm Start ($\delta = 10^{-4}$) | Warm Start ($\delta = 10^{-2}$) | Warm Hit Rate ($\delta = 10^{-6}$ / $10^{-2}$) |
|---:|---:|---:|---:|---:|---:|
| **4** | **7.42 ns** | 23.0 ns *(0.32×)* | 33.1 ns *(0.22×)* | 36.7 ns *(0.20×)* | 100.0% / 99.8% |
| **10** | 159.1 ns | **81.8 ns (1.95×)** | **123.5 ns (1.29×)** | **132.2 ns (1.20×)** | 100.0% / 99.8% |
| **16** | 355.4 ns | **163.4 ns (2.18×)** | **248.9 ns (1.43×)** | **263.6 ns (1.35×)** | 100.0% / 99.7% |
| **32** | 1,243 ns | **525.2 ns (2.37×)** | **802.6 ns (1.55×)** | **848.8 ns (1.46×)** | 100.0% / 99.7% |

**Practical takeaway:** Use cold start for $D \le 4$ (closed-form degree-4 solving is already faster than iterative refinement). For $D \ge 6$ with small step-to-step changes, warm start reduces solve time by **1.2×–2.37×** on top of cold vectorized execution, for both real and complex polynomial batches.

![Warm-Start Continuation and High-Degree Scaling](results/figures/fig05_warm_start_and_high_degree.png)
*Figure 5: Warm-start speedup over cold start across perturbation sizes (left) and single-threaded $O(D^2)$ vs. $O(D^3)$ scaling for high degrees (right).*

---

## 4. Certified & Adaptive-Precision Use Cases (Ill-Conditioned Polynomials)

Fixed 64-bit arithmetic is fundamentally limited when roots are tightly clustered or highly sensitive to rounding error. This section separates two distinct questions:
1. **When does fixed precision break down?**
2. **Among certified / extended-precision solvers (`polypp` certified mode vs. MPSolve), how do speed and precision ceilings compare?**

### 4.1 Fixed-Precision Failure on Ill-Conditioned Polynomials

On the classic difficult test cases below, **every fixed 64-bit solver** (`polypp` fast mode, Eigen, GSL, and NumPy) loses between 4 and 14 digits of accuracy without returning any error warning. Forward error is measured against exact 256-bit reference roots of the identical 64-bit input polynomial.

| Stress Polynomial | NumPy `roots` | Eigen 3.4 | GSL 2.8 | `polypp` Fast 64-bit |
|---|---:|---:|---:|---:|
| Wilkinson $W_{15}$ ($\prod_{k=1}^{15}(x-k)$) | $4.06 \times 10^{-7}$ | $1.95 \times 10^{-6}$ | $5.71 \times 10^{-6}$ | $8.40 \times 10^{-5}$ |
| Wilkinson $W_{20}$ (condition number $\sim 10^{14}$) | $6.70 \times 10^{-3}$ | $1.49 \times 10^{-2}$ | $1.85 \times 10^{-3}$ | $1.01 \times 10^{-1}$ |
| Mignotte $z^{10} - (100z - 1)^2$ (root gap $\approx 2 \times 10^{-10}$) | $5.67 \times 10^{-10}$ | $1.71 \times 10^{-10}$ | $9.98 \times 10^{-11}$ | $1.40 \times 10^{-9}$ |
| Shifted triple cluster $((z-10)^3 - 10^{-12})(z+2)(z-1)$ | $7.39 \times 10^{-7}$ | $3.26 \times 10^{-6}$ | $4.33 \times 10^{-7}$ | $1.75 \times 10^{-5}$ |
| Exact multiplicity-4 root $(z-2)^4 (z+3) (z^2+1)$ | $9.25 \times 10^{-5}$ | $1.85 \times 10^{-4}$ | $1.50 \times 10^{-4}$ | $4.08 \times 10^{-4}$ |

*Note:* On well-conditioned degree-4 stress cases (near-biquadratic quartics, a canonical ACM TOMS Algorithm 1010 quartic benchmark, and roots spanning $10^{-3}$ to $10^6$), all four fixed-precision solvers stay near $10^{-16}$ forward error, with `polypp` fast mode achieving $6.9 \times 10^{-18}$ to $1.4 \times 10^{-16}$.

![Accuracy Stress Suite Heatmap](results/figures/fig06_accuracy_stress_heatmap.png)
*Figure 6: $\log_{10}$ forward root error across all 10 stress polynomials. Fixed 64-bit solvers lose accuracy on rows 4–10, while certified solvers recover full precision.*

### 4.2 Speed Comparison of Certified Solvers (`polypp` Certified vs. MPSolve)

When certified accuracy is required, **both `polypp` certified mode and MPSolve return mathematically valid inclusion disks** (zero false certifications across all 10 test cases) and reach full 64-bit accuracy (~13–16 decimal digits) on every isolated root. Because both solvers meet the accuracy target, the meaningful comparison is **solve time** and **precision ceiling**:

| Stress Polynomial | `polypp` Certified Time (1 thread) | MPSolve 3.2 Time (1 thread) | Speedup (`polypp` vs. MPSolve) | `polypp` Certified Fwd Err | Notes on Precision Ceiling |
|---|---:|---:|---:|---:|---|
| Near-biquadratic quartic ($D=4$) | **1.1 µs** | 1,874 µs | **1,630×** | $1.37 \times 10^{-16}$ | Certified in 64-bit; no escalation needed |
| Wilkinson $W_{10}$ | **417 µs** | 4,593 µs | **11.0×** | $7.70 \times 10^{-13}$ | Escalated to extended internal precision |
| Wilkinson $W_{15}$ | **952 µs** | 7,263 µs | **7.6×** | $7.40 \times 10^{-13}$ | Escalated to extended internal precision |
| Wilkinson $W_{20}$ | **1,775 µs** | 8,205 µs | **4.6×** | $2.22 \times 10^{-16}$ | Escalated to extended internal precision |
| Mignotte $z^{10} - (100z - 1)^2$ | **483 µs** | 5,251 µs | **10.9×** | $1.98 \times 10^{-16}$ | Escalated to extended internal precision |
| Shifted triple cluster ($D=5$) | **134 µs** | 3,855 µs | **28.8×** | $1.11 \times 10^{-16}$ | Escalated to extended internal precision |
| Harmonic roots $\{1/k : k=1\dots 12\}$ | **660 µs** | 5,061 µs | **7.7×** | $1.37 \times 10^{-13}$ | Escalated to extended internal precision |
| Exact multiplicity-4 root ($D=7$) | **2,231 µs** | 8,638 µs | **3.9×** | $2.27 \times 10^{-16}$ | Reports cluster of multiplicity 4 (radius $2.4 \times 10^{-7}$); MPSolve isolates to arbitrary precision |

**Precision ceiling trade-off:** `polypp`'s C and Python binary library caps automatic escalation at **extended internal precision** so it requires no external arbitrary-precision libraries (such as GNU Multiple Precision, GMP, or MPFR). This is sufficient to certify roots to full 64-bit precision whenever the condition number is below $\sim 10^{16}$. If a workload needs **arbitrary precision beyond built-in extended precision** (for example, 50+ output digits or extreme 25-fold clusters with exact rational coefficients), MPSolve—or `polypp`'s separate arbitrary-precision C++ interface—is required.

![Certified Inclusion Disks on Clustered Roots](results/figures/fig08_certified_disks_visual.png)
*Figure 7: Complex-plane zoom on Mignotte $z^{10} - (100z - 1)^2$ (left) and the shifted triple cluster at $z = 10$ (right), comparing `np.roots` (red crosses), `polypp` certified mode (teal dots), and exact reference roots (`+`).*

### 4.3 Mixed Production Batches (99% Ordinary + 1% Ill-Conditioned)

In real applications, most polynomials in a batch are well-conditioned and only a small fraction hit near-singular configurations. To test this regime, we solved **10,000 degree-15 real polynomials** containing 9,900 random polynomials and 100 Wilkinson $W_{15}$ polynomials:

| Solver | Total Batch Time ($N = 10{,}000$) | Time / Poly | Worst Error on $W_{15}$ Subset | Certified Error Bounds |
|---|---:|---:|---:|---|
| `polypp` Fast 64-bit (8 threads) | **3.24 ms** | 324 ns | $8.41 \times 10^{-5}$ | No |
| **`polypp` Certified (8 threads)** | **34.65 ms** | **3.46 µs** | **$7.39 \times 10^{-13}$** | **Yes (100% certified; 100/10,000 escalated)** |
| Eigen 3.4 (8 threads) | 55.19 ms | 5.52 µs | $1.95 \times 10^{-6}$ | No |
| NumPy batched `eigvals` | 244.26 ms | 24.43 µs | $4.06 \times 10^{-7}$ | No |
| MPSolve 3.2 (1 thread, 53-bit exact) | 36,280 ms | 3,628 µs | $1.78 \times 10^{-16}$ | Yes (100% certified) |

Because `polypp` certified mode escalates only the 100 sensitive polynomials to extended internal precision while solving the other 9,900 in fast 64-bit mode, it finishes **1.59× faster than uncertified multithreaded Eigen** and **1,047× faster than MPSolve** while certifying every root in the batch.

![Mixed-Batch Selective Escalation](results/figures/fig07_mixed_batch_pareto.png)
*Figure 8: Throughput vs. worst-case error on the 1% hard subset (left) and total batch time for 10,000 degree-15 polynomials (right).*

---

## 5. Bounded Real-Interval Solving & GPU Acceleration (Graphics & Geometry)

Ray-tracing curved surfaces (such as degree-4 tori and degree-6 algebraic surfaces) and continuous collision detection are a distinct use case: instead of finding all complex roots, the solver only needs the **smallest real root inside a finite interval $[t_{\min}, t_{\max}]$** (or to quickly report that no root exists in that interval).

We evaluated `polypp`'s dedicated interval-bounded APIs against Cem Yuksel's `cyPolynomial.h` across five 1280×720 ray-tracing scenes (311k to 1.78M rays per frame). Every scene pre-packs input buffers in each solver's native memory layout outside the timed region.

### 5.1 Same-CPU Comparison: `polypp` 64-Bit vs. Yuksel 32-Bit (8 Threads)

| Scene Preset (1280×720) | Degree | Rays / Frame | Yuksel CPU 32-bit | `polypp` CPU 64-bit | Speedup (64-bit vs. 32-bit) | Yuksel Visual Errors (Holes / Banding) | `polypp` 64-bit Errors |
| :--- |---:|---:|---:|---:|---:|---:|---:|
| 16 Reflective Tori | 4 | 1,194,226 | 13.00 ms | **7.37 ms** | **1.76×** | 0 / 0 | **0 / 0** |
| Grazing Rim Silhouette | 4 | 1,781,374 | 21.61 ms | **9.90 ms** | **2.18×** | 3 / 0 | **0 / 0** |
| Large-World Computer-Aided Design (CAD) Zoom ($d = 22$) | 4 | 311,704 | 12.56 ms | **2.59 ms** | **4.84×** | 25,594 / 131,014 | **0 / 0** |
| Smooth Sextic Star | 6 | 1,549,776 | 59.53 ms | **34.17 ms** | **1.74×** | 0 / 0 | **0 / 0** |
| Taubin Sextic Heart (triple root) | 6 | 1,557,123 | 60.31 ms | **57.58 ms** | **1.05×** | 52 / 11,894 | **0 / 0** |

On the same 8-thread CPU, `polypp` running in **full 64-bit precision** is **1.05×–4.84× faster** than Yuksel's 32-bit solver while eliminating all surface holes and depth-banding artifacts caused by 32-bit rounding on distant geometry and grazing tangents.

### 5.2 GPU Acceleration: `polypp` CUDA 32-Bit (RTX 4060) vs. 8-Thread CPU

For GPU-resident rendering pipelines, `polypp` provides an optional NVIDIA CUDA library (`libpolypp_cuda`). Both **GPU kernel-only time** (relevant when rays already live in GPU memory) and **end-to-end time** (including PCIe host-to-device and device-to-host copies) are reported below:

| Scene Preset (1280×720) | Degree | Rays / Frame | Yuksel CPU 32-bit (8 threads) | `polypp` CUDA 32-bit (Kernel Only) | `polypp` CUDA 32-bit (End-to-End w/ PCIe) | Kernel Throughput |
| :--- |---:|---:|---:|---:|---:|---:|
| 16 Reflective Tori | 4 | 1,194,226 | 12.78 ms | **1.06 ms** (**12.1×**) | 8.06 ms | **1.13 B rays/s** |
| Grazing Rim Silhouette | 4 | 1,781,368 | 25.52 ms | **1.80 ms** (**14.2×**) | 11.62 ms | **991 M rays/s** |
| Large-World CAD Zoom ($d = 22$) | 4 | 311,704 | 22.33 ms | **2.01 ms** (**11.1×**) | 4.21 ms | **155 M rays/s** |
| Smooth Sextic Star | 6 | 1,550,682 | 59.47 ms | **1.47 ms** (**40.6×**) | 12.40 ms | **1.06 B rays/s** |
| Taubin Sextic Heart | 6 | 1,572,590 | 63.90 ms | **2.47 ms** (**25.8×**) | 14.18 ms | **636 M rays/s** |

*Important caveat:* When rays start in CPU memory and results must return to CPU memory every frame, PCIe transfer time dominates (`8.06 ms` end-to-end vs. `1.06 ms` kernel-only on Preset 1). GPU acceleration delivers its full speedup in GPU-resident pipelines or on heavier degrees ($D \ge 6$).

---

## 6. Overall Comparison Across the Four Criteria & Honest Trade-Offs

### 6.1 Side-by-Side Comparison Matrix

Every library below is evaluated against the exact four criteria defined in Section 1. Because the commercial NAG Library requires a paid enterprise license, live NAG timings are omitted; NAG capabilities reflect published Mark 28+ documentation for `c02agf` and `poly_real_fpml`.

| Criterion | `polypp` (C11 / CUDA / Python) | Eigen 3.4 / GSL 2.8 | NumPy | MPSolve 3.2 | Yuksel `cyPolynomial` | NAG Library |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Execution speed** | Vectorized CPU batches (AVX2, NEON), multithreaded, optional CUDA GPU (`D <= 16` real intervals), $O(D^2)$ high-degree | Single-polynomial CPU (caller can wrap threads), $O(D^3)$ companion matrix | Batched $O(D^3)$ `eigvals` or Python loop `np.roots` | Single-polynomial arbitrary precision; orders of magnitude slower on batches | Fast single-polynomial CPU for bounded real intervals | Single-polynomial CPU |
| **2. Accuracy & error guarantees** | Fast fixed precision (32/64-bit) **plus** certified mode with guaranteed error disks, cluster multiplicities, per-root condition number $\kappa_i$ & backward error $\eta_i$ (with extended internal precision) | Fixed 64-bit only; no error bounds; silent failure on clusters / $D \ge 64$ (Eigen) | Fixed 64-bit only; no error bounds; silent failure on clusters | Guaranteed error disks with **unlimited** arbitrary precision | Fixed 32/64-bit only; no error bounds | Fixed 64-bit with heuristic per-root $\kappa_i$ and $\eta_i$; no multiprecision escalation |
| **3. Workload support** | Real & complex coefficients, real-only, bounded `[t_min, t_max]` intervals, real & complex warm-start continuation; monomial basis | Real & complex (Eigen); real-only (GSL); cold start only; monomial basis | Real & complex; cold start only; monomial & orthogonal bases (`np.polynomial`) | Real & complex (including exact rational inputs); cold start only | Real coefficients on bounded intervals only; cold start only | Real & complex; cold start only; monomial basis |
| **4. Integration & licensing** | Unified C11 shared library + zero-copy Python/NumPy wheels (Linux, macOS, Windows); zero OpenMP or third-party runtime dependencies (standard OS/C runtime only; optional CUDA library); Dual license (free non-commercial / commercial SDK) | C++ header-only (Eigen, MPL-2.0) or C library (GSL, GPL-3.0) | Native Python (BSD-3-Clause) | C library requiring GMP/MPFR (GPL-3.0 / LGPL) | Single C++ header (MIT) | Paid enterprise license; C/Fortran/Python wrappers |

![Throughput vs. Hard-Case Accuracy](results/figures/fig09_pareto_frontier.png)
*Figure 9: Throughput at $D = 15\text{–}16$ vs. mean accurate decimal digits on hard stress cases ($W_{15}$, Mignotte, shifted triple cluster).*

### 6.2 Summary of `polypp` Strengths and Limitations

**Where `polypp` is strongest:**
- **Large batches of low-to-medium degree polynomials ($D = 2 \dots 64$):** Vectorized CPU execution and multithreading outperform Eigen, GSL, and NumPy by 5× to >100×.
- **Mixed batches needing reliability without MPSolve latency:** Selective per-polynomial escalation to extended internal precision certifies 100% of roots while staying faster than uncertified multithreaded Eigen on 99%/1% mixed batches.
- **Sequential frame-by-frame or control-loop solving ($D \ge 6$):** Caller-owned warm-start continuation adds a further 1.2×–2.37× speedup when coefficients change slowly between steps.
- **Real-time bounded-interval ray-tracing ($D = 4, 6$):** Beats 32-bit Yuksel on the same CPU while running in full 64-bit precision with zero geometry holes, and scales past 1 billion rays/s on CUDA GPUs.

**Current limitations (when another library may be a better fit):**
- **Arbitrary precision in C or Python:** The prebuilt C11 and Python binary library uses fixed-width extended internal precision rather than arbitrary-precision arithmetic. For arbitrary precision (e.g., 50+ decimal digits, exact rational coefficients with high-multiplicity clusters), use **MPSolve** (or a dedicated arbitrary-precision C++ build).
- **Non-monomial input bases:** `polypp` currently accepts coefficients only in the monomial basis ($c_0 + c_1 x + \dots + c_D x^D$). If your coefficients start in Chebyshev or Bézier form at high degree, converting to monomial form can lose precision; `numpy.polynomial` or a native-basis solver is safer until direct basis APIs are added.
- **General-purpose GPU workloads:** The current CUDA library targets real-interval graphics workloads ($D \le 16$). Complex-coefficient and certified GPU batch solvers are not yet available, nor are Metal or SYCL backends.
- **Permissive open-source licensing for commercial products:** `polypp` uses a commercial SDK license for commercial deployment (with free non-commercial use and evaluation). Projects strictly requiring MIT/BSD/MPL licensing should evaluate Eigen, NumPy, or Yuksel `cyPolynomial`.

---

## 7. Large-Scale Verification and Reproducing These Results

Beyond the 10-case stress suite shown in Section 4, `polypp` is continuously verified against the open-source [`polybench v1.12.0`](https://github.com/cristianburrini/polybench) public benchmark corpus (**47 certified shards**, **110,657 polynomials** across classic literature benchmarks, degree sweeps, warm-start trajectories, 32-bit inputs, ray-tracing intervals, robotics SLAM/IK, and DSP Root-MUSIC workloads) combined with `polypp`'s private adversarial certification and 400,000-polynomial soak holdout suite (**26 additional shards**, **411,586 polynomials**). Every reference root set is computed to 256 or 512 bits of precision and independently verified offline against exact polynomial reconstruction before release.

All benchmark sources, raw JSON results, and notebooks in this repository are self-contained and reproducible on your own hardware:

```bash
# 1. Install the polypp Python package and unpack the unified zero-OpenMP C11 binary SDK
pip install polypp
tar -xzf polypp-sdk-<ver>-linux-x86_64.tar.gz -C ./sdk

# 2. Run the full C++ and Python benchmark suite and regenerate all notebooks and figures
python3 benchmarks/run_benchmarks.py --sdk-prefix ./sdk/polypp-sdk-<ver>-linux-x86_64

# 3. Or run a ~20-second quick verification pass
python3 benchmarks/run_benchmarks.py --sdk-prefix ./sdk/polypp-sdk-<ver>-linux-x86_64 --quick

# 4. Run standardized polybench v1.12.0 evaluation on certified public reference datasets
pip install git+https://github.com/cristianburrini/polybench.git@v1.12.0
python3 benchmarks/polybench_compare.py \
  --dataset quartic_toms_table1_26 \
  --dataset quartic_sample_f \
  --dataset poly_wilkinson_mignotte_ortho \
  --mode full --include-certified --include-diagnosed
```

See [`benchmarks/README.md`](README.md) for platform setup instructions and optional NAG library plug-in flags.

---

### References

1. A. G. Orellana and C. De Michele, *Algorithm 1010: Boosting Efficiency in Solving Quartic Equations with No Compromise in Accuracy*, ACM Trans. Math. Softw. **46**, 2, Art. 20 (2020), DOI: `10.1145/3386241`.
2. C. De Michele, *Remark on Algorithm 1010*, ACM Trans. Math. Softw. **48**, 4, Art. 46 (2022), DOI: `10.1145/3564270`; and **50**, 3, Art. 21 (2024), DOI: `10.1145/3674833`.
3. D. A. Bini and G. Fiorentino, *Design, analysis, and implementation of a multiprecision polynomial rootfinder*, Numerical Algorithms **23**, 127–173 (2000).
4. D. A. Bini and L. Robol, *Solving secular and polynomial equations: A multiprecision algorithm*, J. Comput. Appl. Math. **272**, 276–292 (2014).
5. T. R. Cameron, *An effective implementation of a modified Laguerre method for the roots of a polynomial*, Numerical Algorithms **82**, 1065–1084 (2019).
6. J. L. Aurentz, T. Mach, R. Vandebril, and D. S. Watkins, *Fast and Backward Stable Computation of Roots of Polynomials*, SIAM J. Matrix Anal. Appl. **36**, 3, 942–973 (2015).
