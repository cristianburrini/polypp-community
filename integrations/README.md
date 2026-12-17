# Language Integrations for `polypp`

This directory contains community-maintained language bindings and runnable examples built over the prebuilt `polypp` C11 Binary Software Development Kit (SDK) from [`polypp-releases`](https://github.com/cristianburrini/polypp-releases/releases).

## Available Bindings

| Language | Directory | Binding Mechanism | Native Batch Layout |
| :--- | :--- | :--- | :--- |
| **Rust** | [`rust/`](rust/README.md) | Raw Foreign Function Interface (FFI) crate (`polypp-sys`) plus safe wrapper crate (`polypp`) | Flat 1D contiguous batch array (`(D + 1) * N`) |
| **MATLAB and GNU Octave** | [`matlab/`](matlab/README.md) | C11 MATLAB Executable (MEX) gateway (`polypp_mex.c`) plus `+polypp` package | Column-major `N x (D + 1)` matrix (zero copy for real inputs) |
| **Julia** | [`julia/`](julia/README.md) | Dynamic `ccall` package (`Polypp.jl`, zero external dependencies) | Column-major `Matrix` of size `(N, D + 1)` (zero copy for real inputs) |
| **C# and .NET** | [`csharp/`](csharp/README.md) | P/Invoke library (`Polypp`) with custom `NativeLibrary` resolver | Flat 1D contiguous batch array (`(D + 1) * N`) |

---

## Common Conventions

Every binding in this directory follows the shared conventions below so individual language guides state only language-specific details.

### 1. Coefficient Ordering

Batch solver functions expect **ascending** polynomial degree order:

$$
P(x) = c_0 + c_1 x + c_2 x^2 + \dots + c_D x^D = 0
$$

where $c_0$ is the constant term, $c_D$ is the leading coefficient, and $D \ge 1$ is the polynomial degree.

- All batch functions accept ascending coefficients ($c_0$ first, $c_D$ last).
- Single-polynomial convenience helpers in MATLAB (`polypp.solve_poly`) and Julia (`Polypp.solve_poly`) default to descending order ($c_D$ first) to match native conventions, and accept an explicit ascending option.

### 2. Batch Array Memory Layout

For a batch of $N$ polynomials of degree $D$, the C11 library groups matching coefficients from all $N$ polynomials together in contiguous memory. This contiguous batch array layout allows CPU vector registers to process multiple polynomials in parallel without rearranging memory.

- Coefficient $c_k$ of batch element $i$ (0-based) resides at index $k \cdot N + i$ in a flat buffer of length $(D + 1) \cdot N$.
- Output root arrays (`re`, `im`, `real_roots`, `radii`, `cond`, `berr`, `cluster_ids`, `root_status`) use the same layout with length $D \cdot N$: root $k$ of batch element $i$ resides at index $k \cdot N + i$.
- In column-major languages (MATLAB, GNU Octave, and Julia), an $N \times (D + 1)$ matrix places column $k$ at linear offset $k \cdot N$ automatically. Real-valued batches pass directly into the C11 library without transposing or copying.
- Output buffers must never overlap input coefficient buffers or each other.

### 3. Library Discovery and Installation

1. Download and unpack the prebuilt C11 Binary SDK archive for your operating system and CPU architecture from [`polypp-releases`](https://github.com/cristianburrini/polypp-releases/releases).
2. Set `POLYPP_SDK_DIR` to the unpacked archive directory:
   ```bash
   export POLYPP_SDK_DIR=/path/to/polypp-sdk-<version>-<platform>
   ```
3. On Linux, add both `lib` and `lib64` to `LD_LIBRARY_PATH` when running dynamically linked executables:
   ```bash
   export LD_LIBRARY_PATH="$POLYPP_SDK_DIR/lib:$POLYPP_SDK_DIR/lib64:${LD_LIBRARY_PATH:-}"
   ```
   On macOS, set `DYLD_LIBRARY_PATH="$POLYPP_SDK_DIR/lib"`. On Windows, add `%POLYPP_SDK_DIR%\bin` to `PATH`.

### 4. Stateless Thread Safety and Multi-Core Scaling

The prebuilt `libpolypp` library is stateless, single-threaded, and free of OpenMP runtime dependencies. It spawns no internal worker threads, so it integrates cleanly inside thread pools, interactive runtimes, and native services.

Each language binding demonstrates multi-threaded batch execution using that language's native threading primitives (`std::thread::scope` in Rust, POSIX or Windows threads in the MEX gateway, `Threads.@threads` in Julia, and `Parallel.For` in C#) over the strided C11 interface.

### 5. Supported API Families

Every binding wraps all seven groups of the public C11 library (`polypp_capi.h`):

1. Version, runtime hardware capabilities, and CPU instruction set queries or overrides.
2. General arbitrary-degree complex-root batch solvers (real and complex coefficients, single and double precision).
3. Real-roots-only batch solvers (single and double precision).
4. Warm-start continuation solvers (auto-fallback and strict no-fallback modes, real and complex double precision).
5. Certified adaptive-precision solvers with verified inclusion radii, cluster grouping, and selective escalation to extended internal precision.
6. Diagnosed batch solvers with formal status codes, condition numbers, backward errors, and explicit handling of leading zeros, trailing zeros, all-zero polynomials, and non-finite inputs.
7. Bounded-interval and nearest-root real solvers over caller-defined intervals $[t_{\min}, t_{\max}]$ (defaulting to $[0, 1]$).

---

## Licensing

All binding wrappers, build scripts, examples, and tests in this directory are open source under the [MIT License](../LICENSE).

The prebuilt `polypp` binary library downloaded from [`polypp-releases`](https://github.com/cristianburrini/polypp-releases) remains governed by the `polypp` End-User License Agreement and commercial license terms.

---

## Detailed Notes

### Linux `lib/` and `lib64/` Directory Layout

Linux release archives built on Red Hat Enterprise Linux (RHEL) or AlmaLinux may place `libpolypp.so` inside `lib64/` rather than `lib/`. All four bindings check both `lib/` and `lib64/` under `POLYPP_SDK_DIR` and `CMAKE_PREFIX_PATH`, as well as `bin/` on Windows.

### Deterministic Multi-Threaded Slice Alignment

All multi-threaded helpers in these bindings partition batch size $N$ into disjoint column ranges whose starting offsets are multiples of `8`. Aligning slices to multiples of `8` preserves identical vector grouping across single-precision and double-precision kernels, producing bit-for-bit identical floating-point results between 1 thread and multiple threads.

### Binary Interface Struct Versioning

Diagnosed and bounded-interval C11 functions accept versioned option and diagnostics structures (`polypp_options_t` and `polypp_diagnostics_t`). Each binding invokes `polypp_options_init()` and `polypp_diagnostics_init()` before populating fields so `struct_size` remains compatible across minor SDK updates.
