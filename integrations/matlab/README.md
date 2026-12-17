# MATLAB and GNU Octave MEX Bindings for `polypp`

This directory provides a unified C11 MATLAB Executable (MEX) gateway (`src/polypp_mex.c`) and a high-level `+polypp` package compatible with both MathWorks MATLAB and GNU Octave.

Review [Common Conventions](../README.md#common-conventions) for ascending coefficient order, thread safety, and licensing terms.

---

## Language-Specific Layout

MATLAB and GNU Octave store matrices in column-major order. Pass an $N \times (D + 1)$ matrix `C` where row $i$ holds polynomial $i$ and column $k + 1$ holds coefficient $c_k$:

- Because column $k + 1$ occupies a contiguous block of length $N$ in memory, real-coefficient matrices pass into `libpolypp` with zero transpose and zero copy.
- Outputs use shape $N \times D$ (`R(i, k)` is root $k$ of polynomial $i$).
- For a single polynomial vector, `polypp.solve_poly(p)` defaults to descending order to match MATLAB's `roots(p)`. Pass `'ascending'` to supply ascending coefficients.

---

## Prerequisites

- MathWorks MATLAB (R2018a or newer recommended) or GNU Octave (with `mkoctfile`).
- A C11 compiler supported by `mex` or `mkoctfile`.
- Unpacked `polypp` C11 Binary SDK from [`polypp-releases`](https://github.com/cristianburrini/polypp-releases/releases).

## Build and Run Tests

### Inside MATLAB

```matlab
setenv('POLYPP_SDK_DIR', '/path/to/polypp-sdk-<version>-<platform>');
cd integrations/matlab
build_polypp_mex();
run('tests/run_tests.m');
```

### Inside GNU Octave (Command Line)

```bash
export POLYPP_SDK_DIR=/path/to/polypp-sdk-<version>-<platform>
cd integrations/matlab
octave-cli --no-gui --eval "build_polypp_mex(); run('tests/run_tests.m');"
```

---

## Runnable Examples

| Example | Command | What It Demonstrates |
| :--- | :--- | :--- |
| [`example_quickstart.m`](examples/example_quickstart.m) | `run('examples/example_quickstart.m')` | Capability queries, batch complex solving, and single-polynomial `polypp.solve_poly`. |
| [`example_certified_and_diagnosed.m`](examples/example_certified_and_diagnosed.m) | `run('examples/example_certified_and_diagnosed.m')` | Certified extended-precision solving on Wilkinson-15 and diagnosed degenerate inputs. |
| [`example_warm_start_continuation.m`](examples/example_warm_start_continuation.m) | `run('examples/example_warm_start_continuation.m')` | Reusing root hints across smoothly perturbed degree-10 batches. |
| [`example_bounded_interval.m`](examples/example_bounded_interval.m) | `run('examples/example_bounded_interval.m')` | Nearest real root search in $[0, 1]$ with 4-thread strided execution and bit-exact parity. |

---

## Quick Usage

```matlab
addpath('integrations/matlab');

% Ascending coefficients: row 1 is (x - 1)(x - 2)(x - 3), row 2 is x^3 - 1
C = [-6, 11, -6, 1;
     -1,  0,  0, 1];
R = polypp.solve_batch(C);

% Optional multi-threaded execution (4 threads, bit-exact with 1 thread)
R_mt = polypp.solve_batch(C, 4);
```

---

## Detailed Notes

### Interleaved and Separate Complex Storage

MATLAB R2018a and newer use interleaved complex arrays when compiled with `-R2018a` (`MX_HAS_INTERLEAVED_COMPLEX == 1`), whereas GNU Octave and legacy MATLAB builds store real and imaginary parts in separate contiguous arrays. `src/polypp_mex.c` detects `MX_HAS_INTERLEAVED_COMPLEX` at compile time and uses zero-copy direct pointers whenever separate storage is active.

### Zero-OpenMP Native Threading Inside MEX

When you pass `num_threads > 1` to `polypp.solve_batch()` or `polypp.solve_batch_first_root()`, `polypp_mex.c` launches native POSIX threads (`pthread`) on Linux and macOS or Win32 threads (`_beginthreadex`) on Windows over multiple-of-8 strided slices. This avoids linking any OpenMP runtime that could conflict with MATLAB or Octave internal libraries.
