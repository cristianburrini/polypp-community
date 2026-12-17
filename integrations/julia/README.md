# Julia Bindings (`Polypp.jl`) for `polypp`

`Polypp.jl` is a zero-dependency Julia package wrapping the prebuilt `polypp` C11 Binary SDK directly through `ccall` and `Libdl`.

Review [Common Conventions](../README.md#common-conventions) for ascending coefficient order, thread safety, and licensing terms.

---

## Language-Specific Layout

Julia matrices use column-major memory layout. Pass a `Matrix{Float64}`, `Matrix{Float32}`, `Matrix{ComplexF64}`, or `Matrix{ComplexF32}` of size `(N, D + 1)` with ascending coefficients across columns:

- For real-valued matrices (`Matrix{Float64}` or `Matrix{Float32}`), column `k + 1` holds coefficient $c_k$ for all $N$ polynomials contiguously, so `Polypp.jl` passes the Julia array pointer directly to `libpolypp` with zero copy.
- Output root matrices have size `(N, D)`.
- For a single polynomial vector, `solve_poly(coeffs; order = :descending)` defaults to descending order and accepts `order = :ascending`.

---

## Prerequisites

- Julia 1.9 or newer.
- Unpacked `polypp` C11 Binary SDK from [`polypp-releases`](https://github.com/cristianburrini/polypp-releases/releases).

## Run Tests

Point `POLYPP_SDK_DIR` at the unpacked SDK root (or set `POLYPP_LIB_PATH` directly to `libpolypp.so`, `libpolypp.dylib`, or `polypp.dll`):

```bash
export POLYPP_SDK_DIR=/path/to/polypp-sdk-<version>-<platform>

cd integrations/julia
julia --threads=4 --project=. -e 'using Pkg; Pkg.test()'
```

---

## Runnable Examples

| Example | Command | What It Demonstrates |
| :--- | :--- | :--- |
| [`quickstart.jl`](examples/quickstart.jl) | `julia --project=. examples/quickstart.jl` | Capability queries and real and complex batch solving. |
| [`diagnosed_and_certified.jl`](examples/diagnosed_and_certified.jl) | `julia --project=. examples/diagnosed_and_certified.jl` | Certified extended-precision escalation on Wilkinson-15 and diagnosed degenerate batches. |
| [`warm_start_continuation.jl`](examples/warm_start_continuation.jl) | `julia --project=. examples/warm_start_continuation.jl` | Reusing `WarmState` hint buffers across perturbed degree-10 polynomials. |
| [`bounded_interval_and_threads.jl`](examples/bounded_interval_and_threads.jl) | `julia --threads=4 --project=. examples/bounded_interval_and_threads.jl` | Nearest real root search in $[0, 1]$ with `Threads.@threads` strided slicing and bit-exact verification. |

---

## Quick Usage

```julia
using Polypp

# Ascending coefficients: row 1 is (x - 1)(x - 2)(x - 3), row 2 is x^3 - 1
C = [-6.0 11.0 -6.0 1.0;
     -1.0  0.0  0.0 1.0]
R = solve_batch(C)

# Multi-threaded execution using Julia worker threads
R_mt = solve_batch(C; num_threads = Threads.nthreads())
```

---

## Detailed Notes

### Runtime Library Resolution

`Polypp.jl` resolves the shared library lazily on first solver call in this order:

1. `POLYPP_LIB_PATH` (explicit file path).
2. `POLYPP_SDK_DIR` (`lib/`, `lib64/`, or `bin/`).
3. `CMAKE_PREFIX_PATH` entries.
4. Standard system library search paths via `Libdl.find_library`.

Call `Polypp.load_library!("/custom/path/to/libpolypp.so")` to override discovery explicitly before calling any solver.

### Multi-Threaded Strided Dispatch

Start Julia with `julia --threads=auto` (or `--threads=4`) and pass `num_threads = Threads.nthreads()` to `solve_batch()` or `solve_batch_first_root()`. `Polypp.jl` pins backing arrays with `GC.@preserve` and partitions column offsets on multiples of `8` for bit-exact parity with 1 thread.
