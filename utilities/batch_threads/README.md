# Batch Threads: One `polypp` Batch over Several Threads

[`polypp_threads.hpp`](polypp_threads.hpp) is one C++11 header that splits a batch over several threads. It uses only the public functions of the C11 Binary SDK. Copy it into your project, or add this folder to the include path.

`libpolypp` itself creates no threads and depends on no threading library. This header is a separate helper: a program that does not include it does not change.

## Use

```cpp
#include "polypp_threads.hpp"

// n polynomials of degree 4, relative error target 1e-6, on up to 4 threads.
const std::size_t open = polypp_threads::solve_batch_with_error(
    4, n, coeffs, re, im, err, complete, 1e-6, 0.0, 1, 0, 1, 1, 4);
```

The arguments are those of the C function, followed by the number of threads. After the two error targets come four flags:

- `allow_dd106 = 1` lets the library solve a polynomial again in extended precision.
- `allow_qd212 = 1` also allows deep extended precision, which takes much longer.
- `allow_clusters = 1` also analyzes groups of close roots. With 0 the run time varies less, but polynomials with multiple roots other than 0 stay open.
- `allow_dd_simd = 1` uses vector instructions in extended precision. The bounds hold either way.

| Function | C function |
| :--- | :--- |
| `solve_batch`, `solve_batch_cmplx` | `polypp_solve_batch_double`, `polypp_solve_batch_cmplx_double` |
| `solve_batch_real` | `polypp_solve_batch_real_double` |
| `solve_batch_with_error`, `solve_batch_cmplx_with_error` | `polypp_solve_batch_with_error_double`, `polypp_solve_batch_with_error_cmplx_double` |
| `for_each_slice` | Any strided C function, or one that takes `row_stride` in `polypp_options_t` |

The solver functions also take `float` arrays.

## Who Chooses the Threads

**The caller always chooses the number of threads.** The argument has no default, and the header never reads the number of cores. Only the application knows which cores are free. The values 0 and 1 use the calling thread only.

- The number is a maximum. A small batch uses fewer threads, because starting a thread costs more than it saves.
- The results are bit-for-bit the same for every number of threads.
- The threads start and end within the call. The calling thread solves the first slice.

An engine or a robot controller with its own thread pool should keep it. There, call the strided C functions from the pool, as in [`examples/multithreading/`](../../examples/multithreading/).

## Measured Speedup

Speedup over 1 thread for `solve_batch_with_error`, with a relative error target of 1e-6. The polynomials have real Gaussian coefficients. The times are medians on an Apple M3 Max with 12 performance cores.

| Degree | Batch | 1 thread | 4 threads | 8 threads | 12 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1,024 | 75 µs | 1.0× | 1.0× | 1.0× |
| 4 | 4,096 | 315 µs | 2.5× | 2.5× | 2.5× |
| 4 | 65,536 | 6.08 ms | 3.7× | 5.2× | 6.0× |
| 4 | 1,048,576 | 105 ms | 3.7× | 7.3× | 10.5× |
| 30 | 64 | 620 µs | 3.1× | 3.1× | 3.1× |
| 30 | 1,024 | 10.6 ms | 3.7× | 7.2× | 9.3× |
| 30 | 32,768 | 350 ms | 3.9× | 7.7× | 11.3× |

**Limitations:** threads are created at every call, so many small batches gain little. The smallest slice comes from timings on this machine: pass your own to `for_each_slice` if another value suits your processor.

## Build and Test

The SDK must include the `polypp_solve_batch_with_error_*` functions with the `allow_dd_simd` argument.

```bash
cmake -S utilities/batch_threads -B build_threads -DCMAKE_PREFIX_PATH=/path/to/polypp-sdk-<ver>-<platform>
cmake --build build_threads
ctest --test-dir build_threads --output-on-failure
```

On Linux, link your program with the system thread library (CMake target `Threads::Threads`).
