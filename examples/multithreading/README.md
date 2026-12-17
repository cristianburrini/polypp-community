# Multi-Core Parallelism Examples for `polypp`

`libpolypp` is a **100% stateless, single-threaded, zero-OpenMP** SIMD compute library. It never spawns background threads or links `libgomp`, `libomp`, `libiomp`, or `VCOMP140.DLL`, so it composes safely inside game engines, CAD plugins, robotics nodes, `fork()`-based services, and scientific Python stacks without runtime collisions or thread oversubscription.

To scale large batches across all CPU cores with **zero copies**, every C11 batch function accepts a `row_stride` parameter:

- Standard, real-only, complex, warm-start, and certified APIs: `polypp_solve_batch_*_strided(..., size_t row_stride)`
- Diagnosed, bounded-interval, and first-root APIs: `polypp_options_t.row_stride = N`

Choosing slice offsets that are **multiples of 8** guarantees bit-for-bit identical floating-point results between single-threaded and multi-threaded execution on both AVX2 (`W = 4` FP64 / `W = 8` FP32) and ARM64 NEON (`W = 2` FP64 / `W = 4` FP32).

---

## Included Examples

| File | Runtime | What It Demonstrates |
| :--- | :--- | :--- |
| [`cpp_std_thread_strided.cpp`](cpp_std_thread_strided.cpp) | C++17 `std::thread` (zero OpenMP) | Zero-copy strided slicing over `polypp_solve_batch_double_strided`, `polypp_solve_batch_diagnosed_double` (`opts.row_stride = N`), and `polypp_solve_batch_first_root_double` (`opts.row_stride = N`), with bit-exact 1T == NT verification and speedup timing. |
| [`cpp_openmp_client_strided.cpp`](cpp_openmp_client_strided.cpp) | Application-side OpenMP (`#pragma omp parallel`) | Shows how applications that already use OpenMP can drive the zero-OpenMP `libpolypp` SDK with `polypp_solve_batch_double_strided` and `polypp_solve_batch_certified_double_strided` without any OpenMP runtime conflict. |
| [`py_num_threads.py`](py_num_threads.py) | Python / NumPy (`num_threads`) | Turnkey multi-core scaling via `num_threads=0` (auto), `polypp.set_num_threads()`, `POLYPP_NUM_THREADS`, preallocated zero-copy `(D, N)` output buffers, and bit-exact 1T == NT parity. |

---

## Build & Run (C++ Examples)

Download and unpack the unified C11 Binary SDK for your platform from [`polypp-releases`](https://github.com/cristianburrini/polypp-releases/releases), then build with CMake:

```bash
cmake -S examples/multithreading -B build_mt \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/path/to/polypp-sdk-<ver>-<platform>
cmake --build build_mt --parallel

./build_mt/cpp_std_thread_strided
./build_mt/cpp_openmp_client_strided   # Built automatically when OpenMP is available
```

## Run (Python Example)

```bash
pip install polypp numpy
python3 examples/multithreading/py_num_threads.py
```
