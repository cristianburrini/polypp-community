# Rust Bindings for `polypp`

This directory provides a two-crate Cargo workspace built over the prebuilt `polypp` C11 Binary SDK:

- **`polypp-sys`:** Raw Foreign Function Interface (FFI) declarations covering all 40 functions, structures, and constants in `polypp_capi.h`.
- **`polypp`:** Safe, idiomatic Rust wrappers with typed errors, validated slice lengths, warm-start state management, and `std::thread::scope` multi-threaded strided helpers.

Review [Common Conventions](../README.md#common-conventions) for ascending coefficient order, contiguous batch array layout, and licensing terms.

---

## Prerequisites

- Rust toolchain (`rustc` and `cargo`, edition 2021 or newer).
- Unpacked `polypp` C11 Binary SDK from [`polypp-releases`](https://github.com/cristianburrini/polypp-releases/releases).

## Build and Run Tests

Set `POLYPP_SDK_DIR` to the unpacked SDK directory and configure the runtime library path before running Cargo:

```bash
export POLYPP_SDK_DIR=/path/to/polypp-sdk-<version>-<platform>
export LD_LIBRARY_PATH="$POLYPP_SDK_DIR/lib:$POLYPP_SDK_DIR/lib64:${LD_LIBRARY_PATH:-}"

cd integrations/rust
cargo test --workspace
```

On Windows PowerShell:

```powershell
$env:POLYPP_SDK_DIR = "C:\path\to\polypp-sdk-<version>-windows-x86_64"
$env:PATH = "$env:POLYPP_SDK_DIR\bin;$env:PATH"

cd integrations\rust
cargo test --workspace
```

---

## Runnable Examples

Every example builds with zero external crate dependencies:

| Example | Command | What It Demonstrates |
| :--- | :--- | :--- |
| [`quickstart.rs`](polypp/examples/quickstart.rs) | `cargo run -p polypp --example quickstart` | Version and hardware capability queries, plus real and complex batch solving. |
| [`diagnosed_and_certified.rs`](polypp/examples/diagnosed_and_certified.rs) | `cargo run -p polypp --example diagnosed_and_certified` | Certified extended-precision escalation on the degree-15 Wilkinson polynomial and degenerate input handling. |
| [`warm_start_continuation.rs`](polypp/examples/warm_start_continuation.rs) | `cargo run -p polypp --example warm_start_continuation` | Reusing caller-owned root hints across smoothly varying degree-10 polynomials. |
| [`bounded_interval_parallel.rs`](polypp/examples/bounded_interval_parallel.rs) | `cargo run -p polypp --example bounded_interval_parallel` | Nearest real root search in $[0, 1]$ with 4-thread `std::thread::scope` strided slicing and bit-exact verification. |

---

## Quick Usage

```rust
use polypp::{solve_batch_f64, version};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Loaded polypp {}", version());

    // Two degree-3 polynomials in ascending contiguous batch layout:
    //   P0(x) = -6 + 11x - 6x^2 + x^3  (roots 1, 2, 3)
    //   P1(x) = -1 + x^3               (cube roots of unity)
    let coeffs = vec![
        -6.0, -1.0, // c_0
        11.0,  0.0, // c_1
        -6.0,  0.0, // c_2
         1.0,  1.0, // c_3
    ];
    let result = solve_batch_f64(3, 2, &coeffs)?;
    println!("P0 root 0 = {:?}", result.root(0, 0));
    Ok(())
}
```

---

## Detailed Notes

### Library Discovery Order in `polypp-sys/build.rs`

`polypp-sys/build.rs` searches for `libpolypp` in this order:

1. `POLYPP_LIB_DIR` (direct path to the library directory).
2. `POLYPP_SDK_DIR` (`lib/`, `lib64/`, and `bin/` subdirectories).
3. Entries in `CMAKE_PREFIX_PATH`.
4. Standard system prefixes (`/usr/local`, `/usr`, `/opt/homebrew`).

### Zero-Copy Parallel Slicing

`solve_batch_f64_parallel()` and `solve_batch_first_root_f64_parallel()` divide the batch into disjoint column ranges aligned to multiples of `8` and dispatch each range on a scoped worker thread with `row_stride = n`. Because each worker writes strictly to its own slice indices, results match single-threaded execution bit for bit.
