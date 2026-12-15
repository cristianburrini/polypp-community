# `polypp` Real-Time Analytical Ray-Tracing & Precision Microscope Showcase

A zero-bloat, native cross-platform C++17 interactive split-screen ray tracer (`D = 4` quartic tori & `D = 6` sextic algebraic surfaces) that demonstrates **both** `polypp`'s real-time throughput advantage and its numerical precision advantage side-by-side against [Cem Yuksel's `cyPolynomial.h`](https://github.com/cemyuksel/cyCodeBase) and Classic Ferrari FP32.

> **Zero-Source Guarantee & Native Zero-Dependency UI:** Builds strictly against the public C11 Binary SDK (`polypp/polypp_capi.h`, optional `polypp/polypp_cuda.h`) and optional MIT-licensed `cyPolynomial.h`. Uses native **Win32 (`user32`/`gdi32`)** on Windows, native **Cocoa (`AppKit`)** on macOS, and native **X11 (`libX11`)** on Linux/WSLg with a built-in 5×7 HUD bitmap font and lossless PNG writer — no GLFW, SDL, OpenGL, or Qt required.

---

## Visual Proof: Speed & Numerical Precision Side-by-Side

### 1. Speed Showcase — 16 Reflective Tori (`D = 4`) & Sextic Star (`D = 6`)
*Left: Yuksel `cyPolynomial` FP32 (8-thread OpenMP CPU) · Right: `polypp` CUDA FP32 (RTX 4060, 2-pass warp-compacted graphics kernel)*

| `D = 4` Speed Gallery (`1.19M` rays/frame — **1.13 B rays/s**) | `D = 6` Sextic Star (`1.55M` rays/frame — **40.6× faster**) |
| :---: | :---: |
| ![16 Reflective Tori Speed Gallery](assets/01_speed_gallery_cuda_vs_yuksel.png) | ![Sextic Star High-Degree Speed](assets/02_sextic_star_cuda_vs_yuksel.png) |

### 2. Precision Showcase — Large-World CAD Zoom (`d = 22`) & Triple-Root Taubin Heart (`D = 6`)
*Left: Yuksel `cyPolynomial` FP32 (24-bit single, 8-thread CPU) · Right: `polypp` CPU FP64 (full 53-bit double, 8-thread AVX2+FMA CPU — **same CPU!**)*

| `D = 4` Telephoto CAD `d = 22` + FP64 Diff Microscope (**0 holes vs 25,594 & 4.8×–5.3× faster!**) | `D = 6` Taubin Heart Triple-Root Equator (**0 holes / 0 banding vs sparkling FP32 acne**) |
| :---: | :---: |
| ![Large-World CAD Zoom Diff Microscope](assets/03_cad_zoom_fp64_vs_yuksel_diff.png) | ![Taubin Heart Triple-Root Precision](assets/04_taubin_heart_fp64_vs_yuksel.png) |

---

## Measured Head-to-Head Results (1280×720, Layout-Neutral)

**Hardware & Fairness Setup:**
- **CPU:** AMD Ryzen 5 5600G (4 cores / 8 threads), GCC 15.2.0 `-O3 -march=native -fopenmp` (WSL2 Ubuntu 24.04) and MSVC 19.44 `/O2 /openmp` (Windows 11).
- **GPU:** NVIDIA GeForce RTX 4060 (`sm_89`, CUDA 12.4), `libpolypp_cuda.so` (2-pass warp-compacted Bernstein + OQS GPU pipeline).
- **Layout-Neutral Dispatch:** Every ray batch is pre-packed into both SoA (for `polypp`) and AoS (for Yuksel & Ferrari) **outside** the timed solver region. Both solvers receive the exact same ray polynomials on every frame.
- **Timing Breakdown:** GPU numbers explicitly report both **kernel-only** (`GPU` ms — matching GPU-resident ray tracers like OptiX/Vulkan) and **end-to-end host-to-device + kernel + device-to-host** (`E2E` ms, including PCIe transfer).

### A. Same-CPU Comparison: `polypp` CPU FP64 (53-bit!) vs. Yuksel `cyPolynomial` FP32 (24-bit) — 8 Threads

| Preset | Degree | Rays / Frame | Yuksel CPU FP32 | `polypp` CPU FP64 | Speedup | Yuksel Holes / Banding | `polypp` FP64 Holes / Banding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Speed Gallery (16 Tori)** | `D = 4` | 1,194,226 | 13.00 ms | **7.37 ms** | **1.76×** | `0` / `0` | **`0` / `0`** |
| **2. Grazing Rim Silhouette** | `D = 4` | 1,781,374 | 21.61 ms | **9.90 ms** | **2.18×** | `3` / `0` | **`0` / `0`** |
| **3. Large-World CAD `d = 22`** | `D = 4` | 311,704 | 12.56 ms | **2.59 ms** | **4.84×** | `25,594` / `131,014` | **`0` / `0`** |
| **4. Smooth Sextic Star** | `D = 6` | 1,549,776 | 59.53 ms | **34.17 ms** | **1.74×** | `0` / `0` | **`0` / `0`** |
| **5. Taubin Sextic Heart** | `D = 6` | 1,557,123 | 60.31 ms | **57.58 ms** | **1.05×** | `52` / `11,894` | **`0` / `0`** |

> **Key takeaway:** On the exact same CPU, **`polypp` in full 53-bit FP64 is faster than Yuksel in 24-bit FP32 on every single scene**, while eliminating 100% of grazing-rim holes, large-world CAD catastrophic cancellation, and triple-root equator acne.

### B. GPU Showcase: `polypp` CUDA FP32 (RTX 4060) vs. Yuksel CPU FP32 (8 Threads)

| Preset | Degree | Rays / Frame | Yuksel CPU FP32 | `polypp` CUDA FP32 (Kernel / E2E) | Kernel Speedup | GPU Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Speed Gallery (16 Tori)** | `D = 4` | 1,194,226 | 12.78 ms | **1.06 ms** / 8.06 ms | **12.1×** | **1.13 B rays/s** |
| **2. Grazing Rim Silhouette** | `D = 4` | 1,781,368 | 25.52 ms | **1.80 ms** / 11.62 ms | **14.2×** | **991 M rays/s** |
| **3. Large-World CAD `d = 22`** | `D = 4` | 311,704 | 22.33 ms | **2.01 ms** / 4.21 ms | **11.1×** | **155 M rays/s** |
| **4. Smooth Sextic Star** | `D = 6` | 1,550,682 | 59.47 ms | **1.47 ms** / 12.40 ms | **40.6×** | **1.06 B rays/s** |
| **5. Taubin Sextic Heart** | `D = 6` | 1,572,590 | 63.90 ms | **2.47 ms** / 14.18 ms | **25.8×** | **636 M rays/s** |

*(Native Windows MSVC CPU FP32 vs. Yuksel CPU FP32 also delivers **2.15×–2.88×** speedup on `D = 4` and **1.91×** on `D = 6`, with 42% fewer FP32 holes on Preset 3.)*

---

## Interactive Controls

| Key / Input | Action |
| :--- | :--- |
| **Bottom Settings Panel** | Clickable controls for presets, Left/Right solvers, `DIFF`, `HEAT`, `720P`/`540P`/`360P`, `SPLIT`/`FULL`, `PLAY`, pace modes, `FPS` & `LOAD` sliders, `GLASS`, `OPTICS`, and `SAVE PNG` |
| **`1` – `5`** | Switch scene preset (`1` Crystal Gyroscope + Mixed Geometry Studio, `2` Grazing Rim, `3` Large-World CAD `d=22`, `4` Sextic Star `D=6`, `5` Taubin Heart `D=6`) |
| **`L` / `R`** | Cycle Left / Right solver (`polypp` CPU FP32/FP64, `polypp` CUDA FP32/FP64, Yuksel FP32/FP64, Eigen3 Companion FP64, Ferrari FP32) |
| **`V`** | Switch internal ray-tracing resolution (`720P` = 1280×720, `540P` = 960×540, `360P` = 640×360) with live bilinear upscaling and crisp native 720p HUD |
| **`G` / `B`** | Toggle Crystal Glass Snell refraction (`G`) / Cycle Optics mode `FAST` → `FULL` → `OFF` (`B`) |
| **`F` / `U` / `Up`/`Down`** | Cycle Pacing (`AUTO 80%`, `FIXED FPS`, `UNCAPPED`) and adjust target FPS |
| **`+` / `-`** | Adjust polynomial solver workload multiplier (`1X`–`6X`) |
| **`M`** | Toggle **FP64 Oracle Diff Microscope** (Neon Red = false miss/hole, Magenta = false hit/ghost, Amber = depth error > $5\times 10^{-4}$) |
| **`H`** | Toggle **Stage Heatmap** (Blue = Stage 1 Bernstein convex-hull miss, Cyan = single hit, Gold = multi-object overlap) |
| **`Tab`** | Toggle Split-Screen vs. Fullscreen view |
| **Left-Drag / Right-Drag** | Instant 60 Hz split-screen wipe divider / Orbit camera |
| **`Space` / `P`** | Pause / Resume animation |
| **`S`** | Save lossless 1280×720 PNG screenshot |
| **`Esc` / `Q`** | Quit |

---

## Building & Running

### Prerequisites
- Public `polypp` C11 Binary SDK unpacked to `<SDK_PREFIX>` (containing `include/polypp/polypp_capi.h` and `lib/libpolypp` or `polypp.dll`).
- *(Optional, recommended for head-to-head comparison)* Cem Yuksel's single-header `cyPolynomial.h` (MIT) in `<YUKSEL_DIR>`.
- *(Optional, Linux/WSL2)* `libpolypp_cuda.so` + `polypp/polypp_cuda.h` for live NVIDIA GPU acceleration.

### Windows (Native Win32 GUI + Optional Native CUDA — Visual Studio / MSVC)
```powershell
cmake -S demos/raytrace_showcase -B build_showcase_win `
  -DPOLYPP_SDK_PREFIX=C:/path/to/polypp-sdk-win64 `
  -DSHOWCASE_ENABLE_CUDA=ON `
  -DYUKSEL_INCLUDE_DIR=C:/path/to/cyCodeBase `
  -DEIGEN3_INCLUDE_DIR=C:/path/to/eigen3
cmake --build build_showcase_win --config Release

# Run automated headless verification test:
ctest --test-dir build_showcase_win -C Release --output-on-failure

# Launch interactive native 60 Hz Win32 window:
.\build_showcase_win\Release\polypp_raytrace_showcase.exe
```

### macOS (Native Cocoa / AppKit GUI — Apple Silicon & Intel)
```bash
cmake -S demos/raytrace_showcase -B build_showcase_macos -DCMAKE_BUILD_TYPE=Release \
  -DPOLYPP_SDK_PREFIX=/path/to/polypp-sdk-macos-arm64 \
  -DYUKSEL_INCLUDE_DIR=/path/to/cyCodeBase
cmake --build build_showcase_macos -j

# Run automated headless verification test:
ctest --test-dir build_showcase_macos --output-on-failure

# Launch interactive native 60 Hz Cocoa window:
./build_showcase_macos/polypp_raytrace_showcase
```

### Linux & Windows WSL2/WSLg (Native X11 GUI + Optional CUDA)
```bash
sudo apt-get install -y libx11-dev  # for interactive X11 window (optional for headless mode)

cmake -S demos/raytrace_showcase -B build_showcase_linux -DCMAKE_BUILD_TYPE=Release \
  -DPOLYPP_SDK_PREFIX=/path/to/polypp-sdk-linux-x86_64-omp \
  -DPOLYPP_CUDA_LIB=/path/to/libpolypp_cuda.so \
  -DYUKSEL_INCLUDE_DIR=/path/to/cyCodeBase
cmake --build build_showcase_linux -j

# Run automated headless verification test:
ctest --test-dir build_showcase_linux --output-on-failure

# Launch interactive native X11 window (opens directly on Windows 11 desktop via WSLg!):
DISPLAY=:0 ./build_showcase_linux/polypp_raytrace_showcase
```

### Headless Batch Export & CI Verification (Linux / Windows / macOS)
```bash
./polypp_raytrace_showcase --headless --verify \
  --width 1280 --height 720 \
  --left yuksel_cpu_f32 --right polypp_cpu_f64 \
  --out-dir ./renders
```
Exports PNG renders for all 5 presets (including Stage Heatmap and FP64 Diff Microscope overlays) plus a machine-readable `showcase_report.json`.
