// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
#pragma once

#include <polypp/polypp_capi.h>

#if defined(SHOWCASE_HAS_CUDA)
#include <polypp/polypp_cuda.h>
#include <cuda_runtime.h>
#endif

#if defined(SHOWCASE_HAS_YUKSEL)
#if !defined(__x86_64__) && !defined(_M_X64) && !defined(__i386__) && !defined(_M_IX86)
#ifndef CY_NO_INTRIN_H
#define CY_NO_INTRIN_H
#endif
#endif
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wtype-limits"
#pragma GCC diagnostic ignored "-Wparentheses"
#endif
#include <cyPolynomial.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#endif

#if defined(SHOWCASE_HAS_EIGEN)
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4127 4244 4267 4456 4458 4459)
#endif
#include <Eigen/Eigenvalues>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
#endif

#if defined(SHOWCASE_HAS_OPENMP) && defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <cstring>
#include <string>
#include <vector>

namespace showcase {

enum class SolverKind {
    POLYPP_CPU_FP32 = 0,
    POLYPP_CPU_FP64,
    POLYPP_CUDA_FP32,
    POLYPP_CUDA_FP64,
    YUKSEL_CPU_FP32,
    YUKSEL_CPU_FP64,
    EIGEN_CPU_FP64,
    FERRARI_CPU_FP32,
    COUNT
};

inline bool solver_is_available(SolverKind k) {
    switch (k) {
        case SolverKind::POLYPP_CPU_FP32:
        case SolverKind::POLYPP_CPU_FP64:
        case SolverKind::FERRARI_CPU_FP32:
            return true;
        case SolverKind::POLYPP_CUDA_FP32:
        case SolverKind::POLYPP_CUDA_FP64:
#if defined(SHOWCASE_HAS_CUDA)
            return true;
#else
            return false;
#endif
        case SolverKind::YUKSEL_CPU_FP32:
        case SolverKind::YUKSEL_CPU_FP64:
#if defined(SHOWCASE_HAS_YUKSEL)
            return true;
#else
            return false;
#endif
        case SolverKind::EIGEN_CPU_FP64:
#if defined(SHOWCASE_HAS_EIGEN)
            return true;
#else
            return false;
#endif
        default:
            return false;
    }
}

inline bool solver_uses_soa(SolverKind k) {
    return k == SolverKind::POLYPP_CPU_FP32 || k == SolverKind::POLYPP_CPU_FP64 ||
           k == SolverKind::POLYPP_CUDA_FP32 || k == SolverKind::POLYPP_CUDA_FP64;
}

inline bool solver_uses_f64(SolverKind k) {
    return k == SolverKind::POLYPP_CPU_FP64 || k == SolverKind::POLYPP_CUDA_FP64 ||
           k == SolverKind::YUKSEL_CPU_FP64 || k == SolverKind::EIGEN_CPU_FP64;
}

inline bool solver_is_cuda(SolverKind k) {
    return k == SolverKind::POLYPP_CUDA_FP32 || k == SolverKind::POLYPP_CUDA_FP64;
}

inline const char* polypp_cpu_label(bool is_f64, bool single_threaded) {
    const int isa = polypp_get_active_isa();
    if (single_threaded) {
        switch (isa) {
            case POLYPP_ISA_NEON:     return is_f64 ? "polypp CPU FP64 (NEON 1C)"     : "polypp CPU FP32 (NEON 1C)";
            case POLYPP_ISA_SVE:      return is_f64 ? "polypp CPU FP64 (SVE 1C)"      : "polypp CPU FP32 (SVE 1C)";
            case POLYPP_ISA_AVX512:   return is_f64 ? "polypp CPU FP64 (AVX512 1C)"   : "polypp CPU FP32 (AVX512 1C)";
            case POLYPP_ISA_AVX2_FMA: return is_f64 ? "polypp CPU FP64 (AVX2+FMA 1C)" : "polypp CPU FP32 (AVX2+FMA 1C)";
            case POLYPP_ISA_AVX2:     return is_f64 ? "polypp CPU FP64 (AVX2 1C)"     : "polypp CPU FP32 (AVX2 1C)";
            default:                  return is_f64 ? "polypp CPU FP64 (SCALAR 1C)"   : "polypp CPU FP32 (SCALAR 1C)";
        }
    }
    switch (isa) {
        case POLYPP_ISA_NEON:     return is_f64 ? "polypp CPU FP64 (NEON)"     : "polypp CPU FP32 (NEON)";
        case POLYPP_ISA_SVE:      return is_f64 ? "polypp CPU FP64 (SVE)"      : "polypp CPU FP32 (SVE)";
        case POLYPP_ISA_AVX512:   return is_f64 ? "polypp CPU FP64 (AVX512)"   : "polypp CPU FP32 (AVX512)";
        case POLYPP_ISA_AVX2_FMA: return is_f64 ? "polypp CPU FP64 (AVX2+FMA)" : "polypp CPU FP32 (AVX2+FMA)";
        case POLYPP_ISA_AVX2:     return is_f64 ? "polypp CPU FP64 (AVX2)"     : "polypp CPU FP32 (AVX2)";
        default:                  return is_f64 ? "polypp CPU FP64 (SCALAR)"   : "polypp CPU FP32 (SCALAR)";
    }
}

inline const char* solver_name(SolverKind k, bool single_threaded = false) {
    if (single_threaded) {
        switch (k) {
            case SolverKind::POLYPP_CPU_FP32:  return polypp_cpu_label(false, true);
            case SolverKind::POLYPP_CPU_FP64:  return polypp_cpu_label(true, true);
            case SolverKind::POLYPP_CUDA_FP32: return "polypp CUDA FP32 (GPU)";
            case SolverKind::POLYPP_CUDA_FP64: return "polypp CUDA FP64 (GPU)";
            case SolverKind::YUKSEL_CPU_FP32:  return "Yuksel cyPoly FP32 (1C)";
            case SolverKind::YUKSEL_CPU_FP64:  return "Yuksel cyPoly FP64 (1C)";
            case SolverKind::EIGEN_CPU_FP64:   return "Eigen 3.4 Companion FP64 (1C)";
            case SolverKind::FERRARI_CPU_FP32: return "Classic Ferrari FP32 (1C)";
            default: return "Unknown";
        }
    }
    switch (k) {
        case SolverKind::POLYPP_CPU_FP32:  return polypp_cpu_label(false, false);
        case SolverKind::POLYPP_CPU_FP64:  return polypp_cpu_label(true, false);
        case SolverKind::POLYPP_CUDA_FP32: return "polypp CUDA FP32 (GPU)";
        case SolverKind::POLYPP_CUDA_FP64: return "polypp CUDA FP64 (GPU)";
        case SolverKind::YUKSEL_CPU_FP32:  return "Yuksel cyPoly FP32 (OMP)";
        case SolverKind::YUKSEL_CPU_FP64:  return "Yuksel cyPoly FP64 (OMP)";
        case SolverKind::EIGEN_CPU_FP64:   return "Eigen 3.4 Companion FP64 (OMP)";
        case SolverKind::FERRARI_CPU_FP32: return "Classic Ferrari FP32 (OMP)";
        default: return "Unknown";
    }
}

inline const char* solver_short_id(SolverKind k) {
    switch (k) {
        case SolverKind::POLYPP_CPU_FP32:  return "polypp_cpu_f32";
        case SolverKind::POLYPP_CPU_FP64:  return "polypp_cpu_f64";
        case SolverKind::POLYPP_CUDA_FP32: return "polypp_cuda_f32";
        case SolverKind::POLYPP_CUDA_FP64: return "polypp_cuda_f64";
        case SolverKind::YUKSEL_CPU_FP32:  return "yuksel_cpu_f32";
        case SolverKind::YUKSEL_CPU_FP64:  return "yuksel_cpu_f64";
        case SolverKind::EIGEN_CPU_FP64:   return "eigen_cpu_f64";
        case SolverKind::FERRARI_CPU_FP32: return "ferrari_cpu_f32";
        default: return "unknown";
    }
}

inline SolverKind next_available_solver(SolverKind cur) {
    int idx = static_cast<int>(cur);
    for (int step = 1; step <= static_cast<int>(SolverKind::COUNT); ++step) {
        const auto cand = static_cast<SolverKind>((idx + step) % static_cast<int>(SolverKind::COUNT));
        if (solver_is_available(cand)) return cand;
    }
    return SolverKind::POLYPP_CPU_FP32;
}

struct SolveBatchTiming {
    double wall_ms = 0.0;    // Total wall-clock ms (for CPU: compute; for CUDA: H2D+kernel+D2H)
    double kernel_ms = 0.0;  // Device-resident kernel-only ms (same as wall_ms on CPU)
    std::size_t rays = 0;
};

// Classic textbook shader/ray-tracer Ferrari-Cardano FP32 quartic baseline (no OQS, no grazing recovery).
// Demonstrates the classic numerical failure modes (silhouette acne & large-world banding) clearly!
inline bool ferrari_first_root_01_f32(const float c[5], float& out_t) noexcept {
    const float c4 = c[4];
    if (std::fabs(c4) < 1e-30f) return false;
    const float inv = 1.0f / c4;
    const float a = c[3] * inv;
    const float b = c[2] * inv;
    const float cc = c[1] * inv;
    const float d = c[0] * inv;

    const float a2 = a * a;
    const float p = b - 0.375f * a2;
    const float q = 0.125f * a2 * a - 0.5f * a * b + cc;
    const float r = -0.01171875f * a2 * a2 + 0.0625f * a2 * b - 0.25f * a * cc + d;

    // Resolvent cubic: y^3 - (p/2)*y^2 - r*y + (4*p*r - q^2)/8 = 0
    const float ca = -0.5f * p;
    const float cb = -r;
    const float cd = 0.5f * p * r - 0.125f * q * q;

    const float ca3 = ca / 3.0f;
    const float cp = cb - ca * ca3;
    const float cq = (2.0f * ca * ca * ca) / 27.0f - ca3 * cb + cd;
    const float disc_c = 0.25f * cq * cq + (cp * cp * cp) / 27.0f;
    float y = 0.0f;
    if (disc_c >= 0.0f) {
        const float sd = std::sqrt(disc_c);
        y = std::cbrt(-0.5f * cq + sd) + std::cbrt(-0.5f * cq - sd) - ca3;
    } else {
        const float rho = std::sqrt(std::max(0.0f, -cp / 3.0f));
        float arg = (-0.5f * cq) / std::max(1e-30f, rho * rho * rho);
        arg = std::max(-1.0f, std::min(1.0f, arg));
        y = 2.0f * rho * std::cos(std::acos(arg) / 3.0f) - ca3;
    }

    const float w2 = 2.0f * y - p;
    if (w2 < 0.0f) return false;
    const float w = std::sqrt(w2);
    const float shift = -0.25f * a;
    float best = 2.0f;
    bool hit = false;

    auto check_quad = [&](float bq, float cq_) {
        const float dq = bq * bq - 4.0f * cq_;
        if (dq < 0.0f) return;
        const float sd = std::sqrt(dq);
        const float r0 = 0.5f * (-bq - sd) + shift;
        const float r1 = 0.5f * (-bq + sd) + shift;
        if (r0 >= 0.0f && r0 <= 1.0f && r0 < best) { best = r0; hit = true; }
        if (r1 >= 0.0f && r1 <= 1.0f && r1 < best) { best = r1; hit = true; }
    };

    if (w > 1e-12f) {
        const float q_over_2w = q / (2.0f * w);
        check_quad(w, y - q_over_2w);
        check_quad(-w, y + q_over_2w);
    } else {
        const float d2 = y * y - r;
        if (d2 >= 0.0f) {
            const float sd = std::sqrt(d2);
            check_quad(0.0f, y - sd);
            check_quad(0.0f, y + sd);
        }
    }
    if (hit) out_t = best;
    return hit;
}

// Simple bisection fallback for Ferrari backend on D=6 (classic naive uniform-subdivision shader solver)
inline bool naive_bisect_first_root_01_f32(int D, const float* c, float& out_t) noexcept {
    auto eval = [&](float x) noexcept {
        float v = c[D];
        for (int k = D - 1; k >= 0; --k) v = v * x + c[k];
        return v;
    };
    constexpr int kSteps = 32;
    const float dx = 1.0f / static_cast<float>(kSteps);
    float prev_x = 0.0f;
    float prev_f = eval(0.0f);
    for (int s = 1; s <= kSteps; ++s) {
        const float cur_x = static_cast<float>(s) * dx;
        const float cur_f = eval(cur_x);
        if ((prev_f <= 0.0f && cur_f >= 0.0f) || (prev_f >= 0.0f && cur_f <= 0.0f)) {
            float lo = prev_x, hi = cur_x, flo = prev_f;
            for (int it = 0; it < 20; ++it) {
                const float mid = 0.5f * (lo + hi);
                const float fm = eval(mid);
                if ((flo <= 0.0f && fm <= 0.0f) || (flo >= 0.0f && fm >= 0.0f)) {
                    lo = mid; flo = fm;
                } else {
                    hi = mid;
                }
            }
            out_t = 0.5f * (lo + hi);
            return true;
        }
        prev_x = cur_x;
        prev_f = cur_f;
    }
    return false;
}

// Reusable batch solver context (caches CUDA workspace & device buffers across frames)
class ShowcaseSolverContext {
public:
    explicit ShowcaseSolverContext(bool single_threaded = false)
        : single_threaded_(single_threaded) {
#if defined(SHOWCASE_HAS_CUDA)
        if (polypp_cuda_workspace_create(&cuda_ws_, 1024 * 1024) == POLYPP_OK) {
            cudaEventCreate(&ev_start_);
            cudaEventCreate(&ev_stop_);
            cudaStreamCreate(&stream_);
            cuda_ready_ = true;
        }
#endif
    }

    void set_single_threaded(bool st) {
        single_threaded_ = st;
    }

    bool is_single_threaded() const { return single_threaded_; }

    ~ShowcaseSolverContext() {
#if defined(SHOWCASE_HAS_CUDA)
        release_cuda_buffers();
        if (cuda_ws_) polypp_cuda_workspace_destroy(cuda_ws_);
        if (cuda_ready_) {
            cudaEventDestroy(ev_start_);
            cudaEventDestroy(ev_stop_);
            cudaStreamDestroy(stream_);
        }
#endif
    }

    ShowcaseSolverContext(const ShowcaseSolverContext&) = delete;
    ShowcaseSolverContext& operator=(const ShowcaseSolverContext&) = delete;

    // Solve N degree-D polynomials on [0, 1] for their smallest real root.
    // Both SoA (polypp) and AoS (Yuksel/Ferrari) views are pre-packed before this timed call
    // for strictly layout-neutral timing.
    SolveBatchTiming solve_first_root_01(
        SolverKind kind,
        int D,
        std::size_t N,
        const float* coeffs_soa_f32,
        const float* coeffs_aos_f32,
        const double* coeffs_soa_f64,
        const double* coeffs_aos_f64,
        std::vector<double>& out_t,
        std::vector<std::uint8_t>& out_hit) {
        SolveBatchTiming timing{};
        timing.rays = N;
        out_t.assign(N, 0.0);
        out_hit.assign(N, 0u);
        if (N == 0) return timing;

        if (kind == SolverKind::POLYPP_CPU_FP32) {
            scratch_f32_.resize(N);
            const auto t0 = std::chrono::steady_clock::now();
            if (single_threaded_ || N <= 512) {
                polypp_solve_batch_first_root_float(
                    D, N, coeffs_soa_f32, nullptr, nullptr, scratch_f32_.data(), out_hit.data(), nullptr);
            } else {
                dispatch_strided_slices(N, 512, [&](std::size_t s, std::size_t c) {
                    polypp_options_t opts;
                    polypp_options_init(&opts);
                    opts.row_stride = N;
                    polypp_solve_batch_first_root_float(
                        D, c, coeffs_soa_f32 + s, nullptr, nullptr,
                        scratch_f32_.data() + s, out_hit.data() + s, &opts);
                });
            }
            const auto t1 = std::chrono::steady_clock::now();
            timing.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            timing.kernel_ms = timing.wall_ms;
            for (std::size_t i = 0; i < N; ++i) out_t[i] = static_cast<double>(scratch_f32_[i]);
            return timing;
        }

        if (kind == SolverKind::POLYPP_CPU_FP64) {
            const auto t0 = std::chrono::steady_clock::now();
            if (single_threaded_ || N <= 512) {
                polypp_solve_batch_first_root_double(
                    D, N, coeffs_soa_f64, nullptr, nullptr, out_t.data(), out_hit.data(), nullptr);
            } else {
                dispatch_strided_slices(N, 512, [&](std::size_t s, std::size_t c) {
                    polypp_options_t opts;
                    polypp_options_init(&opts);
                    opts.row_stride = N;
                    polypp_solve_batch_first_root_double(
                        D, c, coeffs_soa_f64 + s, nullptr, nullptr,
                        out_t.data() + s, out_hit.data() + s, &opts);
                });
            }
            const auto t1 = std::chrono::steady_clock::now();
            timing.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            timing.kernel_ms = timing.wall_ms;
            return timing;
        }

#if defined(SHOWCASE_HAS_YUKSEL)
        if (kind == SolverKind::YUKSEL_CPU_FP32) {
            scratch_f32_.resize(N);
            const int stride = D + 1;
            const auto t0 = std::chrono::steady_clock::now();
            if (single_threaded_) {
                for (std::size_t i = 0; i < N; ++i) {
                    const float* c = coeffs_aos_f32 + i * static_cast<std::size_t>(stride);
                    float r = 0.0f;
                    bool ok = false;
                    if (D == 4) ok = cy::PolynomialFirstRoot<4, float>(r, c, 0.0f, 1.0f, 1e-6f);
                    else if (D == 6) ok = cy::PolynomialFirstRoot<6, float>(r, c, 0.0f, 1.0f, 1e-6f);
                    scratch_f32_[i] = ok ? r : 0.0f;
                    out_hit[i] = ok ? 1u : 0u;
                }
            } else {
#if defined(SHOWCASE_HAS_OPENMP) && defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 16)
#endif
                for (std::int64_t i = 0; i < static_cast<std::int64_t>(N); ++i) {
                    const float* c = coeffs_aos_f32 + static_cast<std::size_t>(i) * static_cast<std::size_t>(stride);
                    float r = 0.0f;
                    bool ok = false;
                    if (D == 4) ok = cy::PolynomialFirstRoot<4, float>(r, c, 0.0f, 1.0f, 1e-6f);
                    else if (D == 6) ok = cy::PolynomialFirstRoot<6, float>(r, c, 0.0f, 1.0f, 1e-6f);
                    scratch_f32_[static_cast<std::size_t>(i)] = ok ? r : 0.0f;
                    out_hit[static_cast<std::size_t>(i)] = ok ? 1u : 0u;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            timing.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            timing.kernel_ms = timing.wall_ms;
            for (std::size_t i = 0; i < N; ++i) out_t[i] = static_cast<double>(scratch_f32_[i]);
            return timing;
        }

        if (kind == SolverKind::YUKSEL_CPU_FP64) {
            const int stride = D + 1;
            const auto t0 = std::chrono::steady_clock::now();
            if (single_threaded_) {
                for (std::size_t i = 0; i < N; ++i) {
                    const double* c = coeffs_aos_f64 + i * static_cast<std::size_t>(stride);
                    double r = 0.0;
                    bool ok = false;
                    if (D == 4) ok = cy::PolynomialFirstRoot<4, double>(r, c, 0.0, 1.0, 1e-12);
                    else if (D == 6) ok = cy::PolynomialFirstRoot<6, double>(r, c, 0.0, 1.0, 1e-12);
                    out_t[i] = ok ? r : 0.0;
                    out_hit[i] = ok ? 1u : 0u;
                }
            } else {
#if defined(SHOWCASE_HAS_OPENMP) && defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 16)
#endif
                for (std::int64_t i = 0; i < static_cast<std::int64_t>(N); ++i) {
                    const double* c = coeffs_aos_f64 + static_cast<std::size_t>(i) * static_cast<std::size_t>(stride);
                    double r = 0.0;
                    bool ok = false;
                    if (D == 4) ok = cy::PolynomialFirstRoot<4, double>(r, c, 0.0, 1.0, 1e-12);
                    else if (D == 6) ok = cy::PolynomialFirstRoot<6, double>(r, c, 0.0, 1.0, 1e-12);
                    out_t[static_cast<std::size_t>(i)] = ok ? r : 0.0;
                    out_hit[static_cast<std::size_t>(i)] = ok ? 1u : 0u;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            timing.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            timing.kernel_ms = timing.wall_ms;
            return timing;
        }
#endif

#if defined(SHOWCASE_HAS_EIGEN)
        if (kind == SolverKind::EIGEN_CPU_FP64) {
            const int stride = D + 1;
            auto solve_one_eigen = [&](const double* c, double& out_r) noexcept -> bool {
                const double lead = c[D];
                if (std::fabs(lead) < 1e-30) return false;
                const double inv = -1.0 / lead;
                double best = 2.0;
                bool hit = false;
                if (D == 4) {
                    Eigen::Matrix<double, 4, 4> M = Eigen::Matrix<double, 4, 4>::Zero();
                    M(1, 0) = 1.0; M(2, 1) = 1.0; M(3, 2) = 1.0;
                    M(0, 3) = c[0] * inv; M(1, 3) = c[1] * inv; M(2, 3) = c[2] * inv; M(3, 3) = c[3] * inv;
                    Eigen::EigenSolver<Eigen::Matrix<double, 4, 4>> es(M, false);
                    const auto ev = es.eigenvalues();
                    for (int k = 0; k < 4; ++k) {
                        const double re = ev[k].real(), im = ev[k].imag();
                        if (std::fabs(im) <= 1e-6 && re >= -1e-6 && re <= 1.0 + 1e-6) {
                            const double rc = (re < 0.0) ? 0.0 : ((re > 1.0) ? 1.0 : re);
                            if (rc < best) { best = rc; hit = true; }
                        }
                    }
                } else if (D == 6) {
                    Eigen::Matrix<double, 6, 6> M = Eigen::Matrix<double, 6, 6>::Zero();
                    for (int r = 1; r < 6; ++r) M(r, r - 1) = 1.0;
                    for (int r = 0; r < 6; ++r) M(r, 5) = c[r] * inv;
                    Eigen::EigenSolver<Eigen::Matrix<double, 6, 6>> es(M, false);
                    const auto ev = es.eigenvalues();
                    for (int k = 0; k < 6; ++k) {
                        const double re = ev[k].real(), im = ev[k].imag();
                        if (std::fabs(im) <= 1e-6 && re >= -1e-6 && re <= 1.0 + 1e-6) {
                            const double rc = (re < 0.0) ? 0.0 : ((re > 1.0) ? 1.0 : re);
                            if (rc < best) { best = rc; hit = true; }
                        }
                    }
                }
                if (hit) out_r = best;
                return hit;
            };
            const auto t0 = std::chrono::steady_clock::now();
            if (single_threaded_) {
                for (std::size_t i = 0; i < N; ++i) {
                    double r = 0.0;
                    const bool ok = solve_one_eigen(coeffs_aos_f64 + i * static_cast<std::size_t>(stride), r);
                    out_t[i] = ok ? r : 0.0;
                    out_hit[i] = ok ? 1u : 0u;
                }
            } else {
#if defined(SHOWCASE_HAS_OPENMP) && defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 16)
#endif
                for (std::int64_t i = 0; i < static_cast<std::int64_t>(N); ++i) {
                    double r = 0.0;
                    const bool ok = solve_one_eigen(
                        coeffs_aos_f64 + static_cast<std::size_t>(i) * static_cast<std::size_t>(stride), r);
                    out_t[static_cast<std::size_t>(i)] = ok ? r : 0.0;
                    out_hit[static_cast<std::size_t>(i)] = ok ? 1u : 0u;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            timing.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            timing.kernel_ms = timing.wall_ms;
            return timing;
        }
#endif

        if (kind == SolverKind::FERRARI_CPU_FP32) {
            scratch_f32_.resize(N);
            const int stride = D + 1;
            const auto t0 = std::chrono::steady_clock::now();
            if (single_threaded_) {
                for (std::size_t i = 0; i < N; ++i) {
                    const float* c = coeffs_aos_f32 + i * static_cast<std::size_t>(stride);
                    float r = 0.0f;
                    const bool ok = (D == 4) ? ferrari_first_root_01_f32(c, r)
                                             : naive_bisect_first_root_01_f32(D, c, r);
                    scratch_f32_[i] = ok ? r : 0.0f;
                    out_hit[i] = ok ? 1u : 0u;
                }
            } else {
#if defined(SHOWCASE_HAS_OPENMP) && defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                for (std::int64_t i = 0; i < static_cast<std::int64_t>(N); ++i) {
                    const float* c = coeffs_aos_f32 + static_cast<std::size_t>(i) * static_cast<std::size_t>(stride);
                    float r = 0.0f;
                    const bool ok = (D == 4) ? ferrari_first_root_01_f32(c, r)
                                             : naive_bisect_first_root_01_f32(D, c, r);
                    scratch_f32_[static_cast<std::size_t>(i)] = ok ? r : 0.0f;
                    out_hit[static_cast<std::size_t>(i)] = ok ? 1u : 0u;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            timing.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            timing.kernel_ms = timing.wall_ms;
            for (std::size_t i = 0; i < N; ++i) out_t[i] = static_cast<double>(scratch_f32_[i]);
            return timing;
        }

#if defined(SHOWCASE_HAS_CUDA)
        if (cuda_ready_ && (kind == SolverKind::POLYPP_CUDA_FP32 || kind == SolverKind::POLYPP_CUDA_FP64)) {
            const bool is_f32 = (kind == SolverKind::POLYPP_CUDA_FP32);
            ensure_cuda_capacity(N, D);
            const auto t0 = std::chrono::steady_clock::now();
            float k_ms = 0.0f;

            if (is_f32) {
                const float* h_d_ptrs[17];
                for (int k = 0; k <= D; ++k) {
                    cudaMemcpyAsync(d_c_f32_[k], coeffs_soa_f32 + static_cast<std::size_t>(k) * N,
                                    N * sizeof(float), cudaMemcpyHostToDevice, stream_);
                    h_d_ptrs[k] = d_c_f32_[k];
                }
                cudaEventRecord(ev_start_, stream_);
                polypp_cuda_solve_batch_first_root_float(
                    cuda_ws_, D, N, h_d_ptrs, nullptr, nullptr, d_out_f32_, d_hit_, stream_);
                cudaEventRecord(ev_stop_, stream_);

                scratch_f32_.resize(N);
                cudaMemcpyAsync(scratch_f32_.data(), d_out_f32_, N * sizeof(float), cudaMemcpyDeviceToHost, stream_);
                cudaMemcpyAsync(out_hit.data(), d_hit_, N * sizeof(std::uint8_t), cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);
                cudaEventElapsedTime(&k_ms, ev_start_, ev_stop_);
                for (std::size_t i = 0; i < N; ++i) out_t[i] = static_cast<double>(scratch_f32_[i]);
            } else {
                const double* h_d_ptrs[17];
                for (int k = 0; k <= D; ++k) {
                    cudaMemcpyAsync(d_c_f64_[k], coeffs_soa_f64 + static_cast<std::size_t>(k) * N,
                                    N * sizeof(double), cudaMemcpyHostToDevice, stream_);
                    h_d_ptrs[k] = d_c_f64_[k];
                }
                cudaEventRecord(ev_start_, stream_);
                polypp_cuda_solve_batch_first_root_double(
                    cuda_ws_, D, N, h_d_ptrs, nullptr, nullptr, d_out_f64_, d_hit_, stream_);
                cudaEventRecord(ev_stop_, stream_);

                cudaMemcpyAsync(out_t.data(), d_out_f64_, N * sizeof(double), cudaMemcpyDeviceToHost, stream_);
                cudaMemcpyAsync(out_hit.data(), d_hit_, N * sizeof(std::uint8_t), cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);
                cudaEventElapsedTime(&k_ms, ev_start_, ev_stop_);
            }
            const auto t1 = std::chrono::steady_clock::now();
            timing.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            timing.kernel_ms = static_cast<double>(k_ms);
            return timing;
        }
#endif
        return timing;
    }

private:
    template <typename Fn>
    static void dispatch_strided_slices(std::size_t n, std::size_t min_chunk, Fn&& fn) {
        const std::size_t aligned_min = std::max<std::size_t>(8, ((min_chunk + 7u) / 8u) * 8u);
#if defined(SHOWCASE_HAS_OPENMP) && defined(_OPENMP)
        const int max_t = omp_get_max_threads();
        if (max_t <= 1 || n <= aligned_min) {
            fn(0u, n);
            return;
        }
        const std::size_t n_tasks = std::min<std::size_t>(
            static_cast<std::size_t>(max_t), (n + aligned_min - 1u) / aligned_min);
        const std::size_t chunk = (((n + n_tasks - 1u) / n_tasks + 7u) / 8u) * 8u;
        #pragma omp parallel num_threads(static_cast<int>(n_tasks))
        {
            const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
            const std::size_t s = tid * chunk;
            if (s < n) {
                fn(s, std::min(chunk, n - s));
            }
        }
#else
        const unsigned hc = std::thread::hardware_concurrency();
        const std::size_t max_t = hc > 0u ? static_cast<std::size_t>(hc) : 1u;
        if (max_t <= 1u || n <= aligned_min) {
            fn(0u, n);
            return;
        }
        const std::size_t n_tasks = std::min<std::size_t>(max_t, (n + aligned_min - 1u) / aligned_min);
        const std::size_t chunk = (((n + n_tasks - 1u) / n_tasks + 7u) / 8u) * 8u;
        std::vector<std::thread> workers;
        workers.reserve(n_tasks > 0 ? n_tasks - 1u : 0u);
        for (std::size_t tid = 1u; tid < n_tasks; ++tid) {
            const std::size_t s = tid * chunk;
            if (s >= n) break;
            const std::size_t c = std::min(chunk, n - s);
            workers.emplace_back([&, s, c]() { fn(s, c); });
        }
        fn(0u, std::min(chunk, n));
        for (auto& w : workers) w.join();
#endif
    }

    bool single_threaded_ = false;
    std::vector<float> scratch_f32_;

#if defined(SHOWCASE_HAS_CUDA)
    polypp_cuda_workspace_t* cuda_ws_ = nullptr;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t ev_start_ = nullptr;
    cudaEvent_t ev_stop_ = nullptr;
    bool cuda_ready_ = false;
    std::size_t cuda_cap_ = 0;
    float* d_c_f32_[17] = {};
    double* d_c_f64_[17] = {};
    float* d_out_f32_ = nullptr;
    double* d_out_f64_ = nullptr;
    std::uint8_t* d_hit_ = nullptr;

    void release_cuda_buffers() {
        for (int k = 0; k < 17; ++k) {
            if (d_c_f32_[k]) { cudaFree(d_c_f32_[k]); d_c_f32_[k] = nullptr; }
            if (d_c_f64_[k]) { cudaFree(d_c_f64_[k]); d_c_f64_[k] = nullptr; }
        }
        if (d_out_f32_) { cudaFree(d_out_f32_); d_out_f32_ = nullptr; }
        if (d_out_f64_) { cudaFree(d_out_f64_); d_out_f64_ = nullptr; }
        if (d_hit_) { cudaFree(d_hit_); d_hit_ = nullptr; }
        cuda_cap_ = 0;
    }

    void ensure_cuda_capacity(std::size_t N, int D) {
        if (N <= cuda_cap_ && d_c_f32_[D] != nullptr && d_c_f64_[D] != nullptr) return;
        const std::size_t cap = std::max<std::size_t>(N, std::max<std::size_t>(cuda_cap_ * 2, 262144u));
        release_cuda_buffers();
        for (int k = 0; k < 7; ++k) {
            cudaMalloc(&d_c_f32_[k], cap * sizeof(float));
            cudaMalloc(&d_c_f64_[k], cap * sizeof(double));
        }
        cudaMalloc(&d_out_f32_, cap * sizeof(float));
        cudaMalloc(&d_out_f64_, cap * sizeof(double));
        cudaMalloc(&d_hit_, cap * sizeof(std::uint8_t));
        cuda_cap_ = cap;
    }
#endif
};

} // namespace showcase
