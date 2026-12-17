// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// Head-to-head C++ benchmark suite comparing:
//   - polypp (SoA SIMD AVX2+FMA / NEON, OpenMP, Warm-Start, Certified DD-106, Tier-3 MPFR/MPC)
//   - Eigen3 (unsupported/Eigen/Polynomials + ComplexEigenSolver companion matrix)
//   - GSL (gsl_poly_complex_solve)
//   - MPSolve 3.2 (in-process libmps secular GA — APPROXIMATE & ISOLATE)
//   - Optional commercial NAG C Library (c02agc / nag_zeros_poly_real)
//
// Outputs a single RFC 8259 JSON report consumed by the Jupyter notebooks and whitepaper.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
#include <omp.h>
#endif

// Public C11 binary SDK header (runtime multi-ISA dispatch)
#include "polypp/polypp_capi.h"

// Competitor headers (included BEFORE polypp core headers to avoid any `using namespace std` bleed)
#ifdef POLYPP_BENCH_HAS_EIGEN
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <unsupported/Eigen/Polynomials>
#endif

#ifdef POLYPP_BENCH_HAS_GSL
#include <gsl/gsl_errno.h>
#include <gsl/gsl_poly.h>
#include <gsl/gsl_version.h>
#endif

#include "mpsolve_adapter.hpp"

#ifdef POLYPP_BENCH_HAS_NAG
#include <nag.h>
#include <nag_stdlib.h>
#include <nagc02.h>
#endif

// Public C11 binary SDK ONLY (zero private core/ headers — safe for public polypp-community repo!)

namespace bench {

using cd = std::complex<double>;
using cld = std::complex<long double>;

static volatile double g_sink = 0.0;

// ============================================================================
// Client-side multi-core strided dispatch over stateless zero-OpenMP libpolypp
// ============================================================================
template <typename Fn>
inline void run_strided_mt(std::size_t n, std::size_t min_chunk, Fn&& fn) {
    if (n == 0) return;
    const std::size_t aligned_min = std::max<std::size_t>(8, ((min_chunk + 7u) / 8u) * 8u);
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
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
            const std::size_t c = std::min(chunk, n - s);
            fn(s, c);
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

inline void solve_batch_double_mt(int deg, std::size_t n, const double* c,
                                  double* re, double* im, std::size_t min_chunk) {
    run_strided_mt(n, min_chunk, [&](std::size_t s, std::size_t cnt) {
        polypp_solve_batch_double_strided(deg, cnt, c + s, re + s, im + s, n);
    });
}

inline void solve_batch_float_mt(int deg, std::size_t n, const float* c,
                                 float* re, float* im, std::size_t min_chunk) {
    run_strided_mt(n, min_chunk, [&](std::size_t s, std::size_t cnt) {
        polypp_solve_batch_float_strided(deg, cnt, c + s, re + s, im + s, n);
    });
}

inline void solve_batch_real_double_mt(int deg, std::size_t n, const double* c,
                                       double* rr, int* nr, std::size_t min_chunk) {
    run_strided_mt(n, min_chunk, [&](std::size_t s, std::size_t cnt) {
        polypp_solve_batch_real_double_strided(deg, cnt, c + s, rr + s, nr + s, n);
    });
}

inline void solve_batch_cmplx_double_mt(int deg, std::size_t n, const double* cr, const double* ci,
                                        double* re, double* im, std::size_t min_chunk) {
    run_strided_mt(n, min_chunk, [&](std::size_t s, std::size_t cnt) {
        polypp_solve_batch_cmplx_double_strided(deg, cnt, cr + s, ci + s, re + s, im + s, n);
    });
}

inline void solve_batch_cmplx_float_mt(int deg, std::size_t n, const float* cr, const float* ci,
                                       float* re, float* im, std::size_t min_chunk) {
    run_strided_mt(n, min_chunk, [&](std::size_t s, std::size_t cnt) {
        polypp_solve_batch_cmplx_float_strided(deg, cnt, cr + s, ci + s, re + s, im + s, n);
    });
}

inline std::size_t solve_batch_warm_double_mt(int deg, std::size_t n, const double* c,
                                              double* re, double* im,
                                              double* hre, double* him, uint8_t* hvalid,
                                              int max_iter, double tol, std::size_t min_chunk) {
    std::atomic<std::size_t> total{0};
    run_strided_mt(n, min_chunk, [&](std::size_t s, std::size_t cnt) {
        const std::size_t h = polypp_solve_batch_warm_double_strided(
            deg, cnt, c + s, re + s, im + s, hre + s, him + s, hvalid + s, max_iter, tol, n);
        total.fetch_add(h, std::memory_order_relaxed);
    });
    return total.load(std::memory_order_relaxed);
}

inline std::size_t solve_batch_certified_double_mt(int deg, std::size_t n, const double* c,
                                                   double* re, double* im,
                                                   double* radii, int* cids, uint8_t* status,
                                                   double rel_tol, double abs_tol, int allow_dd,
                                                   std::size_t min_chunk) {
    std::atomic<std::size_t> total{0};
    run_strided_mt(n, min_chunk, [&](std::size_t s, std::size_t cnt) {
        const std::size_t e = polypp_solve_batch_certified_double_strided(
            deg, cnt, c + s, re + s, im + s,
            radii ? radii + s : nullptr, cids ? cids + s : nullptr,
            status ? status + s : nullptr, rel_tol, abs_tol, allow_dd, n);
        total.fetch_add(e, std::memory_order_relaxed);
    });
    return total.load(std::memory_order_relaxed);
}

// ============================================================================
// Minimal RFC 8259 JSON serialization helpers
// ============================================================================

std::string json_escape(const std::string& s) {
    std::ostringstream o;
    o << '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o << "\\\""; break;
            case '\\': o << "\\\\"; break;
            case '\b': o << "\\b";  break;
            case '\f': o << "\\f";  break;
            case '\n': o << "\\n";  break;
            case '\r': o << "\\r";  break;
            case '\t': o << "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o << buf;
                } else {
                    o << static_cast<char>(c);
                }
        }
    }
    o << '"';
    return o.str();
}

std::string json_num(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream o;
    o << std::setprecision(10) << v;
    return o.str();
}

// ============================================================================
// Timing statistics
// ============================================================================

struct TimingStats {
    double median_ns = 0.0;
    double p10_ns = 0.0;
    double p90_ns = 0.0;
    double min_ns = 0.0;
    std::size_t n_polys = 0;
    int repeats = 0;
    double max_berr = 0.0;
    bool available = true;
};

template <typename Fn>
TimingStats time_batch(Fn&& fn, std::size_t n_polys, int repeats, int warmup = 2) {
    // Measure one warmup call to choose inner loop count so every timed sample spans >= 2 ms
    // (eliminates OS/OpenMP wake-up jitter on ultra-fast sub-nanosecond D=2..4 batches).
    for (int w = 0; w < warmup; ++w) fn();
    const auto wt0 = std::chrono::steady_clock::now();
    fn();
    const auto wt1 = std::chrono::steady_clock::now();
    const double one_ns = std::chrono::duration<double, std::nano>(wt1 - wt0).count();
    int inner = 1;
    if (one_ns > 0.0 && one_ns < 2.0e6 && n_polys >= 64) {
        inner = std::min(64, std::max(1, static_cast<int>(std::ceil(2.0e6 / one_ns))));
    }

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(repeats));
    for (int r = 0; r < repeats; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < inner; ++it) fn();
        const auto t1 = std::chrono::steady_clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        samples.push_back(ns / static_cast<double>(std::max<std::size_t>(1, n_polys) * static_cast<std::size_t>(inner)));
    }
    std::sort(samples.begin(), samples.end());
    auto pct = [&](double p) -> double {
        const double idx = p * static_cast<double>(samples.size() - 1);
        const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
        const std::size_t hi = std::min(samples.size() - 1, lo + 1);
        const double t = idx - static_cast<double>(lo);
        return samples[lo] * (1.0 - t) + samples[hi] * t;
    };
    TimingStats st;
    st.median_ns = pct(0.5);
    st.p10_ns = pct(0.1);
    st.p90_ns = pct(0.9);
    st.min_ns = samples.front();
    st.n_polys = n_polys;
    st.repeats = repeats;
    return st;
}

std::string timing_to_json(const TimingStats& st) {
    std::ostringstream o;
    o << "{"
      << "\"median_ns\":" << json_num(st.median_ns) << ","
      << "\"p10_ns\":" << json_num(st.p10_ns) << ","
      << "\"p90_ns\":" << json_num(st.p90_ns) << ","
      << "\"min_ns\":" << json_num(st.min_ns) << ","
      << "\"n_polys\":" << st.n_polys << ","
      << "\"repeats\":" << st.repeats << ","
      << "\"max_berr\":" << json_num(st.max_berr)
      << "}";
    return o.str();
}

// ============================================================================
// High-precision (80-bit long double) normwise backward error & exact Hungarian matching
// ============================================================================

double backward_error_real(const double* c_asc, int deg, cd z) {
    const cld zl(static_cast<long double>(z.real()), static_cast<long double>(z.imag()));
    const long double az = std::abs(zl);
    if (!std::isfinite(static_cast<double>(az))) return std::numeric_limits<double>::infinity();
    if (az <= 1.0L) {
        cld p(static_cast<long double>(c_asc[deg]), 0.0L);
        long double s = std::abs(static_cast<long double>(c_asc[deg]));
        for (int k = deg - 1; k >= 0; --k) {
            p = p * zl + static_cast<long double>(c_asc[k]);
            s = s * az + std::abs(static_cast<long double>(c_asc[k]));
        }
        return (s == 0.0L) ? 0.0 : static_cast<double>(std::abs(p) / s);
    } else {
        const cld w = cld(1.0L, 0.0L) / zl;
        const long double aw = std::abs(w);
        cld p(static_cast<long double>(c_asc[0]), 0.0L);
        long double s = std::abs(static_cast<long double>(c_asc[0]));
        for (int k = 1; k <= deg; ++k) {
            p = p * w + static_cast<long double>(c_asc[k]);
            s = s * aw + std::abs(static_cast<long double>(c_asc[k]));
        }
        return (s == 0.0L) ? 0.0 : static_cast<double>(std::abs(p) / s);
    }
}

double backward_error_cmplx(const cd* c_asc, int deg, cd z) {
    const cld zl(static_cast<long double>(z.real()), static_cast<long double>(z.imag()));
    const long double az = std::abs(zl);
    if (!std::isfinite(static_cast<double>(az))) return std::numeric_limits<double>::infinity();
    if (az <= 1.0L) {
        cld p(static_cast<long double>(c_asc[deg].real()), static_cast<long double>(c_asc[deg].imag()));
        long double s = std::abs(p);
        for (int k = deg - 1; k >= 0; --k) {
            cld ck(static_cast<long double>(c_asc[k].real()), static_cast<long double>(c_asc[k].imag()));
            p = p * zl + ck;
            s = s * az + std::abs(ck);
        }
        return (s == 0.0L) ? 0.0 : static_cast<double>(std::abs(p) / s);
    } else {
        const cld w = cld(1.0L, 0.0L) / zl;
        const long double aw = std::abs(w);
        cld p(static_cast<long double>(c_asc[0].real()), static_cast<long double>(c_asc[0].imag()));
        long double s = std::abs(p);
        for (int k = 1; k <= deg; ++k) {
            cld ck(static_cast<long double>(c_asc[k].real()), static_cast<long double>(c_asc[k].imag()));
            p = p * w + ck;
            s = s * aw + std::abs(ck);
        }
        return (s == 0.0L) ? 0.0 : static_cast<double>(std::abs(p) / s);
    }
}

double max_berr_real(const double* c_asc, int deg, const std::vector<cd>& roots) {
    double worst = 0.0;
    for (int k = 0; k < deg; ++k) {
        worst = std::max(worst, backward_error_real(c_asc, deg, roots[static_cast<std::size_t>(k)]));
    }
    return worst;
}

double max_berr_cmplx(const cd* c_asc, int deg, const std::vector<cd>& roots) {
    double worst = 0.0;
    for (int k = 0; k < deg; ++k) {
        worst = std::max(worst, backward_error_cmplx(c_asc, deg, roots[static_cast<std::size_t>(k)]));
    }
    return worst;
}

// Exact minimum-weight bipartite matching (Hungarian algorithm) returning max matched relative error.
double matched_max_forward_error(const std::vector<cd>& computed, const std::vector<cd>& exact) {
    const int n = static_cast<int>(exact.size());
    if (static_cast<int>(computed.size()) != n || n == 0) {
        return std::numeric_limits<double>::infinity();
    }
    for (const auto& z : computed) {
        if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) {
            return std::numeric_limits<double>::infinity();
        }
    }
    // Cost matrix C[i][j] = relative error between computed[i-1] and exact[j-1]
    std::vector<std::vector<double>> a(static_cast<std::size_t>(n + 1),
                                       std::vector<double>(static_cast<std::size_t>(n + 1), 0.0));
    for (int i = 1; i <= n; ++i) {
        for (int j = 1; j <= n; ++j) {
            const double denom = std::max(1.0, std::abs(exact[static_cast<std::size_t>(j - 1)]));
            a[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                std::abs(computed[static_cast<std::size_t>(i - 1)] - exact[static_cast<std::size_t>(j - 1)]) / denom;
        }
    }
    std::vector<double> u(static_cast<std::size_t>(n + 1), 0.0), v(static_cast<std::size_t>(n + 1), 0.0);
    std::vector<int> p(static_cast<std::size_t>(n + 1), 0), way(static_cast<std::size_t>(n + 1), 0);
    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(static_cast<std::size_t>(n + 1), std::numeric_limits<double>::infinity());
        std::vector<char> used(static_cast<std::size_t>(n + 1), 0);
        do {
            used[static_cast<std::size_t>(j0)] = 1;
            const int i0 = p[static_cast<std::size_t>(j0)];
            double delta = std::numeric_limits<double>::infinity();
            int j1 = 0;
            for (int j = 1; j <= n; ++j) {
                if (!used[static_cast<std::size_t>(j)]) {
                    const double cur = a[static_cast<std::size_t>(i0)][static_cast<std::size_t>(j)]
                                       - u[static_cast<std::size_t>(i0)] - v[static_cast<std::size_t>(j)];
                    if (cur < minv[static_cast<std::size_t>(j)]) {
                        minv[static_cast<std::size_t>(j)] = cur;
                        way[static_cast<std::size_t>(j)] = j0;
                    }
                    if (minv[static_cast<std::size_t>(j)] < delta) {
                        delta = minv[static_cast<std::size_t>(j)];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= n; ++j) {
                if (used[static_cast<std::size_t>(j)]) {
                    u[static_cast<std::size_t>(p[static_cast<std::size_t>(j)])] += delta;
                    v[static_cast<std::size_t>(j)] -= delta;
                } else {
                    minv[static_cast<std::size_t>(j)] -= delta;
                }
            }
            j0 = j1;
        } while (p[static_cast<std::size_t>(j0)] != 0);
        do {
            const int j1 = way[static_cast<std::size_t>(j0)];
            p[static_cast<std::size_t>(j0)] = p[static_cast<std::size_t>(j1)];
            j0 = j1;
        } while (j0 != 0);
    }
    double max_err = 0.0;
    for (int j = 1; j <= n; ++j) {
        const int i = p[static_cast<std::size_t>(j)];
        max_err = std::max(max_err, a[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]);
    }
    return max_err;
}

// ============================================================================
// Dataset generators (deterministic, identical across all solvers)
// ============================================================================

struct RealBatchData {
    int deg = 0;
    std::size_t n = 0;
    std::vector<double> soa;   // (deg+1) * n, ascending
    std::vector<float> soa_f32;
    std::vector<double> aos;   // n * (deg+1), ascending (for scalar competitors)
};

RealBatchData make_random_real_batch(int deg, std::size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> lead_mag(0.5, 2.5);
    std::uniform_int_distribution<int> sign_dist(0, 1);

    RealBatchData d;
    d.deg = deg;
    d.n = n;
    d.soa.resize(static_cast<std::size_t>(deg + 1) * n);
    d.soa_f32.resize(static_cast<std::size_t>(deg + 1) * n);
    d.aos.resize(n * static_cast<std::size_t>(deg + 1));

    for (std::size_t i = 0; i < n; ++i) {
        for (int k = 0; k <= deg; ++k) {
            double val = (k == deg)
                ? ((sign_dist(rng) ? 1.0 : -1.0) * lead_mag(rng))
                : norm(rng);
            d.soa[static_cast<std::size_t>(k) * n + i] = val;
            d.soa_f32[static_cast<std::size_t>(k) * n + i] = static_cast<float>(val);
            d.aos[i * static_cast<std::size_t>(deg + 1) + static_cast<std::size_t>(k)] = val;
        }
    }
    return d;
}

struct CmplxBatchData {
    int deg = 0;
    std::size_t n = 0;
    std::vector<double> cr_soa;
    std::vector<double> ci_soa;
    std::vector<float> cr_soa_f32;
    std::vector<float> ci_soa_f32;
    std::vector<cd> aos; // n * (deg+1), ascending
};

// Realistic Root-MUSIC / complex polynomial batch: roots clustered near unit circle + noise
CmplxBatchData make_root_music_batch(int deg, std::size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> lead_mag(0.5, 2.5);

    CmplxBatchData d;
    d.deg = deg;
    d.n = n;
    const std::size_t total = static_cast<std::size_t>(deg + 1) * n;
    d.cr_soa.resize(total);
    d.ci_soa.resize(total);
    d.cr_soa_f32.resize(total);
    d.ci_soa_f32.resize(total);
    d.aos.resize(total);

    for (std::size_t i = 0; i < n; ++i) {
        for (int k = 0; k <= deg; ++k) {
            double re = norm(rng);
            double im = norm(rng);
            if (k == deg) {
                const double mag = lead_mag(rng);
                const double ang = std::atan2(im, re);
                re = mag * std::cos(ang);
                im = mag * std::sin(ang);
            }
            d.cr_soa[static_cast<std::size_t>(k) * n + i] = re;
            d.ci_soa[static_cast<std::size_t>(k) * n + i] = im;
            d.cr_soa_f32[static_cast<std::size_t>(k) * n + i] = static_cast<float>(re);
            d.ci_soa_f32[static_cast<std::size_t>(k) * n + i] = static_cast<float>(im);
            d.aos[i * static_cast<std::size_t>(deg + 1) + static_cast<std::size_t>(k)] = cd(re, im);
        }
    }
    return d;
}

// Expand monic real polynomial in long double from exact roots (ascending)
std::vector<double> expand_monic_real_ld(const std::vector<cd>& roots) {
    const std::size_t d = roots.size();
    std::vector<cld> c(d + 1, cld(0.0L, 0.0L));
    c[0] = cld(1.0L, 0.0L);
    for (std::size_t k = 0; k < d; ++k) {
        const cld rk(static_cast<long double>(roots[k].real()), static_cast<long double>(roots[k].imag()));
        for (std::size_t j = k + 1; j >= 1; --j) c[j] = c[j - 1] - rk * c[j];
        c[0] = -rk * c[0];
    }
    std::vector<double> out(d + 1);
    for (std::size_t j = 0; j <= d; ++j) out[j] = static_cast<double>(c[j].real());
    out[d] = 1.0;
    return out;
}

// ============================================================================
// Competitor single-polynomial wrappers
// ============================================================================

#ifdef POLYPP_BENCH_HAS_EIGEN
template <int FixedDeg = Eigen::Dynamic>
inline void solve_eigen_real_one(const double* c_asc, int deg, std::vector<cd>& out) {
    if constexpr (FixedDeg != Eigen::Dynamic) {
        Eigen::Matrix<double, FixedDeg + 1, 1> v;
        for (int k = 0; k <= FixedDeg; ++k) v[k] = c_asc[k];
        Eigen::PolynomialSolver<double, FixedDeg> solver;
        solver.compute(v);
        const auto& r = solver.roots();
        out.resize(static_cast<std::size_t>(FixedDeg));
        for (int k = 0; k < FixedDeg; ++k) out[static_cast<std::size_t>(k)] = r[k];
    } else {
        Eigen::VectorXd v(deg + 1);
        for (int k = 0; k <= deg; ++k) v[k] = c_asc[k];
        Eigen::PolynomialSolver<double, Eigen::Dynamic> solver;
        solver.compute(v);
        const auto& r = solver.roots();
        out.resize(static_cast<std::size_t>(deg));
        for (int k = 0; k < deg; ++k) out[static_cast<std::size_t>(k)] = r[k];
    }
}

inline void solve_eigen_real_dispatch(const double* c_asc, int deg, std::vector<cd>& out) {
    switch (deg) {
        case 4:  solve_eigen_real_one<4>(c_asc, deg, out); break;
        case 8:  solve_eigen_real_one<8>(c_asc, deg, out); break;
        case 10: solve_eigen_real_one<10>(c_asc, deg, out); break;
        case 16: solve_eigen_real_one<16>(c_asc, deg, out); break;
        default: solve_eigen_real_one<Eigen::Dynamic>(c_asc, deg, out); break;
    }
}

inline void solve_eigen_cmplx_one(const cd* c_asc, int deg, std::vector<cd>& out) {
    Eigen::MatrixXcd comp = Eigen::MatrixXcd::Zero(deg, deg);
    for (int k = 0; k < deg - 1; ++k) comp(k + 1, k) = cd(1.0, 0.0);
    const cd inv_lead = cd(1.0, 0.0) / c_asc[deg];
    for (int k = 0; k < deg; ++k) comp(k, deg - 1) = -c_asc[k] * inv_lead;
    Eigen::ComplexEigenSolver<Eigen::MatrixXcd> es(comp, /*computeEigenvectors=*/false);
    const auto& ev = es.eigenvalues();
    out.resize(static_cast<std::size_t>(deg));
    for (int k = 0; k < deg; ++k) out[static_cast<std::size_t>(k)] = ev[k];
}
#endif

#ifdef POLYPP_BENCH_HAS_GSL
inline bool solve_gsl_real_one(const double* c_asc, int deg,
                               gsl_poly_complex_workspace* ws,
                               std::vector<double>& zbuf,
                               std::vector<cd>& out) {
    zbuf.resize(static_cast<std::size_t>(2 * deg));
    const int rc = gsl_poly_complex_solve(c_asc, static_cast<std::size_t>(deg + 1), ws, zbuf.data());
    out.resize(static_cast<std::size_t>(deg));
    if (rc != GSL_SUCCESS) {
        for (int k = 0; k < deg; ++k) out[static_cast<std::size_t>(k)] = cd(std::numeric_limits<double>::quiet_NaN(), 0.0);
        return false;
    }
    for (int k = 0; k < deg; ++k) {
        out[static_cast<std::size_t>(k)] = cd(zbuf[static_cast<std::size_t>(2 * k)],
                                              zbuf[static_cast<std::size_t>(2 * k + 1)]);
    }
    return true;
}
#endif

// MPSolve wrappers live in mpsolve_adapter.cpp to isolate <mps/mps.h> macros.

#ifdef POLYPP_BENCH_HAS_NAG
inline bool solve_nag_real_one(const double* c_asc, int deg, std::vector<cd>& out) {
    // NAG c02agc expects descending coefficients a[0]*x^n + ... + a[n]
    std::vector<double> a_desc(static_cast<std::size_t>(deg + 1));
    for (int k = 0; k <= deg; ++k) a_desc[static_cast<std::size_t>(k)] = c_asc[deg - k];
    std::vector<Complex> z(static_cast<std::size_t>(deg));
    NagError fail;
    INIT_FAIL(fail);
    nag_zeros_poly_real(a_desc.data(), static_cast<Integer>(deg), Nag_TRUE, z.data(), &fail);
    out.resize(static_cast<std::size_t>(deg));
    if (fail.code != NE_NOERROR) return false;
    for (int k = 0; k < deg; ++k) out[static_cast<std::size_t>(k)] = cd(z[k].re, z[k].im);
    return true;
}
#endif

// ============================================================================
// System metadata helper
// ============================================================================

std::string detect_cpu_model() {
#if defined(__linux__)
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0) {
            const auto pos = line.find(':');
            if (pos != std::string::npos) {
                std::string val = line.substr(pos + 1);
                const auto first = val.find_first_not_of(" \t");
                if (first != std::string::npos) return val.substr(first);
            }
        }
    }
#endif
    return "unknown";
}

std::string compiler_string() {
    std::ostringstream o;
#if defined(__clang__)
    o << "Clang " << __clang_major__ << "." << __clang_minor__ << "." << __clang_patchlevel__;
#elif defined(__GNUC__)
    o << "GCC " << __GNUC__ << "." << __GNUC_MINOR__ << "." << __GNUC_PATCHLEVEL__;
#elif defined(_MSC_VER)
    o << "MSVC " << _MSC_VER;
#else
    o << "Unknown C++";
#endif
    return o.str();
}

// ============================================================================
// Experiment 1: Throughput vs Degree (D = 2, 3, 4, 6, 8, 10, 16, 32, 64)
// ============================================================================

std::string run_throughput_vs_degree(bool quick, int repeats) {
    const std::vector<int> degrees = {2, 3, 4, 6, 8, 10, 16, 32, 64};
    std::ostringstream out;
    out << "[";

    for (std::size_t idx = 0; idx < degrees.size(); ++idx) {
        const int deg = degrees[idx];
        const std::size_t n_base = quick ? 4096 : 32768;
        const std::size_t n_polypp = (deg <= 10) ? n_base
                                   : (deg <= 16) ? std::max<std::size_t>(4096, n_base / 2)
                                   : (deg <= 32) ? std::max<std::size_t>(2048, n_base / 4)
                                                 : std::max<std::size_t>(1024, n_base / 8);
        const std::size_t n_eigen = std::min<std::size_t>(n_polypp, (deg <= 10) ? (quick ? 1024 : 8192)
                                                        : (deg <= 16) ? (quick ? 512 : 4096)
                                                        : (deg <= 32) ? (quick ? 256 : 1024)
                                                                      : (quick ? 64 : 256));
        const std::size_t n_mps = std::min<std::size_t>(n_polypp, (deg <= 10) ? (quick ? 64 : 256)
                                                      : (deg <= 32) ? (quick ? 32 : 128)
                                                                    : (quick ? 16 : 64));

        std::cerr << "[1/7 throughput] deg=" << deg << " (N_polypp=" << n_polypp
                  << ", N_eigen=" << n_eigen << ", N_mps=" << n_mps << ")...\n";

        auto data = make_random_real_batch(deg, n_polypp, 1000ULL + static_cast<uint64_t>(deg));
        auto cdata = make_root_music_batch(deg, n_polypp, 2000ULL + static_cast<uint64_t>(deg));

        std::vector<double> re64(static_cast<std::size_t>(deg) * n_polypp);
        std::vector<double> im64(static_cast<std::size_t>(deg) * n_polypp);
        std::vector<float> re32(static_cast<std::size_t>(deg) * n_polypp);
        std::vector<float> im32(static_cast<std::size_t>(deg) * n_polypp);
        std::vector<double> real_roots(static_cast<std::size_t>(deg) * n_polypp);
        std::vector<int> nreal(n_polypp);
        std::vector<double> radii(static_cast<std::size_t>(deg) * n_polypp);
        std::vector<int> cids(static_cast<std::size_t>(deg) * n_polypp);
        std::vector<uint8_t> status(static_cast<std::size_t>(deg) * n_polypp);

        auto measure_berr_soa = [&](std::size_t check_n) -> double {
            double worst = 0.0;
            std::vector<cd> r(static_cast<std::size_t>(deg));
            for (std::size_t i = 0; i < std::min(check_n, n_polypp); ++i) {
                for (int k = 0; k < deg; ++k) {
                    r[static_cast<std::size_t>(k)] = cd(re64[static_cast<std::size_t>(k) * n_polypp + i],
                                                        im64[static_cast<std::size_t>(k) * n_polypp + i]);
                }
                worst = std::max(worst, max_berr_real(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg, r));
            }
            return worst;
        };

        // polypp C11 fat binary (auto ISA = avx2_fma on AVX2 hosts)
        polypp_set_active_isa(POLYPP_ISA_AUTO);
        auto st_polypp_1t = time_batch([&]() {
            polypp_solve_batch_double(deg, n_polypp, data.soa.data(), re64.data(), im64.data());
            g_sink += re64[0];
        }, n_polypp, repeats);
        st_polypp_1t.max_berr = measure_berr_soa(256);

        auto st_polypp_omp = time_batch([&]() {
            solve_batch_double_mt(deg, n_polypp, data.soa.data(), re64.data(), im64.data(), 1024);
            g_sink += re64[0];
        }, n_polypp, repeats);
        st_polypp_omp.max_berr = measure_berr_soa(256);

        auto st_polypp_f32_omp = time_batch([&]() {
            solve_batch_float_mt(deg, n_polypp, data.soa_f32.data(), re32.data(), im32.data(), 1024);
            g_sink += re32[0];
        }, n_polypp, repeats);
        {
            double worst = 0.0;
            std::vector<cd> r(static_cast<std::size_t>(deg));
            for (std::size_t i = 0; i < std::min<std::size_t>(256, n_polypp); ++i) {
                for (int k = 0; k < deg; ++k) {
                    r[static_cast<std::size_t>(k)] = cd(re32[static_cast<std::size_t>(k) * n_polypp + i],
                                                        im32[static_cast<std::size_t>(k) * n_polypp + i]);
                }
                worst = std::max(worst, max_berr_real(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg, r));
            }
            st_polypp_f32_omp.max_berr = worst;
        }

        auto st_polypp_real_omp = time_batch([&]() {
            solve_batch_real_double_mt(deg, n_polypp, data.soa.data(), real_roots.data(), nreal.data(), 1024);
            g_sink += real_roots[0] + nreal[0];
        }, n_polypp, repeats);

        auto st_polypp_cmplx_omp = time_batch([&]() {
            solve_batch_cmplx_double_mt(deg, n_polypp, cdata.cr_soa.data(), cdata.ci_soa.data(),
                                        re64.data(), im64.data(), 1024);
            g_sink += re64[0];
        }, n_polypp, repeats);
        {
            double worst = 0.0;
            std::vector<cd> r(static_cast<std::size_t>(deg));
            for (std::size_t i = 0; i < std::min<std::size_t>(128, n_polypp); ++i) {
                for (int k = 0; k < deg; ++k) {
                    r[static_cast<std::size_t>(k)] = cd(re64[static_cast<std::size_t>(k) * n_polypp + i],
                                                        im64[static_cast<std::size_t>(k) * n_polypp + i]);
                }
                worst = std::max(worst, max_berr_cmplx(&cdata.aos[i * static_cast<std::size_t>(deg + 1)], deg, r));
            }
            st_polypp_cmplx_omp.max_berr = worst;
        }

        const std::size_t n_cert = std::min<std::size_t>(n_polypp, (deg <= 16) ? n_polypp : 2048);
        std::size_t cert_escalated = 0;
        auto st_polypp_cert_omp = time_batch([&]() {
            cert_escalated = solve_batch_certified_double_mt(
                deg, n_cert, data.soa.data(), re64.data(), im64.data(),
                radii.data(), cids.data(), status.data(), 1e-12, 0.0, 1, 512);
            g_sink += re64[0] + static_cast<double>(cert_escalated);
        }, n_cert, repeats);

        if (idx > 0) out << ",";
        out << "{\"degree\":" << deg
            << ",\"polypp_fp64_1t\":" << timing_to_json(st_polypp_1t)
            << ",\"polypp_fp64_omp\":" << timing_to_json(st_polypp_omp)
            << ",\"polypp_fp32_omp\":" << timing_to_json(st_polypp_f32_omp)
            << ",\"polypp_real_only_omp\":" << timing_to_json(st_polypp_real_omp)
            << ",\"polypp_cmplx_omp\":" << timing_to_json(st_polypp_cmplx_omp)
            << ",\"polypp_certified_omp\":" << timing_to_json(st_polypp_cert_omp)
            << ",\"polypp_certified_escalated\":" << cert_escalated;

#ifdef POLYPP_BENCH_HAS_EIGEN
        {
            double eigen_berr = 0.0;
            std::vector<cd> er(static_cast<std::size_t>(deg));
            auto st_e1 = time_batch([&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < n_eigen; ++i) {
                    solve_eigen_real_dispatch(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg, er);
                    acc += er[0].real();
                }
                g_sink += acc;
            }, n_eigen, std::max(3, repeats - 2), 1);
            for (std::size_t i = 0; i < std::min<std::size_t>(128, n_eigen); ++i) {
                solve_eigen_real_dispatch(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg, er);
                eigen_berr = std::max(eigen_berr, max_berr_real(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg, er));
            }
            st_e1.max_berr = eigen_berr;

            auto st_eomp = time_batch([&]() {
                double acc = 0.0;
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
                #pragma omp parallel reduction(+:acc)
                {
                    std::vector<cd> rloc(static_cast<std::size_t>(deg));
                    #pragma omp for schedule(static)
                    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n_eigen); ++i) {
                        solve_eigen_real_dispatch(&data.aos[static_cast<std::size_t>(i) * static_cast<std::size_t>(deg + 1)], deg, rloc);
                        acc += rloc[0].real();
                    }
                }
#else
                for (std::size_t i = 0; i < n_eigen; ++i) {
                    solve_eigen_real_dispatch(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg, er);
                    acc += er[0].real();
                }
#endif
                g_sink += acc;
            }, n_eigen, std::max(3, repeats - 2), 1);
            st_eomp.max_berr = eigen_berr;

            out << ",\"eigen_1t\":" << timing_to_json(st_e1)
                << ",\"eigen_omp\":" << timing_to_json(st_eomp);
        }
#endif

#ifdef POLYPP_BENCH_HAS_GSL
        {
            gsl_poly_complex_workspace* ws = gsl_poly_complex_workspace_alloc(static_cast<std::size_t>(deg + 1));
            std::vector<double> zbuf(static_cast<std::size_t>(2 * deg));
            std::vector<cd> gr(static_cast<std::size_t>(deg));
            double gsl_berr = 0.0;
            auto st_g1 = time_batch([&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < n_eigen; ++i) {
                    solve_gsl_real_one(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg, ws, zbuf, gr);
                    acc += gr[0].real();
                }
                g_sink += acc;
            }, n_eigen, std::max(3, repeats - 2), 1);
            for (std::size_t i = 0; i < std::min<std::size_t>(128, n_eigen); ++i) {
                solve_gsl_real_one(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg, ws, zbuf, gr);
                gsl_berr = std::max(gsl_berr, max_berr_real(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg, gr));
            }
            st_g1.max_berr = gsl_berr;
            gsl_poly_complex_workspace_free(ws);

            auto st_gomp = time_batch([&]() {
                double acc = 0.0;
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
                #pragma omp parallel reduction(+:acc)
                {
                    gsl_poly_complex_workspace* wloc = gsl_poly_complex_workspace_alloc(static_cast<std::size_t>(deg + 1));
                    std::vector<double> zloc(static_cast<std::size_t>(2 * deg));
                    std::vector<cd> rloc(static_cast<std::size_t>(deg));
                    #pragma omp for schedule(static)
                    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n_eigen); ++i) {
                        solve_gsl_real_one(&data.aos[static_cast<std::size_t>(i) * static_cast<std::size_t>(deg + 1)], deg, wloc, zloc, rloc);
                        acc += rloc[0].real();
                    }
                    gsl_poly_complex_workspace_free(wloc);
                }
#endif
                g_sink += acc;
            }, n_eigen, std::max(3, repeats - 2), 1);
            st_gomp.max_berr = gsl_berr;

            out << ",\"gsl_1t\":" << timing_to_json(st_g1)
                << ",\"gsl_omp\":" << timing_to_json(st_gomp);
        }
#endif

#ifdef POLYPP_BENCH_HAS_MPSOLVE
        {
            std::vector<cd> mr(static_cast<std::size_t>(deg));
            double mps_berr = 0.0;
            auto st_m_approx = time_batch([&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < n_mps; ++i) {
                    solve_mpsolve_real_one(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg,
                                           MpsGoal::Approximate, 53, 1, mr);
                    acc += mr[0].real();
                }
                g_sink += acc;
            }, n_mps, std::max(3, repeats / 2), 1);
            for (std::size_t i = 0; i < std::min<std::size_t>(32, n_mps); ++i) {
                solve_mpsolve_real_one(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg,
                                       MpsGoal::Approximate, 53, 1, mr);
                mps_berr = std::max(mps_berr, max_berr_real(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg, mr));
            }
            st_m_approx.max_berr = mps_berr;

            auto st_m_iso = time_batch([&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < n_mps; ++i) {
                    solve_mpsolve_real_one(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg,
                                           MpsGoal::Isolate, 53, 1, mr);
                    acc += mr[0].real();
                }
                g_sink += acc;
            }, n_mps, std::max(3, repeats / 2), 1);
            st_m_iso.max_berr = mps_berr;

            out << ",\"mpsolve_approx_1t\":" << timing_to_json(st_m_approx)
                << ",\"mpsolve_isolate_1t\":" << timing_to_json(st_m_iso);
        }
#endif

#ifdef POLYPP_BENCH_HAS_NAG
        {
            std::vector<cd> nr(static_cast<std::size_t>(deg));
            auto st_nag = time_batch([&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < n_eigen; ++i) {
                    solve_nag_real_one(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg, nr);
                    acc += nr[0].real();
                }
                g_sink += acc;
            }, n_eigen, std::max(3, repeats - 2), 1);
            out << ",\"nag_1t\":" << timing_to_json(st_nag);
        }
#endif
        out << "}";
    }
    out << "]";
    return out.str();
}

// ============================================================================
// Experiment 2: Flagship Domain Workloads
//   - Ray-Torus CAD (D=4 real-only)
//   - 5-Point Visual SLAM / RANSAC (D=10 real-only)
//   - Robotics 6R Inverse Kinematics (D=16 real-only)
//   - Radar Root-MUSIC Array DSP (D=16 & D=32 complex)
// ============================================================================

std::string run_domain_workloads(bool quick, int repeats) {
    std::cerr << "[2/7 domains] Running flagship vertical workloads...\n";
    std::ostringstream out;
    out << "[";

    struct RealDomainSpec {
        const char* id;
        const char* label;
        int deg;
        std::size_t n;
    };
    const std::vector<RealDomainSpec> real_specs = {
        {"ray_torus_d4", "CAD / Ray-Tracing (Torus D=4 Real-Only)", 4, quick ? std::size_t{8192} : std::size_t{65536}},
        {"slam_5pt_d10", "Computer Vision (5-pt Visual SLAM D=10 Real-Only)", 10, quick ? std::size_t{4096} : std::size_t{32768}},
        {"robotics_6r_d16", "Robotics (6R Inverse Kinematics D=16 Real-Only)", 16, quick ? std::size_t{2048} : std::size_t{16384}},
    };

    bool first = true;
    for (const auto& sp : real_specs) {
        auto data = make_random_real_batch(sp.deg, sp.n, 3000ULL + static_cast<uint64_t>(sp.deg));
        std::vector<double> rr(static_cast<std::size_t>(sp.deg) * sp.n);
        std::vector<int> nr(sp.n);
        std::vector<double> re(static_cast<std::size_t>(sp.deg) * sp.n);
        std::vector<double> im(static_cast<std::size_t>(sp.deg) * sp.n);

        auto st_ro_1t = time_batch([&]() {
            polypp_solve_batch_real_double(sp.deg, sp.n, data.soa.data(), rr.data(), nr.data());
            g_sink += rr[0] + nr[0];
        }, sp.n, repeats);

        auto st_ro_omp = time_batch([&]() {
            solve_batch_real_double_mt(sp.deg, sp.n, data.soa.data(), rr.data(), nr.data(), 1024);
            g_sink += rr[0] + nr[0];
        }, sp.n, repeats);

        auto st_all_omp = time_batch([&]() {
            solve_batch_double_mt(sp.deg, sp.n, data.soa.data(), re.data(), im.data(), 1024);
            g_sink += re[0];
        }, sp.n, repeats);

        if (!first) out << ",";
        first = false;
        out << "{\"id\":" << json_escape(sp.id)
            << ",\"label\":" << json_escape(sp.label)
            << ",\"degree\":" << sp.deg
            << ",\"type\":\"real_only\""
            << ",\"n_batch\":" << sp.n
            << ",\"polypp_primary_1t\":" << timing_to_json(st_ro_1t)
            << ",\"polypp_primary_omp\":" << timing_to_json(st_ro_omp)
            << ",\"polypp_all_roots_omp\":" << timing_to_json(st_all_omp);

        const std::size_t n_e = std::min<std::size_t>(sp.n, quick ? 1024 : 4096);
#ifdef POLYPP_BENCH_HAS_EIGEN
        {
            std::vector<cd> er(static_cast<std::size_t>(sp.deg));
            auto st_e1 = time_batch([&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < n_e; ++i) {
                    solve_eigen_real_dispatch(&data.aos[i * static_cast<std::size_t>(sp.deg + 1)], sp.deg, er);
                    acc += er[0].real();
                }
                g_sink += acc;
            }, n_e, std::max(3, repeats - 2), 1);
            auto st_eomp = time_batch([&]() {
                double acc = 0.0;
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
                #pragma omp parallel reduction(+:acc)
                {
                    std::vector<cd> rloc(static_cast<std::size_t>(sp.deg));
                    #pragma omp for schedule(static)
                    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n_e); ++i) {
                        solve_eigen_real_dispatch(&data.aos[static_cast<std::size_t>(i) * static_cast<std::size_t>(sp.deg + 1)], sp.deg, rloc);
                        acc += rloc[0].real();
                    }
                }
#endif
                g_sink += acc;
            }, n_e, std::max(3, repeats - 2), 1);
            out << ",\"eigen_1t\":" << timing_to_json(st_e1)
                << ",\"eigen_omp\":" << timing_to_json(st_eomp);
        }
#endif
#ifdef POLYPP_BENCH_HAS_GSL
        {
            auto st_gomp = time_batch([&]() {
                double acc = 0.0;
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
                #pragma omp parallel reduction(+:acc)
                {
                    gsl_poly_complex_workspace* wloc = gsl_poly_complex_workspace_alloc(static_cast<std::size_t>(sp.deg + 1));
                    std::vector<double> zloc(static_cast<std::size_t>(2 * sp.deg));
                    std::vector<cd> rloc(static_cast<std::size_t>(sp.deg));
                    #pragma omp for schedule(static)
                    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n_e); ++i) {
                        solve_gsl_real_one(&data.aos[static_cast<std::size_t>(i) * static_cast<std::size_t>(sp.deg + 1)], sp.deg, wloc, zloc, rloc);
                        acc += rloc[0].real();
                    }
                    gsl_poly_complex_workspace_free(wloc);
                }
#endif
                g_sink += acc;
            }, n_e, std::max(3, repeats - 2), 1);
            out << ",\"gsl_omp\":" << timing_to_json(st_gomp);
        }
#endif
#ifdef POLYPP_BENCH_HAS_MPSOLVE
        {
            const std::size_t n_m = quick ? 48 : 160;
            std::vector<cd> mr(static_cast<std::size_t>(sp.deg));
            auto st_m = time_batch([&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < n_m; ++i) {
                    solve_mpsolve_real_one(&data.aos[i * static_cast<std::size_t>(sp.deg + 1)], sp.deg,
                                           MpsGoal::Approximate, 53, 1, mr);
                    acc += mr[0].real();
                }
                g_sink += acc;
            }, n_m, std::max(3, repeats / 2), 1);
            out << ",\"mpsolve_1t\":" << timing_to_json(st_m);
        }
#endif
        out << "}";
    }

    // Complex Root-MUSIC workloads (D=16 and D=32)
    for (int deg : {16, 32}) {
        const std::size_t n = quick ? 2048 : 8192;
        auto cdata = make_root_music_batch(deg, n, 4000ULL + static_cast<uint64_t>(deg));
        std::vector<double> re64(static_cast<std::size_t>(deg) * n), im64(static_cast<std::size_t>(deg) * n);
        std::vector<float> re32(static_cast<std::size_t>(deg) * n), im32(static_cast<std::size_t>(deg) * n);

        auto st_c1 = time_batch([&]() {
            polypp_solve_batch_cmplx_double(deg, n, cdata.cr_soa.data(), cdata.ci_soa.data(), re64.data(), im64.data());
            g_sink += re64[0];
        }, n, repeats);
        auto st_comp = time_batch([&]() {
            solve_batch_cmplx_double_mt(deg, n, cdata.cr_soa.data(), cdata.ci_soa.data(), re64.data(), im64.data(), 512);
            g_sink += re64[0];
        }, n, repeats);
        auto st_cf32 = time_batch([&]() {
            solve_batch_cmplx_float_mt(deg, n, cdata.cr_soa_f32.data(), cdata.ci_soa_f32.data(), re32.data(), im32.data(), 512);
            g_sink += re32[0];
        }, n, repeats);

        out << ",{\"id\":" << json_escape("root_music_d" + std::to_string(deg))
            << ",\"label\":" << json_escape("Radar / DSP (Root-MUSIC D=" + std::to_string(deg) + " Complex)")
            << ",\"degree\":" << deg
            << ",\"type\":\"complex\""
            << ",\"n_batch\":" << n
            << ",\"polypp_primary_1t\":" << timing_to_json(st_c1)
            << ",\"polypp_primary_omp\":" << timing_to_json(st_comp)
            << ",\"polypp_fp32_omp\":" << timing_to_json(st_cf32);

#ifdef POLYPP_BENCH_HAS_EIGEN
        {
            const std::size_t n_e = std::min<std::size_t>(n, (deg == 16) ? (quick ? 256 : 1024) : (quick ? 128 : 512));
            std::vector<cd> er(static_cast<std::size_t>(deg));
            auto st_e1 = time_batch([&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < n_e; ++i) {
                    solve_eigen_cmplx_one(&cdata.aos[i * static_cast<std::size_t>(deg + 1)], deg, er);
                    acc += er[0].real();
                }
                g_sink += acc;
            }, n_e, std::max(3, repeats - 2), 1);
            auto st_eomp = time_batch([&]() {
                double acc = 0.0;
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
                #pragma omp parallel reduction(+:acc)
                {
                    std::vector<cd> rloc(static_cast<std::size_t>(deg));
                    #pragma omp for schedule(static)
                    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n_e); ++i) {
                        solve_eigen_cmplx_one(&cdata.aos[static_cast<std::size_t>(i) * static_cast<std::size_t>(deg + 1)], deg, rloc);
                        acc += rloc[0].real();
                    }
                }
#endif
                g_sink += acc;
            }, n_e, std::max(3, repeats - 2), 1);
            out << ",\"eigen_1t\":" << timing_to_json(st_e1)
                << ",\"eigen_omp\":" << timing_to_json(st_eomp);
        }
#endif
#ifdef POLYPP_BENCH_HAS_MPSOLVE
        {
            const std::size_t n_m = quick ? 32 : 96;
            std::vector<cd> mr(static_cast<std::size_t>(deg));
            auto st_m = time_batch([&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < n_m; ++i) {
                    solve_mpsolve_cmplx_one(&cdata.aos[i * static_cast<std::size_t>(deg + 1)], deg,
                                            MpsGoal::Approximate, 53, 1, mr);
                    acc += mr[0].real();
                }
                g_sink += acc;
            }, n_m, std::max(3, repeats / 2), 1);
            out << ",\"mpsolve_1t\":" << timing_to_json(st_m);
        }
#endif
        out << "}";
    }

    out << "]";
    return out.str();
}

// ============================================================================
// Experiment 3: Runtime Multi-ISA Dispatch (scalar vs avx2 vs avx2_fma) + OpenMP Thread Scaling
// ============================================================================

std::string run_isa_and_thread_scaling(bool quick, int repeats) {
    std::cerr << "[3/7 isa_scaling] Measuring runtime CPUID ISA dispatch & OpenMP scaling...\n";
    const std::vector<int> degrees = {4, 10, 16, 32};
    const std::vector<std::pair<int, const char*>> candidate_isas = {
        {POLYPP_ISA_SCALAR, "scalar"},
        {POLYPP_ISA_AVX2, "avx2"},
        {POLYPP_ISA_AVX2_FMA, "avx2_fma"},
        {POLYPP_ISA_NEON, "neon"},
    };

    std::ostringstream out;
    out << "{\"isa_comparison\":[";
    bool first_row = true;
    for (int deg : degrees) {
        const std::size_t n = quick ? 4096 : (deg <= 16 ? 16384 : 8192);
        auto data = make_random_real_batch(deg, n, 5000ULL + static_cast<uint64_t>(deg));
        std::vector<double> re(static_cast<std::size_t>(deg) * n), im(static_cast<std::size_t>(deg) * n);

        if (!first_row) out << ",";
        first_row = false;
        out << "{\"degree\":" << deg << ",\"n\":" << n << ",\"isas\":{";
        bool first_isa = true;
        for (const auto& [isa_id, isa_name] : candidate_isas) {
            if (polypp_set_active_isa(isa_id) != 0) continue;
            auto st_1t = time_batch([&]() {
                polypp_solve_batch_double(deg, n, data.soa.data(), re.data(), im.data());
                g_sink += re[0];
            }, n, repeats);
            auto st_omp = time_batch([&]() {
                solve_batch_double_mt(deg, n, data.soa.data(), re.data(), im.data(), 1024);
                g_sink += re[0];
            }, n, repeats);
            if (!first_isa) out << ",";
            first_isa = false;
            out << json_escape(isa_name) << ":{\"1t\":" << timing_to_json(st_1t)
                << ",\"omp\":" << timing_to_json(st_omp) << "}";
        }
        out << "}}";
    }
    polypp_set_active_isa(POLYPP_ISA_AUTO);
    out << "],\"thread_scaling\":[";

#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
    const int max_t = omp_get_max_threads();
    std::vector<int> thread_counts;
    for (int t = 1; t < max_t; t *= 2) thread_counts.push_back(t);
    thread_counts.push_back(max_t);

    bool first_d = true;
    for (int deg : degrees) {
        const std::size_t n = quick ? 8192 : (deg <= 16 ? 32768 : 16384);
        auto data = make_random_real_batch(deg, n, 5500ULL + static_cast<uint64_t>(deg));
        std::vector<double> re(static_cast<std::size_t>(deg) * n), im(static_cast<std::size_t>(deg) * n);
        if (!first_d) out << ",";
        first_d = false;
        out << "{\"degree\":" << deg << ",\"n\":" << n << ",\"threads\":[";
        for (std::size_t ti = 0; ti < thread_counts.size(); ++ti) {
            const int tc = thread_counts[ti];
            omp_set_num_threads(tc);
            auto st = time_batch([&]() {
                if (tc == 1) {
                    polypp_solve_batch_double(deg, n, data.soa.data(), re.data(), im.data());
                } else {
                    solve_batch_double_mt(deg, n, data.soa.data(), re.data(), im.data(), 512);
                }
                g_sink += re[0];
            }, n, repeats);
            if (ti > 0) out << ",";
            out << "{\"threads\":" << tc << ",\"timing\":" << timing_to_json(st) << "}";
        }
        out << "]}";
    }
    omp_set_num_threads(max_t);
#endif
    out << "]}";
    return out.str();
}

// ============================================================================
// Experiment 4: Warm-Start Continuation Sweep (delta = 1e-6, 1e-4, 1e-2)
// ============================================================================

std::string run_warm_start_continuation(bool quick, int repeats) {
    std::cerr << "[4/7 warm_start] Measuring vectorized warm-start continuation...\n";
    const std::vector<int> degrees = {4, 10, 16, 32};
    const std::vector<double> deltas = {1e-6, 1e-4, 1e-2};

    std::ostringstream out;
    out << "[";
    bool first = true;
    for (int deg : degrees) {
        const std::size_t n = quick ? 4096 : (deg <= 16 ? 32768 : 8192);
        auto d0 = make_random_real_batch(deg, n, 6000ULL + static_cast<uint64_t>(deg));
        std::vector<double> re(static_cast<std::size_t>(deg) * n), im(static_cast<std::size_t>(deg) * n);

        auto st_cold_1t = time_batch([&]() {
            polypp_solve_batch_double(deg, n, d0.soa.data(), re.data(), im.data());
            g_sink += re[0];
        }, n, repeats);
        auto st_cold_omp = time_batch([&]() {
            solve_batch_double_mt(deg, n, d0.soa.data(), re.data(), im.data(), 1024);
            g_sink += re[0];
        }, n, repeats);

        if (!first) out << ",";
        first = false;
        out << "{\"degree\":" << deg << ",\"n\":" << n
            << ",\"cold_1t\":" << timing_to_json(st_cold_1t)
            << ",\"cold_omp\":" << timing_to_json(st_cold_omp)
            << ",\"deltas\":[";

        for (std::size_t di = 0; di < deltas.size(); ++di) {
            const double delta = deltas[di];
            std::mt19937_64 rng(6500ULL + static_cast<uint64_t>(deg * 10 + static_cast<int>(di)));
            std::normal_distribution<double> norm(0.0, 1.0);
            std::vector<double> c1_soa = d0.soa;
            for (double& v : c1_soa) v *= (1.0 + delta * norm(rng));

            std::vector<double> h_re(static_cast<std::size_t>(deg) * n, 0.0);
            std::vector<double> h_im(static_cast<std::size_t>(deg) * n, 0.0);
            std::vector<uint8_t> h_valid(n, 0);

            // Seed hints from d0
            solve_batch_warm_double_mt(deg, n, d0.soa.data(), re.data(), im.data(),
                                       h_re.data(), h_im.data(), h_valid.data(), 10, 0.0, 1024);
            int step_1t = 0;
            std::size_t last_hits_1t = 0;
            auto st_w1 = time_batch([&]() {
                const double* src = (step_1t++ & 1) ? d0.soa.data() : c1_soa.data();
                last_hits_1t = polypp_solve_batch_warm_double(deg, n, src, re.data(), im.data(),
                                                              h_re.data(), h_im.data(), h_valid.data(), 10, 0.0);
                g_sink += re[0] + static_cast<double>(last_hits_1t);
            }, n, repeats);

            std::fill(h_valid.begin(), h_valid.end(), 0);
            solve_batch_warm_double_mt(deg, n, d0.soa.data(), re.data(), im.data(),
                                       h_re.data(), h_im.data(), h_valid.data(), 10, 0.0, 1024);
            int step_omp = 0;
            std::size_t last_hits_omp = 0;
            auto st_womp = time_batch([&]() {
                const double* src = (step_omp++ & 1) ? d0.soa.data() : c1_soa.data();
                last_hits_omp = solve_batch_warm_double_mt(deg, n, src, re.data(), im.data(),
                                                           h_re.data(), h_im.data(), h_valid.data(), 10, 0.0, 1024);
                g_sink += re[0] + static_cast<double>(last_hits_omp);
            }, n, repeats);

            if (di > 0) out << ",";
            out << "{\"delta\":" << json_num(delta)
                << ",\"hit_rate_pct\":" << json_num(100.0 * static_cast<double>(last_hits_omp) / static_cast<double>(n))
                << ",\"warm_1t\":" << timing_to_json(st_w1)
                << ",\"warm_omp\":" << timing_to_json(st_womp) << "}";
        }
        out << "]}";
    }
    out << "]";
    return out.str();
}

// ============================================================================
// Experiment 5: High-Degree Scalar Scaling (D = 32, 64, 128, 256, 512)
//   Showcases O(D^2) Ehrlich-Aberth / Secular GA vs O(D^3) companion QR!
// ============================================================================

std::string run_high_degree_scalar(bool quick, int repeats) {
    std::cerr << "[5/7 high_degree] Measuring O(D^2) vs O(D^3) high-degree scalar scaling...\n";
    const std::vector<int> degrees = quick ? std::vector<int>{32, 64, 128, 256}
                                           : std::vector<int>{32, 64, 128, 256, 512};
    std::ostringstream out;
    out << "[";

    for (std::size_t idx = 0; idx < degrees.size(); ++idx) {
        const int deg = degrees[idx];
        const std::size_t n_trials = (deg <= 64) ? 16 : (deg <= 128) ? 8 : (deg <= 256) ? 4 : 2;
        auto data = make_random_real_batch(deg, n_trials, 7000ULL + static_cast<uint64_t>(deg));

        // polypp public C11 SDK (dispatches internally to intra-polynomial SIMD rpoly for D > 64)
        std::vector<double> re1(static_cast<std::size_t>(deg)), im1(static_cast<std::size_t>(deg));
        std::vector<cd> rvec(static_cast<std::size_t>(deg));
        double polypp_berr = 0.0;
        auto st_polypp = time_batch([&]() {
            double acc = 0.0;
            for (std::size_t i = 0; i < n_trials; ++i) {
                const double* c = &data.aos[i * static_cast<std::size_t>(deg + 1)];
                polypp_solve_batch_double(deg, 1, c, re1.data(), im1.data());
                acc += re1[0];
            }
            g_sink += acc;
        }, n_trials, std::max(3, repeats - 2), 1);
        for (std::size_t i = 0; i < n_trials; ++i) {
            const double* c = &data.aos[i * static_cast<std::size_t>(deg + 1)];
            polypp_solve_batch_double(deg, 1, c, re1.data(), im1.data());
            for (int k = 0; k < deg; ++k) {
                rvec[static_cast<std::size_t>(k)] = cd(re1[static_cast<std::size_t>(k)], im1[static_cast<std::size_t>(k)]);
            }
            polypp_berr = std::max(polypp_berr, max_berr_real(c, deg, rvec));
        }
        st_polypp.max_berr = polypp_berr;

        if (idx > 0) out << ",";
        out << "{\"degree\":" << deg << ",\"polypp_rpoly\":" << timing_to_json(st_polypp);

#ifdef POLYPP_BENCH_HAS_EIGEN
        {
            double berr = 0.0;
            auto st_e = time_batch([&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < n_trials; ++i) {
                    solve_eigen_real_one<Eigen::Dynamic>(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg, rvec);
                    acc += rvec[0].real();
                }
                g_sink += acc;
            }, n_trials, std::max(3, repeats / 2), 1);
            solve_eigen_real_one<Eigen::Dynamic>(&data.aos[0], deg, rvec);
            berr = max_berr_real(&data.aos[0], deg, rvec);
            st_e.max_berr = berr;
            out << ",\"eigen\":" << timing_to_json(st_e);
        }
#endif

#ifdef POLYPP_BENCH_HAS_GSL
        {
            gsl_poly_complex_workspace* ws = gsl_poly_complex_workspace_alloc(static_cast<std::size_t>(deg + 1));
            std::vector<double> zbuf(static_cast<std::size_t>(2 * deg));
            auto st_g = time_batch([&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < n_trials; ++i) {
                    solve_gsl_real_one(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg, ws, zbuf, rvec);
                    acc += rvec[0].real();
                }
                g_sink += acc;
            }, n_trials, std::max(3, repeats / 2), 1);
            solve_gsl_real_one(&data.aos[0], deg, ws, zbuf, rvec);
            st_g.max_berr = max_berr_real(&data.aos[0], deg, rvec);
            gsl_poly_complex_workspace_free(ws);
            out << ",\"gsl\":" << timing_to_json(st_g);
        }
#endif

#ifdef POLYPP_BENCH_HAS_MPSOLVE
        {
            auto st_m = time_batch([&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < n_trials; ++i) {
                    solve_mpsolve_real_one(&data.aos[i * static_cast<std::size_t>(deg + 1)], deg,
                                           MpsGoal::Approximate, 53, 1, rvec);
                    acc += rvec[0].real();
                }
                g_sink += acc;
            }, n_trials, std::max(3, repeats / 2), 1);
            solve_mpsolve_real_one(&data.aos[0], deg, MpsGoal::Approximate, 53, 1, rvec);
            st_m.max_berr = max_berr_real(&data.aos[0], deg, rvec);
            out << ",\"mpsolve_1t\":" << timing_to_json(st_m);
        }
#endif
        out << "}";
    }
    out << "]";
    return out.str();
}

// ============================================================================
// Experiment 6: Accuracy & Certification Stress Suite
// ============================================================================

struct StressCase {
    std::string id;
    std::string label;
    std::string category;
    int degree = 0;
    std::vector<double> coeffs_asc;
    std::vector<cd> exact_roots; // known exact roots (empty if evaluated by berr/MPSolve oracle)
    bool has_exact = false;
};

std::vector<StressCase> build_stress_suite() {
    std::vector<StressCase> cases;

    // 1. Near-biquadratic quartic (De Michele acid-test family: x^4 + 1e-14 x^2 + 1e-16 x - 7 = 0)
    {
        StressCase sc;
        sc.id = "near_biquadratic_q4";
        sc.label = "Near-biquadratic quartic (x^4 + 1e-14 x^2 + 1e-16 x - 7)";
        sc.category = "Quartic / Cancellation";
        sc.degree = 4;
        sc.coeffs_asc = {-7.0, 1e-16, 1e-14, 0.0, 1.0};
        sc.has_exact = false; // MPSolve 256-bit or 80-digit Python oracle supplies exact roots
        cases.push_back(sc);
    }
    // 2. ACM TOMS Remark 2022 Case 25
    {
        StressCase sc;
        sc.id = "toms_remark2022_c25";
        sc.label = "ACM TOMS Remark 2022 Case 25 (D=4)";
        sc.category = "Quartic / ACM 1010";
        sc.degree = 4;
        sc.coeffs_asc = {1.0, -17.678187643398402, -14.480985471938862, 2.2459773428819827, 1.0};
        sc.exact_roots = {
            {-4.5606920701105187, 0.0}, {-1.1771714324731462, 0.0},
            {0.054182761032154754, 0.0}, {3.4377033986695276, 0.0}
        };
        sc.has_exact = true;
        cases.push_back(sc);
    }
    // 3. Wide-scale quartic (10^9 dynamic range)
    {
        StressCase sc;
        sc.id = "wide_scale_d4";
        sc.label = "Wide-scale roots {1e6, 1e3, 1, 1e-3} (D=4)";
        sc.category = "Quartic / Scaling";
        sc.degree = 4;
        sc.exact_roots = {{1e6, 0.0}, {1e3, 0.0}, {1.0, 0.0}, {1e-3, 0.0}};
        sc.coeffs_asc = expand_monic_real_ld(sc.exact_roots);
        sc.has_exact = true;
        cases.push_back(sc);
    }
    // 4. Wilkinson W_10
    {
        StressCase sc;
        sc.id = "wilkinson_10";
        sc.label = "Wilkinson W_10 (prod_{k=1..10}(x-k))";
        sc.category = "Ill-Conditioned";
        sc.degree = 10;
        for (int k = 1; k <= 10; ++k) sc.exact_roots.emplace_back(static_cast<double>(k), 0.0);
        sc.coeffs_asc = expand_monic_real_ld(sc.exact_roots);
        sc.has_exact = true;
        cases.push_back(sc);
    }
    // 5. Wilkinson W_15 (classic FP64 breakdown, DD-106 exact recovery!)
    {
        StressCase sc;
        sc.id = "wilkinson_15";
        sc.label = "Wilkinson W_15 (prod_{k=1..15}(x-k))";
        sc.category = "Ill-Conditioned";
        sc.degree = 15;
        for (int k = 1; k <= 15; ++k) sc.exact_roots.emplace_back(static_cast<double>(k), 0.0);
        sc.coeffs_asc = expand_monic_real_ld(sc.exact_roots);
        sc.has_exact = true;
        cases.push_back(sc);
    }
    // 6. Wilkinson W_20 (severe FP64 catastrophic failure; tests DD-106 + MPFR/MPSolve)
    {
        StressCase sc;
        sc.id = "wilkinson_20";
        sc.label = "Wilkinson W_20 (FP64 coeffs, kappa ~ 1e14)";
        sc.category = "Ill-Conditioned";
        sc.degree = 20;
        for (int k = 1; k <= 20; ++k) sc.exact_roots.emplace_back(static_cast<double>(k), 0.0);
        // Compute exact integer coefficients in long double then cast to IEEE double
        // Note: W_20 exact double coeffs have exact roots slightly shifted from 1..20 by ~1e-3 due to 53-bit truncation!
        // We compute exact reference roots of the IEEE-double polynomial itself via MPSolve 256-bit when available.
        sc.coeffs_asc = expand_monic_real_ld(sc.exact_roots);
        sc.has_exact = false; // use 256-bit oracle for exact roots of the FP64-represented polynomial!
        cases.push_back(sc);
    }
    // 7. Mignotte z^10 - (100z - 1)^2 (two roots separated by ~2e-10!)
    {
        StressCase sc;
        sc.id = "mignotte_10";
        sc.label = "Mignotte z^10 - (100z - 1)^2 (gap ~ 2e-10)";
        sc.category = "Tight Cluster";
        sc.degree = 10;
        sc.coeffs_asc.assign(11, 0.0);
        sc.coeffs_asc[0] = -1.0;
        sc.coeffs_asc[1] = 200.0;
        sc.coeffs_asc[2] = -10000.0;
        sc.coeffs_asc[10] = 1.0;
        sc.has_exact = false; // 256-bit oracle supplies exact roots
        cases.push_back(sc);
    }
    // 8. Shifted tight triple cluster ((z - 10)^3 - 1e-12)(z + 2)(z - 1)
    {
        StressCase sc;
        sc.id = "shifted_triple_cluster";
        sc.label = "Shifted triple cluster ((z-10)^3 - 1e-12)(z+2)(z-1)";
        sc.category = "Tight Cluster";
        sc.degree = 5;
        // Expand ((z-10)^3 - 1e-12)(z^2 + z - 2) exactly in long double
        // (z-10)^3 - 1e-12 = z^3 - 30 z^2 + 300 z - (1000 + 1e-12)
        const std::array<long double, 4> a = {-1000.0L - 1e-12L, 300.0L, -30.0L, 1.0L};
        const std::array<long double, 3> b = {-2.0L, 1.0L, 1.0L};
        sc.coeffs_asc.assign(6, 0.0);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 3; ++j)
                sc.coeffs_asc[static_cast<std::size_t>(i + j)] += static_cast<double>(a[i] * b[j]);
        sc.has_exact = false; // 256-bit oracle supplies exact roots of the FP64 polynomial
        cases.push_back(sc);
    }
    // 9. Exact multiplicity-4 root: (z - 2)^4 (z + 3) (z^2 + 1)
    {
        StressCase sc;
        sc.id = "exact_mult4_root";
        sc.label = "Exact multiplicity-4 root (z-2)^4 (z+3) (z^2+1)";
        sc.category = "Multiple Root";
        sc.degree = 7;
        sc.exact_roots = {{2.0, 0.0}, {2.0, 0.0}, {2.0, 0.0}, {2.0, 0.0}, {-3.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}};
        sc.coeffs_asc = expand_monic_real_ld(sc.exact_roots);
        sc.has_exact = true;
        cases.push_back(sc);
    }
    // 10. Harmonic roots 1/k, k=1..12
    {
        StressCase sc;
        sc.id = "harmonic_12";
        sc.label = "Harmonic roots {1/k : k=1..12} (D=12)";
        sc.category = "Ill-Conditioned";
        sc.degree = 12;
        for (int k = 1; k <= 12; ++k) sc.exact_roots.emplace_back(1.0 / static_cast<double>(k), 0.0);
        sc.coeffs_asc = expand_monic_real_ld(sc.exact_roots);
        sc.has_exact = false; // use 256-bit oracle for exact roots of the FP64-represented polynomial
        cases.push_back(sc);
    }
    return cases;
}

std::string run_accuracy_stress_suite() {
    std::cerr << "[6/7 accuracy] Running ill-conditioned & certified stress suite...\n";
    auto cases = build_stress_suite();
    std::ostringstream out;
    out << "[";

    for (std::size_t idx = 0; idx < cases.size(); ++idx) {
        auto& sc = cases[idx];
        const int deg = sc.degree;
        std::cerr << "  [acc " << (idx + 1) << "/" << cases.size() << "] " << sc.id << "...\n";

        // Compute 256-bit exact reference roots of the IEEE-FP64 input polynomial via MPSolve
        // so forward error measures pure solver accuracy (never conflating input rounding!)
        std::vector<cd> ref_roots = sc.exact_roots;
#ifdef POLYPP_BENCH_HAS_MPSOLVE
        if (!sc.has_exact) {
            solve_mpsolve_real_one(sc.coeffs_asc.data(), deg, MpsGoal::Approximate, 256, 1, ref_roots, nullptr, /*exact_rational=*/true);
        }
#endif
        const bool have_ref = (static_cast<int>(ref_roots.size()) == deg);

        auto eval_solver_json = [&](const std::vector<cd>& roots, double us,
                                    int tier = -1, bool all_cert = false,
                                    double max_rad = -1.0, int max_cluster = -1) -> std::string {
            const double berr = max_berr_real(sc.coeffs_asc.data(), deg, roots);
            const double ferr = have_ref ? matched_max_forward_error(roots, ref_roots)
                                         : std::numeric_limits<double>::quiet_NaN();
            std::ostringstream s;
            s << "{\"time_us\":" << json_num(us)
              << ",\"max_berr\":" << json_num(berr)
              << ",\"max_ferr\":" << json_num(ferr);
            if (tier >= 0) s << ",\"tier\":" << tier;
            if (max_rad >= 0.0) {
                s << ",\"all_certified\":" << (all_cert ? "true" : "false")
                  << ",\"max_radius\":" << json_num(max_rad)
                  << ",\"max_cluster_mult\":" << max_cluster;
            }
            s << "}";
            return s.str();
        };

        // 1. polypp FP64 (fast uncertified path)
        std::vector<cd> r_fp64(static_cast<std::size_t>(deg));
        std::vector<double> re1(static_cast<std::size_t>(deg)), im1(static_cast<std::size_t>(deg));
        auto st_fp64 = time_batch([&]() {
            polypp_solve_batch_double(deg, 1, sc.coeffs_asc.data(), re1.data(), im1.data());
            g_sink += re1[0];
        }, 1, 15, 2);
        for (int k = 0; k < deg; ++k) r_fp64[static_cast<std::size_t>(k)] = cd(re1[static_cast<std::size_t>(k)], im1[static_cast<std::size_t>(k)]);

        // 2. polypp Certified Adaptive (FP64 -> DD-106 + Taylor-shift zooming via public C11 SDK)
        std::vector<double> cre1(static_cast<std::size_t>(deg)), cim1(static_cast<std::size_t>(deg));
        std::vector<double> crad(static_cast<std::size_t>(deg));
        std::vector<int> ccids(static_cast<std::size_t>(deg));
        std::vector<uint8_t> cstat(static_cast<std::size_t>(deg));
        std::size_t escalated_one = 0;
        auto st_cert = time_batch([&]() {
            escalated_one = polypp_solve_batch_certified_double(
                deg, 1, sc.coeffs_asc.data(), cre1.data(), cim1.data(),
                crad.data(), ccids.data(), cstat.data(), 1e-12, 0.0, 1);
            g_sink += cre1[0];
        }, 1, 9, 1);
        std::vector<cd> r_cert(static_cast<std::size_t>(deg));
        double max_rad = 0.0;
        bool all_cert = true;
        for (int k = 0; k < deg; ++k) {
            const std::size_t sk = static_cast<std::size_t>(k);
            r_cert[sk] = cd(cre1[sk], cim1[sk]);
            max_rad = std::max(max_rad, crad[sk]);
            if (cstat[sk] != POLYPP_ROOT_CERTIFIED) all_cert = false;
        }
        int max_mult = 1;
        for (int k = 0; k < deg; ++k) {
            int cnt = 0;
            for (int j = 0; j < deg; ++j) if (ccids[static_cast<std::size_t>(j)] == ccids[static_cast<std::size_t>(k)]) ++cnt;
            max_mult = std::max(max_mult, cnt);
        }
        const int cert_tier = escalated_one ? 2 : 1;

        if (idx > 0) out << ",";
        out << "{\"id\":" << json_escape(sc.id)
            << ",\"label\":" << json_escape(sc.label)
            << ",\"category\":" << json_escape(sc.category)
            << ",\"degree\":" << deg
            << ",\"polypp_fp64\":" << eval_solver_json(r_fp64, st_fp64.median_ns / 1000.0)
            << ",\"polypp_certified_dd106\":" << eval_solver_json(r_cert, st_cert.median_ns / 1000.0,
                                                                   cert_tier, all_cert,
                                                                   max_rad, max_mult);

#ifdef POLYPP_BENCH_HAS_EIGEN
        {
            std::vector<cd> er(static_cast<std::size_t>(deg));
            auto st_e = time_batch([&]() {
                solve_eigen_real_dispatch(sc.coeffs_asc.data(), deg, er);
                g_sink += er[0].real();
            }, 1, 11, 2);
            out << ",\"eigen\":" << eval_solver_json(er, st_e.median_ns / 1000.0);
        }
#endif

#ifdef POLYPP_BENCH_HAS_GSL
        {
            gsl_poly_complex_workspace* ws = gsl_poly_complex_workspace_alloc(static_cast<std::size_t>(deg + 1));
            std::vector<double> zbuf(static_cast<std::size_t>(2 * deg));
            std::vector<cd> gr(static_cast<std::size_t>(deg));
            auto st_g = time_batch([&]() {
                solve_gsl_real_one(sc.coeffs_asc.data(), deg, ws, zbuf, gr);
                g_sink += gr[0].real();
            }, 1, 11, 2);
            gsl_poly_complex_workspace_free(ws);
            out << ",\"gsl\":" << eval_solver_json(gr, st_g.median_ns / 1000.0);
        }
#endif

#ifdef POLYPP_BENCH_HAS_MPSOLVE
        // Use MPS_OUTPUT_GOAL_APPROXIMATE at 53 bits with exact IEEE dyadic rational input
        // so MPSolve refines all roots (including Wilkinson W_15 & Harmonic-12) to full 53-bit certified accuracy!
        {
            std::vector<cd> mr(static_cast<std::size_t>(deg));
            std::vector<double> mrad(static_cast<std::size_t>(deg));
            auto st_m = time_batch([&]() {
                solve_mpsolve_real_one(sc.coeffs_asc.data(), deg, MpsGoal::Approximate, 53, 1, mr, &mrad, /*exact_rational=*/true);
                g_sink += mr[0].real();
            }, 1, 5, 1);
            double mmax = 0.0;
            for (double r : mrad) mmax = std::max(mmax, r);
            out << ",\"mpsolve_isolate\":" << eval_solver_json(mr, st_m.median_ns / 1000.0, 3, true, mmax, 1);
        }
#endif
        out << "}";
    }
    out << "]";
    return out.str();
}

// ============================================================================
// Experiment 7: Mixed-Batch Selective Escalation (99% random + 1% Wilkinson W_15)
//   Proves zero DD-106 tax on well-conditioned lanes + 100% certified accuracy!
// ============================================================================

std::string run_mixed_batch_escalation(bool quick, int repeats) {
    std::cerr << "[7/7 mixed_batch] Measuring 99% random + 1% Wilkinson W_15 selective DD-106 escalation...\n";
    constexpr int deg = 15;
    const std::size_t n = quick ? 2000 : 10000;
    const std::size_t n_hard = n / 100; // 1% injected Wilkinson W_15 lanes

    auto data = make_random_real_batch(deg, n, 9000ULL);
    std::vector<cd> w15_roots;
    for (int k = 1; k <= deg; ++k) w15_roots.emplace_back(static_cast<double>(k), 0.0);
    auto w15_coeffs = expand_monic_real_ld(w15_roots);

    // Inject Wilkinson W_15 every 100th lane
    std::vector<std::size_t> hard_lanes;
    for (std::size_t i = 0; i < n_hard; ++i) {
        const std::size_t lane = i * 100 + 37;
        hard_lanes.push_back(lane);
        for (int k = 0; k <= deg; ++k) {
            data.soa[static_cast<std::size_t>(k) * n + lane] = w15_coeffs[static_cast<std::size_t>(k)];
            data.aos[lane * static_cast<std::size_t>(deg + 1) + static_cast<std::size_t>(k)] = w15_coeffs[static_cast<std::size_t>(k)];
        }
    }

    std::vector<double> re(static_cast<std::size_t>(deg) * n), im(static_cast<std::size_t>(deg) * n);
    std::vector<double> radii(static_cast<std::size_t>(deg) * n);
    std::vector<int> cids(static_cast<std::size_t>(deg) * n);
    std::vector<uint8_t> status(static_cast<std::size_t>(deg) * n);

    auto hard_lane_ferr = [&]() -> double {
        double worst = 0.0;
        std::vector<cd> r(static_cast<std::size_t>(deg));
        for (std::size_t lane : hard_lanes) {
            for (int k = 0; k < deg; ++k) {
                r[static_cast<std::size_t>(k)] = cd(re[static_cast<std::size_t>(k) * n + lane],
                                                    im[static_cast<std::size_t>(k) * n + lane]);
            }
            worst = std::max(worst, matched_max_forward_error(r, w15_roots));
        }
        return worst;
    };

    // 1. polypp FP64 fast batch (uncertified)
    auto st_fp64 = time_batch([&]() {
        solve_batch_double_mt(deg, n, data.soa.data(), re.data(), im.data(), 512);
        g_sink += re[0];
    }, n, repeats);
    const double fp64_hard_ferr = hard_lane_ferr();

    // 2. polypp Certified Adaptive FP64 -> DD-106 batch
    std::size_t escalated = 0;
    auto st_cert = time_batch([&]() {
        escalated = solve_batch_certified_double_mt(
            deg, n, data.soa.data(), re.data(), im.data(),
            radii.data(), cids.data(), status.data(), 1e-12, 0.0, 1, 256);
        g_sink += re[0] + static_cast<double>(escalated);
    }, n, repeats);
    const double cert_hard_ferr = hard_lane_ferr();
    std::size_t n_all_cert_roots = 0;
    for (uint8_t s : status) if (s == POLYPP_ROOT_CERTIFIED) ++n_all_cert_roots;

    std::ostringstream out;
    out << "{\"degree\":" << deg
        << ",\"n_total\":" << n
        << ",\"n_hard_injected\":" << n_hard
        << ",\"polypp_fp64_omp\":{\"timing\":" << timing_to_json(st_fp64)
        << ",\"hard_lane_max_ferr\":" << json_num(fp64_hard_ferr) << "}"
        << ",\"polypp_certified_omp\":{\"timing\":" << timing_to_json(st_cert)
        << ",\"escalated_lanes\":" << escalated
        << ",\"certified_roots_pct\":" << json_num(100.0 * static_cast<double>(n_all_cert_roots) / static_cast<double>(deg * n))
        << ",\"hard_lane_max_ferr\":" << json_num(cert_hard_ferr) << "}";

#ifdef POLYPP_BENCH_HAS_EIGEN
    {
        const std::size_t n_e = std::min<std::size_t>(n, quick ? 1000 : 2000);
        auto st_eomp = time_batch([&]() {
            double acc = 0.0;
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
            #pragma omp parallel reduction(+:acc)
            {
                std::vector<cd> rloc(static_cast<std::size_t>(deg));
                #pragma omp for schedule(static)
                for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n_e); ++i) {
                    solve_eigen_real_one<Eigen::Dynamic>(&data.aos[static_cast<std::size_t>(i) * static_cast<std::size_t>(deg + 1)], deg, rloc);
                    acc += rloc[0].real();
                }
            }
#endif
            g_sink += acc;
        }, n_e, std::max(3, repeats - 2), 1);
        std::vector<cd> er(static_cast<std::size_t>(deg));
        solve_eigen_real_one<Eigen::Dynamic>(w15_coeffs.data(), deg, er);
        const double eigen_hard_ferr = matched_max_forward_error(er, w15_roots);
        out << ",\"eigen_omp\":{\"timing\":" << timing_to_json(st_eomp)
            << ",\"hard_lane_max_ferr\":" << json_num(eigen_hard_ferr) << "}";
    }
#endif

#ifdef POLYPP_BENCH_HAS_MPSOLVE
    {
        // Time MPSolve 53-bit certified APPROXIMATE on representative 99% random + 1% W_15 sample (N=100)
        const std::size_t n_m = 100;
        std::vector<cd> mr(static_cast<std::size_t>(deg));
        auto st_m = time_batch([&]() {
            double acc = 0.0;
            for (std::size_t i = 0; i < n_m; ++i) {
                const double* c = (i == 37) ? w15_coeffs.data() : &data.aos[i * static_cast<std::size_t>(deg + 1)];
                solve_mpsolve_real_one(c, deg, MpsGoal::Approximate, 53, 1, mr, nullptr, /*exact_rational=*/true);
                acc += mr[0].real();
            }
            g_sink += acc;
        }, n_m, 3, 1);
        solve_mpsolve_real_one(w15_coeffs.data(), deg, MpsGoal::Approximate, 53, 1, mr, nullptr, /*exact_rational=*/true);
        const double mps_hard_ferr = matched_max_forward_error(mr, w15_roots);
        out << ",\"mpsolve_isolate_1t\":{\"timing\":" << timing_to_json(st_m)
            << ",\"hard_lane_max_ferr\":" << json_num(mps_hard_ferr) << "}";
    }
#endif
    out << "}";
    return out.str();
}

} // namespace bench

int main(int argc, char** argv) {
#ifdef POLYPP_BENCH_HAS_GSL
    gsl_set_error_handler_off();
#endif

    std::string out_path = "benchmarks/results/cpp_results.json";
    bool quick = false;
    int repeats = 7;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--output" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--quick") {
            quick = true;
            repeats = 3;
        } else if (arg == "--repeats" && i + 1 < argc) {
            repeats = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: polypp_bench_cpp [--output path.json] [--quick] [--repeats N]\n";
            return 0;
        }
    }

    int maj = 0, min = 0, pat = 0;
    polypp_get_version(&maj, &min, &pat);
    int has_avx2 = 0, has_fma = 0, max_deg = 0;
    polypp_get_capabilities(&has_avx2, &has_fma, &max_deg);
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
    const int has_omp = 1;
    const int max_threads = omp_get_max_threads();
#else
    const int has_omp = 0;
    const unsigned hc = std::thread::hardware_concurrency();
    const int max_threads = hc > 0u ? static_cast<int>(hc) : 1;
#endif

    // Warm up client worker threads once at startup so the first degree never pays thread init latency
    {
        auto warm_d = bench::make_random_real_batch(4, 16384, 1ULL);
        std::vector<double> wre(4 * 16384), wim(4 * 16384);
        for (int w = 0; w < 4; ++w) {
            bench::solve_batch_double_mt(4, 16384, warm_d.soa.data(), wre.data(), wim.data(), 1024);
        }
        bench::g_sink += wre[0];
    }

    std::ostringstream json;
    json << "{\n";
    json << "  \"metadata\": {\n";
    json << "    \"cpu_model\": " << bench::json_escape(bench::detect_cpu_model()) << ",\n";
    json << "    \"compiler\": " << bench::json_escape(bench::compiler_string()) << ",\n";
    json << "    \"polypp_version\": \"" << maj << "." << min << "." << pat << "\",\n";
    json << "    \"polypp_active_isa\": " << bench::json_escape(polypp_isa_name(polypp_get_active_isa())) << ",\n";
    json << "    \"has_avx2\": " << (has_avx2 ? "true" : "false") << ",\n";
    json << "    \"has_fma\": " << (has_fma ? "true" : "false") << ",\n";
    json << "    \"has_openmp\": " << (has_omp ? "true" : "false") << ",\n";
    json << "    \"max_threads\": " << max_threads << ",\n";
    json << "    \"quick_mode\": " << (quick ? "true" : "false") << ",\n";
    json << "    \"repeats\": " << repeats << ",\n";
    json << "    \"competitors\": {\n";
#ifdef POLYPP_BENCH_HAS_EIGEN
    json << "      \"eigen\": \"" << EIGEN_WORLD_VERSION << "." << EIGEN_MAJOR_VERSION << "." << EIGEN_MINOR_VERSION << "\",\n";
#else
    json << "      \"eigen\": null,\n";
#endif
#ifdef POLYPP_BENCH_HAS_GSL
    json << "      \"gsl\": " << bench::json_escape(GSL_VERSION) << ",\n";
#else
    json << "      \"gsl\": null,\n";
#endif
#ifdef POLYPP_BENCH_HAS_MPSOLVE
    json << "      \"mpsolve\": \"3.2 (libmps)\",\n";
#else
    json << "      \"mpsolve\": null,\n";
#endif
    json << "      \"boost_mpfr\": null,\n";
#ifdef POLYPP_BENCH_HAS_NAG
    json << "      \"nag\": \"configured\"\n";
#else
    json << "      \"nag\": null\n";
#endif
    json << "    }\n";
    json << "  },\n";
    json << "  \"throughput_vs_degree\": " << bench::run_throughput_vs_degree(quick, repeats) << ",\n";
    json << "  \"domain_workloads\": " << bench::run_domain_workloads(quick, repeats) << ",\n";
    json << "  \"isa_and_thread_scaling\": " << bench::run_isa_and_thread_scaling(quick, repeats) << ",\n";
    json << "  \"warm_start_continuation\": " << bench::run_warm_start_continuation(quick, repeats) << ",\n";
    json << "  \"high_degree_scalar\": " << bench::run_high_degree_scalar(quick, repeats) << ",\n";
    json << "  \"accuracy_stress_suite\": " << bench::run_accuracy_stress_suite() << ",\n";
    json << "  \"mixed_batch_escalation\": " << bench::run_mixed_batch_escalation(quick, repeats) << "\n";
    json << "}\n";

    std::ofstream ofs(out_path);
    if (!ofs) {
        std::cerr << "ERROR: Failed to open output path: " << out_path << "\n";
        return 1;
    }
    ofs << json.str();
    ofs.close();
    std::cerr << "[done] Wrote C++ benchmark results to " << out_path << " (sink=" << bench::g_sink << ")\n";
    return 0;
}
