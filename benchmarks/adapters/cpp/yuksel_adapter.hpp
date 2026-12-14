// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// polybench ISolverAdapter wrapping Cem Yuksel's cyPolynomial.h (MIT License,
// cemyuksel/cyCodeBase) — real-roots-only solver via recursive Rolle-theorem
// derivative bracketing + Newton/bisection.

#pragma once

#include <polybench/polybench.hpp>
#include "market_omp_config.hpp"

#ifdef POLYPP_BENCH_HAS_YUKSEL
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

#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <string>
#include <vector>

namespace polypp_market {

#ifdef POLYPP_BENCH_HAS_YUKSEL

namespace yuksel_detail {

// cy::PolynomialRoots<N, double> uses an absolute xError tolerance and unbounded
// exponential search in FindOpen; guard against non-finite/extreme coefficient
// scales that cause overflow inside FindOpen's exponential bracket search.
inline bool is_safe_scale(const double* c, int D) noexcept {
    double lead = std::abs(c[D]);
    if (!std::isfinite(lead) || lead == 0.0) return false;
    double max_ratio = 0.0;
    for (int k = 0; k < D; ++k) {
        double ak = std::abs(c[k]);
        if (!std::isfinite(ak)) return false;
        double r = ak / lead;
        if (r > max_ratio) max_ratio = r;
    }
    // Skip extreme scales (> 1e40) where unbounded FindOpen overflows double evaluation
    return max_ratio <= 1e40;
}

template <int N>
inline int solve_fixed(const double* c_asc, double* roots_out, double x_err) noexcept {
    if (!is_safe_scale(c_asc, N)) return -1;
    // Normalize by max|c| to avoid intermediate overflow while keeping identical roots
    double c_norm[N + 1];
    double scale = 0.0;
    for (int k = 0; k <= N; ++k) scale = std::max(scale, std::abs(c_asc[k]));
    if (scale == 0.0) return -1;
    const double inv = 1.0 / scale;
    for (int k = 0; k <= N; ++k) c_norm[k] = c_asc[k] * inv;
    return cy::PolynomialRoots<N, double>(roots_out, c_norm, x_err);
}

inline int solve_dispatch(int D, const double* c_asc, double* roots_out, double x_err) noexcept {
    switch (D) {
        case 1:  return solve_fixed<1>(c_asc, roots_out, x_err);
        case 2:  return solve_fixed<2>(c_asc, roots_out, x_err);
        case 3:  return solve_fixed<3>(c_asc, roots_out, x_err);
        case 4:  return solve_fixed<4>(c_asc, roots_out, x_err);
        case 5:  return solve_fixed<5>(c_asc, roots_out, x_err);
        case 6:  return solve_fixed<6>(c_asc, roots_out, x_err);
        case 8:  return solve_fixed<8>(c_asc, roots_out, x_err);
        case 10: return solve_fixed<10>(c_asc, roots_out, x_err);
        case 12: return solve_fixed<12>(c_asc, roots_out, x_err);
        case 16: return solve_fixed<16>(c_asc, roots_out, x_err);
        case 20: return solve_fixed<20>(c_asc, roots_out, x_err);
        default: return -2; // unsupported degree
    }
}

inline bool degree_supported(int D) noexcept {
    switch (D) {
        case 1: case 2: case 3: case 4: case 5: case 6:
        case 8: case 10: case 12: case 16: case 20:
            return true;
        default:
            return false;
    }
}

} // namespace yuksel_detail

class YukselMarketAdapter : public polybench::ISolverAdapter {
public:
    YukselMarketAdapter(bool use_omp = false, double x_error = 1e-12, const std::string& tag = "f64")
        : use_omp_(use_omp), x_error_(x_error), tag_(tag) {}

    polybench::SolverMetadata metadata() const override {
        polybench::SolverMetadata m;
        m.name = "yuksel-cyPoly-" + tag_ + (use_omp_ ? "-omp" : "-1t");
        m.version = "2022";
        m.isa = "cy-rolle-newton";
        int thr = 1;
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
        if (use_omp_) thr = omp_get_max_threads();
#endif
        m.threads = thr;
        m.coeff_type = polybench::NumericType::FP64;
        m.precision_bits = 53;
        m.caps = polybench::CAP_REAL_ONLY;
        m.preferred_layout = polybench::LayoutPreference::AoS_Ascending;
        return m;
    }

    polybench::SolveStatus solve(const polybench::MultiLaneRequest& req,
                                 polybench::MultiLaneResponse& resp) override {
        if (req.is_complex || req.degree <= 0 || !yuksel_detail::degree_supported(req.degree)) {
            return polybench::SolveStatus::UNSUPPORTED;
        }
        const int D = req.degree;
        const std::size_t Du = static_cast<std::size_t>(D);
        const std::size_t N = req.num_polys;
        auto fv = req.flat_view<double>();

        resp.has_nreal = true;
        resp.nreal.assign(N, 0);

        auto solve_idx = [&](std::size_t j) {
            double c[21] = {};
            double r[20] = {};
            for (int k = 0; k <= D; ++k) c[k] = fv.row(k)[j];
            int nr = yuksel_detail::solve_dispatch(D, c, r, x_error_);
            auto* dst = resp.poly_roots(j);
            if (nr < 0) {
                resp.nreal[j] = 0;
                for (std::size_t k = 0; k < Du; ++k) {
                    dst[k] = {std::numeric_limits<double>::quiet_NaN(), 0.0};
                }
                return;
            }
            nr = std::clamp(nr, 0, D);
            resp.nreal[j] = nr;
            for (int k = 0; k < nr; ++k) dst[static_cast<std::size_t>(k)] = {r[k], 0.0};
            for (std::size_t k = static_cast<std::size_t>(nr); k < Du; ++k) dst[k] = {0.0, 0.0};
        };

#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
        if (use_omp_) {
#pragma omp parallel for schedule(dynamic, kMarketOmpChunk)
            for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(N); ++j) {
                solve_idx(static_cast<std::size_t>(j));
            }
            return polybench::SolveStatus::OK;
        }
#endif
        for (std::size_t j = 0; j < N; ++j) solve_idx(j);
        return polybench::SolveStatus::OK;
    }

private:
    bool use_omp_;
    double x_error_;
    std::string tag_;
};

#endif // POLYPP_BENCH_HAS_YUKSEL

} // namespace polypp_market
