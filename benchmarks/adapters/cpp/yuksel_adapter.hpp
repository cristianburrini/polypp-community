// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// polybench ISolverAdapter wrapping Cem Yuksel's cyPolynomial.h (MIT License,
// cemyuksel/cyCodeBase) — real-roots-only solver via recursive Rolle-theorem
// derivative bracketing + Newton/bisection.
//
// Layout-neutral: all SoA->AoS packing and hang-guard screening occur outside
// the timer in prepare(). Raw unnormalized coefficients are passed directly to
// cy::PolynomialRoots<N, double> (matching Yuksel's documented API).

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
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace polypp_market {

#ifdef POLYPP_BENCH_HAS_YUKSEL

namespace yuksel_detail {

// cyPolynomial.h FindOpen() doubles delta *= 2 without checking std::isfinite(xr),
// causing an infinite loop on extreme-scale polynomials like TOMS Table 1 Case 22
// (max|c_k / c_D| ~ 1e307). Screen >1e290 in untimed prepare() only to avoid hangs.
inline bool is_non_hanging_scale(const double* c, int D) noexcept {
    const double lead = std::abs(c[D]);
    if (!std::isfinite(lead) || lead == 0.0) return false;
    for (int k = 0; k < D; ++k) {
        const double ak = std::abs(c[k]);
        if (!std::isfinite(ak) || (ak / lead) > 1e290) return false;
    }
    return true;
}

inline int solve_dispatch(int D, const double* c_asc, double* roots_out, double x_err) noexcept {
    switch (D) {
        case 1:  return cy::PolynomialRoots<1, double>(roots_out, c_asc, x_err);
        case 2:  return cy::PolynomialRoots<2, double>(roots_out, c_asc, x_err);
        case 3:  return cy::PolynomialRoots<3, double>(roots_out, c_asc, x_err);
        case 4:  return cy::PolynomialRoots<4, double>(roots_out, c_asc, x_err);
        case 5:  return cy::PolynomialRoots<5, double>(roots_out, c_asc, x_err);
        case 6:  return cy::PolynomialRoots<6, double>(roots_out, c_asc, x_err);
        case 8:  return cy::PolynomialRoots<8, double>(roots_out, c_asc, x_err);
        case 10: return cy::PolynomialRoots<10, double>(roots_out, c_asc, x_err);
        case 12: return cy::PolynomialRoots<12, double>(roots_out, c_asc, x_err);
        case 16: return cy::PolynomialRoots<16, double>(roots_out, c_asc, x_err);
        case 20: return cy::PolynomialRoots<20, double>(roots_out, c_asc, x_err);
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

    void prepare(const polybench::MultiLaneRequest& req) override {
        aos_coeffs_.clear();
        safe_mask_.clear();
        if (req.is_complex || req.degree <= 0 || !yuksel_detail::degree_supported(req.degree)) return;

        const int D = req.degree;
        const std::size_t stride = static_cast<std::size_t>(D) + 1;
        const std::size_t N = req.num_polys;
        auto fv = req.flat_view<double>();
        aos_coeffs_.resize(N * stride);
        safe_mask_.resize(N, 0);
        for (std::size_t j = 0; j < N; ++j) {
            double* dst = &aos_coeffs_[j * stride];
            for (int k = 0; k <= D; ++k) dst[k] = fv.row(k)[j];
            safe_mask_[j] = yuksel_detail::is_non_hanging_scale(dst, D) ? 1 : 0;
        }
    }

    polybench::SolveStatus solve(const polybench::MultiLaneRequest& req,
                                 polybench::MultiLaneResponse& resp) override {
        if (req.is_complex || req.degree <= 0 || !yuksel_detail::degree_supported(req.degree)) {
            return polybench::SolveStatus::UNSUPPORTED;
        }
        const int D = req.degree;
        const std::size_t Du = static_cast<std::size_t>(D);
        const std::size_t stride = Du + 1;
        const std::size_t N = req.num_polys;

        resp.has_nreal = true;
        resp.nreal.assign(N, 0);

        auto solve_idx = [&](std::size_t j) {
            auto* dst = resp.poly_roots(j);
            if (!safe_mask_[j]) {
                resp.nreal[j] = 0;
                for (std::size_t k = 0; k < Du; ++k) {
                    dst[k] = {std::numeric_limits<double>::quiet_NaN(), 0.0};
                }
                return;
            }
            double r[20] = {};
            int nr = yuksel_detail::solve_dispatch(D, &aos_coeffs_[j * stride], r, x_error_);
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
    std::vector<double> aos_coeffs_;
    std::vector<std::uint8_t> safe_mask_;
};

#endif // POLYPP_BENCH_HAS_YUKSEL

} // namespace polypp_market
