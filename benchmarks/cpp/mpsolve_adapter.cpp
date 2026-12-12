// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

#include "mpsolve_adapter.hpp"

#include <cstdlib>
#include <limits>

#ifdef POLYPP_BENCH_HAS_MPSOLVE
#include <gmp.h>
#include <mps/mps.h>
#endif

namespace bench {

bool mpsolve_is_available() noexcept {
#ifdef POLYPP_BENCH_HAS_MPSOLVE
    return true;
#else
    return false;
#endif
}

void solve_mpsolve_real_one(const double* c_asc,
                            int deg,
                            MpsGoal goal,
                            int prec_bits,
                            int n_threads,
                            std::vector<std::complex<double>>& out,
                            std::vector<double>* out_radii,
                            bool exact_rational) {
#ifdef POLYPP_BENCH_HAS_MPSOLVE
    mps_context* ctx = mps_context_new();
    mps_monomial_poly* poly = mps_monomial_poly_new(ctx, deg);
    if (exact_rational || prec_bits > 53) {
        // Exact IEEE-754 dyadic rational input so MPSolve refines to full requested precision
        // (matches polypp's exact IEEE-double input contract without 53-bit coeff-interval truncation).
        mpq_t qre, qim;
        mpq_init(qre);
        mpq_init(qim);
        mpq_set_ui(qim, 0, 1);
        for (int k = 0; k <= deg; ++k) {
            mpq_set_d(qre, c_asc[k]);
            mps_monomial_poly_set_coefficient_q(ctx, poly, k, qre, qim);
        }
        mpq_clear(qre);
        mpq_clear(qim);
    } else {
        for (int k = 0; k <= deg; ++k) {
            mps_monomial_poly_set_coefficient_d(ctx, poly, k, c_asc[k], 0.0);
        }
    }
    mps_context_set_input_poly(ctx, MPS_POLYNOMIAL(poly));
    mps_context_select_algorithm(ctx, MPS_ALGORITHM_SECULAR_GA);
    mps_context_set_output_prec(ctx, prec_bits);
    mps_context_set_output_goal(
        ctx,
        (goal == MpsGoal::Isolate) ? MPS_OUTPUT_GOAL_ISOLATE : MPS_OUTPUT_GOAL_APPROXIMATE);
    mps_context_set_n_threads(ctx, n_threads);
    mps_mpsolve(ctx);

    cplx_t* roots = nullptr;
    double* radii = nullptr;
    out.assign(static_cast<std::size_t>(deg),
               std::complex<double>(std::numeric_limits<double>::quiet_NaN(), 0.0));
    if (out_radii) out_radii->assign(static_cast<std::size_t>(deg), std::numeric_limits<double>::infinity());
    if (!mps_context_has_errors(ctx)) {
        mps_context_get_roots_d(ctx, &roots, &radii);
        if (roots) {
            for (int k = 0; k < deg; ++k) {
                out[static_cast<std::size_t>(k)] = std::complex<double>(cplx_Re(roots[k]), cplx_Im(roots[k]));
                if (out_radii) (*out_radii)[static_cast<std::size_t>(k)] = radii ? radii[k] : 0.0;
            }
        }
    }
    if (roots) std::free(roots);
    if (radii) std::free(radii);
    mps_monomial_poly_free(ctx, MPS_POLYNOMIAL(poly));
    mps_context_free(ctx);
#else
    (void)c_asc;
    (void)deg;
    (void)goal;
    (void)prec_bits;
    (void)n_threads;
    out.clear();
    if (out_radii) out_radii->clear();
#endif
}

void solve_mpsolve_cmplx_one(const std::complex<double>* c_asc,
                             int deg,
                             MpsGoal goal,
                             int prec_bits,
                             int n_threads,
                             std::vector<std::complex<double>>& out) {
#ifdef POLYPP_BENCH_HAS_MPSOLVE
    mps_context* ctx = mps_context_new();
    mps_monomial_poly* poly = mps_monomial_poly_new(ctx, deg);
    for (int k = 0; k <= deg; ++k) {
        mps_monomial_poly_set_coefficient_d(ctx, poly, k, c_asc[k].real(), c_asc[k].imag());
    }
    mps_context_set_input_poly(ctx, MPS_POLYNOMIAL(poly));
    mps_context_select_algorithm(ctx, MPS_ALGORITHM_SECULAR_GA);
    mps_context_set_output_prec(ctx, prec_bits);
    mps_context_set_output_goal(
        ctx,
        (goal == MpsGoal::Isolate) ? MPS_OUTPUT_GOAL_ISOLATE : MPS_OUTPUT_GOAL_APPROXIMATE);
    mps_context_set_n_threads(ctx, n_threads);
    mps_mpsolve(ctx);

    cplx_t* roots = nullptr;
    double* radii = nullptr;
    out.assign(static_cast<std::size_t>(deg),
               std::complex<double>(std::numeric_limits<double>::quiet_NaN(), 0.0));
    if (!mps_context_has_errors(ctx)) {
        mps_context_get_roots_d(ctx, &roots, &radii);
        if (roots) {
            for (int k = 0; k < deg; ++k) {
                out[static_cast<std::size_t>(k)] = std::complex<double>(cplx_Re(roots[k]), cplx_Im(roots[k]));
            }
        }
    }
    if (roots) std::free(roots);
    if (radii) std::free(radii);
    mps_monomial_poly_free(ctx, MPS_POLYNOMIAL(poly));
    mps_context_free(ctx);
#else
    (void)c_asc;
    (void)deg;
    (void)goal;
    (void)prec_bits;
    (void)n_threads;
    out.clear();
#endif
}

} // namespace bench
