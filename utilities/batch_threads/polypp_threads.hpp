// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
/**
 * @file polypp_threads.hpp
 * @brief C++11 helpers that split one polypp batch over several threads.
 *
 * libpolypp creates no threads. These inline functions create them in your program
 * with std::thread, and join them before they return.
 *
 * The arguments are those of the C functions, followed by @c num_threads. The caller
 * always chooses it, because only the application knows which cores are free: 0 or 1
 * means the calling thread only. A small batch uses fewer threads than allowed. The
 * results are bit-for-bit the same for every number of threads.
 *
 * Threads are created at every call. An application with its own thread pool can
 * call the strided C functions from it instead.
 */
#ifndef POLYPP_THREADS_HPP
#define POLYPP_THREADS_HPP

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <polypp/polypp_capi.h>
#include <thread>
#include <vector>

namespace polypp_threads {

namespace detail {

/* Joins the threads on every way out, also when a thread cannot be created. */
struct joiner {
    std::vector<std::thread>& threads;
    ~joiner()
    {
        for (std::thread& t : threads)
            t.join();
    }
};

/* A null pointer stays null, so that the library can reject it. */
template <class T>
inline T* at(T* p, std::size_t start)
{
    return p ? p + start : p;
}

} // namespace detail

/** @brief Smallest number of polynomials worth a thread of its own, about 0.1 ms of work. */
inline std::size_t default_min_slice(int degree)
{
    if (degree <= 2)
        return 32768;
    if (degree <= 4)
        return 1024;
    const std::size_t d = static_cast<std::size_t>(degree);
    return std::max<std::size_t>(16, 7168 / (d * d));
}

/**
 * @brief Call solve(start, count) on slices that cover 0 to n - 1, each on its own thread.
 *
 * Use it with any strided C function, or with @c row_stride in polypp_options_t.
 * Slices start at multiples of 16. The calling thread solves the first one.
 *
 * @param[in] n           Number of polynomials in the batch.
 * @param[in] min_slice   Smallest number of polynomials worth a thread, such as default_min_slice().
 * @param[in] num_threads Largest number of threads, the calling one included (0 or 1 = the calling one only).
 * @param[in] solve       Function object, called from several threads at once. It must not throw.
 * @throws std::system_error if a thread cannot be created; the results are then incomplete.
 */
template <class Solve>
void for_each_slice(std::size_t n, std::size_t min_slice, unsigned num_threads, const Solve& solve)
{
    if (n == 0)
        return;
    const std::size_t parts = std::min<std::size_t>(num_threads, n / std::max<std::size_t>(min_slice, 1));
    if (parts <= 1) {
        solve(std::size_t{0}, n);
        return;
    }
    const std::size_t slice = ((n - 1) / (16 * parts) + 1) * 16;
    std::vector<std::thread> threads;
    threads.reserve(parts - 1);
    const detail::joiner join_all{threads};
    for (std::size_t start = slice; start < n; start += slice) {
        const std::size_t count = std::min<std::size_t>(slice, n - start);
        threads.emplace_back([&solve, start, count] { solve(start, count); });
    }
    solve(std::size_t{0}, std::min<std::size_t>(slice, n));
}

/** @name All complex roots, as polypp_solve_batch_double() and its variants
 * @{ */
inline void solve_batch(int degree, std::size_t n, const double* coeffs_soa, double* re_soa,
                        double* im_soa, unsigned num_threads)
{
    using detail::at;
    for_each_slice(n, default_min_slice(degree), num_threads, [=](std::size_t s, std::size_t count) {
        polypp_solve_batch_double_strided(degree, count, at(coeffs_soa, s), at(re_soa, s), at(im_soa, s), n);
    });
}

inline void solve_batch(int degree, std::size_t n, const float* coeffs_soa, float* re_soa,
                        float* im_soa, unsigned num_threads)
{
    using detail::at;
    for_each_slice(n, default_min_slice(degree), num_threads, [=](std::size_t s, std::size_t count) {
        polypp_solve_batch_float_strided(degree, count, at(coeffs_soa, s), at(re_soa, s), at(im_soa, s), n);
    });
}

inline void solve_batch_cmplx(int degree, std::size_t n, const double* cr_soa, const double* ci_soa,
                              double* re_soa, double* im_soa, unsigned num_threads)
{
    using detail::at;
    for_each_slice(n, default_min_slice(degree), num_threads, [=](std::size_t s, std::size_t count) {
        polypp_solve_batch_cmplx_double_strided(degree, count, at(cr_soa, s), at(ci_soa, s), at(re_soa, s),
            at(im_soa, s), n);
    });
}

inline void solve_batch_cmplx(int degree, std::size_t n, const float* cr_soa, const float* ci_soa,
                              float* re_soa, float* im_soa, unsigned num_threads)
{
    using detail::at;
    for_each_slice(n, default_min_slice(degree), num_threads, [=](std::size_t s, std::size_t count) {
        polypp_solve_batch_cmplx_float_strided(degree, count, at(cr_soa, s), at(ci_soa, s), at(re_soa, s),
            at(im_soa, s), n);
    });
}
/** @} */

/** @name Real roots only, as polypp_solve_batch_real_double() and its variant
 * @{ */
inline void solve_batch_real(int degree, std::size_t n, const double* coeffs_soa, double* real_roots_soa,
                             int* nreal, unsigned num_threads)
{
    using detail::at;
    for_each_slice(n, default_min_slice(degree), num_threads, [=](std::size_t s, std::size_t count) {
        polypp_solve_batch_real_double_strided(degree, count, at(coeffs_soa, s), at(real_roots_soa, s),
            at(nreal, s), n);
    });
}

inline void solve_batch_real(int degree, std::size_t n, const float* coeffs_soa, float* real_roots_soa,
                             int* nreal, unsigned num_threads)
{
    using detail::at;
    for_each_slice(n, default_min_slice(degree), num_threads, [=](std::size_t s, std::size_t count) {
        polypp_solve_batch_real_float_strided(degree, count, at(coeffs_soa, s), at(real_roots_soa, s),
            at(nreal, s), n);
    });
}
/** @} */

/** @name All complex roots with an error bound, as polypp_solve_batch_with_error_double() and its variants
 * Return the number of open polynomials.
 * @{ */
inline std::size_t solve_batch_with_error(int degree, std::size_t n, const double* coeffs_soa,
                                          double* re_soa, double* im_soa, double* out_error_soa,
                                          std::uint8_t* out_complete, double rel_tol, double abs_tol,
                                          int allow_dd106, int allow_qd212, int allow_clusters,
                                          int allow_dd_simd, unsigned num_threads)
{
    std::atomic<std::size_t> open(0);
    using detail::at;
    for_each_slice(n, default_min_slice(degree), num_threads, [=, &open](std::size_t s, std::size_t count) {
        open += polypp_solve_batch_with_error_double_strided(degree, count, at(coeffs_soa, s), at(re_soa, s),
            at(im_soa, s), at(out_error_soa, s), at(out_complete, s), rel_tol, abs_tol,
            allow_dd106, allow_qd212, allow_clusters, allow_dd_simd, n);
    });
    return open;
}

inline std::size_t solve_batch_with_error(int degree, std::size_t n, const float* coeffs_soa,
                                          float* re_soa, float* im_soa, float* out_error_soa,
                                          std::uint8_t* out_complete, double rel_tol, double abs_tol,
                                          int allow_dd106, int allow_qd212, int allow_clusters,
                                          int allow_dd_simd, unsigned num_threads)
{
    std::atomic<std::size_t> open(0);
    using detail::at;
    for_each_slice(n, default_min_slice(degree), num_threads, [=, &open](std::size_t s, std::size_t count) {
        open += polypp_solve_batch_with_error_float_strided(degree, count, at(coeffs_soa, s), at(re_soa, s),
            at(im_soa, s), at(out_error_soa, s), at(out_complete, s), rel_tol, abs_tol,
            allow_dd106, allow_qd212, allow_clusters, allow_dd_simd, n);
    });
    return open;
}

inline std::size_t solve_batch_cmplx_with_error(int degree, std::size_t n, const double* cr_soa,
                                                const double* ci_soa, double* re_soa, double* im_soa,
                                                double* out_error_soa, std::uint8_t* out_complete, double rel_tol,
                                                double abs_tol, int allow_dd106, int allow_qd212, int allow_clusters,
                                                int allow_dd_simd, unsigned num_threads)
{
    std::atomic<std::size_t> open(0);
    using detail::at;
    for_each_slice(n, default_min_slice(degree), num_threads, [=, &open](std::size_t s, std::size_t count) {
        open += polypp_solve_batch_with_error_cmplx_double_strided(degree, count, at(cr_soa, s),
            at(ci_soa, s), at(re_soa, s),
            at(im_soa, s), at(out_error_soa, s), at(out_complete, s), rel_tol, abs_tol,
            allow_dd106, allow_qd212, allow_clusters, allow_dd_simd, n);
    });
    return open;
}

inline std::size_t solve_batch_cmplx_with_error(int degree, std::size_t n, const float* cr_soa,
                                                const float* ci_soa, float* re_soa, float* im_soa,
                                                float* out_error_soa, std::uint8_t* out_complete, double rel_tol,
                                                double abs_tol, int allow_dd106, int allow_qd212, int allow_clusters,
                                                int allow_dd_simd, unsigned num_threads)
{
    std::atomic<std::size_t> open(0);
    using detail::at;
    for_each_slice(n, default_min_slice(degree), num_threads, [=, &open](std::size_t s, std::size_t count) {
        open += polypp_solve_batch_with_error_cmplx_float_strided(degree, count, at(cr_soa, s),
            at(ci_soa, s), at(re_soa, s),
            at(im_soa, s), at(out_error_soa, s), at(out_complete, s), rel_tol, abs_tol,
            allow_dd106, allow_qd212, allow_clusters, allow_dd_simd, n);
    });
    return open;
}
/** @} */

} // namespace polypp_threads

#endif /* POLYPP_THREADS_HPP */
