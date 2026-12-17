// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// Example 1: Scaling stateless, zero-OpenMP libpolypp across CPU cores with
// standard C++17 std::thread and the zero-copy strided C11 SoA API.
//
// Demonstrates:
//   1. polypp_solve_batch_double_strided(..., row_stride = N)
//   2. polypp_solve_batch_diagnosed_double(..., opts.row_stride = N)
//   3. polypp_solve_batch_first_root_double(..., opts.row_stride = N)
//   4. 8-aligned slice partitioning for bit-for-bit 1T == NT equivalence.

#include <polypp/polypp_capi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {

template <typename Fn>
void parallel_for_8aligned(std::size_t n, unsigned num_threads, Fn&& fn) {
    if (n == 0) return;
    if (num_threads <= 1u || n <= 1024u) {
        fn(0u, n);
        return;
    }

    // Round chunk size up to a multiple of 8 (covers AVX2 FP32 W=8, FP64 W=4, NEON W=4/2)
    // so every lane executes the exact same SIMD vector slot as in 1T execution.
    const std::size_t raw_chunk = (n + num_threads - 1u) / num_threads;
    const std::size_t chunk = ((raw_chunk + 7u) / 8u) * 8u;

    std::vector<std::thread> workers;
    workers.reserve(num_threads - 1u);
    for (unsigned t = 1u; t < num_threads; ++t) {
        const std::size_t start = static_cast<std::size_t>(t) * chunk;
        if (start >= n) break;
        const std::size_t count = std::min(chunk, n - start);
        workers.emplace_back([&, start, count]() { fn(start, count); });
    }
    // Calling thread executes slice 0 directly (zero idle main thread).
    fn(0u, std::min(chunk, n));
    for (auto& w : workers) w.join();
}

} // namespace

int main() {
    int maj = 0, min = 0, pat = 0;
    polypp_get_version(&maj, &min, &pat);
    int has_avx2 = 0, has_fma = 0, max_deg = 0;
    polypp_get_capabilities(&has_avx2, &has_fma, &max_deg);

    const unsigned hc = std::thread::hardware_concurrency();
    const unsigned n_threads = hc > 1u ? hc : 2u;

    constexpr int D = 8;
    constexpr std::size_t N = 65536;

    std::printf("polypp v%d.%d.%d | active ISA=%s | AVX2=%d FMA=%d max_deg=%d | std::thread=%u\n",
                maj, min, pat, polypp_isa_name(polypp_get_active_isa()),
                has_avx2, has_fma, max_deg, n_threads);

    // Generate reproducible Structure-of-Arrays (D + 1, N) coefficients (ascending c_0 .. c_D)
    std::mt19937_64 rng(0x20261217ULL);
    std::normal_distribution<double> dist(0.0, 1.0);
    std::vector<double> coeffs(static_cast<std::size_t>(D + 1) * N);
    for (int k = 0; k <= D; ++k) {
        for (std::size_t i = 0; i < N; ++i) {
            double v = dist(rng);
            if (k == D) v = (v >= 0.0 ? 1.0 : -1.0) * (0.5 + std::abs(v));
            coeffs[static_cast<std::size_t>(k) * N + i] = v;
        }
    }

    // ------------------------------------------------------------------------
    // 1. Standard batch solver: polypp_solve_batch_double_strided
    // ------------------------------------------------------------------------
    std::vector<double> re_1t(static_cast<std::size_t>(D) * N, 0.0);
    std::vector<double> im_1t(static_cast<std::size_t>(D) * N, 0.0);
    std::vector<double> re_mt(static_cast<std::size_t>(D) * N, 0.0);
    std::vector<double> im_mt(static_cast<std::size_t>(D) * N, 0.0);

    const auto t0 = std::chrono::steady_clock::now();
    polypp_solve_batch_double(D, N, coeffs.data(), re_1t.data(), im_1t.data());
    const auto t1 = std::chrono::steady_clock::now();

    const auto t2 = std::chrono::steady_clock::now();
    parallel_for_8aligned(N, n_threads, [&](std::size_t start, std::size_t count) {
        polypp_solve_batch_double_strided(
            D, count, coeffs.data() + start, re_mt.data() + start, im_mt.data() + start, N);
    });
    const auto t3 = std::chrono::steady_clock::now();

    const bool batch_exact =
        (std::memcmp(re_1t.data(), re_mt.data(), re_1t.size() * sizeof(double)) == 0) &&
        (std::memcmp(im_1t.data(), im_mt.data(), im_1t.size() * sizeof(double)) == 0);
    const double ms_1t = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_mt = std::chrono::duration<double, std::milli>(t3 - t2).count();
    std::printf("[1] solve_batch_double_strided (D=%d, N=%zu): 1T=%.2f ms, %uT=%.2f ms (%.2fx) | bit-exact=%s\n",
                D, N, ms_1t, n_threads, ms_mt, ms_1t / std::max(ms_mt, 1e-6),
                batch_exact ? "YES" : "NO");
    if (!batch_exact) return 1;

    // ------------------------------------------------------------------------
    // 2. Diagnosed solver with opts.row_stride = N_diag
    // ------------------------------------------------------------------------
    constexpr std::size_t N_diag = 4096;
    std::vector<double> d_re_1t(static_cast<std::size_t>(D) * N_diag), d_im_1t(static_cast<std::size_t>(D) * N_diag);
    std::vector<double> d_re_mt(static_cast<std::size_t>(D) * N_diag), d_im_mt(static_cast<std::size_t>(D) * N_diag);
    std::vector<double> rad_1t(static_cast<std::size_t>(D) * N_diag), rad_mt(static_cast<std::size_t>(D) * N_diag);
    std::vector<std::uint8_t> st_1t(static_cast<std::size_t>(D) * N_diag), st_mt(static_cast<std::size_t>(D) * N_diag);

    // Slice first N_diag lanes out of the full (D+1, N) buffer with zero copy using row_stride = N!
    polypp_options_t opts_1t;
    polypp_options_init(&opts_1t);
    opts_1t.row_stride = N;

    polypp_diagnostics_t diag_1t;
    polypp_diagnostics_init(&diag_1t);
    diag_1t.radii_soa = rad_1t.data();
    diag_1t.root_status_soa = st_1t.data();
    // Note: row_stride applies to both input and output SoA arrays, so pack a (D+1, N_diag) view for this demo:
    std::vector<double> diag_coeffs(static_cast<std::size_t>(D + 1) * N_diag);
    for (int k = 0; k <= D; ++k) {
        std::memcpy(diag_coeffs.data() + static_cast<std::size_t>(k) * N_diag,
                    coeffs.data() + static_cast<std::size_t>(k) * N,
                    N_diag * sizeof(double));
    }
    opts_1t.row_stride = N_diag;
    if (polypp_solve_batch_diagnosed_double(
            D, N_diag, diag_coeffs.data(), d_re_1t.data(), d_im_1t.data(), &opts_1t, &diag_1t) != POLYPP_OK) {
        std::fprintf(stderr, "1T diagnosed solve failed\n");
        return 1;
    }

    std::atomic<int> diag_err{0};
    std::atomic<std::size_t> diag_esc_mt{0};
    parallel_for_8aligned(N_diag, n_threads, [&](std::size_t start, std::size_t count) {
        polypp_options_t opts;
        polypp_options_init(&opts);
        opts.row_stride = N_diag;
        polypp_diagnostics_t diag;
        polypp_diagnostics_init(&diag);
        diag.radii_soa = rad_mt.data() + start;
        diag.root_status_soa = st_mt.data() + start;
        const polypp_status_t st = polypp_solve_batch_diagnosed_double(
            D, count, diag_coeffs.data() + start, d_re_mt.data() + start, d_im_mt.data() + start, &opts, &diag);
        if (st != POLYPP_OK) diag_err.store(1, std::memory_order_relaxed);
        diag_esc_mt.fetch_add(diag.escalated_count, std::memory_order_relaxed);
    });
    const bool diag_exact =
        (diag_err.load() == 0) &&
        (diag_esc_mt.load() == diag_1t.escalated_count) &&
        (std::memcmp(d_re_1t.data(), d_re_mt.data(), d_re_1t.size() * sizeof(double)) == 0) &&
        (std::memcmp(rad_1t.data(), rad_mt.data(), rad_1t.size() * sizeof(double)) == 0) &&
        (std::memcmp(st_1t.data(), st_mt.data(), st_1t.size()) == 0);
    std::printf("[2] solve_batch_diagnosed_double (opts.row_stride=%zu): escalated=%zu | bit-exact=%s\n",
                N_diag, diag_esc_mt.load(), diag_exact ? "YES" : "NO");
    if (!diag_exact) return 1;

    // ------------------------------------------------------------------------
    // 3. Graphics first-root solver with opts.row_stride = N
    // ------------------------------------------------------------------------
    std::vector<double> fr_1t(N, 0.0), fr_mt(N, 0.0);
    std::vector<std::uint8_t> hit_1t(N, 0u), hit_mt(N, 0u);
    if (polypp_solve_batch_first_root_double(
            D, N, coeffs.data(), nullptr, nullptr, fr_1t.data(), hit_1t.data(), nullptr) != POLYPP_OK) {
        std::fprintf(stderr, "1T first_root failed\n");
        return 1;
    }

    std::atomic<int> fr_err{0};
    parallel_for_8aligned(N, n_threads, [&](std::size_t start, std::size_t count) {
        polypp_options_t opts;
        polypp_options_init(&opts);
        opts.row_stride = N;
        const polypp_status_t st = polypp_solve_batch_first_root_double(
            D, count, coeffs.data() + start, nullptr, nullptr,
            fr_mt.data() + start, hit_mt.data() + start, &opts);
        if (st != POLYPP_OK) fr_err.store(1, std::memory_order_relaxed);
    });
    const bool fr_exact =
        (fr_err.load() == 0) &&
        (std::memcmp(fr_1t.data(), fr_mt.data(), fr_1t.size() * sizeof(double)) == 0) &&
        (std::memcmp(hit_1t.data(), hit_mt.data(), hit_1t.size()) == 0);
    std::printf("[3] solve_batch_first_root_double (opts.row_stride=%zu): bit-exact=%s\n",
                N, fr_exact ? "YES" : "NO");
    if (!fr_exact) return 1;

    std::printf("PASS: cpp_std_thread_strided\n");
    return 0;
}
