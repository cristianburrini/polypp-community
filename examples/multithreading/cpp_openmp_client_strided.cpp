// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// Example 2: Application-side OpenMP driving the zero-OpenMP libpolypp C11 SDK.
//
// Because libpolypp itself has zero OpenMP dependency (no libgomp / libomp /
// VCOMP140.DLL), host applications that already use OpenMP can safely parallelize
// over zero-copy strided SoA slices with zero runtime collisions.

#include <polypp/polypp_capi.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    constexpr int D = 8;
    constexpr std::size_t N = 65536;
    const int n_threads = omp_get_max_threads();

    std::printf("polypp active ISA=%s | client OpenMP max_threads=%d\n",
                polypp_isa_name(polypp_get_active_isa()), n_threads);

    std::mt19937_64 rng(0x20261218ULL);
    std::normal_distribution<double> dist(0.0, 1.0);
    std::vector<double> coeffs(static_cast<std::size_t>(D + 1) * N);
    for (int k = 0; k <= D; ++k) {
        for (std::size_t i = 0; i < N; ++i) {
            double v = dist(rng);
            if (k == D) v = (v >= 0.0 ? 1.0 : -1.0) * (0.5 + std::abs(v));
            coeffs[static_cast<std::size_t>(k) * N + i] = v;
        }
    }

    std::vector<double> re_1t(static_cast<std::size_t>(D) * N, 0.0);
    std::vector<double> im_1t(static_cast<std::size_t>(D) * N, 0.0);
    std::vector<double> re_omp(static_cast<std::size_t>(D) * N, 0.0);
    std::vector<double> im_omp(static_cast<std::size_t>(D) * N, 0.0);

    // 1. Single-threaded reference
    const auto t0 = std::chrono::steady_clock::now();
    polypp_solve_batch_double(D, N, coeffs.data(), re_1t.data(), im_1t.data());
    const auto t1 = std::chrono::steady_clock::now();

    // 2. Client-side OpenMP over 8-aligned zero-copy strided slices
    const std::size_t raw_chunk = (N + static_cast<std::size_t>(n_threads) - 1u) / static_cast<std::size_t>(n_threads);
    const std::size_t chunk = ((raw_chunk + 7u) / 8u) * 8u;

    const auto t2 = std::chrono::steady_clock::now();
    #pragma omp parallel
    {
        const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
        const std::size_t start = tid * chunk;
        if (start < N) {
            const std::size_t count = std::min(chunk, N - start);
            polypp_solve_batch_double_strided(
                D, count, coeffs.data() + start, re_omp.data() + start, im_omp.data() + start, N);
        }
    }
    const auto t3 = std::chrono::steady_clock::now();

    const bool exact =
        (std::memcmp(re_1t.data(), re_omp.data(), re_1t.size() * sizeof(double)) == 0) &&
        (std::memcmp(im_1t.data(), im_omp.data(), im_1t.size() * sizeof(double)) == 0);
    const double ms_1t = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_omp = std::chrono::duration<double, std::milli>(t3 - t2).count();
    std::printf("[1] Client OpenMP solve_batch_double_strided (D=%d, N=%zu): 1T=%.2f ms, %dT=%.2f ms (%.2fx) | bit-exact=%s\n",
                D, N, ms_1t, n_threads, ms_omp, ms_1t / std::max(ms_omp, 1e-6),
                exact ? "YES" : "NO");
    if (!exact) return 1;

    // 3. Certified strided solve with OpenMP reduction on escalated lane count
    constexpr std::size_t N_cert = 4096;
    std::vector<double> cert_c(static_cast<std::size_t>(D + 1) * N_cert);
    for (int k = 0; k <= D; ++k) {
        std::memcpy(cert_c.data() + static_cast<std::size_t>(k) * N_cert,
                    coeffs.data() + static_cast<std::size_t>(k) * N,
                    N_cert * sizeof(double));
    }
    std::vector<double> c_re_1t(static_cast<std::size_t>(D) * N_cert), c_im_1t(static_cast<std::size_t>(D) * N_cert);
    std::vector<double> c_re_omp(static_cast<std::size_t>(D) * N_cert), c_im_omp(static_cast<std::size_t>(D) * N_cert);
    std::vector<double> rad_1t(static_cast<std::size_t>(D) * N_cert), rad_omp(static_cast<std::size_t>(D) * N_cert);
    std::vector<int> cid_1t(static_cast<std::size_t>(D) * N_cert), cid_omp(static_cast<std::size_t>(D) * N_cert);
    std::vector<std::uint8_t> st_1t(static_cast<std::size_t>(D) * N_cert), st_omp(static_cast<std::size_t>(D) * N_cert);

    const std::size_t esc_1t = polypp_solve_batch_certified_double(
        D, N_cert, cert_c.data(), c_re_1t.data(), c_im_1t.data(),
        rad_1t.data(), cid_1t.data(), st_1t.data(), 1e-12, 0.0, 1);

    const std::size_t cert_chunk = (((N_cert + static_cast<std::size_t>(n_threads) - 1u) /
                                     static_cast<std::size_t>(n_threads) + 7u) / 8u) * 8u;
    std::size_t esc_omp = 0;
    #pragma omp parallel reduction(+:esc_omp)
    {
        const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
        const std::size_t start = tid * cert_chunk;
        if (start < N_cert) {
            const std::size_t count = std::min(cert_chunk, N_cert - start);
            esc_omp += polypp_solve_batch_certified_double_strided(
                D, count, cert_c.data() + start, c_re_omp.data() + start, c_im_omp.data() + start,
                rad_omp.data() + start, cid_omp.data() + start, st_omp.data() + start,
                1e-12, 0.0, 1, N_cert);
        }
    }

    const bool cert_exact =
        (esc_1t == esc_omp) &&
        (std::memcmp(c_re_1t.data(), c_re_omp.data(), c_re_1t.size() * sizeof(double)) == 0) &&
        (std::memcmp(rad_1t.data(), rad_omp.data(), rad_1t.size() * sizeof(double)) == 0) &&
        (std::memcmp(st_1t.data(), st_omp.data(), st_1t.size()) == 0);
    std::printf("[2] Client OpenMP solve_batch_certified_double_strided (N=%zu): escalated=%zu | bit-exact=%s\n",
                N_cert, esc_omp, cert_exact ? "YES" : "NO");
    if (!cert_exact) return 1;

    std::printf("PASS: cpp_openmp_client_strided\n");
    return 0;
}
