// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "polypp_threads.hpp"

int main()
{
    /* x^4 - 5x^2 + s for 10000 values of s from 1 to 5, in ascending SoA layout. */
    const int D = 4;
    const std::size_t n = 10000;
    std::vector<double> coeffs((D + 1) * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        coeffs[i] = 1.0 + 4.0 * static_cast<double>(i) / static_cast<double>(n - 1);
        coeffs[2 * n + i] = -5.0;
        coeffs[4 * n + i] = 1.0;
    }
    std::vector<double> re(D * n), im(D * n), err(D * n);
    std::vector<std::uint8_t> complete(n);

    /* Relative error target 1e-6. The four flags allow extended precision (1), not deep extended precision (0),
     * the analysis of close roots (1), and vector instructions in extended precision (1). Up to 4 threads: the
     * last argument is the choice of the application. */
    const std::size_t open = polypp_threads::solve_batch_with_error(
        D, n, coeffs.data(), re.data(), im.data(), err.data(), complete.data(), 1e-6, 0.0, 1, 0, 1, 1, 4);

    /* One thread gives the same bits. */
    std::vector<double> re1(D * n), im1(D * n), err1(D * n);
    polypp_threads::solve_batch_with_error(
        D, n, coeffs.data(), re1.data(), im1.data(), err1.data(), nullptr, 1e-6, 0.0, 1, 0, 1, 1, 1);
    const bool same = re == re1 && im == im1 && err == err1;

    std::printf("Within the error target: %d of %d, same results as 1 thread: %s\n", static_cast<int>(n - open),
                static_cast<int>(n), same ? "yes" : "no");
    return same && open == 0 ? 0 : 1;
}
