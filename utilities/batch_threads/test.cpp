// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// polypp_threads.hpp: the slices cover the batch once, and the results do not
// depend on the number of threads.

#include "polypp_threads.hpp"

#include <cstring>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace {

int g_fails = 0;

void check(bool ok, const char* what, int degree, std::size_t n, unsigned threads)
{
    if (ok)
        return;
    ++g_fails;
    std::cerr << "FAIL [batch_threads_test]: " << what << " degree=" << degree << " n=" << n << " threads=" << threads
              << "\n";
}

void test_slices()
{
    const std::size_t huge = std::numeric_limits<std::size_t>::max();
    for (std::size_t n : {0, 1, 10, 16, 17, 31, 33, 100, 1024, 4097})
        for (std::size_t least : {std::size_t{0}, std::size_t{1}, std::size_t{16}, std::size_t{100}, huge})
            for (unsigned threads : {0u, 1u, 2u, 3u, 8u}) {
                std::vector<int> seen(n, 0);
                std::set<std::pair<std::size_t, std::size_t>> slices;
                std::mutex m;
                polypp_threads::for_each_slice(n, least, threads, [&](std::size_t start, std::size_t count) {
                    const std::lock_guard<std::mutex> lock(m);
                    slices.insert({start, count});
                    for (std::size_t i = start; i < start + count && i < n; ++i)
                        ++seen[i];
                });
                bool ok = slices.size() <= std::max(threads, 1u);
                std::size_t total = 0;
                for (const auto& s : slices) {
                    ok = ok && s.first % 16 == 0 && s.second > 0;
                    total += s.second;
                }
                for (int k : seen)
                    ok = ok && k == 1;
                check(ok && total == n, "slices", 0, n, threads);
                check(least != huge || slices.size() <= 1, "min_slice", 0, n, threads);
            }
}

template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b)
{
    return a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

template <class T>
struct Out {
    std::vector<T> re, im, err;
    std::vector<std::uint8_t> complete;
    std::vector<int> nreal;
    std::size_t open = 0;
    Out(int d, std::size_t n) : re(d * n), im(d * n), err(d * n), complete(n), nreal(n) {}
    bool operator==(const Out& o) const
    {
        return same(re, o.re) && same(im, o.im) && same(err, o.err) && complete == o.complete && nreal == o.nreal &&
               open == o.open;
    }
};

template <class T>
void test_solvers(int degree, std::size_t n)
{
    std::mt19937_64 gen(17);
    std::normal_distribution<double> normal;
    std::vector<T> cr((degree + 1) * n), ci(cr.size());
    for (T& x : cr)
        x = static_cast<T>(normal(gen));
    for (T& x : ci)
        x = static_cast<T>(normal(gen));
    // One polynomial without a valid bound, in the last slice: the open counts must add up.
    cr[n - 1] = std::numeric_limits<T>::quiet_NaN();
    // (x - 1)^2 x^(degree - 2) next to it: open only without the analysis of close roots.
    for (int k = 0; k <= degree; ++k) {
        cr[k * n + n - 2] = static_cast<T>(k == degree - 1 ? -2 : k >= degree - 2 ? 1 : 0);
        ci[k * n + n - 2] = T(0);
    }
    const T *r = cr.data(), *i = ci.data();

    std::size_t open_with_clusters = 0;
    for (int solver = 0; solver < 6; ++solver) {
        const char* names[] = {"solve_batch", "solve_batch_cmplx", "solve_batch_real", "solve_batch_with_error",
                               "solve_batch_cmplx_with_error", "solve_batch_with_error without clusters"};
        const auto run = [&](unsigned threads) {
            Out<T> o(degree, n);
            T *re = o.re.data(), *im = o.im.data(), *err = o.err.data();
            switch (solver) {
            case 0: polypp_threads::solve_batch(degree, n, r, re, im, threads); break;
            case 1: polypp_threads::solve_batch_cmplx(degree, n, r, i, re, im, threads); break;
            case 2: polypp_threads::solve_batch_real(degree, n, r, re, o.nreal.data(), threads); break;
            case 4:
                o.open = polypp_threads::solve_batch_cmplx_with_error(degree, n, r, i, re, im, err, o.complete.data(), 1e-3,
                                                              0.0, 1, 0, 1, 1, threads);
                break;
            default:
                o.open = polypp_threads::solve_batch_with_error(degree, n, r, re, im, err, o.complete.data(), 1e-3, 0.0, 1,
                                                        0, solver == 3 ? 1 : 0, 1, threads);
            }
            return o;
        };
        const Out<T> one = run(1);
        check(solver < 3 || (one.open >= 1 && one.open < n), "open count", degree, n, 1);
        if (solver == 3)
            open_with_clusters = one.open;
        if (solver == 5)
            check(one.open > open_with_clusters && one.complete[n - 2] == 0, "double root", degree, n, 1);
        for (unsigned threads : {0u, 2u, 3u, 8u})
            check(run(threads) == one, names[solver], degree, n, threads);
    }

    // Arguments that the library rejects: nothing is written, and every polynomial counts as open.
    std::vector<T> re(degree * n, T(7)), im(re), err(re);
    const std::vector<T> untouched(re);
    const T* none = nullptr;
    check(polypp_threads::solve_batch_with_error(degree, n, none, re.data(), im.data(), err.data(), nullptr, 0.0, 0.0, 0, 0, 1, 1, 4) ==
              n,
          "null coefficients", degree, n, 4);
    check(polypp_threads::solve_batch_with_error(0, n, r, re.data(), im.data(), err.data(), nullptr, 0.0, 0.0, 0, 0, 1, 1, 4) == n,
          "degree 0", degree, n, 4);
    check(same(re, untouched) && same(im, untouched) && same(err, untouched), "untouched", degree, n, 4);
}

} // namespace

int main()
{
    test_slices();
    for (const auto& c : {std::pair<int, std::size_t>{2, 65600}, {3, 2060}, {4, 4100}, {8, 500}, {30, 70}}) {
        test_solvers<double>(c.first, c.second);
        test_solvers<float>(c.first, c.second);
    }
    if (g_fails == 0)
        std::cout << "PASS [batch_threads_test]\n";
    return g_fails == 0 ? 0 : 1;
}
