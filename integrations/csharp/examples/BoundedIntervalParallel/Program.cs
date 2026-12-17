// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

using Polypp;

const int degree = 4;
const int n = 4096;
var coeffs = new double[(degree + 1) * n];
for (int i = 0; i < n; i++)
{
    double r0 = i % 2 == 0 ? 0.15 + 0.5 * i / n : 1.5;
    double r1 = i % 2 == 0 ? 0.85 : 1.85;
    double[] roots = { r0, r1, 2.0, 3.0 };
    double[] poly = { 1.0, 0.0, 0.0, 0.0, 0.0 };
    int degCur = 0;
    foreach (double r in roots)
    {
        for (int k = degCur; k >= 0; k--)
        {
            poly[k + 1] += poly[k];
            poly[k] *= -r;
        }
        degCur++;
    }
    for (int k = 0; k <= degree; k++)
    {
        coeffs[k * n + i] = poly[k];
    }
}

var single = PolyppSolver.SolveBatchFirstRootDouble(degree, n, coeffs);
var parallel = PolyppSolver.SolveBatchFirstRootDoubleParallel(degree, n, coeffs, numThreads: 4);
int hits = parallel.HitMask.Count(m => m != 0);
bool bitExact = single.HitMask.SequenceEqual(parallel.HitMask) && single.FirstRoot.SequenceEqual(parallel.FirstRoot);
Console.WriteLine($"Batch N={n} | interval [0, 1] hits = {hits} | 1-thread vs 4-thread bit-exact = {bitExact}");
