// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

using Polypp;

static double[] MonicFromRoots(double[] roots)
{
    var c = new List<double> { 1.0 };
    foreach (double r in roots)
    {
        var next = new double[c.Count + 1];
        for (int k = 0; k < c.Count; k++)
        {
            next[k] -= c[k] * r;
            next[k + 1] += c[k];
        }
        c = new List<double>(next);
    }
    return c.ToArray();
}

const int degree = 10;
const int n = 64;
double[] basePoly = MonicFromRoots(
    Enumerable.Range(1, degree).Select(k => Math.Cos(Math.PI * (2 * k - 1) / (2.0 * degree))).ToArray());
var coeffs = new double[(degree + 1) * n];
for (int i = 0; i < n; i++)
{
    for (int k = 0; k <= degree; k++)
    {
        coeffs[k * n + i] = basePoly[k];
    }
    coeffs[i] += 1e-4 * i;
}

var state = new WarmStartState(degree, n);
for (int step = 0; step < 5; step++)
{
    if (step > 0)
    {
        for (int i = 0; i < n; i++)
        {
            coeffs[i] += 1e-6;
        }
    }
    var (hits, result) = PolyppSolver.SolveBatchWarmDouble(degree, n, coeffs, state);
    var (re0, im0) = result.GetRoot(0, 0);
    Console.WriteLine($"step {step}: warm hits = {hits}/{n} | sample root 0 = {re0:+0.0000000000;-0.0000000000;+0.0000000000} {im0:+0.0000000000;-0.0000000000;+0.0000000000}i");
}
