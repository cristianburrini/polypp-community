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

// Wilkinson degree-15 polynomial
double[] w15 = MonicFromRoots(Enumerable.Range(1, 15).Select(k => (double)k).ToArray());
var cert = PolyppSolver.SolveBatchCertifiedDouble(15, 1, w15, relTol: 1e-12, absTol: 0.0, allowExtended: 1);
Console.WriteLine($"Wilkinson-15 certified: escalated={cert.EscalatedCount}, max_radius={cert.Radii.Max():E3}");

// Diagnosed mixed batch: well-conditioned, leading-zero deflation, all-zero
double[] diagCoeffs =
{
     2.0, -4.0, 0.0, // c_0
    -3.0,  2.0, 0.0, // c_1
     1.0,  0.0, 0.0, // c_2
};
var diag = PolyppSolver.SolveBatchDiagnosedDouble(
    2, 3, diagCoeffs, new SolveOptions { PolishLevel = PolyppPolishLevel.Standard });
Console.WriteLine($"Batch status: {diag.StatusName}");
for (int i = 0; i < 3; i++)
{
    Console.WriteLine($"  element {i}: status={diag.LaneStatus[i]}, effective_degree={diag.EffectiveDegree[i]}");
}
