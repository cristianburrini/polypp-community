// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

using Polypp;

var version = PolyppSolver.GetVersion();
var caps = PolyppSolver.GetCapabilities();
Console.WriteLine($"polypp {version} | active backend: {caps.ActiveIsaName} | stack fast-path max degree: {caps.MaxBatchDegree}");

// Two degree-3 polynomials in ascending coefficient order:
//   P0(x) = -6 + 11x - 6x^2 + x^3  -> roots 1, 2, 3
//   P1(x) = -1 +  0x + 0x^2 + x^3  -> cube roots of unity
const int degree = 3;
const int n = 2;
double[] coeffsSoa =
{
    -6.0, -1.0, // c_0
    11.0,  0.0, // c_1
    -6.0,  0.0, // c_2
     1.0,  1.0, // c_3
};

var result = PolyppSolver.SolveBatchDouble(degree, n, coeffsSoa);
for (int i = 0; i < n; i++)
{
    Console.WriteLine($"Real-coefficient polynomial {i}:");
    for (int k = 0; k < degree; k++)
    {
        var (re, im) = result.GetRoot(i, k);
        Console.WriteLine($"  root {k}: {re:+0.000000000000;-0.000000000000;+0.000000000000} {im:+0.000000000000;-0.000000000000;+0.000000000000}i");
    }
}

// Complex-coefficient quadratic: (z - (1 + 2i))(z - (-3 + i)) = 0
double[] cr = { -5.0, 2.0, 1.0 };
double[] ci = { -5.0, -3.0, 0.0 };
var cresult = PolyppSolver.SolveBatchComplexDouble(2, 1, cr, ci);
Console.WriteLine("Complex-coefficient quadratic:");
for (int k = 0; k < 2; k++)
{
    var z = cresult.GetComplexRoot(0, k);
    Console.WriteLine($"  root {k}: {z.Real:+0.000000000000;-0.000000000000;+0.000000000000} {z.Imaginary:+0.000000000000;-0.000000000000;+0.000000000000}i");
}
