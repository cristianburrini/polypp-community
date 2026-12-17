// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

using Xunit;

namespace Polypp.Tests;

public sealed class PolyppSolverTests
{
    private static double[] MonicFromRoots(params double[] roots)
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

    private static double[] PackSoa(IReadOnlyList<double[]> polys)
    {
        int n = polys.Count;
        int degree = polys[0].Length - 1;
        var flat = new double[(degree + 1) * n];
        for (int i = 0; i < n; i++)
        {
            for (int k = 0; k <= degree; k++)
            {
                flat[k * n + i] = polys[i][k];
            }
        }
        return flat;
    }

    [Fact]
    public void VersionAndCapabilitiesWork()
    {
        var v = PolyppSolver.GetVersion();
        Assert.True(v.Major >= 2, $"Expected v2+, got {v}");
        var caps = PolyppSolver.GetCapabilities();
        Assert.True(caps.MaxBatchDegree >= 16);
        Assert.NotEqual(PolyppIsa.Auto, caps.ActiveIsa);
        Assert.False(string.IsNullOrEmpty(caps.ActiveIsaName));
        Assert.NotEqual(PolyppIsaBits.None, caps.CompiledIsas);
        Assert.NotEqual(PolyppIsaBits.None, caps.DetectedIsas);
        Assert.Equal(0, PolyppSolver.SetActiveIsa(PolyppIsa.Auto));
    }

    [Fact]
    public void GeneralRealAndComplexBatchesMatchExactRoots()
    {
        var p0 = MonicFromRoots(1.0, 2.0, 3.0, 4.0);
        var p1 = new[] { -4.0, 0.0, -3.0, 0.0, 1.0 };
        double[] coeffs = PackSoa(new[] { p0, p1 });

        var res = PolyppSolver.SolveBatchDouble(4, 2, coeffs);
        var r0 = Enumerable.Range(0, 4).Select(k => res.GetRoot(0, k).Re).OrderBy(x => x).ToArray();
        double[] expected = { 1.0, 2.0, 3.0, 4.0 };
        for (int k = 0; k < 4; k++)
        {
            Assert.True(Math.Abs(r0[k] - expected[k]) < 1e-12);
        }

        float[] coeffsF32 = Array.ConvertAll(coeffs, v => (float)v);
        var resF32 = PolyppSolver.SolveBatchFloat(4, 2, coeffsF32);
        var r0F32 = Enumerable.Range(0, 4).Select(k => resF32.GetRoot(0, k).Re).OrderBy(x => x).ToArray();
        for (int k = 0; k < 4; k++)
        {
            Assert.True(Math.Abs(r0F32[k] - expected[k]) < 1e-4);
        }

        double[] cr = { -5.0, 2.0, 1.0 };
        double[] ci = { -5.0, -3.0, 0.0 };
        var cres = PolyppSolver.SolveBatchComplexDouble(2, 1, cr, ci);
        var croots = Enumerable.Range(0, 2).Select(k => cres.GetComplexRoot(0, k)).OrderBy(z => z.Real).ToArray();
        Assert.True(Math.Abs(croots[0].Real - (-3.0)) < 1e-12 && Math.Abs(croots[0].Imaginary - 1.0) < 1e-12);
        Assert.True(Math.Abs(croots[1].Real - 1.0) < 1e-12 && Math.Abs(croots[1].Imaginary - 2.0) < 1e-12);

        var cres32 = PolyppSolver.SolveBatchComplexFloat(
            2, 1, Array.ConvertAll(cr, v => (float)v), Array.ConvertAll(ci, v => (float)v));
        Assert.Equal(2, cres32.Real.Length);
    }

    [Fact]
    public void RealRootsOnlyAndEmptyBatchWork()
    {
        var p0 = MonicFromRoots(-2.5, 0.5, 3.0);
        var p1 = new[] { 0.0, 1.0, 0.0, 1.0 };
        double[] coeffs = PackSoa(new[] { p0, p1 });

        var res = PolyppSolver.SolveBatchRealDouble(3, 2, coeffs);
        Assert.Equal(new[] { 3, 1 }, res.Counts);
        var r0 = res.GetRootsFor(0).OrderBy(x => x).ToArray();
        Assert.True(Math.Abs(r0[0] - (-2.5)) < 1e-12);
        Assert.True(Math.Abs(r0[1] - 0.5) < 1e-12);
        Assert.True(Math.Abs(r0[2] - 3.0) < 1e-12);
        Assert.True(Math.Abs(res.GetRootsFor(1)[0]) < 1e-12);

        var res32 = PolyppSolver.SolveBatchRealFloat(3, 2, Array.ConvertAll(coeffs, v => (float)v));
        Assert.Equal(new[] { 3, 1 }, res32.Counts);

        var empty = PolyppSolver.SolveBatchDouble(4, 0, Array.Empty<double>());
        Assert.Empty(empty.Real);
    }

    [Fact]
    public void CertifiedWilkinson15AndDiagnosedDegeneratesWork()
    {
        double[] trueRoots = Enumerable.Range(1, 15).Select(k => (double)k).ToArray();
        double[] w15 = MonicFromRoots(trueRoots);
        var cert = PolyppSolver.SolveBatchCertifiedDouble(15, 1, w15, relTol: 1e-12, absTol: 0.0, allowExtended: 1);
        Assert.True(cert.EscalatedCount >= 1);
        Assert.All(cert.Statuses, s => Assert.Equal(PolyppRootStatus.Certified, s));
        var sorted = cert.Real.OrderBy(x => x).ToArray();
        for (int k = 0; k < 15; k++)
        {
            Assert.True(Math.Abs(sorted[k] - trueRoots[k]) < 1e-10);
        }

        double[] coeffs = PackSoa(new[]
        {
            new[] { 2.0, -3.0, 1.0 },
            new[] { -4.0, 2.0, 0.0 },
            new[] { 0.0, 0.0, 0.0 },
            new[] { double.NaN, 1.0, 1.0 },
        });
        var diag = PolyppSolver.SolveBatchDiagnosedDouble(2, 4, coeffs, new SolveOptions { PolishLevel = PolyppPolishLevel.Standard });
        Assert.NotEqual(PolyppStatus.Ok, diag.Status);
        Assert.Equal(PolyppStatus.Ok, diag.LaneStatus[0]);
        Assert.Equal(2, diag.EffectiveDegree[0]);
        Assert.Equal(PolyppStatus.Ok, diag.LaneStatus[1]);
        Assert.Equal(1, diag.EffectiveDegree[1]);
        Assert.Equal(PolyppStatus.ZeroPoly, diag.LaneStatus[2]);
        Assert.Equal(-1, diag.EffectiveDegree[2]);
        Assert.Equal(PolyppStatus.NonFinite, diag.LaneStatus[3]);
        Assert.Equal(-1, diag.EffectiveDegree[3]);

        double[] cr = { -5.0, 2.0, 1.0 };
        double[] ci = { -5.0, -3.0, 0.0 };
        var cdiag = PolyppSolver.SolveBatchDiagnosedComplexDouble(2, 1, cr, ci);
        Assert.Equal(PolyppStatus.Ok, cdiag.Status);
        Assert.All(cdiag.Berr, b => Assert.True(b < 1e-12));
    }

    [Fact]
    public void WarmStartContinuationHitsAfterColdStep()
    {
        const int n = 16;
        const int degree = 8;
        double[] basePoly = MonicFromRoots(
            Enumerable.Range(1, degree).Select(k => Math.Cos(Math.PI * (2 * k - 1) / (2.0 * degree))).ToArray());
        var polys = Enumerable.Range(0, n).Select(i =>
        {
            var p = (double[])basePoly.Clone();
            p[0] += 1e-5 * i;
            return p;
        }).ToList();
        double[] coeffs = PackSoa(polys);

        var state = new WarmStartState(degree, n);
        var (hits0, _) = PolyppSolver.SolveBatchWarmDouble(degree, n, coeffs, state);
        Assert.Equal(0, hits0);

        for (int i = 0; i < n; i++)
        {
            coeffs[i] += 1e-7;
        }
        var tryRes = PolyppSolver.TrySolveBatchWarmDouble(degree, n, coeffs, state);
        Assert.Equal(n, tryRes.Hits);
        Assert.All(tryRes.HitMask, m => Assert.Equal((byte)1, m));
    }

    [Fact]
    public void BoundedIntervalFirstRootAndParallelBitExactParity()
    {
        const int n = 128;
        const int degree = 4;
        var polys = new List<double[]>(n);
        for (int i = 0; i < n; i++)
        {
            if (i % 2 == 0)
            {
                double s = 1e-4 * i;
                polys.Add(MonicFromRoots(-0.5, 0.25 + s, 0.75 + s, 1.5));
            }
            else
            {
                polys.Add(MonicFromRoots(2.0, 3.0, 4.0, 5.0));
            }
        }
        double[] coeffs = PackSoa(polys);

        var iv = PolyppSolver.SolveBatchIntervalDouble(degree, n, coeffs);
        Assert.Equal(2, iv.Counts[0]);
        Assert.True(Math.Abs(iv.GetRootsFor(0)[0] - 0.25) < 1e-12);
        Assert.True(Math.Abs(iv.GetRootsFor(0)[1] - 0.75) < 1e-12);
        Assert.Equal(0, iv.Counts[1]);

        float[] coeffsF32 = Array.ConvertAll(coeffs, v => (float)v);
        var iv32 = PolyppSolver.SolveBatchIntervalFloat(degree, n, coeffsF32);
        Assert.Equal(2, iv32.Counts[0]);
        var fr32 = PolyppSolver.SolveBatchFirstRootFloat(degree, n, coeffsF32);
        Assert.Equal((byte)1, fr32.HitMask[0]);
        Assert.Equal((byte)0, fr32.HitMask[1]);

        var seq = PolyppSolver.SolveBatchDouble(degree, n, coeffs);
        var par = PolyppSolver.SolveBatchDoubleParallel(degree, n, coeffs, numThreads: 4);
        Assert.Equal(seq.Real, par.Real);
        Assert.Equal(seq.Imag, par.Imag);

        var frSeq = PolyppSolver.SolveBatchFirstRootDouble(degree, n, coeffs);
        var frPar = PolyppSolver.SolveBatchFirstRootDoubleParallel(degree, n, coeffs, numThreads: 4);
        Assert.Equal(frSeq.HitMask, frPar.HitMask);
        Assert.Equal(frSeq.FirstRoot, frPar.FirstRoot);
    }
}
