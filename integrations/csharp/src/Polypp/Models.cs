// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

using System.Numerics;

namespace Polypp;

public readonly record struct PolyppVersion(int Major, int Minor, int Patch)
{
    public override string ToString() => $"{Major}.{Minor}.{Patch}";
}

public readonly record struct PolyppCapabilities(
    bool HasAvx2,
    bool HasFma,
    int MaxBatchDegree,
    PolyppIsa ActiveIsa,
    string ActiveIsaName,
    PolyppIsaBits CompiledIsas,
    PolyppIsaBits DetectedIsas);

public sealed class SolveOptions
{
    public double RelTol { get; set; } = 0.0;
    public double AbsTol { get; set; } = 0.0;
    public double CoeffUncertainty { get; set; } = 0.0;
    public PolyppPolishLevel PolishLevel { get; set; } = PolyppPolishLevel.Standard;
    public PolyppScalingMode ScalingMode { get; set; } = PolyppScalingMode.Auto;
    public int MaxIters { get; set; } = 0;
    public int RowStride { get; set; } = 0;
}

public sealed class ComplexBatchResult<T> where T : struct
{
    public int Degree { get; }
    public int BatchSize { get; }
    public T[] Real { get; }
    public T[] Imag { get; }

    public ComplexBatchResult(int degree, int batchSize, T[] real, T[] imag)
    {
        Degree = degree;
        BatchSize = batchSize;
        Real = real;
        Imag = imag;
    }

    public (T Re, T Im) GetRoot(int polyIndex, int rootIndex)
    {
        int offset = rootIndex * BatchSize + polyIndex;
        return (Real[offset], Imag[offset]);
    }
}

public static class ComplexBatchResultExtensions
{
    public static Complex GetComplexRoot(this ComplexBatchResult<double> result, int polyIndex, int rootIndex)
    {
        var (re, im) = result.GetRoot(polyIndex, rootIndex);
        return new Complex(re, im);
    }
}

public sealed class RealBatchResult<T> where T : struct
{
    public int Degree { get; }
    public int BatchSize { get; }
    public T[] Roots { get; }
    public int[] Counts { get; }

    public RealBatchResult(int degree, int batchSize, T[] roots, int[] counts)
    {
        Degree = degree;
        BatchSize = batchSize;
        Roots = roots;
        Counts = counts;
    }

    public T[] GetRootsFor(int polyIndex)
    {
        int count = Math.Max(0, Counts[polyIndex]);
        var output = new T[count];
        for (int k = 0; k < count; k++)
        {
            output[k] = Roots[k * BatchSize + polyIndex];
        }
        return output;
    }
}

public sealed class CertifiedBatchResult
{
    public int Degree { get; init; }
    public int BatchSize { get; init; }
    public required double[] Real { get; init; }
    public required double[] Imag { get; init; }
    public required double[] Radii { get; init; }
    public required int[] ClusterIds { get; init; }
    public required PolyppRootStatus[] Statuses { get; init; }
    public int EscalatedCount { get; init; }
}

public sealed class DiagnosedBatchResult
{
    public PolyppStatus Status { get; init; }
    public required string StatusName { get; init; }
    public int Degree { get; init; }
    public int BatchSize { get; init; }
    public required double[] Real { get; init; }
    public required double[] Imag { get; init; }
    public required double[] Radii { get; init; }
    public required double[] Cond { get; init; }
    public required double[] Berr { get; init; }
    public required int[] ClusterIds { get; init; }
    public required PolyppRootStatus[] RootStatuses { get; init; }
    public required int[] EffectiveDegree { get; init; }
    public required PolyppStatus[] LaneStatus { get; init; }
    public int EscalatedCount { get; init; }
    public int DeepEscalatedCount { get; init; }
}

public sealed class FirstRootResult<T> where T : struct
{
    public T[] FirstRoot { get; }
    public byte[] HitMask { get; }

    public FirstRootResult(T[] firstRoot, byte[] hitMask)
    {
        FirstRoot = firstRoot;
        HitMask = hitMask;
    }
}

public sealed class WarmStartState
{
    public int Degree { get; }
    public int BatchSize { get; }
    public double[] HintsReal { get; }
    public double[] HintsImag { get; }
    public byte[] HintsValid { get; }

    public WarmStartState(int degree, int batchSize)
    {
        if (degree < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(degree), "Degree must be >= 1.");
        }
        if (batchSize < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(batchSize), "Batch size must be >= 0.");
        }
        Degree = degree;
        BatchSize = batchSize;
        HintsReal = new double[checked(degree * batchSize)];
        HintsImag = new double[checked(degree * batchSize)];
        HintsValid = new byte[batchSize];
    }

    public void Reset() => Array.Clear(HintsValid);
}

public sealed class TryWarmResult
{
    public int Hits { get; init; }
    public required double[] Real { get; init; }
    public required double[] Imag { get; init; }
    public required byte[] HitMask { get; init; }
}
