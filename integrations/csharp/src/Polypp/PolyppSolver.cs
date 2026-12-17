// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

using System.Runtime.InteropServices;
using Polypp.Native;

namespace Polypp;

/// <summary>
/// Safe, idiomatic C# wrapper over the prebuilt <c>polypp</c> C11 Binary SDK.
/// </summary>
public static unsafe class PolyppSolver
{
    private static void ValidateBatch(int degree, int n, int coeffLength, string paramName)
    {
        if (degree < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(degree), "Degree must be >= 1.");
        }
        if (n < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(n), "Batch size must be >= 0.");
        }
        int expected = checked((degree + 1) * n);
        if (coeffLength != expected)
        {
            throw new ArgumentException($"Expected length (degree + 1) * n = {expected}, got {coeffLength}.", paramName);
        }
    }

    private static PolyppOptionsNative ToNativeOptions(SolveOptions? options)
    {
        PolyppOptionsNative raw = default;
        NativeMethods.polypp_options_init(&raw);
        if (options is not null)
        {
            raw.RelTol = options.RelTol;
            raw.AbsTol = options.AbsTol;
            raw.CoeffUncertainty = options.CoeffUncertainty;
            raw.PolishLevel = (int)options.PolishLevel;
            raw.ScalingMode = (int)options.ScalingMode;
            raw.MaxIters = options.MaxIters;
            raw.RowStride = (nuint)Math.Max(0, options.RowStride);
        }
        return raw;
    }

    private static List<(int Start, int Count)> ComputeAlignedSlices(int n, int numThreads)
    {
        int threads = numThreads <= 0 ? Environment.ProcessorCount : numThreads;
        threads = Math.Min(threads, Math.Max(1, n));
        if (threads <= 1 || n < 16)
        {
            return new List<(int, int)> { (0, n) };
        }
        int rawChunk = (n + threads - 1) / threads;
        int alignedChunk = ((rawChunk + 7) / 8) * 8;
        var slices = new List<(int, int)>(threads);
        for (int start = 0; start < n; start += alignedChunk)
        {
            slices.Add((start, Math.Min(alignedChunk, n - start)));
        }
        return slices;
    }

    // -----------------------------------------------------------------------
    // 1. Version, capabilities, and runtime CPU backend dispatch
    // -----------------------------------------------------------------------

    public static PolyppVersion GetVersion()
    {
        int major = 0, minor = 0, patch = 0;
        NativeMethods.polypp_get_version(&major, &minor, &patch);
        return new PolyppVersion(major, minor, patch);
    }

    public static PolyppCapabilities GetCapabilities()
    {
        int hasAvx2 = 0, hasFma = 0, maxDeg = 0;
        NativeMethods.polypp_get_capabilities(&hasAvx2, &hasFma, &maxDeg);
        var active = (PolyppIsa)NativeMethods.polypp_get_active_isa();
        return new PolyppCapabilities(
            hasAvx2 != 0,
            hasFma != 0,
            maxDeg,
            active,
            GetIsaName(active),
            (PolyppIsaBits)NativeMethods.polypp_get_compiled_isas(),
            (PolyppIsaBits)NativeMethods.polypp_get_detected_isas());
    }

    public static string GetIsaName(PolyppIsa isa)
    {
        nint ptr = NativeMethods.polypp_isa_name((int)isa);
        return ptr == nint.Zero ? "unknown" : Marshal.PtrToStringUTF8(ptr) ?? "unknown";
    }

    public static string GetStatusString(PolyppStatus status)
    {
        nint ptr = NativeMethods.polypp_status_string((int)status);
        return ptr == nint.Zero ? "UNKNOWN" : Marshal.PtrToStringUTF8(ptr) ?? "UNKNOWN";
    }

    public static int SetActiveIsa(PolyppIsa isa) => NativeMethods.polypp_set_active_isa((int)isa);

    // -----------------------------------------------------------------------
    // 2. General arbitrary-degree batch solvers
    // -----------------------------------------------------------------------

    public static ComplexBatchResult<double> SolveBatchDouble(int degree, int n, ReadOnlySpan<double> coeffsSoa)
    {
        ValidateBatch(degree, n, coeffsSoa.Length, nameof(coeffsSoa));
        int rlen = checked(degree * n);
        var re = new double[rlen];
        var im = new double[rlen];
        if (n > 0)
        {
            fixed (double* cPtr = coeffsSoa)
            fixed (double* rePtr = re)
            fixed (double* imPtr = im)
            {
                NativeMethods.polypp_solve_batch_double(degree, (nuint)n, cPtr, rePtr, imPtr);
            }
        }
        return new ComplexBatchResult<double>(degree, n, re, im);
    }

    public static ComplexBatchResult<double> SolveBatchDoubleParallel(int degree, int n, double[] coeffsSoa, int numThreads = 0)
    {
        ValidateBatch(degree, n, coeffsSoa.Length, nameof(coeffsSoa));
        int rlen = checked(degree * n);
        var re = new double[rlen];
        var im = new double[rlen];
        if (n == 0)
        {
            return new ComplexBatchResult<double>(degree, n, re, im);
        }
        var slices = ComputeAlignedSlices(n, numThreads);
        if (slices.Count == 1)
        {
            return SolveBatchDouble(degree, n, coeffsSoa);
        }

        GCHandle hC = GCHandle.Alloc(coeffsSoa, GCHandleType.Pinned);
        GCHandle hRe = GCHandle.Alloc(re, GCHandleType.Pinned);
        GCHandle hIm = GCHandle.Alloc(im, GCHandleType.Pinned);
        try
        {
            nint cBase = hC.AddrOfPinnedObject();
            nint reBase = hRe.AddrOfPinnedObject();
            nint imBase = hIm.AddrOfPinnedObject();
            Parallel.For(0, slices.Count, idx =>
            {
                var (start, count) = slices[idx];
                NativeMethods.polypp_solve_batch_double_strided(
                    degree,
                    (nuint)count,
                    ((double*)cBase) + start,
                    ((double*)reBase) + start,
                    ((double*)imBase) + start,
                    (nuint)n);
            });
        }
        finally
        {
            hC.Free();
            hRe.Free();
            hIm.Free();
        }
        return new ComplexBatchResult<double>(degree, n, re, im);
    }

    public static ComplexBatchResult<float> SolveBatchFloat(int degree, int n, ReadOnlySpan<float> coeffsSoa)
    {
        ValidateBatch(degree, n, coeffsSoa.Length, nameof(coeffsSoa));
        int rlen = checked(degree * n);
        var re = new float[rlen];
        var im = new float[rlen];
        if (n > 0)
        {
            fixed (float* cPtr = coeffsSoa)
            fixed (float* rePtr = re)
            fixed (float* imPtr = im)
            {
                NativeMethods.polypp_solve_batch_float(degree, (nuint)n, cPtr, rePtr, imPtr);
            }
        }
        return new ComplexBatchResult<float>(degree, n, re, im);
    }

    public static ComplexBatchResult<double> SolveBatchComplexDouble(int degree, int n, ReadOnlySpan<double> crSoa, ReadOnlySpan<double> ciSoa)
    {
        ValidateBatch(degree, n, crSoa.Length, nameof(crSoa));
        ValidateBatch(degree, n, ciSoa.Length, nameof(ciSoa));
        int rlen = checked(degree * n);
        var re = new double[rlen];
        var im = new double[rlen];
        if (n > 0)
        {
            fixed (double* crPtr = crSoa)
            fixed (double* ciPtr = ciSoa)
            fixed (double* rePtr = re)
            fixed (double* imPtr = im)
            {
                NativeMethods.polypp_solve_batch_cmplx_double(degree, (nuint)n, crPtr, ciPtr, rePtr, imPtr);
            }
        }
        return new ComplexBatchResult<double>(degree, n, re, im);
    }

    public static ComplexBatchResult<float> SolveBatchComplexFloat(int degree, int n, ReadOnlySpan<float> crSoa, ReadOnlySpan<float> ciSoa)
    {
        ValidateBatch(degree, n, crSoa.Length, nameof(crSoa));
        ValidateBatch(degree, n, ciSoa.Length, nameof(ciSoa));
        int rlen = checked(degree * n);
        var re = new float[rlen];
        var im = new float[rlen];
        if (n > 0)
        {
            fixed (float* crPtr = crSoa)
            fixed (float* ciPtr = ciSoa)
            fixed (float* rePtr = re)
            fixed (float* imPtr = im)
            {
                NativeMethods.polypp_solve_batch_cmplx_float(degree, (nuint)n, crPtr, ciPtr, rePtr, imPtr);
            }
        }
        return new ComplexBatchResult<float>(degree, n, re, im);
    }

    // -----------------------------------------------------------------------
    // 3. Real-roots-only batch solvers
    // -----------------------------------------------------------------------

    public static RealBatchResult<double> SolveBatchRealDouble(int degree, int n, ReadOnlySpan<double> coeffsSoa)
    {
        ValidateBatch(degree, n, coeffsSoa.Length, nameof(coeffsSoa));
        var roots = new double[checked(degree * n)];
        var counts = new int[n];
        if (n > 0)
        {
            fixed (double* cPtr = coeffsSoa)
            fixed (double* rPtr = roots)
            fixed (int* nPtr = counts)
            {
                NativeMethods.polypp_solve_batch_real_double(degree, (nuint)n, cPtr, rPtr, nPtr);
            }
        }
        return new RealBatchResult<double>(degree, n, roots, counts);
    }

    public static RealBatchResult<float> SolveBatchRealFloat(int degree, int n, ReadOnlySpan<float> coeffsSoa)
    {
        ValidateBatch(degree, n, coeffsSoa.Length, nameof(coeffsSoa));
        var roots = new float[checked(degree * n)];
        var counts = new int[n];
        if (n > 0)
        {
            fixed (float* cPtr = coeffsSoa)
            fixed (float* rPtr = roots)
            fixed (int* nPtr = counts)
            {
                NativeMethods.polypp_solve_batch_real_float(degree, (nuint)n, cPtr, rPtr, nPtr);
            }
        }
        return new RealBatchResult<float>(degree, n, roots, counts);
    }

    // -----------------------------------------------------------------------
    // 4. Warm-start continuation batch solvers
    // -----------------------------------------------------------------------

    public static (int Hits, ComplexBatchResult<double> Result) SolveBatchWarmDouble(
        int degree, int n, ReadOnlySpan<double> coeffsSoa, WarmStartState state, int maxIters = 8, double tol = 0.0)
    {
        ValidateBatch(degree, n, coeffsSoa.Length, nameof(coeffsSoa));
        if (state.Degree != degree || state.BatchSize != n)
        {
            throw new ArgumentException("WarmStartState dimensions do not match batch.", nameof(state));
        }
        int rlen = checked(degree * n);
        var re = new double[rlen];
        var im = new double[rlen];
        int hits = 0;
        if (n > 0)
        {
            fixed (double* cPtr = coeffsSoa)
            fixed (double* rePtr = re)
            fixed (double* imPtr = im)
            fixed (double* hRePtr = state.HintsReal)
            fixed (double* hImPtr = state.HintsImag)
            fixed (byte* hValPtr = state.HintsValid)
            {
                hits = (int)NativeMethods.polypp_solve_batch_warm_double(
                    degree, (nuint)n, cPtr, rePtr, imPtr, hRePtr, hImPtr, hValPtr, maxIters, tol);
            }
        }
        return (hits, new ComplexBatchResult<double>(degree, n, re, im));
    }

    public static TryWarmResult TrySolveBatchWarmDouble(
        int degree, int n, ReadOnlySpan<double> coeffsSoa, WarmStartState state, int maxIters = 8, double tol = 0.0)
    {
        ValidateBatch(degree, n, coeffsSoa.Length, nameof(coeffsSoa));
        if (state.Degree != degree || state.BatchSize != n)
        {
            throw new ArgumentException("WarmStartState dimensions do not match batch.", nameof(state));
        }
        int rlen = checked(degree * n);
        var re = new double[rlen];
        var im = new double[rlen];
        var hitMask = new byte[n];
        int hits = 0;
        if (n > 0)
        {
            fixed (double* cPtr = coeffsSoa)
            fixed (double* rePtr = re)
            fixed (double* imPtr = im)
            fixed (double* hRePtr = state.HintsReal)
            fixed (double* hImPtr = state.HintsImag)
            fixed (byte* hValPtr = state.HintsValid)
            fixed (byte* mPtr = hitMask)
            {
                hits = (int)NativeMethods.polypp_try_solve_batch_warm_double(
                    degree, (nuint)n, cPtr, rePtr, imPtr, hRePtr, hImPtr, hValPtr, mPtr, maxIters, tol);
            }
        }
        return new TryWarmResult { Hits = hits, Real = re, Imag = im, HitMask = hitMask };
    }

    // -----------------------------------------------------------------------
    // 5. Certified adaptive-precision batch solvers
    // -----------------------------------------------------------------------

    public static CertifiedBatchResult SolveBatchCertifiedDouble(
        int degree, int n, ReadOnlySpan<double> coeffsSoa, double relTol = 1e-12, double absTol = 0.0, int allowExtended = 1)
    {
        ValidateBatch(degree, n, coeffsSoa.Length, nameof(coeffsSoa));
        int rlen = checked(degree * n);
        var re = new double[rlen];
        var im = new double[rlen];
        var radii = new double[rlen];
        var cids = new int[rlen];
        var rawStatus = new byte[rlen];
        int escalated = 0;
        if (n > 0)
        {
            fixed (double* cPtr = coeffsSoa)
            fixed (double* rePtr = re)
            fixed (double* imPtr = im)
            fixed (double* radPtr = radii)
            fixed (int* cidPtr = cids)
            fixed (byte* stPtr = rawStatus)
            {
                escalated = (int)NativeMethods.polypp_solve_batch_certified_double(
                    degree, (nuint)n, cPtr, rePtr, imPtr, radPtr, cidPtr, stPtr, relTol, absTol, allowExtended);
            }
        }
        var statuses = Array.ConvertAll(rawStatus, b => (PolyppRootStatus)b);
        return new CertifiedBatchResult
        {
            Degree = degree,
            BatchSize = n,
            Real = re,
            Imag = im,
            Radii = radii,
            ClusterIds = cids,
            Statuses = statuses,
            EscalatedCount = escalated,
        };
    }

    // -----------------------------------------------------------------------
    // 6. Diagnosed batch solvers
    // -----------------------------------------------------------------------

    public static DiagnosedBatchResult SolveBatchDiagnosedDouble(
        int degree, int n, ReadOnlySpan<double> coeffsSoa, SolveOptions? options = null)
    {
        ValidateBatch(degree, n, coeffsSoa.Length, nameof(coeffsSoa));
        int rlen = checked(degree * n);
        var re = new double[rlen];
        var im = new double[rlen];
        var radii = new double[rlen];
        var cond = new double[rlen];
        var berr = new double[rlen];
        var cids = new int[rlen];
        var rawRootStatus = new byte[rlen];
        var effDeg = new int[n];
        var rawLaneStatus = new byte[n];

        var rawOpts = ToNativeOptions(options);
        PolyppDiagnosticsNative diag = default;
        NativeMethods.polypp_diagnostics_init(&diag);

        PolyppStatus status = PolyppStatus.Ok;
        if (n > 0)
        {
            fixed (double* cPtr = coeffsSoa)
            fixed (double* rePtr = re)
            fixed (double* imPtr = im)
            fixed (double* radPtr = radii)
            fixed (double* condPtr = cond)
            fixed (double* berrPtr = berr)
            fixed (int* cidPtr = cids)
            fixed (byte* rstPtr = rawRootStatus)
            fixed (int* edPtr = effDeg)
            fixed (byte* lstPtr = rawLaneStatus)
            {
                diag.RadiiSoa = radPtr;
                diag.CondSoa = condPtr;
                diag.BerrSoa = berrPtr;
                diag.ClusterIdsSoa = cidPtr;
                diag.RootStatusSoa = rstPtr;
                diag.EffectiveDegree = edPtr;
                diag.LaneStatus = lstPtr;
                status = (PolyppStatus)NativeMethods.polypp_solve_batch_diagnosed_double(
                    degree, (nuint)n, cPtr, rePtr, imPtr, &rawOpts, &diag);
            }
        }

        return new DiagnosedBatchResult
        {
            Status = status,
            StatusName = GetStatusString(status),
            Degree = degree,
            BatchSize = n,
            Real = re,
            Imag = im,
            Radii = radii,
            Cond = cond,
            Berr = berr,
            ClusterIds = cids,
            RootStatuses = Array.ConvertAll(rawRootStatus, b => (PolyppRootStatus)b),
            EffectiveDegree = effDeg,
            LaneStatus = Array.ConvertAll(rawLaneStatus, b => (PolyppStatus)b),
            EscalatedCount = (int)diag.EscalatedCount,
            DeepEscalatedCount = (int)diag.DeepEscalatedCount,
        };
    }

    public static DiagnosedBatchResult SolveBatchDiagnosedComplexDouble(
        int degree, int n, ReadOnlySpan<double> crSoa, ReadOnlySpan<double> ciSoa, SolveOptions? options = null)
    {
        ValidateBatch(degree, n, crSoa.Length, nameof(crSoa));
        ValidateBatch(degree, n, ciSoa.Length, nameof(ciSoa));
        int rlen = checked(degree * n);
        var re = new double[rlen];
        var im = new double[rlen];
        var radii = new double[rlen];
        var cond = new double[rlen];
        var berr = new double[rlen];
        var cids = new int[rlen];
        var rawRootStatus = new byte[rlen];
        var effDeg = new int[n];
        var rawLaneStatus = new byte[n];

        var rawOpts = ToNativeOptions(options);
        PolyppDiagnosticsNative diag = default;
        NativeMethods.polypp_diagnostics_init(&diag);

        PolyppStatus status = PolyppStatus.Ok;
        if (n > 0)
        {
            fixed (double* crPtr = crSoa)
            fixed (double* ciPtr = ciSoa)
            fixed (double* rePtr = re)
            fixed (double* imPtr = im)
            fixed (double* radPtr = radii)
            fixed (double* condPtr = cond)
            fixed (double* berrPtr = berr)
            fixed (int* cidPtr = cids)
            fixed (byte* rstPtr = rawRootStatus)
            fixed (int* edPtr = effDeg)
            fixed (byte* lstPtr = rawLaneStatus)
            {
                diag.RadiiSoa = radPtr;
                diag.CondSoa = condPtr;
                diag.BerrSoa = berrPtr;
                diag.ClusterIdsSoa = cidPtr;
                diag.RootStatusSoa = rstPtr;
                diag.EffectiveDegree = edPtr;
                diag.LaneStatus = lstPtr;
                status = (PolyppStatus)NativeMethods.polypp_solve_batch_diagnosed_cmplx_double(
                    degree, (nuint)n, crPtr, ciPtr, rePtr, imPtr, &rawOpts, &diag);
            }
        }

        return new DiagnosedBatchResult
        {
            Status = status,
            StatusName = GetStatusString(status),
            Degree = degree,
            BatchSize = n,
            Real = re,
            Imag = im,
            Radii = radii,
            Cond = cond,
            Berr = berr,
            ClusterIds = cids,
            RootStatuses = Array.ConvertAll(rawRootStatus, b => (PolyppRootStatus)b),
            EffectiveDegree = effDeg,
            LaneStatus = Array.ConvertAll(rawLaneStatus, b => (PolyppStatus)b),
            EscalatedCount = (int)diag.EscalatedCount,
            DeepEscalatedCount = (int)diag.DeepEscalatedCount,
        };
    }

    // -----------------------------------------------------------------------
    // 7. Bounded-interval and nearest-root batch solvers
    // -----------------------------------------------------------------------

    public static RealBatchResult<double> SolveBatchIntervalDouble(
        int degree, int n, ReadOnlySpan<double> coeffsSoa, double[]? tMin = null, double[]? tMax = null, SolveOptions? options = null)
    {
        ValidateBatch(degree, n, coeffsSoa.Length, nameof(coeffsSoa));
        if (tMin is not null && tMin.Length != n) throw new ArgumentException("tMin length must equal n.", nameof(tMin));
        if (tMax is not null && tMax.Length != n) throw new ArgumentException("tMax length must equal n.", nameof(tMax));
        var roots = new double[checked(degree * n)];
        var counts = new int[n];
        if (n > 0)
        {
            var rawOpts = ToNativeOptions(options);
            fixed (double* cPtr = coeffsSoa)
            fixed (double* tMinPtr = tMin)
            fixed (double* tMaxPtr = tMax)
            fixed (double* rPtr = roots)
            fixed (int* nPtr = counts)
            {
                var st = (PolyppStatus)NativeMethods.polypp_solve_batch_interval_double(
                    degree, (nuint)n, cPtr, tMinPtr, tMaxPtr, rPtr, nPtr, options is null ? null : &rawOpts);
                if (st != PolyppStatus.Ok)
                {
                    throw new PolyppException(st, $"polypp_solve_batch_interval_double failed: {GetStatusString(st)}");
                }
            }
        }
        return new RealBatchResult<double>(degree, n, roots, counts);
    }

    public static RealBatchResult<float> SolveBatchIntervalFloat(
        int degree, int n, ReadOnlySpan<float> coeffsSoa, float[]? tMin = null, float[]? tMax = null, SolveOptions? options = null)
    {
        ValidateBatch(degree, n, coeffsSoa.Length, nameof(coeffsSoa));
        if (tMin is not null && tMin.Length != n) throw new ArgumentException("tMin length must equal n.", nameof(tMin));
        if (tMax is not null && tMax.Length != n) throw new ArgumentException("tMax length must equal n.", nameof(tMax));
        var roots = new float[checked(degree * n)];
        var counts = new int[n];
        if (n > 0)
        {
            var rawOpts = ToNativeOptions(options);
            fixed (float* cPtr = coeffsSoa)
            fixed (float* tMinPtr = tMin)
            fixed (float* tMaxPtr = tMax)
            fixed (float* rPtr = roots)
            fixed (int* nPtr = counts)
            {
                var st = (PolyppStatus)NativeMethods.polypp_solve_batch_interval_float(
                    degree, (nuint)n, cPtr, tMinPtr, tMaxPtr, rPtr, nPtr, options is null ? null : &rawOpts);
                if (st != PolyppStatus.Ok)
                {
                    throw new PolyppException(st, $"polypp_solve_batch_interval_float failed: {GetStatusString(st)}");
                }
            }
        }
        return new RealBatchResult<float>(degree, n, roots, counts);
    }

    public static FirstRootResult<double> SolveBatchFirstRootDouble(
        int degree, int n, ReadOnlySpan<double> coeffsSoa, double[]? tMin = null, double[]? tMax = null, SolveOptions? options = null)
    {
        ValidateBatch(degree, n, coeffsSoa.Length, nameof(coeffsSoa));
        if (tMin is not null && tMin.Length != n) throw new ArgumentException("tMin length must equal n.", nameof(tMin));
        if (tMax is not null && tMax.Length != n) throw new ArgumentException("tMax length must equal n.", nameof(tMax));
        var firstRoot = new double[n];
        var hitMask = new byte[n];
        if (n > 0)
        {
            var rawOpts = ToNativeOptions(options);
            fixed (double* cPtr = coeffsSoa)
            fixed (double* tMinPtr = tMin)
            fixed (double* tMaxPtr = tMax)
            fixed (double* frPtr = firstRoot)
            fixed (byte* hmPtr = hitMask)
            {
                var st = (PolyppStatus)NativeMethods.polypp_solve_batch_first_root_double(
                    degree, (nuint)n, cPtr, tMinPtr, tMaxPtr, frPtr, hmPtr, options is null ? null : &rawOpts);
                if (st != PolyppStatus.Ok)
                {
                    throw new PolyppException(st, $"polypp_solve_batch_first_root_double failed: {GetStatusString(st)}");
                }
            }
        }
        return new FirstRootResult<double>(firstRoot, hitMask);
    }

    public static FirstRootResult<double> SolveBatchFirstRootDoubleParallel(
        int degree, int n, double[] coeffsSoa, double[]? tMin = null, double[]? tMax = null, int numThreads = 0)
    {
        ValidateBatch(degree, n, coeffsSoa.Length, nameof(coeffsSoa));
        if (tMin is not null && tMin.Length != n) throw new ArgumentException("tMin length must equal n.", nameof(tMin));
        if (tMax is not null && tMax.Length != n) throw new ArgumentException("tMax length must equal n.", nameof(tMax));
        var firstRoot = new double[n];
        var hitMask = new byte[n];
        if (n == 0)
        {
            return new FirstRootResult<double>(firstRoot, hitMask);
        }
        var slices = ComputeAlignedSlices(n, numThreads);
        if (slices.Count == 1)
        {
            return SolveBatchFirstRootDouble(degree, n, coeffsSoa, tMin, tMax);
        }

        GCHandle hC = GCHandle.Alloc(coeffsSoa, GCHandleType.Pinned);
        GCHandle hFr = GCHandle.Alloc(firstRoot, GCHandleType.Pinned);
        GCHandle hHm = GCHandle.Alloc(hitMask, GCHandleType.Pinned);
        GCHandle? hTMin = tMin is not null ? GCHandle.Alloc(tMin, GCHandleType.Pinned) : null;
        GCHandle? hTMax = tMax is not null ? GCHandle.Alloc(tMax, GCHandleType.Pinned) : null;
        try
        {
            nint cBase = hC.AddrOfPinnedObject();
            nint frBase = hFr.AddrOfPinnedObject();
            nint hmBase = hHm.AddrOfPinnedObject();
            nint tMinBase = hTMin.HasValue ? hTMin.Value.AddrOfPinnedObject() : nint.Zero;
            nint tMaxBase = hTMax.HasValue ? hTMax.Value.AddrOfPinnedObject() : nint.Zero;
            int worstStatus = 0;

            Parallel.For(0, slices.Count, idx =>
            {
                var (start, count) = slices[idx];
                PolyppOptionsNative opts = default;
                NativeMethods.polypp_options_init(&opts);
                opts.RowStride = (nuint)n;
                int st = NativeMethods.polypp_solve_batch_first_root_double(
                    degree,
                    (nuint)count,
                    ((double*)cBase) + start,
                    tMinBase == nint.Zero ? null : ((double*)tMinBase) + start,
                    tMaxBase == nint.Zero ? null : ((double*)tMaxBase) + start,
                    ((double*)frBase) + start,
                    ((byte*)hmBase) + start,
                    &opts);
                if (st != 0)
                {
                    Interlocked.CompareExchange(ref worstStatus, st, 0);
                }
            });

            if (worstStatus != 0)
            {
                var st = (PolyppStatus)worstStatus;
                throw new PolyppException(st, $"polypp_solve_batch_first_root_double failed: {GetStatusString(st)}");
            }
        }
        finally
        {
            hC.Free();
            hFr.Free();
            hHm.Free();
            hTMin?.Free();
            hTMax?.Free();
        }
        return new FirstRootResult<double>(firstRoot, hitMask);
    }

    public static FirstRootResult<float> SolveBatchFirstRootFloat(
        int degree, int n, ReadOnlySpan<float> coeffsSoa, float[]? tMin = null, float[]? tMax = null, SolveOptions? options = null)
    {
        ValidateBatch(degree, n, coeffsSoa.Length, nameof(coeffsSoa));
        if (tMin is not null && tMin.Length != n) throw new ArgumentException("tMin length must equal n.", nameof(tMin));
        if (tMax is not null && tMax.Length != n) throw new ArgumentException("tMax length must equal n.", nameof(tMax));
        var firstRoot = new float[n];
        var hitMask = new byte[n];
        if (n > 0)
        {
            var rawOpts = ToNativeOptions(options);
            fixed (float* cPtr = coeffsSoa)
            fixed (float* tMinPtr = tMin)
            fixed (float* tMaxPtr = tMax)
            fixed (float* frPtr = firstRoot)
            fixed (byte* hmPtr = hitMask)
            {
                var st = (PolyppStatus)NativeMethods.polypp_solve_batch_first_root_float(
                    degree, (nuint)n, cPtr, tMinPtr, tMaxPtr, frPtr, hmPtr, options is null ? null : &rawOpts);
                if (st != PolyppStatus.Ok)
                {
                    throw new PolyppException(st, $"polypp_solve_batch_first_root_float failed: {GetStatusString(st)}");
                }
            }
        }
        return new FirstRootResult<float>(firstRoot, hitMask);
    }
}
