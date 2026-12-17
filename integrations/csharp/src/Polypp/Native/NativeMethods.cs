// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

using System.Reflection;
using System.Runtime.InteropServices;

namespace Polypp.Native;

/// <summary>
/// Raw P/Invoke declarations for all 40 functions in <c>polypp_capi.h</c>.
/// </summary>
public static unsafe class NativeMethods
{
    private const string LibName = "polypp";

    static NativeMethods()
    {
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, ResolvePolyppLibrary);
    }

    private static nint ResolvePolyppLibrary(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (!string.Equals(libraryName, LibName, StringComparison.Ordinal))
        {
            return nint.Zero;
        }

        string? explicitPath = Environment.GetEnvironmentVariable("POLYPP_LIB_PATH");
        if (!string.IsNullOrWhiteSpace(explicitPath) && File.Exists(explicitPath))
        {
            if (NativeLibrary.TryLoad(explicitPath, out nint handle))
            {
                return handle;
            }
        }

        string[] candidateNames = OperatingSystem.IsWindows()
            ? new[] { "polypp.dll", "libpolypp.dll" }
            : OperatingSystem.IsMacOS()
                ? new[] { "libpolypp.dylib" }
                : new[] { "libpolypp.so", "libpolypp.so.2" };

        string[] subdirs = OperatingSystem.IsWindows()
            ? new[] { "bin", "lib", "" }
            : new[] { "lib", "lib64", "" };

        var roots = new List<string>();
        string? sdkDir = Environment.GetEnvironmentVariable("POLYPP_SDK_DIR");
        if (!string.IsNullOrWhiteSpace(sdkDir))
        {
            roots.Add(sdkDir);
        }

        string? cmakePrefix = Environment.GetEnvironmentVariable("CMAKE_PREFIX_PATH");
        if (!string.IsNullOrWhiteSpace(cmakePrefix))
        {
            char sep = OperatingSystem.IsWindows() ? ';' : ':';
            foreach (string entry in cmakePrefix.Split(sep, StringSplitOptions.RemoveEmptyEntries))
            {
                roots.Add(entry);
            }
        }

        roots.Add("/usr/local");
        roots.Add("/usr");
        roots.Add("/opt/homebrew");

        foreach (string root in roots)
        {
            foreach (string sub in subdirs)
            {
                string dir = string.IsNullOrEmpty(sub) ? root : Path.Combine(root, sub);
                if (!Directory.Exists(dir))
                {
                    continue;
                }
                foreach (string fileName in candidateNames)
                {
                    string full = Path.Combine(dir, fileName);
                    if (File.Exists(full) && NativeLibrary.TryLoad(full, out nint handle))
                    {
                        return handle;
                    }
                }
            }
        }

        foreach (string fileName in candidateNames)
        {
            if (NativeLibrary.TryLoad(fileName, assembly, searchPath, out nint handle))
            {
                return handle;
            }
        }

        return nint.Zero;
    }

    // 1. Version, capabilities, and runtime CPU backend dispatch (7 functions)
    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_get_version(int* major, int* minor, int* patch);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_get_capabilities(int* hasAvx2, int* hasFma, int* maxBatchDegree);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern int polypp_get_active_isa();

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern nint polypp_isa_name(int isa);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern uint polypp_get_compiled_isas();

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern uint polypp_get_detected_isas();

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern int polypp_set_active_isa(int isa);

    // 2. General arbitrary-degree batch solvers (8 functions)
    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_solve_batch_double(int degree, nuint n, double* coeffsSoa, double* reSoa, double* imSoa);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_solve_batch_double_strided(int degree, nuint n, double* coeffsSoa, double* reSoa, double* imSoa, nuint rowStride);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_solve_batch_float(int degree, nuint n, float* coeffsSoa, float* reSoa, float* imSoa);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_solve_batch_float_strided(int degree, nuint n, float* coeffsSoa, float* reSoa, float* imSoa, nuint rowStride);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_solve_batch_cmplx_double(int degree, nuint n, double* crSoa, double* ciSoa, double* reSoa, double* imSoa);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_solve_batch_cmplx_double_strided(int degree, nuint n, double* crSoa, double* ciSoa, double* reSoa, double* imSoa, nuint rowStride);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_solve_batch_cmplx_float(int degree, nuint n, float* crSoa, float* ciSoa, float* reSoa, float* imSoa);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_solve_batch_cmplx_float_strided(int degree, nuint n, float* crSoa, float* ciSoa, float* reSoa, float* imSoa, nuint rowStride);

    // 3. Real-roots-only batch solvers (4 functions)
    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_solve_batch_real_double(int degree, nuint n, double* coeffsSoa, double* realRootsSoa, int* nreal);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_solve_batch_real_double_strided(int degree, nuint n, double* coeffsSoa, double* realRootsSoa, int* nreal, nuint rowStride);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_solve_batch_real_float(int degree, nuint n, float* coeffsSoa, float* realRootsSoa, int* nreal);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_solve_batch_real_float_strided(int degree, nuint n, float* coeffsSoa, float* realRootsSoa, int* nreal, nuint rowStride);

    // 4. Warm-start continuation batch solvers (8 functions)
    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern nuint polypp_try_solve_batch_warm_double(int degree, nuint n, double* coeffsSoa, double* reSoa, double* imSoa, double* hintsReSoa, double* hintsImSoa, byte* hintsValid, byte* hitMask, int maxIters, double tol);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern nuint polypp_try_solve_batch_warm_double_strided(int degree, nuint n, double* coeffsSoa, double* reSoa, double* imSoa, double* hintsReSoa, double* hintsImSoa, byte* hintsValid, byte* hitMask, int maxIters, double tol, nuint rowStride);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern nuint polypp_solve_batch_warm_double(int degree, nuint n, double* coeffsSoa, double* reSoa, double* imSoa, double* hintsReSoa, double* hintsImSoa, byte* hintsValid, int maxIters, double tol);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern nuint polypp_solve_batch_warm_double_strided(int degree, nuint n, double* coeffsSoa, double* reSoa, double* imSoa, double* hintsReSoa, double* hintsImSoa, byte* hintsValid, int maxIters, double tol, nuint rowStride);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern nuint polypp_try_solve_batch_warm_cmplx_double(int degree, nuint n, double* crSoa, double* ciSoa, double* reSoa, double* imSoa, double* hintsReSoa, double* hintsImSoa, byte* hintsValid, byte* hitMask, int maxIters, double tol);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern nuint polypp_try_solve_batch_warm_cmplx_double_strided(int degree, nuint n, double* crSoa, double* ciSoa, double* reSoa, double* imSoa, double* hintsReSoa, double* hintsImSoa, byte* hintsValid, byte* hitMask, int maxIters, double tol, nuint rowStride);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern nuint polypp_solve_batch_warm_cmplx_double(int degree, nuint n, double* crSoa, double* ciSoa, double* reSoa, double* imSoa, double* hintsReSoa, double* hintsImSoa, byte* hintsValid, int maxIters, double tol);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern nuint polypp_solve_batch_warm_cmplx_double_strided(int degree, nuint n, double* crSoa, double* ciSoa, double* reSoa, double* imSoa, double* hintsReSoa, double* hintsImSoa, byte* hintsValid, int maxIters, double tol, nuint rowStride);

    // 5. Certified adaptive-precision batch solvers (4 functions)
    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern nuint polypp_solve_batch_certified_double(int degree, nuint n, double* coeffsSoa, double* reSoa, double* imSoa, double* outRadiiSoa, int* outClusterIdsSoa, byte* outStatusSoa, double relTol, double absTol, int allowDd106);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern nuint polypp_solve_batch_certified_double_strided(int degree, nuint n, double* coeffsSoa, double* reSoa, double* imSoa, double* outRadiiSoa, int* outClusterIdsSoa, byte* outStatusSoa, double relTol, double absTol, int allowDd106, nuint rowStride);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern nuint polypp_solve_batch_certified_cmplx_double(int degree, nuint n, double* crSoa, double* ciSoa, double* reSoa, double* imSoa, double* outRadiiSoa, int* outClusterIdsSoa, byte* outStatusSoa, double relTol, double absTol, int allowDd106);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern nuint polypp_solve_batch_certified_cmplx_double_strided(int degree, nuint n, double* crSoa, double* ciSoa, double* reSoa, double* imSoa, double* outRadiiSoa, int* outClusterIdsSoa, byte* outStatusSoa, double relTol, double absTol, int allowDd106, nuint rowStride);

    // 6. Diagnosed batch solvers and versioned helpers (5 functions)
    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern nint polypp_status_string(int status);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_options_init(PolyppOptionsNative* opts);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern void polypp_diagnostics_init(PolyppDiagnosticsNative* diag);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern int polypp_solve_batch_diagnosed_double(int degree, nuint n, double* coeffsSoa, double* reSoa, double* imSoa, PolyppOptionsNative* opts, PolyppDiagnosticsNative* diag);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern int polypp_solve_batch_diagnosed_cmplx_double(int degree, nuint n, double* crSoa, double* ciSoa, double* reSoa, double* imSoa, PolyppOptionsNative* opts, PolyppDiagnosticsNative* diag);

    // 7. Bounded-interval and nearest-root batch solvers (4 functions)
    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern int polypp_solve_batch_interval_float(int degree, nuint n, float* coeffsSoa, float* tMin, float* tMax, float* realRootsSoa, int* nreal, PolyppOptionsNative* opts);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern int polypp_solve_batch_interval_double(int degree, nuint n, double* coeffsSoa, double* tMin, double* tMax, double* realRootsSoa, int* nreal, PolyppOptionsNative* opts);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern int polypp_solve_batch_first_root_float(int degree, nuint n, float* coeffsSoa, float* tMin, float* tMax, float* firstRoot, byte* hitMask, PolyppOptionsNative* opts);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    public static extern int polypp_solve_batch_first_root_double(int degree, nuint n, double* coeffsSoa, double* tMin, double* tMax, double* firstRoot, byte* hitMask, PolyppOptionsNative* opts);
}
