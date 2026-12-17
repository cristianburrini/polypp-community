// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

using System.Runtime.InteropServices;

namespace Polypp.Native;

/// <summary>
/// Binary-compatible layout of <c>polypp_options_t</c> from <c>polypp_capi.h</c>.
/// Initialize with <see cref="NativeMethods.polypp_options_init"/> before setting fields.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct PolyppOptionsNative
{
    public nuint StructSize;
    public double RelTol;
    public double AbsTol;
    public double CoeffUncertainty;
    public int PolishLevel;
    public int ScalingMode;
    public int MaxIters;
    public nuint RowStride;
}

/// <summary>
/// Binary-compatible layout of <c>polypp_diagnostics_t</c> from <c>polypp_capi.h</c>.
/// Initialize with <see cref="NativeMethods.polypp_diagnostics_init"/> before assigning pointers.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public unsafe struct PolyppDiagnosticsNative
{
    public nuint StructSize;
    public double* RadiiSoa;
    public double* CondSoa;
    public double* BerrSoa;
    public int* ClusterIdsSoa;
    public byte* RootStatusSoa;
    public int* EffectiveDegree;
    public byte* LaneStatus;
    public nuint EscalatedCount;
    public nuint DeepEscalatedCount;
}
