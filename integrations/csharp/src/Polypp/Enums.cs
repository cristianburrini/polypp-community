// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

namespace Polypp;

public enum PolyppIsa
{
    Auto = 0,
    Scalar = 1,
    Avx2 = 2,
    Avx2Fma = 3,
    Avx512 = 4,
    Neon = 10,
    Sve = 11,
}

[Flags]
public enum PolyppIsaBits : uint
{
    None = 0,
    Scalar = 1u << 0,
    Avx2 = 1u << 1,
    Avx2Fma = 1u << 2,
    Avx512 = 1u << 3,
    Neon = 1u << 8,
    Sve = 1u << 9,
}

public enum PolyppStatus
{
    Ok = 0,
    InvalidDegree = 1,
    NullPtr = 2,
    NonFinite = 3,
    ZeroPoly = 4,
    Alloc = 5,
    NonConvergent = 6,
    InvalidOptions = 7,
    UnsupportedIsa = 8,
}

public enum PolyppRootStatus : byte
{
    Certified = 0,
    Isolated = 1,
    Clustered = 2,
    Unresolved = 3,
    Infinite = 4,
}

public enum PolyppPolishLevel
{
    None = 0,
    Standard = 1,
    Strict = 2,
    Deep = 3,
}

public enum PolyppScalingMode
{
    Auto = 0,
    None = 1,
}

public sealed class PolyppException : Exception
{
    public PolyppStatus Status { get; }

    public PolyppException(PolyppStatus status, string message)
        : base(message)
    {
        Status = status;
    }
}
