# C# and .NET Bindings for `polypp`

This directory provides a .NET class library (`Polypp`), an xUnit verification suite (`Polypp.Tests`), and four runnable console examples wrapping all 40 functions of the prebuilt `polypp` C11 Binary SDK.

Review [Common Conventions](../README.md#common-conventions) for ascending coefficient order, contiguous batch array layout, and licensing terms.

---

## Prerequisites

- .NET 8.0 SDK or newer (projects roll forward automatically on .NET 9 and .NET 10 runtimes).
- Unpacked `polypp` C11 Binary SDK from [`polypp-releases`](https://github.com/cristianburrini/polypp-releases/releases).

## Build and Run Tests

Set `POLYPP_SDK_DIR` to the unpacked SDK directory (or set `POLYPP_LIB_PATH` directly to the shared library file):

```bash
export POLYPP_SDK_DIR=/path/to/polypp-sdk-<version>-<platform>

cd integrations/csharp
dotnet test Polypp.sln
```

On Windows PowerShell:

```powershell
$env:POLYPP_SDK_DIR = "C:\path\to\polypp-sdk-<version>-windows-x86_64"

cd integrations\csharp
dotnet test Polypp.sln
```

---

## Runnable Examples

| Example | Command | What It Demonstrates |
| :--- | :--- | :--- |
| [`Quickstart`](examples/Quickstart/Program.cs) | `dotnet run --project examples/Quickstart/Quickstart.csproj` | Version and hardware capability queries, plus real and complex batch solving. |
| [`DiagnosedAndCertified`](examples/DiagnosedAndCertified/Program.cs) | `dotnet run --project examples/DiagnosedAndCertified/DiagnosedAndCertified.csproj` | Certified extended-precision escalation on Wilkinson-15 and diagnosed degenerate handling. |
| [`WarmStartContinuation`](examples/WarmStartContinuation/Program.cs) | `dotnet run --project examples/WarmStartContinuation/WarmStartContinuation.csproj` | Reusing `WarmStartState` hint buffers across smoothly perturbed degree-10 batches. |
| [`BoundedIntervalParallel`](examples/BoundedIntervalParallel/Program.cs) | `dotnet run --project examples/BoundedIntervalParallel/BoundedIntervalParallel.csproj` | Nearest real root search in $[0, 1]$ with `Parallel.For` strided execution and bit-exact parity. |

---

## Quick Usage

```csharp
using Polypp;

// Two degree-3 polynomials in ascending contiguous batch layout:
//   P0(x) = -6 + 11x - 6x^2 + x^3  (roots 1, 2, 3)
//   P1(x) = -1 + x^3               (cube roots of unity)
double[] coeffs =
{
    -6.0, -1.0, // c_0
    11.0,  0.0, // c_1
    -6.0,  0.0, // c_2
     1.0,  1.0, // c_3
};

var result = PolyppSolver.SolveBatchDouble(degree: 3, n: 2, coeffs);
Console.WriteLine($"P0 root 0 = {result.GetComplexRoot(0, 0)}");
```

---

## Detailed Notes

### Custom `NativeLibrary` Resolution

`Polypp.Native.NativeMethods` registers a `DllImportResolver` in its static constructor. Without requiring manual `LD_LIBRARY_PATH` changes on Linux or macOS, it resolves `libpolypp.so`, `libpolypp.dylib`, or `polypp.dll` from:

1. `POLYPP_LIB_PATH` (explicit file path).
2. `POLYPP_SDK_DIR` (`bin/`, `lib/`, and `lib64/` subdirectories).
3. `CMAKE_PREFIX_PATH` entries.
4. Standard operating system dynamic loader search paths.

### Multi-Threaded Strided Execution

`SolveBatchDoubleParallel()` and `SolveBatchFirstRootDoubleParallel()` pin the backing arrays once with `GCHandle` and dispatch multiple-of-8 aligned column slices across `Parallel.For` workers using the strided C11 interface (`row_stride = n`), matching 1-thread results bit for bit.
