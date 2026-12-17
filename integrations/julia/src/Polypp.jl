# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors

"""
    Polypp

Idiomatic Julia bindings over the prebuilt `polypp` C11 Binary SDK (`polypp_capi.h`).

# Common Conventions

- Polynomials in batch functions use ascending degree order:
  `P(x) = c_0 + c_1 * x + ... + c_D * x^D = 0`.
- Batch matrices have size `(N, D + 1)` in Julia's native column-major memory
  layout so column `k + 1` stores coefficient `c_k` for all `N` polynomials
  contiguously without transposing or copying.
"""
module Polypp

using Libdl

export ISA_AUTO, ISA_SCALAR, ISA_AVX2, ISA_AVX2_FMA, ISA_AVX512, ISA_NEON, ISA_SVE
export ISA_BIT_SCALAR, ISA_BIT_AVX2, ISA_BIT_AVX2_FMA, ISA_BIT_AVX512, ISA_BIT_NEON, ISA_BIT_SVE
export ROOT_CERTIFIED, ROOT_ISOLATED, ROOT_CLUSTERED, ROOT_UNRESOLVED, ROOT_INFINITE
export STATUS_OK, STATUS_ERR_INVALID_DEGREE, STATUS_ERR_NULL_PTR, STATUS_ERR_NON_FINITE
export STATUS_ERR_ZERO_POLY, STATUS_ERR_ALLOC, STATUS_ERR_NON_CONVERGENT
export STATUS_ERR_INVALID_OPTIONS, STATUS_ERR_UNSUPPORTED_ISA
export POLISH_NONE, POLISH_STANDARD, POLISH_STRICT, POLISH_DEEP
export SCALING_AUTO, SCALING_NONE
export SolveOptions, CertifiedResult, DiagnosedResult, WarmState
export load_library!, version, capabilities, active_isa, isa_name
export compiled_isas, detected_isas, set_active_isa!, status_string
export solve_poly, solve_batch, solve_batch_real
export solve_batch_warm!, try_solve_batch_warm!
export solve_batch_certified, solve_batch_diagnosed
export solve_batch_interval, solve_batch_first_root

# ---------------------------------------------------------------------------
# Constants mirroring polypp_capi.h
# ---------------------------------------------------------------------------

const ISA_AUTO = Int32(0)
const ISA_SCALAR = Int32(1)
const ISA_AVX2 = Int32(2)
const ISA_AVX2_FMA = Int32(3)
const ISA_AVX512 = Int32(4)
const ISA_NEON = Int32(10)
const ISA_SVE = Int32(11)

const ISA_BIT_SCALAR = UInt32(1) << 0
const ISA_BIT_AVX2 = UInt32(1) << 1
const ISA_BIT_AVX2_FMA = UInt32(1) << 2
const ISA_BIT_AVX512 = UInt32(1) << 3
const ISA_BIT_NEON = UInt32(1) << 8
const ISA_BIT_SVE = UInt32(1) << 9

const ROOT_CERTIFIED = UInt8(0)
const ROOT_ISOLATED = UInt8(1)
const ROOT_CLUSTERED = UInt8(2)
const ROOT_UNRESOLVED = UInt8(3)
const ROOT_INFINITE = UInt8(4)

const STATUS_OK = Int32(0)
const STATUS_ERR_INVALID_DEGREE = Int32(1)
const STATUS_ERR_NULL_PTR = Int32(2)
const STATUS_ERR_NON_FINITE = Int32(3)
const STATUS_ERR_ZERO_POLY = Int32(4)
const STATUS_ERR_ALLOC = Int32(5)
const STATUS_ERR_NON_CONVERGENT = Int32(6)
const STATUS_ERR_INVALID_OPTIONS = Int32(7)
const STATUS_ERR_UNSUPPORTED_ISA = Int32(8)

const POLISH_NONE = Int32(0)
const POLISH_STANDARD = Int32(1)
const POLISH_STRICT = Int32(2)
const POLISH_DEEP = Int32(3)

const SCALING_AUTO = Int32(0)
const SCALING_NONE = Int32(1)

# ---------------------------------------------------------------------------
# Binary-compatible C11 structs
# ---------------------------------------------------------------------------

mutable struct CPolyppOptions
    struct_size::Csize_t
    rel_tol::Cdouble
    abs_tol::Cdouble
    coeff_uncertainty::Cdouble
    polish_level::Cint
    scaling_mode::Cint
    max_iters::Cint
    row_stride::Csize_t
end

mutable struct CPolyppDiagnostics
    struct_size::Csize_t
    radii_soa::Ptr{Cdouble}
    cond_soa::Ptr{Cdouble}
    berr_soa::Ptr{Cdouble}
    cluster_ids_soa::Ptr{Cint}
    root_status_soa::Ptr{UInt8}
    effective_degree::Ptr{Cint}
    lane_status::Ptr{UInt8}
    escalated_count::Csize_t
    deep_escalated_count::Csize_t
end

# ---------------------------------------------------------------------------
# Dynamic library loading
# ---------------------------------------------------------------------------

const _LIB_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)
const _SYM_CACHE = Dict{Symbol,Ptr{Cvoid}}()

function _lib_filenames()
    if Sys.iswindows()
        return ("polypp.dll", "libpolypp.dll")
    elseif Sys.isapple()
        return ("libpolypp.dylib",)
    else
        return ("libpolypp.so", "libpolypp.so.2")
    end
end

function _discover_library()::String
    lib_path = get(ENV, "POLYPP_LIB_PATH", "")
    if !isempty(lib_path) && isfile(lib_path)
        return lib_path
    end

    search_roots = String[]
    sdk_dir = get(ENV, "POLYPP_SDK_DIR", "")
    if !isempty(sdk_dir)
        push!(search_roots, sdk_dir)
    end
    cmake_prefix = get(ENV, "CMAKE_PREFIX_PATH", "")
    if !isempty(cmake_prefix)
        sep = Sys.iswindows() ? ';' : ':'
        for entry in split(cmake_prefix, sep)
            !isempty(entry) && push!(search_roots, String(entry))
        end
    end
    append!(search_roots, ["/usr/local", "/usr", "/opt/homebrew"])

    subdirs = Sys.iswindows() ? ("bin", "lib", "") : ("lib", "lib64", "")
    names = _lib_filenames()

    for root in search_roots
        for sub in subdirs
            dir = isempty(sub) ? root : joinpath(root, sub)
            isdir(dir) || continue
            for name in names
                candidate = joinpath(dir, name)
                isfile(candidate) && return candidate
            end
        end
    end

    for name in names
        found = Libdl.find_library([name])
        !isempty(found) && return found
    end

    error(
        "Could not locate libpolypp. Set POLYPP_SDK_DIR to the unpacked polypp C11 Binary SDK " *
        "root, or set POLYPP_LIB_PATH to the shared library file.",
    )
end

"""
    load_library!(path::AbstractString)

Explicitly load `libpolypp` from `path` before calling solver functions.
"""
function load_library!(path::AbstractString)
    handle = Libdl.dlopen(String(path))
    _LIB_HANDLE[] = handle
    empty!(_SYM_CACHE)
    return handle
end

function _ensure_handle()::Ptr{Cvoid}
    if _LIB_HANDLE[] == C_NULL
        load_library!(_discover_library())
    end
    return _LIB_HANDLE[]
end

function _sym(name::Symbol)::Ptr{Cvoid}
    ptr = get(_SYM_CACHE, name, C_NULL)
    if ptr == C_NULL
        ptr = Libdl.dlsym(_ensure_handle(), name)
        _SYM_CACHE[name] = ptr
    end
    return ptr
end

# ---------------------------------------------------------------------------
# High-level configuration and result types
# ---------------------------------------------------------------------------

"""
    SolveOptions(; rel_tol=0.0, abs_tol=0.0, coeff_uncertainty=0.0,
                 polish_level=POLISH_STANDARD, scaling_mode=SCALING_AUTO,
                 max_iters=0, row_stride=0)

Configuration parameters for diagnosed, bounded-interval, and nearest-root solvers.
"""
struct SolveOptions
    rel_tol::Float64
    abs_tol::Float64
    coeff_uncertainty::Float64
    polish_level::Int32
    scaling_mode::Int32
    max_iters::Int32
    row_stride::Int
end

function SolveOptions(;
    rel_tol::Real = 0.0,
    abs_tol::Real = 0.0,
    coeff_uncertainty::Real = 0.0,
    polish_level::Integer = POLISH_STANDARD,
    scaling_mode::Integer = SCALING_AUTO,
    max_iters::Integer = 0,
    row_stride::Integer = 0,
)
    return SolveOptions(
        Float64(rel_tol),
        Float64(abs_tol),
        Float64(coeff_uncertainty),
        Int32(polish_level),
        Int32(scaling_mode),
        Int32(max_iters),
        Int(row_stride),
    )
end

function _to_c_options(opts::SolveOptions)::CPolyppOptions
    raw = CPolyppOptions(0, 0.0, 0.0, 0.0, 0, 0, 0, 0)
    ccall(_sym(:polypp_options_init), Cvoid, (Ref{CPolyppOptions},), raw)
    raw.rel_tol = opts.rel_tol
    raw.abs_tol = opts.abs_tol
    raw.coeff_uncertainty = opts.coeff_uncertainty
    raw.polish_level = opts.polish_level
    raw.scaling_mode = opts.scaling_mode
    raw.max_iters = opts.max_iters
    raw.row_stride = Csize_t(opts.row_stride)
    return raw
end

function _init_c_diagnostics()::CPolyppDiagnostics
    raw = CPolyppDiagnostics(
        0, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, 0, 0,
    )
    ccall(_sym(:polypp_diagnostics_init), Cvoid, (Ref{CPolyppDiagnostics},), raw)
    return raw
end

struct CertifiedResult
    roots::Matrix{ComplexF64}
    radii::Matrix{Float64}
    cluster_ids::Matrix{Int32}
    statuses::Matrix{UInt8}
    escalated_count::Int
end

struct DiagnosedResult
    status::Int32
    status_name::String
    roots::Matrix{ComplexF64}
    radii::Matrix{Float64}
    cond::Matrix{Float64}
    berr::Matrix{Float64}
    cluster_ids::Matrix{Int32}
    root_statuses::Matrix{UInt8}
    effective_degree::Vector{Int32}
    lane_status::Vector{UInt8}
    escalated_count::Int
    deep_escalated_count::Int
end

"""
    WarmState(n::Integer, degree::Integer)

Caller-owned hint buffers for warm-start continuation sequences.
"""
mutable struct WarmState
    hints_re::Matrix{Float64}
    hints_im::Matrix{Float64}
    hints_valid::Vector{UInt8}
end

function WarmState(n::Integer, degree::Integer)
    degree >= 1 || throw(ArgumentError("degree must be >= 1"))
    n >= 0 || throw(ArgumentError("batch size n must be >= 0"))
    return WarmState(zeros(Float64, n, degree), zeros(Float64, n, degree), zeros(UInt8, n))
end

function _aligned_slices(n::Int, num_threads::Int)::Vector{Tuple{Int,Int}}
    threads = num_threads <= 0 ? Threads.nthreads() : min(num_threads, Threads.nthreads())
    if threads <= 1 || n < 16
        return [(0, n)]
    end
    raw_chunk = cld(n, threads)
    aligned = cld(raw_chunk, 8) * 8
    slices = Tuple{Int,Int}[]
    start = 0
    while start < n
        count = min(aligned, n - start)
        push!(slices, (start, count))
        start += count
    end
    return slices
end

function _validate_matrix(C::AbstractMatrix)
    n, cols = size(C)
    cols >= 2 || throw(ArgumentError("Coefficient matrix must have at least 2 columns (degree >= 1)."))
    return n, cols - 1
end

# ---------------------------------------------------------------------------
# 1. Version, capabilities, and runtime CPU backend dispatch
# ---------------------------------------------------------------------------

"""
    version() -> Tuple{Int,Int,Int}

Query the semantic `(major, minor, patch)` version of the loaded `polypp` binary.
"""
function version()::Tuple{Int,Int,Int}
    maj = Ref{Cint}(0)
    min = Ref{Cint}(0)
    pat = Ref{Cint}(0)
    ccall(_sym(:polypp_get_version), Cvoid, (Ref{Cint}, Ref{Cint}, Ref{Cint}), maj, min, pat)
    return (Int(maj[]), Int(min[]), Int(pat[]))
end

"""
    capabilities() -> NamedTuple

Query runtime CPU vectorization support and stack fast-path degree limit.
"""
function capabilities()
    avx2 = Ref{Cint}(0)
    fma = Ref{Cint}(0)
    max_deg = Ref{Cint}(0)
    ccall(
        _sym(:polypp_get_capabilities),
        Cvoid,
        (Ref{Cint}, Ref{Cint}, Ref{Cint}),
        avx2,
        fma,
        max_deg,
    )
    isa = active_isa()
    return (
        has_avx2 = avx2[] != 0,
        has_fma = fma[] != 0,
        max_batch_degree = Int(max_deg[]),
        active_isa = isa,
        active_isa_name = isa_name(isa),
        compiled_isas = compiled_isas(),
        detected_isas = detected_isas(),
    )
end

active_isa()::Int32 = ccall(_sym(:polypp_get_active_isa), Cint, ())

function isa_name(isa::Integer)::String
    ptr = ccall(_sym(:polypp_isa_name), Cstring, (Cint,), Cint(isa))
    return ptr == C_NULL ? "unknown" : unsafe_string(ptr)
end

compiled_isas()::UInt32 = ccall(_sym(:polypp_get_compiled_isas), UInt32, ())
detected_isas()::UInt32 = ccall(_sym(:polypp_get_detected_isas), UInt32, ())

function set_active_isa!(isa::Integer)::Int32
    return ccall(_sym(:polypp_set_active_isa), Cint, (Cint,), Cint(isa))
end

function status_string(status::Integer)::String
    ptr = ccall(_sym(:polypp_status_string), Cstring, (Cint,), Cint(status))
    return ptr == C_NULL ? "UNKNOWN" : unsafe_string(ptr)
end

# ---------------------------------------------------------------------------
# 2. General arbitrary-degree batch solvers
# ---------------------------------------------------------------------------

"""
    solve_poly(coeffs::AbstractVector; order::Symbol = :descending) -> Vector{ComplexF64}

Find all complex roots of a single polynomial. Defaults to descending order
(`c_D, ..., c_0`); pass `order = :ascending` for `c_0, ..., c_D`.
"""
function solve_poly(coeffs::AbstractVector; order::Symbol = :descending)
    length(coeffs) >= 2 || throw(ArgumentError("Polynomial must have at least 2 coefficients."))
    ordered = order === :descending ? reverse(coeffs) :
              order === :ascending ? coeffs :
              throw(ArgumentError("order must be :descending or :ascending"))
    if eltype(ordered) <: Complex
        mat = reshape(ComplexF64.(ordered), 1, :)
    else
        mat = reshape(Float64.(ordered), 1, :)
    end
    return vec(solve_batch(mat))
end

"""
    solve_batch(C::Matrix{Float64}; num_threads::Int = 1) -> Matrix{ComplexF64}

Compute all `D` complex roots for `N` real-coefficient double-precision polynomials.
Input `C` has size `(N, D + 1)` in ascending degree order.
"""
function solve_batch(C::Matrix{Float64}; num_threads::Int = 1)::Matrix{ComplexF64}
    n, deg = _validate_matrix(C)
    re = zeros(Float64, n, deg)
    im = zeros(Float64, n, deg)
    if n == 0
        return Complex.(re, im)
    end
    slices = _aligned_slices(n, num_threads)
    if length(slices) == 1
        ccall(
            _sym(:polypp_solve_batch_double),
            Cvoid,
            (Cint, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
            Cint(deg),
            Csize_t(n),
            C,
            re,
            im,
        )
    else
        sym = _sym(:polypp_solve_batch_double_strided)
        GC.@preserve C re im begin
            c_base = pointer(C)
            re_base = pointer(re)
            im_base = pointer(im)
            Threads.@threads for idx in eachindex(slices)
                start, count = slices[idx]
                ccall(
                    sym,
                    Cvoid,
                    (Cint, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t),
                    Cint(deg),
                    Csize_t(count),
                    c_base + start * sizeof(Float64),
                    re_base + start * sizeof(Float64),
                    im_base + start * sizeof(Float64),
                    Csize_t(n),
                )
            end
        end
    end
    return Complex.(re, im)
end

function solve_batch(C::Matrix{Float32}; num_threads::Int = 1)::Matrix{ComplexF32}
    n, deg = _validate_matrix(C)
    re = zeros(Float32, n, deg)
    im = zeros(Float32, n, deg)
    if n > 0
        slices = _aligned_slices(n, num_threads)
        if length(slices) == 1
            ccall(
                _sym(:polypp_solve_batch_float),
                Cvoid,
                (Cint, Csize_t, Ptr{Cfloat}, Ptr{Cfloat}, Ptr{Cfloat}),
                Cint(deg),
                Csize_t(n),
                C,
                re,
                im,
            )
        else
            sym = _sym(:polypp_solve_batch_float_strided)
            GC.@preserve C re im begin
                c_base = pointer(C)
                re_base = pointer(re)
                im_base = pointer(im)
                Threads.@threads for idx in eachindex(slices)
                    start, count = slices[idx]
                    ccall(
                        sym,
                        Cvoid,
                        (Cint, Csize_t, Ptr{Cfloat}, Ptr{Cfloat}, Ptr{Cfloat}, Csize_t),
                        Cint(deg),
                        Csize_t(count),
                        c_base + start * sizeof(Float32),
                        re_base + start * sizeof(Float32),
                        im_base + start * sizeof(Float32),
                        Csize_t(n),
                    )
                end
            end
        end
    end
    return Complex.(re, im)
end

function solve_batch(C::Matrix{ComplexF64}; num_threads::Int = 1)::Matrix{ComplexF64}
    n, deg = _validate_matrix(C)
    cr = real.(C)
    ci = imag.(C)
    re = zeros(Float64, n, deg)
    im = zeros(Float64, n, deg)
    if n > 0
        slices = _aligned_slices(n, num_threads)
        if length(slices) == 1
            ccall(
                _sym(:polypp_solve_batch_cmplx_double),
                Cvoid,
                (Cint, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
                Cint(deg),
                Csize_t(n),
                cr,
                ci,
                re,
                im,
            )
        else
            sym = _sym(:polypp_solve_batch_cmplx_double_strided)
            GC.@preserve cr ci re im begin
                cr_base = pointer(cr)
                ci_base = pointer(ci)
                re_base = pointer(re)
                im_base = pointer(im)
                Threads.@threads for idx in eachindex(slices)
                    start, count = slices[idx]
                    ccall(
                        sym,
                        Cvoid,
                        (Cint, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Csize_t),
                        Cint(deg),
                        Csize_t(count),
                        cr_base + start * sizeof(Float64),
                        ci_base + start * sizeof(Float64),
                        re_base + start * sizeof(Float64),
                        im_base + start * sizeof(Float64),
                        Csize_t(n),
                    )
                end
            end
        end
    end
    return Complex.(re, im)
end

function solve_batch(C::Matrix{ComplexF32}; num_threads::Int = 1)::Matrix{ComplexF32}
    n, deg = _validate_matrix(C)
    cr = real.(C)
    ci = imag.(C)
    re = zeros(Float32, n, deg)
    im = zeros(Float32, n, deg)
    if n > 0
        ccall(
            _sym(:polypp_solve_batch_cmplx_float),
            Cvoid,
            (Cint, Csize_t, Ptr{Cfloat}, Ptr{Cfloat}, Ptr{Cfloat}, Ptr{Cfloat}),
            Cint(deg),
            Csize_t(n),
            cr,
            ci,
            re,
            im,
        )
    end
    return Complex.(re, im)
end

# ---------------------------------------------------------------------------
# 3. Real-roots-only batch solvers
# ---------------------------------------------------------------------------

function solve_batch_real(C::Matrix{Float64})::Tuple{Matrix{Float64},Vector{Int32}}
    n, deg = _validate_matrix(C)
    roots = zeros(Float64, n, deg)
    counts = zeros(Int32, n)
    if n > 0
        ccall(
            _sym(:polypp_solve_batch_real_double),
            Cvoid,
            (Cint, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cint}),
            Cint(deg),
            Csize_t(n),
            C,
            roots,
            counts,
        )
    end
    return roots, counts
end

function solve_batch_real(C::Matrix{Float32})::Tuple{Matrix{Float32},Vector{Int32}}
    n, deg = _validate_matrix(C)
    roots = zeros(Float32, n, deg)
    counts = zeros(Int32, n)
    if n > 0
        ccall(
            _sym(:polypp_solve_batch_real_float),
            Cvoid,
            (Cint, Csize_t, Ptr{Cfloat}, Ptr{Cfloat}, Ptr{Cint}),
            Cint(deg),
            Csize_t(n),
            C,
            roots,
            counts,
        )
    end
    return roots, counts
end

# ---------------------------------------------------------------------------
# 4. Warm-start continuation batch solvers
# ---------------------------------------------------------------------------

function _validate_warm_state(n::Int, deg::Int, state::WarmState)
    size(state.hints_re) == (n, deg) || throw(ArgumentError("hints_re size mismatch"))
    size(state.hints_im) == (n, deg) || throw(ArgumentError("hints_im size mismatch"))
    length(state.hints_valid) == n || throw(ArgumentError("hints_valid length mismatch"))
end

function solve_batch_warm!(
    C::Matrix{Float64},
    state::WarmState;
    max_iters::Integer = 8,
    tol::Real = 0.0,
)::Tuple{Matrix{ComplexF64},Int}
    n, deg = _validate_matrix(C)
    _validate_warm_state(n, deg, state)
    re = zeros(Float64, n, deg)
    im = zeros(Float64, n, deg)
    hits = n == 0 ? Csize_t(0) : ccall(
        _sym(:polypp_solve_batch_warm_double),
        Csize_t,
        (Cint, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
         Ptr{Cdouble}, Ptr{Cdouble}, Ptr{UInt8}, Cint, Cdouble),
        Cint(deg),
        Csize_t(n),
        C,
        re,
        im,
        state.hints_re,
        state.hints_im,
        state.hints_valid,
        Cint(max_iters),
        Cdouble(tol),
    )
    return Complex.(re, im), Int(hits)
end

function try_solve_batch_warm!(
    C::Matrix{Float64},
    state::WarmState;
    max_iters::Integer = 8,
    tol::Real = 0.0,
)::Tuple{Matrix{ComplexF64},Vector{UInt8},Int}
    n, deg = _validate_matrix(C)
    _validate_warm_state(n, deg, state)
    re = zeros(Float64, n, deg)
    im = zeros(Float64, n, deg)
    hit_mask = zeros(UInt8, n)
    hits = n == 0 ? Csize_t(0) : ccall(
        _sym(:polypp_try_solve_batch_warm_double),
        Csize_t,
        (Cint, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
         Ptr{Cdouble}, Ptr{Cdouble}, Ptr{UInt8}, Ptr{UInt8}, Cint, Cdouble),
        Cint(deg),
        Csize_t(n),
        C,
        re,
        im,
        state.hints_re,
        state.hints_im,
        state.hints_valid,
        hit_mask,
        Cint(max_iters),
        Cdouble(tol),
    )
    return Complex.(re, im), hit_mask, Int(hits)
end

function solve_batch_warm!(
    C::Matrix{ComplexF64},
    state::WarmState;
    max_iters::Integer = 8,
    tol::Real = 0.0,
)::Tuple{Matrix{ComplexF64},Int}
    n, deg = _validate_matrix(C)
    _validate_warm_state(n, deg, state)
    cr = real.(C)
    ci = imag.(C)
    re = zeros(Float64, n, deg)
    im = zeros(Float64, n, deg)
    hits = n == 0 ? Csize_t(0) : ccall(
        _sym(:polypp_solve_batch_warm_cmplx_double),
        Csize_t,
        (Cint, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
         Ptr{Cdouble}, Ptr{Cdouble}, Ptr{UInt8}, Cint, Cdouble),
        Cint(deg),
        Csize_t(n),
        cr,
        ci,
        re,
        im,
        state.hints_re,
        state.hints_im,
        state.hints_valid,
        Cint(max_iters),
        Cdouble(tol),
    )
    return Complex.(re, im), Int(hits)
end

# ---------------------------------------------------------------------------
# 5. Certified adaptive-precision batch solvers
# ---------------------------------------------------------------------------

function solve_batch_certified(
    C::Matrix{Float64};
    rel_tol::Real = 1e-12,
    abs_tol::Real = 0.0,
    allow_extended::Integer = 1,
)::CertifiedResult
    n, deg = _validate_matrix(C)
    re = zeros(Float64, n, deg)
    im = zeros(Float64, n, deg)
    radii = zeros(Float64, n, deg)
    cids = zeros(Int32, n, deg)
    statuses = zeros(UInt8, n, deg)
    escalated = n == 0 ? Csize_t(0) : ccall(
        _sym(:polypp_solve_batch_certified_double),
        Csize_t,
        (Cint, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
         Ptr{Cdouble}, Ptr{Cint}, Ptr{UInt8}, Cdouble, Cdouble, Cint),
        Cint(deg),
        Csize_t(n),
        C,
        re,
        im,
        radii,
        cids,
        statuses,
        Cdouble(rel_tol),
        Cdouble(abs_tol),
        Cint(allow_extended),
    )
    return CertifiedResult(Complex.(re, im), radii, cids, statuses, Int(escalated))
end

function solve_batch_certified(
    C::Matrix{ComplexF64};
    rel_tol::Real = 1e-12,
    abs_tol::Real = 0.0,
    allow_extended::Integer = 1,
)::CertifiedResult
    n, deg = _validate_matrix(C)
    cr = real.(C)
    ci = imag.(C)
    re = zeros(Float64, n, deg)
    im = zeros(Float64, n, deg)
    radii = zeros(Float64, n, deg)
    cids = zeros(Int32, n, deg)
    statuses = zeros(UInt8, n, deg)
    escalated = n == 0 ? Csize_t(0) : ccall(
        _sym(:polypp_solve_batch_certified_cmplx_double),
        Csize_t,
        (Cint, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
         Ptr{Cdouble}, Ptr{Cint}, Ptr{UInt8}, Cdouble, Cdouble, Cint),
        Cint(deg),
        Csize_t(n),
        cr,
        ci,
        re,
        im,
        radii,
        cids,
        statuses,
        Cdouble(rel_tol),
        Cdouble(abs_tol),
        Cint(allow_extended),
    )
    return CertifiedResult(Complex.(re, im), radii, cids, statuses, Int(escalated))
end

# ---------------------------------------------------------------------------
# 6. Diagnosed batch solvers
# ---------------------------------------------------------------------------

function solve_batch_diagnosed(
    C::Matrix{Float64};
    options::SolveOptions = SolveOptions(),
)::DiagnosedResult
    n, deg = _validate_matrix(C)
    re = zeros(Float64, n, deg)
    im = zeros(Float64, n, deg)
    radii = zeros(Float64, n, deg)
    cond = zeros(Float64, n, deg)
    berr = zeros(Float64, n, deg)
    cids = zeros(Int32, n, deg)
    rstat = zeros(UInt8, n, deg)
    effdeg = zeros(Int32, n)
    lstat = zeros(UInt8, n)

    c_opts = _to_c_options(options)
    c_diag = _init_c_diagnostics()
    st = STATUS_OK
    if n > 0
        GC.@preserve C re im radii cond berr cids rstat effdeg lstat begin
            c_diag.radii_soa = pointer(radii)
            c_diag.cond_soa = pointer(cond)
            c_diag.berr_soa = pointer(berr)
            c_diag.cluster_ids_soa = pointer(cids)
            c_diag.root_status_soa = pointer(rstat)
            c_diag.effective_degree = pointer(effdeg)
            c_diag.lane_status = pointer(lstat)
            st = ccall(
                _sym(:polypp_solve_batch_diagnosed_double),
                Cint,
                (Cint, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
                 Ref{CPolyppOptions}, Ref{CPolyppDiagnostics}),
                Cint(deg),
                Csize_t(n),
                C,
                re,
                im,
                c_opts,
                c_diag,
            )
        end
    end
    return DiagnosedResult(
        Int32(st),
        status_string(st),
        Complex.(re, im),
        radii,
        cond,
        berr,
        cids,
        rstat,
        effdeg,
        lstat,
        Int(c_diag.escalated_count),
        Int(c_diag.deep_escalated_count),
    )
end

function solve_batch_diagnosed(
    C::Matrix{ComplexF64};
    options::SolveOptions = SolveOptions(),
)::DiagnosedResult
    n, deg = _validate_matrix(C)
    cr = real.(C)
    ci = imag.(C)
    re = zeros(Float64, n, deg)
    im = zeros(Float64, n, deg)
    radii = zeros(Float64, n, deg)
    cond = zeros(Float64, n, deg)
    berr = zeros(Float64, n, deg)
    cids = zeros(Int32, n, deg)
    rstat = zeros(UInt8, n, deg)
    effdeg = zeros(Int32, n)
    lstat = zeros(UInt8, n)

    c_opts = _to_c_options(options)
    c_diag = _init_c_diagnostics()
    st = STATUS_OK
    if n > 0
        GC.@preserve cr ci re im radii cond berr cids rstat effdeg lstat begin
            c_diag.radii_soa = pointer(radii)
            c_diag.cond_soa = pointer(cond)
            c_diag.berr_soa = pointer(berr)
            c_diag.cluster_ids_soa = pointer(cids)
            c_diag.root_status_soa = pointer(rstat)
            c_diag.effective_degree = pointer(effdeg)
            c_diag.lane_status = pointer(lstat)
            st = ccall(
                _sym(:polypp_solve_batch_diagnosed_cmplx_double),
                Cint,
                (Cint, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
                 Ref{CPolyppOptions}, Ref{CPolyppDiagnostics}),
                Cint(deg),
                Csize_t(n),
                cr,
                ci,
                re,
                im,
                c_opts,
                c_diag,
            )
        end
    end
    return DiagnosedResult(
        Int32(st),
        status_string(st),
        Complex.(re, im),
        radii,
        cond,
        berr,
        cids,
        rstat,
        effdeg,
        lstat,
        Int(c_diag.escalated_count),
        Int(c_diag.deep_escalated_count),
    )
end

# ---------------------------------------------------------------------------
# 7. Bounded-interval and nearest-root batch solvers
# ---------------------------------------------------------------------------

function solve_batch_interval(
    C::Matrix{Float64};
    t_min::Union{Nothing,Vector{Float64}} = nothing,
    t_max::Union{Nothing,Vector{Float64}} = nothing,
)::Tuple{Matrix{Float64},Vector{Int32}}
    n, deg = _validate_matrix(C)
    t_min !== nothing && length(t_min) != n && throw(ArgumentError("t_min length must equal N"))
    t_max !== nothing && length(t_max) != n && throw(ArgumentError("t_max length must equal N"))
    roots = zeros(Float64, n, deg)
    counts = zeros(Int32, n)
    if n > 0
        GC.@preserve C t_min t_max roots counts begin
            tmin_ptr = t_min === nothing ? C_NULL : pointer(t_min)
            tmax_ptr = t_max === nothing ? C_NULL : pointer(t_max)
            st = ccall(
                _sym(:polypp_solve_batch_interval_double),
                Cint,
                (Cint, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
                 Ptr{Cdouble}, Ptr{Cint}, Ptr{Cvoid}),
                Cint(deg),
                Csize_t(n),
                C,
                tmin_ptr,
                tmax_ptr,
                roots,
                counts,
                C_NULL,
            )
            st == STATUS_OK || error("polypp_solve_batch_interval_double failed: $(status_string(st))")
        end
    end
    return roots, counts
end

function solve_batch_interval(
    C::Matrix{Float32};
    t_min::Union{Nothing,Vector{Float32}} = nothing,
    t_max::Union{Nothing,Vector{Float32}} = nothing,
)::Tuple{Matrix{Float32},Vector{Int32}}
    n, deg = _validate_matrix(C)
    t_min !== nothing && length(t_min) != n && throw(ArgumentError("t_min length must equal N"))
    t_max !== nothing && length(t_max) != n && throw(ArgumentError("t_max length must equal N"))
    roots = zeros(Float32, n, deg)
    counts = zeros(Int32, n)
    if n > 0
        GC.@preserve C t_min t_max roots counts begin
            tmin_ptr = t_min === nothing ? C_NULL : pointer(t_min)
            tmax_ptr = t_max === nothing ? C_NULL : pointer(t_max)
            st = ccall(
                _sym(:polypp_solve_batch_interval_float),
                Cint,
                (Cint, Csize_t, Ptr{Cfloat}, Ptr{Cfloat}, Ptr{Cfloat},
                 Ptr{Cfloat}, Ptr{Cint}, Ptr{Cvoid}),
                Cint(deg),
                Csize_t(n),
                C,
                tmin_ptr,
                tmax_ptr,
                roots,
                counts,
                C_NULL,
            )
            st == STATUS_OK || error("polypp_solve_batch_interval_float failed: $(status_string(st))")
        end
    end
    return roots, counts
end

function solve_batch_first_root(
    C::Matrix{Float64};
    t_min::Union{Nothing,Vector{Float64}} = nothing,
    t_max::Union{Nothing,Vector{Float64}} = nothing,
    num_threads::Int = 1,
)::Tuple{Vector{Float64},Vector{UInt8}}
    n, deg = _validate_matrix(C)
    t_min !== nothing && length(t_min) != n && throw(ArgumentError("t_min length must equal N"))
    t_max !== nothing && length(t_max) != n && throw(ArgumentError("t_max length must equal N"))
    first_root = zeros(Float64, n)
    hit_mask = zeros(UInt8, n)
    if n == 0
        return first_root, hit_mask
    end
    slices = _aligned_slices(n, num_threads)
    sym = _sym(:polypp_solve_batch_first_root_double)
    if length(slices) == 1
        GC.@preserve C t_min t_max first_root hit_mask begin
            tmin_ptr = t_min === nothing ? C_NULL : pointer(t_min)
            tmax_ptr = t_max === nothing ? C_NULL : pointer(t_max)
            st = ccall(
                sym,
                Cint,
                (Cint, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
                 Ptr{Cdouble}, Ptr{UInt8}, Ptr{Cvoid}),
                Cint(deg),
                Csize_t(n),
                C,
                tmin_ptr,
                tmax_ptr,
                first_root,
                hit_mask,
                C_NULL,
            )
            st == STATUS_OK || error("polypp_solve_batch_first_root_double failed: $(status_string(st))")
        end
    else
        statuses = fill(STATUS_OK, length(slices))
        GC.@preserve C t_min t_max first_root hit_mask begin
            c_base = pointer(C)
            tmin_base = t_min === nothing ? C_NULL : pointer(t_min)
            tmax_base = t_max === nothing ? C_NULL : pointer(t_max)
            fr_base = pointer(first_root)
            hm_base = pointer(hit_mask)
            Threads.@threads for idx in eachindex(slices)
                start, count = slices[idx]
                c_opts = _to_c_options(SolveOptions(row_stride = n))
                statuses[idx] = ccall(
                    sym,
                    Cint,
                    (Cint, Csize_t, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble},
                     Ptr{Cdouble}, Ptr{UInt8}, Ref{CPolyppOptions}),
                    Cint(deg),
                    Csize_t(count),
                    c_base + start * sizeof(Float64),
                    tmin_base == C_NULL ? C_NULL : tmin_base + start * sizeof(Float64),
                    tmax_base == C_NULL ? C_NULL : tmax_base + start * sizeof(Float64),
                    fr_base + start * sizeof(Float64),
                    hm_base + start,
                    c_opts,
                )
            end
        end
        for st in statuses
            st == STATUS_OK || error("polypp_solve_batch_first_root_double failed: $(status_string(st))")
        end
    end
    return first_root, hit_mask
end

function solve_batch_first_root(
    C::Matrix{Float32};
    t_min::Union{Nothing,Vector{Float32}} = nothing,
    t_max::Union{Nothing,Vector{Float32}} = nothing,
)::Tuple{Vector{Float32},Vector{UInt8}}
    n, deg = _validate_matrix(C)
    t_min !== nothing && length(t_min) != n && throw(ArgumentError("t_min length must equal N"))
    t_max !== nothing && length(t_max) != n && throw(ArgumentError("t_max length must equal N"))
    first_root = zeros(Float32, n)
    hit_mask = zeros(UInt8, n)
    if n > 0
        GC.@preserve C t_min t_max first_root hit_mask begin
            tmin_ptr = t_min === nothing ? C_NULL : pointer(t_min)
            tmax_ptr = t_max === nothing ? C_NULL : pointer(t_max)
            st = ccall(
                _sym(:polypp_solve_batch_first_root_float),
                Cint,
                (Cint, Csize_t, Ptr{Cfloat}, Ptr{Cfloat}, Ptr{Cfloat},
                 Ptr{Cfloat}, Ptr{UInt8}, Ptr{Cvoid}),
                Cint(deg),
                Csize_t(n),
                C,
                tmin_ptr,
                tmax_ptr,
                first_root,
                hit_mask,
                C_NULL,
            )
            st == STATUS_OK || error("polypp_solve_batch_first_root_float failed: $(status_string(st))")
        end
    end
    return first_root, hit_mask
end

end # module Polypp
