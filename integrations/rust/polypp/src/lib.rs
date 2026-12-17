// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

//! Safe Rust wrapper over the prebuilt `polypp` C11 Binary SDK (`polypp_capi.h`).
//!
//! # Common Conventions
//!
//! - **Ascending coefficient order:** Polynomials are encoded as
//!   `P(x) = c_0 + c_1 * x + ... + c_D * x^D = 0`.
//! - **Flat contiguous batch arrays:** For `N` polynomials of degree `D`,
//!   input coefficients have length `(D + 1) * N` with coefficient `c_k` of
//!   batch element `i` at index `k * N + i`. Output arrays have length `D * N`
//!   with root `k` of batch element `i` at index `k * N + i`.
//! - **Stateless thread safety:** The underlying C library spawns no threads.
//!   Parallel helpers in this crate partition slices on multiples of 8 across
//!   `std::thread::scope` workers using the zero-copy strided C11 interface.

use core::ffi::{c_int, CStr};
use std::fmt;
use std::mem::MaybeUninit;

pub use polypp_sys as sys;

// ---------------------------------------------------------------------------
// Core enums, errors, and metadata structs
// ---------------------------------------------------------------------------

/// Semantic version of the loaded `polypp` binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolyppVersion {
    pub major: i32,
    pub minor: i32,
    pub patch: i32,
}

impl fmt::Display for PolyppVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Runtime CPU vectorization capabilities and stack fast-path degree limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    pub has_avx2: bool,
    pub has_fma: bool,
    pub max_batch_degree: i32,
}

/// Runtime CPU instruction-set backend identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Isa {
    Auto = sys::POLYPP_ISA_AUTO,
    Scalar = sys::POLYPP_ISA_SCALAR,
    Avx2 = sys::POLYPP_ISA_AVX2,
    Avx2Fma = sys::POLYPP_ISA_AVX2_FMA,
    Avx512 = sys::POLYPP_ISA_AVX512,
    Neon = sys::POLYPP_ISA_NEON,
    Sve = sys::POLYPP_ISA_SVE,
}

impl Isa {
    fn from_raw(raw: c_int) -> Option<Self> {
        match raw {
            sys::POLYPP_ISA_AUTO => Some(Self::Auto),
            sys::POLYPP_ISA_SCALAR => Some(Self::Scalar),
            sys::POLYPP_ISA_AVX2 => Some(Self::Avx2),
            sys::POLYPP_ISA_AVX2_FMA => Some(Self::Avx2Fma),
            sys::POLYPP_ISA_AVX512 => Some(Self::Avx512),
            sys::POLYPP_ISA_NEON => Some(Self::Neon),
            sys::POLYPP_ISA_SVE => Some(Self::Sve),
            _ => None,
        }
    }
}

/// Status code returned by diagnosed and bounded-interval C11 functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Status {
    Ok = sys::POLYPP_OK,
    InvalidDegree = sys::POLYPP_ERR_INVALID_DEGREE,
    NullPtr = sys::POLYPP_ERR_NULL_PTR,
    NonFinite = sys::POLYPP_ERR_NON_FINITE,
    ZeroPoly = sys::POLYPP_ERR_ZERO_POLY,
    Alloc = sys::POLYPP_ERR_ALLOC,
    NonConvergent = sys::POLYPP_ERR_NON_CONVERGENT,
    InvalidOptions = sys::POLYPP_ERR_INVALID_OPTIONS,
    UnsupportedIsa = sys::POLYPP_ERR_UNSUPPORTED_ISA,
}

impl Status {
    pub fn from_raw(raw: sys::polypp_status_t) -> Self {
        match raw {
            sys::POLYPP_OK => Self::Ok,
            sys::POLYPP_ERR_INVALID_DEGREE => Self::InvalidDegree,
            sys::POLYPP_ERR_NULL_PTR => Self::NullPtr,
            sys::POLYPP_ERR_NON_FINITE => Self::NonFinite,
            sys::POLYPP_ERR_ZERO_POLY => Self::ZeroPoly,
            sys::POLYPP_ERR_ALLOC => Self::Alloc,
            sys::POLYPP_ERR_NON_CONVERGENT => Self::NonConvergent,
            sys::POLYPP_ERR_INVALID_OPTIONS => Self::InvalidOptions,
            sys::POLYPP_ERR_UNSUPPORTED_ISA => Self::UnsupportedIsa,
            _ => Self::InvalidOptions,
        }
    }

    /// Return the static status name from `polypp_status_string()`.
    pub fn as_str(self) -> &'static str {
        unsafe {
            let ptr = sys::polypp_status_string(self as sys::polypp_status_t);
            if ptr.is_null() {
                "UNKNOWN"
            } else {
                CStr::from_ptr(ptr).to_str().unwrap_or("UNKNOWN")
            }
        }
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned by safe Rust wrappers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolyppError {
    /// Underlying C11 solver status error.
    Status(Status),
    /// Invalid degree, length mismatch, or invalid slice configuration.
    InvalidArgument(String),
    /// Negative error code returned by `polypp_set_active_isa()`.
    IsaOverrideFailed(i32),
}

impl fmt::Display for PolyppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Status(status) => write!(f, "polypp solver status error: {}", status),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {}", msg),
            Self::IsaOverrideFailed(code) => {
                write!(f, "polypp_set_active_isa failed with error code {}", code)
            }
        }
    }
}

impl std::error::Error for PolyppError {}

/// Per-root verification status produced by certified and diagnosed solvers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RootStatus {
    Certified = sys::POLYPP_ROOT_CERTIFIED,
    Isolated = sys::POLYPP_ROOT_ISOLATED,
    Clustered = sys::POLYPP_ROOT_CLUSTERED,
    Unresolved = sys::POLYPP_ROOT_UNRESOLVED,
    Infinite = sys::POLYPP_ROOT_INFINITE,
}

impl RootStatus {
    pub fn from_raw(raw: u8) -> Self {
        match raw {
            sys::POLYPP_ROOT_CERTIFIED => Self::Certified,
            sys::POLYPP_ROOT_ISOLATED => Self::Isolated,
            sys::POLYPP_ROOT_CLUSTERED => Self::Clustered,
            sys::POLYPP_ROOT_UNRESOLVED => Self::Unresolved,
            sys::POLYPP_ROOT_INFINITE => Self::Infinite,
            _ => Self::Unresolved,
        }
    }
}

/// Refinement and precision-escalation policy for diagnosed solvers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum PolishLevel {
    None = sys::POLYPP_POLISH_NONE,
    Standard = sys::POLYPP_POLISH_STANDARD,
    Strict = sys::POLYPP_POLISH_STRICT,
    Deep = sys::POLYPP_POLISH_DEEP,
}

/// Internal coefficient scaling mode for diagnosed solvers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ScalingMode {
    Auto = sys::POLYPP_SCALING_AUTO,
    None = sys::POLYPP_SCALING_NONE,
}

/// Configuration for diagnosed, bounded-interval, and first-root batch solvers.
#[derive(Debug, Clone, Copy)]
pub struct SolveOptions {
    pub rel_tol: f64,
    pub abs_tol: f64,
    pub coeff_uncertainty: f64,
    pub polish_level: PolishLevel,
    pub scaling_mode: ScalingMode,
    pub max_iters: i32,
    pub row_stride: usize,
}

impl Default for SolveOptions {
    fn default() -> Self {
        let raw = init_raw_options();
        Self {
            rel_tol: raw.rel_tol,
            abs_tol: raw.abs_tol,
            coeff_uncertainty: raw.coeff_uncertainty,
            polish_level: match raw.polish_level {
                sys::POLYPP_POLISH_NONE => PolishLevel::None,
                sys::POLYPP_POLISH_STRICT => PolishLevel::Strict,
                sys::POLYPP_POLISH_DEEP => PolishLevel::Deep,
                _ => PolishLevel::Standard,
            },
            scaling_mode: match raw.scaling_mode {
                sys::POLYPP_SCALING_NONE => ScalingMode::None,
                _ => ScalingMode::Auto,
            },
            max_iters: raw.max_iters,
            row_stride: raw.row_stride,
        }
    }
}

impl SolveOptions {
    fn to_raw(self) -> sys::polypp_options_t {
        let mut raw = init_raw_options();
        raw.rel_tol = self.rel_tol;
        raw.abs_tol = self.abs_tol;
        raw.coeff_uncertainty = self.coeff_uncertainty;
        raw.polish_level = self.polish_level as c_int;
        raw.scaling_mode = self.scaling_mode as c_int;
        raw.max_iters = self.max_iters as c_int;
        raw.row_stride = self.row_stride;
        raw
    }
}

fn init_raw_options() -> sys::polypp_options_t {
    let mut raw = MaybeUninit::<sys::polypp_options_t>::zeroed();
    unsafe {
        sys::polypp_options_init(raw.as_mut_ptr());
        raw.assume_init()
    }
}

fn init_raw_diagnostics() -> sys::polypp_diagnostics_t {
    let mut raw = MaybeUninit::<sys::polypp_diagnostics_t>::zeroed();
    unsafe {
        sys::polypp_diagnostics_init(raw.as_mut_ptr());
        raw.assume_init()
    }
}

// ---------------------------------------------------------------------------
// Result containers and warm-start state
// ---------------------------------------------------------------------------

/// Complex roots returned in flat contiguous batch layout (`degree * n`).
#[derive(Debug, Clone)]
pub struct ComplexBatchResult<T> {
    pub degree: usize,
    pub n: usize,
    pub re: Vec<T>,
    pub im: Vec<T>,
}

impl<T: Copy> ComplexBatchResult<T> {
    /// Return `(re, im)` for root `root_idx` of batch element `poly_idx`.
    pub fn root(&self, poly_idx: usize, root_idx: usize) -> (T, T) {
        let offset = root_idx * self.n + poly_idx;
        (self.re[offset], self.im[offset])
    }
}

/// Real-roots-only batch output in flat contiguous layout (`degree * n`).
#[derive(Debug, Clone)]
pub struct RealBatchResult<T> {
    pub degree: usize,
    pub n: usize,
    pub roots: Vec<T>,
    pub counts: Vec<i32>,
}

impl<T: Copy> RealBatchResult<T> {
    /// Extract the valid real roots for batch element `poly_idx`.
    pub fn roots_for(&self, poly_idx: usize) -> Vec<T> {
        let count = self.counts[poly_idx].max(0) as usize;
        let mut out = Vec::with_capacity(count);
        for k in 0..count {
            out.push(self.roots[k * self.n + poly_idx]);
        }
        out
    }
}

/// Certified adaptive-precision batch output.
#[derive(Debug, Clone)]
pub struct CertifiedBatchResult {
    pub degree: usize,
    pub n: usize,
    pub re: Vec<f64>,
    pub im: Vec<f64>,
    pub radii: Vec<f64>,
    pub cluster_ids: Vec<i32>,
    pub statuses: Vec<RootStatus>,
    pub escalated_count: usize,
}

/// Diagnosed batch output with formal error contract and per-root metrics.
#[derive(Debug, Clone)]
pub struct DiagnosedBatchResult {
    pub status: Status,
    pub degree: usize,
    pub n: usize,
    pub re: Vec<f64>,
    pub im: Vec<f64>,
    pub radii: Vec<f64>,
    pub cond: Vec<f64>,
    pub berr: Vec<f64>,
    pub cluster_ids: Vec<i32>,
    pub root_statuses: Vec<RootStatus>,
    pub effective_degree: Vec<i32>,
    pub lane_status: Vec<Status>,
    pub escalated_count: usize,
    pub deep_escalated_count: usize,
}

/// Nearest real root inside `[t_min, t_max]` per batch element.
#[derive(Debug, Clone)]
pub struct FirstRootResult<T> {
    pub first_root: Vec<T>,
    pub hit_mask: Vec<u8>,
}

/// Caller-owned root hint buffers for warm-start continuation sequences.
#[derive(Debug, Clone)]
pub struct WarmState {
    pub degree: usize,
    pub n: usize,
    pub hints_re: Vec<f64>,
    pub hints_im: Vec<f64>,
    pub hints_valid: Vec<u8>,
}

impl WarmState {
    /// Allocate cold-initialized hint buffers for `n` polynomials of `degree`.
    pub fn new(degree: usize, n: usize) -> Result<Self, PolyppError> {
        validate_degree(degree)?;
        let root_len = checked_len(degree, n)?;
        Ok(Self {
            degree,
            n,
            hints_re: vec![0.0; root_len],
            hints_im: vec![0.0; root_len],
            hints_valid: vec![0u8; n],
        })
    }

    /// Mark all batch elements cold so the next solve starts fresh.
    pub fn reset(&mut self) {
        self.hints_valid.fill(0);
    }
}

/// Output of `try_solve_batch_warm_*` including per-element hit flags.
#[derive(Debug, Clone)]
pub struct TryWarmResult {
    pub hits: usize,
    pub re: Vec<f64>,
    pub im: Vec<f64>,
    pub hit_mask: Vec<u8>,
}

// ---------------------------------------------------------------------------
// Internal validation and thread-safe raw pointer helpers
// ---------------------------------------------------------------------------

fn validate_degree(degree: usize) -> Result<c_int, PolyppError> {
    if degree == 0 || degree > c_int::MAX as usize {
        return Err(PolyppError::InvalidArgument(format!(
            "degree must be >= 1 and fit in c_int, got {}",
            degree
        )));
    }
    Ok(degree as c_int)
}

fn checked_len(rows: usize, cols: usize) -> Result<usize, PolyppError> {
    rows.checked_mul(cols).ok_or_else(|| {
        PolyppError::InvalidArgument(format!("buffer size overflow: {} * {}", rows, cols))
    })
}

fn validate_coeff_len<T>(degree: usize, n: usize, buf: &[T], name: &str) -> Result<(), PolyppError> {
    let expected = checked_len(degree + 1, n)?;
    if buf.len() != expected {
        return Err(PolyppError::InvalidArgument(format!(
            "{} length must be (degree + 1) * n = {}, got {}",
            name,
            expected,
            buf.len()
        )));
    }
    Ok(())
}

fn validate_optional_bounds<T>(
    n: usize,
    bounds: Option<&[T]>,
    name: &str,
) -> Result<*const T, PolyppError> {
    match bounds {
        None => Ok(core::ptr::null()),
        Some(slice) => {
            if slice.len() != n {
                return Err(PolyppError::InvalidArgument(format!(
                    "{} length must equal n = {}, got {}",
                    name,
                    n,
                    slice.len()
                )));
            }
            Ok(slice.as_ptr())
        }
    }
}

fn resolve_threads(num_threads: usize) -> usize {
    if num_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        num_threads
    }
}

/// Compute disjoint `(start, count)` ranges aligned to multiples of 8.
fn compute_aligned_slices(n: usize, num_threads: usize) -> Vec<(usize, usize)> {
    let threads = resolve_threads(num_threads).min(n.max(1));
    if threads <= 1 || n < 16 {
        return vec![(0, n)];
    }
    let raw_chunk = (n + threads - 1) / threads;
    let aligned_chunk = ((raw_chunk + 7) / 8) * 8;
    let mut slices = Vec::with_capacity(threads);
    let mut start = 0;
    while start < n {
        let count = (n - start).min(aligned_chunk);
        slices.push((start, count));
        start += count;
    }
    slices
}

#[derive(Clone, Copy)]
struct SyncConstPtr<T>(*const T);
impl<T> SyncConstPtr<T> {
    fn as_ptr(self) -> *const T {
        self.0
    }
}
unsafe impl<T: Sync> Send for SyncConstPtr<T> {}
unsafe impl<T: Sync> Sync for SyncConstPtr<T> {}

#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
impl<T> SyncMutPtr<T> {
    fn as_ptr(self) -> *mut T {
        self.0
    }
}
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

// ---------------------------------------------------------------------------
// 1. Version, capabilities, and runtime CPU backend dispatch
// ---------------------------------------------------------------------------

/// Query the semantic version of the loaded `polypp` binary.
pub fn version() -> PolyppVersion {
    let (mut major, mut minor, mut patch) = (0, 0, 0);
    unsafe {
        sys::polypp_get_version(&mut major, &mut minor, &mut patch);
    }
    PolyppVersion {
        major,
        minor,
        patch,
    }
}

/// Query runtime CPU vectorization capabilities and stack fast-path degree limit.
pub fn capabilities() -> Capabilities {
    let (mut has_avx2, mut has_fma, mut max_batch_degree) = (0, 0, 0);
    unsafe {
        sys::polypp_get_capabilities(&mut has_avx2, &mut has_fma, &mut max_batch_degree);
    }
    Capabilities {
        has_avx2: has_avx2 != 0,
        has_fma: has_fma != 0,
        max_batch_degree,
    }
}

/// Query the currently active runtime CPU backend.
pub fn active_isa() -> Isa {
    let raw = unsafe { sys::polypp_get_active_isa() };
    Isa::from_raw(raw).unwrap_or(Isa::Scalar)
}

/// Return the lowercase ASCII name for a CPU backend identifier.
pub fn isa_name(isa: Isa) -> &'static str {
    unsafe {
        let ptr = sys::polypp_isa_name(isa as c_int);
        if ptr.is_null() {
            "unknown"
        } else {
            CStr::from_ptr(ptr).to_str().unwrap_or("unknown")
        }
    }
}

/// Query the bitmask of CPU backends compiled into the loaded library.
pub fn compiled_isas() -> u32 {
    unsafe { sys::polypp_get_compiled_isas() }
}

/// Query the bitmask of CPU backends supported by the current host CPU and OS.
pub fn detected_isas() -> u32 {
    unsafe { sys::polypp_get_detected_isas() }
}

/// Override the active runtime CPU backend. Pass `Isa::Auto` to restore host selection.
///
/// Call this function at startup or under external synchronization.
pub fn set_active_isa(isa: Isa) -> Result<(), PolyppError> {
    let rc = unsafe { sys::polypp_set_active_isa(isa as c_int) };
    if rc == 0 {
        Ok(())
    } else {
        Err(PolyppError::IsaOverrideFailed(rc))
    }
}

// ---------------------------------------------------------------------------
// 2. General arbitrary-degree batch solvers
// ---------------------------------------------------------------------------

/// Solve `n` real-coefficient double-precision polynomials for all complex roots.
pub fn solve_batch_f64(
    degree: usize,
    n: usize,
    coeffs_soa: &[f64],
) -> Result<ComplexBatchResult<f64>, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, coeffs_soa, "coeffs_soa")?;
    let root_len = checked_len(degree, n)?;
    let mut re = vec![0.0f64; root_len];
    let mut im = vec![0.0f64; root_len];
    if n > 0 {
        unsafe {
            sys::polypp_solve_batch_double(
                deg,
                n,
                coeffs_soa.as_ptr(),
                re.as_mut_ptr(),
                im.as_mut_ptr(),
            );
        }
    }
    Ok(ComplexBatchResult { degree, n, re, im })
}

/// Multi-threaded real-coefficient double-precision batch solver using zero-copy
/// strided slicing aligned to multiples of 8.
pub fn solve_batch_f64_parallel(
    degree: usize,
    n: usize,
    coeffs_soa: &[f64],
    num_threads: usize,
) -> Result<ComplexBatchResult<f64>, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, coeffs_soa, "coeffs_soa")?;
    let root_len = checked_len(degree, n)?;
    let mut re = vec![0.0f64; root_len];
    let mut im = vec![0.0f64; root_len];
    if n == 0 {
        return Ok(ComplexBatchResult { degree, n, re, im });
    }
    let slices = compute_aligned_slices(n, num_threads);
    if slices.len() == 1 {
        unsafe {
            sys::polypp_solve_batch_double(
                deg,
                n,
                coeffs_soa.as_ptr(),
                re.as_mut_ptr(),
                im.as_mut_ptr(),
            );
        }
        return Ok(ComplexBatchResult { degree, n, re, im });
    }

    let c_ptr = SyncConstPtr(coeffs_soa.as_ptr());
    let re_ptr = SyncMutPtr(re.as_mut_ptr());
    let im_ptr = SyncMutPtr(im.as_mut_ptr());

    std::thread::scope(|scope| {
        for (start, count) in slices {
            scope.spawn(move || {
                // SAFETY: Each thread operates on disjoint column ranges
                // [start, start + count) with row_stride == n.
                unsafe {
                    sys::polypp_solve_batch_double_strided(
                        deg,
                        count,
                        c_ptr.as_ptr().add(start),
                        re_ptr.as_ptr().add(start),
                        im_ptr.as_ptr().add(start),
                        n,
                    );
                }
            });
        }
    });

    Ok(ComplexBatchResult { degree, n, re, im })
}

/// Solve `n` real-coefficient single-precision polynomials for all complex roots.
pub fn solve_batch_f32(
    degree: usize,
    n: usize,
    coeffs_soa: &[f32],
) -> Result<ComplexBatchResult<f32>, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, coeffs_soa, "coeffs_soa")?;
    let root_len = checked_len(degree, n)?;
    let mut re = vec![0.0f32; root_len];
    let mut im = vec![0.0f32; root_len];
    if n > 0 {
        unsafe {
            sys::polypp_solve_batch_float(
                deg,
                n,
                coeffs_soa.as_ptr(),
                re.as_mut_ptr(),
                im.as_mut_ptr(),
            );
        }
    }
    Ok(ComplexBatchResult { degree, n, re, im })
}

/// Solve `n` complex-coefficient double-precision polynomials for all complex roots.
pub fn solve_batch_complex_f64(
    degree: usize,
    n: usize,
    cr_soa: &[f64],
    ci_soa: &[f64],
) -> Result<ComplexBatchResult<f64>, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, cr_soa, "cr_soa")?;
    validate_coeff_len(degree, n, ci_soa, "ci_soa")?;
    let root_len = checked_len(degree, n)?;
    let mut re = vec![0.0f64; root_len];
    let mut im = vec![0.0f64; root_len];
    if n > 0 {
        unsafe {
            sys::polypp_solve_batch_cmplx_double(
                deg,
                n,
                cr_soa.as_ptr(),
                ci_soa.as_ptr(),
                re.as_mut_ptr(),
                im.as_mut_ptr(),
            );
        }
    }
    Ok(ComplexBatchResult { degree, n, re, im })
}

/// Solve `n` complex-coefficient single-precision polynomials for all complex roots.
pub fn solve_batch_complex_f32(
    degree: usize,
    n: usize,
    cr_soa: &[f32],
    ci_soa: &[f32],
) -> Result<ComplexBatchResult<f32>, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, cr_soa, "cr_soa")?;
    validate_coeff_len(degree, n, ci_soa, "ci_soa")?;
    let root_len = checked_len(degree, n)?;
    let mut re = vec![0.0f32; root_len];
    let mut im = vec![0.0f32; root_len];
    if n > 0 {
        unsafe {
            sys::polypp_solve_batch_cmplx_float(
                deg,
                n,
                cr_soa.as_ptr(),
                ci_soa.as_ptr(),
                re.as_mut_ptr(),
                im.as_mut_ptr(),
            );
        }
    }
    Ok(ComplexBatchResult { degree, n, re, im })
}

// ---------------------------------------------------------------------------
// 3. Real-roots-only batch solvers
// ---------------------------------------------------------------------------

/// Find all real roots of `n` double-precision real-coefficient polynomials.
pub fn solve_batch_real_f64(
    degree: usize,
    n: usize,
    coeffs_soa: &[f64],
) -> Result<RealBatchResult<f64>, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, coeffs_soa, "coeffs_soa")?;
    let root_len = checked_len(degree, n)?;
    let mut roots = vec![0.0f64; root_len];
    let mut counts = vec![0i32; n];
    if n > 0 {
        unsafe {
            sys::polypp_solve_batch_real_double(
                deg,
                n,
                coeffs_soa.as_ptr(),
                roots.as_mut_ptr(),
                counts.as_mut_ptr(),
            );
        }
    }
    Ok(RealBatchResult {
        degree,
        n,
        roots,
        counts,
    })
}

/// Find all real roots of `n` single-precision real-coefficient polynomials.
pub fn solve_batch_real_f32(
    degree: usize,
    n: usize,
    coeffs_soa: &[f32],
) -> Result<RealBatchResult<f32>, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, coeffs_soa, "coeffs_soa")?;
    let root_len = checked_len(degree, n)?;
    let mut roots = vec![0.0f32; root_len];
    let mut counts = vec![0i32; n];
    if n > 0 {
        unsafe {
            sys::polypp_solve_batch_real_float(
                deg,
                n,
                coeffs_soa.as_ptr(),
                roots.as_mut_ptr(),
                counts.as_mut_ptr(),
            );
        }
    }
    Ok(RealBatchResult {
        degree,
        n,
        roots,
        counts,
    })
}

// ---------------------------------------------------------------------------
// 4. Warm-start continuation batch solvers
// ---------------------------------------------------------------------------

fn validate_warm_state(degree: usize, n: usize, state: &WarmState) -> Result<(), PolyppError> {
    if state.degree != degree || state.n != n {
        return Err(PolyppError::InvalidArgument(format!(
            "WarmState dimensions ({}, {}) do not match batch ({}, {})",
            state.degree, state.n, degree, n
        )));
    }
    Ok(())
}

/// Auto-fallback warm-start solver for real-coefficient double batches.
/// Returns `(warm_hits, ComplexBatchResult<f64>)`.
pub fn solve_batch_warm_f64(
    degree: usize,
    n: usize,
    coeffs_soa: &[f64],
    state: &mut WarmState,
    max_iters: i32,
    tol: f64,
) -> Result<(usize, ComplexBatchResult<f64>), PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, coeffs_soa, "coeffs_soa")?;
    validate_warm_state(degree, n, state)?;
    let root_len = checked_len(degree, n)?;
    let mut re = vec![0.0f64; root_len];
    let mut im = vec![0.0f64; root_len];
    let hits = if n > 0 {
        unsafe {
            sys::polypp_solve_batch_warm_double(
                deg,
                n,
                coeffs_soa.as_ptr(),
                re.as_mut_ptr(),
                im.as_mut_ptr(),
                state.hints_re.as_mut_ptr(),
                state.hints_im.as_mut_ptr(),
                state.hints_valid.as_mut_ptr(),
                max_iters as c_int,
                tol,
            )
        }
    } else {
        0
    };
    Ok((hits, ComplexBatchResult { degree, n, re, im }))
}

/// Strict no-fallback warm-start solver for real-coefficient double batches.
pub fn try_solve_batch_warm_f64(
    degree: usize,
    n: usize,
    coeffs_soa: &[f64],
    state: &mut WarmState,
    max_iters: i32,
    tol: f64,
) -> Result<TryWarmResult, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, coeffs_soa, "coeffs_soa")?;
    validate_warm_state(degree, n, state)?;
    let root_len = checked_len(degree, n)?;
    let mut re = vec![0.0f64; root_len];
    let mut im = vec![0.0f64; root_len];
    let mut hit_mask = vec![0u8; n];
    let hits = if n > 0 {
        unsafe {
            sys::polypp_try_solve_batch_warm_double(
                deg,
                n,
                coeffs_soa.as_ptr(),
                re.as_mut_ptr(),
                im.as_mut_ptr(),
                state.hints_re.as_mut_ptr(),
                state.hints_im.as_mut_ptr(),
                state.hints_valid.as_mut_ptr(),
                hit_mask.as_mut_ptr(),
                max_iters as c_int,
                tol,
            )
        }
    } else {
        0
    };
    Ok(TryWarmResult {
        hits,
        re,
        im,
        hit_mask,
    })
}

/// Auto-fallback warm-start solver for complex-coefficient double batches.
pub fn solve_batch_warm_complex_f64(
    degree: usize,
    n: usize,
    cr_soa: &[f64],
    ci_soa: &[f64],
    state: &mut WarmState,
    max_iters: i32,
    tol: f64,
) -> Result<(usize, ComplexBatchResult<f64>), PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, cr_soa, "cr_soa")?;
    validate_coeff_len(degree, n, ci_soa, "ci_soa")?;
    validate_warm_state(degree, n, state)?;
    let root_len = checked_len(degree, n)?;
    let mut re = vec![0.0f64; root_len];
    let mut im = vec![0.0f64; root_len];
    let hits = if n > 0 {
        unsafe {
            sys::polypp_solve_batch_warm_cmplx_double(
                deg,
                n,
                cr_soa.as_ptr(),
                ci_soa.as_ptr(),
                re.as_mut_ptr(),
                im.as_mut_ptr(),
                state.hints_re.as_mut_ptr(),
                state.hints_im.as_mut_ptr(),
                state.hints_valid.as_mut_ptr(),
                max_iters as c_int,
                tol,
            )
        }
    } else {
        0
    };
    Ok((hits, ComplexBatchResult { degree, n, re, im }))
}

// ---------------------------------------------------------------------------
// 5. Certified adaptive-precision batch solvers
// ---------------------------------------------------------------------------

/// Certified double-precision solver for real-coefficient batches.
///
/// Set `allow_extended` to `0` for double precision only, `1` for automatic
/// extended-precision escalation, or `2` to also enable deep extended internal
/// precision.
pub fn solve_batch_certified_f64(
    degree: usize,
    n: usize,
    coeffs_soa: &[f64],
    rel_tol: f64,
    abs_tol: f64,
    allow_extended: i32,
) -> Result<CertifiedBatchResult, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, coeffs_soa, "coeffs_soa")?;
    let root_len = checked_len(degree, n)?;
    let mut re = vec![0.0f64; root_len];
    let mut im = vec![0.0f64; root_len];
    let mut radii = vec![0.0f64; root_len];
    let mut cluster_ids = vec![0i32; root_len];
    let mut raw_status = vec![0u8; root_len];
    let escalated_count = if n > 0 {
        unsafe {
            sys::polypp_solve_batch_certified_double(
                deg,
                n,
                coeffs_soa.as_ptr(),
                re.as_mut_ptr(),
                im.as_mut_ptr(),
                radii.as_mut_ptr(),
                cluster_ids.as_mut_ptr(),
                raw_status.as_mut_ptr(),
                rel_tol,
                abs_tol,
                allow_extended as c_int,
            )
        }
    } else {
        0
    };
    let statuses = raw_status.into_iter().map(RootStatus::from_raw).collect();
    Ok(CertifiedBatchResult {
        degree,
        n,
        re,
        im,
        radii,
        cluster_ids,
        statuses,
        escalated_count,
    })
}

/// Certified double-precision solver for complex-coefficient batches.
pub fn solve_batch_certified_complex_f64(
    degree: usize,
    n: usize,
    cr_soa: &[f64],
    ci_soa: &[f64],
    rel_tol: f64,
    abs_tol: f64,
    allow_extended: i32,
) -> Result<CertifiedBatchResult, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, cr_soa, "cr_soa")?;
    validate_coeff_len(degree, n, ci_soa, "ci_soa")?;
    let root_len = checked_len(degree, n)?;
    let mut re = vec![0.0f64; root_len];
    let mut im = vec![0.0f64; root_len];
    let mut radii = vec![0.0f64; root_len];
    let mut cluster_ids = vec![0i32; root_len];
    let mut raw_status = vec![0u8; root_len];
    let escalated_count = if n > 0 {
        unsafe {
            sys::polypp_solve_batch_certified_cmplx_double(
                deg,
                n,
                cr_soa.as_ptr(),
                ci_soa.as_ptr(),
                re.as_mut_ptr(),
                im.as_mut_ptr(),
                radii.as_mut_ptr(),
                cluster_ids.as_mut_ptr(),
                raw_status.as_mut_ptr(),
                rel_tol,
                abs_tol,
                allow_extended as c_int,
            )
        }
    } else {
        0
    };
    let statuses = raw_status.into_iter().map(RootStatus::from_raw).collect();
    Ok(CertifiedBatchResult {
        degree,
        n,
        re,
        im,
        radii,
        cluster_ids,
        statuses,
        escalated_count,
    })
}

// ---------------------------------------------------------------------------
// 6. Diagnosed batch solvers
// ---------------------------------------------------------------------------

/// Solve `n` real-coefficient double-precision polynomials with formal error
/// reporting, degenerate-input deflation, and full per-root diagnostics.
///
/// Batch-level statuses such as `Status::ZeroPoly` or `Status::NonFinite` are
/// returned inside `DiagnosedBatchResult.status` together with per-element
/// `lane_status` so callers can inspect mixed batches cleanly.
pub fn solve_batch_diagnosed_f64(
    degree: usize,
    n: usize,
    coeffs_soa: &[f64],
    options: SolveOptions,
) -> Result<DiagnosedBatchResult, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, coeffs_soa, "coeffs_soa")?;
    let root_len = checked_len(degree, n)?;
    let mut re = vec![0.0f64; root_len];
    let mut im = vec![0.0f64; root_len];
    let mut radii = vec![0.0f64; root_len];
    let mut cond = vec![0.0f64; root_len];
    let mut berr = vec![0.0f64; root_len];
    let mut cluster_ids = vec![0i32; root_len];
    let mut raw_root_status = vec![0u8; root_len];
    let mut effective_degree = vec![0i32; n];
    let mut raw_lane_status = vec![0u8; n];

    let raw_opts = options.to_raw();
    let mut diag = init_raw_diagnostics();
    if n > 0 {
        diag.radii_soa = radii.as_mut_ptr();
        diag.cond_soa = cond.as_mut_ptr();
        diag.berr_soa = berr.as_mut_ptr();
        diag.cluster_ids_soa = cluster_ids.as_mut_ptr();
        diag.root_status_soa = raw_root_status.as_mut_ptr();
        diag.effective_degree = effective_degree.as_mut_ptr();
        diag.lane_status = raw_lane_status.as_mut_ptr();
    }

    let raw_status = unsafe {
        sys::polypp_solve_batch_diagnosed_double(
            deg,
            n,
            if n > 0 {
                coeffs_soa.as_ptr()
            } else {
                core::ptr::null()
            },
            if n > 0 {
                re.as_mut_ptr()
            } else {
                core::ptr::null_mut()
            },
            if n > 0 {
                im.as_mut_ptr()
            } else {
                core::ptr::null_mut()
            },
            &raw_opts,
            &mut diag,
        )
    };

    let status = Status::from_raw(raw_status);
    let root_statuses = raw_root_status
        .into_iter()
        .map(RootStatus::from_raw)
        .collect();
    let lane_status = raw_lane_status
        .into_iter()
        .map(|s| Status::from_raw(s as c_int))
        .collect();

    Ok(DiagnosedBatchResult {
        status,
        degree,
        n,
        re,
        im,
        radii,
        cond,
        berr,
        cluster_ids,
        root_statuses,
        effective_degree,
        lane_status,
        escalated_count: diag.escalated_count,
        deep_escalated_count: diag.deep_escalated_count,
    })
}

/// Solve `n` complex-coefficient double-precision polynomials with full diagnostics.
pub fn solve_batch_diagnosed_complex_f64(
    degree: usize,
    n: usize,
    cr_soa: &[f64],
    ci_soa: &[f64],
    options: SolveOptions,
) -> Result<DiagnosedBatchResult, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, cr_soa, "cr_soa")?;
    validate_coeff_len(degree, n, ci_soa, "ci_soa")?;
    let root_len = checked_len(degree, n)?;
    let mut re = vec![0.0f64; root_len];
    let mut im = vec![0.0f64; root_len];
    let mut radii = vec![0.0f64; root_len];
    let mut cond = vec![0.0f64; root_len];
    let mut berr = vec![0.0f64; root_len];
    let mut cluster_ids = vec![0i32; root_len];
    let mut raw_root_status = vec![0u8; root_len];
    let mut effective_degree = vec![0i32; n];
    let mut raw_lane_status = vec![0u8; n];

    let raw_opts = options.to_raw();
    let mut diag = init_raw_diagnostics();
    if n > 0 {
        diag.radii_soa = radii.as_mut_ptr();
        diag.cond_soa = cond.as_mut_ptr();
        diag.berr_soa = berr.as_mut_ptr();
        diag.cluster_ids_soa = cluster_ids.as_mut_ptr();
        diag.root_status_soa = raw_root_status.as_mut_ptr();
        diag.effective_degree = effective_degree.as_mut_ptr();
        diag.lane_status = raw_lane_status.as_mut_ptr();
    }

    let raw_status = unsafe {
        sys::polypp_solve_batch_diagnosed_cmplx_double(
            deg,
            n,
            if n > 0 {
                cr_soa.as_ptr()
            } else {
                core::ptr::null()
            },
            if n > 0 {
                ci_soa.as_ptr()
            } else {
                core::ptr::null()
            },
            if n > 0 {
                re.as_mut_ptr()
            } else {
                core::ptr::null_mut()
            },
            if n > 0 {
                im.as_mut_ptr()
            } else {
                core::ptr::null_mut()
            },
            &raw_opts,
            &mut diag,
        )
    };

    let status = Status::from_raw(raw_status);
    let root_statuses = raw_root_status
        .into_iter()
        .map(RootStatus::from_raw)
        .collect();
    let lane_status = raw_lane_status
        .into_iter()
        .map(|s| Status::from_raw(s as c_int))
        .collect();

    Ok(DiagnosedBatchResult {
        status,
        degree,
        n,
        re,
        im,
        radii,
        cond,
        berr,
        cluster_ids,
        root_statuses,
        effective_degree,
        lane_status,
        escalated_count: diag.escalated_count,
        deep_escalated_count: diag.deep_escalated_count,
    })
}

// ---------------------------------------------------------------------------
// 7. Bounded-interval and nearest-root batch solvers
// ---------------------------------------------------------------------------

/// Find all real roots in `[t_min[i], t_max[i]]` (default `[0, 1]`), sorted ascending.
pub fn solve_batch_interval_f64(
    degree: usize,
    n: usize,
    coeffs_soa: &[f64],
    t_min: Option<&[f64]>,
    t_max: Option<&[f64]>,
    options: Option<SolveOptions>,
) -> Result<RealBatchResult<f64>, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, coeffs_soa, "coeffs_soa")?;
    let t_min_ptr = validate_optional_bounds(n, t_min, "t_min")?;
    let t_max_ptr = validate_optional_bounds(n, t_max, "t_max")?;
    let root_len = checked_len(degree, n)?;
    let mut roots = vec![0.0f64; root_len];
    let mut counts = vec![0i32; n];
    let raw_opts = options.map(SolveOptions::to_raw);
    let opts_ptr = raw_opts
        .as_ref()
        .map(|o| o as *const sys::polypp_options_t)
        .unwrap_or(core::ptr::null());

    if n > 0 {
        let rc = unsafe {
            sys::polypp_solve_batch_interval_double(
                deg,
                n,
                coeffs_soa.as_ptr(),
                t_min_ptr,
                t_max_ptr,
                roots.as_mut_ptr(),
                counts.as_mut_ptr(),
                opts_ptr,
            )
        };
        let status = Status::from_raw(rc);
        if status != Status::Ok {
            return Err(PolyppError::Status(status));
        }
    }

    Ok(RealBatchResult {
        degree,
        n,
        roots,
        counts,
    })
}

/// Single-precision counterpart of `solve_batch_interval_f64()`.
pub fn solve_batch_interval_f32(
    degree: usize,
    n: usize,
    coeffs_soa: &[f32],
    t_min: Option<&[f32]>,
    t_max: Option<&[f32]>,
    options: Option<SolveOptions>,
) -> Result<RealBatchResult<f32>, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, coeffs_soa, "coeffs_soa")?;
    let t_min_ptr = validate_optional_bounds(n, t_min, "t_min")?;
    let t_max_ptr = validate_optional_bounds(n, t_max, "t_max")?;
    let root_len = checked_len(degree, n)?;
    let mut roots = vec![0.0f32; root_len];
    let mut counts = vec![0i32; n];
    let raw_opts = options.map(SolveOptions::to_raw);
    let opts_ptr = raw_opts
        .as_ref()
        .map(|o| o as *const sys::polypp_options_t)
        .unwrap_or(core::ptr::null());

    if n > 0 {
        let rc = unsafe {
            sys::polypp_solve_batch_interval_float(
                deg,
                n,
                coeffs_soa.as_ptr(),
                t_min_ptr,
                t_max_ptr,
                roots.as_mut_ptr(),
                counts.as_mut_ptr(),
                opts_ptr,
            )
        };
        let status = Status::from_raw(rc);
        if status != Status::Ok {
            return Err(PolyppError::Status(status));
        }
    }

    Ok(RealBatchResult {
        degree,
        n,
        roots,
        counts,
    })
}

/// Find only the smallest real root in `[t_min[i], t_max[i]]` (default `[0, 1]`).
pub fn solve_batch_first_root_f64(
    degree: usize,
    n: usize,
    coeffs_soa: &[f64],
    t_min: Option<&[f64]>,
    t_max: Option<&[f64]>,
    options: Option<SolveOptions>,
) -> Result<FirstRootResult<f64>, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, coeffs_soa, "coeffs_soa")?;
    let t_min_ptr = validate_optional_bounds(n, t_min, "t_min")?;
    let t_max_ptr = validate_optional_bounds(n, t_max, "t_max")?;
    let mut first_root = vec![0.0f64; n];
    let mut hit_mask = vec![0u8; n];
    let raw_opts = options.map(SolveOptions::to_raw);
    let opts_ptr = raw_opts
        .as_ref()
        .map(|o| o as *const sys::polypp_options_t)
        .unwrap_or(core::ptr::null());

    if n > 0 {
        let rc = unsafe {
            sys::polypp_solve_batch_first_root_double(
                deg,
                n,
                coeffs_soa.as_ptr(),
                t_min_ptr,
                t_max_ptr,
                first_root.as_mut_ptr(),
                hit_mask.as_mut_ptr(),
                opts_ptr,
            )
        };
        let status = Status::from_raw(rc);
        if status != Status::Ok {
            return Err(PolyppError::Status(status));
        }
    }

    Ok(FirstRootResult {
        first_root,
        hit_mask,
    })
}

/// Multi-threaded nearest-root solver using `SolveOptions.row_stride = n`.
pub fn solve_batch_first_root_f64_parallel(
    degree: usize,
    n: usize,
    coeffs_soa: &[f64],
    t_min: Option<&[f64]>,
    t_max: Option<&[f64]>,
    num_threads: usize,
) -> Result<FirstRootResult<f64>, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, coeffs_soa, "coeffs_soa")?;
    let t_min_ptr = SyncConstPtr(validate_optional_bounds(n, t_min, "t_min")?);
    let t_max_ptr = SyncConstPtr(validate_optional_bounds(n, t_max, "t_max")?);
    let mut first_root = vec![0.0f64; n];
    let mut hit_mask = vec![0u8; n];
    if n == 0 {
        return Ok(FirstRootResult {
            first_root,
            hit_mask,
        });
    }

    let slices = compute_aligned_slices(n, num_threads);
    if slices.len() == 1 {
        return solve_batch_first_root_f64(degree, n, coeffs_soa, t_min, t_max, None);
    }

    let c_ptr = SyncConstPtr(coeffs_soa.as_ptr());
    let out_ptr = SyncMutPtr(first_root.as_mut_ptr());
    let mask_ptr = SyncMutPtr(hit_mask.as_mut_ptr());
    let mut raw_opts = init_raw_options();
    raw_opts.row_stride = n;

    let mut worst_status = Status::Ok;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(slices.len());
        for (start, count) in slices {
            handles.push(scope.spawn(move || unsafe {
                let tmin = if t_min_ptr.as_ptr().is_null() {
                    core::ptr::null()
                } else {
                    t_min_ptr.as_ptr().add(start)
                };
                let tmax = if t_max_ptr.as_ptr().is_null() {
                    core::ptr::null()
                } else {
                    t_max_ptr.as_ptr().add(start)
                };
                sys::polypp_solve_batch_first_root_double(
                    deg,
                    count,
                    c_ptr.as_ptr().add(start),
                    tmin,
                    tmax,
                    out_ptr.as_ptr().add(start),
                    mask_ptr.as_ptr().add(start),
                    &raw_opts,
                )
            }));
        }
        for handle in handles {
            let status = Status::from_raw(handle.join().unwrap_or(sys::POLYPP_ERR_ALLOC));
            if status != Status::Ok && worst_status == Status::Ok {
                worst_status = status;
            }
        }
    });

    if worst_status != Status::Ok {
        return Err(PolyppError::Status(worst_status));
    }

    Ok(FirstRootResult {
        first_root,
        hit_mask,
    })
}

/// Single-precision counterpart of `solve_batch_first_root_f64()`.
pub fn solve_batch_first_root_f32(
    degree: usize,
    n: usize,
    coeffs_soa: &[f32],
    t_min: Option<&[f32]>,
    t_max: Option<&[f32]>,
    options: Option<SolveOptions>,
) -> Result<FirstRootResult<f32>, PolyppError> {
    let deg = validate_degree(degree)?;
    validate_coeff_len(degree, n, coeffs_soa, "coeffs_soa")?;
    let t_min_ptr = validate_optional_bounds(n, t_min, "t_min")?;
    let t_max_ptr = validate_optional_bounds(n, t_max, "t_max")?;
    let mut first_root = vec![0.0f32; n];
    let mut hit_mask = vec![0u8; n];
    let raw_opts = options.map(SolveOptions::to_raw);
    let opts_ptr = raw_opts
        .as_ref()
        .map(|o| o as *const sys::polypp_options_t)
        .unwrap_or(core::ptr::null());

    if n > 0 {
        let rc = unsafe {
            sys::polypp_solve_batch_first_root_float(
                deg,
                n,
                coeffs_soa.as_ptr(),
                t_min_ptr,
                t_max_ptr,
                first_root.as_mut_ptr(),
                hit_mask.as_mut_ptr(),
                opts_ptr,
            )
        };
        let status = Status::from_raw(rc);
        if status != Status::Ok {
            return Err(PolyppError::Status(status));
        }
    }

    Ok(FirstRootResult {
        first_root,
        hit_mask,
    })
}
