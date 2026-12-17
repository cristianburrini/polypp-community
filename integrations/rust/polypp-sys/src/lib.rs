// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

//! Raw C11 Foreign Function Interface (FFI) bindings to `polypp_capi.h`.
//!
//! All coefficient arrays use ascending degree order:
//! `P(x) = c_0 + c_1 * x + ... + c_D * x^D = 0`.
//!
//! Batch arrays use flat Structure-of-Arrays (SoA) layout where coefficient
//! `c_k` of batch element `i` is stored at index `k * row_stride + i`.

#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_double, c_float, c_int};

// ---------------------------------------------------------------------------
// Runtime CPU instruction-set identifiers and bitmasks
// ---------------------------------------------------------------------------

pub const POLYPP_ISA_AUTO: c_int = 0;
pub const POLYPP_ISA_SCALAR: c_int = 1;
pub const POLYPP_ISA_AVX2: c_int = 2;
pub const POLYPP_ISA_AVX2_FMA: c_int = 3;
pub const POLYPP_ISA_AVX512: c_int = 4;
pub const POLYPP_ISA_NEON: c_int = 10;
pub const POLYPP_ISA_SVE: c_int = 11;

pub const POLYPP_ISA_BIT_SCALAR: u32 = 1u32 << 0;
pub const POLYPP_ISA_BIT_AVX2: u32 = 1u32 << 1;
pub const POLYPP_ISA_BIT_AVX2_FMA: u32 = 1u32 << 2;
pub const POLYPP_ISA_BIT_AVX512: u32 = 1u32 << 3;
pub const POLYPP_ISA_BIT_NEON: u32 = 1u32 << 8;
pub const POLYPP_ISA_BIT_SVE: u32 = 1u32 << 9;

// ---------------------------------------------------------------------------
// Per-root certification status codes
// ---------------------------------------------------------------------------

pub const POLYPP_ROOT_CERTIFIED: u8 = 0;
pub const POLYPP_ROOT_ISOLATED: u8 = 1;
pub const POLYPP_ROOT_CLUSTERED: u8 = 2;
pub const POLYPP_ROOT_UNRESOLVED: u8 = 3;
pub const POLYPP_ROOT_INFINITE: u8 = 4;

// ---------------------------------------------------------------------------
// Batch status and configuration enums
// ---------------------------------------------------------------------------

pub type polypp_status_t = c_int;

pub const POLYPP_OK: polypp_status_t = 0;
pub const POLYPP_ERR_INVALID_DEGREE: polypp_status_t = 1;
pub const POLYPP_ERR_NULL_PTR: polypp_status_t = 2;
pub const POLYPP_ERR_NON_FINITE: polypp_status_t = 3;
pub const POLYPP_ERR_ZERO_POLY: polypp_status_t = 4;
pub const POLYPP_ERR_ALLOC: polypp_status_t = 5;
pub const POLYPP_ERR_NON_CONVERGENT: polypp_status_t = 6;
pub const POLYPP_ERR_INVALID_OPTIONS: polypp_status_t = 7;
pub const POLYPP_ERR_UNSUPPORTED_ISA: polypp_status_t = 8;

pub const POLYPP_POLISH_NONE: c_int = 0;
pub const POLYPP_POLISH_STANDARD: c_int = 1;
pub const POLYPP_POLISH_STRICT: c_int = 2;
pub const POLYPP_POLISH_DEEP: c_int = 3;

pub const POLYPP_SCALING_AUTO: c_int = 0;
pub const POLYPP_SCALING_NONE: c_int = 1;

// ---------------------------------------------------------------------------
// Versioned options and diagnostics structs
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct polypp_options_t {
    pub struct_size: usize,
    pub rel_tol: c_double,
    pub abs_tol: c_double,
    pub coeff_uncertainty: c_double,
    pub polish_level: c_int,
    pub scaling_mode: c_int,
    pub max_iters: c_int,
    pub row_stride: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct polypp_diagnostics_t {
    pub struct_size: usize,
    pub radii_soa: *mut c_double,
    pub cond_soa: *mut c_double,
    pub berr_soa: *mut c_double,
    pub cluster_ids_soa: *mut c_int,
    pub root_status_soa: *mut u8,
    pub effective_degree: *mut c_int,
    pub lane_status: *mut u8,
    pub escalated_count: usize,
    pub deep_escalated_count: usize,
}

// ---------------------------------------------------------------------------
// Complete 40-function C11 binary interface from polypp_capi.h
// ---------------------------------------------------------------------------

extern "C" {
    // 1. Version, capabilities, and runtime CPU backend dispatch (7 functions)
    pub fn polypp_get_version(major: *mut c_int, minor: *mut c_int, patch: *mut c_int);
    pub fn polypp_get_capabilities(
        has_avx2: *mut c_int,
        has_fma: *mut c_int,
        max_batch_degree: *mut c_int,
    );
    pub fn polypp_get_active_isa() -> c_int;
    pub fn polypp_isa_name(isa: c_int) -> *const c_char;
    pub fn polypp_get_compiled_isas() -> u32;
    pub fn polypp_get_detected_isas() -> u32;
    pub fn polypp_set_active_isa(isa: c_int) -> c_int;

    // 2. General arbitrary-degree batch solvers (8 functions)
    pub fn polypp_solve_batch_double(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
    );
    pub fn polypp_solve_batch_double_strided(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        row_stride: usize,
    );
    pub fn polypp_solve_batch_float(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_float,
        re_soa: *mut c_float,
        im_soa: *mut c_float,
    );
    pub fn polypp_solve_batch_float_strided(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_float,
        re_soa: *mut c_float,
        im_soa: *mut c_float,
        row_stride: usize,
    );
    pub fn polypp_solve_batch_cmplx_double(
        degree: c_int,
        n: usize,
        cr_soa: *const c_double,
        ci_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
    );
    pub fn polypp_solve_batch_cmplx_double_strided(
        degree: c_int,
        n: usize,
        cr_soa: *const c_double,
        ci_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        row_stride: usize,
    );
    pub fn polypp_solve_batch_cmplx_float(
        degree: c_int,
        n: usize,
        cr_soa: *const c_float,
        ci_soa: *const c_float,
        re_soa: *mut c_float,
        im_soa: *mut c_float,
    );
    pub fn polypp_solve_batch_cmplx_float_strided(
        degree: c_int,
        n: usize,
        cr_soa: *const c_float,
        ci_soa: *const c_float,
        re_soa: *mut c_float,
        im_soa: *mut c_float,
        row_stride: usize,
    );

    // 3. Real-roots-only batch solvers (4 functions)
    pub fn polypp_solve_batch_real_double(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_double,
        real_roots_soa: *mut c_double,
        nreal: *mut c_int,
    );
    pub fn polypp_solve_batch_real_double_strided(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_double,
        real_roots_soa: *mut c_double,
        nreal: *mut c_int,
        row_stride: usize,
    );
    pub fn polypp_solve_batch_real_float(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_float,
        real_roots_soa: *mut c_float,
        nreal: *mut c_int,
    );
    pub fn polypp_solve_batch_real_float_strided(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_float,
        real_roots_soa: *mut c_float,
        nreal: *mut c_int,
        row_stride: usize,
    );

    // 4. Warm-start continuation batch solvers (8 functions)
    pub fn polypp_try_solve_batch_warm_double(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        hints_re_soa: *mut c_double,
        hints_im_soa: *mut c_double,
        hints_valid: *mut u8,
        hit_mask: *mut u8,
        max_iters: c_int,
        tol: c_double,
    ) -> usize;
    pub fn polypp_try_solve_batch_warm_double_strided(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        hints_re_soa: *mut c_double,
        hints_im_soa: *mut c_double,
        hints_valid: *mut u8,
        hit_mask: *mut u8,
        max_iters: c_int,
        tol: c_double,
        row_stride: usize,
    ) -> usize;
    pub fn polypp_solve_batch_warm_double(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        hints_re_soa: *mut c_double,
        hints_im_soa: *mut c_double,
        hints_valid: *mut u8,
        max_iters: c_int,
        tol: c_double,
    ) -> usize;
    pub fn polypp_solve_batch_warm_double_strided(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        hints_re_soa: *mut c_double,
        hints_im_soa: *mut c_double,
        hints_valid: *mut u8,
        max_iters: c_int,
        tol: c_double,
        row_stride: usize,
    ) -> usize;
    pub fn polypp_try_solve_batch_warm_cmplx_double(
        degree: c_int,
        n: usize,
        cr_soa: *const c_double,
        ci_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        hints_re_soa: *mut c_double,
        hints_im_soa: *mut c_double,
        hints_valid: *mut u8,
        hit_mask: *mut u8,
        max_iters: c_int,
        tol: c_double,
    ) -> usize;
    pub fn polypp_try_solve_batch_warm_cmplx_double_strided(
        degree: c_int,
        n: usize,
        cr_soa: *const c_double,
        ci_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        hints_re_soa: *mut c_double,
        hints_im_soa: *mut c_double,
        hints_valid: *mut u8,
        hit_mask: *mut u8,
        max_iters: c_int,
        tol: c_double,
        row_stride: usize,
    ) -> usize;
    pub fn polypp_solve_batch_warm_cmplx_double(
        degree: c_int,
        n: usize,
        cr_soa: *const c_double,
        ci_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        hints_re_soa: *mut c_double,
        hints_im_soa: *mut c_double,
        hints_valid: *mut u8,
        max_iters: c_int,
        tol: c_double,
    ) -> usize;
    pub fn polypp_solve_batch_warm_cmplx_double_strided(
        degree: c_int,
        n: usize,
        cr_soa: *const c_double,
        ci_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        hints_re_soa: *mut c_double,
        hints_im_soa: *mut c_double,
        hints_valid: *mut u8,
        max_iters: c_int,
        tol: c_double,
        row_stride: usize,
    ) -> usize;

    // 5. Certified adaptive-precision batch solvers (4 functions)
    pub fn polypp_solve_batch_certified_double(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        out_radii_soa: *mut c_double,
        out_cluster_ids_soa: *mut c_int,
        out_status_soa: *mut u8,
        rel_tol: c_double,
        abs_tol: c_double,
        allow_dd106: c_int,
    ) -> usize;
    pub fn polypp_solve_batch_certified_double_strided(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        out_radii_soa: *mut c_double,
        out_cluster_ids_soa: *mut c_int,
        out_status_soa: *mut u8,
        rel_tol: c_double,
        abs_tol: c_double,
        allow_dd106: c_int,
        row_stride: usize,
    ) -> usize;
    pub fn polypp_solve_batch_certified_cmplx_double(
        degree: c_int,
        n: usize,
        cr_soa: *const c_double,
        ci_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        out_radii_soa: *mut c_double,
        out_cluster_ids_soa: *mut c_int,
        out_status_soa: *mut u8,
        rel_tol: c_double,
        abs_tol: c_double,
        allow_dd106: c_int,
    ) -> usize;
    pub fn polypp_solve_batch_certified_cmplx_double_strided(
        degree: c_int,
        n: usize,
        cr_soa: *const c_double,
        ci_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        out_radii_soa: *mut c_double,
        out_cluster_ids_soa: *mut c_int,
        out_status_soa: *mut u8,
        rel_tol: c_double,
        abs_tol: c_double,
        allow_dd106: c_int,
        row_stride: usize,
    ) -> usize;

    // 6. Diagnosed batch solvers and ABI-versioned helpers (5 functions)
    pub fn polypp_status_string(status: polypp_status_t) -> *const c_char;
    pub fn polypp_options_init(opts: *mut polypp_options_t);
    pub fn polypp_diagnostics_init(diag: *mut polypp_diagnostics_t);
    pub fn polypp_solve_batch_diagnosed_double(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        opts: *const polypp_options_t,
        diag: *mut polypp_diagnostics_t,
    ) -> polypp_status_t;
    pub fn polypp_solve_batch_diagnosed_cmplx_double(
        degree: c_int,
        n: usize,
        cr_soa: *const c_double,
        ci_soa: *const c_double,
        re_soa: *mut c_double,
        im_soa: *mut c_double,
        opts: *const polypp_options_t,
        diag: *mut polypp_diagnostics_t,
    ) -> polypp_status_t;

    // 7. Bounded-interval and nearest-root batch solvers (4 functions)
    pub fn polypp_solve_batch_interval_float(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_float,
        t_min: *const c_float,
        t_max: *const c_float,
        real_roots_soa: *mut c_float,
        nreal: *mut c_int,
        opts: *const polypp_options_t,
    ) -> polypp_status_t;
    pub fn polypp_solve_batch_interval_double(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_double,
        t_min: *const c_double,
        t_max: *const c_double,
        real_roots_soa: *mut c_double,
        nreal: *mut c_int,
        opts: *const polypp_options_t,
    ) -> polypp_status_t;
    pub fn polypp_solve_batch_first_root_float(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_float,
        t_min: *const c_float,
        t_max: *const c_float,
        first_root: *mut c_float,
        hit_mask: *mut u8,
        opts: *const polypp_options_t,
    ) -> polypp_status_t;
    pub fn polypp_solve_batch_first_root_double(
        degree: c_int,
        n: usize,
        coeffs_soa: *const c_double,
        t_min: *const c_double,
        t_max: *const c_double,
        first_root: *mut c_double,
        hit_mask: *mut u8,
        opts: *const polypp_options_t,
    ) -> polypp_status_t;
}
