/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 polypp contributors
 *
 * Unified C11 MATLAB Executable (MEX) gateway for the prebuilt polypp Binary SDK.
 * Compatible with MATLAB (R2018a+ interleaved complex and legacy separate complex)
 * and GNU Octave (mkoctfile --mex).
 *
 * Layout convention:
 *   Input matrix C has size N x (D + 1) in column-major order, storing ascending
 *   coefficients P(x) = c_0 + c_1*x + ... + c_D*x^D = 0. Because column k holds
 *   c_k for all N polynomials contiguously at offset k * N, real-coefficient
 *   inputs pass directly to libpolypp with zero transpose and zero copy.
 */

#include "mex.h"

#include <polypp/polypp_capi.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  include <process.h>
#else
#  include <pthread.h>
#endif

/* ------------------------------------------------------------------------- */
/* Cross-version MATLAB / Octave complex array helpers                       */
/* ------------------------------------------------------------------------- */

static int is_complex_array(const mxArray* a) {
    return mxIsComplex(a) ? 1 : 0;
}

static const double* get_real_double_ptr(const mxArray* a) {
#if defined(MX_HAS_INTERLEAVED_COMPLEX) && MX_HAS_INTERLEAVED_COMPLEX
    return mxGetDoubles(a);
#else
    return mxGetPr(a);
#endif
}

static const float* get_real_float_ptr(const mxArray* a) {
#if defined(MX_HAS_INTERLEAVED_COMPLEX) && MX_HAS_INTERLEAVED_COMPLEX
    return mxGetSingles(a);
#else
    return (const float*)mxGetData(a);
#endif
}

static double* get_mut_double_ptr(mxArray* a) {
#if defined(MX_HAS_INTERLEAVED_COMPLEX) && MX_HAS_INTERLEAVED_COMPLEX
    return mxGetDoubles(a);
#else
    return mxGetPr(a);
#endif
}

static float* get_mut_float_ptr(mxArray* a) {
#if defined(MX_HAS_INTERLEAVED_COMPLEX) && MX_HAS_INTERLEAVED_COMPLEX
    return mxGetSingles(a);
#else
    return (float*)mxGetData(a);
#endif
}

static void extract_complex_double(const mxArray* a,
                                   size_t len,
                                   const double** cr_out,
                                   const double** ci_out,
                                   double** cr_owned,
                                   double** ci_owned) {
    *cr_owned = NULL;
    *ci_owned = NULL;
#if defined(MX_HAS_INTERLEAVED_COMPLEX) && MX_HAS_INTERLEAVED_COMPLEX
    const mxComplexDouble* z = mxGetComplexDoubles(a);
    double* cr = (double*)mxMalloc(len * sizeof(double));
    double* ci = (double*)mxMalloc(len * sizeof(double));
    for (size_t i = 0; i < len; ++i) {
        cr[i] = z[i].real;
        ci[i] = z[i].imag;
    }
    *cr_out = cr;
    *ci_out = ci;
    *cr_owned = cr;
    *ci_owned = ci;
#else
    (void)len;
    *cr_out = mxGetPr(a);
    *ci_out = mxGetPi(a);
#endif
}

static void extract_complex_float(const mxArray* a,
                                  size_t len,
                                  const float** cr_out,
                                  const float** ci_out,
                                  float** cr_owned,
                                  float** ci_owned) {
    *cr_owned = NULL;
    *ci_owned = NULL;
#if defined(MX_HAS_INTERLEAVED_COMPLEX) && MX_HAS_INTERLEAVED_COMPLEX
    const mxComplexSingle* z = mxGetComplexSingles(a);
    float* cr = (float*)mxMalloc(len * sizeof(float));
    float* ci = (float*)mxMalloc(len * sizeof(float));
    for (size_t i = 0; i < len; ++i) {
        cr[i] = z[i].real;
        ci[i] = z[i].imag;
    }
    *cr_out = cr;
    *ci_out = ci;
    *cr_owned = cr;
    *ci_owned = ci;
#else
    (void)len;
    *cr_out = (const float*)mxGetData(a);
    *ci_out = (const float*)mxGetImagData(a);
#endif
}

static mxArray* pack_complex_double_matrix(mwSize rows,
                                           mwSize cols,
                                           const double* re,
                                           const double* im) {
    mxArray* out = mxCreateDoubleMatrix(rows, cols, mxCOMPLEX);
    size_t len = (size_t)rows * (size_t)cols;
#if defined(MX_HAS_INTERLEAVED_COMPLEX) && MX_HAS_INTERLEAVED_COMPLEX
    mxComplexDouble* z = mxGetComplexDoubles(out);
    for (size_t i = 0; i < len; ++i) {
        z[i].real = re[i];
        z[i].imag = im[i];
    }
#else
    if (len > 0) {
        memcpy(mxGetPr(out), re, len * sizeof(double));
        memcpy(mxGetPi(out), im, len * sizeof(double));
    }
#endif
    return out;
}

static mxArray* pack_complex_float_matrix(mwSize rows,
                                          mwSize cols,
                                          const float* re,
                                          const float* im) {
    mxArray* out = mxCreateNumericMatrix(rows, cols, mxSINGLE_CLASS, mxCOMPLEX);
    size_t len = (size_t)rows * (size_t)cols;
#if defined(MX_HAS_INTERLEAVED_COMPLEX) && MX_HAS_INTERLEAVED_COMPLEX
    mxComplexSingle* z = mxGetComplexSingles(out);
    for (size_t i = 0; i < len; ++i) {
        z[i].real = re[i];
        z[i].imag = im[i];
    }
#else
    if (len > 0) {
        memcpy(mxGetData(out), re, len * sizeof(float));
        memcpy(mxGetImagData(out), im, len * sizeof(float));
    }
#endif
    return out;
}

/* ------------------------------------------------------------------------- */
/* Minimal zero-OpenMP strided worker pool (multiples-of-8 slice alignment)  */
/* ------------------------------------------------------------------------- */

typedef void (*slice_fn_t)(size_t start, size_t count, void* ctx);

typedef struct {
    slice_fn_t fn;
    size_t start;
    size_t count;
    void* ctx;
} slice_task_t;

#if defined(_WIN32)
static unsigned __stdcall win_worker_trampoline(void* arg) {
    slice_task_t* t = (slice_task_t*)arg;
    t->fn(t->start, t->count, t->ctx);
    return 0;
}
#else
static void* posix_worker_trampoline(void* arg) {
    slice_task_t* t = (slice_task_t*)arg;
    t->fn(t->start, t->count, t->ctx);
    return NULL;
}
#endif

static void run_parallel_slices(size_t n, int num_threads, slice_fn_t fn, void* ctx) {
    if (n == 0) {
        return;
    }
    if (num_threads <= 1 || n < 16) {
        fn(0, n, ctx);
        return;
    }
    size_t threads = (size_t)num_threads;
    if (threads > 64) {
        threads = 64;
    }
    size_t raw_chunk = (n + threads - 1) / threads;
    size_t aligned_chunk = ((raw_chunk + 7) / 8) * 8;
    size_t ntasks = (n + aligned_chunk - 1) / aligned_chunk;
    if (ntasks <= 1) {
        fn(0, n, ctx);
        return;
    }

    slice_task_t tasks[64];
    size_t start = 0;
    size_t actual = 0;
    while (start < n && actual < 64) {
        size_t count = n - start;
        if (count > aligned_chunk) {
            count = aligned_chunk;
        }
        tasks[actual].fn = fn;
        tasks[actual].start = start;
        tasks[actual].count = count;
        tasks[actual].ctx = ctx;
        start += count;
        actual++;
    }

#if defined(_WIN32)
    HANDLE handles[64];
    for (size_t i = 0; i < actual; ++i) {
        handles[i] = (HANDLE)_beginthreadex(NULL, 0, win_worker_trampoline, &tasks[i], 0, NULL);
    }
    WaitForMultipleObjects((DWORD)actual, handles, TRUE, INFINITE);
    for (size_t i = 0; i < actual; ++i) {
        CloseHandle(handles[i]);
    }
#else
    pthread_t handles[64];
    for (size_t i = 0; i < actual; ++i) {
        pthread_create(&handles[i], NULL, posix_worker_trampoline, &tasks[i]);
    }
    for (size_t i = 0; i < actual; ++i) {
        pthread_join(handles[i], NULL);
    }
#endif
}

/* ------------------------------------------------------------------------- */
/* Slice worker contexts                                                     */
/* ------------------------------------------------------------------------- */

typedef struct {
    int degree;
    size_t stride;
    const double* c;
    const double* ci;
    double* re;
    double* im;
} batch_f64_ctx_t;

static void batch_f64_worker(size_t start, size_t count, void* arg) {
    batch_f64_ctx_t* ctx = (batch_f64_ctx_t*)arg;
    if (ctx->ci == NULL) {
        polypp_solve_batch_double_strided(
            ctx->degree, count, ctx->c + start, ctx->re + start, ctx->im + start, ctx->stride);
    } else {
        polypp_solve_batch_cmplx_double_strided(
            ctx->degree, count, ctx->c + start, ctx->ci + start, ctx->re + start, ctx->im + start, ctx->stride);
    }
}

typedef struct {
    int degree;
    size_t stride;
    const double* c;
    const double* t_min;
    const double* t_max;
    double* first_root;
    uint8_t* hit_mask;
} first_root_f64_ctx_t;

static void first_root_f64_worker(size_t start, size_t count, void* arg) {
    first_root_f64_ctx_t* ctx = (first_root_f64_ctx_t*)arg;
    polypp_options_t opts;
    polypp_options_init(&opts);
    opts.row_stride = ctx->stride;
    polypp_solve_batch_first_root_double(
        ctx->degree,
        count,
        ctx->c + start,
        ctx->t_min ? ctx->t_min + start : NULL,
        ctx->t_max ? ctx->t_max + start : NULL,
        ctx->first_root + start,
        ctx->hit_mask + start,
        &opts);
}

/* ------------------------------------------------------------------------- */
/* Argument validation helpers                                               */
/* ------------------------------------------------------------------------- */

static void validate_coeff_matrix(const mxArray* a, size_t* n_out, int* deg_out) {
    if (mxGetNumberOfDimensions(a) != 2) {
        mexErrMsgIdAndTxt("polypp:invalidInput", "Coefficient array must be a 2D matrix of size N x (D + 1).");
    }
    mwSize rows = mxGetM(a);
    mwSize cols = mxGetN(a);
    if (cols < 2) {
        mexErrMsgIdAndTxt("polypp:invalidDegree", "Coefficient matrix must have at least 2 columns (degree >= 1).");
    }
    *n_out = (size_t)rows;
    *deg_out = (int)(cols - 1);
}

static int get_optional_int(int nrhs, const mxArray* prhs[], int idx, int default_val) {
    if (nrhs <= idx || mxIsEmpty(prhs[idx])) {
        return default_val;
    }
    return (int)mxGetScalar(prhs[idx]);
}

static double get_optional_double(int nrhs, const mxArray* prhs[], int idx, double default_val) {
    if (nrhs <= idx || mxIsEmpty(prhs[idx])) {
        return default_val;
    }
    return mxGetScalar(prhs[idx]);
}

/* ------------------------------------------------------------------------- */
/* Command handlers                                                          */
/* ------------------------------------------------------------------------- */

static void handle_version(int nlhs, mxArray* plhs[]) {
    (void)nlhs;
    int major = 0, minor = 0, patch = 0;
    polypp_get_version(&major, &minor, &patch);
    mxArray* out = mxCreateDoubleMatrix(1, 3, mxREAL);
    double* p = get_mut_double_ptr(out);
    p[0] = (double)major;
    p[1] = (double)minor;
    p[2] = (double)patch;
    plhs[0] = out;
}

static void handle_capabilities(int nlhs, mxArray* plhs[]) {
    (void)nlhs;
    int has_avx2 = 0, has_fma = 0, max_deg = 0;
    polypp_get_capabilities(&has_avx2, &has_fma, &max_deg);
    int active = polypp_get_active_isa();
    const char* name = polypp_isa_name(active);
    uint32_t compiled = polypp_get_compiled_isas();
    uint32_t detected = polypp_get_detected_isas();

    const char* fields[] = {
        "has_avx2",
        "has_fma",
        "max_batch_degree",
        "active_isa",
        "active_isa_name",
        "compiled_isas",
        "detected_isas"
    };
    mxArray* s = mxCreateStructMatrix(1, 1, 7, fields);
    mxSetField(s, 0, "has_avx2", mxCreateLogicalScalar(has_avx2 != 0));
    mxSetField(s, 0, "has_fma", mxCreateLogicalScalar(has_fma != 0));
    mxSetField(s, 0, "max_batch_degree", mxCreateDoubleScalar((double)max_deg));
    mxSetField(s, 0, "active_isa", mxCreateDoubleScalar((double)active));
    mxSetField(s, 0, "active_isa_name", mxCreateString(name ? name : "unknown"));
    mxSetField(s, 0, "compiled_isas", mxCreateDoubleScalar((double)compiled));
    mxSetField(s, 0, "detected_isas", mxCreateDoubleScalar((double)detected));
    plhs[0] = s;
}

static void handle_set_active_isa(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    (void)nlhs;
    if (nrhs < 2) {
        mexErrMsgIdAndTxt("polypp:invalidArgs", "set_active_isa requires an integer ISA identifier.");
    }
    int isa = (int)mxGetScalar(prhs[1]);
    int rc = polypp_set_active_isa(isa);
    plhs[0] = mxCreateDoubleScalar((double)rc);
}

static void handle_solve_batch(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    (void)nlhs;
    if (nrhs < 2) {
        mexErrMsgIdAndTxt("polypp:invalidArgs", "solve_batch requires an N x (D + 1) coefficient matrix.");
    }
    const mxArray* C = prhs[1];
    size_t n = 0;
    int deg = 0;
    validate_coeff_matrix(C, &n, &deg);
    int num_threads = get_optional_int(nrhs, prhs, 2, 1);

    if (mxIsDouble(C)) {
        size_t rlen = n * (size_t)deg;
        double* re = (double*)mxCalloc(rlen > 0 ? rlen : 1, sizeof(double));
        double* im = (double*)mxCalloc(rlen > 0 ? rlen : 1, sizeof(double));
        if (n > 0) {
            if (is_complex_array(C)) {
                const double* cr = NULL;
                const double* ci = NULL;
                double* cr_own = NULL;
                double* ci_own = NULL;
                extract_complex_double(C, n * (size_t)(deg + 1), &cr, &ci, &cr_own, &ci_own);
                batch_f64_ctx_t ctx = { deg, n, cr, ci, re, im };
                run_parallel_slices(n, num_threads, batch_f64_worker, &ctx);
                if (cr_own) mxFree(cr_own);
                if (ci_own) mxFree(ci_own);
            } else {
                const double* c = get_real_double_ptr(C);
                batch_f64_ctx_t ctx = { deg, n, c, NULL, re, im };
                run_parallel_slices(n, num_threads, batch_f64_worker, &ctx);
            }
        }
        plhs[0] = pack_complex_double_matrix((mwSize)n, (mwSize)deg, re, im);
        mxFree(re);
        mxFree(im);
    } else if (mxIsSingle(C)) {
        size_t rlen = n * (size_t)deg;
        float* re = (float*)mxCalloc(rlen > 0 ? rlen : 1, sizeof(float));
        float* im = (float*)mxCalloc(rlen > 0 ? rlen : 1, sizeof(float));
        if (n > 0) {
            if (is_complex_array(C)) {
                const float* cr = NULL;
                const float* ci = NULL;
                float* cr_own = NULL;
                float* ci_own = NULL;
                extract_complex_float(C, n * (size_t)(deg + 1), &cr, &ci, &cr_own, &ci_own);
                polypp_solve_batch_cmplx_float(deg, n, cr, ci, re, im);
                if (cr_own) mxFree(cr_own);
                if (ci_own) mxFree(ci_own);
            } else {
                const float* c = get_real_float_ptr(C);
                polypp_solve_batch_float(deg, n, c, re, im);
            }
        }
        plhs[0] = pack_complex_float_matrix((mwSize)n, (mwSize)deg, re, im);
        mxFree(re);
        mxFree(im);
    } else {
        mexErrMsgIdAndTxt("polypp:invalidType", "Coefficient matrix must be double or single.");
    }
}

static void handle_solve_batch_real(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    if (nrhs < 2) {
        mexErrMsgIdAndTxt("polypp:invalidArgs", "solve_batch_real requires a real N x (D + 1) matrix.");
    }
    const mxArray* C = prhs[1];
    if (is_complex_array(C)) {
        mexErrMsgIdAndTxt("polypp:invalidType", "solve_batch_real requires real-valued coefficients.");
    }
    size_t n = 0;
    int deg = 0;
    validate_coeff_matrix(C, &n, &deg);

    mxArray* nreal_arr = mxCreateNumericMatrix((mwSize)n, 1, mxINT32_CLASS, mxREAL);
    int32_t* nreal = (int32_t*)mxGetData(nreal_arr);

    if (mxIsDouble(C)) {
        mxArray* roots_arr = mxCreateDoubleMatrix((mwSize)n, (mwSize)deg, mxREAL);
        if (n > 0) {
            polypp_solve_batch_real_double(deg, n, get_real_double_ptr(C), get_mut_double_ptr(roots_arr), (int*)nreal);
        }
        plhs[0] = roots_arr;
    } else if (mxIsSingle(C)) {
        mxArray* roots_arr = mxCreateNumericMatrix((mwSize)n, (mwSize)deg, mxSINGLE_CLASS, mxREAL);
        if (n > 0) {
            polypp_solve_batch_real_float(deg, n, get_real_float_ptr(C), get_mut_float_ptr(roots_arr), (int*)nreal);
        }
        plhs[0] = roots_arr;
    } else {
        mxDestroyArray(nreal_arr);
        mexErrMsgIdAndTxt("polypp:invalidType", "Coefficient matrix must be double or single.");
    }
    if (nlhs >= 2) {
        plhs[1] = nreal_arr;
    } else {
        mxDestroyArray(nreal_arr);
    }
}

static void handle_solve_batch_warm(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[], int strict_try) {
    if (nrhs < 5) {
        mexErrMsgIdAndTxt("polypp:invalidArgs", "Warm solver requires (C, hints_re, hints_im, hints_valid, [max_iters, tol]).");
    }
    const mxArray* C = prhs[1];
    if (!mxIsDouble(C)) {
        mexErrMsgIdAndTxt("polypp:invalidType", "Warm-start solvers require double-precision coefficients.");
    }
    size_t n = 0;
    int deg = 0;
    validate_coeff_matrix(C, &n, &deg);

    if (!mxIsDouble(prhs[2]) || !mxIsDouble(prhs[3]) || !mxIsUint8(prhs[4])) {
        mexErrMsgIdAndTxt("polypp:invalidType", "hints_re and hints_im must be double; hints_valid must be uint8.");
    }
    if (mxGetM(prhs[2]) != (mwSize)n || mxGetN(prhs[2]) != (mwSize)deg ||
        mxGetM(prhs[3]) != (mwSize)n || mxGetN(prhs[3]) != (mwSize)deg ||
        mxGetNumberOfElements(prhs[4]) != n) {
        mexErrMsgIdAndTxt("polypp:invalidSize", "Hint array dimensions do not match N x D and N.");
    }

    int max_iters = get_optional_int(nrhs, prhs, 5, 8);
    double tol = get_optional_double(nrhs, prhs, 6, 0.0);

    mxArray* hre_out = mxDuplicateArray(prhs[2]);
    mxArray* him_out = mxDuplicateArray(prhs[3]);
    mxArray* hval_out = mxDuplicateArray(prhs[4]);

    size_t rlen = n * (size_t)deg;
    double* re = (double*)mxCalloc(rlen > 0 ? rlen : 1, sizeof(double));
    double* im = (double*)mxCalloc(rlen > 0 ? rlen : 1, sizeof(double));
    mxArray* mask_out = strict_try ? mxCreateNumericMatrix((mwSize)n, 1, mxUINT8_CLASS, mxREAL) : NULL;
    uint8_t* mask_ptr = mask_out ? (uint8_t*)mxGetData(mask_out) : NULL;

    size_t hits = 0;
    if (n > 0) {
        if (is_complex_array(C)) {
            const double* cr = NULL;
            const double* ci = NULL;
            double* cr_own = NULL;
            double* ci_own = NULL;
            extract_complex_double(C, n * (size_t)(deg + 1), &cr, &ci, &cr_own, &ci_own);
            if (strict_try) {
                hits = polypp_try_solve_batch_warm_cmplx_double(
                    deg, n, cr, ci, re, im,
                    get_mut_double_ptr(hre_out), get_mut_double_ptr(him_out),
                    (uint8_t*)mxGetData(hval_out), mask_ptr, max_iters, tol);
            } else {
                hits = polypp_solve_batch_warm_cmplx_double(
                    deg, n, cr, ci, re, im,
                    get_mut_double_ptr(hre_out), get_mut_double_ptr(him_out),
                    (uint8_t*)mxGetData(hval_out), max_iters, tol);
            }
            if (cr_own) mxFree(cr_own);
            if (ci_own) mxFree(ci_own);
        } else {
            if (strict_try) {
                hits = polypp_try_solve_batch_warm_double(
                    deg, n, get_real_double_ptr(C), re, im,
                    get_mut_double_ptr(hre_out), get_mut_double_ptr(him_out),
                    (uint8_t*)mxGetData(hval_out), mask_ptr, max_iters, tol);
            } else {
                hits = polypp_solve_batch_warm_double(
                    deg, n, get_real_double_ptr(C), re, im,
                    get_mut_double_ptr(hre_out), get_mut_double_ptr(him_out),
                    (uint8_t*)mxGetData(hval_out), max_iters, tol);
            }
        }
    }

    plhs[0] = pack_complex_double_matrix((mwSize)n, (mwSize)deg, re, im);
    mxFree(re);
    mxFree(im);

    if (nlhs >= 2) plhs[1] = hre_out; else mxDestroyArray(hre_out);
    if (nlhs >= 3) plhs[2] = him_out; else mxDestroyArray(him_out);
    if (nlhs >= 4) plhs[3] = hval_out; else mxDestroyArray(hval_out);
    if (strict_try) {
        if (nlhs >= 5) plhs[4] = mask_out; else mxDestroyArray(mask_out);
        if (nlhs >= 6) plhs[5] = mxCreateDoubleScalar((double)hits);
    } else {
        if (nlhs >= 5) plhs[4] = mxCreateDoubleScalar((double)hits);
    }
}

static void handle_solve_batch_certified(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    if (nrhs < 2) {
        mexErrMsgIdAndTxt("polypp:invalidArgs", "solve_batch_certified requires a double N x (D + 1) matrix.");
    }
    const mxArray* C = prhs[1];
    if (!mxIsDouble(C)) {
        mexErrMsgIdAndTxt("polypp:invalidType", "Certified solver requires double-precision coefficients.");
    }
    size_t n = 0;
    int deg = 0;
    validate_coeff_matrix(C, &n, &deg);

    double rel_tol = get_optional_double(nrhs, prhs, 2, 1e-12);
    double abs_tol = get_optional_double(nrhs, prhs, 3, 0.0);
    int allow_ext = get_optional_int(nrhs, prhs, 4, 1);

    size_t rlen = n * (size_t)deg;
    double* re = (double*)mxCalloc(rlen > 0 ? rlen : 1, sizeof(double));
    double* im = (double*)mxCalloc(rlen > 0 ? rlen : 1, sizeof(double));
    mxArray* radii_arr = mxCreateDoubleMatrix((mwSize)n, (mwSize)deg, mxREAL);
    mxArray* cids_arr = mxCreateNumericMatrix((mwSize)n, (mwSize)deg, mxINT32_CLASS, mxREAL);
    mxArray* status_arr = mxCreateNumericMatrix((mwSize)n, (mwSize)deg, mxUINT8_CLASS, mxREAL);

    size_t escalated = 0;
    if (n > 0) {
        if (is_complex_array(C)) {
            const double* cr = NULL;
            const double* ci = NULL;
            double* cr_own = NULL;
            double* ci_own = NULL;
            extract_complex_double(C, n * (size_t)(deg + 1), &cr, &ci, &cr_own, &ci_own);
            escalated = polypp_solve_batch_certified_cmplx_double(
                deg, n, cr, ci, re, im,
                get_mut_double_ptr(radii_arr), (int*)mxGetData(cids_arr), (uint8_t*)mxGetData(status_arr),
                rel_tol, abs_tol, allow_ext);
            if (cr_own) mxFree(cr_own);
            if (ci_own) mxFree(ci_own);
        } else {
            escalated = polypp_solve_batch_certified_double(
                deg, n, get_real_double_ptr(C), re, im,
                get_mut_double_ptr(radii_arr), (int*)mxGetData(cids_arr), (uint8_t*)mxGetData(status_arr),
                rel_tol, abs_tol, allow_ext);
        }
    }

    plhs[0] = pack_complex_double_matrix((mwSize)n, (mwSize)deg, re, im);
    mxFree(re);
    mxFree(im);
    if (nlhs >= 2) plhs[1] = radii_arr; else mxDestroyArray(radii_arr);
    if (nlhs >= 3) plhs[2] = cids_arr; else mxDestroyArray(cids_arr);
    if (nlhs >= 4) plhs[3] = status_arr; else mxDestroyArray(status_arr);
    if (nlhs >= 5) plhs[4] = mxCreateDoubleScalar((double)escalated);
}

static void parse_options_struct(const mxArray* opt_arr, polypp_options_t* opts) {
    polypp_options_init(opts);
    if (opt_arr == NULL || mxIsEmpty(opt_arr)) {
        return;
    }
    if (!mxIsStruct(opt_arr)) {
        mexErrMsgIdAndTxt("polypp:invalidOptions", "Options argument must be a struct.");
    }
    const mxArray* f;
    if ((f = mxGetField(opt_arr, 0, "rel_tol")) != NULL && !mxIsEmpty(f))
        opts->rel_tol = mxGetScalar(f);
    if ((f = mxGetField(opt_arr, 0, "abs_tol")) != NULL && !mxIsEmpty(f))
        opts->abs_tol = mxGetScalar(f);
    if ((f = mxGetField(opt_arr, 0, "coeff_uncertainty")) != NULL && !mxIsEmpty(f))
        opts->coeff_uncertainty = mxGetScalar(f);
    if ((f = mxGetField(opt_arr, 0, "polish_level")) != NULL && !mxIsEmpty(f))
        opts->polish_level = (int)mxGetScalar(f);
    if ((f = mxGetField(opt_arr, 0, "scaling_mode")) != NULL && !mxIsEmpty(f))
        opts->scaling_mode = (int)mxGetScalar(f);
    if ((f = mxGetField(opt_arr, 0, "max_iters")) != NULL && !mxIsEmpty(f))
        opts->max_iters = (int)mxGetScalar(f);
}

static void handle_solve_batch_diagnosed(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    if (nrhs < 2) {
        mexErrMsgIdAndTxt("polypp:invalidArgs", "solve_batch_diagnosed requires a double N x (D + 1) matrix.");
    }
    const mxArray* C = prhs[1];
    if (!mxIsDouble(C)) {
        mexErrMsgIdAndTxt("polypp:invalidType", "Diagnosed solver requires double-precision coefficients.");
    }
    size_t n = 0;
    int deg = 0;
    validate_coeff_matrix(C, &n, &deg);

    polypp_options_t opts;
    parse_options_struct(nrhs >= 3 ? prhs[2] : NULL, &opts);

    size_t rlen = n * (size_t)deg;
    double* re = (double*)mxCalloc(rlen > 0 ? rlen : 1, sizeof(double));
    double* im = (double*)mxCalloc(rlen > 0 ? rlen : 1, sizeof(double));

    mxArray* radii_arr = mxCreateDoubleMatrix((mwSize)n, (mwSize)deg, mxREAL);
    mxArray* cond_arr = mxCreateDoubleMatrix((mwSize)n, (mwSize)deg, mxREAL);
    mxArray* berr_arr = mxCreateDoubleMatrix((mwSize)n, (mwSize)deg, mxREAL);
    mxArray* cids_arr = mxCreateNumericMatrix((mwSize)n, (mwSize)deg, mxINT32_CLASS, mxREAL);
    mxArray* rstat_arr = mxCreateNumericMatrix((mwSize)n, (mwSize)deg, mxUINT8_CLASS, mxREAL);
    mxArray* effdeg_arr = mxCreateNumericMatrix((mwSize)n, 1, mxINT32_CLASS, mxREAL);
    mxArray* lstat_arr = mxCreateNumericMatrix((mwSize)n, 1, mxUINT8_CLASS, mxREAL);

    polypp_diagnostics_t diag;
    polypp_diagnostics_init(&diag);
    if (n > 0) {
        diag.radii_soa = get_mut_double_ptr(radii_arr);
        diag.cond_soa = get_mut_double_ptr(cond_arr);
        diag.berr_soa = get_mut_double_ptr(berr_arr);
        diag.cluster_ids_soa = (int*)mxGetData(cids_arr);
        diag.root_status_soa = (uint8_t*)mxGetData(rstat_arr);
        diag.effective_degree = (int*)mxGetData(effdeg_arr);
        diag.lane_status = (uint8_t*)mxGetData(lstat_arr);
    }

    polypp_status_t st = POLYPP_OK;
    if (n > 0) {
        if (is_complex_array(C)) {
            const double* cr = NULL;
            const double* ci = NULL;
            double* cr_own = NULL;
            double* ci_own = NULL;
            extract_complex_double(C, n * (size_t)(deg + 1), &cr, &ci, &cr_own, &ci_own);
            st = polypp_solve_batch_diagnosed_cmplx_double(deg, n, cr, ci, re, im, &opts, &diag);
            if (cr_own) mxFree(cr_own);
            if (ci_own) mxFree(ci_own);
        } else {
            st = polypp_solve_batch_diagnosed_double(deg, n, get_real_double_ptr(C), re, im, &opts, &diag);
        }
    }

    plhs[0] = pack_complex_double_matrix((mwSize)n, (mwSize)deg, re, im);
    mxFree(re);
    mxFree(im);

    const char* fields[] = {
        "radii", "cond", "berr", "cluster_ids", "root_status",
        "effective_degree", "lane_status", "escalated_count",
        "deep_escalated_count", "status", "status_string"
    };
    mxArray* ds = mxCreateStructMatrix(1, 1, 11, fields);
    mxSetField(ds, 0, "radii", radii_arr);
    mxSetField(ds, 0, "cond", cond_arr);
    mxSetField(ds, 0, "berr", berr_arr);
    mxSetField(ds, 0, "cluster_ids", cids_arr);
    mxSetField(ds, 0, "root_status", rstat_arr);
    mxSetField(ds, 0, "effective_degree", effdeg_arr);
    mxSetField(ds, 0, "lane_status", lstat_arr);
    mxSetField(ds, 0, "escalated_count", mxCreateDoubleScalar((double)diag.escalated_count));
    mxSetField(ds, 0, "deep_escalated_count", mxCreateDoubleScalar((double)diag.deep_escalated_count));
    mxSetField(ds, 0, "status", mxCreateDoubleScalar((double)st));
    mxSetField(ds, 0, "status_string", mxCreateString(polypp_status_string(st)));

    if (nlhs >= 2) plhs[1] = ds; else mxDestroyArray(ds);
    if (nlhs >= 3) plhs[2] = mxCreateDoubleScalar((double)st);
}

static void handle_solve_batch_interval(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    if (nrhs < 2) {
        mexErrMsgIdAndTxt("polypp:invalidArgs", "solve_batch_interval requires a real N x (D + 1) matrix.");
    }
    const mxArray* C = prhs[1];
    if (is_complex_array(C)) {
        mexErrMsgIdAndTxt("polypp:invalidType", "solve_batch_interval requires real-valued coefficients.");
    }
    size_t n = 0;
    int deg = 0;
    validate_coeff_matrix(C, &n, &deg);

    const mxArray* tmin_arr = (nrhs >= 3 && !mxIsEmpty(prhs[2])) ? prhs[2] : NULL;
    const mxArray* tmax_arr = (nrhs >= 4 && !mxIsEmpty(prhs[3])) ? prhs[3] : NULL;
    if (tmin_arr && mxGetNumberOfElements(tmin_arr) != n) {
        mexErrMsgIdAndTxt("polypp:invalidSize", "t_min must have length N.");
    }
    if (tmax_arr && mxGetNumberOfElements(tmax_arr) != n) {
        mexErrMsgIdAndTxt("polypp:invalidSize", "t_max must have length N.");
    }

    mxArray* nreal_arr = mxCreateNumericMatrix((mwSize)n, 1, mxINT32_CLASS, mxREAL);
    int32_t* nreal = (int32_t*)mxGetData(nreal_arr);
    polypp_status_t st = POLYPP_OK;

    if (mxIsDouble(C)) {
        if ((tmin_arr && !mxIsDouble(tmin_arr)) || (tmax_arr && !mxIsDouble(tmax_arr))) {
            mxDestroyArray(nreal_arr);
            mexErrMsgIdAndTxt("polypp:invalidType", "t_min and t_max must match double precision.");
        }
        mxArray* roots_arr = mxCreateDoubleMatrix((mwSize)n, (mwSize)deg, mxREAL);
        if (n > 0) {
            st = polypp_solve_batch_interval_double(
                deg, n, get_real_double_ptr(C),
                tmin_arr ? get_real_double_ptr(tmin_arr) : NULL,
                tmax_arr ? get_real_double_ptr(tmax_arr) : NULL,
                get_mut_double_ptr(roots_arr), (int*)nreal, NULL);
        }
        plhs[0] = roots_arr;
    } else if (mxIsSingle(C)) {
        if ((tmin_arr && !mxIsSingle(tmin_arr)) || (tmax_arr && !mxIsSingle(tmax_arr))) {
            mxDestroyArray(nreal_arr);
            mexErrMsgIdAndTxt("polypp:invalidType", "t_min and t_max must match single precision.");
        }
        mxArray* roots_arr = mxCreateNumericMatrix((mwSize)n, (mwSize)deg, mxSINGLE_CLASS, mxREAL);
        if (n > 0) {
            st = polypp_solve_batch_interval_float(
                deg, n, get_real_float_ptr(C),
                tmin_arr ? get_real_float_ptr(tmin_arr) : NULL,
                tmax_arr ? get_real_float_ptr(tmax_arr) : NULL,
                get_mut_float_ptr(roots_arr), (int*)nreal, NULL);
        }
        plhs[0] = roots_arr;
    } else {
        mxDestroyArray(nreal_arr);
        mexErrMsgIdAndTxt("polypp:invalidType", "Coefficient matrix must be double or single.");
    }

    if (nlhs >= 2) plhs[1] = nreal_arr; else mxDestroyArray(nreal_arr);
    if (nlhs >= 3) plhs[2] = mxCreateDoubleScalar((double)st);
}

static void handle_solve_batch_first_root(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    if (nrhs < 2) {
        mexErrMsgIdAndTxt("polypp:invalidArgs", "solve_batch_first_root requires a real N x (D + 1) matrix.");
    }
    const mxArray* C = prhs[1];
    if (is_complex_array(C)) {
        mexErrMsgIdAndTxt("polypp:invalidType", "solve_batch_first_root requires real-valued coefficients.");
    }
    size_t n = 0;
    int deg = 0;
    validate_coeff_matrix(C, &n, &deg);

    const mxArray* tmin_arr = (nrhs >= 3 && !mxIsEmpty(prhs[2])) ? prhs[2] : NULL;
    const mxArray* tmax_arr = (nrhs >= 4 && !mxIsEmpty(prhs[3])) ? prhs[3] : NULL;
    int num_threads = get_optional_int(nrhs, prhs, 4, 1);

    if (tmin_arr && mxGetNumberOfElements(tmin_arr) != n) {
        mexErrMsgIdAndTxt("polypp:invalidSize", "t_min must have length N.");
    }
    if (tmax_arr && mxGetNumberOfElements(tmax_arr) != n) {
        mexErrMsgIdAndTxt("polypp:invalidSize", "t_max must have length N.");
    }

    mxArray* mask_arr = mxCreateNumericMatrix((mwSize)n, 1, mxUINT8_CLASS, mxREAL);
    uint8_t* mask = (uint8_t*)mxGetData(mask_arr);
    polypp_status_t st = POLYPP_OK;

    if (mxIsDouble(C)) {
        if ((tmin_arr && !mxIsDouble(tmin_arr)) || (tmax_arr && !mxIsDouble(tmax_arr))) {
            mxDestroyArray(mask_arr);
            mexErrMsgIdAndTxt("polypp:invalidType", "t_min and t_max must match double precision.");
        }
        mxArray* out_arr = mxCreateDoubleMatrix((mwSize)n, 1, mxREAL);
        if (n > 0) {
            if (num_threads > 1 && n >= 16) {
                first_root_f64_ctx_t ctx = {
                    deg, n, get_real_double_ptr(C),
                    tmin_arr ? get_real_double_ptr(tmin_arr) : NULL,
                    tmax_arr ? get_real_double_ptr(tmax_arr) : NULL,
                    get_mut_double_ptr(out_arr), mask
                };
                run_parallel_slices(n, num_threads, first_root_f64_worker, &ctx);
            } else {
                st = polypp_solve_batch_first_root_double(
                    deg, n, get_real_double_ptr(C),
                    tmin_arr ? get_real_double_ptr(tmin_arr) : NULL,
                    tmax_arr ? get_real_double_ptr(tmax_arr) : NULL,
                    get_mut_double_ptr(out_arr), mask, NULL);
            }
        }
        plhs[0] = out_arr;
    } else if (mxIsSingle(C)) {
        if ((tmin_arr && !mxIsSingle(tmin_arr)) || (tmax_arr && !mxIsSingle(tmax_arr))) {
            mxDestroyArray(mask_arr);
            mexErrMsgIdAndTxt("polypp:invalidType", "t_min and t_max must match single precision.");
        }
        mxArray* out_arr = mxCreateNumericMatrix((mwSize)n, 1, mxSINGLE_CLASS, mxREAL);
        if (n > 0) {
            st = polypp_solve_batch_first_root_float(
                deg, n, get_real_float_ptr(C),
                tmin_arr ? get_real_float_ptr(tmin_arr) : NULL,
                tmax_arr ? get_real_float_ptr(tmax_arr) : NULL,
                get_mut_float_ptr(out_arr), mask, NULL);
        }
        plhs[0] = out_arr;
    } else {
        mxDestroyArray(mask_arr);
        mexErrMsgIdAndTxt("polypp:invalidType", "Coefficient matrix must be double or single.");
    }

    if (nlhs >= 2) plhs[1] = mask_arr; else mxDestroyArray(mask_arr);
    if (nlhs >= 3) plhs[2] = mxCreateDoubleScalar((double)st);
}

/* ------------------------------------------------------------------------- */
/* MEX entry point                                                           */
/* ------------------------------------------------------------------------- */

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    if (nrhs < 1 || !mxIsChar(prhs[0])) {
        mexErrMsgIdAndTxt("polypp:invalidCommand", "First argument must be a command string.");
    }
    char cmd[64];
    if (mxGetString(prhs[0], cmd, sizeof(cmd)) != 0) {
        mexErrMsgIdAndTxt("polypp:invalidCommand", "Failed to read command string.");
    }

    if (strcmp(cmd, "version") == 0) {
        handle_version(nlhs, plhs);
    } else if (strcmp(cmd, "capabilities") == 0) {
        handle_capabilities(nlhs, plhs);
    } else if (strcmp(cmd, "set_active_isa") == 0) {
        handle_set_active_isa(nlhs, plhs, nrhs, prhs);
    } else if (strcmp(cmd, "solve_batch") == 0) {
        handle_solve_batch(nlhs, plhs, nrhs, prhs);
    } else if (strcmp(cmd, "solve_batch_real") == 0) {
        handle_solve_batch_real(nlhs, plhs, nrhs, prhs);
    } else if (strcmp(cmd, "solve_batch_warm") == 0) {
        handle_solve_batch_warm(nlhs, plhs, nrhs, prhs, 0);
    } else if (strcmp(cmd, "try_solve_batch_warm") == 0) {
        handle_solve_batch_warm(nlhs, plhs, nrhs, prhs, 1);
    } else if (strcmp(cmd, "solve_batch_certified") == 0) {
        handle_solve_batch_certified(nlhs, plhs, nrhs, prhs);
    } else if (strcmp(cmd, "solve_batch_diagnosed") == 0) {
        handle_solve_batch_diagnosed(nlhs, plhs, nrhs, prhs);
    } else if (strcmp(cmd, "solve_batch_interval") == 0) {
        handle_solve_batch_interval(nlhs, plhs, nrhs, prhs);
    } else if (strcmp(cmd, "solve_batch_first_root") == 0) {
        handle_solve_batch_first_root(nlhs, plhs, nrhs, prhs);
    } else {
        mexErrMsgIdAndTxt("polypp:unknownCommand", "Unknown polypp_mex command: %s", cmd);
    }
}
