// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

use polypp::{
    active_isa, capabilities, compiled_isas, detected_isas, isa_name, set_active_isa,
    solve_batch_certified_complex_f64, solve_batch_certified_f64, solve_batch_complex_f32,
    solve_batch_complex_f64, solve_batch_diagnosed_complex_f64, solve_batch_diagnosed_f64,
    solve_batch_f32, solve_batch_f64, solve_batch_f64_parallel, solve_batch_first_root_f32,
    solve_batch_first_root_f64, solve_batch_first_root_f64_parallel, solve_batch_interval_f32,
    solve_batch_interval_f64, solve_batch_real_f32, solve_batch_real_f64,
    solve_batch_warm_complex_f64, solve_batch_warm_f64, try_solve_batch_warm_f64, version, Isa,
    PolishLevel, RootStatus, SolveOptions, Status, WarmState,
};

fn build_monic_from_real_roots(roots: &[f64]) -> Vec<f64> {
    let mut coeffs = vec![1.0f64];
    for &r in roots {
        let mut next = vec![0.0f64; coeffs.len() + 1];
        for (k, &c) in coeffs.iter().enumerate() {
            next[k] -= c * r;
            next[k + 1] += c;
        }
        coeffs = next;
    }
    coeffs
}

fn pack_soa(polys: &[Vec<f64>]) -> (usize, usize, Vec<f64>) {
    let n = polys.len();
    let degree = polys[0].len() - 1;
    let mut out = vec![0.0f64; (degree + 1) * n];
    for (i, poly) in polys.iter().enumerate() {
        for (k, &c) in poly.iter().enumerate() {
            out[k * n + i] = c;
        }
    }
    (degree, n, out)
}

#[test]
fn test_version_and_capabilities() {
    let v = version();
    assert!(v.major >= 2, "expected polypp v2+, got {}", v);
    let caps = capabilities();
    assert!(caps.max_batch_degree >= 16);
    let active = active_isa();
    assert_ne!(active, Isa::Auto);
    assert!(!isa_name(active).is_empty());
    assert_ne!(compiled_isas(), 0);
    assert_ne!(detected_isas(), 0);
    // Restore automatic selection cleanly.
    set_active_isa(Isa::Auto).expect("restoring automatic ISA should succeed");
}

#[test]
fn test_general_real_and_complex_batches() {
    // Polynomial 0: (x - 1)(x - 2)(x - 3)(x - 4)
    // Polynomial 1: (x^2 + 1)(x^2 - 4) = x^4 - 3x^2 - 4 -> roots +-2, +-i
    let p0 = build_monic_from_real_roots(&[1.0, 2.0, 3.0, 4.0]);
    let p1 = vec![-4.0, 0.0, -3.0, 0.0, 1.0];
    let (deg, n, coeffs) = pack_soa(&[p0, p1]);

    let res = solve_batch_f64(deg, n, &coeffs).unwrap();
    let mut r0: Vec<f64> = (0..deg).map(|k| res.root(0, k).0).collect();
    r0.sort_by(|a, b| a.total_cmp(b));
    for (got, want) in r0.iter().zip([1.0, 2.0, 3.0, 4.0]) {
        assert!((got - want).abs() < 1e-12, "got {}, want {}", got, want);
    }

    // Single-precision batch
    let coeffs_f32: Vec<f32> = coeffs.iter().map(|&v| v as f32).collect();
    let res_f32 = solve_batch_f32(deg, n, &coeffs_f32).unwrap();
    let mut r0_f32: Vec<f32> = (0..deg).map(|k| res_f32.root(0, k).0).collect();
    r0_f32.sort_by(|a, b| a.total_cmp(b));
    for (got, want) in r0_f32.iter().zip([1.0f32, 2.0, 3.0, 4.0]) {
        assert!((got - want).abs() < 1e-4, "got {}, want {}", got, want);
    }

    // Complex-coefficient quadratic: (z - (1 + 2i))(z - (-3 + i)) = z^2 + (2 - 3i)z + (-5 - 5i)
    let cr = vec![-5.0, 2.0, 1.0];
    let ci = vec![-5.0, -3.0, 0.0];
    let cres = solve_batch_complex_f64(2, 1, &cr, &ci).unwrap();
    let mut roots = vec![cres.root(0, 0), cres.root(0, 1)];
    roots.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert!((roots[0].0 - (-3.0)).abs() < 1e-12 && (roots[0].1 - 1.0).abs() < 1e-12);
    assert!((roots[1].0 - 1.0).abs() < 1e-12 && (roots[1].1 - 2.0).abs() < 1e-12);

    let cr32: Vec<f32> = cr.iter().map(|&v| v as f32).collect();
    let ci32: Vec<f32> = ci.iter().map(|&v| v as f32).collect();
    let cres32 = solve_batch_complex_f32(2, 1, &cr32, &ci32).unwrap();
    assert_eq!(cres32.re.len(), 2);
}

#[test]
fn test_real_roots_only_and_empty_batch() {
    let p0 = build_monic_from_real_roots(&[-2.5, 0.5, 3.0]);
    let p1 = vec![0.0, 1.0, 0.0, 1.0];
    let (deg, n, coeffs) = pack_soa(&[p0, p1]);

    let res = solve_batch_real_f64(deg, n, &coeffs).unwrap();
    assert_eq!(res.counts, vec![3, 1]);
    let mut r0 = res.roots_for(0);
    r0.sort_by(|a, b| a.total_cmp(b));
    for (got, want) in r0.iter().zip([-2.5, 0.5, 3.0]) {
        assert!((got - want).abs() < 1e-12);
    }
    assert!(res.roots_for(1)[0].abs() < 1e-12);

    let coeffs_f32: Vec<f32> = coeffs.iter().map(|&v| v as f32).collect();
    let res_f32 = solve_batch_real_f32(deg, n, &coeffs_f32).unwrap();
    assert_eq!(res_f32.counts, vec![3, 1]);

    // Empty batch (N = 0) must be a valid no-op.
    let empty = solve_batch_f64(4, 0, &[]).unwrap();
    assert!(empty.re.is_empty());
}

#[test]
fn test_certified_and_diagnosed_wilkinson_and_degenerates() {
    // Wilkinson degree 15: prod_{k=1..15} (x - k)
    let w15_roots: Vec<f64> = (1..=15).map(|k| k as f64).collect();
    let w15 = build_monic_from_real_roots(&w15_roots);
    let cert = solve_batch_certified_f64(15, 1, &w15, 1e-12, 0.0, 1).unwrap();
    assert!(cert.escalated_count >= 1);
    assert!(cert.statuses.iter().all(|&s| s == RootStatus::Certified));
    let mut found = cert.re.clone();
    found.sort_by(|a, b| a.total_cmp(b));
    for (got, want) in found.iter().zip(w15_roots.iter()) {
        assert!((got - want).abs() < 1e-10, "got {}, want {}", got, want);
    }

    // Complex certified check on degree-2
    let cr = vec![-5.0, 2.0, 1.0];
    let ci = vec![-5.0, -3.0, 0.0];
    let ccert = solve_batch_certified_complex_f64(2, 1, &cr, &ci, 1e-12, 0.0, 1).unwrap();
    assert!(ccert.statuses.iter().all(|&s| s == RootStatus::Certified));

    // Diagnosed mixed batch: normal quadratic, leading-zero deflation, all-zero, NaN
    let p_ok = vec![2.0, -3.0, 1.0]; // (x - 1)(x - 2)
    let p_lead_zero = vec![-4.0, 2.0, 0.0]; // 2x - 4 = 0 -> root 2, 1 infinite
    let p_zero = vec![0.0, 0.0, 0.0];
    let p_nan = vec![f64::NAN, 1.0, 1.0];
    let (deg, n, coeffs) = pack_soa(&[p_ok, p_lead_zero, p_zero, p_nan]);

    let mut opts = SolveOptions::default();
    opts.polish_level = PolishLevel::Standard;
    let diag = solve_batch_diagnosed_f64(deg, n, &coeffs, opts).unwrap();
    assert_ne!(diag.status, Status::Ok);
    assert_eq!(diag.lane_status[0], Status::Ok);
    assert_eq!(diag.effective_degree[0], 2);
    assert_eq!(diag.lane_status[1], Status::Ok);
    assert_eq!(diag.effective_degree[1], 1);
    assert_eq!(diag.lane_status[2], Status::ZeroPoly);
    assert_eq!(diag.effective_degree[2], -1);
    assert_eq!(diag.lane_status[3], Status::NonFinite);
    assert_eq!(diag.effective_degree[3], -1);

    let cdiag = solve_batch_diagnosed_complex_f64(2, 1, &cr, &ci, SolveOptions::default()).unwrap();
    assert_eq!(cdiag.status, Status::Ok);
    assert!(cdiag.berr.iter().all(|&b| b < 1e-12));
}

#[test]
fn test_warm_start_continuation() {
    let n = 16usize;
    let degree = 8usize;
    let base_roots: Vec<f64> = (1..=degree)
        .map(|k| (std::f64::consts::PI * (2.0 * k as f64 - 1.0) / (2.0 * degree as f64)).cos())
        .collect();
    let base_poly = build_monic_from_real_roots(&base_roots);
    let polys: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut p = base_poly.clone();
            p[0] += 1e-5 * (i as f64);
            p
        })
        .collect();
    let (_, _, coeffs0) = pack_soa(&polys);

    let mut state = WarmState::new(degree, n).unwrap();
    // Cold step: zero warm hits, populates hints
    let (hits0, _) = solve_batch_warm_f64(degree, n, &coeffs0, &mut state, 8, 0.0).unwrap();
    assert_eq!(hits0, 0);

    // Small perturbation: strict try_warm should hit all elements
    let mut coeffs1 = coeffs0.clone();
    for i in 0..n {
        coeffs1[i] += 1e-7;
    }
    let try_res = try_solve_batch_warm_f64(degree, n, &coeffs1, &mut state, 8, 0.0).unwrap();
    assert_eq!(try_res.hits, n);
    assert!(try_res.hit_mask.iter().all(|&m| m == 1));

    // Complex warm-start check
    let mut cstate = WarmState::new(2, 1).unwrap();
    let cr = vec![-5.0, 2.0, 1.0];
    let ci = vec![-5.0, -3.0, 0.0];
    let (ch0, _) = solve_batch_warm_complex_f64(2, 1, &cr, &ci, &mut cstate, 8, 0.0).unwrap();
    assert_eq!(ch0, 0);
    let cr2 = vec![-5.0 + 1e-7, 2.0, 1.0];
    let (ch1, _) = solve_batch_warm_complex_f64(2, 1, &cr2, &ci, &mut cstate, 8, 0.0).unwrap();
    assert_eq!(ch1, 1);
}

#[test]
fn test_bounded_interval_first_root_and_parallel_bit_exact() {
    let n = 128usize;
    let degree = 4usize;
    let mut polys = Vec::with_capacity(n);
    for i in 0..n {
        if i % 2 == 0 {
            // Roots at -0.5, 0.25, 0.75, 1.5 -> inside [0, 1]: 0.25 and 0.75
            let shift = 1e-4 * (i as f64);
            polys.push(build_monic_from_real_roots(&[
                -0.5,
                0.25 + shift,
                0.75 + shift,
                1.5,
            ]));
        } else {
            // No roots in [0, 1]: roots at 2, 3, 4, 5
            polys.push(build_monic_from_real_roots(&[2.0, 3.0, 4.0, 5.0]));
        }
    }
    let (_, _, coeffs) = pack_soa(&polys);

    // Bounded interval [0, 1]
    let iv = solve_batch_interval_f64(degree, n, &coeffs, None, None, None).unwrap();
    assert_eq!(iv.counts[0], 2);
    assert!((iv.roots_for(0)[0] - 0.25).abs() < 1e-12);
    assert!((iv.roots_for(0)[1] - 0.75).abs() < 1e-12);
    assert_eq!(iv.counts[1], 0);

    // Single-precision interval and first root
    let coeffs_f32: Vec<f32> = coeffs.iter().map(|&v| v as f32).collect();
    let iv32 = solve_batch_interval_f32(degree, n, &coeffs_f32, None, None, None).unwrap();
    assert_eq!(iv32.counts[0], 2);
    let fr32 = solve_batch_first_root_f32(degree, n, &coeffs_f32, None, None, None).unwrap();
    assert_eq!(fr32.hit_mask[0], 1);
    assert_eq!(fr32.hit_mask[1], 0);

    // Bit-exact parity between single-threaded and 4-thread strided execution
    let seq = solve_batch_f64(degree, n, &coeffs).unwrap();
    let par = solve_batch_f64_parallel(degree, n, &coeffs, 4).unwrap();
    assert_eq!(seq.re, par.re);
    assert_eq!(seq.im, par.im);

    let fr_seq = solve_batch_first_root_f64(degree, n, &coeffs, None, None, None).unwrap();
    let fr_par = solve_batch_first_root_f64_parallel(degree, n, &coeffs, None, None, 4).unwrap();
    assert_eq!(fr_seq.hit_mask, fr_par.hit_mask);
    assert_eq!(fr_seq.first_root, fr_par.first_root);
}
