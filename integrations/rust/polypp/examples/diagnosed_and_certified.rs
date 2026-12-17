// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

//! Certified adaptive-precision and diagnosed batch solving on an ill-conditioned
//! Wilkinson polynomial alongside degenerate inputs.

use polypp::{solve_batch_certified_f64, solve_batch_diagnosed_f64, PolishLevel, SolveOptions};

fn monic_from_roots(roots: &[f64]) -> Vec<f64> {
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Degree-15 Wilkinson polynomial: prod_{k=1..15} (x - k)
    let degree = 15;
    let true_roots: Vec<f64> = (1..=degree).map(|k| k as f64).collect();
    let w15 = monic_from_roots(&true_roots);

    let cert = solve_batch_certified_f64(degree, 1, &w15, 1e-12, 0.0, 1)?;
    let max_radius = cert.radii.iter().copied().fold(0.0f64, f64::max);
    println!(
        "Wilkinson-15 certified: escalated={}, max_radius={:.3e}",
        cert.escalated_count, max_radius
    );

    // Diagnosed batch with 3 elements: well-conditioned, leading-zero, all-zero
    let diag_coeffs = vec![
        2.0, -4.0, 0.0, // c_0
        -3.0, 2.0, 0.0, // c_1
        1.0, 0.0, 0.0,  // c_2
    ];
    let mut opts = SolveOptions::default();
    opts.polish_level = PolishLevel::Standard;

    let diag = solve_batch_diagnosed_f64(2, 3, &diag_coeffs, opts)?;
    println!("Batch status: {}", diag.status);
    for i in 0..3 {
        println!(
            "  element {}: status={}, effective_degree={}",
            i, diag.lane_status[i], diag.effective_degree[i]
        );
    }

    Ok(())
}
