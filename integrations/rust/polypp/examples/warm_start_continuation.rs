// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

//! Warm-start continuation across a smoothly varying sequence of degree-10 polynomials.

use polypp::{solve_batch_warm_f64, WarmState};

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
    let degree = 10;
    let n = 64;
    let base_roots: Vec<f64> = (1..=degree)
        .map(|k| (std::f64::consts::PI * (2.0 * k as f64 - 1.0) / (2.0 * degree as f64)).cos())
        .collect();
    let base_poly = monic_from_roots(&base_roots);

    let mut coeffs = vec![0.0f64; (degree + 1) * n];
    for i in 0..n {
        for k in 0..=degree {
            coeffs[k * n + i] = base_poly[k];
        }
        coeffs[i] += 1e-4 * (i as f64);
    }

    let mut state = WarmState::new(degree, n)?;
    for step in 0..5 {
        if step > 0 {
            for i in 0..n {
                coeffs[i] += 1e-6;
            }
        }
        let (hits, result) = solve_batch_warm_f64(degree, n, &coeffs, &mut state, 8, 0.0)?;
        let (re0, im0) = result.root(0, 0);
        println!(
            "step {}: warm hits = {}/{} | sample root 0 = {:+.10} {:+.10}i",
            step, hits, n, re0, im0
        );
    }

    Ok(())
}
