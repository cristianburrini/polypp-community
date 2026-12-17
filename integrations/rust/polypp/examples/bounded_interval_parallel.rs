// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

//! Bounded-interval nearest-root search and multi-threaded strided execution.

use polypp::{solve_batch_first_root_f64, solve_batch_first_root_f64_parallel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let degree = 4;
    let n = 4096;
    let mut coeffs = vec![0.0f64; (degree + 1) * n];
    for i in 0..n {
        // Quartic (t - r0)(t - r1)(t - 2)(t - 3) with r0 inside [0, 1] for even elements.
        let (r0, r1) = if i % 2 == 0 {
            (0.15 + 0.5 * (i as f64) / (n as f64), 0.85)
        } else {
            (1.5, 1.85)
        };
        let roots = [r0, r1, 2.0, 3.0];
        let mut poly = [1.0, 0.0, 0.0, 0.0, 0.0];
        let mut deg_cur = 0;
        for &r in &roots {
            for k in (0..=deg_cur).rev() {
                poly[k + 1] += poly[k];
                poly[k] *= -r;
            }
            deg_cur += 1;
        }
        for k in 0..=degree {
            coeffs[k * n + i] = poly[k];
        }
    }

    let single = solve_batch_first_root_f64(degree, n, &coeffs, None, None, None)?;
    let multi = solve_batch_first_root_f64_parallel(degree, n, &coeffs, None, None, 4)?;
    let hits: usize = multi.hit_mask.iter().map(|&m| m as usize).sum();
    let bit_exact = single.hit_mask == multi.hit_mask && single.first_root == multi.first_root;

    println!(
        "Batch N={} | interval [0, 1] hits = {} | 1-thread vs 4-thread bit-exact = {}",
        n, hits, bit_exact
    );
    Ok(())
}
