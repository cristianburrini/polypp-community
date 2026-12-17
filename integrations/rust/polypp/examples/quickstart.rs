// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

//! Quickstart example: query SDK capabilities and solve real and complex batches.

use polypp::{
    active_isa, capabilities, isa_name, solve_batch_complex_f64, solve_batch_f64, version,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ver = version();
    let caps = capabilities();
    let isa = active_isa();
    println!(
        "polypp {} | active backend: {} | stack fast-path max degree: {}",
        ver,
        isa_name(isa),
        caps.max_batch_degree
    );

    // Solve two degree-3 polynomials in ascending coefficient order:
    //   P0(x) = -6 + 11x - 6x^2 + x^3  -> roots 1, 2, 3
    //   P1(x) = -1 +  0x + 0x^2 + x^3  -> cube roots of unity
    // Flat contiguous layout: row k holds c_k for all N polynomials.
    let degree = 3;
    let n = 2;
    let coeffs_soa = vec![
        -6.0, -1.0, // c_0
        11.0, 0.0,  // c_1
        -6.0, 0.0,  // c_2
        1.0, 1.0,   // c_3
    ];

    let result = solve_batch_f64(degree, n, &coeffs_soa)?;
    for i in 0..n {
        println!("Real-coefficient polynomial {}:", i);
        for k in 0..degree {
            let (re, im) = result.root(i, k);
            println!("  root {}: {:+.12} {:+.12}i", k, re, im);
        }
    }

    // Solve a complex-coefficient quadratic: (z - (1 + 2i))(z - (-3 + i)) = 0
    let cr_soa = vec![-5.0, 2.0, 1.0];
    let ci_soa = vec![-5.0, -3.0, 0.0];
    let cresult = solve_batch_complex_f64(2, 1, &cr_soa, &ci_soa)?;
    println!("Complex-coefficient quadratic:");
    for k in 0..2 {
        let (re, im) = cresult.root(0, k);
        println!("  root {}: {:+.12} {:+.12}i", k, re, im);
    }

    Ok(())
}
