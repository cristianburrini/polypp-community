# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors

# Quickstart example: query SDK capabilities and solve real and complex batches.

using Polypp

v = version()
caps = capabilities()
println(
    "polypp $(v[1]).$(v[2]).$(v[3]) | active backend: $(caps.active_isa_name) | " *
    "stack fast-path max degree: $(caps.max_batch_degree)",
)

# Ascending coefficient matrix (N x (D + 1)):
#   Row 1: -6 + 11x - 6x^2 + x^3  -> roots 1, 2, 3
#   Row 2: -1 +  0x + 0x^2 + x^3  -> cube roots of unity
C = [-6.0 11.0 -6.0 1.0;
     -1.0  0.0  0.0 1.0]
R = solve_batch(C)
for i in 1:size(R, 1)
    println("Polynomial $i roots: ", R[i, :])
end

# Complex-coefficient quadratic: (z - (1 + 2i))(z - (-3 + i)) = 0
Cc = ComplexF64[-5.0 - 5.0im  2.0 - 3.0im  1.0 + 0.0im]
println("Complex quadratic roots: ", solve_batch(Cc)[1, :])
