# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors

# Warm-start continuation across smoothly perturbed degree-10 polynomials.

using Polypp

function monic_from_roots(roots::AbstractVector{Float64})::Vector{Float64}
    c = [1.0]
    for r in roots
        nxt = zeros(Float64, length(c) + 1)
        for k in eachindex(c)
            nxt[k] -= c[k] * r
            nxt[k + 1] += c[k]
        end
        c = nxt
    end
    return c
end

N = 64
D = 10
base = monic_from_roots([cos(pi * (2k - 1) / (2D)) for k in 1:D])
C = repeat(reshape(base, 1, :), N, 1)
for i in 1:N
    C[i, 1] += 1e-4 * (i - 1)
end

state = WarmState(N, D)
for step in 0:4
    if step > 0
        C[:, 1] .+= 1e-6
    end
    R, hits = solve_batch_warm!(C, state)
    println("step $step: warm hits = $hits/$N | sample root = $(R[1, 1])")
end
