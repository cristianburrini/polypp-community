# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors

# Bounded-interval nearest-root search and multi-threaded strided execution.
# Run with `julia --threads=4 --project=integrations/julia ...` to exercise multiple threads.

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

N = 4096
C = zeros(Float64, N, 5)
for i in 1:N
    if isodd(i)
        r0 = 0.15 + 0.5 * (i - 1) / N
        r1 = 0.85
    else
        r0 = 1.5
        r1 = 1.85
    end
    C[i, :] = monic_from_roots([r0, r1, 2.0, 3.0])
end

fr1, hm1 = solve_batch_first_root(C; num_threads = 1)
frN, hmN = solve_batch_first_root(C; num_threads = Threads.nthreads())
println(
    "Batch N=$N | threads=$(Threads.nthreads()) | interval [0, 1] hits = $(count(!iszero, hmN)) | " *
    "bit-exact = $(hm1 == hmN && fr1 == frN)",
)
