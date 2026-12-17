# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors

# Certified adaptive-precision and diagnosed solving on Wilkinson-15 and degenerates.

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

w15 = reshape(monic_from_roots(collect(1.0:15.0)), 1, :)
cert = solve_batch_certified(w15; rel_tol = 1e-12, abs_tol = 0.0, allow_extended = 1)
println(
    "Wilkinson-15: escalated=$(cert.escalated_count), " *
    "all_certified=$(all(cert.statuses .== ROOT_CERTIFIED)), " *
    "max_radius=$(maximum(cert.radii))",
)

Cd = [2.0 -3.0 1.0;
     -4.0  2.0 0.0;
      0.0  0.0 0.0]
diag = solve_batch_diagnosed(Cd; options = SolveOptions(polish_level = POLISH_STANDARD))
println("Batch status: $(diag.status_name)")
for i in 1:size(Cd, 1)
    println("  element $i: lane_status=$(diag.lane_status[i]), effective_degree=$(diag.effective_degree[i])")
end
