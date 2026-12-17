# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors

using Test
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

@testset "Polypp.jl" begin
    @testset "Version and capabilities" begin
        maj, min, pat = version()
        @test maj >= 2
        caps = capabilities()
        @test caps.max_batch_degree >= 16
        @test !isempty(caps.active_isa_name)
        @test caps.compiled_isas != 0
        @test caps.detected_isas != 0
        @test set_active_isa!(ISA_AUTO) == 0
    end

    @testset "Single polynomial and general batches" begin
        r_single = sort(real.(solve_poly([1.0, -6.0, 11.0, -6.0])))
        @test maximum(abs.(r_single .- [1.0, 2.0, 3.0])) < 1e-12

        C = [24.0 -50.0 35.0 -10.0 1.0;
             -4.0   0.0 -3.0   0.0 1.0]
        R = solve_batch(C)
        @test size(R) == (2, 4)
        @test maximum(abs.(sort(real.(R[1, :])) .- [1.0, 2.0, 3.0, 4.0])) < 1e-12

        R32 = solve_batch(Float32.(C))
        @test maximum(abs.(sort(real.(Float64.(R32[1, :]))) .- [1.0, 2.0, 3.0, 4.0])) < 1e-4

        Cc = ComplexF64[-5.0 - 5.0im  2.0 - 3.0im  1.0 + 0.0im]
        Rc = solve_batch(Cc)
        perm = sortperm(real.(Rc[1, :]))
        @test abs(Rc[1, perm[1]] - (-3.0 + 1.0im)) < 1e-12
        @test abs(Rc[1, perm[2]] - (1.0 + 2.0im)) < 1e-12

        Rc32 = solve_batch(ComplexF32.(Cc))
        @test size(Rc32) == (1, 2)
    end

    @testset "Real-roots-only and empty batch" begin
        Cr = [-6.0 11.0 -6.0 1.0;
               0.0  1.0  0.0 1.0]
        roots, counts = solve_batch_real(Cr)
        @test counts == Int32[3, 1]
        @test maximum(abs.(sort(roots[1, 1:3]) .- [1.0, 2.0, 3.0])) < 1e-12
        @test abs(roots[2, 1]) < 1e-12

        roots32, counts32 = solve_batch_real(Float32.(Cr))
        @test counts32 == Int32[3, 1]

        empty_C = zeros(Float64, 0, 5)
        @test size(solve_batch(empty_C)) == (0, 4)
    end

    @testset "Certified Wilkinson-15 and diagnosed degenerates" begin
        w15 = reshape(monic_from_roots(collect(1.0:15.0)), 1, :)
        cert = solve_batch_certified(w15; rel_tol = 1e-12, abs_tol = 0.0, allow_extended = 1)
        @test cert.escalated_count >= 1
        @test all(cert.statuses .== ROOT_CERTIFIED)
        @test maximum(abs.(sort(real.(cert.roots[1, :])) .- collect(1.0:15.0))) < 1e-10

        Cd = [2.0 -3.0 1.0;
             -4.0  2.0 0.0;
              0.0  0.0 0.0;
              NaN  1.0 1.0]
        diag = solve_batch_diagnosed(Cd; options = SolveOptions(polish_level = POLISH_STANDARD))
        @test diag.status != STATUS_OK
        @test diag.lane_status[1] == STATUS_OK && diag.effective_degree[1] == 2
        @test diag.lane_status[2] == STATUS_OK && diag.effective_degree[2] == 1
        @test diag.lane_status[3] == STATUS_ERR_ZERO_POLY && diag.effective_degree[3] == -1
        @test diag.lane_status[4] == STATUS_ERR_NON_FINITE && diag.effective_degree[4] == -1

        Cc = ComplexF64[-5.0 - 5.0im  2.0 - 3.0im  1.0 + 0.0im]
        cdiag = solve_batch_diagnosed(Cc)
        @test cdiag.status == STATUS_OK
        @test all(cdiag.berr .< 1e-12)
    end

    @testset "Warm-start continuation" begin
        N = 16
        D = 8
        base = monic_from_roots([cos(pi * (2k - 1) / (2D)) for k in 1:D])
        Cw = repeat(reshape(base, 1, :), N, 1)
        for i in 1:N
            Cw[i, 1] += 1e-5 * (i - 1)
        end
        state = WarmState(N, D)
        _, hits0 = solve_batch_warm!(Cw, state)
        @test hits0 == 0

        Cw[:, 1] .+= 1e-7
        _, hit_mask, hits1 = try_solve_batch_warm!(Cw, state)
        @test hits1 == N
        @test all(hit_mask .== 1)
    end

    @testset "Bounded interval, first root, and multi-threaded bit-exact parity" begin
        N = 128
        Cp = zeros(Float64, N, 5)
        for i in 1:N
            if isodd(i)
                s = 1e-4 * (i - 1)
                Cp[i, :] = monic_from_roots([-0.5, 0.25 + s, 0.75 + s, 1.5])
            else
                Cp[i, :] = monic_from_roots([2.0, 3.0, 4.0, 5.0])
            end
        end
        iv_roots, iv_cnt = solve_batch_interval(Cp)
        @test iv_cnt[1] == 2 && iv_cnt[2] == 0
        @test abs(iv_roots[1, 1] - 0.25) < 1e-12 && abs(iv_roots[1, 2] - 0.75) < 1e-12

        iv32, cnt32 = solve_batch_interval(Float32.(Cp))
        @test cnt32[1] == 2
        fr32, hm32 = solve_batch_first_root(Float32.(Cp))
        @test hm32[1] == 1 && hm32[2] == 0

        R1 = solve_batch(Cp; num_threads = 1)
        R4 = solve_batch(Cp; num_threads = 4)
        @test R1 == R4

        fr1, hm1 = solve_batch_first_root(Cp; num_threads = 1)
        fr4, hm4 = solve_batch_first_root(Cp; num_threads = 4)
        @test hm1 == hm4 && fr1 == fr4
    end
end
