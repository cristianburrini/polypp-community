% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% Automated verification suite for the polypp MATLAB / GNU Octave MEX binding.

function run_tests()
    here = fileparts(mfilename('fullpath'));
    root_dir = fileparts(here);
    addpath(root_dir);

    fprintf('=== Running polypp MATLAB/Octave MEX tests ===\n');

    % 1. Version and capabilities
    v = polypp.version();
    assert(numel(v) == 3 && v(1) >= 2, 'Expected polypp v2+');
    caps = polypp.capabilities();
    assert(caps.max_batch_degree >= 16, 'Expected max_batch_degree >= 16');
    assert(~isempty(caps.active_isa_name), 'Expected non-empty active ISA name');
    assert(polypp.set_active_isa(0) == 0, 'Restoring automatic ISA should succeed');
    fprintf('[PASS] version & capabilities (%d.%d.%d, %s)\n', v(1), v(2), v(3), caps.active_isa_name);

    % 2. Single polynomial descending helper (matches MATLAB roots)
    r_single = sort(real(polypp.solve_poly([1, -6, 11, -6])));
    assert(max(abs(r_single - [1; 2; 3])) < 1e-12, 'solve_poly mismatch');
    fprintf('[PASS] solve_poly (descending)\n');

    % 3. General real & complex batches (double and single)
    C = [24, -50, 35, -10, 1;
         -4,   0, -3,   0, 1];
    R = polypp.solve_batch(C);
    assert(isequal(size(R), [2, 4]));
    r0 = sort(real(R(1, :)));
    assert(max(abs(r0 - [1, 2, 3, 4])) < 1e-12, 'double batch root mismatch');

    R_f32 = polypp.solve_batch(single(C));
    r0_f32 = sort(real(double(R_f32(1, :))));
    assert(max(abs(r0_f32 - [1, 2, 3, 4])) < 1e-4, 'single batch root mismatch');

    Cc = [-5 - 5i, 2 - 3i, 1 + 0i];
    Rc = polypp.solve_batch(Cc);
    [~, idx] = sort(real(Rc));
    Rc_sorted = Rc(idx);
    assert(abs(Rc_sorted(1) - (-3 + 1i)) < 1e-12 && abs(Rc_sorted(2) - (1 + 2i)) < 1e-12);

    Rc_f32 = polypp.solve_batch(single(Cc));
    assert(isequal(size(Rc_f32), [1, 2]));
    fprintf('[PASS] general real & complex batches (double & single)\n');

    % 4. Real-roots-only batch
    Cr = [-6, 11, -6, 1;
           0,  1,  0, 1];
    [rroots, nreal] = polypp.solve_batch_real(Cr);
    assert(nreal(1) == 3 && nreal(2) == 1);
    assert(max(abs(sort(rroots(1, 1:3)) - [1, 2, 3])) < 1e-12);
    assert(abs(rroots(2, 1)) < 1e-12);
    fprintf('[PASS] real-roots-only batch\n');

    % 5. Certified adaptive-precision on Wilkinson-15
    w15 = fliplr(poly(1:15));
    [Rw, radii, ~, status, escalated] = polypp.solve_batch_certified(w15, 1e-12, 0.0, 1);
    assert(escalated >= 1, 'Expected extended-precision escalation on Wilkinson-15');
    assert(all(status == 0), 'Expected all roots certified');
    assert(max(abs(sort(real(Rw)) - (1:15))) < 1e-10);
    assert(all(radii < 1e-10));
    fprintf('[PASS] certified Wilkinson-15 (escalated=%d)\n', escalated);

    % 6. Diagnosed batch with degenerates
    Cd = [ 2, -3, 1;
          -4,  2, 0;
           0,  0, 0;
          NaN, 1, 1];
    [~, diag, st] = polypp.solve_batch_diagnosed(Cd, struct('polish_level', 1));
    assert(st ~= 0);
    assert(diag.lane_status(1) == 0 && diag.effective_degree(1) == 2);
    assert(diag.lane_status(2) == 0 && diag.effective_degree(2) == 1);
    assert(diag.lane_status(3) == 4 && diag.effective_degree(3) == -1);
    assert(diag.lane_status(4) == 3 && diag.effective_degree(4) == -1);
    fprintf('[PASS] diagnosed batch & degenerate handling\n');

    % 7. Warm-start continuation
    N = 16;
    D = 8;
    base = fliplr(poly(cos(pi * (2*(1:D) - 1) / (2*D))));
    Cw = repmat(base, N, 1);
    Cw(:, 1) = Cw(:, 1) + 1e-5 * (0:N-1)';
    state = struct('re', zeros(N, D), 'im', zeros(N, D), 'valid', zeros(N, 1, 'uint8'));
    [~, state, hits0] = polypp.solve_batch_warm(Cw, state);
    assert(hits0 == 0, 'Cold step must report 0 warm hits');
    Cw(:, 1) = Cw(:, 1) + 1e-7;
    [~, state, hit_mask, hits1] = polypp.try_solve_batch_warm(Cw, state);
    assert(hits1 == N && all(hit_mask == 1), 'Perturbed step must hit all warm elements');
    fprintf('[PASS] warm-start continuation (%d/%d hits)\n', hits1, N);

    % 8. Bounded-interval, first-root, and multi-threaded bit-exact parity
    Np = 128;
    Cp = zeros(Np, 5);
    for i = 1:Np
        if mod(i, 2) == 1
            s = 1e-4 * (i - 1);
            Cp(i, :) = fliplr(poly([-0.5, 0.25 + s, 0.75 + s, 1.5]));
        else
            Cp(i, :) = fliplr(poly([2, 3, 4, 5]));
        end
    end
    [iv_roots, iv_cnt, iv_st] = polypp.solve_batch_interval(Cp);
    assert(iv_st == 0 && iv_cnt(1) == 2 && iv_cnt(2) == 0);
    assert(abs(iv_roots(1, 1) - 0.25) < 1e-12 && abs(iv_roots(1, 2) - 0.75) < 1e-12);

    R1 = polypp.solve_batch(Cp, 1);
    R4 = polypp.solve_batch(Cp, 4);
    assert(isequal(R1, R4), '1-thread and 4-thread batch results must be bit-exact');

    [fr1, hm1, st1] = polypp.solve_batch_first_root(Cp, [], [], 1);
    [fr4, hm4, st4] = polypp.solve_batch_first_root(Cp, [], [], 4);
    assert(st1 == 0 && st4 == 0);
    assert(isequal(hm1, hm4) && isequal(fr1, fr4), '1-thread and 4-thread first-root must be bit-exact');
    fprintf('[PASS] bounded-interval, first-root & 4-thread bit-exact parity\n');

    fprintf('=== All polypp MATLAB/Octave MEX tests passed ===\n');
end
