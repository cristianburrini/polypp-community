% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% TRY_SOLVE_BATCH_WARM Strict no-fallback warm-start continuation solver.
%
%   [R, state, hit_mask, hits] = polypp.try_solve_batch_warm(C, state, max_iters, tol)

function [R, state, hit_mask, hits] = try_solve_batch_warm(C, state, max_iters, tol)
    if nargin < 3
        max_iters = 8;
    end
    if nargin < 4
        tol = 0.0;
    end
    [R, hre, him, hval, hit_mask, hits] = polypp_mex('try_solve_batch_warm', C, state.re, state.im, state.valid, max_iters, tol);
    state.re = hre;
    state.im = him;
    state.valid = hval;
end
