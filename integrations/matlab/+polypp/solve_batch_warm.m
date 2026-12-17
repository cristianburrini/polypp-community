% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% SOLVE_BATCH_WARM Auto-fallback warm-start continuation solver.
%
%   [R, state, hits] = polypp.solve_batch_warm(C, state, max_iters, tol)
%
% Initialize state for a batch of size N and degree D with:
%   state = struct('re', zeros(N, D), 'im', zeros(N, D), 'valid', zeros(N, 1, 'uint8'));

function [R, state, hits] = solve_batch_warm(C, state, max_iters, tol)
    if nargin < 3
        max_iters = 8;
    end
    if nargin < 4
        tol = 0.0;
    end
    [R, hre, him, hval, hits] = polypp_mex('solve_batch_warm', C, state.re, state.im, state.valid, max_iters, tol);
    state.re = hre;
    state.im = him;
    state.valid = hval;
end
