% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% SOLVE_BATCH Compute all D complex roots for N polynomials in ascending order.
%
%   R = polypp.solve_batch(C)
%   R = polypp.solve_batch(C, num_threads)
%
% Input C has size N x (D + 1) (double or single, real or complex).
% Output R has size N x D.

function R = solve_batch(C, num_threads)
    if nargin < 2
        num_threads = 1;
    end
    R = polypp_mex('solve_batch', C, num_threads);
end
