% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% SOLVE_BATCH_REAL Compute only the real roots of N real-coefficient polynomials.
%
%   [roots_mat, nreal] = polypp.solve_batch_real(C)

function [roots_mat, nreal] = solve_batch_real(C)
    [roots_mat, nreal] = polypp_mex('solve_batch_real', C);
end
