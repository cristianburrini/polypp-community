% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% SOLVE_BATCH_DIAGNOSED Diagnosed batch solver with formal error reporting and
% per-root condition numbers, backward errors, and inclusion radii.
%
%   [R, diag, status] = polypp.solve_batch_diagnosed(C, opts)

function [R, diag, status] = solve_batch_diagnosed(C, opts)
    if nargin < 2
        opts = struct();
    end
    [R, diag, status] = polypp_mex('solve_batch_diagnosed', C, opts);
end
