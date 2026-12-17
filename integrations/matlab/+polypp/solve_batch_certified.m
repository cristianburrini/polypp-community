% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% SOLVE_BATCH_CERTIFIED Certified adaptive-precision batch solver.
%
%   [R, radii, cluster_ids, status, escalated] = ...
%       polypp.solve_batch_certified(C, rel_tol, abs_tol, allow_extended)

function [R, radii, cluster_ids, status, escalated] = solve_batch_certified(C, rel_tol, abs_tol, allow_extended)
    if nargin < 2 || isempty(rel_tol)
        rel_tol = 1e-12;
    end
    if nargin < 3 || isempty(abs_tol)
        abs_tol = 0.0;
    end
    if nargin < 4 || isempty(allow_extended)
        allow_extended = 1;
    end
    [R, radii, cluster_ids, status, escalated] = polypp_mex('solve_batch_certified', C, rel_tol, abs_tol, allow_extended);
end
