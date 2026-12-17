% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% SOLVE_BATCH_FIRST_ROOT Find the smallest real root inside [t_min, t_max] (default [0, 1]).
%
%   [first_root, hit_mask, status] = polypp.solve_batch_first_root(C, t_min, t_max, num_threads)

function [first_root, hit_mask, status] = solve_batch_first_root(C, t_min, t_max, num_threads)
    if nargin < 2
        t_min = [];
    end
    if nargin < 3
        t_max = [];
    end
    if nargin < 4
        num_threads = 1;
    end
    [first_root, hit_mask, status] = polypp_mex('solve_batch_first_root', C, t_min, t_max, num_threads);
end
