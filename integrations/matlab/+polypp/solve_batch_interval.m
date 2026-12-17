% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% SOLVE_BATCH_INTERVAL Find all real roots inside [t_min, t_max] (default [0, 1]).
%
%   [roots_mat, nreal, status] = polypp.solve_batch_interval(C, t_min, t_max)

function [roots_mat, nreal, status] = solve_batch_interval(C, t_min, t_max)
    if nargin < 2
        t_min = [];
    end
    if nargin < 3
        t_max = [];
    end
    [roots_mat, nreal, status] = polypp_mex('solve_batch_interval', C, t_min, t_max);
end
