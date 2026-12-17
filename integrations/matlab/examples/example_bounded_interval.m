% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% Bounded-interval nearest-root search and multi-threaded execution.

addpath(fileparts(fileparts(mfilename('fullpath'))));

N = 4096;
C = zeros(N, 5);
for i = 1:N
    if mod(i, 2) == 1
        r0 = 0.15 + 0.5 * (i - 1) / N;
        r1 = 0.85;
    else
        r0 = 1.5;
        r1 = 1.85;
    end
    C(i, :) = fliplr(poly([r0, r1, 2.0, 3.0]));
end

[fr1, hm1] = polypp.solve_batch_first_root(C, [], [], 1);
[fr4, hm4] = polypp.solve_batch_first_root(C, [], [], 4);
fprintf('Batch N=%d | interval [0, 1] hits = %d | 1-thread vs 4-thread bit-exact = %d\n', ...
        N, sum(hm4 ~= 0), isequal(hm1, hm4) && isequal(fr1, fr4));
