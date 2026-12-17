% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% Quickstart example: query capabilities and solve real and complex batches.

addpath(fileparts(fileparts(mfilename('fullpath'))));

v = polypp.version();
caps = polypp.capabilities();
fprintf('polypp %d.%d.%d | active backend: %s | stack fast-path max degree: %d\n', ...
        v(1), v(2), v(3), caps.active_isa_name, caps.max_batch_degree);

% Ascending coefficient matrix (N x (D + 1)):
%   Row 1: -6 + 11x - 6x^2 + x^3  -> roots 1, 2, 3
%   Row 2: -1 +  0x + 0x^2 + x^3  -> cube roots of unity
C = [-6, 11, -6, 1;
     -1,  0,  0, 1];
R = polypp.solve_batch(C);
disp('Batch roots (N x D):');
disp(R);

% Single polynomial convenience (descending order, matching MATLAB roots):
r_single = polypp.solve_poly([1, -6, 11, -6]);
disp('Single polynomial roots:');
disp(r_single.');
