% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% Certified adaptive-precision and diagnosed batch solving on Wilkinson-15
% and degenerate polynomials.

addpath(fileparts(fileparts(mfilename('fullpath'))));

% Wilkinson degree-15 polynomial in ascending order
w15 = fliplr(poly(1:15));
[Rw, radii, ~, status, escalated] = polypp.solve_batch_certified(w15, 1e-12, 0.0, 1);
fprintf('Wilkinson-15: escalated=%d, all_certified=%d, max_radius=%.3e\n', ...
        escalated, all(status == 0), max(radii));

% Diagnosed batch: well-conditioned, leading-zero deflation, all-zero
Cd = [ 2, -3, 1;
      -4,  2, 0;
       0,  0, 0];
[~, diag, ~] = polypp.solve_batch_diagnosed(Cd, struct('polish_level', 1));
fprintf('Batch status: %s\n', diag.status_string);
for i = 1:size(Cd, 1)
    fprintf('  element %d: lane_status=%d, effective_degree=%d\n', ...
            i, diag.lane_status(i), diag.effective_degree(i));
end
