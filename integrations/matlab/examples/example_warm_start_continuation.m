% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% Warm-start continuation across smoothly perturbed degree-10 polynomials.

addpath(fileparts(fileparts(mfilename('fullpath'))));

N = 64;
D = 10;
base = fliplr(poly(cos(pi * (2*(1:D) - 1) / (2*D))));
C = repmat(base, N, 1);
C(:, 1) = C(:, 1) + 1e-4 * (0:N-1)';

state = struct('re', zeros(N, D), 'im', zeros(N, D), 'valid', zeros(N, 1, 'uint8'));
for step = 0:4
    if step > 0
        C(:, 1) = C(:, 1) + 1e-6;
    end
    [R, state, hits] = polypp.solve_batch_warm(C, state);
    fprintf('step %d: warm hits = %d/%d | sample root = %+.10f %+.10fi\n', ...
            step, hits, N, real(R(1, 1)), imag(R(1, 1)));
end
