% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% SOLVE_POLY Find all roots of a single polynomial vector.
%
%   r = polypp.solve_poly(p)             % Descending order (matches MATLAB roots)
%   r = polypp.solve_poly(p, 'ascending')

function r = solve_poly(p, order)
    if nargin < 2 || isempty(order)
        order = 'descending';
    end
    row = reshape(p, 1, []);
    if strcmpi(order, 'descending')
        row = fliplr(row);
    elseif ~strcmpi(order, 'ascending')
        error('polypp:invalidOrder', 'order must be ''descending'' or ''ascending''.');
    end
    R = polypp_mex('solve_batch', row, 1);
    r = R(:);
end
