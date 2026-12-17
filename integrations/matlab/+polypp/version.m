% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% VERSION Return semantic version [major, minor, patch] of the loaded polypp binary.

function v = version()
    v = polypp_mex('version');
end
