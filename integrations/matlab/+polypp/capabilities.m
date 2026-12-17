% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% CAPABILITIES Return struct describing runtime CPU capabilities and active backend.

function caps = capabilities()
    caps = polypp_mex('capabilities');
end
