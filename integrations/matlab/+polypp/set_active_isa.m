% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% SET_ACTIVE_ISA Override the active runtime CPU backend (0 restores automatic selection).

function rc = set_active_isa(isa_id)
    rc = polypp_mex('set_active_isa', isa_id);
end
