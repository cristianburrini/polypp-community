% SPDX-License-Identifier: MIT
% Copyright (c) 2026 polypp contributors
%
% BUILD_POLYPP_MEX Compile the polypp C11 MEX gateway for MATLAB or GNU Octave.
%
% Usage:
%   build_polypp_mex()                  % Uses POLYPP_SDK_DIR environment variable
%   build_polypp_mex('/path/to/sdk')    % Explicit path to unpacked C11 SDK

function build_polypp_mex(sdk_dir)
    if nargin < 1 || isempty(sdk_dir)
        sdk_dir = getenv('POLYPP_SDK_DIR');
    end
    if isempty(sdk_dir)
        error('polypp:missingSdk', ...
              'Pass sdk_dir or set the POLYPP_SDK_DIR environment variable.');
    end

    here = fileparts(mfilename('fullpath'));
    src_file = fullfile(here, 'src', 'polypp_mex.c');
    inc_dir = fullfile(sdk_dir, 'include');

    lib_dir = fullfile(sdk_dir, 'lib');
    if ~exist(lib_dir, 'dir')
        lib_dir = fullfile(sdk_dir, 'lib64');
    elseif isunix() && ~ismac() && ~exist(fullfile(lib_dir, 'libpolypp.so'), 'file') ...
            && exist(fullfile(sdk_dir, 'lib64', 'libpolypp.so'), 'file')
        lib_dir = fullfile(sdk_dir, 'lib64');
    end

    if ~exist(fullfile(inc_dir, 'polypp', 'polypp_capi.h'), 'file')
        error('polypp:missingHeader', ...
              'Could not locate polypp/polypp_capi.h under %s', inc_dir);
    end

    is_octave = exist('OCTAVE_VERSION', 'builtin') ~= 0;
    inc_flag = ['-I' inc_dir];
    lib_flag = ['-L' lib_dir];

    fprintf('Building polypp_mex against SDK: %s\n', sdk_dir);
    if is_octave
        rpath_flag = ['-Wl,-rpath,' lib_dir];
        args = {'--mex', '-O2', inc_flag, lib_flag, '-lpolypp', '-lpthread', ...
                rpath_flag, '-o', fullfile(here, 'polypp_mex.mex'), src_file};
        mkoctfile(args{:});
    else
        mex_args = {'-O', '-R2018a', inc_flag, lib_flag, '-lpolypp', ...
                    '-outdir', here};
        if isunix() && ~ismac()
            mex_args{end+1} = '-lpthread';
            mex_args{end+1} = ['LDFLAGS=$LDFLAGS -Wl,-rpath,' lib_dir];
        elseif ismac()
            mex_args{end+1} = '-lpthread';
            mex_args{end+1} = ['LDFLAGS=$LDFLAGS -Wl,-rpath,' lib_dir];
        end
        mex_args{end+1} = src_file;
        mex(mex_args{:});
    end
    fprintf('Built polypp_mex successfully in %s\n', here);
end
