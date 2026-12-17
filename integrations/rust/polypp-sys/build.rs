// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors

use std::env;
use std::path::{Path, PathBuf};

fn has_polypp_lib(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let candidates = [
        "libpolypp.so",
        "libpolypp.dylib",
        "polypp.lib",
        "libpolypp.dll.a",
        "polypp.dll",
    ];
    candidates.iter().any(|name| dir.join(name).is_file())
}

fn collect_candidate_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();

    if let Ok(lib_dir) = env::var("POLYPP_LIB_DIR") {
        if !lib_dir.is_empty() {
            dirs.push(PathBuf::from(lib_dir));
        }
    }

    if let Ok(sdk_dir) = env::var("POLYPP_SDK_DIR") {
        if !sdk_dir.is_empty() {
            let root = PathBuf::from(sdk_dir);
            dirs.push(root.join("lib"));
            dirs.push(root.join("lib64"));
            dirs.push(root.join("bin"));
            dirs.push(root);
        }
    }

    if let Ok(prefix_path) = env::var("CMAKE_PREFIX_PATH") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        for entry in prefix_path.split(sep).filter(|s| !s.is_empty()) {
            let root = PathBuf::from(entry);
            dirs.push(root.join("lib"));
            dirs.push(root.join("lib64"));
            dirs.push(root.join("bin"));
        }
    }

    for standard in ["/usr/local", "/usr", "/opt/homebrew"] {
        let root = PathBuf::from(standard);
        dirs.push(root.join("lib"));
        dirs.push(root.join("lib64"));
    }

    dirs
}

fn main() {
    println!("cargo:rerun-if-env-changed=POLYPP_SDK_DIR");
    println!("cargo:rerun-if-env-changed=POLYPP_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CMAKE_PREFIX_PATH");

    let mut found_dirs = Vec::new();
    for dir in collect_candidate_dirs() {
        if has_polypp_lib(&dir) && !found_dirs.contains(&dir) {
            println!("cargo:rustc-link-search=native={}", dir.display());
            found_dirs.push(dir);
        }
    }

    if found_dirs.is_empty() {
        println!(
            "cargo:warning=Could not locate libpolypp in POLYPP_SDK_DIR, POLYPP_LIB_DIR, \
             CMAKE_PREFIX_PATH, or standard system paths. Set POLYPP_SDK_DIR to the unpacked \
             polypp C11 Binary SDK root."
        );
    }

    println!("cargo:rustc-link-lib=dylib=polypp");
}
