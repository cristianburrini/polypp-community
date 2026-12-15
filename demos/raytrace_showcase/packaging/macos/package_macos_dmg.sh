#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors
#
# Builds, verifies, ad-hoc signs, and packages the polypp Real-Time Analytical
# Ray-Tracing Showcase into a self-contained macOS .app bundle + drag-to-Applications .dmg.
#
# Supports either single-arch (arm64) or Universal 2 (arm64 + x86_64) when both
# --sdk-arm64 and --sdk-x86_64 are supplied. Strictly builds against the public
# C11 Binary SDK (Zero-Source Guarantee).

set -euo pipefail

APP_NAME="polypp Raytrace Showcase"
EXEC_NAME="polypp_raytrace_showcase"
BUNDLE_ID="dev.polypp.raytrace-showcase"
VERSION="2.0.0"
MIN_MACOS="12.0"

SDK_ARM64=""
SDK_X86_64=""
YUKSEL_DIR=""
OUT_DIR=""
WORK_DIR=""

usage() {
    cat <<EOF
Usage: $0 --sdk-arm64 <prefix> [--sdk-x86_64 <prefix>] [--yuksel-dir <dir>] --out-dir <dir> [--version <ver>]
EOF
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sdk-arm64)  SDK_ARM64="$2"; shift 2 ;;
        --sdk-x86_64) SDK_X86_64="$2"; shift 2 ;;
        --yuksel-dir) YUKSEL_DIR="$2"; shift 2 ;;
        --out-dir)    OUT_DIR="$2"; shift 2 ;;
        --work-dir)   WORK_DIR="$2"; shift 2 ;;
        --version)    VERSION="$2"; shift 2 ;;
        -h|--help)    usage ;;
        *) echo "Unknown arg: $1" >&2; usage ;;
    esac
done

[[ -n "$SDK_ARM64" && -n "$OUT_DIR" ]] || usage

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SHOWCASE_SRC="$(cd "${SCRIPT_DIR}/../.." && pwd)"
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

if [[ -z "$WORK_DIR" ]]; then
    WORK_DIR="$(mktemp -d)"
    trap 'rm -rf "$WORK_DIR"' EXIT
else
    mkdir -p "$WORK_DIR"
fi

echo "=== [1/6] Building showcase slice(s) from ${SHOWCASE_SRC} ==="

build_slice() {
    local arch="$1"
    local sdk="$2"
    local bdir="${WORK_DIR}/build_${arch}"
    local cmake_args=(
        -S "${SHOWCASE_SRC}"
        -B "${bdir}"
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_OSX_ARCHITECTURES="${arch}"
        -DCMAKE_OSX_DEPLOYMENT_TARGET="${MIN_MACOS}"
        -DPOLYPP_SDK_PREFIX="${sdk}"
        -DSHOWCASE_ENABLE_GUI=ON
        -DSHOWCASE_ENABLE_CUDA=OFF
        -DBUILD_TESTING=OFF
    )
    if [[ -n "$YUKSEL_DIR" ]]; then
        cmake_args+=(-DYUKSEL_INCLUDE_DIR="${YUKSEL_DIR}")
    fi
    cmake "${cmake_args[@]}"
    cmake --build "${bdir}" --parallel
}

find_sdk_dylib() {
    local sdk="$1"
    local cand
    for cand in "${sdk}/lib/libpolypp.2.dylib" "${sdk}/lib/libpolypp.dylib"; do
        if [[ -e "$cand" ]]; then
            # Resolve symlink to real file
            python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$cand"
            return 0
        fi
    done
    echo "FAIL: libpolypp dylib not found under ${sdk}/lib" >&2
    exit 1
}

build_slice "arm64" "$SDK_ARM64"
ARM64_EXE="${WORK_DIR}/build_arm64/${EXEC_NAME}"
ARM64_DYLIB="$(find_sdk_dylib "$SDK_ARM64")"

ARCH_LABEL="arm64"
if [[ -n "$SDK_X86_64" ]]; then
    build_slice "x86_64" "$SDK_X86_64"
    X64_EXE="${WORK_DIR}/build_x86_64/${EXEC_NAME}"
    X64_DYLIB="$(find_sdk_dylib "$SDK_X86_64")"
    ARCH_LABEL="universal"
fi

echo "=== [2/6] Assembling ${APP_NAME}.app (${ARCH_LABEL}) ==="
APP_BUNDLE="${WORK_DIR}/${APP_NAME}.app"
rm -rf "${APP_BUNDLE}"
mkdir -p "${APP_BUNDLE}/Contents/MacOS" \
         "${APP_BUNDLE}/Contents/Frameworks" \
         "${APP_BUNDLE}/Contents/Resources"

FINAL_EXE="${APP_BUNDLE}/Contents/MacOS/${EXEC_NAME}"
FINAL_DYLIB="${APP_BUNDLE}/Contents/Frameworks/libpolypp.2.dylib"

if [[ "$ARCH_LABEL" == "universal" ]]; then
    lipo -create -output "${FINAL_EXE}" "${ARM64_EXE}" "${X64_EXE}"
    lipo -create -output "${FINAL_DYLIB}" "${ARM64_DYLIB}" "${X64_DYLIB}"
else
    cp -f "${ARM64_EXE}" "${FINAL_EXE}"
    cp -f "${ARM64_DYLIB}" "${FINAL_DYLIB}"
fi
chmod 755 "${FINAL_EXE}" "${FINAL_DYLIB}"

# Rewrite install names & rpaths so the .app is 100% relocatable on any Mac
install_name_tool -id "@rpath/libpolypp.2.dylib" "${FINAL_DYLIB}"

# Strip any build-time absolute rpaths and add strictly @executable_path/../Frameworks
while IFS= read -r old_rpath; do
    [[ -n "$old_rpath" ]] && install_name_tool -delete_rpath "$old_rpath" "${FINAL_EXE}" 2>/dev/null || true
done < <(otool -l "${FINAL_EXE}" | awk '/cmd LC_RPATH/{f=1} f && /path /{print $2; f=0}')
install_name_tool -add_rpath "@executable_path/../Frameworks" "${FINAL_EXE}"

# Ensure libpolypp reference uses @rpath/libpolypp.2.dylib
while IFS= read -r dep; do
    if [[ "$dep" == *libpolypp* && "$dep" != "@rpath/libpolypp.2.dylib" ]]; then
        install_name_tool -change "$dep" "@rpath/libpolypp.2.dylib" "${FINAL_EXE}"
    fi
done < <(otool -L "${FINAL_EXE}" | tail -n +2 | awk '{print $1}')

# Generate a clean native macOS AppIcon.icns (ray-traced glass sphere + glowing polynomial curve)
ICONSET="${WORK_DIR}/AppIcon.iconset"
mkdir -p "${ICONSET}"
python3 - "${WORK_DIR}/icon_1024.png" <<'PYEOF'
import math, struct, sys, zlib

W = H = 1024
buf = bytearray(W * H * 4)
cx, cy = W * 0.5, H * 0.5
rad = W * 0.43

for y in range(H):
    ny = (y - cy) / rad
    for x in range(W):
        nx = (x - cx) / rad
        # Squircle mask (macOS Big Sur+ icon silhouette)
        ax, ay = abs(nx), abs(ny)
        sq = (ax**4.5 + ay**4.5) ** (1.0 / 4.5)
        idx = (y * W + x) * 4
        if sq > 1.04:
            continue
        alpha = max(0.0, min(1.0, (1.04 - sq) * 35.0))
        # Deep midnight-blue gradient background
        r = 10.0 + 18.0 * (1.0 - (y / H))
        g = 18.0 + 30.0 * (1.0 - (y / H))
        b = 34.0 + 48.0 * (1.0 - (y / H))

        # Analytical glass torus / sphere highlight in center
        d = math.hypot(nx, ny)
        if d < 0.72:
            z = math.sqrt(max(0.0, 0.72*0.72 - d*d)) / 0.72
            lx, ly, lz = -0.45, -0.55, 0.70
            diff = max(0.0, (nx/0.72)*lx + (ny/0.72)*ly + z*lz)
            spec = max(0.0, (nx/0.72)*(-0.35) + (ny/0.72)*(-0.45) + z*0.82) ** 28
            rim = (1.0 - z) ** 2.6
            r = r * 0.25 + 22.0 + 55.0 * diff + 180.0 * rim * 0.35 + 255.0 * spec
            g = g * 0.25 + 145.0 * diff + 235.0 * rim * 0.65 + 255.0 * spec
            b = b * 0.25 + 215.0 * diff + 255.0 * rim * 0.85 + 255.0 * spec

        # Glowing golden quartic wave P(x) across the sphere
        px = nx * 1.45
        py = -(0.55 * px**4 - 0.85 * px**2 + 0.18 * px + 0.08) * 0.75
        dist_curve = abs(ny - py)
        if abs(nx) < 0.82:
            glow = math.exp(-(dist_curve * dist_curve) / 0.0028)
            core = math.exp(-(dist_curve * dist_curve) / 0.00035)
            r = min(255.0, r + 255.0 * (0.65 * glow + 0.55 * core))
            g = min(255.0, g + 195.0 * (0.60 * glow + 0.55 * core))
            b = min(255.0, b + 55.0  * (0.45 * glow + 0.80 * core))

        buf[idx]   = int(max(0, min(255, r)))
        buf[idx+1] = int(max(0, min(255, g)))
        buf[idx+2] = int(max(0, min(255, b)))
        buf[idx+3] = int(max(0, min(255, alpha * 255.0)))

def write_png_rgba(path, w, h, data):
    raw = bytearray()
    stride = w * 4
    for y in range(h):
        raw.append(0)
        raw.extend(data[y*stride:(y+1)*stride])
    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xffffffff)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", zlib.compress(bytes(raw), 6)))
        f.write(chunk(b"IEND", b""))

write_png_rgba(sys.argv[1], W, H, buf)
PYEOF

for sz in 16 32 128 256 512; do
    sips -z $sz $sz "${WORK_DIR}/icon_1024.png" --out "${ICONSET}/icon_${sz}x${sz}.png" >/dev/null
    sz2=$((sz * 2))
    sips -z $sz2 $sz2 "${WORK_DIR}/icon_1024.png" --out "${ICONSET}/icon_${sz}x${sz}@2x.png" >/dev/null
done
iconutil -c icns "${ICONSET}" -o "${APP_BUNDLE}/Contents/Resources/AppIcon.icns"

cat > "${APP_BUNDLE}/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>${APP_NAME}</string>
    <key>CFBundleExecutable</key>
    <string>${EXEC_NAME}</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>${BUNDLE_ID}</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>${APP_NAME}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION}</string>
    <key>CFBundleVersion</key>
    <string>${VERSION}</string>
    <key>LSMinimumSystemVersion</key>
    <string>${MIN_MACOS}</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key>
    <true/>
</dict>
</plist>
EOF

echo "=== [3/6] Ad-hoc code signing ${APP_NAME}.app ==="
codesign --force --sign - "${FINAL_DYLIB}"
codesign --force --deep --sign - "${APP_BUNDLE}"
codesign --verify --deep --strict --verbose=2 "${APP_BUNDLE}"

echo "=== [4/6] Auditing architectures, dynamic libraries & self-containment ==="
lipo -info "${FINAL_EXE}"
lipo -info "${FINAL_DYLIB}"
if [[ "$ARCH_LABEL" == "universal" ]]; then
    lipo -info "${FINAL_EXE}" | grep -q "arm64" && lipo -info "${FINAL_EXE}" | grep -q "x86_64"
    lipo -info "${FINAL_DYLIB}" | grep -q "arm64" && lipo -info "${FINAL_DYLIB}" | grep -q "x86_64"
fi

echo "--- otool -L (${EXEC_NAME}) ---"
otool -L "${FINAL_EXE}"
echo "--- otool -L (libpolypp.2.dylib) ---"
otool -L "${FINAL_DYLIB}"

if otool -L "${FINAL_EXE}" "${FINAL_DYLIB}" | grep '^[[:space:]]' | grep -E "libomp|/opt/homebrew|/usr/local|${WORK_DIR}"; then
    echo "FAIL: forbidden external or build-path dependency detected!" >&2
    exit 1
fi

echo "=== [5/6] Running automated headless accuracy & speed verification on packaged .app ==="
"${FINAL_EXE}" --headless --verify --width 640 --height 360

if [[ "$ARCH_LABEL" == "universal" ]] && arch -x86_64 /usr/bin/true 2>/dev/null; then
    echo "--- Rosetta 2 detected: verifying x86_64 slice inside Universal .app ---"
    arch -x86_64 "${FINAL_EXE}" --headless --verify --width 640 --height 360
else
    echo "--- Skipping x86_64 runtime check (Rosetta 2 not installed on build runner) ---"
fi

echo "=== [6/6] Creating compressed drag-to-Applications .dmg ==="
DMG_STAGE="${WORK_DIR}/dmg_stage"
rm -rf "${DMG_STAGE}"
mkdir -p "${DMG_STAGE}"
cp -R "${APP_BUNDLE}" "${DMG_STAGE}/"
ln -s /Applications "${DMG_STAGE}/Applications"

cat > "${DMG_STAGE}/First Run on macOS.txt" <<'EOF'
polypp Real-Time Analytical Ray-Tracing Showcase (macOS Universal: Apple Silicon + Intel)
========================================================================================

Install:
  Drag "polypp Raytrace Showcase.app" into the "Applications" folder shortcut.

First Run (macOS Gatekeeper for unsigned/ad-hoc community preview builds):
  Because this preview build is ad-hoc signed (no Apple Developer ID notarization yet),
  macOS may block the first launch with:
    "polypp Raytrace Showcase" cannot be opened because Apple cannot check it.

  To allow it once (choose either option):
    Option A (GUI):
      1. Try opening the app once (click "Done" / "Cancel" on the dialog).
      2. Open System Settings -> Privacy & Security -> scroll down -> click "Open Anyway".

    Option B (Terminal one-liner):
      xattr -cr "/Applications/polypp Raytrace Showcase.app"
      open "/Applications/polypp Raytrace Showcase.app"

Controls:
  - Drag anywhere on the viewport: smooth 60 Hz split-screen comparison wipe
  - Right-drag: orbit camera
  - Bottom panel or keys [1]-[5]: switch scenes (Glass Quartet, Grazing Rim,
    Deep-Space CAD, Sextic Star D=6, Taubin Heart D=6)
  - [L] / [R]: cycle Left / Right solver (polypp NEON/AVX2 FP32/FP64 vs Yuksel vs Ferrari)
  - [M]: toggle Precision Diff Microscope (Red=holes, Magenta=ghosts, Yellow=banding)
  - [S]: save PNG screenshot directly to ~/Desktop
  - [Q] / [Cmd+Q] / [Esc]: quit
EOF

DMG_NAME="polypp-Raytrace-Showcase-${VERSION}-macOS-${ARCH_LABEL}.dmg"
DMG_PATH="${OUT_DIR}/${DMG_NAME}"
rm -f "${DMG_PATH}"
hdiutil create \
    -volname "${APP_NAME}" \
    -srcfolder "${DMG_STAGE}" \
    -ov \
    -format UDZO \
    -imagekey zlib-level=9 \
    "${DMG_PATH}"

(cd "${OUT_DIR}" && shasum -a 256 "${DMG_NAME}" > "SHA256SUMS.txt")
echo "=== DONE ==="
ls -lh "${DMG_PATH}"
cat "${OUT_DIR}/SHA256SUMS.txt"
