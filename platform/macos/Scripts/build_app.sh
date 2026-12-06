#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MACOS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${MACOS_DIR}/../.." && pwd)"

INSTALL=0
if [[ "${1:-}" == "--install" ]]; then
    INSTALL=1
fi

DIST_DIR="${MACOS_DIR}/dist"
APP_BUNDLE="${DIST_DIR}/tiger-mixed-ime.app"
CONTENTS_DIR="${APP_BUNDLE}/Contents"
MACOS_BIN_DIR="${CONTENTS_DIR}/MacOS"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"

echo "==> [1/5] Building Rust static library (tiger-ffi) and CLI (tiger-cli)..."
cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" -p tiger-ffi -p tiger-cli --release

echo "==> [2/5] Building InputMethodKit executable (tiger-mixed-ime)..."
mkdir -p "${DIST_DIR}"
BUILT_BIN=""

if swift build --package-path "${MACOS_DIR}" -c release 2>/dev/null; then
    SWIFT_BIN="${MACOS_DIR}/.build/release/tiger-mixed-ime"
    if [[ ! -f "${SWIFT_BIN}" ]]; then
        SWIFT_BIN="$(swift build --package-path "${MACOS_DIR}" -c release --show-bin-path)/tiger-mixed-ime"
    fi
    BUILT_BIN="${SWIFT_BIN}"
    echo "    Built via Swift 6 toolchain."
else
    echo "    Swift toolchain unavailable on host; falling back to native Objective-C (clang) shell..."
    OBJC_BIN="${DIST_DIR}/tiger-mixed-ime-objc"
    clang -fobjc-arc -O2 \
        -I "${REPO_ROOT}/crates/tiger-ffi/include" \
        "${MACOS_DIR}/Sources/ObjC/TigerIME.m" \
        "${REPO_ROOT}/target/release/libtiger_ffi.a" \
        -lsqlite3 \
        -framework Cocoa \
        -framework InputMethodKit \
        -framework Carbon \
        -o "${OBJC_BIN}"
    BUILT_BIN="${OBJC_BIN}"
    echo "    Built via Objective-C (clang) fallback."
fi

echo "==> [3/5] Assembling ${APP_BUNDLE}..."
rm -rf "${APP_BUNDLE}"
mkdir -p "${MACOS_BIN_DIR}" "${RESOURCES_DIR}/data"

cp "${BUILT_BIN}" "${MACOS_BIN_DIR}/tiger-mixed-ime"
chmod +x "${MACOS_BIN_DIR}/tiger-mixed-ime"
rm -f "${DIST_DIR}/tiger-mixed-ime-objc"
cp "${MACOS_DIR}/Resources/Info.plist" "${CONTENTS_DIR}/Info.plist"

if [[ -d "${REPO_ROOT}/data" ]]; then
    rsync -a \
        --exclude='user_habits.db*' \
        --exclude='config.json' \
        --exclude='*.bin' \
        --exclude='*.tgrnn' \
        --exclude='.tiger-*' \
        "${REPO_ROOT}/data/" "${RESOURCES_DIR}/data/"
    echo "==> [4/5] Pre-compiling zero-copy core.tigerdict into bundle..."
    "${REPO_ROOT}/target/release/tiger-cli" dict-compile \
        --data-dir "${RESOURCES_DIR}/data" \
        --out "${RESOURCES_DIR}/data/core.tigerdict"
else
    echo "Warning: ${REPO_ROOT}/data not found; bundle will rely on TIGER_DATA_DIR." >&2
fi

echo "==> [5/5] Ad-hoc codesigning ${APP_BUNDLE}..."
codesign --force --deep --sign - "${APP_BUNDLE}"

if [[ "${INSTALL}" -eq 1 ]]; then
    TARGET_DIR="${HOME}/Library/Input Methods"
    TARGET_APP="${TARGET_DIR}/tiger-mixed-ime.app"
    echo "==> Installing to ${TARGET_APP}..."
    mkdir -p "${TARGET_DIR}"
    killall tiger-mixed-ime 2>/dev/null || true
    rm -rf "${TARGET_APP}"
    cp -R "${APP_BUNDLE}" "${TARGET_APP}"

    # Register input source with macOS Text Input Services (Carbon TIS)
    REGISTER_BIN="/tmp/tiger_register_ime_$$"
    clang -x objective-c -fobjc-arc -framework Foundation -framework Carbon -o "${REGISTER_BIN}" - <<'OBJC_EOF'
#import <Foundation/Foundation.h>
#import <Carbon/Carbon.h>
int main(int argc, const char *argv[]) {
    if (argc < 2) return 1;
    @autoreleasepool {
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        OSStatus status = TISRegisterInputSource((__bridge CFURLRef)url);
        if (status != noErr) {
            fprintf(stderr, "TISRegisterInputSource returned %d\n", (int)status);
            return 1;
        }
        printf("Registered input source: %s\n", argv[1]);
    }
    return 0;
}
OBJC_EOF
    "${REGISTER_BIN}" "${TARGET_APP}"
    rm -f "${REGISTER_BIN}"
    echo "==> Installed and registered ${TARGET_APP}!"
else
    cat <<EOF

Build succeeded: ${APP_BUNDLE}

Install into macOS Input Methods:
  ${SCRIPT_DIR}/build_app.sh --install
EOF
fi
