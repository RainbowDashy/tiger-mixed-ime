#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MACOS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${MACOS_DIR}/../.." && pwd)"

INSTALL=0
if [[ "${1:-}" == "--install" ]]; then
    INSTALL=1
fi

export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"

DIST_DIR="${MACOS_DIR}/dist"
APP_BUNDLE="${DIST_DIR}/tiger-mixed-ime.app"
CONTENTS_DIR="${APP_BUNDLE}/Contents"
MACOS_BIN_DIR="${CONTENTS_DIR}/MacOS"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"

echo "==> [1/5] Building Rust static library (tiger-ffi) and CLI (tiger-cli)..."
cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" -p tiger-ffi -p tiger-cli --release

echo "==> [2/5] Building InputMethodKit executable (tiger-mixed-ime)..."
mkdir -p "${DIST_DIR}"
swift build --package-path "${MACOS_DIR}" -c release
BUILT_BIN="$(swift build --package-path "${MACOS_DIR}" -c release --show-bin-path)/tiger-mixed-ime"

echo "==> [3/5] Assembling ${APP_BUNDLE}..."
rm -rf "${APP_BUNDLE}"
mkdir -p "${MACOS_BIN_DIR}" "${RESOURCES_DIR}/data"

cp "${BUILT_BIN}" "${MACOS_BIN_DIR}/tiger-mixed-ime"
chmod +x "${MACOS_BIN_DIR}/tiger-mixed-ime"
cp "${MACOS_DIR}/Resources/Info.plist" "${CONTENTS_DIR}/Info.plist"

if [[ -n "${APP_VERSION:-}" ]]; then
    /usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString ${APP_VERSION}" "${CONTENTS_DIR}/Info.plist"
fi
if [[ -n "${APP_BUILD_NUMBER:-}" ]]; then
    /usr/libexec/PlistBuddy -c "Set :CFBundleVersion ${APP_BUILD_NUMBER}" "${CONTENTS_DIR}/Info.plist"
fi

if [[ -d "${REPO_ROOT}/data" ]]; then
    RSYNC_EXCLUDES=(
        --exclude='user_habits.db*'
        --exclude='config.json'
        --exclude='.tiger-*'
        --exclude='*.bin'
        --exclude='*.tgrnn'
    )
    rsync -a "${RSYNC_EXCLUDES[@]}" "${REPO_ROOT}/data/" "${RESOURCES_DIR}/data/"

    if [[ "${TIGER_MACOS_INCLUDE_MODELS:-0}" == "1" ]]; then
        TIGER_MACOS_MODEL_TIER="${TIGER_MACOS_MODEL_TIER:-10l}"
        TIGER_MACOS_MODEL_DIR="${TIGER_MACOS_MODEL_DIR:-${REPO_ROOT}/data}"
        copy_first_model() {
            local kind="$1"
            shift
            local fname
            for fname in "$@"; do
                if [[ -s "${TIGER_MACOS_MODEL_DIR}/${fname}" ]]; then
                    cp "${TIGER_MACOS_MODEL_DIR}/${fname}" "${RESOURCES_DIR}/data/${fname}"
                    echo "==> Bundled ${kind} model (${TIGER_MACOS_MODEL_TIER}): ${fname}"
                    return 0
                fi
            done
            echo "Warning: No ${kind} model found in ${TIGER_MACOS_MODEL_DIR}; skipping." >&2
            return 0
        }
        if [[ "${TIGER_MACOS_MODEL_TIER}" == "20l" ]]; then
            copy_first_model fivegram \
                "tiger-fivegram-tgrlm06-max.bin" \
                "tiger-fivegram-trie98m.bin" \
                "tiger-fivegram-trie48m.bin" \
                "tiger-fivegram-trie135m.bin" \
                "tiger-fivegram-tgrlm06-25m.bin" \
                "tiger-fivegram-tgrlm06-21m.bin" \
                "tiger-fivegram-trie25m.bin" \
                "tiger-fivegram-trie35m.bin" \
                "sentence-fivegram-mobile.bin"
            copy_first_model neural \
                "tiger-qwen3-tgrnn03-20l.tgrnn" \
                "tiger-qwen3-16l-768.tgrnn" \
                "tiger-qwen3-0.6b-16l.tgrnn" \
                "tiger-qwen3-0.6b-28l.tgrnn" \
                "tiger-qwen3-tgrnn03-12l.tgrnn" \
                "tiger-qwen3-tgrnn03-10l.tgrnn" \
                "tiger-qwen-bpe-8l-v3.tgrnn" \
                "tiger-qwen-bpe-10l.tgrnn" \
                "tiger-qwen-bpe-8l.tgrnn" \
                "tiger-micro-6l.tgrnn" \
                "tiger-micro-4l.tgrnn"
        else
            copy_first_model fivegram \
                "tiger-fivegram-tgrlm06-max.bin" \
                "tiger-fivegram-tgrlm06-25m.bin" \
                "tiger-fivegram-tgrlm06-21m.bin" \
                "tiger-fivegram-trie25m.bin" \
                "tiger-fivegram-trie48m.bin" \
                "tiger-fivegram-trie35m.bin" \
                "tiger-fivegram-trie98m.bin" \
                "tiger-fivegram-trie135m.bin" \
                "sentence-fivegram-mobile.bin"
            copy_first_model neural \
                "tiger-qwen3-tgrnn03-10l.tgrnn" \
                "tiger-qwen3-tgrnn03-12l.tgrnn" \
                "tiger-qwen3-tgrnn03-20l.tgrnn" \
                "tiger-qwen-bpe-8l-v3.tgrnn" \
                "tiger-qwen-bpe-10l.tgrnn" \
                "tiger-qwen-bpe-8l.tgrnn" \
                "tiger-qwen3-16l-768.tgrnn" \
                "tiger-qwen3-0.6b-16l.tgrnn" \
                "tiger-qwen3-0.6b-28l.tgrnn" \
                "tiger-micro-6l.tgrnn" \
                "tiger-micro-4l.tgrnn"
        fi
    fi

    echo "==> [4/5] Pre-compiling zero-copy core.tigerdict into bundle..."
    TIGER_FIVEGRAM_BIN=/nonexistent TIGER_NEURAL_BIN="" \
        "${REPO_ROOT}/target/release/tiger-cli" dict-compile \
        --data-dir "${RESOURCES_DIR}/data" \
        --out "${RESOURCES_DIR}/data/core.tigerdict"
else
    echo "Warning: ${REPO_ROOT}/data not found; bundle will rely on TIGER_DATA_DIR." >&2
fi

echo "==> [5/5] Ad-hoc codesigning ${APP_BUNDLE}..."
codesign --force --deep --sign - "${APP_BUNDLE}"
codesign --verify --deep --strict "${APP_BUNDLE}"

if [[ "${INSTALL}" -eq 1 ]]; then
    TARGET_DIR="${HOME}/Library/Input Methods"
    TARGET_APP="${TARGET_DIR}/tiger-mixed-ime.app"
    echo "==> Installing to ${TARGET_APP}..."
    mkdir -p "${TARGET_DIR}"
    killall tiger-mixed-ime 2>/dev/null || true
    rm -rf "${TARGET_APP}"
    cp -R "${APP_BUNDLE}" "${TARGET_APP}"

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
