#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MACOS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${MACOS_DIR}/../.." && pwd)"

DIST_DIR="${MACOS_DIR}/dist"
APP_BUNDLE="${DIST_DIR}/TigerIME.app"
CONTENTS_DIR="${APP_BUNDLE}/Contents"
MACOS_BIN_DIR="${CONTENTS_DIR}/MacOS"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"

echo "==> [1/4] Building Rust static library (tiger-ffi --release)..."
cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" -p tiger-ffi --release

echo "==> [2/4] Building Swift 6 InputMethodKit executable (TigerIME --release)..."
swift build --package-path "${MACOS_DIR}" -c release

SWIFT_BIN="${MACOS_DIR}/.build/release/TigerIME"
if [[ ! -f "${SWIFT_BIN}" ]]; then
    SWIFT_BIN="$(swift build --package-path "${MACOS_DIR}" -c release --show-bin-path)/TigerIME"
fi

echo "==> [3/4] Assembling ${APP_BUNDLE}..."
rm -rf "${APP_BUNDLE}"
mkdir -p "${MACOS_BIN_DIR}" "${RESOURCES_DIR}/data"

cp "${SWIFT_BIN}" "${MACOS_BIN_DIR}/TigerIME"
chmod +x "${MACOS_BIN_DIR}/TigerIME"
cp "${MACOS_DIR}/Resources/Info.plist" "${CONTENTS_DIR}/Info.plist"

if [[ -d "${REPO_ROOT}/data" ]]; then
    rsync -a \
        --exclude 'user_habits.db*' \
        "${REPO_ROOT}/data/" "${RESOURCES_DIR}/data/"
else
    echo "Warning: ${REPO_ROOT}/data not found; bundle will rely on TIGER_DATA_DIR." >&2
fi

echo "==> [4/4] Ad-hoc codesigning ${APP_BUNDLE}..."
codesign --force --deep --sign - "${APP_BUNDLE}"

cat <<EOF

Build succeeded: ${APP_BUNDLE}

Install into macOS Input Methods:
  mkdir -p "\$HOME/Library/Input Methods"
  rm -rf "\$HOME/Library/Input Methods/TigerIME.app"
  cp -R "${APP_BUNDLE}" "\$HOME/Library/Input Methods/TigerIME.app"

Then log out and back in (or run \`killall TigerIME\` if updating), and enable:
  System Settings -> Keyboard -> Text Input -> Input Sources -> Edit... -> + -> Chinese, Simplified -> Tiger Mixed IME
EOF
