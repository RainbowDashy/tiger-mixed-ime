#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WIND_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$WIND_DIR/../.." && pwd)"
MACOS_DIR="$WIND_DIR/wind_macos"
DIST_DIR="$WIND_DIR/dist"
APP_BUNDLE="$DIST_DIR/TigerMixedIME.app"

export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-13.0}"
export SQLITE3_NO_PKG_CONFIG=1

# Ensure Cargo discovers <repo>/.cargo/config.toml regardless of caller cwd.
cd "$REPO_DIR"

echo "==> [1-2/4] Building tiger-wind-service (release, macOS >= $MACOSX_DEPLOYMENT_TARGET) and wind_macos SwiftPM (release) in parallel"
SWIFT_PID=""
SWIFT_LOG="$(mktemp)"
cleanup_swift() {
  if [[ -n "${SWIFT_PID:-}" ]]; then
    kill "$SWIFT_PID" 2>/dev/null || true
    wait "$SWIFT_PID" 2>/dev/null || true
    SWIFT_PID=""
  fi
  rm -f "${SWIFT_LOG:-}"
}
trap cleanup_swift EXIT
(
  swift build --package-path "$MACOS_DIR" -c release --product wind-input-app
) >"$SWIFT_LOG" 2>&1 &
SWIFT_PID=$!

cargo build --manifest-path "$WIND_DIR/Cargo.toml" --release -p tiger-wind-service

SWIFT_RC=0
wait "$SWIFT_PID" || SWIFT_RC=$?
SWIFT_PID=""
cat "$SWIFT_LOG"
rm -f "$SWIFT_LOG"
SWIFT_LOG=""
if [[ "$SWIFT_RC" -ne 0 ]]; then
  echo "ERROR: swift build failed with exit code $SWIFT_RC" >&2
  exit "$SWIFT_RC"
fi
SWIFT_BIN_DIR="$(swift build --package-path "$MACOS_DIR" -c release --product wind-input-app --show-bin-path)"

CARGO_OUT_DIR="${CARGO_TARGET_DIR:-$WIND_DIR/target}"
SERVICE_BIN="$CARGO_OUT_DIR/release/tiger-wind-service"
APP_BIN="$SWIFT_BIN_DIR/wind-input-app"
RES_SRC="$MACOS_DIR/Sources/WindInputApp/Resources"

echo "==> [3/4] Assembling $APP_BUNDLE"
rm -rf "$APP_BUNDLE"
mkdir -p \
  "$APP_BUNDLE/Contents/MacOS" \
  "$APP_BUNDLE/Contents/Resources/zh-Hans.lproj" \
  "$APP_BUNDLE/Contents/Resources/en.lproj" \
  "$APP_BUNDLE/Contents/Resources/themes" \
  "$APP_BUNDLE/Contents/Resources/data"

cp "$APP_BIN" "$APP_BUNDLE/Contents/MacOS/TigerMixedIME"
cp "$SERVICE_BIN" "$APP_BUNDLE/Contents/MacOS/tiger-wind-service"
chmod +x "$APP_BUNDLE/Contents/MacOS/TigerMixedIME" "$APP_BUNDLE/Contents/MacOS/tiger-wind-service"
# Strip local symbol tables before codesign (swift build -c release retains ~467 KB of local symbols).
strip -x "$APP_BUNDLE/Contents/MacOS/TigerMixedIME"
strip -x "$APP_BUNDLE/Contents/MacOS/tiger-wind-service"

# Verify system SQLite linkage and ensure no Homebrew/local/Nix dylibs leaked in.
DYLIB_DEPS="$(otool -L "$APP_BUNDLE/Contents/MacOS/tiger-wind-service" | tail -n +2)"
if ! printf '%s\n' "$DYLIB_DEPS" | grep -q '/usr/lib/libsqlite3\.dylib'; then
  echo "ERROR: tiger-wind-service is not linked against /usr/lib/libsqlite3.dylib:" >&2
  printf '%s\n' "$DYLIB_DEPS" >&2
  exit 1
fi
if printf '%s\n' "$DYLIB_DEPS" | grep -Eq '(/opt/homebrew/|/usr/local/|/nix/)'; then
  echo "ERROR: tiger-wind-service links against non-system dylib(s):" >&2
  printf '%s\n' "$DYLIB_DEPS" >&2
  exit 1
fi

cp "$RES_SRC/Info.plist" "$APP_BUNDLE/Contents/Info.plist"
if [[ -n "${APP_VERSION:-}" ]]; then
  /usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString ${APP_VERSION}" "$APP_BUNDLE/Contents/Info.plist"
fi
if [[ -n "${APP_BUILD_NUMBER:-}" ]]; then
  /usr/libexec/PlistBuddy -c "Set :CFBundleVersion ${APP_BUILD_NUMBER}" "$APP_BUNDLE/Contents/Info.plist"
fi
plutil -lint "$APP_BUNDLE/Contents/Info.plist" >/dev/null
cp "$RES_SRC/AppIcon.icns" "$APP_BUNDLE/Contents/Resources/AppIcon.icns"
cp "$RES_SRC/menu_icon.pdf" "$APP_BUNDLE/Contents/Resources/menu_icon.pdf"
cp "$RES_SRC/zh-Hans.lproj/InfoPlist.strings" "$APP_BUNDLE/Contents/Resources/zh-Hans.lproj/InfoPlist.strings"
cp "$RES_SRC/en.lproj/InfoPlist.strings" "$APP_BUNDLE/Contents/Resources/en.lproj/InfoPlist.strings"
cp "$WIND_DIR/LICENSE" "$APP_BUNDLE/Contents/Resources/LICENSE"
cp "$WIND_DIR/NOTICE.md" "$APP_BUNDLE/Contents/Resources/NOTICE.md"
cp -R "$WIND_DIR/data/themes/"* "$APP_BUNDLE/Contents/Resources/themes/"
printf 'APPL????' > "$APP_BUNDLE/Contents/PkgInfo"

# Bundle fresh core.tigerdict (use verified prebuilt v5 path when provided by CI, otherwise
# compile from source TSVs so stale prebuilt caches never ship) + opt-in packs.
core_dict_is_v5() {
  local path="$1"
  [[ -s "$path" ]] || return 1
  python3 - "$path" <<'PY'
import sys
try:
    with open(sys.argv[1], "rb") as f:
        hdr = f.read(12)
    sys.exit(0 if len(hdr) == 12 and hdr[:8] == b"TGRDCT01" and int.from_bytes(hdr[8:12], "little") == 5 else 1)
except OSError:
    sys.exit(1)
PY
}

DATA_DST="$APP_BUNDLE/Contents/Resources/data"
if [[ -n "${TIGER_CORE_DICT_PATH:-}" ]] && core_dict_is_v5 "$TIGER_CORE_DICT_PATH"; then
  echo "    Using prebuilt v5 core.tigerdict: $TIGER_CORE_DICT_PATH"
  cp "$TIGER_CORE_DICT_PATH" "$DATA_DST/core.tigerdict"
elif [[ -f "$REPO_DIR/data/tigress.dict.yaml" || -f "$REPO_DIR/data/tiger.dict.yaml" || -f "$REPO_DIR/data/zh_lm.tsv" ]]; then
  echo "    Compiling fresh core.tigerdict via tiger-cli dict-compile"
  TIGER_FIVEGRAM_BIN=/nonexistent TIGER_NEURAL_BIN="" \
    cargo run --manifest-path "$REPO_DIR/Cargo.toml" --release -p tiger-cli -- \
      dict-compile --data-dir "$REPO_DIR/data" --out "$DATA_DST/core.tigerdict"
elif [[ -f "$REPO_DIR/data/core.tigerdict" ]]; then
  cp "$REPO_DIR/data/core.tigerdict" "$DATA_DST/"
else
  echo "ERROR: Neither source TSVs nor $REPO_DIR/data/core.tigerdict found." >&2
  exit 1
fi

if [[ -d "$REPO_DIR/data/packs" ]]; then
  cp -R "$REPO_DIR/data/packs" "$DATA_DST/"
fi

if [[ -f "$REPO_DIR/data/mohu_zrm.dict.yaml" ]]; then
  cp "$REPO_DIR/data/mohu_zrm.dict.yaml" "$DATA_DST/mohu_zrm.dict.yaml"
fi

# Bundle at most ONE 5-gram and ONE neural model matching priority order (avoid globbing all checkpoints)
copy_first_model() {
  local kind="$1"
  shift
  local fname
  for fname in "$@"; do
    if [[ -s "$REPO_DIR/data/$fname" ]]; then
      cp "$REPO_DIR/data/$fname" "$DATA_DST/$fname"
      echo "    Bundled $kind model: $fname"
      return 0
    fi
  done
  return 0
}

TIER="${TIGER_MACOS_MODEL_TIER:-10l}"
if [[ "${TIGER_MACOS_INCLUDE_MODELS:-1}" == "1" ]]; then
  if [[ "$TIER" == "20l" ]]; then
    copy_first_model fivegram \
      "tiger-fivegram-tgrlm06-max.bin" \
      "tiger-fivegram-trie98m.bin" \
      "tiger-fivegram-trie48m.bin" \
      "tiger-fivegram-tgrlm06-25m.bin" \
      "tiger-fivegram-tgrlm06-21m.bin" \
      "tiger-fivegram-trie25m.bin" \
      "sentence-fivegram-mobile.bin"
    copy_first_model neural \
      "tiger-qwen3-tgrnn03-20l.tgrnn" \
      "tiger-qwen3-tgrnn03-12l.tgrnn" \
      "tiger-qwen3-tgrnn03-10l.tgrnn" \
      "tiger-qwen-bpe-8l-v3.tgrnn" \
      "tiger-micro-6l.tgrnn"
  else
    copy_first_model fivegram \
      "tiger-fivegram-tgrlm06-max.bin" \
      "tiger-fivegram-tgrlm06-25m.bin" \
      "tiger-fivegram-tgrlm06-21m.bin" \
      "tiger-fivegram-trie25m.bin" \
      "tiger-fivegram-trie48m.bin" \
      "tiger-fivegram-trie98m.bin" \
      "sentence-fivegram-mobile.bin"
    copy_first_model neural \
      "tiger-qwen3-tgrnn03-10l.tgrnn" \
      "tiger-qwen3-tgrnn03-12l.tgrnn" \
      "tiger-qwen3-tgrnn03-20l.tgrnn" \
      "tiger-qwen-bpe-8l-v3.tgrnn" \
      "tiger-micro-6l.tgrnn"
  fi
fi

echo "==> [4/4] Code signing $APP_BUNDLE"
pick_identity() {
  if [[ -n "${SIGN_IDENTITY+x}" ]]; then
    printf '%s' "$SIGN_IDENTITY"
    return
  fi
  local line
  line="$(security find-identity -v -p codesigning 2>/dev/null \
    | grep -E '"(Apple Development|Developer ID Application):' | head -1 || true)"
  if [[ -n "$line" ]]; then
    # Use the unambiguous 40-hex SHA-1 fingerprint ($2) rather than common name.
    printf '%s' "$line" | awk '{print $2}'
  else
    printf '%s' "-"
  fi
}

xattr -cr "$APP_BUNDLE" 2>/dev/null || true

IDENTITY="$(pick_identity)"
if [[ "$IDENTITY" == "-" || -z "$IDENTITY" ]]; then
  echo "    Signing ad-hoc inside-out (set SIGN_IDENTITY='<SHA-1 or Apple Development: ...>' for persistent macOS IME registration)"
  codesign --force --sign - "$APP_BUNDLE/Contents/MacOS/tiger-wind-service"
  codesign --force --sign - "$APP_BUNDLE"
else
  echo "    Signing inside-out with certificate: $IDENTITY"
  codesign --force --options runtime --sign "$IDENTITY" "$APP_BUNDLE/Contents/MacOS/tiger-wind-service"
  codesign --force --options runtime --entitlements "$RES_SRC/WindInput.entitlements" --sign "$IDENTITY" "$APP_BUNDLE"
fi

codesign --verify --deep --strict "$APP_BUNDLE"
echo "==> Done: $APP_BUNDLE"
