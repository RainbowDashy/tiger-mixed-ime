#!/usr/bin/env bash
set -euo pipefail

# End-to-end Android APK build script (`tiger-mixed-ime`).
# Produces a signed, installable APK in `platform/android/dist/` containing:
#   - 16 KB page-aligned `libtiger_ffi.so` (`arm64-v8a` by default, override via `TIGER_ANDROID_ABIS`)
#   - Compiled `core.tigerdict` (~17.6 MiB) + companion TSVs
#   - Offline `tiger-fivegram-trie35m.bin` (37.8 MiB) + `tiger-qwen-bpe-8l.tgrnn` (27.4 MiB)

ANDROID_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VARIANT="${1:-release}" # "release" or "debug"

if [ -z "${JAVA_HOME:-}" ] && [ -d "/opt/homebrew/opt/openjdk@21" ]; then
  export JAVA_HOME="/opt/homebrew/opt/openjdk@21"
fi
export PATH="${JAVA_HOME:+$JAVA_HOME/bin:}$HOME/.cargo/bin:$PATH"

if [ -z "${ANDROID_HOME:-}" ] && [ -d "$HOME/Library/Android/sdk" ]; then
  export ANDROID_HOME="$HOME/Library/Android/sdk"
fi

chmod +x "$ANDROID_DIR/scripts/prepare_assets.sh" "$ANDROID_DIR/gradlew"

cd "$ANDROID_DIR"
if [ "$VARIANT" = "debug" ]; then
  ./gradlew :app:assembleDebug --no-daemon
  APK_SRC="$ANDROID_DIR/app/build/outputs/apk/debug/app-debug.apk"
  APK_OUT="$ANDROID_DIR/dist/tiger-mixed-ime-android-debug.apk"
else
  ./gradlew :app:assembleRelease --no-daemon
  APK_SRC="$ANDROID_DIR/app/build/outputs/apk/release/app-release.apk"
  APK_OUT="$ANDROID_DIR/dist/tiger-mixed-ime-android-release.apk"
fi

mkdir -p "$ANDROID_DIR/dist"
cp "$APK_SRC" "$APK_OUT"
ls -lh "$APK_OUT"
echo "[android] Built APK: $APK_OUT"
