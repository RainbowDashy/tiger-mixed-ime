#!/usr/bin/env bash
set -euo pipefail

ANDROID_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VARIANT="${1:-release}"

[ -z "${JAVA_HOME:-}" ] && [ -d "/opt/homebrew/opt/openjdk@21" ] && export JAVA_HOME="/opt/homebrew/opt/openjdk@21"
export PATH="${JAVA_HOME:+$JAVA_HOME/bin:}$HOME/.cargo/bin:$PATH"
[ -z "${ANDROID_HOME:-}" ] && [ -d "$HOME/Library/Android/sdk" ] && export ANDROID_HOME="$HOME/Library/Android/sdk"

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
