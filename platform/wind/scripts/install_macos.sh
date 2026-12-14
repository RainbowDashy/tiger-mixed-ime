#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WIND_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RES_SRC="$WIND_DIR/wind_macos/Sources/WindInputApp/Resources"
if [[ -d "$SCRIPT_DIR/TigerMixedIME.app" ]]; then
  APP_SRC="$SCRIPT_DIR/TigerMixedIME.app"
else
  APP_SRC="$WIND_DIR/dist/TigerMixedIME.app"
fi
APP_DST="$HOME/Library/Input Methods/TigerMixedIME.app"
AGENT_LABEL="dev.tigerime.wind.service"
AGENT_PLIST="$HOME/Library/LaunchAgents/${AGENT_LABEL}.plist"
IME_AGENT_LABEL="dev.tigerime.wind.ime"
IME_AGENT_PLIST="$HOME/Library/LaunchAgents/${IME_AGENT_LABEL}.plist"
APP_SUPPORT="$HOME/Library/Application Support/TigerMixedIME"
USER_DIR="$APP_SUPPORT/user"

xml_escape() {
  local s="$1"
  s="${s//&/&amp;}"
  s="${s//</&lt;}"
  s="${s//>/&gt;}"
  s="${s//\"/&quot;}"
  printf '%s' "$s"
}

pick_identity() {
  if [[ -n "${SIGN_IDENTITY+x}" ]]; then
    printf '%s' "$SIGN_IDENTITY"
    return
  fi
  local line
  line="$(security find-identity -v -p codesigning 2>/dev/null \
    | grep -E '"(Apple Development|Developer ID Application):' | head -1 || true)"
  if [[ -n "$line" ]]; then
    printf '%s' "$line" | awk '{print $2}'
  else
    printf '%s' "-"
  fi
}

sign_bundle() {
  local bundle="$1"
  local identity="$2"
  xattr -cr "$bundle" 2>/dev/null || true
  if [[ "$identity" == "-" || -z "$identity" ]]; then
    codesign --force --sign - "$bundle/Contents/MacOS/tiger-wind-service"
    codesign --force --sign - "$bundle"
  else
    codesign --force --options runtime --sign "$identity" "$bundle/Contents/MacOS/tiger-wind-service"
    if [[ -f "$RES_SRC/WindInput.entitlements" ]]; then
      codesign --force --options runtime --entitlements "$RES_SRC/WindInput.entitlements" --sign "$identity" "$bundle"
    else
      codesign --force --options runtime --sign "$identity" "$bundle"
    fi
  fi
  codesign --verify --deep --strict "$bundle"
}

refresh_imk_caches() {
  local cache_dir
  cache_dir="$(getconf DARWIN_USER_CACHE_DIR 2>/dev/null || true)"
  if [[ -n "$cache_dir" ]]; then
    rm -f "$cache_dir"/com.apple.Keyboard-Settings.extension/com.apple.IntlDataCache* \
          "$cache_dir"/com.apple.IntlDataCache* 2>/dev/null || true
  fi
  killall -HUP cfprefsd 2>/dev/null || true
  pkill -f "Keyboard-Settings.extension" 2>/dev/null || true
  # Do NOT killall imklaunchagent — killing it disrupts all other active third-party IMEs.
  killall TextInputMenuAgent TextInputSwitcher CursorUIViewService 2>/dev/null || true
}

if [[ "${1:-}" == "--uninstall" ]]; then
  echo "==> Uninstalling TigerMixedIME"
  launchctl bootout "gui/$(id -u)/$IME_AGENT_LABEL" 2>/dev/null || true
  launchctl bootout "gui/$(id -u)/$AGENT_LABEL" 2>/dev/null || true
  rm -f "$IME_AGENT_PLIST" "$AGENT_PLIST"
  pkill -f "TigerMixedIME.app/Contents/MacOS/TigerMixedIME" 2>/dev/null || true
  pkill -x "tiger-wind-service" 2>/dev/null || true
  rm -rf "$APP_DST"
  rm -f \
    "$APP_SUPPORT/bridge.sock" \
    "$APP_SUPPORT/bridge_push.sock" \
    "$APP_SUPPORT/ime.lock" \
    "$APP_SUPPORT/service.lock"
  refresh_imk_caches
  echo "==> Uninstalled TigerMixedIME (user data & models preserved in $USER_DIR)"
  exit 0
fi

if [[ ! -d "$APP_SRC" || ! -f "$APP_SRC/Contents/Resources/data/core.tigerdict" ]]; then
  if [[ -x "$SCRIPT_DIR/build_macos.sh" ]]; then
    echo "Bundle or core.tigerdict missing at $APP_SRC — building first..."
    "$SCRIPT_DIR/build_macos.sh"
  else
    echo "ERROR: TigerMixedIME.app (with core.tigerdict) not found at $APP_SRC." >&2
    exit 1
  fi
fi

echo "==> Stopping existing service & IME controller"
launchctl bootout "gui/$(id -u)/$IME_AGENT_LABEL" 2>/dev/null || true
launchctl bootout "gui/$(id -u)/$AGENT_LABEL" 2>/dev/null || true
pkill -f "TigerMixedIME.app/Contents/MacOS/TigerMixedIME" 2>/dev/null || true
pkill -x "tiger-wind-service" 2>/dev/null || true

echo "==> Preserving any previously installed 5-gram / neural models & migrating legacy user data"
mkdir -p "$HOME/Library/Input Methods" "$HOME/Library/LaunchAgents" "$APP_SUPPORT/logs" "$USER_DIR"

for legacy_user in \
  "$HOME/Library/Application Support/tiger-mixed-ime/user" \
  "$HOME/Library/Application Support/tiger-mixed-ime"; do
  if [[ -f "$legacy_user/user_habits.db" && ! -f "$USER_DIR/user_habits.db" ]]; then
    echo "    Migrating user_habits.db from $legacy_user"
    cp -p "$legacy_user/user_habits.db" "$USER_DIR/user_habits.db"
    if [[ -f "$legacy_user/config.json" && ! -f "$USER_DIR/config.json" ]]; then
      cp -p "$legacy_user/config.json" "$USER_DIR/config.json"
    fi
    break
  fi
done

APP_HAS_BIN=0
APP_HAS_TGRNN=0
compgen -G "$APP_SRC/Contents/Resources/data/*.bin" >/dev/null 2>&1 && APP_HAS_BIN=1
compgen -G "$APP_SRC/Contents/Resources/data/*.tgrnn" >/dev/null 2>&1 && APP_HAS_TGRNN=1

MODEL_TMP="$(mktemp -d)"
trap 'rm -rf "$MODEL_TMP"' EXIT
for model_src in \
  "$APP_DST/Contents/Resources/data" \
  "$USER_DIR/models" \
  "/Library/Input Methods/tiger-mixed-ime.app/Contents/Resources/data" \
  "$HOME/Library/Input Methods/tiger-mixed-ime.app/Contents/Resources/data"; do
  if [[ -d "$model_src" ]]; then
    if [[ "$APP_HAS_BIN" -eq 0 ]]; then
      for f in "$model_src"/*.bin; do
        if [[ -f "$f" && ! -f "$MODEL_TMP/$(basename "$f")" ]]; then
          cp -p "$f" "$MODEL_TMP/"
        fi
      done
    fi
    if [[ "$APP_HAS_TGRNN" -eq 0 ]]; then
      for f in "$model_src"/*.tgrnn; do
        if [[ -f "$f" && ! -f "$MODEL_TMP/$(basename "$f")" ]]; then
          cp -p "$f" "$MODEL_TMP/"
        fi
      done
    fi
  fi
done

echo "==> Installing $APP_DST"
rm -rf "$APP_DST"
cp -R "$APP_SRC" "$APP_DST"
xattr -dr com.apple.quarantine "$APP_DST" 2>/dev/null || true

RESTORED_MODELS=0
for f in "$MODEL_TMP"/*.bin "$MODEL_TMP"/*.tgrnn; do
  if [[ -f "$f" ]]; then
    mkdir -p "$APP_DST/Contents/Resources/data"
    if [[ ! -f "$APP_DST/Contents/Resources/data/$(basename "$f")" ]]; then
      cp -p "$f" "$APP_DST/Contents/Resources/data/"
      RESTORED_MODELS=1
    fi
  fi
done

if [[ "$RESTORED_MODELS" -eq 1 ]]; then
  IDENTITY="$(pick_identity)"
  echo "==> Re-signing $APP_DST after restoring model files"
  sign_bundle "$APP_DST" "$IDENTITY"
fi

DATA_DIR="${TIGER_DATA_DIR:-$APP_DST/Contents/Resources/data}"
EXTRA_ENV_XML=""
if [[ -n "${TIGER_FIVEGRAM_BIN:-}" ]]; then
  EXTRA_ENV_XML+="
        <key>TIGER_FIVEGRAM_BIN</key>
        <string>$(xml_escape "$TIGER_FIVEGRAM_BIN")</string>"
fi
if [[ -n "${TIGER_NEURAL_BIN:-}" ]]; then
  EXTRA_ENV_XML+="
        <key>TIGER_NEURAL_BIN</key>
        <string>$(xml_escape "$TIGER_NEURAL_BIN")</string>"
fi

cat > "$AGENT_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>$(xml_escape "$AGENT_LABEL")</string>
    <key>ProgramArguments</key>
    <array>
        <string>$(xml_escape "${APP_DST}/Contents/MacOS/tiger-wind-service")</string>
        <string>--data-dir</string>
        <string>$(xml_escape "${DATA_DIR}")</string>
        <string>--user-dir</string>
        <string>$(xml_escape "${USER_DIR}")</string>
        <string>--themes-dir</string>
        <string>$(xml_escape "${APP_DST}/Contents/Resources/themes")</string>
    </array>
    <key>WorkingDirectory</key>
    <string>$(xml_escape "${APP_SUPPORT}")</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>TIGER_USER_DIR</key>
        <string>$(xml_escape "${USER_DIR}")</string>${EXTRA_ENV_XML}
    </dict>
    <key>LimitLoadToSessionType</key>
    <string>Aqua</string>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>$(xml_escape "${APP_SUPPORT}/logs/service.out.log")</string>
    <key>StandardErrorPath</key>
    <string>$(xml_escape "${APP_SUPPORT}/logs/service.err.log")</string>
</dict>
</plist>
EOF

echo "==> Starting LaunchAgent $AGENT_LABEL"
launchctl bootstrap "gui/$(id -u)" "$AGENT_PLIST"
launchctl kickstart -k "gui/$(id -u)/$AGENT_LABEL"

echo "==> Registering macOS input source & refreshing LaunchServices / IMK caches"
LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
if [[ -x "$LSREGISTER" ]]; then
  "$LSREGISTER" -f -R "$APP_DST" || true
fi
refresh_imk_caches
sleep 0.5
pkill -f "TigerMixedIME.app/Contents/MacOS/TigerMixedIME" 2>/dev/null || true
"$APP_DST/Contents/MacOS/TigerMixedIME" --register-input-source || true

# Under ad-hoc signing, macOS 15+ imklaunchagent may decline to cold-spawn an IME with
# ComponentInputModeDict; keep a single supervised controller alive (protected by flock in
# main.swift). Use SuccessfulExit=false so clean exit(0) when imklaunchagent already owns
# ime.lock never triggers a launchd 10-second respawn loop.
if codesign -dv "$APP_DST" 2>&1 | grep -q '^Signature=adhoc'; then
  cat > "$IME_AGENT_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>$(xml_escape "$IME_AGENT_LABEL")</string>
    <key>ProgramArguments</key>
    <array>
        <string>$(xml_escape "${APP_DST}/Contents/MacOS/TigerMixedIME")</string>
    </array>
    <key>LimitLoadToSessionType</key>
    <string>Aqua</string>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>
    <key>StandardOutPath</key>
    <string>$(xml_escape "${APP_SUPPORT}/logs/ime.out.log")</string>
    <key>StandardErrorPath</key>
    <string>$(xml_escape "${APP_SUPPORT}/logs/ime.err.log")</string>
</dict>
</plist>
EOF
  echo "==> Starting ad-hoc IMK controller LaunchAgent $IME_AGENT_LABEL"
  launchctl bootstrap "gui/$(id -u)" "$IME_AGENT_PLIST"
  launchctl kickstart -k "gui/$(id -u)/$IME_AGENT_LABEL"
else
  rm -f "$IME_AGENT_PLIST"
fi

echo ""
echo "Installed TigerMixedIME!"
echo "  1. Open System Settings -> Keyboard -> Text Input -> Input Sources -> Edit..."
echo "  2. Click '+' -> Chinese, Simplified -> add '虎码整句输入法' (Tiger Mixed IME)"
echo "  3. Service logs: $APP_SUPPORT/logs/service.err.log"
echo "  4. To uninstall: $SCRIPT_DIR/install_macos.sh --uninstall"
