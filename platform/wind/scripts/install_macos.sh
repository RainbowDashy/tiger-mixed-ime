#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WIND_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$WIND_DIR/../.." && pwd)"
RES_SRC="$WIND_DIR/wind_macos/Sources/WindInputApp/Resources"
APP_SRC="$WIND_DIR/dist/TigerMixedIME.app"
APP_DST="$HOME/Library/Input Methods/TigerMixedIME.app"
AGENT_LABEL="dev.tigerime.wind.service"
AGENT_PLIST="$HOME/Library/LaunchAgents/${AGENT_LABEL}.plist"
IME_AGENT_LABEL="dev.tigerime.wind.ime"
IME_AGENT_PLIST="$HOME/Library/LaunchAgents/${IME_AGENT_LABEL}.plist"
APP_SUPPORT="$HOME/Library/Application Support/TigerMixedIME"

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
    printf '%s' "$line" | sed -n 's/.*"\(.*\)".*/\1/p'
  else
    printf '%s' "-"
  fi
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
  killall TextInputMenuAgent TextInputSwitcher CursorUIViewService imklaunchagent 2>/dev/null || true
}

if [[ "${1:-}" == "--uninstall" ]]; then
  echo "==> Uninstalling TigerMixedIME"
  launchctl bootout "gui/$(id -u)/$IME_AGENT_LABEL" 2>/dev/null || true
  launchctl bootout "gui/$(id -u)/$AGENT_LABEL" 2>/dev/null || true
  rm -f "$IME_AGENT_PLIST" "$AGENT_PLIST"
  pkill -f "TigerMixedIME.app/Contents/MacOS/TigerMixedIME" 2>/dev/null || true
  pkill -f "tiger-wind-service" 2>/dev/null || true
  rm -rf "$APP_DST"
  rm -f "$APP_SUPPORT/bridge.sock" "$APP_SUPPORT/bridge_push.sock" "$APP_SUPPORT/ime.lock"
  refresh_imk_caches
  echo "==> Uninstalled TigerMixedIME (user data preserved in $APP_SUPPORT/user)"
  exit 0
fi

if [[ ! -d "$APP_SRC" ]]; then
  echo "Bundle not found at $APP_SRC — building first..."
  "$SCRIPT_DIR/build_macos.sh"
fi

echo "==> Stopping existing service & IME controller"
launchctl bootout "gui/$(id -u)/$IME_AGENT_LABEL" 2>/dev/null || true
launchctl bootout "gui/$(id -u)/$AGENT_LABEL" 2>/dev/null || true
pkill -f "TigerMixedIME.app/Contents/MacOS/TigerMixedIME" 2>/dev/null || true
pkill -f "tiger-wind-service" 2>/dev/null || true

echo "==> Preserving any previously installed 5-gram / neural models"
MODEL_TMP="$(mktemp -d)"
trap 'rm -rf "$MODEL_TMP"' EXIT
if [[ -d "$APP_DST/Contents/Resources/data" ]]; then
  for f in "$APP_DST"/Contents/Resources/data/*.bin "$APP_DST"/Contents/Resources/data/*.tgrnn; do
    [[ -f "$f" ]] && cp "$f" "$MODEL_TMP/"
  done
fi
for legacy_dir in \
  "/Library/Input Methods/tiger-mixed-ime.app/Contents/Resources/data" \
  "$HOME/Library/Input Methods/tiger-mixed-ime.app/Contents/Resources/data"; do
  if [[ -d "$legacy_dir" ]]; then
    for f in "$legacy_dir"/*.bin "$legacy_dir"/*.tgrnn; do
      if [[ -f "$f" && ! -f "$MODEL_TMP/$(basename "$f")" && ! -f "$APP_SRC/Contents/Resources/data/$(basename "$f")" ]]; then
        cp "$f" "$MODEL_TMP/"
      fi
    done
  fi
done

echo "==> Installing $APP_DST"
mkdir -p "$HOME/Library/Input Methods" "$HOME/Library/LaunchAgents" "$APP_SUPPORT/logs"
rm -rf "$APP_DST"
cp -R "$APP_SRC" "$APP_DST"

RESTORED_MODELS=0
for f in "$MODEL_TMP"/*.bin "$MODEL_TMP"/*.tgrnn; do
  if [[ -f "$f" ]]; then
    mkdir -p "$APP_DST/Contents/Resources/data"
    if [[ ! -f "$APP_DST/Contents/Resources/data/$(basename "$f")" ]]; then
      cp "$f" "$APP_DST/Contents/Resources/data/"
      RESTORED_MODELS=1
    fi
  fi
done

IDENTITY="$(pick_identity)"
if [[ "$RESTORED_MODELS" -eq 1 ]]; then
  echo "==> Re-signing $APP_DST after restoring model files"
  if [[ "$IDENTITY" == "-" || -z "$IDENTITY" ]]; then
    codesign --force --deep --sign - "$APP_DST"
  else
    codesign --force --deep --options runtime --entitlements "$RES_SRC/WindInput.entitlements" --sign "$IDENTITY" "$APP_DST"
  fi
fi

DATA_DIR="${TIGER_DATA_DIR:-$APP_DST/Contents/Resources/data}"
if [[ ! -f "$DATA_DIR/core.tigerdict" && -f "$REPO_DIR/data/core.tigerdict" ]]; then
  DATA_DIR="$REPO_DIR/data"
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
        <string>--themes-dir</string>
        <string>$(xml_escape "${APP_DST}/Contents/Resources/themes")</string>
    </array>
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
# main.swift). With a real Apple/Developer certificate, let imklaunchagent own the lifecycle.
if [[ "$IDENTITY" == "-" || -z "$IDENTITY" ]]; then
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
    <true/>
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
