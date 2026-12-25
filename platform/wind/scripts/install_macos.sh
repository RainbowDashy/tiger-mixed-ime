#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WIND_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RES_SRC="$WIND_DIR/wind_macos/Sources/WindInputApp/Resources"

ACTION="install"
INSTALL_SCOPE="system"
APP_SRC_OVERRIDE="${TIGER_APP_SRC:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --uninstall)
      ACTION="uninstall"
      shift
      ;;
    --user)
      INSTALL_SCOPE="user"
      shift
      ;;
    --system)
      INSTALL_SCOPE="system"
      shift
      ;;
    --from)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --from requires a path to TigerMixedIME.app" >&2
        exit 1
      fi
      APP_SRC_OVERRIDE="$2"
      shift 2
      ;;
    -h|--help)
      cat <<'USAGE'
Usage: install_macos.sh [--system | --user] [--from <TigerMixedIME.app>] [--uninstall]

Options:
  --system          Install to /Library/Input Methods/TigerMixedIME.app (default; uses sudo
                    only for /Library/Input Methods so macOS marks the IME secure under
                    Secure Event Input).
  --user            Install to ~/Library/Input Methods/TigerMixedIME.app without sudo
                    (macOS blocks switching to user-dir IMEs while Secure Event Input is active).
  --from <path>     Install or migrate from an existing TigerMixedIME.app bundle.
  --uninstall       Stop LaunchAgents and remove TigerMixedIME.app from system & user dirs.
USAGE
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

# Support both normal invocation (`./install_macos.sh`) and `sudo ./install_macos.sh` without
# creating root-owned files in ~/Library/LaunchAgents or ~/Library/Application Support.
if [[ "$EUID" -eq 0 && -n "${SUDO_USER:-}" && "${SUDO_USER}" != "root" ]]; then
  TARGET_USER="$SUDO_USER"
  TARGET_UID="$(id -u "$TARGET_USER")"
  TARGET_HOME="$(dscl . -read "/Users/$TARGET_USER" NFSHomeDirectory 2>/dev/null | awk '{print $2}')"
  if [[ -z "$TARGET_HOME" ]]; then
    TARGET_HOME="$(eval printf '%s' "~$TARGET_USER")"
  fi
else
  TARGET_USER="$(id -un)"
  TARGET_UID="$(id -u)"
  TARGET_HOME="$HOME"
fi

run_as_user() {
  if [[ "$EUID" -eq 0 && "$TARGET_USER" != "root" ]]; then
    sudo -u "$TARGET_USER" env HOME="$TARGET_HOME" "$@"
  else
    "$@"
  fi
}

as_root() {
  if [[ "$EUID" -eq 0 ]]; then
    "$@"
  else
    sudo "$@"
  fi
}

if [[ -n "$APP_SRC_OVERRIDE" ]]; then
  APP_SRC="$APP_SRC_OVERRIDE"
elif [[ -d "$SCRIPT_DIR/TigerMixedIME.app" ]]; then
  APP_SRC="$SCRIPT_DIR/TigerMixedIME.app"
else
  APP_SRC="$WIND_DIR/dist/TigerMixedIME.app"
fi

# macOS HIToolbox (`islGetInputSourceIsSecureCandidate`) sets TSMInputSourcePropertyIsSecure=true
# only for third-party IMEs under `/Library/Input Methods/`. Installing under `~/Library/Input Methods/`
# causes HIToolbox's `ValidateInputSourceToUseWithEnabledSet` to reject switching whenever Secure
# Event Input (`IsSecureEventInputEnabled()`) is active (password fields, terminals, stuck loginwindow).
SYSTEM_INPUT_METHODS="/Library/Input Methods"
USER_INPUT_METHODS="$TARGET_HOME/Library/Input Methods"
SYSTEM_APP_DST="$SYSTEM_INPUT_METHODS/TigerMixedIME.app"
USER_APP_DST="$USER_INPUT_METHODS/TigerMixedIME.app"
if [[ "$INSTALL_SCOPE" == "user" ]]; then
  APP_DST="$USER_APP_DST"
else
  APP_DST="$SYSTEM_APP_DST"
fi

AGENT_LABEL="dev.tigerime.wind.service"
AGENT_PLIST="$TARGET_HOME/Library/LaunchAgents/${AGENT_LABEL}.plist"
IME_AGENT_LABEL="dev.tigerime.wind.ime"
IME_AGENT_PLIST="$TARGET_HOME/Library/LaunchAgents/${IME_AGENT_LABEL}.plist"
APP_SUPPORT="$TARGET_HOME/Library/Application Support/TigerMixedIME"
USER_DIR="$APP_SUPPORT/user"
LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"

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
  line="$(run_as_user security find-identity -v -p codesigning 2>/dev/null \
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
  run_as_user xattr -cr "$bundle" 2>/dev/null || true
  if [[ "$identity" == "-" || -z "$identity" ]]; then
    run_as_user codesign --force --sign - "$bundle/Contents/MacOS/tiger-wind-service"
    run_as_user codesign --force --sign - "$bundle"
  else
    run_as_user codesign --force --options runtime --sign "$identity" "$bundle/Contents/MacOS/tiger-wind-service"
    if [[ -f "$RES_SRC/WindInput.entitlements" ]]; then
      run_as_user codesign --force --options runtime --entitlements "$RES_SRC/WindInput.entitlements" --sign "$identity" "$bundle"
    else
      run_as_user codesign --force --options runtime --sign "$identity" "$bundle"
    fi
  fi
  run_as_user codesign --verify --deep --strict "$bundle"
}

refresh_imk_caches() {
  local cache_dir
  cache_dir="$(run_as_user getconf DARWIN_USER_CACHE_DIR 2>/dev/null || true)"
  if [[ -n "$cache_dir" ]]; then
    run_as_user rm -f "$cache_dir"/com.apple.Keyboard-Settings.extension/com.apple.IntlDataCache* \
                      "$cache_dir"/com.apple.IntlDataCache* 2>/dev/null || true
  fi
  if [[ -d "$USER_INPUT_METHODS" ]]; then
    run_as_user touch "$USER_INPUT_METHODS" 2>/dev/null || true
  fi
  run_as_user killall -HUP cfprefsd 2>/dev/null || true
  run_as_user pkill -f "Keyboard-Settings.extension" 2>/dev/null || true
  # Do NOT killall imklaunchagent — killing it disrupts all other active third-party IMEs.
  run_as_user killall TextInputMenuAgent TextInputSwitcher CursorUIViewService 2>/dev/null || true
}

if [[ "$ACTION" == "uninstall" ]]; then
  echo "==> Uninstalling TigerMixedIME"
  run_as_user launchctl bootout "gui/$TARGET_UID/$IME_AGENT_LABEL" 2>/dev/null || true
  run_as_user launchctl bootout "gui/$TARGET_UID/$AGENT_LABEL" 2>/dev/null || true
  rm -f "$IME_AGENT_PLIST" "$AGENT_PLIST"
  run_as_user pkill -f "TigerMixedIME.app/Contents/MacOS/TigerMixedIME" 2>/dev/null || true
  run_as_user pkill -x "tiger-wind-service" 2>/dev/null || true
  if [[ -d "$USER_APP_DST" ]]; then
    [[ -x "$LSREGISTER" ]] && run_as_user "$LSREGISTER" -u "$USER_APP_DST" 2>/dev/null || true
    rm -rf "$USER_APP_DST"
  fi
  if [[ -d "$SYSTEM_APP_DST" ]]; then
    [[ -x "$LSREGISTER" ]] && run_as_user "$LSREGISTER" -u "$SYSTEM_APP_DST" 2>/dev/null || true
    as_root rm -rf "$SYSTEM_APP_DST"
    as_root touch "$SYSTEM_INPUT_METHODS" 2>/dev/null || true
  fi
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
  if [[ -z "$APP_SRC_OVERRIDE" && -x "$SCRIPT_DIR/build_macos.sh" ]]; then
    echo "Bundle or core.tigerdict missing at $APP_SRC — building first..."
    run_as_user "$SCRIPT_DIR/build_macos.sh"
  else
    echo "ERROR: TigerMixedIME.app (with core.tigerdict) not found at $APP_SRC." >&2
    exit 1
  fi
fi

if [[ "$INSTALL_SCOPE" == "user" ]]; then
  echo "NOTE: Installing to $USER_APP_DST (--user). macOS HIToolbox marks ~/Library/Input Methods/"
  echo "      IMEs as non-secure and blocks switching to them whenever Secure Event Input is active."
  echo "      Use the default system install (/Library/Input Methods/) for reliable switching."
fi

echo "==> Stopping existing service & IME controller"
run_as_user launchctl bootout "gui/$TARGET_UID/$IME_AGENT_LABEL" 2>/dev/null || true
run_as_user launchctl bootout "gui/$TARGET_UID/$AGENT_LABEL" 2>/dev/null || true
run_as_user pkill -f "TigerMixedIME.app/Contents/MacOS/TigerMixedIME" 2>/dev/null || true
run_as_user pkill -x "tiger-wind-service" 2>/dev/null || true

echo "==> Preserving any previously installed 5-gram / neural models & migrating legacy user data"
run_as_user mkdir -p "$TARGET_HOME/Library/LaunchAgents" "$APP_SUPPORT/logs" "$USER_DIR"
if [[ "$INSTALL_SCOPE" == "user" ]]; then
  run_as_user mkdir -p "$USER_INPUT_METHODS"
fi

for legacy_user in \
  "$TARGET_HOME/Library/Application Support/tiger-mixed-ime/user" \
  "$TARGET_HOME/Library/Application Support/tiger-mixed-ime"; do
  if [[ -f "$legacy_user/user_habits.db" && ! -f "$USER_DIR/user_habits.db" ]]; then
    echo "    Migrating user_habits.db from $legacy_user"
    run_as_user cp -p "$legacy_user/user_habits.db" "$USER_DIR/user_habits.db"
    if [[ -f "$legacy_user/config.json" && ! -f "$USER_DIR/config.json" ]]; then
      run_as_user cp -p "$legacy_user/config.json" "$USER_DIR/config.json"
    fi
    break
  fi
done

APP_HAS_BIN=0
APP_HAS_TGRNN=0
APP_HAS_MOHU=0
compgen -G "$APP_SRC/Contents/Resources/data/*.bin" >/dev/null 2>&1 && APP_HAS_BIN=1
compgen -G "$APP_SRC/Contents/Resources/data/*.tgrnn" >/dev/null 2>&1 && APP_HAS_TGRNN=1
[[ -f "$APP_SRC/Contents/Resources/data/mohu_zrm.dict.yaml" ]] && APP_HAS_MOHU=1

STAGE_TMP="$(run_as_user mktemp -d)"
MODEL_TMP="$STAGE_TMP/models"
STAGED_APP="$STAGE_TMP/TigerMixedIME.app"
run_as_user mkdir -p "$MODEL_TMP"
trap 'rm -rf "$STAGE_TMP"' EXIT

for model_src in \
  "$SYSTEM_APP_DST/Contents/Resources/data" \
  "$USER_APP_DST/Contents/Resources/data" \
  "$USER_DIR/models" \
  "/Library/Input Methods/tiger-mixed-ime.app/Contents/Resources/data" \
  "$TARGET_HOME/Library/Input Methods/tiger-mixed-ime.app/Contents/Resources/data"; do
  if [[ -d "$model_src" ]]; then
    if [[ "$APP_HAS_BIN" -eq 0 ]]; then
      for f in "$model_src"/*.bin; do
        if [[ -f "$f" && ! -f "$MODEL_TMP/$(basename "$f")" ]]; then
          run_as_user cp -p "$f" "$MODEL_TMP/"
        fi
      done
    fi
    if [[ "$APP_HAS_TGRNN" -eq 0 ]]; then
      for f in "$model_src"/*.tgrnn; do
        if [[ -f "$f" && ! -f "$MODEL_TMP/$(basename "$f")" ]]; then
          run_as_user cp -p "$f" "$MODEL_TMP/"
        fi
      done
    fi
    if [[ "$APP_HAS_MOHU" -eq 0 && -f "$model_src/mohu_zrm.dict.yaml" && ! -f "$MODEL_TMP/mohu_zrm.dict.yaml" ]]; then
      run_as_user cp -p "$model_src/mohu_zrm.dict.yaml" "$MODEL_TMP/"
    fi
  fi
done

# Stage and (if models were restored) re-sign as the target user before touching /Library/Input Methods
# so `codesign` can access the user's keychain and `--from ~/Library/Input Methods/TigerMixedIME.app`
# remains safe before the legacy user-dir copy is removed.
run_as_user cp -R "$APP_SRC" "$STAGED_APP"
run_as_user xattr -dr com.apple.quarantine "$STAGED_APP" 2>/dev/null || true

RESTORED_MODELS=0
for f in "$MODEL_TMP"/*.bin "$MODEL_TMP"/*.tgrnn "$MODEL_TMP/mohu_zrm.dict.yaml"; do
  if [[ -f "$f" ]]; then
    run_as_user mkdir -p "$STAGED_APP/Contents/Resources/data"
    if [[ ! -f "$STAGED_APP/Contents/Resources/data/$(basename "$f")" ]]; then
      run_as_user cp -p "$f" "$STAGED_APP/Contents/Resources/data/"
      RESTORED_MODELS=1
    fi
  fi
done

if [[ "$RESTORED_MODELS" -eq 1 ]]; then
  IDENTITY="$(pick_identity)"
  echo "==> Re-signing staged bundle after restoring model files"
  sign_bundle "$STAGED_APP" "$IDENTITY"
fi

echo "==> Installing $APP_DST"
if [[ "$INSTALL_SCOPE" == "system" ]]; then
  as_root mkdir -p "$SYSTEM_INPUT_METHODS"
  as_root rm -rf "$SYSTEM_APP_DST"
  as_root cp -R "$STAGED_APP" "$SYSTEM_APP_DST"
  as_root xattr -dr com.apple.quarantine "$SYSTEM_APP_DST" 2>/dev/null || true
  as_root chown -R root:wheel "$SYSTEM_APP_DST"
  as_root chmod -R a+rX "$SYSTEM_APP_DST"
  as_root touch "$SYSTEM_INPUT_METHODS" "$SYSTEM_APP_DST"

  # Remove any previous ~/Library/Input Methods/TigerMixedIME.app copy so LaunchServices and
  # IntlDataCache never resolve the bundle ID back to the non-secure user-directory path.
  if [[ -d "$USER_APP_DST" ]]; then
    echo "==> Removing legacy user-directory bundle $USER_APP_DST"
    [[ -x "$LSREGISTER" ]] && run_as_user "$LSREGISTER" -u "$USER_APP_DST" 2>/dev/null || true
    rm -rf "$USER_APP_DST"
  fi
else
  rm -rf "$USER_APP_DST"
  run_as_user cp -R "$STAGED_APP" "$USER_APP_DST"
  run_as_user xattr -dr com.apple.quarantine "$USER_APP_DST" 2>/dev/null || true
  run_as_user touch "$USER_INPUT_METHODS" "$USER_APP_DST"
  if [[ -d "$SYSTEM_APP_DST" ]]; then
    echo "WARNING: $SYSTEM_APP_DST also exists and may shadow $USER_APP_DST." >&2
  fi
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

run_as_user tee "$AGENT_PLIST" >/dev/null <<EOF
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
run_as_user launchctl bootstrap "gui/$TARGET_UID" "$AGENT_PLIST"
run_as_user launchctl kickstart -k "gui/$TARGET_UID/$AGENT_LABEL"

echo "==> Registering macOS input source & refreshing LaunchServices / IMK caches"
if [[ -x "$LSREGISTER" ]]; then
  run_as_user "$LSREGISTER" -f -R "$APP_DST" || true
fi
refresh_imk_caches
sleep 0.5
run_as_user pkill -f "TigerMixedIME.app/Contents/MacOS/TigerMixedIME" 2>/dev/null || true
run_as_user "$APP_DST/Contents/MacOS/TigerMixedIME" --register-input-source || true

# Under ad-hoc signing, macOS 15+ imklaunchagent may decline to cold-spawn an IME with
# ComponentInputModeDict; keep a single supervised controller alive (protected by flock in
# main.swift). Use SuccessfulExit=false so clean exit(0) when imklaunchagent already owns
# ime.lock never triggers a launchd 10-second respawn loop.
# Capture codesign output in a variable instead of piping to `grep -q` so `set -o pipefail`
# cannot turn a `SIGPIPE` from early grep exit into a false negative.
CODESIGN_INFO="$(codesign -dv "$APP_DST" 2>&1 || true)"
if [[ "$CODESIGN_INFO" == *"Signature=adhoc"* ]]; then
  run_as_user tee "$IME_AGENT_PLIST" >/dev/null <<EOF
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
  run_as_user launchctl bootstrap "gui/$TARGET_UID" "$IME_AGENT_PLIST"
  run_as_user launchctl kickstart -k "gui/$TARGET_UID/$IME_AGENT_LABEL"
else
  rm -f "$IME_AGENT_PLIST"
fi

echo ""
echo "Installed TigerMixedIME to $APP_DST!"
echo "  1. Open System Settings -> Keyboard -> Text Input -> Input Sources -> Edit..."
echo "  2. Click '+' -> Chinese, Simplified -> add '虎码整句输入法' (Tiger Mixed IME)"
echo "  3. Service logs: $APP_SUPPORT/logs/service.err.log"
echo "  4. To uninstall: $SCRIPT_DIR/install_macos.sh --uninstall"
