# Tiger Mixed IME — macOS Native InputMethodKit Shell

Native Swift 6 `InputMethodKit` input method bundle for macOS 14+ powered by the Rust `tiger-ffi` static engine (`libtiger_ffi.a`).

## Features

- **Zero-latency in-process FFI**: Links `libtiger_ffi.a` statically via SwiftPM C target `CTigerFFI`.
- **Hardware Secure-Input Bypass**: Checks `Carbon.IsSecureEventInputEnabled()` on every keystroke and immediately returns `false` without buffering or recording habits in password fields / sudo prompts.
- **Chime-style Inline Preedit & Floating Panel**: Non-activating `NSPanel` with `NSVisualEffectView` (`.popover` material) displaying frozen vs. active segments (`frozen_zh`, `active_zh`, `en_auto`, `en_cap`, `en_verbatim`, `py_lookup`), inline badges (`#2`, `EN`, `拼`), and clickable candidates `#1..#8`.
- **Per-Host-App Sessions**: Tracks host bundle IDs via `IMKTextInput.bundleIdentifier()` and syncs surrounding left context for LM continuity.

## Build

From the repository root:

```bash
./platform/macos/Scripts/build_app.sh
```

Or build manually for development:

```bash
cargo build -p tiger-ffi --release
swift build --package-path platform/macos
```

## Install & Enable

1. Copy the built bundle to your user Input Methods folder:
   ```bash
   mkdir -p "$HOME/Library/Input Methods"
   rm -rf "$HOME/Library/Input Methods/TigerIME.app"
   cp -R platform/macos/dist/TigerIME.app "$HOME/Library/Input Methods/TigerIME.app"
   ```
2. Log out and log back in once so macOS registers the new `InputMethodKit` bundle.
3. Open **System Settings -> Keyboard -> Text Input -> Input Sources -> Edit...**.
4. Click **+**, choose **Chinese, Simplified**, and add **Tiger Mixed IME**.

## Debugging

- **Reload after rebuilding**:
  ```bash
  cp -R platform/macos/dist/TigerIME.app "$HOME/Library/Input Methods/TigerIME.app"
  killall TigerIME 2>/dev/null || true
  ```
  macOS automatically relaunches `TigerIME` the next time you switch to it.
- **Override data directory**:
  Set `TIGER_DATA_DIR=/path/to/data` when running the binary directly for local testing.
- **Inspect logs**:
  ```bash
  log stream --predicate 'process == "TigerIME"' --level debug
  ```
