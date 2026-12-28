# `platform/wind` — Cross-Platform WindInput Frontend Shell for `tiger-mixed-ime`

Pure-Rust desktop frontend shell + native OS bridges adapted from the open-source
[WindInput](https://github.com/huanfeng/WindInput) frontend subset (`GPL-3.0-only`, see
[`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md)), wired directly to `tiger-core`
(`AsyncEngineHost`).

## Architecture

```
  wind_macos (macOS Swift IMK)
  wind_tsf   (Windows C++17 TSF)     ──► wind-bridge (UDS / Named Pipe + Push + SHM)
  wind_linux (Linux C++ Fcitx5)             │
                                            ▼
                                   tiger-wind-service
                                   (MessageHandler + UiSender)
                                     ├──► tiger-core (AsyncEngineHost + 5-gram + TGRNN)
                                     │      └─► Stage-2 refined callback ──► async UiCommand push
                                     └──► wind-ui + wind-scene + wind-theme (tiny-skia raster UI)
```

- **Zero upstream engine coupling**: only the 7 pure bridge/theme/UI crates from
  WindInput are vendored (`wind-keys`, `wind-ipc`, `wind-bridge`, `wind-theme`,
  `wind-ui-types`, `wind-scene`, `wind-ui`). All decoding (Tiger + Mohu ZRM dual
  schemes), scheme-isolated fast phrases, Scheme-A boundary keys, modeless ZH/EN,
  user habit learning, 5-gram, and Stage-2 neural reranking run inside `tiger-core`.
- **Isolated & hardened runtime identity**: uses `TigerMixedIME` runtime directory
  (`0700` private directory + single-instance `service.lock`), UID-scoped POSIX
  shared memory (`/TigerIME.<uid>` with atomic in-flight seqlock and owner-UID
  validation), Windows owner-SID Named Pipes (`\\.\pipe\tiger_wind_<SID>`) and SHM
  (`Local\TigerIME_SHM` / `Local\TigerIME_IconShm_v1`), dedicated `TigerMixedIME`
  Windows COM CLSIDs, and `dev.tigerime.inputmethod.TigerMixedIME` macOS Bundle ID
  so macOS, Windows, and Android installs never collide with an existing WindInput
  installation. On Linux, the runtime directory (`TigerMixedIME`), sockets, SHM,
  dynamic tray icons (`tigerime-lbl-*`), and service binary (`tiger-wind-service`)
  are isolated, while the Fcitx5 addon package files (`libwindinput.so`,
  `share/fcitx5/{addon,inputmethod}/windinput.conf`, `Icon=windinput`, and GNOME
  extension `windinput-caret@windinput`) still use the `windinput` name and would
  collide with an upstream WindInput Fcitx5 addon installed in the same prefix.

## Build & Test (macOS)

```bash
# Run all Rust unit & integration tests across the wind sub-workspace
cargo test --manifest-path platform/wind/Cargo.toml --workspace

# Build macOS Swift IMK package targets
swift build --package-path platform/wind/wind_macos

# Build release service + signed TigerMixedIME.app bundle (bundles core.tigerdict, mohu_zrm.dict.yaml, LICENSE, NOTICE.md; MACOSX_DEPLOYMENT_TARGET=13.0)
./platform/wind/scripts/build_macos.sh

# Optional: build high-capacity 20L tier
TIGER_MACOS_MODEL_TIER=20l ./platform/wind/scripts/build_macos.sh

# Install LaunchAgent + /Library/Input Methods/TigerMixedIME.app + register input source (prompts for sudo only for /Library/Input Methods)
./platform/wind/scripts/install_macos.sh
```

## Build & Test (Windows)

```powershell
# Build tiger-wind-service.exe (+crt-static,+avx2,+fma), wind_tsf.dll (x64) +
# wind_tsf_x86.dll (Win32), core.tigerdict, Inno Setup setup.exe, and portable.zip
.\platform\wind\scripts\build_windows.ps1

# Optional: build high-capacity 20L tier or skip Inno Setup
.\platform\wind\scripts\build_windows.ps1 -ModelTier 20l -SkipInstaller
```

- **Inno Setup installer**: [`installer/windows/tiger-mixed-ime-wind.iss`](installer/windows/tiger-mixed-ime-wind.iss)
  writes `HKLM\Software\TigerMixedIME\InstallDir` (64-bit view), coordinates the
  `InstallerRunning` guard, grants UWP/AppContainer `RX` ACLs, registers x64 + optional x86
  TSF DLLs, and supports zero-reboot upgrades via rename-aside (`PrepareLockedFile`).
- **Portable package**: includes `portable_mode` (keeps user SQLite/prefs in `<exe_dir>\user`),
  [`installer/windows/install.bat`](installer/windows/install.bat), and
  [`installer/windows/uninstall.bat`](installer/windows/uninstall.bat).

## Build & Test (Android)

```bash
# Run UniFFI bridge unit & integration tests on host
cargo test --manifest-path platform/wind/Cargo.toml -p wind-android

# Build signed/aligned Android APK (arm64-v8a, compact 10l tier + FUTO Swipe + Mohu ZRM by default, 16 KB page-aligned)
./platform/wind/scripts/build_android.sh release

# Optional: Max Accuracy 20L tier, 3-gram lite tier, skip FUTO Swipe, or multi-ABI debug build
TIGER_ANDROID_MODEL_TIER=20l ./platform/wind/scripts/build_android.sh release
TIGER_ANDROID_MODEL_TIER=lite ./platform/wind/scripts/build_android.sh release
TIGER_ANDROID_SKIP_SWIPE=1 ./platform/wind/scripts/build_android.sh release
TIGER_ANDROID_ABIS="arm64-v8a,x86_64" ./platform/wind/scripts/build_android.sh debug
```

## Status by Platform

- **macOS (`wind_macos` + `tiger-wind-service`)**: Ready to build, test, and install via
  `scripts/build_macos.sh` & `scripts/install_macos.sh` (bundles `core.tigerdict`,
  `mohu_zrm.dict.yaml`, and system `/usr/lib/libsqlite3.dylib` targeting macOS 13+).
- **Windows (`wind_tsf` + `tiger-wind-service`)**: Complete first-class Windows 10/11 support:
  `TigerMixedIME` CLSIDs, `\\.\pipe\tiger_wind` owner-only Named Pipes
  (`FILE_FLAG_FIRST_PIPE_INSTANCE`), Windows dark-mode detection (`AppsUseLightTheme`),
  pre-rendered multi-DPI language-bar icons (`Local\TigerIME_IconShm_v1`), in-band UWP/Start Menu
  host rendering (`Local\TigerIME_SHM` / `Local\TigerIME_EVT`), floating toolbar hidden by default,
  portable mode & `InstallDir` registry fallback, `scripts/build_windows.ps1` (bundling
  `core.tigerdict` + `mohu_zrm.dict.yaml`), Inno Setup installer, and portable ZIP.
- **Linux (`wind_linux` + `tiger-wind-service --features linux-host`)**: Fcitx5 addon
  `windinput` (`libwindinput.so`, display name `Tiger Mixed IME` / `虎码整句输入法`),
  auto-launching `tiger-wind-service` (`TIGER_WIND_SERVICE`), aligned with `/TigerIME.<uid>`
  SHM seqlock and `$XDG_RUNTIME_DIR/TigerMixedIME` UDS endpoints.
- **Android (`wind_android` + `crates/wind-android`)**: 100% offline WindInputAndroid (`MPL-2.0`)
  Kotlin/Miuix shell (`dev.tigerime.wind.android`) wired directly to `tiger-core` (`AsyncEngineHost`)
  via pure-Rust `#![forbid(unsafe_code)]` UniFFI (`uniffi = "0.32"`, `libwind_android.so`).
  Includes Tiger + Mohu ZRM dual schemes, scheme-isolated fast phrases, QWERTY + opt-in **Hex 5.5**
  honeycomb layout, **FUTO Swipe** English glide typing (`libtiger_swipe_trie.so` +
  `libswipe_jni.so`), smart vertical/adaptive candidate bar & dynamic expanded grid, adjustable
  one-handed width ratio, and custom keymap editor. Build via `./platform/wind/scripts/build_android.sh [release|debug]`.
