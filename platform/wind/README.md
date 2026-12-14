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
  `wind-ui-types`, `wind-scene`, `wind-ui`). All decoding, Scheme-A `;` locking,
  modeless ZH/EN, user habit learning, 5-gram, and Stage-2 neural reranking run
  inside `tiger-core`.
- **Isolated & hardened runtime identity**: uses `TigerMixedIME` runtime directory
  (`0700` private directory + single-instance `service.lock`), UID-scoped POSIX
  shared memory (`/TigerIME.<uid>` with atomic in-flight seqlock and owner-UID
  validation), Windows owner-SID Named Pipes (`\\.\pipe\tiger_wind`) and SHM
  (`Local\TigerIME_SHM` / `Local\TigerIME_IconShm_v1`), Linux Fcitx5 addon
  `tigerime`, and `dev.tigerime.inputmethod.TigerMixedIME` macOS Bundle ID so it
  never collides with an existing WindInput installation.

## Build & Test (macOS)

```bash
# Run all Rust unit & integration tests across the wind sub-workspace
cargo test --manifest-path platform/wind/Cargo.toml --workspace

# Build macOS Swift IMK package targets
swift build --package-path platform/wind/wind_macos

# Build release service + signed TigerMixedIME.app bundle (bundles LICENSE + NOTICE.md)
./platform/wind/scripts/build_macos.sh

# Install LaunchAgent + ~/Library/Input Methods/TigerMixedIME.app + register input source
./platform/wind/scripts/install_macos.sh
```

## Status by Platform

- **macOS (`wind_macos` + `tiger-wind-service`)**: Ready to build, test, and install via
  `scripts/build_macos.sh` & `scripts/install_macos.sh`.
- **Windows (`wind_tsf` + `tiger-wind-service`)**: Rebranded to `TigerMixedIME` CLSIDs,
  `\\.\pipe\tiger_wind` owner-only Named Pipes (`FILE_FLAG_FIRST_PIPE_INSTANCE`), and
  `Local\TigerIME_*` SHM, driving `wind_ui::manager::UiManager` on `cfg(not(ext_presenter))`.
- **Linux (`wind_linux` + `tiger-wind-service --features linux-host`)**: Rebranded to
  Fcitx5 addon `tigerime` (`tiger-wind-service`), aligned with `/TigerIME.<uid>` SHM
  seqlock and `$XDG_RUNTIME_DIR/TigerMixedIME` UDS endpoints.
- **Android (`wind_android` + `crates/wind-android`)**: 100% offline WindInputAndroid (`MPL-2.0`)
  Kotlin/Miuix shell (`dev.tigerime.wind.android`) wired directly to `tiger-core` (`AsyncEngineHost`)
  via pure-Rust `#![forbid(unsafe_code)]` UniFFI (`uniffi = "0.32"`, `libwind_android.so`).
  Build via `./platform/wind/scripts/build_android.sh [release|debug]`.
