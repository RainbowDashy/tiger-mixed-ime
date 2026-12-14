# `platform/wind` — Cross-Platform WindInput Frontend Shell for `tiger-mixed-ime`

Pure-Rust desktop frontend shell + native OS bridges adapted from the open-source
[WindInput](https://github.com/huanfeng/WindInput) frontend subset (GPL-3.0, see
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

- **Zero upstream engine coupling**: only the 11 pure bridge/theme/UI crates from
  WindInput are vendored (`wind-utils`, `wind-quick-input`, `wind-config`, `wind-cmdbar`,
  `wind-keys`, `wind-ipc`, `wind-bridge`, `wind-theme`, `wind-ui-types`, `wind-scene`,
  `wind-ui`). All decoding, Scheme-A `;` locking, modeless ZH/EN, user habit learning,
  5-gram, and Stage-2 neural reranking run inside `tiger-core`.
- **Isolated runtime identity**: uses `TigerMixedIME` runtime directory, `/TigerIME_SHM`
  POSIX shared memory, and `dev.tigerime.inputmethod.TigerMixedIME` macOS Bundle ID so
  it never collides with an existing WindInput installation.

## Build & Test (macOS)

```bash
# Run Rust unit tests (service + bridge + theme)
cargo test --manifest-path platform/wind/Cargo.toml -p tiger-wind-service -p wind-bridge -p wind-theme

# Run Swift protocol & overlay tests
swift test --package-path platform/wind/wind_macos

# Build release service + TigerMixedIME.app bundle
./platform/wind/scripts/build_macos.sh

# Install LaunchAgent + ~/Library/Input Methods/TigerMixedIME.app + register input source
./platform/wind/scripts/install_macos.sh
```

## Status by Platform

- **macOS (`wind_macos` + `tiger-wind-service`)**: Ready to build, test, and install via
  `scripts/build_macos.sh` & `scripts/install_macos.sh`.
- **Windows (`wind_tsf` + `tiger-wind-service`)**: `wind_tsf` vendored and `tiger-wind-service`
  wires `wind_ui::manager::UiManager` on `cfg(not(ext_presenter))`; pipe/CLSID rebranding &
  TSF packaging is ready for Step 2.
- **Linux (`wind_linux` + `tiger-wind-service --features linux-host`)**: `wind_linux` vendored
  and `linux-host` feature wired in `tiger-wind-service`; Fcitx5 addon build/rebrand is ready
  for Step 2.
- **Android**: Next phase via `WindInputAndroid` Kotlin shell + `TigerMobileCore` UniFFI adapter.
