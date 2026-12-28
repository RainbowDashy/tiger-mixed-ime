# `wind_macos` — macOS IMKit Frontend for `tiger-mixed-ime`

macOS IMKit `.app` frontend shell (`TigerMixedIME.app`, SwiftPM package) adapted from
[WindInput](https://github.com/huanfeng/WindInput) (`GPL-3.0-only`), communicating over Unix Domain
Sockets and UID-scoped POSIX shared memory with the pure-safe-Rust `tiger-wind-service`
(`tiger-core` + `wind-ui`).

## Runtime Identity (Isolated from WindInput)

| Component | Release (`TigerMixedIME`) | Dev (`TIGER_WIND_DEV=1` / `Dev` bundle suffix) |
| :--- | :--- | :--- |
| Bundle ID | `dev.tigerime.inputmethod.TigerMixedIME` | `dev.tigerime.inputmethod.TigerMixedIMEDev` |
| Display Name | `虎码整句输入法` / `Tiger Mixed IME` | `虎码整句输入法 (开发版)` |
| App Bundle | `/Library/Input Methods/TigerMixedIME.app` | — |
| Service Executable | `TigerMixedIME.app/Contents/MacOS/tiger-wind-service` | `tiger-wind-service --dev` |
| Runtime Dir (`0700`) | `~/Library/Application Support/TigerMixedIME` (`TIGER_WIND_RUNTIME_DIR` override; `/tmp/tiger_wind-<uid>` fallback) | `~/Library/Application Support/TigerMixedIMEDev` (`/tmp/tiger_wind_dev-<uid>` fallback) |
| Sockets | `<runtimeDir>/bridge.sock`, `<runtimeDir>/bridge_push.sock` | `<runtimeDir>/bridge.sock`, `<runtimeDir>/bridge_push.sock` |
| POSIX SHM Base | `/TigerIME.<uid>` (`_DEC` / `_TIP` / `_STS` / `_TST` / `_MN<k>`) | `/TigerIMEDev.<uid>` |

## Build, Test, and Install

From the repository root:

```bash
# 1. Run Swift unit tests (protocol frame roundtrip, response router, wire geometry)
swift test --package-path platform/wind/wind_macos

# 2. Build Swift targets (WindInputKit, wind-input-app, wind-smoke, wind-input-demo)
swift build --package-path platform/wind/wind_macos

# 3. Build release service + signed TigerMixedIME.app bundle (10L compact tier by default; macOS >= 13.0, system libsqlite3)
./platform/wind/scripts/build_macos.sh

# Optional: build high-capacity 20L tier
TIGER_MACOS_MODEL_TIER=20l ./platform/wind/scripts/build_macos.sh

# 4. Install LaunchAgent + /Library/Input Methods/TigerMixedIME.app + register input source
./platform/wind/scripts/install_macos.sh
```

`build_macos.sh` compiles `core.tigerdict` (`TGRDCT01` v5), bundles `data/mohu_zrm.dict.yaml`,
`LICENSE`, and `NOTICE.md`, and verifies that `tiger-wind-service` links only system
`/usr/lib/libsqlite3.dylib` (no Homebrew/Nix dylib leakage).

## Further Documentation

- [`AGENTS.md`](AGENTS.md) — IMKit lifecycle, protocol sync rules, overlay rasterization, and macOS gotchas.
- [`../README.md`](../README.md) — Cross-platform `platform/wind` overview.
