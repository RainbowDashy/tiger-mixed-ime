# Third-Party Notice & Attribution (`platform/wind/wind_android`)

The Android Kotlin UI shell under `platform/wind/wind_android/` is adapted from
**WindInputAndroid** (清风输入法 Android 版, <https://github.com/huanfeng/WindInputAndroid>):

- Original copyright: `Copyright © 2025-2026 huanfeng`
- License: **Mozilla Public License Version 2.0 (MPL-2.0)** (full text in [LICENSE](LICENSE),
  compatible with GPL-3.0 under MPL-2.0 §3.3)
- Modified: `2026-12-14` for `tiger-mixed-ime`:
  - Replaced the upstream `wind-mobile` / Rime / OpenCC / network-sync backend with the
    pure-Rust `#![forbid(unsafe_code)]` UniFFI bridge crate `platform/wind/crates/wind-android`
    directly backed by `tiger-core` (`AsyncEngineHost` + `TGRLM06` 5-gram + `TGRNN03` Stage-2
    neural reranker).
  - Removed all upstream Pinyin/Wubi/OpenCC dictionary assets, `src/anyFile/`, cloud sync,
    LAN transfer, and online update-check modules and permissions (`INTERNET`,
    `CHANGE_WIFI_MULTICAST_STATE`, `ACCESS_NETWORK_STATE`, `POST_NOTIFICATIONS`,
    `FOREGROUND_SERVICE*`) so the APK is 100% offline.
  - Rebranded `applicationId` to `dev.tigerime.wind.android` and display names to
    `虎码整句输入法` (`Tiger Mixed IME`) so it installs cleanly side-by-side without colliding
    with upstream WindInputAndroid or legacy `platform/android/`.
  - Added Android 15+ 16 KB page-alignment packaging (`useLegacyPackaging = false`) and
    uncompressed `mmap`-ready asset rules (`tigerdict`, `bin`, `tgrnn`, `tsv`).

> 本 Android 前端壳基于清风输入法 Android 版 (WindInputAndroid, MPL-2.0) 二次开发，
> 后端完全由纯 Rust 的 `tiger-mixed-ime` (`tiger-core`) 引擎驱动，为非官方分支，
> 与原项目及其作者无关。
