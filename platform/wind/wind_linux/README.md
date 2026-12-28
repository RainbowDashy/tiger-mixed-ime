# `wind_linux` — Linux Fcitx5 Addon for `tiger-mixed-ime`

[Fcitx5](https://fcitx-im.org) C++17/C++20 frontend addon (`libwindinput.so`, display name
`Tiger Mixed IME` / `虎码整句输入法`) adapted from [WindInput](https://github.com/huanfeng/WindInput)
(`GPL-3.0-only`). Forwards keystrokes over Unix Domain Sockets to `tiger-wind-service`
(`--features linux-host`, backed by `tiger-core` + `wind-ui`) and renders candidate/overlay frames
from UID-scoped POSIX shared memory (`/TigerIME.<uid>` with acquire seqlock).

## Runtime Identity

Runtime directories, sockets, POSIX SHM, dynamic tray icons (`tigerime-lbl-[dev-]*`), and the
`tiger-wind-service` binary are isolated from upstream WindInput. Note that the Fcitx5 addon install
paths (`libwindinput.so`, `share/fcitx5/{addon,inputmethod}/windinput.conf`, `Icon=windinput`, and
GNOME extension `windinput-caret@windinput`) still use the `windinput` identifier and will collide
with an upstream WindInput Fcitx5 installation in the same prefix.

| Component | Default (`TigerMixedIME`) | Dev (`-DWIND_VARIANT_DEV=ON`) |
| :--- | :--- | :--- |
| Fcitx5 Addon / Library | `windinput` (`libwindinput.so`, Label `虎`) | `windinput` |
| Display Name | `Tiger Mixed IME` / `虎码整句输入法` | `Tiger Mixed IME` |
| Default Service Path | `/usr/lib/tiger-mixed-ime/tiger-wind-service` (`TIGER_WIND_SERVICE` override) | `TIGER_WIND_SERVICE` |
| Runtime Dir (`0700`) | `$XDG_RUNTIME_DIR/TigerMixedIME` (`TIGER_WIND_RUNTIME_DIR` override; `/tmp/tiger_wind-<euid>` fallback) | `$XDG_RUNTIME_DIR/TigerMixedIMEDev` (`/tmp/tiger_wind_dev-<euid>` fallback) |
| Sockets | `<runtimeDir>/bridge.sock`, `<runtimeDir>/bridge_push.sock` | `<runtimeDir>/bridge.sock`, `<runtimeDir>/bridge_push.sock` |
| POSIX SHM Base | `/TigerIME.<euid>` (`_DEC` / `_TIP` / `_STS` / `_TST` / `_TB` / `_SKB` / `_MN<k>`) | `/TigerIMEDev.<euid>` |

## Build and Test

Dependencies for building the Fcitx5 addon: Fcitx5 5.x dev packages (`libfcitx5core-dev`,
`libfcitx5utils-dev`, `libfcitx5config-dev`), `libxcb1-dev`, `libxcb-shape0-dev`,
`libxcb-randr0-dev`, CMake >= 3.16, and a C++17 compiler (newer Fcitx5 headers such as Arch 5.1.23+
auto-upgrade the addon target to C++20). Wayland candidate popups additionally use
`libwayland-client` + `wayland-scanner`, and GNOME Wayland caret compensation uses `libglib2.0-dev`
(`gio-2.0`).

From the repository root:

```bash
# 1. Portable C++17 unit tests (no Fcitx5 or CMake required)
make -C platform/wind/wind_linux test

# 2. Build the Fcitx5 addon + CTest unit tests (pass -DWIND_BUILD_ADDON=OFF for logic-only build)
cmake -S platform/wind/wind_linux -B platform/wind/wind_linux/build -G Ninja
cmake --build platform/wind/wind_linux/build
ctest --test-dir platform/wind/wind_linux/build --output-on-failure
# Install addon into /usr (requires root) or ~/.local with FCITX_ADDON_DIRS
cmake --install platform/wind/wind_linux/build --prefix /usr

# 3. Build the Rust service with the Linux external-host presenter
cargo build --manifest-path platform/wind/Cargo.toml --release -p tiger-wind-service --features linux-host
```

## Known Desktop / Wayland Notes

- **GNOME (Wayland)**: GNOME lacks `zwp_input_method_v2`; Wayland native apps obtain caret origins
  via the bundled Shell extensions `windinput-caret@windinput` (Shell 45–51) or
  `windinput-caret-legacy@windinput` (Shell 42–44). See
  [`gnome-shell-extension/README.md`](gnome-shell-extension/README.md).
- **KDE Plasma (Wayland)**: Select **Fcitx 5** under *System Settings -> Keyboard -> Virtual
  Keyboard* and re-login so KWin exposes `input-method-v1` to Fcitx5.
- **Wayland Sessions (KDE / niri / etc.)**: Follow Fcitx5's recommendation and do **not** export
  `QT_IM_MODULE` / `GTK_IM_MODULE` globally; forcing D-Bus frontends bypasses `wayland_v2` popups
  and falls back to X11 coordinates.
- **Shift Tap Toggle**: Fcitx5's default `AltTriggerKeys` captures Left Shift before engines see it;
  `WindEngine::claimShiftTap` intercepts clean Shift taps in `PreInputMethod` so ZH/EN toggle works
  out of the box.

See [`AGENTS.md`](AGENTS.md) for protocol, SHM seqlock, X11/Wayland overlay, and key-synthesis
invariants, and [`../README.md`](../README.md) for the cross-platform `platform/wind` overview.
