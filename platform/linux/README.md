# tiger-mixed-ime — Linux Fcitx5 Addon

C++17 Fcitx5 `InputMethodEngineV2` frontend talking to `tiger-mixed-ime-daemon` over `$XDG_RUNTIME_DIR/tiger-mixed-ime.sock` (`tiger-ipc` 4-byte LE length-prefixed JSON).

## Prerequisites

- **Debian / Ubuntu**: `sudo apt install cmake g++ pkg-config fcitx5 libfcitx5core-dev libfcitx5utils-dev fcitx5-config-qt`
- **Arch Linux**: `sudo pacman -S cmake gcc fcitx5 fcitx5-configtool`
- **Fedora**: `sudo dnf install cmake gcc-c++ fcitx5 fcitx5-devel fcitx5-configtool`

## Build & Install

```bash
cargo build --release --bin tiger-mixed-ime-daemon
install -Dm755 target/release/tiger-mixed-ime-daemon ~/.local/bin/tiger-mixed-ime-daemon

cd platform/linux/fcitx5
./install.sh --user   # or --system

systemctl --user daemon-reload
systemctl --user enable --now tiger-mixed-ime-daemon.service
fcitx5 -r -d
```

Add **tiger-mixed-ime** under Chinese (`zh_CN`) in `fcitx5-configtool`.

## Uninstall

```bash
cd platform/linux/fcitx5
./uninstall.sh --user --remove-service
```

## Unit Tests

```bash
cmake -S platform/linux/fcitx5 -B /tmp/tiger-fcitx5-build -DBUILD_FCITX5_ADDON=OFF -DBUILD_TESTING=ON
cmake --build /tmp/tiger-fcitx5-build
ctest --test-dir /tmp/tiger-fcitx5-build --output-on-failure
```
