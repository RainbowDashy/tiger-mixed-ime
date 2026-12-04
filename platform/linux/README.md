# Tiger Mixed IME (虎码混输) — Linux Fcitx5 Addon

Thin C++17 Fcitx5 `InputMethodEngineV2` frontend that communicates with `tiger-daemon` over a POSIX Unix domain socket using the 4-byte little-endian length-prefixed JSON protocol (`tiger-ipc`).

- **Zero third-party JSON or network dependencies**: requires only standard C++17, POSIX sockets, and `Fcitx5Core` development headers.
- **Per-InputContext sessions**: passes `ic->program()` as `app_id` for per-application English/Chinese priors and tears down sessions on context destruction.
- **Surrounding text sync**: sends left-of-cursor text via `sync_context` when `CapabilityFlag::SurroundingText` is available.
- **Password / shortcut safety**: passes through `Ctrl`/`Alt`/`Super` shortcuts and `CapabilityFlag::Password` (`secure_input = true`) fields directly without buffering or learning.
- **Chime-style preedit**: renders frozen vs. active spans using `TextFormatFlag::None` vs. `TextFormatFlag::Underline` and exposes `#1..#8` candidates with inline comments.

---

## 1. Prerequisites

### Debian / Ubuntu
```bash
sudo apt install cmake g++ pkg-config fcitx5 libfcitx5core-dev libfcitx5utils-dev fcitx5-config-qt
```

### Arch Linux
```bash
sudo pacman -S cmake gcc fcitx5 fcitx5-configtool
```

### Fedora
```bash
sudo dnf install cmake gcc-c++ fcitx5 fcitx5-devel fcitx5-configtool
```

---

## 2. Build & Install `tiger-daemon`

From the repository root:

```bash
cargo build --release -p tiger-daemon
install -Dm755 target/release/tiger-daemon ~/.local/bin/tiger-daemon
```

By default, `tiger-daemon` listens on `$XDG_RUNTIME_DIR/tiger-ime.sock` (or `/tmp/tiger-ime.sock` if `XDG_RUNTIME_DIR` is unset) with `0600` permissions.

---

## 3. Build & Install the Fcitx5 Addon

### User-level install (`~/.local`, recommended)
```bash
cd platform/linux/fcitx5
./install.sh --user
```

### System-level install (`/usr`)
```bash
cd platform/linux/fcitx5
./install.sh --system
```

### Uninstall
```bash
cd platform/linux/fcitx5
./uninstall.sh --user           # or --system
./uninstall.sh --user --remove-service
```

---

## 4. Systemd User Service Setup

`install.sh` copies `systemd/tiger-daemon.service` to `~/.config/systemd/user/tiger-daemon.service`.

Enable and start the daemon:
```bash
systemctl --user daemon-reload
systemctl --user enable --now tiger-daemon.service
systemctl --user status tiger-daemon.service
```

Inspect logs if needed:
```bash
journalctl --user -u tiger-daemon.service -f
```

---

## 5. Configure Fcitx5

1. Restart Fcitx5 so it discovers `tiger-mixed.so` and `tiger-mixed.conf`:
   ```bash
   fcitx5 -r -d
   ```
2. Open **Fcitx5 Configuration** (`fcitx5-configtool`), search for **Tiger Mixed (虎码混输)** under Chinese (`zh_CN`), and add it to your active input method group.
3. Ensure your desktop session exports the standard Fcitx5 environment variables (if not already managed by your compositor/Wayland IME protocol):
   ```bash
   export GTK_IM_MODULE=fcitx
   export QT_IM_MODULE=fcitx
   export XMODIFIERS=@im=fcitx
   ```

> **Graceful fallback**: If `tiger-daemon` is stopped or restarting, the addon passes keystrokes through cleanly and automatically reconnects & recreates sessions as soon as the daemon comes back online.

---

## 6. Running the Standalone C++17 IPC Unit Tests

The IPC client (`src/ipc_client.cpp`) has zero Fcitx5 dependencies and can be tested directly on Linux or macOS:

```bash
cd platform/linux/fcitx5
clang++ -std=c++17 -Wall -Wextra -Werror -pthread \
    -Isrc src/ipc_client.cpp tests/test_ipc_client.cpp -o /tmp/test_ipc_client
/tmp/test_ipc_client
rm -f /tmp/test_ipc_client
```

Or via CMake/CTest (without needing Fcitx5 headers):
```bash
cmake -S platform/linux/fcitx5 -B /tmp/build-tiger-ipc-test \
    -DBUILD_FCITX5_ADDON=OFF -DBUILD_TESTING=ON
cmake --build /tmp/build-tiger-ipc-test
ctest --test-dir /tmp/build-tiger-ipc-test --output-on-failure
```
