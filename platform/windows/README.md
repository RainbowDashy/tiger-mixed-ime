# tiger-mixed-ime — Windows Native Shell (TSF + Direct2D)

This directory contains the standalone Windows Cargo workspace for `tiger-mixed-ime`:

- [`tiger-tsf`](tiger-tsf/): Pure-Rust Windows Text Services Framework (TSF) COM DLL (`tiger_tsf.dll`) communicating with `tiger-mixed-ime-daemon` over the Named Pipe `\\.\pipe\tiger-mixed-ime`.
- [`tiger-candwin`](tiger-candwin/): Non-activating Win32/Direct2D/DirectWrite candidate popup (`WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST`) plus the standalone `render-helper` preview tool.
- [`installer`](installer/): Inno Setup installer script (`tiger-mixed-ime.iss`) and portable `install.bat` / `uninstall.bat`.

> `platform/windows/Cargo.toml` is intentionally an independent Cargo workspace so root `cargo test --workspace` continues to run cleanly on macOS and Linux.

---

## 1. Build

### Native Windows (`x86_64-pc-windows-msvc`)

```powershell
# 1. Build tiger-mixed-ime-daemon from the repo root
cargo build --release --bin tiger-mixed-ime-daemon

# 2. Build tiger_tsf.dll and render-helper.exe from platform/windows
cargo build --manifest-path platform/windows/Cargo.toml --release
```

Artifacts:
- `target\release\tiger-mixed-ime-daemon.exe`
- `platform\windows\target\release\tiger_tsf.dll`
- `platform\windows\target\release\render-helper.exe`

### Cross-Check from macOS / Linux (`x86_64-pc-windows-gnu`)

```bash
rustup target add x86_64-pc-windows-gnu
cargo check --manifest-path platform/windows/Cargo.toml --target x86_64-pc-windows-gnu
```

---

## 2. Register & Run

### Option A: Portable Install (Developer / Zip)

Copy `tiger_tsf.dll`, `tiger-mixed-ime-daemon.exe`, `data\`, `install.bat`, and `uninstall.bat` into a folder, then run from an elevated Command Prompt:

```cmd
install.bat
```

This runs `regsvr32 /s tiger_tsf.dll` (writing the COM CLSID, registering the `zh-CN` `0x0804` TSF profile + keyboard categories, and enabling it via `input.dll!InstallLayoutOrTip`) and starts `tiger-mixed-ime-daemon.exe`.

Switch input method with `Win + Space` and select **tiger-mixed-ime**.

### Option B: Inno Setup Installer

```cmd
iscc /DAppVersion=0.1.0 platform\windows\installer\tiger-mixed-ime.iss
```

Upgrades stop any running `tiger-mixed-ime-daemon.exe` cleanly and preserve `%LOCALAPPDATA%\tiger-mixed-ime\user_habits.db`, `config.json`, and `models\`.

### Optional High-Accuracy Models

By default, the engine runs with the built-in 3-gram model in `data\`. To enable 5-gram (`TGRLM04`) and Stage-2 neural reranking (`TGRNN02`) without writing into `Program Files`, drop model binaries from [`p0ny/tiger-mixed-ime`](https://huggingface.co/p0ny/tiger-mixed-ime) (e.g. `tiger-fivegram-trie35m.bin` and `tiger-qwen-bpe-8l.tgrnn`) into:

```text
%LOCALAPPDATA%\tiger-mixed-ime\models\
```

Then click **Reload Engine & Models (热重载引擎与模型)** from the system tray icon (or in Settings at `http://127.0.0.1:4399`) to load them live without restarting `tiger-mixed-ime-daemon.exe`. Release builds of `tiger-mixed-ime-daemon.exe` run silently in the system tray (no console window), persist global settings in `%LOCALAPPDATA%\tiger-mixed-ime\config.json` across all active TSF windows, and grant AppContainer (`S-1-15-2-1` / `S-1-15-2-2`) Low-Integrity access on `\\.\pipe\tiger-mixed-ime` so Win11 Notepad, Windows Search, and sandboxed apps work out of the box.

---

## 3. Debugging

### Candidate Window Preview (`render-helper`)

Iterate on candidate window layout, typography, span colors, and badges without registering the TSF DLL:

```powershell
# Dark theme (default)
cargo run --manifest-path platform/windows/Cargo.toml --bin render-helper

# Light theme
cargo run --manifest-path platform/windows/Cargo.toml --bin render-helper -- --light
```

`render-helper` opens a live Direct2D popup pre-populated with a mixed Tiger + English snapshot (`我用虎码写 Rust 代码`).

### Daemon & Settings UI

Start `tiger-mixed-ime-daemon.exe` in a terminal to watch IPC logs and open the local Settings / Sandbox UI:

```powershell
.\target\release\tiger-mixed-ime-daemon.exe
# Open http://127.0.0.1:4399 in your browser
```

If `tiger-mixed-ime-daemon.exe` is stopped while `tiger_tsf.dll` is active, `DaemonBridge` fails fast with a 2-second reconnect cooldown and passes all keystrokes through to the host app without blocking or crashing.

---

## 4. Uninstall

- **Inno Setup**: Uninstall via *Windows Settings → Apps → tiger-mixed-ime*.
- **Portable**: Run `uninstall.bat` (or `regsvr32 /u /s tiger_tsf.dll`) from an elevated Command Prompt.

Personal learning data at `%LOCALAPPDATA%\tiger-mixed-ime\` (`user_habits.db`, `config.json`) is preserved on uninstall; delete that folder manually if you want a complete reset.
