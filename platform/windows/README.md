# tiger-mixed-ime — Windows Native Shell (TSF + Direct2D)

Standalone Windows Cargo workspace for `tiger-mixed-ime`:

- [`tiger-tsf`](tiger-tsf/): Pure-Rust TSF COM DLL (`tiger_tsf.dll`) talking to `tiger-mixed-ime-daemon` over `\\.\pipe\tiger-mixed-ime`.
- [`tiger-candwin`](tiger-candwin/): Non-activating Win32/Direct2D/DirectWrite candidate popup plus the `render-helper` preview binary.
- [`installer`](installer/): Inno Setup script (`tiger-mixed-ime.iss`) and portable `install.bat` / `uninstall.bat`.

## Build

```powershell
cargo build --release --bin tiger-mixed-ime-daemon
cargo build --manifest-path platform/windows/Cargo.toml --release
```

Cross-check from macOS / Linux:

```bash
rustup target add x86_64-pc-windows-gnu
cargo check --manifest-path platform/windows/Cargo.toml --target x86_64-pc-windows-gnu
```

## Install & Run

- **Portable**: Copy `tiger_tsf.dll`, `tiger-mixed-ime-daemon.exe`, `data\`, `install.bat`, and `uninstall.bat` into a directory and run `install.bat` from an elevated Command Prompt.
- **Inno Setup**: Build with `iscc /DAppVersion=0.1.0 platform\windows\installer\tiger-mixed-ime.iss`, or bundle a specific model tier with `/DVariantSuffix=-20l /DModelSourceDir=<dir-with-1-bin-and-1-tgrnn>` (which also clears previous bundled `{app}\data\*.bin` / `*.tgrnn` via `[InstallDelete]` on tier upgrades). Upgrades stop any running daemon cleanly and preserve `%LOCALAPPDATA%\tiger-mixed-ime\`.

Switch input method with `Win + Space` and select **tiger-mixed-ime**.

To enable 5-gram (`TGRLM06` / `TGRLM05` / `TGRLM04`) and Stage-2 neural reranking (`TGRNN03` / `TGRNN02`), drop `.bin` / `.tgrnn` models from [`p0ny/tiger-mixed-ime`](https://huggingface.co/p0ny/tiger-mixed-ime) into `%LOCALAPPDATA%\tiger-mixed-ime\models\` and reload from the system tray menu or `http://127.0.0.1:4399`.

## Candidate Window Preview

```powershell
cargo run --manifest-path platform/windows/Cargo.toml --bin render-helper
cargo run --manifest-path platform/windows/Cargo.toml --bin render-helper -- --light
```

## Uninstall

- **Inno Setup**: Uninstall via *Windows Settings → Apps → tiger-mixed-ime*.
- **Portable**: Run `uninstall.bat` from an elevated Command Prompt.
