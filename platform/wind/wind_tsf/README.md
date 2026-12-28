# `wind_tsf` — Windows TSF Core DLL for `tiger-mixed-ime`

> Modified 2026-12-14 for tiger-mixed-ime: updated runtime identities, service executable,
> named pipes, SHM/Event names, CLSIDs, build instructions, and portable C++ test steps.

Windows Text Services Framework (TSF) C++17 DLL (`wind_tsf.dll` / `wind_tsf_x86.dll`) adapted
from [WindInput](https://github.com/huanfeng/WindInput) (`GPL-3.0-only`), communicating with
the pure-safe-Rust `tiger-wind-service.exe` (`tiger-core` + `wind-ui`).

## Runtime Identity (Isolated from WindInput)

All COM CLSIDs, registry keys, named pipes, shared memory objects, window classes, and log
directories are scoped to `TigerMixedIME` (`TigerMixedIMEDev` when built with
`-DWIND_DEV_VARIANT`) so `tiger-mixed-ime` can coexist cleanly with an existing WindInput
installation:

| Component | Release (`TigerMixedIME`) | Dev (`WIND_DEV_VARIANT`) |
| --- | --- | --- |
| Display Name | `虎码整句输入法` | `虎码整句输入法 (开发版)` |
| COM CLSID (`c_clsidTextService`) | `{74696730-8B4E-4C1D-A5E9-3F2A81D6C400}` | `{746967D0-8B4E-4C1D-A5E9-3F2A81D6C400}` |
| Profile GUID (`c_guidProfile`) | `{74696731-8B4E-4C1D-A5E9-3F2A81D6C401}` | `{746967D1-8B4E-4C1D-A5E9-3F2A81D6C401}` |
| Registry Key (64-bit view) | `HKLM\Software\TigerMixedIME` | `HKLM\Software\TigerMixedIMEDev` |
| Service Executable | `tiger-wind-service.exe` | `tiger-wind-service.exe --dev` |
| Main Request Pipe | `\\.\pipe\tiger_wind_<SID>` | `\\.\pipe\tiger_wind_dev_<SID>` |
| Async Push Pipe | `\\.\pipe\tiger_wind_push_<SID>` | `\\.\pipe\tiger_wind_push_dev_<SID>` |
| Host-Render SHM / Event | `Local\TigerIME_SHM*` / `Local\TigerIME_EVT*` | `Local\TigerIME_SHM_dev*` / `Local\TigerIME_EVT_dev*` |
| Language-Bar Icon SHM | `Local\TigerIME_IconShm_v1` | `Local\TigerIME_IconShm_v1_dev` |
| Log Directory (installed) | `%LOCALAPPDATA%\TigerMixedIME\logs\tsf_log\` | `%LOCALAPPDATA%\TigerMixedIMEDev\logs\tsf_log\` |
| Log Directory (portable) | `<InstallDir>\localdata\logs\tsf_log\` | `<InstallDir>\localdata\logs\tsf_log\` |

## Features

- Implements `ITfTextInputProcessorEx`, `ITfThreadMgrEventSink`, `ITfKeyEventSink`,
  `ITfDisplayAttributeProvider`, `ITfLangBarItemButton`, and `ITfCandidateListUIElement`.
- Reads pre-rendered multi-DPI light/dark taskbar icons (`虎` / `英` / `繁`) from
  `Local\TigerIME_IconShm_v1[_dev]` via `IconShmReader.cpp` (with automatic loading-indicator
  fallback before `tiger-wind-service.exe` starts).
- Supports Windows 10/11 AppContainer / UWP / Start Menu Search (`SearchHost.exe`,
  `StartMenuExperienceHost.exe`, `TextInputHost.exe`, `LockApp.exe`) via in-band host-rendered
  frames (`Local\TigerIME_SHM*` / `Local\TigerIME_EVT*`).
- Auto-starts `tiger-wind-service.exe` (which runs `tiger-core` with Tiger + Mohu ZRM dual
  schemes, scheme-isolated fast phrases, and Windows floating toolbar hidden by default) with
  `InstallDir` as `lpCurrentDirectory` (passing `--dev` in dev builds) unless
  `InstallerRunning = "1"` is set in `HKLM\Software\TigerMixedIME` or `stopped=1` is present in
  `portable_mode`.

## Building

### Windows Native (CMake + MSVC, Static `/MT` CRT)

Use the full Windows build script (recommended — builds `tiger-wind-service.exe`, `wind_tsf.dll`,
`wind_tsf_x86.dll`, `core.tigerdict`, Inno Setup installer, and portable ZIP):

```powershell
.\platform\wind\scripts\build_windows.ps1
```

Or build the DLLs directly with CMake (Visual Studio 2019/2022 C++ Desktop workload):

```powershell
# x64 -> wind_tsf.dll
cmake -S platform/wind/wind_tsf -B build/tsf-x64 -A x64 -DWIND_TSF_OUTPUT_DIR=$PWD/build/out
cmake --build build/tsf-x64 --config Release

# Win32 (x86) -> wind_tsf_x86.dll (for 32-bit Windows apps)
cmake -S platform/wind/wind_tsf -B build/tsf-x86 -A Win32 -DWIND_TSF_OUTPUT_DIR=$PWD/build/out
cmake --build build/tsf-x86 --config Release
```

Pass `-DWIND_DEV_VARIANT=ON` for side-by-side dev builds (`wind_tsf_dev.dll` / `wind_tsf_x86_dev.dll`).

### Cross-Compilation (Linux/macOS via `clang` + `cargo-xwin` SDK)

```bash
make -C platform/wind/wind_tsf                # x64 -> build/wind_tsf.dll
make -C platform/wind/wind_tsf x86            # x86 -> build/wind_tsf_x86.dll
make -C platform/wind/wind_tsf DEV_VARIANT=1  # dev -> build_dev/wind_tsf_dev.dll
```

## Portable C++ Policy Unit Tests

The pure C++17 policy headers under `include/` have zero Win32 dependencies and compile/run
natively on macOS, Linux, and Windows:

```bash
for src in platform/wind/wind_tsf/tests/*.cpp; do
  clang++ -std=c++17 -Wall -Wextra -Iplatform/wind/wind_tsf/include "$src" -o /tmp/tsf_test && /tmp/tsf_test
done
rm -f /tmp/tsf_test
```

## Registration & AppContainer Permissions

Admin privileges are required to register the COM/TSF DLLs and grant UWP/AppContainer read
access:

```batch
icacls "%INSTALL_DIR%" /grant "*S-1-15-2-1:(OI)(CI)(RX)" /grant "*S-1-15-2-2:(OI)(CI)(RX)" /T /Q
%SystemRoot%\System32\regsvr32.exe /s "%INSTALL_DIR%\wind_tsf.dll"
%SystemRoot%\SysWOW64\regsvr32.exe /s "%INSTALL_DIR%\wind_tsf_x86.dll"
```

See `platform/wind/installer/windows/` (`tiger-mixed-ime-wind.iss`, `install.bat`,
`uninstall.bat`) for complete installation, locked-DLL upgrade, and uninstall workflows.
