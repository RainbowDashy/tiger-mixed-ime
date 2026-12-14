# Third-Party Notice & Attribution

The frontend shell, IPC bridge, theme engine, and candidate/overlay rendering
crates under `platform/wind/` are adapted from the open-source **WindInput**
(清风输入法, <https://github.com/huanfeng/WindInput>) project:

- Original copyright: `Copyright © 2025-2026 huanfeng`
- License: **GNU General Public License v3.0 (GPL-3.0-only)** (full text in [LICENSE](LICENSE))
- Modified: `2026-12-14` for `tiger-mixed-ime` (pruned unused upstream engine/config
  crates down to the 7 pure bridge/theme/UI crates, adapted to drive `tiger-core`
  via `tiger-wind-service`, isolated macOS/Windows/Linux bundle/CLSID/pipe/socket/SHM
  identifiers, hardened UDS/Named Pipe permissions & UID-scoped SHM seqlocks, removed
  `CMD_SHELL_EXEC`, replaced macOS icons with original `虎` assets, and removed upstream
  WindInput brand icons from `wind_tsf` / `wind_linux`).

> 本前端壳基于清风输入法 (WindInput) 的开源前端子集二次开发，用于驱动 `tiger-mixed-ime`
> 后端引擎，为非官方分支，与原项目及其作者无关。

In accordance with GPL-3.0 §5 and WindInput's `BRANDING.md`:

- Project name, macOS Bundle ID (`dev.tigerime.inputmethod.TigerMixedIME`),
  Windows TSF CLSIDs & Named Pipes (`\\.\pipe\tiger_wind`, `Local\TigerIME_SHM`),
  Linux Fcitx5 addon name (`tigerime`), and Unix IPC socket/SHM paths
  (`TigerMixedIME` / `/TigerIME.<uid>`) are changed to avoid any confusion or
  runtime collision with upstream WindInput.
- Upstream WindInput brand icons ("风" logo) are removed and replaced with
  original Tiger (`虎`) assets on macOS.
- All modified vendored source files carry prominent dated modification notices,
  and original copyright notices + the full GPL-3.0 `LICENSE` text are preserved
  in both source trees and binary bundles.
