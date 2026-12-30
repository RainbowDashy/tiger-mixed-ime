# Repository Cleanup & Slimming Plan (`-50% LOC`)

This specification records the full-repository slimming plan for `tiger-mixed-ime` (**Plan 1: `311,274 → ~153,000` code LOC, ≈ `-50%`**), eliminating inherited WindInput dead UI/skin infrastructure, retired pre-`TGRLM06`/`TGRNN03` model stacks, archived offline Colab training code, local HTTP sandbox duplication, Wave 1–4C defensive boilerplate, and redundant test scaffolding—without regressing active four-platform typing, Smart Amend, Diff Highlight, Pin/Hide, or Cloudflare Pages WASM deployment.

## 1. Historical Archive & Recovery Tag

All pre-cleanup code has been permanently preserved in the pushed Git tag **`archive/pre-cleanup-817b426`** (pointing to commit `817b426`):

- Offline Colab training, distillation, 5-gram building, and teacher-ceiling scripts (`tools/colab_*.py`, `tools/tgrnn01_common.py`, `tools/tgrnn02_common.py`, `tools/colab_common.py`) and notebooks (`colab/*.ipynb`).
- Legacy model format implementations (`TCSKNM03`, `TGRLM04`, `TGRLM05`, `TGRNN01`, `TGRNN02`).
- Retired local HTTP sandbox (`crates/tiger-server/`).
- Original WindInput desktop/mobile UI widgets, custom skin/theme engines, and platform shims.

To inspect or check out archived training scripts at any time:

```bash
git checkout archive/pre-cleanup-817b426 -- tools/ colab/
```

Pre-built runtime binaries (`TGRLM06` / `TGRNN03`) remain hosted and versioned on Hugging Face [`p0ny/tiger-mixed-ime`](https://huggingface.co/p0ny/tiger-mixed-ime).

---

## 2. Baseline & Wave Summary (Wave C1 – Wave C6)

| Wave | Scope | Primary Targets | Target Net Reduction |
| :--- | :--- | :--- | :---: |
| **Wave C1** | **Spec, Offline Tools & Local Sandbox** | Add `docs/CLEANUP_PLAN.md`; archive & delete 11 offline Colab/training scripts in `tools/` + `colab/`; inline minimal helpers into active data builders; retire `crates/tiger-server/`, move Pages static assets (`index.html`, `logo-icon.png`, `favicon.png`) to `web/`, strip obsolete port-4399 HTTP client from `tiger-cli`, clean legacy model fallbacks in `tools/build_pages_site.sh`. | **`~17,500–18,500 LOC`** |
| **Wave C2** | **Windows TSF Slimming** | Delete 13 dead policy headers + 13 CTest suites, dead `KeyEventSink`/`IPCClient`/`LangBar`/`Register`/`HotkeyManager`/`forwarder` paths, and 3 spinning zombie subsystems (`_HotkeyWndProc` 500ms polling, `CMD_INPUT_STATS`, `CMD_UIELEMENT_QUERY`); slim `TextService.cpp`, `KeyEventSink.cpp`, `IPCClient.cpp`, `LangBarItemButton.cpp`, `FileLogger.cpp`, `HostWindow.cpp`. | **`~14,860 LOC`** |
| **Wave C3** | **Android Kotlin/Compose & Dead Assets** | Delete dead settings/migration/T9/`AssocHold` code, broken `DictStats`, and multi-engine `Scheme*` UI; remove `~14,460` dead asset lines (`assets/data/emoji/*`, 201/253 unused `settings_manifest.toml` keys, `t9.toml`, unused licenses); replace dynamic TOML settings with static Compose screens, trim non-core peripheral editors/sub-panels, clean obsolete UniFFI stubs in `crates/wind-android`, and regenerate `wind_android.kt`. | **`~14,951` code LOC** *(+ `~14.5k` dead asset lines & `~2.5k` UniFFI regen)* |
| **Wave C4A** | **Wind Dead Code, Skins, Theme Engine & macOS/Linux Dead Paths** | Delete 100% dead `wind-ui`/`wind-ui-types`/`wind-scene` widgets (desktop soft keyboard, tooltip, status tip, diag HUD, caret overlay, screenshot, tray icon, ext panel, auto-hide, preview, global hotkey/input source, disabled Windows toolbar) and `wind-keys` (86.5% dead); remove WindInput shaped-skin/image-cache/animation engine, rotated/upright/grid layout & template styling, golden snapshots, and replace TOML `wind-theme` with a static 5-theme table; purge `wind_macos` & `wind_linux` dead channels (`KeySynth`, `SettingsLauncher`, `DesktopMotion`, `UICmdCodec`, `WindInputDemo`/`Smoke`, broken `nix/`). | **`~47,000+ LOC`** *(+ `~10.6k` goldens/nix)* |
| **Wave C4B** | **Linux Fcitx5 Native UI & Desktop In-Place Slimming** | Return `wind_linux` to Fcitx5 native `InputPanel`/`CandidateList` UI (retiring custom Wayland/X11 compositor panels + Rust `linux-host` FreeType/HarfBuzz/Fontconfig software text stack); slim desktop `wind-scene`/`wind-ui` (`candidate_window.rs`, `view.rs`, `dwrite.rs`, `candidate/mod.rs`, `manager_macos.rs`, `popup_menu.rs`) in place from generic flexbox scene tree to focused candidate/preedit/menu/toast renderer. | **`~18,400 LOC`** |
| **Wave C5** | **Core/Store Legacy Formats, Wave 1–4C Defensive Debt & Test Matrix** | Retire `TCSKNM03`/`TGRLM04`/`TGRLM05` in `fivegram.rs` (`TGRLM06`-only) and `TGRNN01`/`TGRNN02`/Int8/Int4G64/SNLM in `neural.rs` (`TGRNN03`-only); migrate external test fixtures to shared `build_deterministic_tgrnn03` & `build_custom_tgrlm06` helpers; clean `decoder.rs`/`lm.rs`/`learning.rs`/`tiger-store` dead code, non-CAS Undo, legacy SQLite v1–v5 migrations & `.tigersync` v1–v2 shims; resolve Wave 1–4C defensive debt at root cause and parameterize duplicate regression tests into concise matrices. | **`~25,000–35,000 LOC`** |
| **Wave C6** | **Shell Integration & CI Lock-in** | Reconcile cross-boundary packaging scripts (`platform/wind/scripts/*`), `.github/workflows/release.yml`, `AGENTS.md`, docs, `wind-bridge` sync RPC ack contracts, and UniFFI bindings; lock in full 4-platform + WASM CI green baseline. | **Consolidation & CI sign-off** |

> **Target Total**: `311,274 LOC` baseline → **`~153,000 LOC`** post-Wave C6 (`~-50.8%`), plus removal of `~27,000+` lines of dead non-code assets, historical render goldens, and unused UniFFI stubs, while dropping heavy transitive crates (`objc2*`, `dispatch2`, `chrono`, `image`, `resvg`, `core-graphics`, `fontconfig`/`rustybuzz`/`swash`).

---

## 3. Active `tools/` & `web/` Ownership Contract (Wave C1)

### Kept Active `tools/` Scripts (Hard CI / Data / Pages Dependencies)

| Script | Role & Dependency |
| :--- | :--- |
| `tools/ci_release_assets.py` | **CI critical** — invoked 9× by `.github/workflows/release.yml` for atomic release asset staging/verification/cleanup. |
| `tools/build_pages_site.sh` | Builds the Cloudflare Pages WASM bundle (`pages-dist/`, strict `< 25 MiB` per file) from `web/` + `TGRLM06`/`TGRNN03`. |
| `tools/build_data.py` | Builds `data/en_lexicon.tsv`, `data/packs/developer/*`, and `data/demo_sentences.json` (standalone stdlib). |
| `tools/build_companion_data.py` | Builds `data/tiger_roots.tsv`, `data/pinyin_lookup.tsv`, and `data/quick_symbols.tsv` (standalone stdlib). |
| `tools/build_mohu_zrm_dict.py` | Builds `data/mohu_zrm.dict.yaml` from local Rime Mohu ZRM sources. |
| `tools/build_mohu_zrm_fast_phrases.py` | Builds `data/mohu_zrm_fast_phrases.tsv`. |
| `tools/gen_fast_phrases.py` | Builds Tiger `data/fast_phrases.tsv`. |
| `tools/fetch_external_benchmarks.py` | Fetches blind external evaluation suites into `benchmarks/external/`. |
| `tools/distill_builtin_lm.py` | Distills 7-column KN `data/zh_lm.tsv` (`U`/`B`/`T`/`W`/`X`) (standalone stdlib). |

### Retired & Relocated Assets

- **Deleted in Wave C1**: `tools/tgrnn01_common.py`, `tools/colab_train_tiger_micro.py`, `tools/colab_train_tiger_micro_tpu.py`, `tools/colab_train_tgrnn02_12l.py`, `tools/colab_train_tgrnn02_qwen06b.py`, `tools/colab_train_tgrnn02_qwen_bpe.py`, `tools/tgrnn02_common.py`, `tools/colab_train_tgrnn03.py`, `tools/colab_build_fivegram.py`, `tools/colab_eval_teacher_ceiling.py`, `tools/colab_common.py`, entire `colab/`, and entire `crates/tiger-server/` (including dead `static/settings.html`).
- **Relocated to `web/`**: `web/index.html`, `web/logo-icon.png`, `web/favicon.png` (alongside `web/worker.js` and `web/_headers`) as the single source of truth for the Cloudflare Pages WASM site.

---

## 4. Mandatory CI & Product Red Lines (Must Never Be Violated)

Every wave (C1–C6) must preserve the following invariants:

1. **Android FUTO Swipe (`2,310 LOC` + native `.so` + model assets)**:
   - Keep `platform/wind/wind_android/app/src/main/java/com/windinput/ime/swipe/`, `org/futo/ml/inference/SwipeDecoder.kt`, `app/src/main/cpp/` (`verify-linux` compiles and runs `test_swipe_trie.cpp` under ASan/UBSan), `app/proguard-rules.pro` JNI rules, all 9 `assets/engine/futo-swipe/*` files, and 16 KB page-aligned `libtiger_swipe_trie.so` / `libswipe_jni.so` / `libc++_shared.so` checked by `build-android`.
2. **`BinaryProtocol.h` / `protocol.rs` Wire Constants Frozen & Sync RPC Ack Guarantee**:
   - Freeze all ~85 `pub const` wire constants in `platform/wind/crates/wind-ipc/src/protocol.rs` and `platform/wind/wind_tsf/include/BinaryProtocol.h` (including `STATUS_*`, `CARET_SRC_*`, `TOGGLE_*`, `KEY_EVENT_MOD_*`, `sizeof(KeyPayload) == 20`, `DiagSnapshotHead == 64 B`, and `CMD_CANDIDATE_SKIN`). Remove only zero-caller codec functions—never renumber or delete wire constants.
   - In `wind-bridge/src/server.rs`, any synchronous blocking RPC still emitted by a native shell (`CMD_UIELEMENT_QUERY`, `CMD_FRONT_CONTEXT`, `CMD_PANEL_POINTER`) must return an empty payload or `ACK` rather than `None` so hosts never stall until timeout.
3. **Cross-Language On-Disk Regex Verification Tests**:
   - Keep cross-language disk-grep tests synchronized whenever touched in C4A/C4B/C6:
     - `wind_linux/tests/keysynth_test.cpp` parses `wind_macos/.../KeySynthesizer.swift` and `crates/wind-keys/src/{key_inject,keymap}.rs` directly from disk (remove `keysynth_test` atomically when deleting those files).
     - `wind_linux/tests/protocol_sync_test.cpp` regex-checks `protocol.rs`; `wind-ipc/src/protocol_tests.rs` and `wind-ipc/tests/toggle_bits_match_cpp.rs` regex-check `BinaryProtocol.h`.
     - `wind_linux/tests/host_ui_test.cpp` parses `wind-ui/src/tray_icon*.rs` and `wind-bridge/src/handler.rs` (`COMPOSITION_PLACEHOLDER`); `wind_linux/tests/bridge_test.cpp` parses `wind-bridge/src/endpoint*.rs`.
4. **Windows / macOS / Android Packaging & Runtime Contracts**:
   - **Windows**: Keep Inno Setup contract (`wind_tsf.dll` x64 + `wind_tsf_x86.dll` x86 `/MT`, `wind_tsf.def.in` 4 COM exports, `res/tiger_ime.ico` index 0, `HKLM64\Software\TigerMixedIME` + `InstallerGuard.h`, `portable_mode`, `TigerWindServiceCtrl` WAL-flush shutdown window, `SessionKeyPolicy`, UWP `CreateWindowInBand`, `IconShmReader`, and minimal `ITfUIElement`/`ITfFunctionProvider` shims for Chromium/QQNT).
   - **macOS**: Keep pure `CFRunLoop` driver for `system_theme_macos.rs` (extracted when deleting `global_hotkey_macos.rs`), `CMD_MODE_STATUS` push for `ModeStatusController`/`UnifiedMenuBuilder`, `manager_macos.rs` (`#[cfg(ext_presenter)]`), `OverlayHost`/`OverlayPanel`/`MenuCatcherPanel` (`OVERLAY_KIND_TOAST=3`, `MENU=4..9`), and `SmartPunctDigitTracker.swift`.
   - **Android**: Satisfy `build-android`'s `git diff --exit-code -- .../java/uniffi/` gate by regenerating `wind_android.kt` via `build_android.sh` whenever `#[uniffi::export]` changes; retain standalone `crates/wind-uniffi-bindgen`, `DeferredSession.kt` (ANR barrier), `SchemaDictsSection.kt`, and `MPL-2.0`/`FUTO-Model-Weights-1.0`/`GPL-3.0` notices.
   - **Core Tools & Pages**: Keep `tiger-cli dict-compile`, `tools/ci_release_assets.py`, and `tools/build_pages_site.sh` (`< 25 MiB` per file).
5. **`TGRCMP01` Companion Tables, 3-Gram `android_lite`, and Smart Amend / Diff / Pin-Hide Anchors**:
   - Keep `crates/tiger-store/src/companion.rs` `TGRCMP01` (embedded segment #24 of `core.tigerdict` v5 powering Tiger root breakdown, `` ` `` pinyin reverse lookup, and `;`/`/` quick symbols + UTC+8 macros across all platforms).
   - Keep all `!has_fivegram` 3-gram paths in `crates/tiger-core/src/decoder.rs` (hard-required by `android_lite` APK, `tiger-wasm` instant first-paint startup, `--no-fivegram` fallback, and unit tests).
   - Keep Smart Amend / Diff Highlight / Pin-Hide anchors (`span_runs::candidate_diff_runs`, `structured_preedit_view`, `stroke_dashed_rounded`, `paint_dotted_underline`, `wind-theme/src/span.rs::body_color`/`TextState`, `draw_runs`, and `popup_menu.rs`/`menu_host.rs`/`host_menu.rs`/`overlay_host.rs`).

---

## 5. Verification Gates per Wave

- **Rust workspace**: `cargo test --release` (with `#![forbid(unsafe_code)]` preserved across `crates/`).
- **Tools & Pages**: `python3 -m py_compile tools/*.py` and `bash -n tools/build_pages_site.sh`.
- **Platform shells (Waves C2–C4B & C6)**: Windows TSF CTest + Inno packaging, macOS `swift test` + `.app` bundle, Linux CTest + ASan/UBSan `test_swipe_trie`, Android `:app:testDebugUnitTest` + `:app:lintVitalRelease` + UniFFI binding diff check.
- **Model/decoder changes (Wave C5)**: Benchmark `sentence-bench` under `NOLEARN` across 3-gram and `TGRLM06` + `TGRNN03` regimes (`standard` & `2code`) with zero regression.

---

## 6. Actual Wave C1–C6 Execution Results & Final LOC Tally

All six cleanup waves completed on top of archive tag **`archive/pre-cleanup-817b426`** (`817b426`), exceeding the `-50%` code-LOC target (**`311,499 → 142,511` pure source LOC excluding generated `wind_android.kt` (`-54.2%`)**, **`313,487 → 144,020` including `.html` (`-54.1%`)**, **`326,533 → 153,445` across all tracked code files (`-53.0%`)**, `760 → 433` code files, and **`-200k+` total lines removed** across code, dead assets, and golden snapshots) while preserving every mandatory red line in §4:

| Wave | Commits | Measured Diff (`git diff --shortstat`) | Key Delivered Outcomes |
| :--- | :--- | :---: | :--- |
| **Wave C1** | `59159d8`, `d7709c8` | `34 files`, `+213 / -17,451` (**`-17,238`**) | Added `CLEANUP_PLAN.md`, archived & deleted 11 offline Colab/training scripts + `colab/`, retired `crates/tiger-server/`, relocated Pages assets to `web/`, stripped CLI HTTP client. |
| **Wave C3** | `4f200ae` | `167 files`, `+877 / -30,924` (**`-30,047`**) | Slimmed Android Kotlin/Compose settings & dead assets (`assets/data/emoji/*`, unused `settings_manifest.toml` keys, `t9.toml`, legacy multi-engine `Scheme*` UI) while keeping FUTO Swipe & UniFFI intact. |
| **Wave C2** | `1d5c342` | `57 files`, `+4,599 / -21,232` (**`-16,633`**) | Deleted 13 dead Windows TSF policy headers/tests, zombie `_HotkeyWndProc` polling, and legacy batch IPC; kept `SessionKeyPolicy`, UWP In-Band, x64+x86 COM, and Inno Setup contracts intact. |
| **Wave C4A** | `497c078` | `301 files`, `+3,022 / -86,712` (**`-83,690`**) | Purged dead desktop widgets/skins/animations/goldens, replaced TOML `wind-theme` with 5 static themes, trimmed `wind-keys`, and stripped macOS/Linux dead channels & broken `nix/`. |
| **Wave C4B** | `74fe498`, `3e1acf0`, `05230b6`, `eea3043` | `149 files`, `+5,234 / -30,795` (**`-25,561`**) | Returned `wind_linux` to Fcitx5 native `InputPanel`/`CandidateList`/`Menu` (unloading Rust `linux-host` FreeType/HarfBuzz/Fontconfig stack); slimmed `wind-scene`, `wind-ui`, and `wind_macos`; restored `ColorRun::slice` for CoreText. |
| **Wave C5** | `9317ca4`, `38a9946`, `c1dcf0c`, `187d86f`, `1266585` | `29 files`, `+13,069 / -37,161` (**`-24,092`**) | Locked runtime model stack to `TGRLM06` + `TGRNN03`; sank shared `overrides_ui`, `KeyAction::FocusAmendSpan`, `AsyncEngineHost::{all_candidates, select_candidate_matching, execute_override_op}`, `PreeditSegment.surface`, and `AmendUiState.can_amend` into `tiger-core`; unified single-writer overrides & CAS undo; purified core test matrices. |
| **Wave C6** | `a9c56c9` + CI/docs commit | `25 files`, **`~-3,020`** net lines (`-2,983` code) | Deduplicated desktop/Android shells onto Wave C5 core APIs (`coordinator.rs` `-1,840 LOC`, `wind-android/engine.rs` `-973 LOC`, shared `wind-keys` keymap, fixed MohuZrm exact-Pin clobber on hide, synchronized `wind_linux/include/Menu.h` canonical menu IDs, deleted duplicate `wind-android` `uniffi-bindgen` bin & unused `tiger-store`/`tiger-mmap`/`toml` deps, zero UniFFI Kotlin drift); narrowed CI & packaging scripts (`release.yml`, `build_{android,macos,windows}.*`) to `TGRLM06`/`TGRNN03`; synchronized all repo documentation. |
