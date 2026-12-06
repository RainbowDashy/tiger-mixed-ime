# tiger-mixed-ime — Android Native Input Method (`platform/android`)

100% offline, zero-Internet-permission Android `InputMethodService` for **Tiger 2/3/4-code + modeless English whole-sentence input**, powered in-process by `libtiger_ffi.so` (`AsyncEngineHost` + `TGRLM04` 5-gram + `Tiger-Qwen-BPE-8L` Stage-2 neural reranker).

## Highlights

- **Bundled High-Accuracy Offline Engine**: Ships pre-compiled `core.tigerdict` (`17.6 MiB`), `tiger-fivegram-trie35m.bin` (`37.8 MiB` `TGRLM04`), and `tiger-qwen-bpe-8l.tgrnn` (`27.4 MiB` `TGRNN02` ARM64 NEON `4x16` `fmla`) uncompressed inside the APK for instant sideloading with **zero network permissions**.
- **Android 15+ Compliant**:
  - **16 KB Page Size Alignment**: Built with NDK r27+ (`-Wl,-z,max-page-size=16384` + `useLegacyPackaging = false`).
  - **Edge-to-Edge Window Insets**: Respects gesture navigation bar and cutout insets cleanly.
  - **Direct Boot (`android:directBootAware="true"`)**: Extracts static read-only dictionaries/models into Device-Encrypted `noBackupFilesDir/engine_data` so lockscreen input works immediately after reboot, then mounts Credential-Encrypted `filesDir/user` (`user_habits.db`, `config.json`, optional `models/`) upon unlock.
- **Scheme-A Touch Ergonomics**:
  - **Custom `Canvas` Keyboard (`KeyboardView`)**: Sub-8ms touch feedback, multi-touch pointer rollover (`ACTION_POINTER_DOWN` commits previous finger's pending key during fast two-thumb typing), dedicated `[ ; ]` (选重锁/快符) and `[ ' ]` (原样英文胶囊) keys flanking Space, directional flick-up shortcuts (`q..p` → `1..0`, `a`/`;` → `` ` `` Pinyin root lookup, `l` → `/`), spacebar horizontal cursor scrubbing, and swipe-left Backspace to clear preedit.
  - **Constant-Height Preedit & Candidate Bar (`PreeditCandidateBar`)**: Renders segmented preedit (`frozen_zh`, `active_zh`, `en_verbatim`, `py_lookup`, `#2` lock badges) inside the keyboard header (zero `onUpdateSelection` echo loops or host `EditText` glitches) + quick toolbar (`2码巡航`, `简/繁`, `` `反查 ``, clipboard chip) + expandable multi-page candidate grid (`⌄`).
  - **Push Stage-2 Neural Refinement**: Uses `AsyncEngineHost::set_refined_callback` over JNI onto the main `Looper` — zero background timer polling.
  - **Physical / Tablet Keyboard Support**: Full hardware Scheme-A key handling (`1..9` candidate select, `-`/`=` paging, `;`, `'`, `` ` ``).
- **In-Process `TigerBridge` Settings**: Hosts `crates/tiger-server/static/settings.html` via `WebViewAssetLoader` + `@JavascriptInterface` with Storage Access Framework pickers for `.tigersync` backup/restore and external `.bin` / `.tgrnn` model import.

## Build APK

```bash
# Build signed release APK (arm64-v8a by default) -> platform/android/dist/tiger-mixed-ime-android-release.apk
./platform/android/scripts/build_apk.sh release

# Build debug APK (optionally include x86_64 for Android Emulator)
TIGER_ANDROID_ABIS="arm64-v8a,x86_64" ./platform/android/scripts/build_apk.sh debug

# Build lightweight 3-gram-only APK (~22 MB, omitting bundled 5-gram & neural binaries)
TIGER_ANDROID_LITE=1 ./platform/android/scripts/build_apk.sh release
```

## Install via ADB

```bash
adb install -r platform/android/dist/tiger-mixed-ime-android-release.apk
```

Then open **虎码混输整句** on your phone to complete the 2-step system input method activation and test typing directly in the built-in sandbox.
