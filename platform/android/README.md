# tiger-mixed-ime Android (`platform/android`)

Offline Android `InputMethodService` for Tiger 2/3/4-code and modeless English sentence input, running `libtiger_ffi.so` (`AsyncEngineHost`, `TGRLM06`/`TGRLM05` 5-gram, and `TGRNN03`/`TGRNN02` Stage-2 reranker) in-process with no network permissions.

## Architecture

- Offline asset bundle. Ships `core.tigerdict` (9.2 MiB `TGRDCT01` v4) plus the highest-priority compact 5-gram (`tiger-fivegram-tgrlm06-21m.bin` / `tgrlm06-25m.bin` `TGRLM06`, falling back to `tiger-fivegram-trie25m.bin` `TGRLM05`) and Stage-2 neural reranker (`tiger-qwen3-tgrnn03-10l.tgrnn` / `12l.tgrnn` `TGRNN03`, falling back to `tiger-qwen-bpe-8l-v3.tgrnn` `TGRNN02` `e4_l4` Exact-Z) uncompressed inside the APK for direct `mmap` copy on first launch.
- Android 15+ compatibility. Built with NDK r27+ 16 KB page alignment (`-Wl,-z,max-page-size=16384`, `useLegacyPackaging = false`), edge-to-edge navigation insets, and Direct Boot (`android:directBootAware="true"`) extracting static dictionaries to Device-Encrypted `noBackupFilesDir/engine_data` before mounting Credential-Encrypted `filesDir/user` after unlock.
- Touch keyboard (`KeyboardView`). Custom `Canvas` view with multi-touch pointer rollover, optional 5-row number row, one-handed left/right dock, flick-up and hold secondary symbols (`q..p` to `1..0`, `a`/`;` to `` ` `` Pinyin lookup), long-press punctuation rails on `,` / `.` / `;` / `'`, spacebar cursor trackpad + long-press IME picker, and hardware keyboard support.
- Header & panels (`PreeditCandidateBar`, `TextEditPanel`). Constant `70dp` header (`24dp` segmented preedit row + `45dp` candidate/toolbar row), timestamp-gated fresh clipboard pill, candidate long-press habit reset (`/api/habits/forget`), expandable candidate grid with inline Backspace, and a full-height cursor/selection pad.
- Themes & settings (`KeyboardTheme`, `MainActivity`, `EngineSettingsActivity`). Light, Dark, OLED Black, and Android 12+ Material You dynamic color palettes shared across the keyboard, native settings, and the in-process `WebViewAssetLoader` `settings.html` bridge.

## Build APK

```bash
# Signed release APK (arm64-v8a, compact 10l tier by default) -> platform/android/dist/tiger-mixed-ime-android-release.apk
./platform/android/scripts/build_apk.sh release

# Max Accuracy release APK (tgrlm06-max + tgrnn03-20l)
TIGER_ANDROID_MODEL_TIER=20l ./platform/android/scripts/build_apk.sh release

# Debug APK (include x86_64 for Android Emulator)
TIGER_ANDROID_ABIS="arm64-v8a,x86_64" ./platform/android/scripts/build_apk.sh debug

# Lightweight 3-gram APK (~14 MB, omitting bundled 5-gram & neural binaries)
TIGER_ANDROID_MODEL_TIER=lite ./platform/android/scripts/build_apk.sh release
# (Legacy alias: TIGER_ANDROID_LITE=1)
```

Optional build environment variables: `TIGER_MODEL_CACHE_DIR` reuses downloaded models across multi-tier builds, and `TIGER_ANDROID_SKIP_NDK=1` skips re-running `cargo-ndk` when `jniLibs/<abi>/libtiger_ffi.so` is already built.

## Install via ADB

```bash
adb install -r platform/android/dist/tiger-mixed-ime-android-release.apk
```
