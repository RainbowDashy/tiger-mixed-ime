# `platform/wind/wind_android` — Android WindInput-Frontend for `tiger-mixed-ime`

100% offline Android IME combining the **WindInputAndroid** (`MPL-2.0`) Kotlin/Miuix UI shell
(QWERTY / opt-in **Hex 5.5** honeycomb layout / Number / Symbols, custom keymap editor with
guarded tap overrides, flick & long-press keymaps, smart vertical/adaptive candidate bar, dynamic
expanded candidate grid, adjustable one-handed width ratio, local clipboard history, emoji &
symbol panels, text-editing pad) with the pure-Rust `tiger-core` (`AsyncEngineHost`) whole-sentence
Tiger + Mohu ZRM (`InputScheme::{Tiger, MohuZrm}`) + modeless English mixed engine via UniFFI
(`uniffi = "0.32"`, `libwind_android.so`) and **FUTO Swipe** English glide typing
(`libtiger_swipe_trie.so` + `libswipe_jni.so` + `libc++_shared.so`).

## Architecture

```
WindInputImeService / KeyboardView (QWERTY + Hex 5.5) / CandidateBarView / Miuix Settings (Kotlin)
        │
        ├──► uniffi.wind_android.* (JNA) ──► platform/wind/crates/wind-android (#![forbid(unsafe_code)], libwind_android.so)
        │      ├──► tiger-core::AsyncEngineHost (Tiger + Mohu ZRM, scheme-isolated fast phrases)
        │      │      ├── Stage-1 interactive fast path (< 0.2 ms): synchronous KeyResult (EditOp stream)
        │      │      │     + Stage-1 CandidateUpdate via UiEventListener::on_candidates
        │      │      └── Stage-2 background neural worker (TGRNN03 + ComputeTeam): async callback pushes
        │      │            refined CandidateUpdate via UiEventListener::on_candidates
        │      └──► AssetsInstaller extracts assets/engine/{core.tigerdict, mohu_zrm.dict.yaml, packs/,
        │            futo-swipe/, *.bin, *.tgrnn} (pruning legacy pre-v5 loose *.tsv) while preserving user/{user_habits.db, config.json, stats.json}
        └──► NativeSwipeTrie / SwipeDecoder (JNI: libtiger_swipe_trie.so + libswipe_jni.so)
               └──► Offline FUTO Swipe English glide decoding on QWERTY & Hex 5.5 (futo-swipe/*.pte + 144k vocab)
```

## Build

From the repository root:

```bash
# Default compact 10L release APK (arm64-v8a, TGRLM06 + TGRNN03-10L + Mohu ZRM + FUTO Swipe)
./platform/wind/scripts/build_android.sh release

# Debug APK for emulator + device (arm64-v8a + x86_64)
TIGER_ANDROID_ABIS=arm64-v8a,x86_64 ./platform/wind/scripts/build_android.sh debug

# Max-accuracy 20L tier (TGRLM06-Max + TGRNN03-20L) or 3-gram lite tier (keeps FUTO Swipe)
TIGER_ANDROID_MODEL_TIER=20l ./platform/wind/scripts/build_android.sh release
TIGER_ANDROID_MODEL_TIER=lite ./platform/wind/scripts/build_android.sh release

# Optional: omit FUTO Swipe native libs/models or reuse prebuilt jniLibs
TIGER_ANDROID_SKIP_SWIPE=1 ./platform/wind/scripts/build_android.sh release
TIGER_ANDROID_SKIP_NDK=1 ./platform/wind/scripts/build_android.sh debug
```

The built APK is copied to `platform/wind/wind_android/dist/tiger-wind-android-<mode>.apk`.

## Licensing

- Kotlin UI shell under `platform/wind/wind_android/`: **MPL-2.0** (see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md)).
- Rust bridge (`platform/wind/crates/wind-android`) and `tiger-core` engine: GPL-3.0 compatible per MPL-2.0 §3.3.
