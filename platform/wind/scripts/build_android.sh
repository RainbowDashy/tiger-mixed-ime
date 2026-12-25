#!/usr/bin/env bash
set -euo pipefail

# End-to-end build script for the Android WindInput-frontend version of tiger-mixed-ime.
# Usage:
#   ./platform/wind/scripts/build_android.sh [release|debug]
# Environment overrides:
#   TIGER_ANDROID_ABIS        Comma-separated Android ABIs (default: arm64-v8a; e.g. arm64-v8a,x86_64)
#   TIGER_ANDROID_MODEL_TIER  Model tier: 10l (default compact), 20l (max accuracy), or lite (3-gram only)
#   TIGER_MODEL_CACHE_DIR     Optional local cache directory for downloaded .bin / .tgrnn models
#   TIGER_HF_BASE_URL         Optional HuggingFace resolve URL override
#   TIGER_ANDROID_SKIP_NDK    Set to 1 to reuse prebuilt jniLibs/<abi>/libwind_android.so (and swipe .so libs)
#   TIGER_ANDROID_NDK_ONLY    Set to 1 to build/bindgen/strip native .so libs and exit early
#   TIGER_ANDROID_SKIP_BINDGEN Set to 1 to reuse existing Kotlin UniFFI bindings
#   TIGER_ANDROID_SKIP_SWIPE  Set to 1 to omit FUTO Swipe native libs and models
#   TIGER_FUTO_SWIPE_AAR_URL  Optional override URL for swipe-library AAR
#   TIGER_FUTO_SWIPE_HF_URL   Optional override base URL for FUTO Swipe HuggingFace models
#   TIGER_FUTO_SWIPE_VOCAB_URL Optional override URL for vocab_en.txt.gz
#   TIGER_FUTO_SWIPE_SKIP_SHA256 Set to 1 to bypass pinned SHA-256 checks for local custom FUTO assets
#   TIGER_CORE_DICT_PATH      Optional path to a prebuilt v5 core.tigerdict (skips tiger-cli)
#   TIGER_GRADLE_DAEMON       Set to 1 to keep Gradle daemon alive across multi-tier builds
#   TIGER_GRADLE_EXTRA_ARGS   Optional extra flags passed to gradlew (e.g. -x lintVitalRelease)
#   TIGER_SKIP_RELEASE_LINT   Set to 1 to disable AGP lintVital during assembleRelease

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WIND_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT_DIR="$(cd "$WIND_DIR/../.." && pwd)"
ANDROID_DIR="$WIND_DIR/wind_android"
DATA_DIR="$ROOT_DIR/data"
ENGINE_ASSETS_DIR="$ANDROID_DIR/app/src/main/assets/engine"
JNI_LIBS_DIR="$ANDROID_DIR/app/src/main/jniLibs"
KOTLIN_OUT_DIR="$ANDROID_DIR/app/src/main/java"
SWIPE_CPP_DIR="$ANDROID_DIR/app/src/main/cpp"
SWIPE_ASSETS_DIR="$ENGINE_ASSETS_DIR/futo-swipe"

FUTO_SWIPE_AAR_NAME="swipe-library-0.5.2.aar"
FUTO_SWIPE_AAR_URL="${TIGER_FUTO_SWIPE_AAR_URL:-https://code.futo.org/api/packages/keyboard/maven/org/futo/ml/swipe-library/0.5.2/swipe-library-0.5.2.aar}"
FUTO_SWIPE_AAR_SHA256="59e3db55ad77d705da5a39bcbd4700f914030653cdcb00db165aef14ca876976"
FUTO_SWIPE_HF_URL="${TIGER_FUTO_SWIPE_HF_URL:-https://huggingface.co/futo-org/futo-swipe/resolve/main}"
FUTO_SWIPE_VOCAB_URL="${TIGER_FUTO_SWIPE_VOCAB_URL:-https://huggingface.co/spaces/futo-org/futo-swipe-client-side/resolve/main/vocab_en.txt.gz}"
FUTO_SWIPE_VOCAB_GZ_SHA256="d34ca3c06998f3d449a293632f7f8207406e00b86877a15b093f9911fd251636"
FUTO_SWIPE_VOCAB_SHA256="2f7c268d22d0367443c1f08d1e63036e9db85ad738ee0c04a90a2fdf5a8caab9"

MODE="${1:-release}"
case "$MODE" in
  release|debug) ;;
  *)
    echo "[wind-android] ERROR: Invalid build mode '$MODE' (expected: release or debug)" >&2
    exit 1
    ;;
esac

ABIS="${TIGER_ANDROID_ABIS:-arm64-v8a}"
MODEL_TIER="${TIGER_ANDROID_MODEL_TIER:-10l}"
[ "${TIGER_ANDROID_LITE:-0}" = "1" ] && MODEL_TIER="lite"
HF_BASE_URL="${TIGER_HF_BASE_URL:-https://huggingface.co/p0ny/tiger-mixed-ime/resolve/main}"
MODEL_CACHE_DIR="${TIGER_MODEL_CACHE_DIR:-}"
if [ -n "$MODEL_CACHE_DIR" ]; then
  mkdir -p "$MODEL_CACHE_DIR"
  MODEL_CACHE_DIR="$(cd "$MODEL_CACHE_DIR" && pwd)"
fi

# Ensure Cargo discovers <repo>/.cargo/config.toml regardless of caller cwd.
cd "$ROOT_DIR"

[ -z "${JAVA_HOME:-}" ] && [ -d "/opt/homebrew/opt/openjdk@21" ] && export JAVA_HOME="/opt/homebrew/opt/openjdk@21"
export PATH="${JAVA_HOME:+$JAVA_HOME/bin:}$HOME/.cargo/bin:$PATH"
[ -z "${ANDROID_HOME:-}" ] && [ -d "$HOME/Library/Android/sdk" ] && export ANDROID_HOME="$HOME/Library/Android/sdk"

if [ -z "${ANDROID_NDK_HOME:-}" ]; then
  SDK_CANDIDATE="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}"
  if [ -d "$SDK_CANDIDATE/ndk" ]; then
    LATEST_NDK="$(ls -1 "$SDK_CANDIDATE/ndk" | sort -V | tail -n 1)"
    [ -n "$LATEST_NDK" ] && export ANDROID_NDK_HOME="$SDK_CANDIDATE/ndk/$LATEST_NDK"
  fi
fi

mkdir -p "$ENGINE_ASSETS_DIR" "$JNI_LIBS_DIR" "$ANDROID_DIR/dist"

SHARED_GIT_DATA=""
if command -v git >/dev/null 2>&1; then
  COMMON_GIT="$(git -C "$ROOT_DIR" rev-parse --git-common-dir 2>/dev/null || true)"
  if [ -n "$COMMON_GIT" ]; then
    SHARED_ROOT="$(cd "$ROOT_DIR" && cd "$(dirname "$COMMON_GIT")" && pwd)"
    [ -d "$SHARED_ROOT/data" ] && SHARED_GIT_DATA="$SHARED_ROOT/data"
  fi
fi

SWIPE_CACHE_DIR="${MODEL_CACHE_DIR:+$MODEL_CACHE_DIR/futo-swipe}"
if [ -z "$SWIPE_CACHE_DIR" ]; then
  SWIPE_CACHE_DIR="$ANDROID_DIR/build/futo-swipe-cache"
fi

verify_sha256() {
  local path="$1"
  local expected="$2"
  [ -s "$path" ] || return 1
  [ "${TIGER_FUTO_SWIPE_SKIP_SHA256:-0}" = "1" ] && return 0
  python3 - "$path" "$expected" <<'PY'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
sys.exit(0 if h.hexdigest() == sys.argv[2] else 1)
PY
}

resolve_or_download_verified() {
  local rel="$1"
  local url="$2"
  local expected_sha="$3"
  local dest="$4"
  local cand
  for cand in \
    "$DATA_DIR/futo-swipe/$rel" \
    "$SWIPE_CACHE_DIR/$rel" \
    "${SHARED_GIT_DATA:+$SHARED_GIT_DATA/futo-swipe/$rel}" \
    "$dest"
  do
    [ -n "$cand" ] || continue
    if [ -s "$cand" ] && verify_sha256 "$cand" "$expected_sha"; then
      if [ "$cand" != "$dest" ]; then
        mkdir -p "$(dirname "$dest")"
        cp "$cand" "$dest"
      fi
      return 0
    fi
  done

  mkdir -p "$(dirname "$SWIPE_CACHE_DIR/$rel")" "$(dirname "$dest")"
  local cache_target="$SWIPE_CACHE_DIR/$rel"
  local tmp="${cache_target}.tmp.$$"
  echo "[wind-android] Downloading futo-swipe/$rel..."
  if curl -fsSL --connect-timeout 15 --retry 3 --retry-delay 2 -o "$tmp" "$url" && verify_sha256 "$tmp" "$expected_sha"; then
    mv "$tmp" "$cache_target"
    [ "$cache_target" != "$dest" ] && cp "$cache_target" "$dest"
    return 0
  fi
  rm -f "$tmp"
  echo "[wind-android] ERROR: Failed to fetch or verify futo-swipe/$rel from $url (expected sha256=$expected_sha)" >&2
  return 1
}

# ── 1. Compile libwind_android.so for each requested Android ABI (16 KB page aligned) ──

NDK_ARGS=()
ALL_LIBS_PRESENT=1
IFS=',' read -ra ABI_LIST <<< "$ABIS"
for abi in "${ABI_LIST[@]}"; do
  trimmed="$(echo "$abi" | xargs)"
  [ -z "$trimmed" ] && continue
  NDK_ARGS+=("-t" "$trimmed")
  if [ ! -s "$JNI_LIBS_DIR/$trimmed/libwind_android.so" ]; then
    ALL_LIBS_PRESENT=0
  fi
  case "$trimmed" in
    arm64-v8a)
      export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-C target-feature=+dotprod -C link-arg=-Wl,-z,max-page-size=16384 ${CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS:-}"
      ;;
    armeabi-v7a)
      export CARGO_TARGET_ARMV7_LINUX_ANDROIDEABI_RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384 ${CARGO_TARGET_ARMV7_LINUX_ANDROIDEABI_RUSTFLAGS:-}"
      ;;
    x86_64)
      export CARGO_TARGET_X86_64_LINUX_ANDROID_RUSTFLAGS="-C target-cpu=x86-64-v3 -C link-arg=-Wl,-z,max-page-size=16384 ${CARGO_TARGET_X86_64_LINUX_ANDROID_RUSTFLAGS:-}"
      ;;
    x86)
      export CARGO_TARGET_I686_LINUX_ANDROID_RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384 ${CARGO_TARGET_I686_LINUX_ANDROID_RUSTFLAGS:-}"
      ;;
    *)
      echo "[wind-android] ERROR: Unsupported Android ABI '$trimmed'" >&2
      exit 1
      ;;
  esac
done

FIRST_ABI="$(echo "${ABI_LIST[0]}" | xargs)"
FIRST_ANDROID_SO="$JNI_LIBS_DIR/$FIRST_ABI/libwind_android.so"
case "$FIRST_ABI" in
  arm64-v8a)   FIRST_RUST_TARGET="aarch64-linux-android" ;;
  armeabi-v7a) FIRST_RUST_TARGET="armv7-linux-androideabi" ;;
  x86_64)      FIRST_RUST_TARGET="x86_64-linux-android" ;;
  x86)         FIRST_RUST_TARGET="i686-linux-android" ;;
  *)           FIRST_RUST_TARGET="" ;;
esac

generate_kotlin_bindings() {
  local lib_path="$1"
  echo "[wind-android] Generating UniFFI Kotlin bindings from $(basename "$lib_path")..."
  local tmp_out rc=0
  tmp_out="$(mktemp -d)"
  # Run from $WIND_DIR so Cargo discovers platform/wind workspace metadata (uniffi.toml),
  # and pass --metadata-no-deps so Linux hosts do not fetch unrelated cross-OS crates.
  if ! (cd "$WIND_DIR" && cargo run --profile ci-test -p wind-uniffi-bindgen -- \
    generate --no-format --metadata-no-deps --library "$lib_path" --language kotlin --out-dir "$tmp_out"); then
    rc=$?
    rm -rf "$tmp_out"
    return "$rc"
  fi
  while IFS= read -r -d '' gen_file; do
    local rel="${gen_file#"$tmp_out"/}"
    local dst="$KOTLIN_OUT_DIR/$rel"
    mkdir -p "$(dirname "$dst")"
    if [ ! -f "$dst" ] || ! cmp -s "$gen_file" "$dst"; then
      cp "$gen_file" "$dst"
      echo "[wind-android] Updated $rel"
    else
      echo "[wind-android] Unchanged $rel (preserving mtime for Gradle cache)"
    fi
  done < <(find "$tmp_out" -type f -print0)
  rm -rf "$tmp_out"
}

if [ "${TIGER_ANDROID_SKIP_NDK:-0}" = "1" ] && [ "${#NDK_ARGS[@]}" -gt 0 ] && [ "$ALL_LIBS_PRESENT" = "1" ]; then
  echo "[wind-android] Reusing pre-built libwind_android.so (${ABIS}); skipping cargo-ndk."
  if [ "${TIGER_ANDROID_SKIP_BINDGEN:-0}" != "1" ] && [ ! -s "$KOTLIN_OUT_DIR/uniffi/wind_android/wind_android.kt" ]; then
    UNSTRIPPED_SO="${CARGO_TARGET_DIR:-$WIND_DIR/target}/${FIRST_RUST_TARGET}/release/libwind_android.so"
    if [ -n "$FIRST_RUST_TARGET" ] && [ -s "$UNSTRIPPED_SO" ]; then
      generate_kotlin_bindings "$UNSTRIPPED_SO"
    else
      generate_kotlin_bindings "$FIRST_ANDROID_SO"
    fi
  fi
else
  echo "[wind-android] Building libwind_android.so via cargo-ndk (${ABIS}, 16 KB page alignment)..."
  # Preserve UniFFI JNI panic containment (catch_unwind -> Kotlin InternalException instead of SIGABRT)
  # and keep .symtab unstripped during link so uniffi-bindgen can extract UNIFFI_META_* symbols.
  CARGO_PROFILE_RELEASE_PANIC=unwind \
  CARGO_PROFILE_RELEASE_STRIP=none \
    cargo ndk --platform 26 "${NDK_ARGS[@]}" -o "$JNI_LIBS_DIR" \
    build --release --manifest-path "$WIND_DIR/Cargo.toml" -p wind-android --lib

  # Generate Kotlin bindings directly from the unstripped cross-compiled Android .so
  # (uniffi-bindgen reads ELF .symtab statically via goblin — no host libwind_android build needed).
  if [ "${TIGER_ANDROID_SKIP_BINDGEN:-0}" != "1" ]; then
    generate_kotlin_bindings "$FIRST_ANDROID_SO"
  fi

  # Strip non-dynamic symbols from packaged jniLibs copies (preserves exported UniFFI/JNI .dynsym).
  LLVM_STRIP=""
  if [ -n "${ANDROID_NDK_HOME:-}" ] && [ -d "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt" ]; then
    LLVM_STRIP="$(find "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt" -maxdepth 3 \( -type f -o -type l \) -name llvm-strip 2>/dev/null | head -n 1 || true)"
  fi
  if [ -z "$LLVM_STRIP" ] || [ ! -x "$LLVM_STRIP" ]; then
    if [ "$MODE" = "release" ]; then
      echo "[wind-android] ERROR: llvm-strip not found under ANDROID_NDK_HOME='${ANDROID_NDK_HOME:-}'" >&2
      exit 1
    fi
    echo "[wind-android] WARNING: llvm-strip not found; leaving debug .so unstripped." >&2
  else
    for abi in "${ABI_LIST[@]}"; do
      trimmed="$(echo "$abi" | xargs)"
      [ -z "$trimmed" ] && continue
      so_path="$JNI_LIBS_DIR/$trimmed/libwind_android.so"
      [ -f "$so_path" ] && "$LLVM_STRIP" --strip-unneeded "$so_path"
    done
  fi
fi

# ── 1b. Build libtiger_swipe_trie.so (16 KB aligned) & stage FUTO Swipe JNI libs ──

build_swipe_native_libs() {
  local ndk_llvm_bin=""
  local llvm_strip=""
  if [ -n "${ANDROID_NDK_HOME:-}" ] && [ -d "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt" ]; then
    ndk_llvm_bin="$(find "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt" -maxdepth 2 -type d -name bin 2>/dev/null | head -n 1 || true)"
    [ -n "$ndk_llvm_bin" ] && [ -x "$ndk_llvm_bin/llvm-strip" ] && llvm_strip="$ndk_llvm_bin/llvm-strip"
  fi

  local need_trie=0 need_aar=0 abi trimmed
  for abi in "${ABI_LIST[@]}"; do
    trimmed="$(echo "$abi" | xargs)"
    [ -z "$trimmed" ] && continue
    if [ "${TIGER_ANDROID_SKIP_NDK:-0}" != "1" ] || [ ! -s "$JNI_LIBS_DIR/$trimmed/libtiger_swipe_trie.so" ]; then
      need_trie=1
    fi
    if [ "${TIGER_ANDROID_SKIP_NDK:-0}" != "1" ] || [ ! -s "$JNI_LIBS_DIR/$trimmed/libswipe_jni.so" ] || [ ! -s "$JNI_LIBS_DIR/$trimmed/libc++_shared.so" ]; then
      need_aar=1
    fi
  done

  if [ "$need_trie" -eq 1 ]; then
    if [ -z "$ndk_llvm_bin" ]; then
      echo "[wind-android] ERROR: NDK LLVM toolchain not found under ANDROID_NDK_HOME='${ANDROID_NDK_HOME:-}' (needed to compile libtiger_swipe_trie.so)" >&2
      exit 1
    fi
    for abi in "${ABI_LIST[@]}"; do
      trimmed="$(echo "$abi" | xargs)"
      [ -z "$trimmed" ] && continue
      local cxx=""
      case "$trimmed" in
        arm64-v8a)   cxx="$ndk_llvm_bin/aarch64-linux-android26-clang++" ;;
        armeabi-v7a) cxx="$ndk_llvm_bin/armv7a-linux-androideabi26-clang++" ;;
        x86_64)      cxx="$ndk_llvm_bin/x86_64-linux-android26-clang++" ;;
        x86)         cxx="$ndk_llvm_bin/i686-linux-android26-clang++" ;;
        *)
          echo "[wind-android] ERROR: Unsupported ABI '$trimmed' for libtiger_swipe_trie.so" >&2
          exit 1
          ;;
      esac
      if [ ! -x "$cxx" ]; then
        echo "[wind-android] ERROR: NDK C++ compiler not found: $cxx" >&2
        exit 1
      fi
      mkdir -p "$JNI_LIBS_DIR/$trimmed"
      local out_so="$JNI_LIBS_DIR/$trimmed/libtiger_swipe_trie.so"
      echo "[wind-android] Compiling libtiger_swipe_trie.so ($trimmed, 16 KB page aligned)..."
      "$cxx" -std=c++17 -O3 -fPIC -shared -fvisibility=hidden \
        -static-libstdc++ -Wl,--exclude-libs,ALL \
        -Wl,-z,max-page-size=16384 -Wl,--gc-sections \
        -I"$SWIPE_CPP_DIR" \
        "$SWIPE_CPP_DIR/swipe_trie_jni.cpp" \
        -llog -o "$out_so"
      if [ -n "$llvm_strip" ]; then
        "$llvm_strip" --strip-unneeded "$out_so"
      elif [ "$MODE" = "release" ]; then
        echo "[wind-android] ERROR: llvm-strip not found for release libtiger_swipe_trie.so" >&2
        exit 1
      fi
    done
  else
    echo "[wind-android] Reusing pre-built libtiger_swipe_trie.so (${ABIS})."
  fi

  if [ "$need_aar" -eq 1 ]; then
    local aar_path="$SWIPE_CACHE_DIR/$FUTO_SWIPE_AAR_NAME"
    resolve_or_download_verified "$FUTO_SWIPE_AAR_NAME" "$FUTO_SWIPE_AAR_URL" "$FUTO_SWIPE_AAR_SHA256" "$aar_path"
    python3 - "$aar_path" "$JNI_LIBS_DIR" "$ABIS" <<'PY'
import os, sys, zipfile
aar_path, jni_dir, abis_csv = sys.argv[1], sys.argv[2], sys.argv[3]
abis = [a.strip() for a in abis_csv.split(",") if a.strip()]
with zipfile.ZipFile(aar_path, "r") as zf:
    for abi in abis:
        out_dir = os.path.join(jni_dir, abi)
        os.makedirs(out_dir, exist_ok=True)
        for lib in ("libswipe_jni.so", "libc++_shared.so"):
            member = f"jni/{abi}/{lib}"
            if member not in zf.namelist():
                raise SystemExit(f"[wind-android] ERROR: {member} not found in {aar_path}")
            dst = os.path.join(out_dir, lib)
            with zf.open(member) as src, open(dst, "wb") as out:
                out.write(src.read())
            print(f"[wind-android] Extracted {member} -> {dst}")
PY
  else
    echo "[wind-android] Reusing pre-staged libswipe_jni.so & libc++_shared.so (${ABIS})."
  fi
}

if [ "${TIGER_ANDROID_SKIP_SWIPE:-0}" != "1" ]; then
  build_swipe_native_libs
else
  for abi in "${ABI_LIST[@]}"; do
    trimmed="$(echo "$abi" | xargs)"
    [ -z "$trimmed" ] && continue
    rm -f "$JNI_LIBS_DIR/$trimmed/libtiger_swipe_trie.so" \
          "$JNI_LIBS_DIR/$trimmed/libswipe_jni.so" \
          "$JNI_LIBS_DIR/$trimmed/libc++_shared.so"
  done
  echo "[wind-android] Skipping FUTO Swipe native libs (TIGER_ANDROID_SKIP_SWIPE=1)."
fi

# Remove stale ABI directories not in TIGER_ANDROID_ABIS so AGP only packages requested ABIs.
for abi_dir in "$JNI_LIBS_DIR"/*; do
  [ -d "$abi_dir" ] || continue
  abi_name="$(basename "$abi_dir")"
  keep_abi=0
  for abi in "${ABI_LIST[@]}"; do
    trimmed="$(echo "$abi" | xargs)"
    if [ "$trimmed" = "$abi_name" ]; then
      keep_abi=1
      break
    fi
  done
  if [ "$keep_abi" -eq 0 ]; then
    echo "[wind-android] Pruning stale ABI dir: $abi_dir"
    rm -rf "$abi_dir"
  fi
done

if [ "${TIGER_ANDROID_NDK_ONLY:-0}" = "1" ]; then
  echo "[wind-android] NDK build, bindgen, and strip complete (TIGER_ANDROID_NDK_ONLY=1)."
  exit 0
fi

# ── 2. Compile core.tigerdict (v5 embeds companion TSVs), copy packs, and stage tier models ──

core_dict_is_v5() {
  local path="$1"
  [ -s "$path" ] || return 1
  python3 - "$path" <<'PY'
import sys
try:
    with open(sys.argv[1], "rb") as f:
        hdr = f.read(12)
    sys.exit(0 if len(hdr) == 12 and hdr[:8] == b"TGRDCT01" and int.from_bytes(hdr[8:12], "little") == 5 else 1)
except OSError:
    sys.exit(1)
PY
}

core_dict_is_stale() {
  local dict="$1"
  core_dict_is_v5 "$dict" || return 0
  if [ -n "$(find "$DATA_DIR" -maxdepth 1 \( -name '*.yaml' -o -name '*.tsv' \) -newer "$dict" -print -quit 2>/dev/null)" ]; then
    return 0
  fi
  if [ -n "$(find "$ROOT_DIR/crates/tiger-core/src" "$ROOT_DIR/crates/tiger-store/src" "$ROOT_DIR/crates/tiger-types/src" -name '*.rs' -newer "$dict" -print -quit 2>/dev/null)" ]; then
    return 0
  fi
  return 1
}

if [ -n "${TIGER_CORE_DICT_PATH:-}" ] && core_dict_is_v5 "$TIGER_CORE_DICT_PATH"; then
  if [ ! -f "$ENGINE_ASSETS_DIR/core.tigerdict" ] || ! cmp -s "$TIGER_CORE_DICT_PATH" "$ENGINE_ASSETS_DIR/core.tigerdict"; then
    cp "$TIGER_CORE_DICT_PATH" "$ENGINE_ASSETS_DIR/core.tigerdict"
  fi
  echo "[wind-android] Using prebuilt v5 core.tigerdict from $TIGER_CORE_DICT_PATH"
elif core_dict_is_stale "$ENGINE_ASSETS_DIR/core.tigerdict"; then
  echo "[wind-android] Compiling core.tigerdict..."
  TIGER_FIVEGRAM_BIN=/nonexistent TIGER_NEURAL_BIN="" \
    cargo run --release --manifest-path "$ROOT_DIR/Cargo.toml" -p tiger-cli -- \
    dict-compile --data-dir "$DATA_DIR" --out "$ENGINE_ASSETS_DIR/core.tigerdict"
fi

# Companion tables (tiger_roots.tsv, quick_symbols.tsv, pinyin_lookup.tsv) are embedded
# directly in core.tigerdict v5; prune any stale loose copies from prior builds.
rm -f "$ENGINE_ASSETS_DIR/tiger_roots.tsv" "$ENGINE_ASSETS_DIR/quick_symbols.tsv" "$ENGINE_ASSETS_DIR/pinyin_lookup.tsv"
rm -rf "$ENGINE_ASSETS_DIR/packs"
[ -d "$DATA_DIR/packs" ] && cp -R "$DATA_DIR/packs" "$ENGINE_ASSETS_DIR/packs"
if [ -f "$DATA_DIR/mohu_zrm.dict.yaml" ]; then
  cp "$DATA_DIR/mohu_zrm.dict.yaml" "$ENGINE_ASSETS_DIR/mohu_zrm.dict.yaml"
else
  rm -f "$ENGINE_ASSETS_DIR/mohu_zrm.dict.yaml"
fi

validate_model_file() {
  local ext="$1"
  local path="$2"
  [ -f "$path" ] || return 1
  local size magic
  size="$(wc -c < "$path" | tr -d ' ')"
  [ "${size:-0}" -gt 1048576 ] || return 1
  magic="$(head -c 8 "$path" 2>/dev/null | tr -d '\0')"
  case "$ext" in
    bin)
      case "$magic" in
        TGRLM06|TGRLM05|TGRLM04|TCSKNM03) return 0 ;;
        *) return 1 ;;
      esac
      ;;
    tgrnn)
      case "$magic" in
        TGRNN03|TGRNN02|TGRNN01) return 0 ;;
        *) return 1 ;;
      esac
      ;;
    *)
      return 1
      ;;
  esac
}

try_download_model() {
  local ext="$1"
  local fname="$2"
  local dest="$3"
  local dl_dir="$ENGINE_ASSETS_DIR"
  local dl_path="$dest"
  if [ -n "$MODEL_CACHE_DIR" ]; then
    dl_dir="$MODEL_CACHE_DIR"
    dl_path="$MODEL_CACHE_DIR/$fname"
  fi
  echo "[wind-android] Downloading $fname..."
  if [ -z "${TIGER_HF_BASE_URL:-}" ] && command -v hf >/dev/null 2>&1; then
    if hf download p0ny/tiger-mixed-ime "$fname" --local-dir "$dl_dir" >/dev/null 2>&1 && validate_model_file "$ext" "$dl_path"; then
      [ "$dl_path" != "$dest" ] && cp "$dl_path" "$dest"
      return 0
    fi
    rm -f "$dl_path"
    return 1
  else
    if curl -fsSL --connect-timeout 10 --retry 2 --retry-delay 2 -o "${dl_path}.tmp" "${HF_BASE_URL}/${fname}" && validate_model_file "$ext" "${dl_path}.tmp"; then
      mv "${dl_path}.tmp" "$dl_path"
      [ "$dl_path" != "$dest" ] && cp "$dl_path" "$dest"
      return 0
    fi
    rm -f "${dl_path}.tmp"
    return 1
  fi
}

bundle_model_tier() {
  local ext="$1"
  shift
  local candidates=("$@")
  local fname dest src

  for fname in "${candidates[@]}"; do
    dest="$ENGINE_ASSETS_DIR/$fname"
    src=""
    if [ -s "$DATA_DIR/$fname" ] && validate_model_file "$ext" "$DATA_DIR/$fname"; then
      src="$DATA_DIR/$fname"
    elif [ -n "$MODEL_CACHE_DIR" ] && [ -s "$MODEL_CACHE_DIR/$fname" ] && validate_model_file "$ext" "$MODEL_CACHE_DIR/$fname"; then
      src="$MODEL_CACHE_DIR/$fname"
    elif [ -n "$SHARED_GIT_DATA" ] && [ -s "$SHARED_GIT_DATA/$fname" ] && validate_model_file "$ext" "$SHARED_GIT_DATA/$fname"; then
      src="$SHARED_GIT_DATA/$fname"
    elif [ -s "$dest" ] && validate_model_file "$ext" "$dest"; then
      src="$dest"
    fi

    if [ -n "$src" ]; then
      if [ "$src" != "$dest" ] && { [ ! -s "$dest" ] || [ "$src" -nt "$dest" ] || ! validate_model_file "$ext" "$dest"; }; then
        cp "$src" "$dest"
      fi
      find "$ENGINE_ASSETS_DIR" -maxdepth 1 -type f -name "*.${ext}" ! -name "$fname" -delete
      echo "[wind-android] Staged $fname (local)"
      return 0
    fi

    if try_download_model "$ext" "$fname" "$dest"; then
      find "$ENGINE_ASSETS_DIR" -maxdepth 1 -type f -name "*.${ext}" ! -name "$fname" -delete
      echo "[wind-android] Staged $fname (downloaded)"
      return 0
    fi
  done

  echo "[wind-android] ERROR: Could not resolve any *.${ext} model from: ${candidates[*]}" >&2
  return 1
}

case "$MODEL_TIER" in
  lite)
    rm -f "$ENGINE_ASSETS_DIR"/*.bin "$ENGINE_ASSETS_DIR"/*.tgrnn
    echo "[wind-android] Model tier: lite (3-gram only)"
    ;;
  20l)
    bundle_model_tier bin \
      "tiger-fivegram-tgrlm06-max.bin" \
      "tiger-fivegram-tgrlm06-25m.bin" \
      "tiger-fivegram-tgrlm06-21m.bin"
    bundle_model_tier tgrnn \
      "tiger-qwen3-tgrnn03-20l.tgrnn" \
      "tiger-qwen3-tgrnn03-12l.tgrnn" \
      "tiger-qwen3-tgrnn03-10l.tgrnn"
    ;;
  10l)
    bundle_model_tier bin \
      "tiger-fivegram-tgrlm06-21m.bin" \
      "tiger-fivegram-tgrlm06-max.bin" \
      "tiger-fivegram-tgrlm06-25m.bin"
    bundle_model_tier tgrnn \
      "tiger-qwen3-tgrnn03-10l.tgrnn" \
      "tiger-qwen3-tgrnn03-12l.tgrnn"
    ;;
  *)
    echo "[wind-android] ERROR: Invalid TIGER_ANDROID_MODEL_TIER='${MODEL_TIER}' (expected: 10l, 20l, or lite)" >&2
    exit 1
    ;;
esac

# ── 2b. Stage full FUTO Swipe bundle (encoder + QWERTY decoder + Context LM + 144k vocab) ──

stage_futo_swipe_assets() {
  mkdir -p "$SWIPE_ASSETS_DIR"
  local items=(
    "honorable_sturgeon/model_fp32.pte|725242bab5d14345e96ff214e8de2bfbc1f962c232d320df9c24cb82ffd1fbaf"
    "honorable_sturgeon/metadata.json|af24e004ca7241aa31d0e97f5730b9e6daf7f388abd2e775bf80a2024b8f071f"
    "magic_macaw/model_fp32.pte|01eaf16ac4bc0f1ed0698c240807f0e95e6d427bcf6de04983ffc50736744d85"
    "magic_macaw/metadata.json|65ffc8890de41782eb3322aa96f31df24463ea434a200d3ce84aad4fe7c28a11"
    "chosen_planarian/context_lm.pte|30aee96265c6f3831ea2536363796bc625b1fe4607e108edaadf936e82da3d3e"
    "chosen_planarian/metadata.json|2bc6484979b21bb783baae48c37f5f9e86dc5bb6eb3068ea64e3313f3d0b3257"
    "chosen_planarian/vocab.txt|a7db66376783b5a23ee3d4a2aaa8f2499fd9b35f975e92bcb248664c2cf6ebd1"
    "scoring.json|3b595f4b4b36a7a5f4da6554c5bbe77041965ee35a8ebb5e0df451218a21c7d9"
  )
  local entry rel sha
  for entry in "${items[@]}"; do
    rel="${entry%%|*}"
    sha="${entry##*|}"
    resolve_or_download_verified "$rel" "${FUTO_SWIPE_HF_URL}/${rel}" "$sha" "$SWIPE_ASSETS_DIR/$rel"
  done

  local vocab_dest="$SWIPE_ASSETS_DIR/vocab_en.txt"
  if ! verify_sha256 "$vocab_dest" "$FUTO_SWIPE_VOCAB_SHA256"; then
    local vocab_cache="$SWIPE_CACHE_DIR/vocab_en.txt"
    if verify_sha256 "$vocab_cache" "$FUTO_SWIPE_VOCAB_SHA256"; then
      cp "$vocab_cache" "$vocab_dest"
    elif [ -s "$DATA_DIR/futo-swipe/vocab_en.txt" ] && verify_sha256 "$DATA_DIR/futo-swipe/vocab_en.txt" "$FUTO_SWIPE_VOCAB_SHA256"; then
      cp "$DATA_DIR/futo-swipe/vocab_en.txt" "$vocab_dest"
    elif [ -n "$SHARED_GIT_DATA" ] && [ -s "$SHARED_GIT_DATA/futo-swipe/vocab_en.txt" ] && verify_sha256 "$SHARED_GIT_DATA/futo-swipe/vocab_en.txt" "$FUTO_SWIPE_VOCAB_SHA256"; then
      cp "$SHARED_GIT_DATA/futo-swipe/vocab_en.txt" "$vocab_dest"
    else
      local gz_path="$SWIPE_CACHE_DIR/vocab_en.txt.gz"
      resolve_or_download_verified "vocab_en.txt.gz" "$FUTO_SWIPE_VOCAB_URL" "$FUTO_SWIPE_VOCAB_GZ_SHA256" "$gz_path"
      python3 - "$gz_path" "$vocab_cache" "$vocab_dest" "$FUTO_SWIPE_VOCAB_SHA256" <<'PY'
import gzip, hashlib, os, shutil, sys
gz_path, cache_dst, asset_dst, expected = sys.argv[1:5]
os.makedirs(os.path.dirname(cache_dst), exist_ok=True)
os.makedirs(os.path.dirname(asset_dst), exist_ok=True)
tmp = f"{cache_dst}.tmp.{os.getpid()}"
h = hashlib.sha256()
with gzip.open(gz_path, "rb") as src, open(tmp, "wb") as out:
    while True:
        chunk = src.read(1 << 20)
        if not chunk:
            break
        h.update(chunk)
        out.write(chunk)
if os.environ.get("TIGER_FUTO_SWIPE_SKIP_SHA256") != "1" and h.hexdigest() != expected:
    os.remove(tmp)
    raise SystemExit(f"[wind-android] ERROR: gunzipped vocab_en.txt sha256 mismatch: {h.hexdigest()} != {expected}")
os.replace(tmp, cache_dst)
if os.path.abspath(cache_dst) != os.path.abspath(asset_dst):
    shutil.copy2(cache_dst, asset_dst)
PY
    fi
  fi
  echo "[wind-android] Staged full FUTO Swipe bundle into $SWIPE_ASSETS_DIR"
}

if [ "${TIGER_ANDROID_SKIP_SWIPE:-0}" != "1" ]; then
  stage_futo_swipe_assets
else
  rm -rf "$SWIPE_ASSETS_DIR"
  echo "[wind-android] Skipping FUTO Swipe assets (TIGER_ANDROID_SKIP_SWIPE=1)."
fi

python3 - "$ENGINE_ASSETS_DIR" <<'PY'
import hashlib, json, os, sys
engine_dir = sys.argv[1]
files, fp = [], hashlib.sha256()
for root, dirs, filenames in os.walk(engine_dir):
    dirs[:] = sorted(d for d in dirs if not d.startswith("."))
    for fname in sorted(filenames):
        if fname.startswith("."):
            continue
        path = os.path.join(root, fname)
        rel = os.path.relpath(path, engine_dir).replace(os.sep, "/")
        if rel == "manifest.json":
            continue
        size = os.path.getsize(path)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            h.update(f.read(65536))
            if size > 65536:
                f.seek(max(0, size - 65536))
                h.update(f.read(65536))
        digest = h.hexdigest()[:16]
        fp.update(f"{rel}:{size}:{digest}\n".encode())
        files.append({"name": rel, "size": size, "stamp": digest})
manifest = {"bundle_stamp": fp.hexdigest()[:24], "files": files}
with open(os.path.join(engine_dir, "manifest.json"), "w", encoding="utf-8") as out:
    json.dump(manifest, out, indent=2)
print(f"[wind-android] Wrote manifest.json ({len(files)} files, stamp={manifest['bundle_stamp']})")
PY

# ── 4. Ensure Android SDK platform 37 (required by Miuix 0.9.3 AAR) & assemble APK ──

ensure_compile_sdk_37() {
  local sdk_root="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
  [ -n "$sdk_root" ] || return 0
  if compgen -G "$sdk_root/platforms/android-37*" >/dev/null 2>&1; then
    return 0
  fi
  local sdkmgr=""
  if command -v sdkmanager >/dev/null 2>&1; then
    sdkmgr="$(command -v sdkmanager)"
  elif [ -x "$sdk_root/cmdline-tools/latest/bin/sdkmanager" ]; then
    sdkmgr="$sdk_root/cmdline-tools/latest/bin/sdkmanager"
  elif [ -x "$sdk_root/tools/bin/sdkmanager" ]; then
    sdkmgr="$sdk_root/tools/bin/sdkmanager"
  else
    sdkmgr="$(find "$sdk_root/cmdline-tools" -maxdepth 3 -type f -name sdkmanager 2>/dev/null | head -n 1 || true)"
  fi
  if [ -n "$sdkmgr" ]; then
    echo "[wind-android] Installing missing platforms;android-37.0 (required by Miuix 0.9.3)..."
    yes | "$sdkmgr" --sdk_root="$sdk_root" "platforms;android-37.0" >/dev/null || true
  else
    echo "[wind-android] WARNING: $sdk_root/platforms/android-37* missing and sdkmanager not found; install 'platforms;android-37.0' via Android Studio SDK Manager." >&2
  fi
}

ensure_compile_sdk_37

chmod +x "$ANDROID_DIR/gradlew"
cd "$ANDROID_DIR"
rm -f "$ANDROID_DIR/app/build/outputs/apk/$MODE"/*.apk
GRADLE_ARGS=()
if [ "${TIGER_GRADLE_DAEMON:-0}" != "1" ]; then
  GRADLE_ARGS+=(--no-daemon)
fi
if [ -n "${TIGER_GRADLE_EXTRA_ARGS:-}" ]; then
  read -r -a _extra_gradle_args <<< "$TIGER_GRADLE_EXTRA_ARGS"
  GRADLE_ARGS+=(${_extra_gradle_args[@]+"${_extra_gradle_args[@]}"})
fi
if [ "$MODE" = "debug" ]; then
  ./gradlew :app:assembleDebug ${GRADLE_ARGS[@]+"${GRADLE_ARGS[@]}"}
  APK_SRC="$(find "$ANDROID_DIR/app/build/outputs/apk/debug" -maxdepth 1 -name '*.apk' | head -n 1)"
else
  ./gradlew :app:assembleRelease ${GRADLE_ARGS[@]+"${GRADLE_ARGS[@]}"}
  APK_SRC="$(find "$ANDROID_DIR/app/build/outputs/apk/release" -maxdepth 1 -name '*.apk' | head -n 1)"
fi

if [ -z "${APK_SRC:-}" ] || [ ! -f "$APK_SRC" ]; then
  echo "[wind-android] ERROR: Could not locate built APK for mode=$MODE" >&2
  exit 1
fi

APK_OUT="$ANDROID_DIR/dist/tiger-wind-android-${MODE}.apk"
cp "$APK_SRC" "$APK_OUT"
echo "[wind-android] Built APK: $APK_OUT"
ls -lh "$APK_OUT"
