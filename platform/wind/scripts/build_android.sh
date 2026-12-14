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
#   TIGER_ANDROID_SKIP_NDK    Set to 1 to reuse prebuilt jniLibs/<abi>/libwind_android.so

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WIND_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT_DIR="$(cd "$WIND_DIR/../.." && pwd)"
ANDROID_DIR="$WIND_DIR/wind_android"
DATA_DIR="$ROOT_DIR/data"
ENGINE_ASSETS_DIR="$ANDROID_DIR/app/src/main/assets/engine"
JNI_LIBS_DIR="$ANDROID_DIR/app/src/main/jniLibs"
KOTLIN_OUT_DIR="$ANDROID_DIR/app/src/main/java"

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

if [ "${TIGER_ANDROID_SKIP_NDK:-0}" = "1" ] && [ "${#NDK_ARGS[@]}" -gt 0 ] && [ "$ALL_LIBS_PRESENT" = "1" ]; then
  echo "[wind-android] Reusing pre-built libwind_android.so (${ABIS}); skipping cargo-ndk."
else
  echo "[wind-android] Building libwind_android.so via cargo-ndk (${ABIS}, 16 KB page alignment)..."
  # Preserve UniFFI JNI panic containment (catch_unwind -> Kotlin InternalException instead of SIGABRT).
  CARGO_PROFILE_RELEASE_PANIC=unwind \
    cargo ndk --platform 26 "${NDK_ARGS[@]}" -o "$JNI_LIBS_DIR" \
    build --release --manifest-path "$WIND_DIR/Cargo.toml" -p wind-android --lib

  # Strip any leftover non-dynamic symbols (preserves exported UniFFI/JNI .dynsym).
  LLVM_STRIP=""
  if [ -n "${ANDROID_NDK_HOME:-}" ]; then
    LLVM_STRIP="$(find "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt" -maxdepth 3 -type f -name llvm-strip 2>/dev/null | head -n 1 || true)"
  fi
  if [ -n "$LLVM_STRIP" ] && [ -x "$LLVM_STRIP" ]; then
    for abi in "${ABI_LIST[@]}"; do
      trimmed="$(echo "$abi" | xargs)"
      so_path="$JNI_LIBS_DIR/$trimmed/libwind_android.so"
      [ -f "$so_path" ] && "$LLVM_STRIP" --strip-unneeded "$so_path" || true
    done
  fi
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

# ── 2. Build host wind-android + uniffi-bindgen and generate fresh Kotlin bindings ──

echo "[wind-android] Generating UniFFI Kotlin bindings..."
cargo build --manifest-path "$WIND_DIR/Cargo.toml" -p wind-android --lib
HOST_TARGET_DEBUG="${CARGO_TARGET_DIR:-$WIND_DIR/target}/debug"
case "$(uname -s)" in
  Darwin) HOST_LIB="$HOST_TARGET_DEBUG/libwind_android.dylib" ;;
  Linux)  HOST_LIB="$HOST_TARGET_DEBUG/libwind_android.so" ;;
  *)      HOST_LIB="$HOST_TARGET_DEBUG/wind_android.dll" ;;
esac
cargo run --manifest-path "$WIND_DIR/Cargo.toml" -p wind-android --features cli --bin uniffi-bindgen -- \
  generate --library "$HOST_LIB" --language kotlin --out-dir "$KOTLIN_OUT_DIR"

# ── 3. Compile core.tigerdict (v5 embeds companion TSVs), copy packs, and stage tier models ──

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

if ! core_dict_is_v5 "$ENGINE_ASSETS_DIR/core.tigerdict" || \
   [ "$DATA_DIR/tigress.dict.yaml" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ] || \
   [ "$DATA_DIR/tigress_ci.dict.yaml" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ] || \
   [ "$DATA_DIR/en_lexicon.tsv" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ] || \
   [ "$DATA_DIR/zh_lm.tsv" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ] || \
   [ "$DATA_DIR/tiger_roots.tsv" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ] || \
   [ "$DATA_DIR/quick_symbols.tsv" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ] || \
   [ "$DATA_DIR/pinyin_lookup.tsv" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ] || \
   [ "$ROOT_DIR/crates/tiger-core/src/compiled.rs" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ] || \
   [ "$ROOT_DIR/crates/tiger-store/src/companion.rs" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ]; then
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

SHARED_GIT_DATA=""
if command -v git >/dev/null 2>&1; then
  COMMON_GIT="$(git -C "$ROOT_DIR" rev-parse --git-common-dir 2>/dev/null || true)"
  if [ -n "$COMMON_GIT" ]; then
    SHARED_ROOT="$(cd "$ROOT_DIR" && cd "$(dirname "$COMMON_GIT")" && pwd)"
    [ -d "$SHARED_ROOT/data" ] && SHARED_GIT_DATA="$SHARED_ROOT/data"
  fi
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
if [ "$MODE" = "debug" ]; then
  ./gradlew :app:assembleDebug --no-daemon
  APK_SRC="$(find "$ANDROID_DIR/app/build/outputs/apk/debug" -maxdepth 1 -name '*.apk' | head -n 1)"
else
  ./gradlew :app:assembleRelease --no-daemon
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
