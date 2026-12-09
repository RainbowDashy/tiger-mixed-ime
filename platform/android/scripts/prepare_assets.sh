#!/usr/bin/env bash
set -euo pipefail

ANDROID_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT_DIR="$(cd "$ANDROID_DIR/../.." && pwd)"
DATA_DIR="$ROOT_DIR/data"
ASSETS_DIR="$ANDROID_DIR/app/src/main/assets"
ENGINE_ASSETS_DIR="$ASSETS_DIR/engine"
JNI_LIBS_DIR="$ANDROID_DIR/app/src/main/jniLibs"
HF_BASE_URL="${TIGER_HF_BASE_URL:-https://huggingface.co/p0ny/tiger-mixed-ime/resolve/main}"
ABIS="${TIGER_ANDROID_ABIS:-arm64-v8a}"
MODEL_TIER="${TIGER_ANDROID_MODEL_TIER:-10l}"
[ "${TIGER_ANDROID_LITE:-0}" = "1" ] && MODEL_TIER="lite"
MODEL_CACHE_DIR="${TIGER_MODEL_CACHE_DIR:-}"
[ -n "$MODEL_CACHE_DIR" ] && mkdir -p "$MODEL_CACHE_DIR"

export PATH="$HOME/.cargo/bin:$PATH"

if [ -z "${ANDROID_NDK_HOME:-}" ]; then
  SDK_CANDIDATE="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}"
  if [ -d "$SDK_CANDIDATE/ndk" ]; then
    LATEST_NDK="$(ls -1 "$SDK_CANDIDATE/ndk" | sort -V | tail -n 1)"
    [ -n "$LATEST_NDK" ] && export ANDROID_NDK_HOME="$SDK_CANDIDATE/ndk/$LATEST_NDK"
  fi
fi

mkdir -p "$ENGINE_ASSETS_DIR" "$JNI_LIBS_DIR"

if [ ! -s "$ENGINE_ASSETS_DIR/core.tigerdict" ] || \
   [ "$DATA_DIR/tigress.dict.yaml" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ] || \
   [ "$DATA_DIR/tigress_ci.dict.yaml" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ] || \
   [ "$DATA_DIR/en_lexicon.tsv" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ] || \
   [ "$DATA_DIR/zh_lm.tsv" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ]; then
  echo "[android-prep] Compiling core.tigerdict..."
  TIGER_FIVEGRAM_BIN=/nonexistent TIGER_NEURAL_BIN="" \
    cargo run --release --manifest-path "$ROOT_DIR/Cargo.toml" -p tiger-cli -- \
    dict-compile --data-dir "$DATA_DIR" --out "$ENGINE_ASSETS_DIR/core.tigerdict"
fi

cp "$DATA_DIR/tiger_roots.tsv" "$DATA_DIR/quick_symbols.tsv" "$DATA_DIR/pinyin_lookup.tsv" "$ENGINE_ASSETS_DIR/"
rm -rf "$ENGINE_ASSETS_DIR/packs"
[ -d "$DATA_DIR/packs" ] && cp -R "$DATA_DIR/packs" "$ENGINE_ASSETS_DIR/packs"
cp "$ROOT_DIR/crates/tiger-server/static/settings.html" "$ASSETS_DIR/settings.html"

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
  echo "[android-prep] Trying download $fname..."
  if [ -z "${TIGER_HF_BASE_URL:-}" ] && command -v hf >/dev/null 2>&1; then
    if hf download p0ny/tiger-mixed-ime "$fname" --local-dir "$dl_dir" >/dev/null 2>&1 && validate_model_file "$ext" "$dl_path"; then
      if [ "$dl_path" != "$dest" ]; then
        cp "$dl_path" "$dest"
      fi
      return 0
    fi
    rm -f "$dl_path"
    return 1
  else
    if curl -fsSL --connect-timeout 10 --retry 2 --retry-delay 2 -o "${dl_path}.tmp" "${HF_BASE_URL}/${fname}" && validate_model_file "$ext" "${dl_path}.tmp"; then
      mv "${dl_path}.tmp" "$dl_path"
      if [ "$dl_path" != "$dest" ]; then
        cp "$dl_path" "$dest"
      fi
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

  # Check each candidate in strict priority order (local cache/data first, then download)
  # so a lower-priority file staged from a previous pass can never shadow a higher-priority tier.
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
      echo "[android-prep] Bundled $fname (local)"
      return 0
    fi

    if try_download_model "$ext" "$fname" "$dest"; then
      find "$ENGINE_ASSETS_DIR" -maxdepth 1 -type f -name "*.${ext}" ! -name "$fname" -delete
      echo "[android-prep] Bundled $fname (downloaded)"
      return 0
    fi
  done

  echo "[android-prep] ERROR: Could not resolve any *.${ext} model from: ${candidates[*]}" >&2
  return 1
}

case "$MODEL_TIER" in
  lite)
    rm -f "$ENGINE_ASSETS_DIR"/*.bin "$ENGINE_ASSETS_DIR"/*.tgrnn
    ;;
  20l)
    bundle_model_tier bin \
      "tiger-fivegram-tgrlm06-max.bin" \
      "tiger-fivegram-tgrlm06-25m.bin" \
      "tiger-fivegram-tgrlm06-21m.bin" \
      "tiger-fivegram-trie98m.bin" \
      "tiger-fivegram-trie48m.bin"
    bundle_model_tier tgrnn \
      "tiger-qwen3-tgrnn03-20l.tgrnn" \
      "tiger-qwen3-16l-768.tgrnn" \
      "tiger-qwen3-0.6b-16l.tgrnn" \
      "tiger-qwen3-tgrnn03-12l.tgrnn" \
      "tiger-qwen3-tgrnn03-10l.tgrnn"
    ;;
  10l)
    bundle_model_tier bin \
      "tiger-fivegram-tgrlm06-21m.bin" \
      "tiger-fivegram-tgrlm06-25m.bin" \
      "tiger-fivegram-tgrlm06-max.bin" \
      "tiger-fivegram-trie25m.bin" \
      "tiger-fivegram-trie35m.bin"
    bundle_model_tier tgrnn \
      "tiger-qwen3-tgrnn03-10l.tgrnn" \
      "tiger-qwen3-tgrnn03-12l.tgrnn" \
      "tiger-qwen-bpe-8l-v3.tgrnn" \
      "tiger-qwen-bpe-10l.tgrnn" \
      "tiger-qwen-bpe-8l.tgrnn" \
      "tiger-micro-6l.tgrnn" \
      "tiger-micro-4l.tgrnn"
    ;;
  *)
    echo "[android-prep] ERROR: Invalid TIGER_ANDROID_MODEL_TIER='${MODEL_TIER}' (expected: 10l, 20l, or lite)" >&2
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
        if fname.startswith("."): continue
        path = os.path.join(root, fname)
        rel = os.path.relpath(path, engine_dir).replace(os.sep, "/")
        if rel == "manifest.json": continue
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
print(f"[android-prep] Wrote manifest.json ({len(files)} files, stamp={manifest['bundle_stamp']})")
PY

NDK_ARGS=()
ALL_LIBS_PRESENT=1
IFS=',' read -ra ABI_LIST <<< "$ABIS"
for abi in "${ABI_LIST[@]}"; do
  trimmed="$(echo "$abi" | xargs)"
  if [ -n "$trimmed" ]; then
    NDK_ARGS+=("-t" "$trimmed")
    if [ ! -s "$JNI_LIBS_DIR/$trimmed/libtiger_ffi.so" ]; then
      ALL_LIBS_PRESENT=0
    fi
  fi
done

if [ "${TIGER_ANDROID_SKIP_NDK:-0}" = "1" ] && [ "${#NDK_ARGS[@]}" -gt 0 ] && [ "$ALL_LIBS_PRESENT" = "1" ]; then
  echo "[android-prep] Reusing pre-built libtiger_ffi.so (${ABIS}); skipping cargo-ndk."
else
  echo "[android-prep] Building libtiger_ffi.so via cargo-ndk (${ABIS})..."
  cargo ndk --platform 26 "${NDK_ARGS[@]}" -o "$JNI_LIBS_DIR" \
    build --release --manifest-path "$ROOT_DIR/Cargo.toml" -p tiger-ffi
fi
