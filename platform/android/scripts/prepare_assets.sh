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

try_download_model() {
  local fname="$1"
  local dest="$2"
  echo "[android-prep] Trying download $fname..."
  if command -v hf >/dev/null 2>&1; then
    if hf download p0ny/tiger-mixed-ime "$fname" --local-dir "$ENGINE_ASSETS_DIR" >/dev/null 2>&1 && [ -s "$dest" ]; then
      return 0
    fi
    rm -f "$dest"
    return 1
  else
    if curl -fsSL --retry 2 --retry-delay 2 -o "${dest}.tmp" "${HF_BASE_URL}/${fname}" && [ -s "${dest}.tmp" ]; then
      mv "${dest}.tmp" "$dest"
      return 0
    fi
    rm -f "${dest}.tmp"
    return 1
  fi
}

bundle_model_tier() {
  local ext="$1"
  shift
  local candidates=("$@")
  local fname dest src

  # 1. Prefer highest-priority candidate already present locally (data/, shared git data/, or staged assets/)
  for fname in "${candidates[@]}"; do
    dest="$ENGINE_ASSETS_DIR/$fname"
    src=""
    if [ -s "$DATA_DIR/$fname" ]; then
      src="$DATA_DIR/$fname"
    elif [ -n "$SHARED_GIT_DATA" ] && [ -s "$SHARED_GIT_DATA/$fname" ]; then
      src="$SHARED_GIT_DATA/$fname"
    elif [ -s "$dest" ]; then
      src="$dest"
    fi
    if [ -n "$src" ]; then
      find "$ENGINE_ASSETS_DIR" -maxdepth 1 -type f -name "*.${ext}" ! -name "$fname" -delete
      if [ "$src" != "$dest" ] && { [ ! -s "$dest" ] || [ "$src" -nt "$dest" ]; }; then
        cp "$src" "$dest"
      fi
      echo "[android-prep] Bundled $fname (local)"
      return 0
    fi
  done

  # 2. Fall back to downloading the highest-priority candidate available on Hugging Face
  find "$ENGINE_ASSETS_DIR" -maxdepth 1 -type f -name "*.${ext}" -delete
  for fname in "${candidates[@]}"; do
    dest="$ENGINE_ASSETS_DIR/$fname"
    if try_download_model "$fname" "$dest"; then
      echo "[android-prep] Bundled $fname (downloaded)"
      return 0
    fi
  done

  echo "[android-prep] ERROR: Could not resolve any *.${ext} model from: ${candidates[*]}" >&2
  return 1
}

if [ "${TIGER_ANDROID_LITE:-0}" = "1" ]; then
  rm -f "$ENGINE_ASSETS_DIR"/*.bin "$ENGINE_ASSETS_DIR"/*.tgrnn
else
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
fi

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
IFS=',' read -ra ABI_LIST <<< "$ABIS"
for abi in "${ABI_LIST[@]}"; do
  trimmed="$(echo "$abi" | xargs)"
  [ -n "$trimmed" ] && NDK_ARGS+=("-t" "$trimmed")
done

echo "[android-prep] Building libtiger_ffi.so via cargo-ndk (${ABIS})..."
cargo ndk --platform 26 "${NDK_ARGS[@]}" -o "$JNI_LIBS_DIR" \
  build --release --manifest-path "$ROOT_DIR/Cargo.toml" -p tiger-ffi
