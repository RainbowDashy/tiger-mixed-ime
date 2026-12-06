#!/usr/bin/env bash
set -euo pipefail

# Prepare bundled offline assets + 16 KB page-aligned JNI shared libraries for Android:
#   1. Compile `core.tigerdict` (~17.6 MiB TGRDCT01)
#   2. Copy companion TSVs + bundle `tiger-fivegram-trie35m.bin` (37.8 MiB) + `tiger-qwen-bpe-8l.tgrnn` (27.4 MiB)
#   3. Copy `settings.html` for in-process WebView TigerBridge hosting
#   4. Cross-compile `libtiger_ffi.so` via `cargo-ndk` (`-Wl,-z,max-page-size=16384`)

ANDROID_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT_DIR="$(cd "$ANDROID_DIR/../.." && pwd)"
DATA_DIR="$ROOT_DIR/data"
ASSETS_DIR="$ANDROID_DIR/app/src/main/assets"
ENGINE_ASSETS_DIR="$ASSETS_DIR/engine"
JNI_LIBS_DIR="$ANDROID_DIR/app/src/main/jniLibs"
HF_BASE_URL="${TIGER_HF_BASE_URL:-https://huggingface.co/p0ny/tiger-mixed-ime/resolve/main}"
ABIS="${TIGER_ANDROID_ABIS:-arm64-v8a}"

export PATH="$HOME/.cargo/bin:$PATH"

# Locate NDK automatically if ANDROID_NDK_HOME is unset
if [ -z "${ANDROID_NDK_HOME:-}" ]; then
  SDK_CANDIDATE="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}"
  if [ -d "$SDK_CANDIDATE/ndk" ]; then
    LATEST_NDK="$(ls -1 "$SDK_CANDIDATE/ndk" | sort -V | tail -n 1)"
    if [ -n "$LATEST_NDK" ]; then
      export ANDROID_NDK_HOME="$SDK_CANDIDATE/ndk/$LATEST_NDK"
    fi
  fi
fi

mkdir -p "$ENGINE_ASSETS_DIR" "$JNI_LIBS_DIR"

# 1. Compile TGRDCT01 binary dictionary (`core.tigerdict`) if missing or stale
if [ ! -s "$ENGINE_ASSETS_DIR/core.tigerdict" ] || \
   [ "$DATA_DIR/tigress.dict.yaml" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ] || \
   [ "$DATA_DIR/en_lexicon.tsv" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ] || \
   [ "$DATA_DIR/zh_lm.tsv" -nt "$ENGINE_ASSETS_DIR/core.tigerdict" ]; then
  echo "[android-prep] Compiling core.tigerdict..."
  TIGER_FIVEGRAM_BIN=/nonexistent TIGER_NEURAL_BIN="" \
    cargo run --release --manifest-path "$ROOT_DIR/Cargo.toml" -p tiger-cli -- \
    dict-compile --data-dir "$DATA_DIR" --out "$ENGINE_ASSETS_DIR/core.tigerdict"
fi

# 2. Copy companion TSVs, opt-in domain packs, and settings.html
cp "$DATA_DIR/tiger_roots.tsv" "$ENGINE_ASSETS_DIR/tiger_roots.tsv"
cp "$DATA_DIR/quick_symbols.tsv" "$ENGINE_ASSETS_DIR/quick_symbols.tsv"
cp "$DATA_DIR/pinyin_lookup.tsv" "$ENGINE_ASSETS_DIR/pinyin_lookup.tsv"
rm -rf "$ENGINE_ASSETS_DIR/packs"
if [ -d "$DATA_DIR/packs" ]; then
  cp -R "$DATA_DIR/packs" "$ENGINE_ASSETS_DIR/packs"
fi
cp "$ROOT_DIR/crates/tiger-server/static/settings.html" "$ASSETS_DIR/settings.html"

# 3. Resolve & bundle offline TGRLM04 + Tiger-Qwen-BPE-8L models (unless TIGER_ANDROID_LITE=1)
SHARED_GIT_DATA=""
if command -v git >/dev/null 2>&1; then
  COMMON_GIT="$(git -C "$ROOT_DIR" rev-parse --git-common-dir 2>/dev/null || true)"
  if [ -n "$COMMON_GIT" ]; then
    SHARED_ROOT="$(cd "$ROOT_DIR" && cd "$(dirname "$COMMON_GIT")" && pwd)"
    if [ -d "$SHARED_ROOT/data" ]; then
      SHARED_GIT_DATA="$SHARED_ROOT/data"
    fi
  fi
fi

bundle_model() {
  local fname="$1"
  local dest="$ENGINE_ASSETS_DIR/$fname"
  if [ -s "$dest" ]; then
    return 0
  fi
  if [ -s "$DATA_DIR/$fname" ]; then
    echo "[android-prep] Copying $fname from $DATA_DIR..."
    cp "$DATA_DIR/$fname" "$dest"
    return 0
  fi
  if [ -n "$SHARED_GIT_DATA" ] && [ -s "$SHARED_GIT_DATA/$fname" ]; then
    echo "[android-prep] Copying $fname from shared repo $SHARED_GIT_DATA..."
    cp "$SHARED_GIT_DATA/$fname" "$dest"
    return 0
  fi
  echo "[android-prep] Downloading $fname from Hugging Face..."
  if command -v hf >/dev/null 2>&1; then
    hf download p0ny/tiger-mixed-ime "$fname" --local-dir "$ENGINE_ASSETS_DIR"
  else
    curl -fL --retry 3 --retry-delay 2 -o "${dest}.tmp" "${HF_BASE_URL}/${fname}"
    mv "${dest}.tmp" "$dest"
  fi
}

if [ "${TIGER_ANDROID_LITE:-0}" = "1" ]; then
  rm -f "$ENGINE_ASSETS_DIR/tiger-fivegram-trie35m.bin" "$ENGINE_ASSETS_DIR/tiger-qwen-bpe-8l.tgrnn"
else
  bundle_model "tiger-fivegram-trie35m.bin"
  bundle_model "tiger-qwen-bpe-8l.tgrnn"
fi

# 4. Write deterministic manifest.json so runtime extraction validates exact file sizes in <1ms
python3 - "$ENGINE_ASSETS_DIR" <<'PY'
import hashlib, json, os, sys
engine_dir = sys.argv[1]
files = []
fingerprint = hashlib.sha256()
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
        # Hash header + tail + size for instant deterministic stamp across 85 MB assets
        h = hashlib.sha256()
        with open(path, "rb") as f:
            head = f.read(65536)
            h.update(head)
            if size > 65536:
                f.seek(max(0, size - 65536))
                h.update(f.read(65536))
        digest = h.hexdigest()[:16]
        fingerprint.update(f"{rel}:{size}:{digest}\n".encode())
        files.append({"name": rel, "size": size, "stamp": digest})

manifest = {
    "bundle_stamp": fingerprint.hexdigest()[:24],
    "files": files,
}
with open(os.path.join(engine_dir, "manifest.json"), "w", encoding="utf-8") as out:
    json.dump(manifest, out, indent=2)
print(f"[android-prep] Wrote manifest.json ({len(files)} files, stamp={manifest['bundle_stamp']})")
PY

# 5. Build JNI shared library (`libtiger_ffi.so`) for each requested ABI
NDK_ARGS=()
IFS=',' read -ra ABI_LIST <<< "$ABIS"
for abi in "${ABI_LIST[@]}"; do
  trimmed="$(echo "$abi" | xargs)"
  if [ -n "$trimmed" ]; then
    NDK_ARGS+=("-t" "$trimmed")
  fi
done

echo "[android-prep] Building libtiger_ffi.so via cargo-ndk (${ABIS})..."
cargo ndk --platform 26 "${NDK_ARGS[@]}" -o "$JNI_LIBS_DIR" \
  build --release --manifest-path "$ROOT_DIR/Cargo.toml" -p tiger-ffi
