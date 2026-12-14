#!/usr/bin/env bash
set -euo pipefail

# Build a static Cloudflare Pages (`*.pages.dev`) bundle in `pages-dist/`
# running the full Rust engine in WebAssembly (Web Worker) with:
#   - Compiled TGRDCT01 v5 core dictionary + 3-gram + embedded companion tables (`core.tigerdict`)
#   - Compact 5-gram (`TGRLM06` `tgrlm06-21m`/`25m`/`max` -> `TGRLM05` `trie25m` -> `TGRLM04` `trie35m`, split into <=19 MiB chunks)
#   - Compact Stage-2 reranker (`TGRNN03` `10l`/`12l` -> `TGRNN02` `8l-v3`/`10l`/`8l` -> `TGRNN01` `6l`/`4l`, split into <=19 MiB chunks)
#
# Every emitted file is verified to stay strictly under Cloudflare Pages' 25 MiB per-file limit.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-$ROOT_DIR/pages-dist}"
case "$OUT_DIR" in
  /*) ;;
  *)  OUT_DIR="$PWD/$OUT_DIR" ;;
esac
# Ensure Cargo discovers <repo>/.cargo/config.toml regardless of caller cwd.
cd "$ROOT_DIR"
DATA_DIR="$ROOT_DIR/data"
WASM_BINDGEN_VER="0.2.130"
BINARYEN_VER="version_133"
HF_BASE_URL="${TIGER_HF_BASE_URL:-https://huggingface.co/p0ny/tiger-mixed-ime/resolve/main}"

export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

echo "[pages] Building Tiger Mixed IME static WASM demo site -> $OUT_DIR"

# 1. Ensure Rust + wasm32-unknown-unknown target
if ! command -v cargo >/dev/null 2>&1; then
  echo "[pages] Installing rustup toolchain..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
fi

if ! rustup target list --installed | grep -qx "wasm32-unknown-unknown"; then
  echo "[pages] Adding wasm32-unknown-unknown target..."
  rustup target add wasm32-unknown-unknown
fi

# 2. Ensure matching wasm-bindgen CLI
ensure_wasm_bindgen() {
  if command -v wasm-bindgen >/dev/null 2>&1; then
    local cur
    cur="$(wasm-bindgen --version | awk '{print $2}')"
    if [ "$cur" = "$WASM_BINDGEN_VER" ]; then
      return 0
    fi
  fi
  echo "[pages] Downloading wasm-bindgen $WASM_BINDGEN_VER..."
  mkdir -p "$HOME/.local/bin"
  local tmpdir
  tmpdir="$(mktemp -d)"
  local arch os target_triple
  os="$(uname -s)"
  arch="$(uname -m)"
  if [ "$os" = "Linux" ] && [ "$arch" = "x86_64" ]; then
    target_triple="x86_64-unknown-linux-musl"
  elif [ "$os" = "Darwin" ] && [ "$arch" = "arm64" ]; then
    target_triple="aarch64-apple-darwin"
  elif [ "$os" = "Darwin" ] && [ "$arch" = "x86_64" ]; then
    target_triple="x86_64-apple-darwin"
  else
    echo "[pages] Falling back to cargo install wasm-bindgen-cli --version $WASM_BINDGEN_VER"
    cargo install --locked wasm-bindgen-cli --version "$WASM_BINDGEN_VER"
    rm -rf "$tmpdir"
    return 0
  fi
  curl -fsSL "https://github.com/wasm-bindgen/wasm-bindgen/releases/download/${WASM_BINDGEN_VER}/wasm-bindgen-${WASM_BINDGEN_VER}-${target_triple}.tar.gz" \
    | tar -xz -C "$tmpdir" --strip-components=1
  mv "$tmpdir/wasm-bindgen" "$HOME/.local/bin/wasm-bindgen"
  chmod +x "$HOME/.local/bin/wasm-bindgen"
  rm -rf "$tmpdir"
}
ensure_wasm_bindgen

# 2b. Ensure Binaryen wasm-opt for post-bindgen -Oz size optimization (non-fatal fallback)
ensure_wasm_opt() {
  if command -v wasm-opt >/dev/null 2>&1; then
    return 0
  fi
  local os arch target
  os="$(uname -s)"
  arch="$(uname -m)"
  if [ "$os" = "Linux" ] && [ "$arch" = "x86_64" ]; then
    target="x86_64-linux"
  elif [ "$os" = "Linux" ] && { [ "$arch" = "aarch64" ] || [ "$arch" = "arm64" ]; }; then
    target="aarch64-linux"
  elif [ "$os" = "Darwin" ] && [ "$arch" = "arm64" ]; then
    target="arm64-macos"
  elif [ "$os" = "Darwin" ] && [ "$arch" = "x86_64" ]; then
    target="x86_64-macos"
  else
    echo "[pages] WARNING: No prebuilt Binaryen wasm-opt for ${os}/${arch}; skipping wasm-opt download." >&2
    return 0
  fi
  echo "[pages] Downloading Binaryen ${BINARYEN_VER} (wasm-opt)..."
  mkdir -p "$HOME/.local/bin"
  local tmpdir
  tmpdir="$(mktemp -d)"
  if curl -fsSL --connect-timeout 10 --retry 2 \
      "https://github.com/WebAssembly/binaryen/releases/download/${BINARYEN_VER}/binaryen-${BINARYEN_VER}-${target}.tar.gz" \
      | tar -xz -C "$tmpdir" --strip-components=1; then
    rm -rf "$HOME/.local/binaryen"
    mv "$tmpdir" "$HOME/.local/binaryen"
    ln -sf "$HOME/.local/binaryen/bin/wasm-opt" "$HOME/.local/bin/wasm-opt"
    chmod +x "$HOME/.local/binaryen/bin/wasm-opt"
  else
    echo "[pages] WARNING: Failed to download Binaryen wasm-opt; continuing without wasm-opt -Oz." >&2
    rm -rf "$tmpdir"
  fi
}
ensure_wasm_opt

# 3. Resolve compact 5-gram (TGRLM06 -> TGRLM05 -> TGRLM04) and neural (TGRNN03 -> TGRNN02 -> TGRNN01) models in data/
try_download_model() {
  local fname="$1"
  local dest="$DATA_DIR/$fname"
  echo "[pages] Trying to fetch $fname from Hugging Face..."
  if command -v hf >/dev/null 2>&1; then
    if hf download p0ny/tiger-mixed-ime "$fname" --local-dir "$DATA_DIR" >/dev/null 2>&1 && [ -s "$dest" ]; then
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

resolve_model_tier() {
  local tier="$1"
  shift
  local entry fname label dest
  for entry in "$@"; do
    fname="${entry%%:*}"
    label="${entry#*:}"
    dest="$DATA_DIR/$fname"
    if [ -f "$dest" ] && [ -s "$dest" ]; then
      echo "[pages] Selected ${tier} model (local): $dest ($label)" >&2
      printf '%s:%s\n' "$fname" "$label"
      return 0
    fi
  done
  for entry in "$@"; do
    fname="${entry%%:*}"
    label="${entry#*:}"
    if try_download_model "$fname" >&2; then
      echo "[pages] Selected ${tier} model (downloaded): $DATA_DIR/$fname ($label)" >&2
      printf '%s:%s\n' "$fname" "$label"
      return 0
    fi
  done
  echo "[pages] ERROR: Failed to resolve any ${tier} model." >&2
  return 1
}

FG_RESOLVED="$(resolve_model_tier fivegram \
  "tiger-fivegram-tgrlm06-21m.bin:TGRLM06" \
  "tiger-fivegram-tgrlm06-25m.bin:TGRLM06" \
  "tiger-fivegram-tgrlm06-max.bin:TGRLM06-Max" \
  "tiger-fivegram-trie25m.bin:TGRLM05" \
  "tiger-fivegram-trie35m.bin:TGRLM04")"
FG_MODEL_FILE="${FG_RESOLVED%%:*}"
FG_MODEL_LABEL="${FG_RESOLVED#*:}"

NN_RESOLVED="$(resolve_model_tier neural \
  "tiger-qwen3-tgrnn03-10l.tgrnn:Tiger-Qwen3-TGRNN03-10L" \
  "tiger-qwen3-tgrnn03-12l.tgrnn:Tiger-Qwen3-TGRNN03-12L" \
  "tiger-qwen-bpe-8l-v3.tgrnn:Tiger-Qwen-BPE-8L-v3" \
  "tiger-qwen-bpe-10l.tgrnn:Tiger-Qwen-BPE-10L" \
  "tiger-qwen-bpe-8l.tgrnn:Tiger-Qwen-BPE-8L" \
  "tiger-micro-6l.tgrnn:Tiger-Micro-6L" \
  "tiger-micro-4l.tgrnn:Tiger-Micro-4L")"
NN_MODEL_FILE="${NN_RESOLVED%%:*}"
NN_MODEL_LABEL="${NN_RESOLVED#*:}"

# 4. Prepare clean output directory
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR/pkg" "$OUT_DIR/assets/models"

# 5. Compile TGRDCT01 v5 core dictionary (~9.3 MiB, with embedded TGRCMP01 companions)
echo "[pages] Compiling TGRDCT01 core dictionary..."
TIGER_FIVEGRAM_BIN=/nonexistent TIGER_NEURAL_BIN="" \
  cargo run --release --manifest-path "$ROOT_DIR/Cargo.toml" -p tiger-cli -- \
  dict-compile --data-dir "$DATA_DIR" --out "$OUT_DIR/assets/core.tigerdict"

# 6. Build WASM module with SIMD128 + fat LTO + abort/strip enabled, emit bindings, and run wasm-opt -Oz
echo "[pages] Building tiger-wasm (wasm32-unknown-unknown, +simd128, fat LTO, panic=abort, strip)..."
RUSTFLAGS="-C target-feature=+simd128" \
  CARGO_PROFILE_RELEASE_LTO=true \
  CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 \
  CARGO_PROFILE_RELEASE_PANIC=abort \
  CARGO_PROFILE_RELEASE_STRIP=true \
  cargo build --release --manifest-path "$ROOT_DIR/Cargo.toml" \
  --target wasm32-unknown-unknown -p tiger-wasm

wasm-bindgen --target web --no-typescript \
  --out-dir "$OUT_DIR/pkg" \
  "$ROOT_DIR/target/wasm32-unknown-unknown/release/tiger_wasm.wasm"

if command -v wasm-opt >/dev/null 2>&1; then
  WASM_BG="$OUT_DIR/pkg/tiger_wasm_bg.wasm"
  WASM_BEFORE="$(wc -c < "$WASM_BG" | tr -d ' ')"
  echo "[pages] Optimizing tiger_wasm_bg.wasm with wasm-opt -Oz..."
  if wasm-opt -Oz \
      --enable-simd \
      --enable-bulk-memory \
      --enable-mutable-globals \
      --enable-nontrapping-float-to-int \
      --enable-sign-ext \
      --enable-reference-types \
      --enable-multivalue \
      -o "${WASM_BG}.opt" \
      "$WASM_BG"; then
    mv "${WASM_BG}.opt" "$WASM_BG"
    WASM_AFTER="$(wc -c < "$WASM_BG" | tr -d ' ')"
    echo "[pages] wasm-opt -Oz: ${WASM_BEFORE} B -> ${WASM_AFTER} B"
  else
    echo "[pages] WARNING: wasm-opt -Oz failed; keeping unoptimized tiger_wasm_bg.wasm." >&2
    rm -f "${WASM_BG}.opt"
  fi
fi

# 7. Copy demo scenarios, opt-in packs, Web Worker, Cloudflare _headers, and inject WASM meta into index.html
# (tiger_roots.tsv, quick_symbols.tsv, and pinyin_lookup.tsv are embedded inside core.tigerdict v5.)
cp "$DATA_DIR/demo_sentences.json" "$OUT_DIR/assets/"
if [ -d "$DATA_DIR/packs/developer" ]; then
  mkdir -p "$OUT_DIR/assets/packs/developer"
  cp "$DATA_DIR/packs/developer/manifest.json" "$OUT_DIR/assets/packs/developer/"
  [ -f "$DATA_DIR/packs/developer/en.tsv" ] && cp "$DATA_DIR/packs/developer/en.tsv" "$OUT_DIR/assets/packs/developer/"
  [ -f "$DATA_DIR/packs/developer/zh_phrases.tsv" ] && cp "$DATA_DIR/packs/developer/zh_phrases.tsv" "$OUT_DIR/assets/packs/developer/"
fi
cp "$ROOT_DIR/crates/tiger-server/static/logo-icon.png" "$OUT_DIR/logo-icon.png"
cp "$ROOT_DIR/crates/tiger-server/static/favicon.png" "$OUT_DIR/favicon.png"
cp "$ROOT_DIR/web/worker.js" "$OUT_DIR/worker.js"
cp "$ROOT_DIR/web/_headers" "$OUT_DIR/_headers"

python3 - "$ROOT_DIR/crates/tiger-server/static/index.html" "$OUT_DIR" "$DATA_DIR" "$FG_MODEL_FILE" "$FG_MODEL_LABEL" "$NN_MODEL_FILE" "$NN_MODEL_LABEL" <<'PY'
import hashlib
import json
import math
import pathlib
import sys

src_html = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
out_dir = pathlib.Path(sys.argv[2])
data_dir = pathlib.Path(sys.argv[3])
fg_file, fg_label = sys.argv[4], sys.argv[5]
nn_file, nn_label = sys.argv[6], sys.argv[7]

dst_html = out_dir / "index.html"
dst_worker = out_dir / "worker.js"
pkg_dir = out_dir / "pkg"
assets_dir = out_dir / "assets"
models_dir = assets_dir / "models"

def sha10(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()[:10]

# 1. Content-version WASM JS + BG binaries so immutable caching is safe
wasm_bin = pkg_dir / "tiger_wasm_bg.wasm"
wasm_js = pkg_dir / "tiger_wasm.js"
wasm_rev = sha10(wasm_bin.read_bytes() + wasm_js.read_bytes())
versioned_wasm_name = f"tiger_wasm_bg.{wasm_rev}.wasm"
versioned_js_name = f"tiger_wasm.{wasm_rev}.js"
wasm_bin.rename(pkg_dir / versioned_wasm_name)
js_src = wasm_js.read_text(encoding="utf-8").replace("tiger_wasm_bg.wasm", versioned_wasm_name)
(pkg_dir / versioned_js_name).write_text(js_src, encoding="utf-8")
wasm_js.unlink()

# 2. Content-version core.tigerdict
core_dict = assets_dir / "core.tigerdict"
core_rev = sha10(core_dict.read_bytes())
versioned_core_name = f"core.{core_rev}.tigerdict"
core_dict.rename(assets_dir / versioned_core_name)

# 3. Split resolved 5-gram + Stage-2 neural models into content-addressed <25 MiB chunks
CHUNK_BYTES = 19 * 1024 * 1024  # Strictly under Cloudflare Pages 25 MiB limit

def split_model(filename: str, label: str):
    src = data_dir / filename
    raw = src.read_bytes()
    model_sha = sha10(raw)
    total = len(raw)
    n_parts = max(1, math.ceil(total / CHUNK_BYTES))
    parts = []
    for idx in range(n_parts):
        part_name = f"{filename}.{model_sha}.part{idx}"
        chunk = raw[idx * CHUNK_BYTES : (idx + 1) * CHUNK_BYTES]
        (models_dir / part_name).write_bytes(chunk)
        parts.append(part_name)
    return {
        "filename": filename,
        "label": label,
        "sha256_10": model_sha,
        "total_bytes": total,
        "parts": parts,
    }

fg_manifest = split_model(fg_file, fg_label)
nn_manifest = split_model(nn_file, nn_label)

# 4. Compute per-asset SHAs and overall bundle revision across all WASM + dict + pack + model assets
asset_rel_paths = [
    "demo_sentences.json",
    "packs/developer/manifest.json",
    "packs/developer/en.tsv",
    "packs/developer/zh_phrases.tsv",
]
asset_shas = {}
bundle_hasher = hashlib.sha256()
bundle_hasher.update(wasm_rev.encode("utf-8"))
bundle_hasher.update(core_rev.encode("utf-8"))
bundle_hasher.update(fg_manifest["sha256_10"].encode("utf-8"))
bundle_hasher.update(nn_manifest["sha256_10"].encode("utf-8"))
for rel in asset_rel_paths:
    p = assets_dir / rel
    if p.is_file():
        s = sha10(p.read_bytes())
        asset_shas[rel] = s
        bundle_hasher.update(f"{rel}:{s}".encode("utf-8"))

bundle_rev = bundle_hasher.hexdigest()[:10]

manifest = {
    "version": 2,
    "bundle_rev": bundle_rev,
    "fivegram": fg_manifest,
    "neural": nn_manifest,
}
(models_dir / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)

# 5. Stamp CACHE_NAME and versioned asset URLs into worker.js and index.html
worker_src = dst_worker.read_text(encoding="utf-8")
worker_src = worker_src.replace(
    'const CACHE_NAME = "tiger-mixed-ime-pages-v1";',
    f'const CACHE_NAME = "tiger-mixed-ime-pages-{bundle_rev}";',
    1,
)
worker_src = worker_src.replace("./pkg/tiger_wasm.js", f"./pkg/{versioned_js_name}", 1)
worker_src = worker_src.replace(
    "await initWasm();",
    f'await initWasm({{ module_or_path: "./pkg/{versioned_wasm_name}" }});',
    1,
)
worker_src = worker_src.replace("./assets/core.tigerdict", f"./assets/{versioned_core_name}", 1)
worker_src = worker_src.replace(
    "./assets/models/manifest.json",
    f"./assets/models/manifest.json?v={bundle_rev}",
    1,
)
for rel, s in asset_shas.items():
    worker_src = worker_src.replace(f"./assets/{rel}", f"./assets/{rel}?v={s}", 1)
dst_worker.write_text(worker_src, encoding="utf-8")

worker_rev = sha10(worker_src.encode("utf-8"))
meta_tag = '  <meta name="tiger-runtime" content="wasm" />\n'
if '<meta name="tiger-runtime"' not in src_html:
    src_html = src_html.replace("<title>", meta_tag + "  <title>", 1)
src_html = src_html.replace('new Worker("./worker.js"', f'new Worker("./worker.js?v={worker_rev}"', 1)
dst_html.write_text(src_html, encoding="utf-8")
PY

# 8. Enforce Cloudflare Pages 25 MiB per-file limit
echo "[pages] Verifying all files in $OUT_DIR are strictly < 25 MiB..."
python3 - "$OUT_DIR" <<'PY'
import pathlib
import sys

out_dir = pathlib.Path(sys.argv[1])
LIMIT = 25 * 1024 * 1024
total = 0
oversized = []
for p in sorted(out_dir.rglob("*")):
    if p.is_file():
        sz = p.stat().st_size
        total += sz
        rel = p.relative_to(out_dir)
        print(f"  {sz / 1048576:6.2f} MiB  {rel}")
        if sz >= LIMIT:
            oversized.append((str(rel), sz))
print(f"[pages] Total bundle size: {total / 1048576:.2f} MiB")
if oversized:
    for name, sz in oversized:
        print(f"ERROR: {name} is {sz} bytes (>= 25 MiB Cloudflare Pages limit)", file=sys.stderr)
    sys.exit(1)
PY

echo "[pages] Ready! Deploy with: npx wrangler pages deploy $OUT_DIR --project-name tiger-mixed-ime"
