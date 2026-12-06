#!/usr/bin/env bash
set -euo pipefail

# Build a static Cloudflare Pages (`*.pages.dev`) bundle in `pages-dist/`
# running the full Rust engine in WebAssembly (Web Worker) with:
#   - Compiled TGRDCT01 core dictionary + 3-gram (`core.tigerdict`, ~17.6 MiB)
#   - TGRLM04 5-gram (`tiger-fivegram-trie35m.bin`, 37.8 MiB -> 2x <=19 MiB chunks)
#   - Tiger-Qwen-BPE-8L Stage-2 reranker (`tiger-qwen-bpe-8l.tgrnn`, 27.4 MiB -> 2x <=19 MiB chunks)
#
# Every emitted file is verified to stay strictly under Cloudflare Pages' 25 MiB per-file limit.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-$ROOT_DIR/pages-dist}"
DATA_DIR="$ROOT_DIR/data"
WASM_BINDGEN_VER="0.2.130"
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

# 3. Ensure TGRLM04 + Tiger-Qwen-BPE-8L model binaries exist in data/
download_model_if_missing() {
  local fname="$1"
  local dest="$DATA_DIR/$fname"
  if [ -f "$dest" ] && [ -s "$dest" ]; then
    echo "[pages] Model present: $dest"
    return 0
  fi
  echo "[pages] Fetching $fname from Hugging Face..."
  if command -v hf >/dev/null 2>&1; then
    hf download p0ny/tiger-mixed-ime "$fname" --local-dir "$DATA_DIR"
  else
    curl -fL --retry 3 --retry-delay 2 -o "${dest}.tmp" "${HF_BASE_URL}/${fname}"
    mv "${dest}.tmp" "$dest"
  fi
}

download_model_if_missing "tiger-fivegram-trie35m.bin"
download_model_if_missing "tiger-qwen-bpe-8l.tgrnn"

# 4. Prepare clean output directory
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR/pkg" "$OUT_DIR/assets/models"

# 5. Compile TGRDCT01 core dictionary (~17.6 MiB)
echo "[pages] Compiling TGRDCT01 core dictionary..."
TIGER_FIVEGRAM_BIN=/nonexistent TIGER_NEURAL_BIN="" \
  cargo run --release --manifest-path "$ROOT_DIR/Cargo.toml" -p tiger-cli -- \
  dict-compile --data-dir "$DATA_DIR" --out "$OUT_DIR/assets/core.tigerdict"

# 6. Build WASM module with SIMD128 + thin LTO enabled and emit web bindings
echo "[pages] Building tiger-wasm (wasm32-unknown-unknown, +simd128, thin LTO)..."
RUSTFLAGS="-C target-feature=+simd128" \
  CARGO_PROFILE_RELEASE_LTO=thin \
  CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 \
  cargo build --release --manifest-path "$ROOT_DIR/Cargo.toml" \
  --target wasm32-unknown-unknown -p tiger-wasm

wasm-bindgen --target web --no-typescript \
  --out-dir "$OUT_DIR/pkg" \
  "$ROOT_DIR/target/wasm32-unknown-unknown/release/tiger_wasm.wasm"

# 7. Copy companion TSVs, demo scenarios, Web Worker, Cloudflare _headers, and inject WASM meta into index.html
cp "$DATA_DIR/tiger_roots.tsv" "$OUT_DIR/assets/"
cp "$DATA_DIR/quick_symbols.tsv" "$OUT_DIR/assets/"
cp "$DATA_DIR/pinyin_lookup.tsv" "$OUT_DIR/assets/"
cp "$DATA_DIR/demo_sentences.json" "$OUT_DIR/assets/"
if [ -d "$DATA_DIR/packs/developer" ]; then
  mkdir -p "$OUT_DIR/assets/packs/developer"
  cp "$DATA_DIR/packs/developer/manifest.json" "$OUT_DIR/assets/packs/developer/"
  [ -f "$DATA_DIR/packs/developer/en.tsv" ] && cp "$DATA_DIR/packs/developer/en.tsv" "$OUT_DIR/assets/packs/developer/"
  [ -f "$DATA_DIR/packs/developer/zh_phrases.tsv" ] && cp "$DATA_DIR/packs/developer/zh_phrases.tsv" "$OUT_DIR/assets/packs/developer/"
fi
cp "$ROOT_DIR/web/worker.js" "$OUT_DIR/worker.js"
cp "$ROOT_DIR/web/_headers" "$OUT_DIR/_headers"

python3 - "$ROOT_DIR/crates/tiger-server/static/index.html" "$OUT_DIR/index.html" "$OUT_DIR/worker.js" "$OUT_DIR/pkg/tiger_wasm_bg.wasm" "$DATA_DIR" "$OUT_DIR/assets/models" <<'PY'
import hashlib
import json
import math
import pathlib
import sys

src_html = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
dst_html = pathlib.Path(sys.argv[2])
dst_worker = pathlib.Path(sys.argv[3])
wasm_bin = pathlib.Path(sys.argv[4])
data_dir = pathlib.Path(sys.argv[5])
models_dir = pathlib.Path(sys.argv[6])

wasm_rev = hashlib.sha256(wasm_bin.read_bytes()).hexdigest()[:10]
worker_src = dst_worker.read_text(encoding="utf-8")
worker_src = worker_src.replace('./pkg/tiger_wasm.js', f'./pkg/tiger_wasm.js?v={wasm_rev}', 1)
worker_src = worker_src.replace('await initWasm();', f'await initWasm({{ module_or_path: "./pkg/tiger_wasm_bg.wasm?v={wasm_rev}" }});', 1)
dst_worker.write_text(worker_src, encoding="utf-8")

meta_tag = '  <meta name="tiger-runtime" content="wasm" />\n'
if '<meta name="tiger-runtime"' not in src_html:
    src_html = src_html.replace("<title>", meta_tag + "  <title>", 1)
src_html = src_html.replace('new Worker("./worker.js"', f'new Worker("./worker.js?v={wasm_rev}"', 1)
dst_html.write_text(src_html, encoding="utf-8")

CHUNK_BYTES = 19 * 1024 * 1024  # Strictly under Cloudflare Pages 25 MiB limit

def split_model(filename: str, label: str):
    src = data_dir / filename
    raw = src.read_bytes()
    total = len(raw)
    n_parts = max(1, math.ceil(total / CHUNK_BYTES))
    parts = []
    for idx in range(n_parts):
        part_name = f"{filename}.part{idx}"
        chunk = raw[idx * CHUNK_BYTES : (idx + 1) * CHUNK_BYTES]
        (models_dir / part_name).write_bytes(chunk)
        parts.append(part_name)
    return {
        "filename": filename,
        "label": label,
        "total_bytes": total,
        "parts": parts,
    }

manifest = {
    "version": 1,
    "fivegram": split_model("tiger-fivegram-trie35m.bin", "TGRLM04"),
    "neural": split_model("tiger-qwen-bpe-8l.tgrnn", "Tiger-Qwen-BPE-8L"),
}
(models_dir / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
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
