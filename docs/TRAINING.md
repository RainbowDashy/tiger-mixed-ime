# Language model and neural reranker training runbook

This runbook covers reproducing, pruning, distilling, calibrating, and verifying `tiger-mixed-ime`'s language models and core lexicon data:

- Stage-1 Reverse-History Context Trie 5-grams (`TGRLM05`, `TGRLM04`, and `TCSKNM03` v2): `96.85 MiB` `TGRLM05-Max` (`data/tiger-fivegram-trie98m.bin`, lossless succinct recompression of `137.99 MiB` `TGRLM04-Max` `tiger-fivegram-trie135m.bin`, `19,500` vocab, `13.40M` 4+5-grams from `680M` decontaminated chars), `48.11 MiB` `TGRLM05` (`data/tiger-fivegram-trie48m.bin`, `4.74M` 4+5-grams), `26.48 MiB` `TGRLM05` (`data/tiger-fivegram-trie25m.bin`, `2.17M` 4+5-grams, Tiger same-2code homocode-margin pruned), `37.79 MiB` `TGRLM04` (`data/tiger-fivegram-trie35m.bin`, `16,500` vocab, `2.25M` 4+5-grams), and `26.53 MiB` bucketed 5-gram (`data/tiger-fivegram-prune25m.bin`), loaded via zero-copy `mmap` in [fivegram.rs](../crates/tiger-core/src/fivegram.rs).
- Stage-2 BPE neural rerankers (`TGRNN02` v2): compact `e4_l4` (`FLAG_EMB_INT4_G64 | FLAG_EXACT_LOG_Z`, `arch_flags = 127`) models `21.21 MB` `Tiger-Qwen-BPE-8L-v3` (`data/tiger-qwen-bpe-8l-v3.tgrnn`, compact default), `25.15 MB` `Tiger-Qwen-BPE-10L` (`data/tiger-qwen-bpe-10l.tgrnn`), and `76.99 MB` `Tiger-Qwen3-16L-768` (`data/tiger-qwen3-16l-768.tgrnn`); plus `e8_l4` models `309.64 MB` `Tiger-Qwen3-0.6B-28L` (`data/tiger-qwen3-0.6b-28l.tgrnn`, Exact-Z accuracy ceiling), `191.57 MB` `Tiger-Qwen3-0.6B-16L` (`data/tiger-qwen3-0.6b-16l.tgrnn`, BI-selected 16L Exact-Z), `28.77 MB` `Tiger-Qwen-BPE-8L` (`data/tiger-qwen-bpe-8l.tgrnn`, SNLM), and `77.43 MB` `Tiger-Qwen-BPE-12L-768` (`data/tiger-qwen-bpe-12l.tgrnn`), using `Group-64 4-bit` (`e4_l4`) or `int8` (`e8_l4`) embeddings, `Group-64 4-bit affine` layers, and byte-level BPE in [neural.rs](../crates/tiger-core/src/neural.rs).
- Stage-2 compact character rerankers (`TGRNN01` v1): `7.94 MB` `Tiger-Micro-6L` (`data/tiger-micro-6l.tgrnn`) and `3.83 MB` `Tiger-Micro-4L` (`data/tiger-micro-4l.tgrnn`), per-row `int8` character Transformers for memory-constrained deployments.
- Built-in 3-gram and lexicon builders: [tools/distill_builtin_lm.py](../tools/distill_builtin_lm.py) distills `data/zh_lm.tsv` (`U`/`B`/`T`/`W`/`X`), [tools/build_data.py](../tools/build_data.py) builds `data/en_lexicon.tsv`, `data/demo_sentences.json`, and `data/packs/developer/*`, and [tools/build_companion_data.py](../tools/build_companion_data.py) builds `data/tiger_roots.tsv`, `data/pinyin_lookup.tsv`, and `data/quick_symbols.tsv`.
- Teacher ceiling evaluator: 8B-14B causal-LM upper-bound scorer and error decomposition ([tools/colab_eval_teacher_ceiling.py](../tools/colab_eval_teacher_ceiling.py)).

For Google Colab machine selection, XLA static-shape rules, OOM prevention, and runtime teardown, read [docs/COLAB.md](COLAB.md). For Stage-2 margin gating, prefix-tree `4x16` SIMD GEMM, `AsyncEngineHost`, orthogonal convex fusion equations, and causal waterfall attribution, see [docs/METHODOLOGY.md](METHODOLOGY.md). For Tiger 2/3/4-code lattice rules and Scheme-A keybindings, see [docs/DESIGN.md](DESIGN.md).

## 1. Architecture and model tiers

| Tier | Asset and format | Footprint | Execution point | Primary responsibility |
| :--- | :--- | :---: | :--- | :--- |
| Stage-1 base | [data/zh_lm.tsv](../data/zh_lm.tsv) -> `TGRDCT01` v4 `core.tigerdict` | `9.19 MiB` (`11 MB` TSV) | Every lattice edge inside beam search (`beam = 48`) | Monotonic word cohesion (`W`; opt-in tech compounds in `data/packs/developer/`), internal pair cohesion, `2code` 4-key `ZhCompound2` bridges, character 3-grams, and ZH/EN boundary bonuses (`X`). |
| Stage-1 5-gram *(optional)* | `data/tiger-fivegram-trie{98m,48m,25m}.bin` (`TGRLM05`), `data/tiger-fivegram-trie{135m,35m}.bin` (`TGRLM04`), or `TCSKNM03` | `26.48–96.85 MiB` (`TGRLM05`) / `37.79–137.99 MiB` (`TGRLM04`) | Every CJK character transition inside beam search (`beam = 64` std / `96` `2code`, 4-char `fg_hist` Markov state) | Beam recall and backoff-aware `W` cohesion, lifting `chime_holdout` `2code` Hit@5 from `89.01%` (`3g`) to `98.51%` (`trie25m`) and `98.91%` (`trie48m`). |
| Stage-2 compact BPE reranker *(default optional)* | `data/tiger-qwen-bpe-8l-v3.tgrnn` (`21.21 MB`), `data/tiger-qwen-bpe-10l.tgrnn` (`25.15 MB`), `data/tiger-qwen3-16l-768.tgrnn` (`76.99 MB`) (`TGRNN02` v2 `e4_l4` Exact-Z), or `data/tiger-qwen-bpe-8l.tgrnn` (`28.77 MB` `e8_l4` SNLM) | `21.21–76.99 MB` | Post-beam on Top-5/Top-8 (`standard`) or Top-24 (`2code` cruise) complete hypotheses | Zero-`SNLM`-miss `Exact-Z` (`arch_flags = 127`) or `< 30 ms` sync `SNLM` subword disambiguation (`0.15–0.39 ms` `fast_p99` via `AsyncEngineHost`). |
| Stage-2 intact-width Exact-Z SLM *(optional)* | `data/tiger-qwen3-0.6b-28l.tgrnn` (`309.64 MB`) or `data/tiger-qwen3-0.6b-16l.tgrnn` (`191.57 MB`) (`TGRNN02` v2 `e8_l4` Exact-Z) | `309.64 MB` / `191.57 MB` | Post-beam on Top-5/Top-8 (`standard`) or Top-24 (`2code` cruise) complete hypotheses | High-capacity CJK-first `32,768`-vocab BPE reranking with streaming `Exact-Z` (`arch_flags = 63`), reaching `97.13%` (`97.62%` `ctx`) on `chime_holdout` `2code`. |
| Stage-2 compact char reranker *(optional)* | `data/tiger-micro-6l.tgrnn` (`7.94 MB`) or `data/tiger-micro-4l.tgrnn` (`3.83 MB`) (`TGRNN01` v1 `int8`) | `7.94 MB` / `3.83 MB` | Post-beam on Top-8 (`standard`) / Top-24 (`2code` cruise) complete hypotheses | Lightweight semantic reranking when disk or RAM footprint must stay under `10 MB`. |

## 2. Data hygiene, built-in data builders, and benchmark decontamination

### Rebuilding tracked lexicon and built-in 3-gram assets

- Run `python3 tools/build_data.py` (supports `--only en_lexicon|developer_pack|demo_sentences`) to validate and emit `data/en_lexicon.tsv`, `data/packs/developer/{manifest.json,en.tsv,zh_phrases.tsv}`, and `data/demo_sentences.json`.
- Run `python3 tools/distill_builtin_lm.py` (reads `TIGER_FIVEGRAM_BIN` when it points to a `TCSKNM03` binary, otherwise falls back to `data/sentence-fivegram-mobile.bin`, plus `data/tigress*.yaml`) to distill the 5-section `data/zh_lm.tsv` (`U`/`B`/`T`/`W`/`X`).
- Run `python3 tools/build_companion_data.py` to regenerate `data/tiger_roots.tsv`, `data/pinyin_lookup.tsv`, and `data/quick_symbols.tsv`.

### Corpus roles

- Blind holdouts (never train on, mine negatives from, or tune hyperparameters on): `benchmarks/external/chime_holdout.tsv` (`1,010`), `benchmarks/external/wanxiang_suite.tsv` (`399`), `benchmarks/external/hufu_100.txt` (`99`), and [benchmarks/sentences_suite.tsv](../benchmarks/sentences_suite.tsv) (`91`).
- Dev calibration only: `benchmarks/external/chime_dev.tsv` (`1,258`), used solely for QAT validation monitoring, soup selection, and grid-calibrating fusion and gate parameters across `3g`, `5g_std`, and `5g_2code`.
- Permitted distillation and streaming sources (after blocklist filtering): `benchmarks/external/hufu_50k.txt`, `BAAI/CCI3-HQ` (fallback `Skywork/SkyPile-150B`), `opencsg/Fineweb-Edu-Chinese-V2.1`, `BAAI/IndustryCorpus2*`, and `BelleGroup/train_2M_CN`. `COIG-CQIA` and `clue` are excluded due to overlap risk with public Chinese NLP and IME evaluation suites.

### Regenerating `eval_decontam_blocklist.json.gz`

Fetch external benchmark suites via [tools/fetch_external_benchmarks.py](../tools/fetch_external_benchmarks.py), then generate the exact-line and CJK 5-gram blocklist (`2,711` normalized lines and `17,282` CJK substrings/5-grams) plus a decontaminated `hufu_50k` split:

```bash
python3 tools/fetch_external_benchmarks.py

python3 - <<'PY'
import gzip, json
from pathlib import Path
from tools.colab_common import PUNCT_STRIP, is_cjk_cp

EVAL_FILES = [
    Path("benchmarks/sentences_suite.tsv"),
    Path("benchmarks/external/chime_dev.tsv"),
    Path("benchmarks/external/chime_holdout.tsv"),
    Path("benchmarks/external/wanxiang_suite.tsv"),
    Path("benchmarks/external/hufu_100.txt"),
]
blocked_lines, blocked_5grams = set(), set()
for path in EVAL_FILES:
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        cols = s.split("\t")
        exp = cols[5] if len(cols) >= 6 else (cols[1] if len(cols) >= 2 else s)
        for alt in exp.split("|"):
            norm = "".join(c for c in alt.strip() if c not in PUNCT_STRIP).strip()
            if not norm:
                continue
            blocked_lines.add(norm)
            cjk = "".join(c for c in norm if is_cjk_cp(ord(c)))
            if len(cjk) >= 5:
                blocked_5grams.update(cjk[i : i + 5] for i in range(len(cjk) - 4))
            elif len(cjk) >= 2:
                blocked_5grams.add(cjk)

out_blocklist = Path("benchmarks/nbest/eval_decontam_blocklist.json.gz")
out_blocklist.parent.mkdir(parents=True, exist_ok=True)
with gzip.open(out_blocklist, "wt", encoding="utf-8") as f:
    json.dump({"blocked_lines": sorted(blocked_lines), "blocked_5grams": sorted(blocked_5grams)}, f, ensure_ascii=False)

no_space_lines = {"".join(x.split()) for x in blocked_lines} | blocked_lines
clean_hufu = []
for raw in Path("benchmarks/external/hufu_50k.txt").read_text(encoding="utf-8").splitlines():
    norm = "".join(c for c in raw.strip() if c not in PUNCT_STRIP).strip()
    if not norm or norm in no_space_lines or "".join(norm.split()) in no_space_lines:
        continue
    cjk = "".join(c for c in norm if is_cjk_cp(ord(c)))
    if cjk not in blocked_5grams and not any(cjk[i : i + 5] in blocked_5grams for i in range(max(0, len(cjk) - 4))):
        clean_hufu.append(raw.strip())
Path("benchmarks/external/hufu_50k_decontam.txt").write_text("\n".join(clean_hufu) + "\n", encoding="utf-8")
PY
```

All training scripts ([colab_build_fivegram.py](../tools/colab_build_fivegram.py), [colab_train_tgrnn02_qwen_bpe.py](../tools/colab_train_tgrnn02_qwen_bpe.py), [colab_train_tgrnn02_12l.py](../tools/colab_train_tgrnn02_12l.py), [colab_train_tgrnn02_qwen06b.py](../tools/colab_train_tgrnn02_qwen06b.py), [colab_train_tiger_micro_tpu.py](../tools/colab_train_tiger_micro_tpu.py), and [colab_train_tiger_micro.py](../tools/colab_train_tiger_micro.py)) load `eval_decontam_blocklist.json.gz` via [tools/colab_common.py](../tools/colab_common.py) and drop any clause or sentence matching `blocked_lines` or containing any 5-character CJK window in `blocked_5grams`.

For gated HuggingFace datasets (`BAAI/CCI3-HQ`, `BAAI/IndustryCorpus2`), accept access terms on HuggingFace and supply `HF_TOKEN` via Colab Secrets (`google.colab.userdata`) or `/content/.hf.env` (`load_hf_token_silently` checks Colab Secrets first, then loads and immediately unlinks `/content/.hf.env`).

## 3. Exporting N-best lattices and teacher ceilings

### Exporting pure Stage-1 `tiger_nbest_v1` snapshots

Always pass `--no-neural` to `sentence-bench --dump-nbest` ([sentence-bench.rs](../crates/tiger-core/src/bin/sentence-bench.rs)) so an existing `.tgrnn` artifact on disk does not pre-rerank Stage-1 candidates (`--top-k` defaults to `16` when `--dump-nbest` is set):

```bash
mkdir -p benchmarks/nbest

# 1. Pure 3-gram Stage-1 dev and blind holdout splits (standard + 2code)
for pair in \
  "chime_dev.tsv:chime_dev_3g_std:standard" \
  "chime_dev.tsv:chime_dev_3g_2code:2code" \
  "chime_holdout.tsv:chime_holdout_3g_std:standard" \
  "chime_holdout.tsv:chime_holdout_3g_2code:2code" \
  "wanxiang_suite.tsv:wanxiang_3g_std:standard" \
  "hufu_100.txt:hufu100_3g_std:standard"; do
  IFS=: read -r src name mode <<< "$pair"
  TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
    --no-neural --code-mode "$mode" --corpus "benchmarks/external/$src" \
    --dump-nbest "benchmarks/nbest/${name}.jsonl"
  gzip -f "benchmarks/nbest/${name}.jsonl"
done

# 2. TGRLM04 5-gram Stage-1 dev splits (for 5g_std and 5g_2code calibration)
for pair in "chime_dev.tsv:chime_dev_trie35m_std:standard" "chime_dev.tsv:chime_dev_trie35m_2code:2code"; do
  IFS=: read -r src name mode <<< "$pair"
  TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
    --no-neural --code-mode "$mode" --corpus "benchmarks/external/$src" \
    --dump-nbest "benchmarks/nbest/${name}.jsonl"
  gzip -f "benchmarks/nbest/${name}.jsonl"
done

# 3. Decontaminated hufu_50k and multi-domain distillation splits (58,328 Top-16 lattices total)
for mode in std 2code; do
  cm=$([ "$mode" = "std" ] && echo "standard" || echo "2code")
  TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
    --no-neural --code-mode "$cm" --limit 5000 --seed 20261204 \
    --corpus benchmarks/external/hufu_50k_decontam.txt \
    --dump-nbest "benchmarks/nbest/distill_hufu_3g_${mode}.jsonl"
  gzip -f "benchmarks/nbest/distill_hufu_3g_${mode}.jsonl"
done

TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
  --no-neural --code-mode 2code --limit 20000 --seed 20261204 \
  --corpus benchmarks/external/hufu_50k_decontam.txt \
  --dump-nbest benchmarks/nbest/distill_hufu_5g_2code_20k.jsonl && gzip -f benchmarks/nbest/distill_hufu_5g_2code_20k.jsonl

TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
  --no-neural --code-mode 2code --limit 24000 --seed 20261205 \
  --corpus benchmarks/external/multidomain_24k_decontam.txt \
  --dump-nbest benchmarks/nbest/distill_multidomain_5g_2code_24k.jsonl && gzip -f benchmarks/nbest/distill_multidomain_5g_2code_24k.jsonl

TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --code-mode 2code --limit 8000 --seed 20261205 \
  --corpus benchmarks/external/multidomain_24k_decontam.txt \
  --dump-nbest benchmarks/nbest/distill_multidomain_3g_2code_8k.jsonl && gzip -f benchmarks/nbest/distill_multidomain_3g_2code_8k.jsonl
```

### Measuring teacher ceilings on Colab GPU

[tools/colab_eval_teacher_ceiling.py](../tools/colab_eval_teacher_ceiling.py) (notebook: [colab/eval_teacher_ceiling.ipynb](../colab/eval_teacher_ceiling.ipynb)) scores unique `(context_prefix, candidate_text, need_closure)` tuples with exact causal-LM token log-probabilities, sets `eos_lp = 0.0` whenever `has_incomplete_tail == true`, guards context-free symmetric substitutions (`你 <-> 您`, `他 <-> 她 <-> 它`), calibrates `(alpha, beta, gamma, margin_tau)` solely on `--dev`, and decomposes remaining errors into `Rerank_Gain`, `Recall_Gap`, and `Bayes_Floor`:

```bash
python3 tools/colab_eval_teacher_ceiling.py --self-test

python3 tools/colab_eval_teacher_ceiling.py \
  --teacher Qwen/Qwen3-14B-Base --dtype auto --batch-size 32 \
  --dev /content/nbest/chime_dev_3g_std.jsonl.gz \
  --eval /content/nbest/chime_holdout_3g_std.jsonl.gz \
         /content/nbest/wanxiang_3g_std.jsonl.gz \
         /content/nbest/hufu100_3g_std.jsonl.gz \
  --score-cache /content/cache/scores_qwen3_14b.json.gz \
  --out-json /content/reports/report_qwen3_14b_3g_std.json
```

## 4. Stage-1 compact 5-gram runbook (High-RAM CPU)

[tools/colab_build_fivegram.py](../tools/colab_build_fivegram.py) (notebook: [colab/build_fivegram.ipynb](../colab/build_fivegram.ipynb)) builds `data/tiger-fivegram-trie35m.bin` (`37.79 MB` `TGRLM04`), `data/tiger-fivegram-trie135m.bin` (`137.99 MB` `TGRLM04-Max`, `--max-135m`), or `data/tiger-fivegram-prune25m.bin` (`26.53 MB` `TCSKNM03` v2, `--format tcsknm03`) on a Colab `CPU + High-RAM` (`50+ GB` RAM) runtime.

```bash
python3 tools/colab_build_fivegram.py --self-test

# 1. Standard 37.79 MB TGRLM04 (420M decontaminated chars, 16,500 vocab, 2.25M 4+5-grams)
pip install -q "datasets>=2.20.0" "huggingface_hub>=0.24.0"
python3 /content/colab_build_fivegram.py \
  --format tgrlm04 --corpus-mix v2 \
  --tigress-dict /content/tigress.dict.yaml --zh-lm /content/zh_lm.tsv \
  --blocklist /content/eval_decontam_blocklist.json.gz --hf-env /content/.hf.env \
  --work-dir /content/fivegram_work --out-bin /content/tiger-fivegram-trie35m.bin \
  --out-report /content/track1_trie_report.json

# 2. High-capacity 137.99 MB TGRLM04-Max (680M chars, 19,500 vocab, 13.40M 4+5-grams)
python3 /content/colab_build_fivegram.py \
  --format tgrlm04 --max-135m \
  --tigress-dict /content/tigress.dict.yaml --zh-lm /content/zh_lm.tsv \
  --blocklist /content/eval_decontam_blocklist.json.gz --hf-env /content/.hf.env \
  --work-dir /content/fivegram_work --out-bin /content/tiger-fivegram-trie135m.bin \
  --out-report /content/track1_trie135m_report.json

# 4. Succinct TGRLM05 transcoding & Tiger homocode-margin pruning from TGRLM04-Max
python3 /content/colab_build_fivegram.py \
  --format tgrlm05 --from-tgrlm04 /content/tiger-fivegram-trie135m.bin \
  --tigress-dict /content/tigress.dict.yaml --zh-lm /content/zh_lm.tsv \
  --target-mb 26.5 --out-bin /content/tiger-fivegram-trie25m.bin \
  --out-report /content/report_tgrlm05_25m.json

python3 /content/colab_build_fivegram.py \
  --format tgrlm05 --from-tgrlm04 /content/tiger-fivegram-trie135m.bin \
  --tigress-dict /content/tigress.dict.yaml --zh-lm /content/zh_lm.tsv \
  --no-prune --out-bin /content/tiger-fivegram-trie98m.bin \
  --out-report /content/report_tgrlm05_max.json
```

### Pipeline mechanics

1. `--corpus-mix v2` streams `35%` `BAAI/CCI3-HQ`, `30%` `BelleGroup/train_2M_CN`, `20%` `opencsg/Fineweb-Edu-Chinese-V2.1`, and `15%` `BAAI/IndustryCorpus2*`, deduplicating documents and `>= 15`-char boilerplate clauses via 64-bit `blake2b` while dropping contaminated clauses.
2. `extract_clean_clauses` splits at punctuation and multi-char ASCII runs (`length >= 2`) into `3..=45`-char `<s> ... </s>` clauses so `fg_hist` aligns with `bridge_fivegram_hist` across inline English spans. Unseen dictionary characters are backfilled up to `min_vocab` (`16,500`, or `19,500` with `max_vocab = 21,500` under `--max-135m`), `<unk>` is anchored at `-10.2` $\log_{10}$, and `FivegramLm::unigram_log10_for` clamps `<unk>` at `UNK_LOG10_FLOOR = -9.8`.
3. `lmplz -o 5 --discount_fallback` (`--prune 0 0 0 1 1` default, `0 0 0 0 1` under `--max-135m`) builds the Modified Kneser-Ney ARPA, and each $n$-gram $(h, w)$ of order $o \in \{2,3,4,5\}$ is scored by:
   $$U(h, w) = \frac{P(h, w)^{\alpha} \cdot \left|\log_{10} P_{\text{full}}(w \mid h) - \log_{10} P_{\text{bo}}(w \mid h)\right|^{\beta} \cdot B(w_{-1}, w)}{c_o}$$
   with $(\alpha, \beta) = (0.75, 1.10)$, `TGRLM04` order byte-cost weights $c = (0.20, 0.70, 0.34, 0.15)$ ($c = (0.42, 0.85, 0.24, 0.11)$ under `--max-135m`), `8.0x` (`12.0x` under `--max-135m`) Tiger 2-code collision boost on top-6,500 collided targets and compound edges, `2.4x` context-amortization bonus on shared contexts, `orphan_mult = 3.0`, log-space binary search on $\theta$, and bottom-up float64 Stolcke backoff renormalization.

### `TGRLM05`, `TGRLM04`, and `TCSKNM03` binary layouts

| Format | Section | Offset / size | Layout |
| :--- | :--- | :--- | :--- |
| `TGRLM05` | Header & succinct levels `0..=3` | `0 .. EOF` (`1664 B` header) | `b"TGRLM05\0"`, `version = 1`, `header_size = 1664`, `4 x 64 x f32` Lloyd-Max probability codebooks (`6-bit` packed `prob_q`), 32-node block-degree succinct CSR (`u32` block prefix + `u8` deltas, `O(1)` pre-expanded `lvl 0` offsets), adaptive empty / popcount-ranked `u32` bitmap / dense `bow` tables, and cache-aligned `u16` `succ_targets` binary search (`1.42x` lossless compression over `TGRLM04-Max`). |
| `TGRLM04` | Header | `0 .. 384` (`384 B`) | `0..8`: `b"TGRLM04\0"` · `8..16`: `version = 1`, `header_size = 384` · `16..24`: `total_file_bytes: u64` · `24..32`: `max_order = 5`, `vocab_count: u32` · `32..40`: `(unknown_id, bos_id, eos_id, flags = 0): [u16; 4]` · `40..56`: `(vocab_offset = 384, vocab_bytes)` · `56..88`: `ctx_counts: [u32; 4]` (`ctx_counts[0] == vocab_count`), `succ_counts: [u32; 4]` · `88..168`: 5 `<iIiI>` quantization structs · `168..328`: 4 level descriptors (`<5Q>`: `ext_tok_off`, `bow_off`, `succ_starts_off`, `child_starts_off`, `succ_data_off`) · `328..384`: zero-padded. |
| `TGRLM04` | Vocab and levels `0..=3` | `384 .. EOF` (`4 B`-aligned) | Vocab entries (`len: u16`, UTF-8, `prob_q: u8`, `0u8`), followed by reverse-chronological levels `(c_1, ..., c_{lvl+1})` with `ext_tok: [u16]`, `bow: [u8]`, `succ_starts: [u32]`, `child_starts: [u32]`, and `3 B` `succ_data: [(target: u16, prob_q: u8)]`. Enforces both topological prefix closure ($5 \to 4 \to 3 \to 2$) and mandatory suffix closure ($d = 4 \to 3 \to 2 \to 1$) for single-pass downward lookup (`2.5x` faster `p50` than `TCSKNM03`). |
| `TCSKNM03` | Header and 256-bucket dirs | `0 .. EOF` (`256 B` header) | `b"TCSKNM03"`, `version` (`1` = `qbytes 2, step_div 1e12`; `2` = `qbytes 1, step_div 1e9`), `index_stride = 64`, `4 x 256 x 40 B` bucket descriptors (`<QQQIIQ>`), sorted context blocks immediately followed by sparse index entries. |

## 5. Stage-2 `TGRNN02` BPE reranker runbook (GPU)

Three `TGRNN02` (`e4_l4` / `e8_l4`) trainers share [tools/tgrnn02_common.py](../tools/tgrnn02_common.py) and target [neural.rs](../crates/tiger-core/src/neural.rs):

- `Tiger-Qwen-BPE-8L-v3` (`21.21 MB`, `data/tiger-qwen-bpe-8l-v3.tgrnn`, compact default) and `Tiger-Qwen-BPE-10L` (`25.15 MB`, `data/tiger-qwen-bpe-10l.tgrnn`): `8L` / `10L`, `d_model = 512`, `8Q / 4KV` (`head_dim = 64`), `d_ff = 1536`, `vocab = 16,384` CJK-first merge-closed Qwen3 BPE, `QK-Norm`, tied `Group-64 4-bit` embeddings (`FLAG_EMB_INT4_G64`), `Group-64 4-bit` layers, and `Exact-Z` (`arch_flags = 127`); plus `Tiger-Qwen-BPE-8L` (`28.77 MB`, `e8_l4` SNLM `arch_flags = 31`). Trained via [tools/colab_train_tgrnn02_qwen_bpe.py](../tools/colab_train_tgrnn02_qwen_bpe.py) (`10L` RoPE-aligned GQA SVD + online KL + lattice QAT -> BI-pruned `8L-v3`).
- `Tiger-Qwen3-16L-768` (`76.99 MB`, `data/tiger-qwen3-16l-768.tgrnn`, `16L` `d_model = 768` `12Q / 4KV` `vocab = 16,384` `e4_l4` Exact-Z `arch_flags = 127`, trained via `--phase train_16l_768` in [tools/colab_train_tgrnn02_qwen06b.py](../tools/colab_train_tgrnn02_qwen06b.py)) and `Tiger-Qwen-BPE-12L-768` (`77.43 MB`, `data/tiger-qwen-bpe-12l.tgrnn`, `12L` `d_model = 768` `vocab = 32,768` `e8_l4` SNLM, trained via [tools/colab_train_tgrnn02_12l.py](../tools/colab_train_tgrnn02_12l.py)).
- `Tiger-Qwen3-0.6B-28L` (`309.64 MB`, `data/tiger-qwen3-0.6b-28l.tgrnn`) and `Tiger-Qwen3-0.6B-16L` (`191.57 MB`, `data/tiger-qwen3-0.6b-16l.tgrnn`): intact-width `Qwen3-0.6B` (`d_model = 1024`, `16Q / 8KV`, `explicit_head_dim = 128`, `d_ff = 3072`), CJK-first `32,768`-vocab BPE (`9,004` single CJK chars + `~16.5K` Chinese compound merges), `"。"` BOS/EOS framing, and `arch_flags = 63` (`31 | FLAG_EXACT_LOG_Z`). Trained via [tools/colab_train_tgrnn02_qwen06b.py](../tools/colab_train_tgrnn02_qwen06b.py).

```bash
# Offline zero-GPU verification (< 2s each)
python3 tools/colab_train_tgrnn02_qwen_bpe.py --self-test
python3 tools/colab_train_tgrnn02_12l.py --self-test
python3 tools/colab_train_tgrnn02_qwen06b.py --self-test

# 1. Tiger-Qwen-BPE-8L four-phase pipeline (Colab A100 / G4)
pip install -q -U transformers accelerate huggingface_hub safetensors datasets
python3 /content/colab_train_tgrnn02_qwen_bpe.py --phase vocab_init --work-dir /content --base-model Qwen/Qwen3-0.6B-Base
python3 /content/colab_train_tgrnn02_qwen_bpe.py --phase score_teacher --work-dir /content --teacher Qwen/Qwen3-14B-Base
python3 /content/colab_train_tgrnn02_qwen_bpe.py --phase distill_pretrain --work-dir /content --online-teacher Qwen/Qwen3-8B-Base --pretrain-rows 2000000 --pretrain-steps 6000
python3 /content/colab_train_tgrnn02_qwen_bpe.py --phase qat_soup_export --work-dir /content --qat-steps 2200

# 2. Tiger-Qwen-BPE-12L-768 reference pipeline (reuses teacher_scores_14b.json.gz)
python3 /content/colab_train_tgrnn02_12l.py --phase all --work-dir /content --init-model Qwen/Qwen3-1.7B-Base --online-teacher Qwen/Qwen3-8B-Base

# 3. Intact-width Tiger-Qwen3-0.6B-28L / 16L and Minitron 16L-768 Exact-Z pipelines
python3 /content/colab_train_tgrnn02_qwen06b.py --phase all --work-dir /content --base-model Qwen/Qwen3-0.6B-Base
python3 /content/colab_train_tgrnn02_qwen06b.py --phase pipeline_16l_768 --work-dir /content --base-model Qwen/Qwen3-0.6B-Base

# Optional fast-resume: pull cached K=24 teacher scores (561,883 queries), 16K vocab/corpus,
# decontaminated N-best lattices, and pre-QAT / winner BF16 checkpoints directly into /content/
hf download p0ny/tiger-mixed-ime-train --repo-type dataset --local-dir /content/
gunzip -kf /content/ckpt_tgrnn02/corpus_16k_1200k.npy.gz
```

### `TGRNN02` v2 binary layout (`256 B` LE header, `4 B`-aligned arrays)

- Header bytes `0..168`: `b"TGRNN02\0"`, `version = 2`, `header_size = 256`, `total_file_bytes: u64`, `(vocab_size, d_model, n_layers, n_heads, n_kv_heads, d_ff, max_seq_len): [u32; 7]`, `(rope_theta, rms_eps): [f32; 2]`, `top_k_rerank: u32`, `64..88`: `(alpha_3g, eos_w_3g, gate_tau_3g, alpha_5g, eos_w_5g, gate_tau_5g): [f32; 6]`, `88..120`: `(vocab_offset = 256, vocab_bytes, weights_offset, weights_bytes): [u64; 4]`, `120..132`: `(alpha_5g_2code, eos_w_5g_2code, gate_tau_5g_2code): [f32; 3]`, `132..168`: `(lambda, gamma, bo_gate)` triples (`[f32; 9]`) for `3g`, `5g`, and `5g_2code`.
- Header bytes `168..204`: `explicit_head_dim: u32` (`64` or `128`), `arch_flags: u32` (`FLAG_BPE_TOKENIZER=1 | FLAG_TIED_LM_HEAD=2 | FLAG_QK_NORM=4 | FLAG_LAYER_INT4_G64=8 | FLAG_NO_LM_BIAS=16 | FLAG_EXACT_LOG_Z=32 | FLAG_EMB_INT4_G64=64`), `merges_offset: u64`, `merges_bytes: u64`, `merges_count: u32`, `bos_id: u16`, `eos_id: u16`, `bos_first_tok_scale: f32` (`204..256` zero-padded).
- Sections: raw byte BPE vocab (`len: u16` + bytes, including all `256` single bytes), priority-ordered `6 B` merges `(left: u16, right: u16, merged: u16)` applied after `normalize_bpe_text`, and `4 B`-aligned weights (`int8` `tok_emb`, per-layer `f32` RMSNorm + `QK-Norm` + `Group-64 4-bit` `[scales, mins, packed_nibbles]` linear projections, `final_norm_w`, and `snlm_w_z` / `snlm_b_z`).

## 6. Compact `TGRNN01` character reranker runbook (TPU and GPU)

Two `TGRNN01` v1 trainers share [tools/tgrnn01_common.py](../tools/tgrnn01_common.py) for deployments under `10 MB`:

- `Tiger-Micro-6L` (`7.94 MB`, `data/tiger-micro-6l.tgrnn`): `6L`, `d_model = 256`, `4Q / 2KV` (`head_dim = 64`), `d_ff = 512`. Pure-JAX static-shape trainer ([tools/colab_train_tiger_micro_tpu.py](../tools/colab_train_tiger_micro_tpu.py), [colab/train_tiger_micro_tpu.ipynb](../colab/train_tiger_micro_tpu.ipynb)) for Colab `TPU v6e-1` or CUDA GPUs.
- `Tiger-Micro-4L` (`3.83 MB`, `data/tiger-micro-4l.tgrnn`): `4L`, `d_model = 160`, `4Q / 2KV` (`head_dim = 40`), `d_ff = 384`. PyTorch trainer ([tools/colab_train_tiger_micro.py](../tools/colab_train_tiger_micro.py), [colab/train_tiger_micro.ipynb](../colab/train_tiger_micro.ipynb)) for Colab `G4 / A100 / L4`.

```bash
python3 tools/colab_train_tiger_micro_tpu.py --self-test
python3 tools/colab_train_tiger_micro.py --self-test

# Pure-JAX TPU v6e-1 pipeline (6L, static T=32/64 buckets + 4-pair CPU HF parity preflight)
python3 /content/colab_train_tiger_micro_tpu.py --phase all --work-dir /content --teacher auto

# PyTorch GPU pipeline (4L)
python3 /content/colab_train_tiger_micro.py --phase all --work-dir /content --teacher Qwen/Qwen3.5-9B-Base
```

`TGRNN01` shares the `256 B` header prefix (`0..132`, including `120..132` for `5g_2code` calibration) with magic `b"TGRNN01\0"`, `version = 1`, `rope_theta = 10000.0`, `rms_eps = 1e-5`, and `132..256` zero-padded, using `8,192` tokens (`0..=5`: `["<pad>", "<unk>", "<bos>", "<eos>", "<en>", "<num>"]`, `6..8192`: single Unicode characters) and per-row `int8` `QLinear` weights.

## 7. End-to-end Rust verification matrix and reference baselines

`Engine::load_from_dir` ([lib.rs](../crates/tiger-core/src/lib.rs)) auto-mounts Stage-1 5-gram in priority order `tiger-fivegram-trie98m.bin` -> `tiger-fivegram-trie135m.bin` -> `tiger-fivegram-trie48m.bin` -> `tiger-fivegram-trie35m.bin` -> `tiger-fivegram-trie25m.bin` -> `sentence-fivegram-mobile.bin`, and Stage-2 neural in priority order `tiger-qwen-bpe-8l-v3.tgrnn` -> `tiger-qwen-bpe-10l.tgrnn` -> `tiger-qwen-bpe-8l.tgrnn` -> `tiger-qwen3-16l-768.tgrnn` -> `tiger-qwen3-0.6b-16l.tgrnn` -> `tiger-qwen3-0.6b-28l.tgrnn` -> `tiger-micro-6l.tgrnn` -> `tiger-micro-4l.tgrnn`. Runtime overrides: `TIGER_FIVEGRAM_BIN`, `TIGER_NEURAL_BIN`, `TIGER_NEURAL_{ALPHA,EOS_W,GATE,LAMBDA,GAMMA,BO_GATE,BOS_SCALE,EXACT_Z}`, and `sentence-bench --neural` / `--no-neural` / `--neural-{alpha,eos-w,gate,lambda,gamma,bo-gate}`.

```bash
cargo test --release

TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --corpus benchmarks/external/chime_holdout.tsv

TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen-bpe-8l.tgrnn --code-mode 2code \
  --corpus benchmarks/external/chime_holdout.tsv

TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie135m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-0.6b-28l.tgrnn --code-mode 2code --fast-seq \
  --corpus benchmarks/external/chime_holdout.tsv

cargo run --release --bin ime-bench
```

### Verified `NOLEARN` empirical reference table

Key `p50` latencies below are single-core uncontended synchronous measurements. Cold start for `TGRLM04 + Tiger-Qwen-BPE-8L` is `~223-230 ms` (`~162-181 MB` RSS); `AsyncEngineHost::process_key_fast` (`100%` `Space`-commit parity) cuts interactive `p99` to `0.39 ms` (`std`) and `2.91 ms` (`2code`).

| Regime | Optional model size | Chime `std` Top-1 | Chime `2code` Top-1 | Wanxiang `std` | Hufu 100 `std` | Built-in `std` | Key `p50` latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3-gram` (`zh_lm.tsv`) | `0 MB` (`11 MB` base) | `96.53%` (`99.60%` Hit@5) | `71.29%` (`89.01%` Hit@5) | `95.99%` (`100%` Hit@5) | `91.92%` (`100%` Hit@5) | `93.41%` (`94.51%` no-case) | `~0.12-0.16 ms` (`0.92 ms` `2code`) |
| `3-gram + Tiger-Micro-4L` | `3.83 MB` | `98.42%` (`99.70%` Hit@5) | `76.63%` | `97.49%` (`100%` Hit@5) | `97.98%` (`100%` Hit@5) | `96.70%` | `~0.43-0.83 ms` |
| `3-gram + Tiger-Micro-6L` | `7.94 MB` | `98.51%` (`99.70%` Hit@5) | `80.40%` (`90.10%` Hit@5) | `98.75%` (`100%` Hit@5) | `96.97%` (`100%` Hit@5) | `97.80%` (`98.90%` no-case) | `~0.44-0.95 ms` |
| `3-gram + Tiger-Qwen-BPE-8L` | `28.77 MB` | `98.81%` (`99.70%` Hit@5) | `85.74%` (`90.30%` Hit@5) | `99.50%` (`100%` Hit@5) | `96.97%` (`100%` Hit@5) | `97.80%` (`98.90%` no-case) | `~0.33-0.58 ms` (`< 2.9 ms` async) |
| `3-gram + Tiger-Qwen-BPE-12L-768` | `77.43 MB` | n/a | `84.95%` (`858/1010`) | `99.00%` (`395/399`) | n/a | n/a | High-capacity reference |
| `3-gram + Tiger-Qwen3-0.6B-28L` | `309.64 MB` | `99.11%` (`99.70%` Hit@5) | `88.12%` (`90.30%` Hit@5) | `98.75%` (`100%` Hit@5) | `98.99%` (`100%` Hit@5) | `98.90%` (`90/91`) | Exact-Z `K=24` ceiling on `3g` |
| `TGRLM04` Trie 5-gram only | `37.79 MB` | `98.51%` (`100.00%` Hit@5) | `86.24%` (`97.13%` Hit@5) | `95.74%` (`99.25%` Hit@5) | `93.94%` (`98.99%` Hit@5) | `95.60%` (`96.70%` no-case) | `~0.17-0.20 ms` (`1.67 ms` `2code`) |
| `TGRLM04-Max` Trie 5-gram only | `137.99 MB` | `98.51%` (`100.00%` Hit@5) | `88.91%` (`98.22%` Hit@5) | `96.99%` (`99.50%` Hit@5) | `91.92%` (`100%` Hit@5) | `97.80%` (`98.90%` no-case) | `~0.55 ms` |
| `TGRLM04 + Tiger-Micro-6L` | `45.73 MB` | `98.81%` (`100.00%` Hit@5) | `90.79%` (`97.82%` Hit@5) | `98.25%` (`99.75%` Hit@5) | `95.96%` (`100%` Hit@5) | `97.80%` (`98.90%` no-case) | `~0.55-0.74 ms` (`2.37-3.08 ms` `2code`) |
| `TGRLM05 trie25m + Tiger-Qwen-BPE-8L-v3` *(compact default)* | `46.71 MiB` | `99.21%` (`100.00%` Hit@5) | `92.48%` (`98.51%` Hit@5) | `98.25%` (`99.75%` Hit@5) | `96.97%` (`100%` Hit@5) | `98.90%` (`100%` Hit@5) | `~0.18 ms` (async `fast_p99` `0.15 ms`) |
| `TGRLM05 trie48m + Tiger-Qwen-BPE-10L` | `72.10 MiB` | `99.01%` (`99.90%` Hit@5) | `93.56%` (`98.91%` Hit@5) | `98.75%` (`99.75%` Hit@5) | `97.98%` (`100%` Hit@5) | `98.90%` (`100%` Hit@5) | `~0.28 ms` (async `fast_p99` `0.15 ms`) |
| `TGRLM05 trie48m + Tiger-Qwen3-16L-768` | `121.53 MiB` | `99.41%` (`100.00%` Hit@5) | `93.66%` (`98.81%` Hit@5) | `98.50%` (`99.75%` Hit@5) | `96.97%` (`100%` Hit@5) | `100.00%` (`100%` Hit@5) | `~0.28 ms` (async `fast_p99` `0.15 ms`) |
| `TGRLM04 + Tiger-Qwen-BPE-8L` | `66.56 MB` | `99.11%` (`100.00%` Hit@5) | `92.87%` (`97.92%` Hit@5) | `98.50%` (`99.75%` Hit@5) | `97.98%` (`100%` Hit@5) | `97.80%` (`98.90%` no-case) | `~0.23-0.31 ms` (async `p99` `0.39` / `2.91 ms`) |
| `TGRLM04-Max + Tiger-Qwen-BPE-8L` *(sync default)* | `166.76 MB` | `99.41%` (`100.00%` Hit@5) | `94.46%` (`98.71%` Hit@5) | `97.74%` (`100%` Hit@5) | `97.98%` (`100%` Hit@5) | `97.80%` (`98.90%` no-case) | `key_p50 ~0.73 ms`, `p99 ~30.0 ms` (async `p99 ~1.02 ms`) |
| `TGRLM04 + Tiger-Qwen3-0.6B-16L` | `229.36 MB` | `99.41%` (`100.00%` Hit@5) | `95.05%` (`98.12%` Hit@5) | n/a | n/a | n/a | Sent `p50 ~683 ms` (`2code`) |
| `TGRLM04 + Tiger-Qwen3-0.6B-28L` | `347.43 MB` | `99.70%` (`100.00%` Hit@5) | `96.34%` (`97.92%` Hit@5) | n/a | n/a | n/a | Sent `p50 ~8.6 ms` std / `1.11 s` `2code` |
| `TGRLM04-Max + Tiger-Qwen3-0.6B-16L` | `329.56 MB` | `99.41%` (`100.00%` Hit@5) | `95.45%` (`98.71%` Hit@5; `96.04%` `ctx`) | `98.25%` (`90.73%` `2code`) | `98.99%` (`100%` Hit@5) | `97.80%` (`98.90%` no-case) | Sent `p50 ~8.0 ms` std / `567 ms` `2code` |
| `TGRLM04-Max + Tiger-Qwen3-0.6B-28L` *(ceiling)* | `447.63 MB` | `99.50%` (`100.00%` Hit@5) | `97.13%` (`98.61%` Hit@5; `97.62%` `ctx`) | `98.50%` (`100%` Hit@5; `92.73%` `2code`) | `97.98%` (`100%` Hit@5) | `97.80%` (`98.90%` no-case) | Sent `p50 ~8.0 ms` std / `820 ms` `2code` |
| `Legacy 387 MB 5-gram + Tiger-Micro-6L` | `395 MB` | `99.70%` (`100%` Hit@5) | `95.64%` (`99.60%` Hit@5) | `98.75%` (`100%` Hit@5) | `97.98%` (`100%` Hit@5) | `97.80%` | `~1.78-2.49 ms` (`6.88 ms` `2code`) |
| *Teacher ensemble ceiling (`3g` Top-8)* | *GPU offline* | *`99.50%`* | *`87.23%`* | *`100.00%`* | *`98.99%`* | n/a | n/a |
