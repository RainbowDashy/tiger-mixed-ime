# Language Model & Neural Reranker Training Runbook

End-to-end guide for reproducing, pruning, distilling, calibrating, and verifying `tiger-mixed-ime`'s language models:

- **Stage-1 Compact 5-Gram (`TGRLM04` Reverse-History Context Trie & `TCSKNM03` v2, Track 1):** `37.79 MB` single-pass Reverse-History Context Trie (`data/tiger-fivegram-trie35m.bin`, `16,500` vocab, `2.25M` 4+5-grams, `2.5×` faster `p50` lookup than `TCSKNM03` v2) and `26.53 MB` bucketed 5-gram (`data/tiger-fivegram-prune25m.bin`), loaded via zero-copy `mmap` in [fivegram.rs](../crates/tiger-core/src/fivegram.rs).
- **Stage-2 Neural Rerankers (`Tiger-Micro-6L` & `Tiger-Micro-4L`, `TGRNN01` v1, Track 2):** `7.94 MB` 6-layer (`d_model=256, d_ff=512`, `data/tiger-micro-6l.tgrnn`) and `3.83 MB` 4-layer (`d_model=160, d_ff=384`, `data/tiger-micro-4l.tgrnn`) per-row `int8` causal Tiny-Transformers loaded via zero-copy `mmap` in [neural.rs](../crates/tiger-core/src/neural.rs).
- **Teacher Ceiling & Attribution Evaluator:** 9B–14B causal-LM upper-bound scorer and 4-metric error decomposition ([tools/colab_eval_teacher_ceiling.py](../tools/colab_eval_teacher_ceiling.py)).

For Google Colab GPU/TPU machine selection (`G4 > A100 > H100 > L4` and `TPU v6e-1`), XLA static-shape rules, host-RAM/VRAM OOM prevention, and runtime teardown discipline, follow [docs/COLAB.md](COLAB.md). For Tiger 2/3/4-code lattice rules and Scheme-A mixed-input keybindings, see [docs/DESIGN.md](DESIGN.md).

---

## 1. Architecture & Model Tiers Overview

Whole-sentence decoding splits work across two complementary stages with distinct accuracy and latency responsibilities:

| Tier | Asset & Format | Footprint | Where It Runs | Primary Responsibility |
| :--- | :--- | :---: | :--- | :--- |
| **Stage-1 Base** | [data/zh_lm.tsv](../data/zh_lm.tsv) (`U`/`B`/`T`/`W`/`X`) | `11 MB` | Every lattice edge inside beam search (`beam = 48`) | Monotonic word cohesion (`W`), short character 3-grams, and ZH/EN boundary bonuses (`X`). |
| **Stage-1 5-Gram** *(optional)* | `data/tiger-fivegram-trie35m.bin` (`TGRLM04`) · `data/tiger-fivegram-prune25m.bin` (`TCSKNM03` v2) · `data/sentence-fivegram-mobile.bin` (`TCSKNM03` v1) | `37.79 MB` / `26.53 MB` / `387 MB` | Every CJK character transition inside beam search (`beam = 64` std / `96` `2code`, 4-char `fg_hist` Markov state) | **Beam recall & backoff-aware `W` cohesion**, especially under high-collision `2code` cruise (`88.91% -> 97.72%+` Hit@5, `98.02%` Hit@16 on `chime_holdout`). |
| **Stage-2 Reranker** *(optional)* | `data/tiger-micro-6l.tgrnn` (`7.94 MB`) or `data/tiger-micro-4l.tgrnn` (`3.83 MB`) (`TGRNN01` v1) | `7.94 MB` / `3.83 MB` | Post-beam on Top-8 (`standard`) / Top-16 (`2code` cruise) complete hypotheses | **Long-range semantic & cross-clause disambiguation** up to `64` tokens (`committed_history` + candidate) at sub-`100 µs` overhead when invoked. |

### Why Stage-2 Adds `< 25 µs` Amortized Key Latency

`maybe_rerank_with_neural` in [decoder.rs](../crates/tiger-core/src/decoder.rs) keeps steady-state typing fast and safe through five mechanisms:

1. **Regime-Aware Stage-1 Margin Gate (`0 µs` fast path):** `TinyTransformerLm::active_params(has_fivegram, is_2code_cruise)` selects calibrated `(alpha, eos_w, gate_tau)` for 3-gram (`64..76`), 5-gram standard (`76..88`), or 5-gram `2code` cruise (`120..132`). Reranking is skipped immediately whenever `s1[0] - s1[1] >= gate_tau`, when `#1` ends in `SpanKind::IncompleteTail`, or on single-segment Pinyin/Symbol lookups—skipping `~84%` of `chime_holdout` 3-gram `standard` sentences and `~96%` of 5-gram `standard` dev sentences at `0 µs` cost.
2. **Lexicographic LCP KV-Cache Reuse:** Eligible Top-8 (`standard`) / Top-16 (`2code` cruise) candidates are sorted lexicographically by token IDs in `score_candidates_shared_prefix_with_scratch` ([neural.rs](../crates/tiger-core/src/neural.rs)). Shared prefixes (`<bos> + committed_history + common candidate prefix`) execute Transformer layers once in a reusable `NeuralScratch` workspace; only diverging suffixes run forward steps.
3. **`O(d_model)` Self-Normalized Output Head (`SNLM`):** Instead of evaluating an `8,192`-token softmax at each position, each scored step computes one `int8` dot product for the target token row plus a `d_model` (`256` on `6L`, `160` on `4L`) linear log-partition estimate (`pred_log_z = w_z · h + b_z`), yielding `ln P(y_t | h_t) ≈ z_{y_t} - pred_log_z(h_t)` (with optional LCP-cached exact `int8` vocab `logsumexp` via `TIGER_NEURAL_EXACT_Z=1`).
4. **`AppProfile::General` `EngAuto` & `jx` `你 > 您` Guards:** Under `AppProfile::General`, candidates whose `(raw_start, raw_end)` spans of `EngAuto | EngTypo` differ from Stage-1 `#1` (`en_auto_signature`) are excluded from the reranking pool, and unlocked 2-key `jx` spans keep explicit 2-code `你` ahead of derived `您` (`jxy` / `jx;` unaffected), guaranteeing neural `<en>` or assistant-honorific priors never flip Stage-1 winners.
5. **Constant-Offset Additive Fusion & Stage-1∧Stage-2 Freeze Unanimity:** Eligible candidates fuse via `f_i = s1_i + alpha * cand_ll_i + eos_w * eos_lp_i` and shift by `stage1_max - fused_max`, while `collect_unanimous_frozen` requires both Stage-1 and post-neural prefix unanimity so mid-sentence `<eos>` reranking never prematurely freezes active prefixes.

---

## 2. Strict Data Hygiene & Benchmark Decontamination

### Corpus Roles

- **Blind Holdouts (NEVER train on, mine negatives from, or tune hyperparameters on):**
  - `benchmarks/external/chime_holdout.tsv` (`1,010` evaluated sentences; optional `chime_holdout_10k.tsv`)
  - `benchmarks/external/wanxiang_suite.tsv` (`399` evaluated sentences across `base`, `news`, `novel`, `prose`, `tech`)
  - `benchmarks/external/hufu_100.txt` (`99` evaluated sentences)
  - [benchmarks/sentences_suite.tsv](../benchmarks/sentences_suite.tsv) (`91` built-in mixed ZH/EN regression sentences)
- **Dev Calibration Only:**
  - `benchmarks/external/chime_dev.tsv` (`1,258` evaluated sentences) — used exclusively for QAT validation monitoring and grid-calibrating `(alpha, eos_w, gate_tau)` across `3g`, `5g_std`, and `5g_2code` (and teacher fusion `(alpha, beta, gamma, margin_tau)`).
- **Permitted Distillation & Streaming Training Sources (after blocklist filtering):**
  - `benchmarks/external/hufu_50k.txt` (filtered against `eval_decontam_blocklist.json.gz` before exporting `distill_hufu_{3g_std,3g_2code,5g_2code}`)
  - Streamed HuggingFace corpora: `BAAI/CCI3-HQ` (fallback `Skywork/SkyPile-150B`), `opencsg/Fineweb-Edu-Chinese-V2.1`, `BAAI/IndustryCorpus2*`, and `BelleGroup/train_2M_CN`
  - **Explicitly excluded:** `COIG-CQIA` and `clue` (overlap risk with public Chinese NLP/IME evaluation benchmarks).

### Regenerating `eval_decontam_blocklist.json.gz`

Fetch external benchmark suites first via [tools/fetch_external_benchmarks.py](../tools/fetch_external_benchmarks.py), then generate the exact-line + CJK 5-gram blocklist (`2,711` normalized lines and `17,282` CJK substrings/5-grams) and a decontaminated `hufu_50k` split:

```bash
python3 tools/fetch_external_benchmarks.py

python3 - <<'PY'
import gzip, json
from pathlib import Path

def is_cjk(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x323AF
        or 0xF900 <= cp <= 0xFAFF
    )

PUNCT = set("，。！？、；：“”‘’（）《》【】—…,.!?")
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
            norm = "".join(c for c in alt.strip() if c not in PUNCT).strip()
            if not norm:
                continue
            blocked_lines.add(norm)
            cjk = "".join(c for c in norm if is_cjk(ord(c)))
            if len(cjk) >= 5:
                for i in range(len(cjk) - 4):
                    blocked_5grams.add(cjk[i : i + 5])
            elif len(cjk) >= 2:
                blocked_5grams.add(cjk)

out_blocklist = Path("benchmarks/nbest/eval_decontam_blocklist.json.gz")
out_blocklist.parent.mkdir(parents=True, exist_ok=True)
with gzip.open(out_blocklist, "wt", encoding="utf-8") as f:
    json.dump(
        {"blocked_lines": sorted(blocked_lines), "blocked_5grams": sorted(blocked_5grams)},
        f,
        ensure_ascii=False,
    )
print(f"Wrote {out_blocklist}: lines={len(blocked_lines)}, 5grams={len(blocked_5grams)}")

# Filter hufu_50k.txt against exact lines and sliding CJK 5-gram windows
no_space_lines = {"".join(x.split()) for x in blocked_lines} | blocked_lines
clean_hufu = []
for raw in Path("benchmarks/external/hufu_50k.txt").read_text(encoding="utf-8").splitlines():
    norm = "".join(c for c in raw.strip() if c not in PUNCT).strip()
    if not norm or norm in no_space_lines or "".join(norm.split()) in no_space_lines:
        continue
    cjk = "".join(c for c in norm if is_cjk(ord(c)))
    if cjk in blocked_5grams or any(cjk[i : i + 5] in blocked_5grams for i in range(max(0, len(cjk) - 4))):
        continue
    clean_hufu.append(raw.strip())

out_hufu = Path("benchmarks/external/hufu_50k_decontam.txt")
out_hufu.write_text("\n".join(clean_hufu) + "\n", encoding="utf-8")
print(f"Wrote {out_hufu}: {len(clean_hufu)} clean sentences")
PY
```

[tools/colab_build_fivegram.py](../tools/colab_build_fivegram.py) (`extract_clean_clauses`), [tools/colab_train_tiger_micro_tpu.py](../tools/colab_train_tiger_micro_tpu.py), and [tools/colab_train_tiger_micro.py](../tools/colab_train_tiger_micro.py) all load `eval_decontam_blocklist.json.gz` and drop any clause or sentence matching `blocked_lines` or containing **any** 5-character CJK window in `blocked_5grams`.

### HuggingFace Authentication (`HF_TOKEN`)

`BAAI/CCI3-HQ` and `BAAI/IndustryCorpus2` are gated repositories on HuggingFace:

1. Accept the dataset access terms on HuggingFace under your account before launching a corpus job.
2. Provide `HF_TOKEN` via **Colab Secrets** (`google.colab.userdata.get("HF_TOKEN")`) or request it into an untracked dotenv file (`bb secret request` when running via BB) uploaded to `/content/.hf.env`. All Colab runners parse `/content/.hf.env` into `os.environ["HF_TOKEN"]` and `unlink()` the temporary file immediately upon load.

---

## 3. Step 0: Exporting N-Best Lattices & Measuring Teacher Ceilings

### Exporting Pure Stage-1 `tiger_nbest_v1` Snapshots

Always pass `--no-neural` when running `sentence-bench --dump-nbest` ([sentence-bench.rs](../crates/tiger-core/src/bin/sentence-bench.rs)) so an existing `.tgrnn` file on disk does not pre-rerank Stage-1 candidates (`--top-k` defaults to `16` when `--dump-nbest` is set):

```bash
mkdir -p benchmarks/nbest

# 1. Pure 3-gram Stage-1 dev & blind holdout splits (standard + 2code)
for pair in \
  "chime_dev.tsv:chime_dev_3g_std:standard" \
  "chime_dev.tsv:chime_dev_3g_2code:2code" \
  "chime_holdout.tsv:chime_holdout_3g_std:standard" \
  "chime_holdout.tsv:chime_holdout_3g_2code:2code" \
  "wanxiang_suite.tsv:wanxiang_3g_std:standard" \
  "hufu_100.txt:hufu100_3g_std:standard"; do
  IFS=: read -r src name mode <<< "$pair"
  TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
    --no-neural --app-profile general --code-mode "$mode" \
    --corpus "benchmarks/external/$src" \
    --dump-nbest "benchmarks/nbest/${name}.jsonl"
  gzip -f "benchmarks/nbest/${name}.jsonl"
done

# 2. 5-gram Stage-1 dev & holdout splits (for 5g_std & 5g_2code calibration/eval)
for pair in \
  "chime_dev.tsv:chime_dev_5g_2code:2code" \
  "chime_holdout.tsv:chime_holdout_5g_2code:2code"; do
  IFS=: read -r src name mode <<< "$pair"
  cargo run --release --bin sentence-bench -- \
    --no-neural --app-profile general --code-mode "$mode" \
    --corpus "benchmarks/external/$src" \
    --dump-nbest "benchmarks/nbest/${name}.jsonl"
  gzip -f "benchmarks/nbest/${name}.jsonl"
done

for pair in \
  "chime_dev.tsv:chime_dev_trie35m_std:standard" \
  "chime_dev.tsv:chime_dev_trie35m_2code:2code"; do
  IFS=: read -r src name mode <<< "$pair"
  TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
    --no-neural --app-profile general --code-mode "$mode" \
    --corpus "benchmarks/external/$src" \
    --dump-nbest "benchmarks/nbest/${name}.jsonl"
  gzip -f "benchmarks/nbest/${name}.jsonl"
done

# Bundle the core dev/eval splits for Colab upload
tar -czf benchmarks/nbest/tiger_nbest_colab_bundle.tar.gz \
  -C benchmarks/nbest \
  chime_dev_3g_std.jsonl.gz chime_dev_3g_2code.jsonl.gz chime_dev_5g_2code.jsonl.gz \
  chime_holdout_3g_std.jsonl.gz wanxiang_3g_std.jsonl.gz hufu100_3g_std.jsonl.gz \
  chime_holdout_3g_2code.jsonl.gz chime_holdout_5g_2code.jsonl.gz

# 3. Decontaminated hufu_50k distillation splits (5,000 sentences each: 3g_std, 3g_2code, 5g_2code)
for mode in std 2code; do
  cm=$([ "$mode" = "std" ] && echo "standard" || echo "2code")
  TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
    --no-neural --app-profile general --code-mode "$cm" --limit 5000 --seed 20261204 \
    --corpus benchmarks/external/hufu_50k_decontam.txt \
    --dump-nbest "benchmarks/nbest/distill_hufu_3g_${mode}.jsonl"
  gzip -f "benchmarks/nbest/distill_hufu_3g_${mode}.jsonl"
done

TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
  --no-neural --app-profile general --code-mode 2code --limit 5000 --seed 20261204 \
  --corpus benchmarks/external/hufu_50k_decontam.txt \
  --dump-nbest benchmarks/nbest/distill_hufu_5g_2code.jsonl
gzip -f benchmarks/nbest/distill_hufu_5g_2code.jsonl
```

### Measuring Teacher Ceilings on Colab GPU

[tools/colab_eval_teacher_ceiling.py](../tools/colab_eval_teacher_ceiling.py) (notebook: [colab/eval_teacher_ceiling.ipynb](../colab/eval_teacher_ceiling.ipynb)) scores unique `(context_prefix, candidate_text, need_closure)` tuples with exact causal-LM token log-probabilities, enforces `eos_lp = 0.0` whenever `has_incomplete_tail == true`, guards context-free symmetric substitutions (`你 <-> 您`, `他 <-> 她 <-> 它`), calibrates `(alpha, beta, gamma, margin_tau)` solely on `--dev`, and decomposes remaining errors into **`Rerank_Gain`** (Track 2 ceiling), **`Recall_Gap`** (Track 1 lattice/beam misses), and **`Bayes_Floor`** (context-free homocode ties).

```bash
# Fast local verification (< 1s, zero GPU / third-party packages)
python3 tools/colab_eval_teacher_ceiling.py --self-test

# Colab GPU (G4 / A100 BF16 recommended; add --load-in-4bit on <34 GB VRAM for 14B)
python3 tools/colab_eval_teacher_ceiling.py \
  --teacher Qwen/Qwen3.5-9B-Base --dtype bf16 --trust-remote-code --batch-size 32 \
  --dev /content/nbest/chime_dev_3g_std.jsonl.gz \
  --eval /content/nbest/chime_holdout_3g_std.jsonl.gz \
         /content/nbest/wanxiang_3g_std.jsonl.gz \
         /content/nbest/hufu100_3g_std.jsonl.gz \
  --score-cache /content/cache/scores_qwen3_5_9b_bf16.json.gz \
  --out-json /content/reports/report_qwen3_5_9b_bf16_3g_std.json

python3 tools/colab_eval_teacher_ceiling.py \
  --teacher Qwen/Qwen3-14B-Base --dtype auto --batch-size 32 \
  --dev /content/nbest/chime_dev_3g_std.jsonl.gz \
  --eval /content/nbest/chime_holdout_3g_std.jsonl.gz \
         /content/nbest/wanxiang_3g_std.jsonl.gz \
         /content/nbest/hufu100_3g_std.jsonl.gz \
  --score-cache /content/cache/scores_qwen3_14b.json.gz \
  --out-json /content/reports/report_qwen3_14b_3g_std.json
```

Averaging cached `(cand_ll, eos_lp)` tables across teachers (`Qwen/Qwen3.5-9B-Base` + `Qwen/Qwen3-14B-Base`, or adding `google/gemma-4-12B`) establishes the blind-holdout reranking ceiling: **`99.50%–99.60%` `T_Rerank@8` on `chime_holdout_3g_std`** (up from `96.44%` Stage-1), **`100.00%` on `wanxiang_3g_std`**, and **`98.99%` on `hufu100_3g_std`**.

---

## 4. Track 1 Runbook: Training & Pruning Compact 5-Grams (`High-RAM CPU`)

[tools/colab_build_fivegram.py](../tools/colab_build_fivegram.py) (notebook: [colab/build_fivegram.ipynb](../colab/build_fivegram.ipynb)) builds **`data/tiger-fivegram-trie35m.bin`** (`37.79 MB` `TGRLM04` Reverse-History Context Trie, `--format tgrlm04`) or **`data/tiger-fivegram-prune25m.bin`** (`26.53 MB` `TCSKNM03` v2, `--format tcsknm03`) on a **Colab `CPU + High-RAM` (`50+ GB` RAM)** runtime without consuming GPU Compute Units (see [docs/COLAB.md](COLAB.md)).

### End-to-End Commands

Upload `tools/colab_build_fivegram.py`, [data/tigress.dict.yaml](../data/tigress.dict.yaml), [data/zh_lm.tsv](../data/zh_lm.tsv), and `benchmarks/nbest/eval_decontam_blocklist.json.gz` to `/content/`:

```bash
# Local synthetic ARPA -> prune -> Stolcke renorm -> TGRLM04 & TCSKNM03 v2 500-query parity test (< 1s)
python3 tools/colab_build_fivegram.py --self-test

# Colab CPU + High-RAM (50+ GB): streams 420M decontaminated chars, builds KenLM ARPA, compiles TGRLM04 (37.79 MB)
pip install -q "datasets>=2.20.0" "huggingface_hub>=0.24.0"
python3 /content/colab_build_fivegram.py \
  --format tgrlm04 \
  --corpus-mix v2 \
  --tigress-dict /content/tigress.dict.yaml \
  --zh-lm /content/zh_lm.tsv \
  --blocklist /content/eval_decontam_blocklist.json.gz \
  --hf-env /content/.hf.env \
  --work-dir /content/fivegram_work \
  --out-bin /content/tiger-fivegram-trie35m.bin \
  --out-report /content/track1_trie_report.json \
  --target-chars 420000000 \
  --target-mb 37.8 \
  --lmplz-mem 50% \
  --lmplz-prune 0 0 0 1 1

# Optional: emit 26.53 MB TCSKNM03 v2 from the same ARPA (--skip-corpus --skip-lmplz)
python3 /content/colab_build_fivegram.py \
  --format tcsknm03 --skip-corpus --skip-lmplz \
  --work-dir /content/fivegram_work \
  --out-bin /content/tiger-fivegram-prune25m.bin \
  --out-report /content/track1_fivegram_report.json \
  --target-mb 26.5
```

### Pipeline Mechanics

1. **Domain-Balanced Streaming (`420M` CJK chars, `--corpus-mix v2`):** Streams `35%` `BAAI/CCI3-HQ` (`147M`), `30%` `BelleGroup/train_2M_CN` (`126M`, boosting everyday `2code` 4/5-gram recall), `20%` `opencsg/Fineweb-Edu-Chinese-V2.1` (`84M`), and `15%` `BAAI/IndustryCorpus2*` (`63M` across CS/communication, law, education, and medicine), deduplicating documents and `>= 15`-char boilerplate clauses via 64-bit `blake2b` while dropping `523K+` contaminated clauses.
2. **Bridged CJK Clause Cleaning & `<unk>` Floor:**
   - **Punctuation & inline ASCII handling:** `fg_hist` in [decoder.rs](../crates/tiger-core/src/decoder.rs) queries CJK codepoints plus `BOS_CP (0x02)` and `EOS_CP (0x03)`, while `bridge_fivegram_hist` bridges 5-gram history across inline English spans (`用 [Rust] 写` preserves `用 -> 写`). `extract_clean_clauses` splits at punctuation and multi-char ASCII tokens (`ASCII_RUN_RE`, length `>= 2`) into `3..=45`-char `<s> ... </s>` clauses and strips stray single ASCII characters on `>= 85%` CJK segments.
   - **`16,500`-token vocabulary & `<unk> <= -9.8` floor:** Observed corpus unigrams are backfilled up to `16,500` tokens from ranked `tigress.dict.yaml` / `zh_lm.tsv` single characters so valid dictionary characters do not collapse to `<unk>`. `<unk>` is anchored at `-10.2` $\log_{10}$ during compilation, and `FivegramLm::unigram_log10_for` in [fivegram.rs](../crates/tiger-core/src/fivegram.rs) clamps `<unk>` at `UNK_LOG10_FLOOR = -9.8` so OOV characters never outscore rare in-vocab words.
3. **KenLM Estimation & Tiger-Weighted Stolcke Pruning:**
   - `lmplz -o 5 -S 50% --prune 0 0 0 1 1 --discount_fallback` produces the unpruned Modified Kneser-Ney ARPA (`~3.14 GB`, `100.2M` $n$-grams across `16,500` vocab tokens).
   - Each $n$-gram $(h, w)$ of order $o \in \{2,3,4,5\}$ receives utility:
     $$U(h, w) = \frac{P(h, w)^{\alpha} \cdot \left|\log_{10} P_{\text{full}}(w \mid h) - \log_{10} P_{\text{bo}}(w \mid h)\right|^{\beta} \cdot B(w_{-1}, w)}{c_o}$$
     with $(\alpha, \beta) = (0.75, 1.10)$, `TGRLM04` order byte-cost weights $c = (0.20, 0.70, 0.34, 0.15)$ (`(1.0, 1.30, 1.65, 2.00)` for `TCSKNM03`), and Tiger 2-code collision boost $B(w_{-1}, w) = 8.0$ on `zh_lm.tsv` `W` / curated CS compound edges and top-6,500 2-code-collided targets at orders `3..=5` (`5.0` at order `2`), `3.0–3.5` on other 2-code collisions or `</s>`, and `1.0` otherwise.
   - For `TGRLM04`, non-leading continuations sharing an already-retained context receive a `2.4×` context-amortization bonus (capped at `0.999 × max_in_context`, since extra leaves cost `3 B` vs `10–14 B` for a new context node), while marginal 4/5-grams whose suffix context is absent require `orphan_mult = 3.0 × θ`.
   - Log-space binary search on threshold $\theta$ uses byte-exact size accounting (`compute_exact_tgrlm04_bytes` / `compute_exact_bin_bytes`) to hit `37.79 MB` (`39,622,404` bytes: `1.69M` 2-grams, `2.88M` 3-grams, `1.42M` 4-grams, `830K` 5-grams = **`2.25M` 4+5-grams**), followed by bottom-up float64 Stolcke backoff renormalization ($\text{bow}(h) = \operatorname{clamp}(\min(0, \log_{10}(M_{\text{num}} / M_{\text{den}})), -4.5, 0.0)$).

### `TGRLM04` Reverse-History Context Trie Layout & Closure Invariants

All integers are little-endian (`qbytes = 1`, `4 B` section alignment):

| Section | Offset / Size | Layout |
| :--- | :--- | :--- |
| **Header** | `0 .. 384` (`384 B`) | `0..8`: `b"TGRLM04\0"` · `8..12`: `version = 1` · `12..16`: `header_size = 384` · `16..24`: `total_file_bytes: u64` · `24..28`: `max_order = 5` · `28..32`: `vocab_count: u32` · `32..40`: `(unknown_id, bos_id, eos_id, flags = 0): [u16; 4]` · `40..56`: `(vocab_offset = 384, vocab_bytes): (u64, u64)` · `56..72`: `ctx_counts: [u32; 4]` (`ctx_counts[0] == vocab_count`) · `72..88`: `succ_counts: [u32; 4]` · `88..168`: 5 quantization structs (`<iIiI>`: `pmin_i32 / 1e7`, `pstep_u32 / 1e9`, `bmin_i32 / 1e7`, `bstep_u32 / 1e9`) · `168..328`: 4 level descriptors (`40 B` each `<5Q>`: `ext_tok_off`, `bow_off`, `succ_starts_off`, `child_starts_off`, `succ_data_off`) · `328..384`: zero-padded. |
| **Vocab Table** | `384 .. +vocab_bytes` | `vocab_count` entries: `len: u16`, UTF-8 bytes, `prob_q: u8`, `pad_zero: u8`. |
| **Trie Levels `0..=3`** | `4 B`-aligned arrays | Level `lvl` (`ctx_len = lvl + 1`, order `lvl + 2`) represents reverse-chronological contexts `(c_1, c_2, ..., c_{lvl+1})` where `c_1 = history[n - 1]`: `ext_tok: [u16; ctx_count]` (`0` at `lvl = 0`), `bow: [u8; ctx_count]` (`quant[lvl]`), `succ_starts: [u32; ctx_count + 1]`, `child_starts: [u32; ctx_count + 1]` (`0` at `lvl = 3`), and `succ_data: [(target: u16, prob_q: u8); succ_count]` (`3 B` records, `quant[lvl + 1]`). |

> [!IMPORTANT]
> **Single-Pass Walk & Dual Closure Invariants in [fivegram.rs](../crates/tiger-core/src/fivegram.rs):**
> `FivegramLm::step_ln_prob_with_order` initializes `(best_log10, matched_order) = (unigram(target), 1)` (`0` for `<unk>`) and walks downward once (`c_1 -> c_2 -> c_3 -> c_4`): at each reachable `lvl`, if `target` is found in `succ_data`, `best_log10` is **overwritten** with `p(target | ctx)` and `matched_order` is set to `lvl + 2`; otherwise `best_log10 += bow(ctx)` is accumulated before descending to `prev_id = history[n - 2 - lvl]`. `ZhLm::finish_score_zh_5g` uses `matched_order` to cap `W` cohesion at `<= 0.60` when `matched_order >= 4` while restoring monotonic `W` rescue on pruned backoffs. Exact equivalence (`< 1e-6`) with standard Kneser-Ney backoff requires two builder invariants:
> 1. **Topological prefix closure ($5 \to 4 \to 3 \to 2$):** Retaining $(w_1, \dots, w_{k-1}, w_k)$ retains its chronological prefix $(w_1, \dots, w_{k-1})$ so lower-order probabilities and Stolcke backoff weights remain consistent.
> 2. **Mandatory suffix closure ($d = 4 \to 3 \to 2 \to 1$):** Every reverse context node $(c_1, \dots, c_d)$ at `lvl` has its suffix $(c_1, \dots, c_{d-1})$ materialized as a parent node at `lvl - 1` (with `bow_q = 0` and an empty `succ_starts` slice if unobserved directly), guaranteeing the downward walk from `c_1` reaches every surviving 4-gram and 5-gram context in **`2.5×` lower `p50` latency** than 4-order `TCSKNM03` bucket lookups.

### `TCSKNM03` v2 Binary Layout Reference

Legacy v1 (`qbytes = 2`, `step_div = 1e12`, `387 MB`) and compact v2 (`qbytes = 1`, `step_div = 1e9`, `26.53 MB`) share the bucketed `TCSKNM03` layout:

| Section | Offset / Size | Layout |
| :--- | :--- | :--- |
| **Header** | `0 .. 256` (`256 B`) | `0..8`: `b"TCSKNM03"` · `8..12`: `version` (`1` or `2`) · `12..16`: `header_size = 256` · `16..24`: `total_file_bytes: u64` · `24..28`: `max_order = 5` · `28..32`: `vocab_count: u32` · `32..36`: `num_buckets = 256` · `36..40`: `index_stride = 64` · `40..56`: `(vocab_offset, vocab_bytes)` · `56..62`: `(unknown_id, bos_id, eos_id)` · `64..160`: 4 directory offsets (`64 + o * 24`) · `160..240`: 5 `<iIiI>` quantization structs. |
| **Directories & Buckets** | Remaining bytes | `4 × 256 × 40 B` bucket descriptors (`<QQQIIQ>`). Inside each non-empty bucket, sorted context blocks are **immediately followed** by `index_count` sparse-index entries (`index_offset == blocks_offset + block_bytes`), and `bow_q` in an order-`order` block header decodes against `quant[order - 2]`. |

---

## 5. Track 2 Runbook: Pretraining & STE `int8` QAT Distilling `Tiger-Micro-6L` & `Tiger-Micro-4L`

Two `TGRNN01` trainers target the exact same Rust reader in [neural.rs](../crates/tiger-core/src/neural.rs):

- **`Tiger-Micro-6L` (`7.94 MB`, `7,936,268` bytes, `data/tiger-micro-6l.tgrnn`):** `d_model = 256`, `n_layers = 6`, `4Q / 2KV` GQA (`head_dim = 64`), SwiGLU `d_ff = 512` — trained with pure `JAX` + `Optax` static shapes via [tools/colab_train_tiger_micro_tpu.py](../tools/colab_train_tiger_micro_tpu.py) and [colab/train_tiger_micro_tpu.ipynb](../colab/train_tiger_micro_tpu.ipynb) on **Colab `TPU v6e-1`** or **CUDA GPUs (`G4 / A100 / L4`)**.
- **`Tiger-Micro-4L` (`3.83 MB`, `3,834,380` bytes, `data/tiger-micro-4l.tgrnn`):** `d_model = 160`, `n_layers = 4`, `4Q / 2KV` GQA (`head_dim = 40`), SwiGLU `d_ff = 384` — trained with PyTorch via [tools/colab_train_tiger_micro.py](../tools/colab_train_tiger_micro.py) and [colab/train_tiger_micro.ipynb](../colab/train_tiger_micro.ipynb) on **Colab `G4 / A100 / L4` GPUs**.

### `Tiger-Micro-6L` Pure-JAX Static-Shape Pipeline (`TPU v6e-1` / `GPU`)

`colab_train_tiger_micro_tpu.py` aligns all matrix dimensions (`d_model = 256`, `d_ff = 512`, `B = 512 / 64`) to `128`/`256` multiples and loads dense HuggingFace `.safetensors` directly into `jax.jit` with zero `torch_xla` or CUDA-only ops, running unchanged on **`TPU v6e-1`** (`>= 30.8 GiB` HBM auto-selects `Qwen/Qwen3-14B-Base`) and **`G4 / A100 / L4` CUDA JAX** (`< 30.8 GiB` HBM auto-selects `Qwen/Qwen3-8B-Base`; see [docs/COLAB.md](COLAB.md)).

Upload `tools/colab_train_tiger_micro_tpu.py`, `data/zh_lm.tsv`, `data/tigress.dict.yaml`, `benchmarks/nbest/eval_decontam_blocklist.json.gz`, `benchmarks/nbest/distill_hufu_{3g_std,3g_2code,5g_2code}.jsonl.gz`, `benchmarks/nbest/tiger_nbest_colab_bundle.tar.gz`, and (optional) `benchmarks/nbest/chime_dev_trie35m_{std,2code}.jsonl.gz` to `/content/`:

```bash
# Local offline verification (< 2s; verifies TGRNN01 layout, bytes 120..132 patching, and JAX<->NumPy parity if jax is installed)
python3 tools/colab_train_tiger_micro_tpu.py --self-test

# Colab TPU v6e-1 or CUDA GPU (G4 / A100 / L4)
pip install -q -U optax transformers huggingface_hub safetensors datasets

# Phase 1: Pure-JAX static-shape Qwen3 BF16 teacher scoring (B=64, T=32/64 buckets) + 4-pair CPU HF parity preflight
python3 /content/colab_train_tiger_micro_tpu.py \
  --phase score_teacher --work-dir /content --teacher auto --teacher-bs 64 --max-k-distill 8

# Phase 2: Stream 3.0M decontaminated sentences -> [N, 64] uint16 & pretrain Tiger-Micro-6L (12,000 steps, B=512, T=64)
python3 /content/colab_train_tiger_micro_tpu.py \
  --phase pretrain --work-dir /content --pretrain-rows 3000000 --pretrain-steps 12000

# Phase 3: STE per-row int8 QAT + multi-regime ListNet (5g_2code 40% / 3g_std 35% / 3g_2code 25%) + 120k 2-code pairs
python3 /content/colab_train_tiger_micro_tpu.py \
  --phase qat --work-dir /content --qat-steps 4000

# Phase 4: Export tiger-micro-6l.tgrnn, assert <1e-4 NumPy parity, calibrate 3g/5g_std/5g_2code on chime_dev, eval holdouts
python3 /content/colab_train_tiger_micro_tpu.py \
  --phase eval_export --work-dir /content
```

#### Four-Phase `Tiger-Micro-6L` Mechanics

1. **Phase 1 — Static-Shape Pure-JAX Teacher Scoring (`score_teacher`):** Deduplicates Top-8 `(left_anchor + committed_prefix, cand_text, need_eos)` queries (`~125K` unique sequences across `distill_hufu_{3g_std,3g_2code,5g_2code}`), compiles **only two** `@jax.jit` shapes `(B=64, T=32)` and `(B=64, T=64)` (`jax.lax.scan` over Qwen3 layers + 4-way row-chunked `lm_head` `logsumexp` keeping peak HBM `< 0.7 GB` above weights), runs a mandatory 4-pair CPU HuggingFace `transformers` parity pre-flight (`max_per_tok_diff < 0.05`), and checkpoints `(cand_ll, eos_lp)` to `/content/ckpt/scores_hufu_all_qwen3.json.gz` before clearing HBM.
2. **Phase 2 — Self-Normalized Causal Pretraining (`pretrain`):** Streams `3,000,000` decontaminated Chinese/mixed sentences (`~89.3M` non-pad tokens packed into `[N, 64]` `uint16` with cross-sentence `committed_history` prefixes) and trains `Tiger-Micro-6L` (`float32` master weights, `bfloat16` activations) for `12,000` static-shape steps (`B = 512, T = 64`) under:
   $$\mathcal{L}_{\text{pre}} = \operatorname{CE}(z, y) + 0.5\,\operatorname{MSE}\big(\hat{z}_{\log}, \operatorname{sg}(\ln Z)\big) + 0.05\,\mathbb{E}\big[(\ln Z)^2\big]$$
3. **Phase 3 — Multi-Regime STE `int8` QAT & Homocode Margin Distillation (`qat`):** Enables Straight-Through Estimator (`STE`) per-row symmetric `int8` fake-quantization (`scale = max(|w|_inf, 1e-8) / 127`, `round(w / scale)` in `[-127, 127]`) across `tok_emb`, all 6 layers' `Q/K/V/O` + `Gate/Up/Down`, and `lm_head`. Jointly optimizes $0.30\,\mathcal{L}_{\text{pre}} + 0.45\,\mathcal{L}_{\text{ListNet}} + 0.25\,\mathcal{L}_{\text{margin}}$ across `5g_2code` (`40%`), `3g_std` (`35%`), and `3g_2code` (`25%`) distillation batches plus `120,000` mined Tiger 2-code confusion pairs, selecting the best checkpoint strictly on `chime_dev_*`.
4. **Phase 4 — Parity Check, 3-Slot `chime_dev` Calibration & Export (`eval_export`):** Exports `/content/tiger-micro-6l.tgrnn`, verifies `max_abs_diff < 1e-4` (`1.65e-5` achieved) across 32 diverse sequences between pure-NumPy `NumpyTgrnn01Reader` and JAX QAT FP32 (`Precision.HIGHEST`), calibrates `(alpha_3g, eos_w_3g, gate_tau_3g) = (0.20, 0.10, 1.80)` on `chime_dev_3g_std`, `(alpha_5g, eos_w_5g, gate_tau_5g) = (0.35, -0.10, 1.80)` on `chime_dev_trie35m_std`, and `(alpha_5g_2code, eos_w_5g_2code, gate_tau_5g_2code) = (0.40, 0.05, 2.50)` on `chime_dev_trie35m_2code` / `chime_dev_5g_2code`, patches header bytes `64..88` and `120..132` in-place, and writes `/content/track2_micro6l_tpu_report.json`.

### Ultra-Compact `Tiger-Micro-4L` PyTorch Pipeline (`3.83 MB`, `GPU`)

To reproduce the `3.83 MB` `data/tiger-micro-4l.tgrnn` artifact on `G4 / A100 / L4` via PyTorch (`d_model = 160, n_layers = 4, d_ff = 384`):

```bash
python3 tools/colab_train_tiger_micro.py --self-test
pip install -q -U transformers accelerate huggingface_hub datasets
python3 /content/colab_train_tiger_micro.py --phase all --work-dir /content \
  --teacher Qwen/Qwen3.5-9B-Base --pretrain-rows 1600000 --pretrain-steps 5000 --qat-steps 3000
```

### `TGRNN01` v1 Binary Layout & Tokenization Reference

Exact contract shared by `write_tgrnn01_from_arrays` and [neural.rs](../crates/tiger-core/src/neural.rs):

- **Header (`256 B` LE):**
  - `0..8`: magic `b"TGRNN01\0"` · `8..16`: `version = 1`, `header_size = 256` · `16..24`: `total_file_bytes: u64`
  - `24..52`: `vocab_size (8192)`, `d_model (256 | 160)`, `n_layers (6 | 4)`, `n_heads (4)`, `n_kv_heads (2)`, `d_ff (512 | 384)`, `max_seq_len (64)` (`u32` each)
  - `52..64`: `rope_theta: f32 (10000.0)`, `rms_eps: f32 (1e-5)`, `top_k_rerank: u32 (8)`
  - `64..88`: `(alpha_3g, eos_w_3g, gate_tau_3g, alpha_5g, eos_w_5g, gate_tau_5g): [f32; 6]` (3-gram and 5-gram `standard` fusion/gate parameters)
  - `88..120`: `vocab_offset: u64 (256)`, `vocab_bytes: u64`, `weights_offset: u64` (`8 B` aligned), `weights_bytes: u64`
  - **`120..132`: `(alpha_5g_2code, eos_w_5g_2code, gate_tau_5g_2code): [f32; 3]`** — dedicated 5-gram `2code` cruise calibration slot (`config.enable_1jian_stem2`). Backward-compatibly falls back to `(alpha_5g, eos_w_5g, gate_tau_5g)` when both `alpha_5g_2code == 0.0` and `gate_tau_5g_2code == 0.0`; bytes `132..256` are zero-padded.
- **Vocab & Tokenization (`vocab_offset .. +vocab_bytes`):**
  - IDs `0..=5` are fixed to `["<pad>", "<unk>", "<bos>", "<eos>", "<en>", "<num>"]`; IDs `6..8192` are single Unicode characters (`len: u16` + UTF-8 bytes).
  - `tokenize_text` skips ASCII whitespace (`' '`, `\t`, `\r`, `\n`) and `\u{3000}`; collapses `[A-Za-z][A-Za-z0-9_.-]*` to `<en> (4)`; collapses `[0-9]+(\.[0-9]+)?` to `<num> (5)`; maps other characters via `cp_to_id` with fallback `<unk> (1)`.
  - Framing: `ctx = [<bos>] + hist` if `len(hist) < 16` else `hist[-16:]`; `tgt = cand + ([<eos>] if include_eos else [])`; left-trims `ctx` down to `1` token before truncating `tgt` when `len(ctx) + len(tgt) > max_seq_len`.
- **`align4` Weight Stream (`weights_offset .. +weights_bytes`):**
  - Every `f32_vec(n)` advances the cursor to `(pos + 3) & !3` and reads `n × f32` LE. Every `QLinear(rows, cols)` reads `scales: f32_vec(rows)` immediately followed by `rows × cols` row-major signed `i8` weights (`[-127, 127]`).
  - Exact order: `tok_emb(V, d)` -> per layer `0..n_layers`: `attn_norm_w(d)`, `w_q(d, d)`, `w_k(kv_dim, d)`, `w_v(kv_dim, d)`, `w_o(d, d)`, `ffn_norm_w(d)`, `w_gate(d_ff, d)`, `w_up(d_ff, d)`, `w_down(d, d_ff)` -> `final_norm_w(d)` -> `lm_head(V, d)` -> `lm_bias(V)` -> `snlm_w_z(d)` -> `snlm_b_z(1)`.

---

## 6. End-to-End Rust Verification Matrix & Reference Baselines

### Runtime Environment Variables & CLI Overrides

`Engine::load_from_dir` ([lib.rs](../crates/tiger-core/src/lib.rs)) auto-mounts `data/sentence-fivegram-mobile.bin` and `data/tiger-micro-4l.tgrnn` when present on disk, with environment variable and `sentence-bench` flag control for any `TGRLM04` / `TCSKNM03` or `TGRNN01` artifact:

| Control | Effect |
| :--- | :--- |
| `TIGER_FIVEGRAM_BIN=<path>` | Load an alternate `TGRLM04` or `TCSKNM03` v1/v2 binary (set `/nonexistent` to force pure 3-gram mode). |
| `TIGER_NEURAL_BIN=<path>` | Load an alternate `TGRNN01` binary such as `data/tiger-micro-6l.tgrnn` (set `/nonexistent` or `""` to disable Stage-2 neural reranking). |
| `TIGER_NEURAL_ALPHA` / `TIGER_NEURAL_EOS_W` / `TIGER_NEURAL_GATE` | Override all three regime slots (`3g`, `5g`, `5g_2code`) of `alpha`, `eos_w`, or `gate_tau` (`f32`) at load time. |
| `TIGER_NEURAL_EXACT_Z=1` | Evaluate exact `int8` `lm_head` `logsumexp` (cached per LCP hidden state) instead of linear `SNLM` `pred_log_z`. |
| `--neural <path>` / `--no-neural` | `sentence-bench` shortcuts for setting or disabling `TIGER_NEURAL_BIN`. |
| `--neural-alpha <f32>` / `--neural-gate <f32>` | `sentence-bench` overrides for `alpha` and `gate_tau` (pass `--neural-gate 0` to force ungated reranking). |

### Verification Commands Across All Regimes

```bash
# 0. Unit & release-gate integration tests
cargo test --release

# 1. Pure 3-gram (11 MB)
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --app-profile general --corpus benchmarks/external/chime_holdout.tsv

# 2. 3-gram + Tiger-Micro-6L (11 MB + 7.94 MB; beats 387 MB 5-gram on Wanxiang!)
for suite in chime_holdout.tsv wanxiang_suite.tsv hufu_100.txt; do
  TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
    --neural data/tiger-micro-6l.tgrnn --app-profile general \
    --corpus "benchmarks/external/$suite"
done

# 3. TGRLM04 Trie 5-Gram (37.79 MB) + Tiger-Micro-6L (7.94 MB), standard & 2code
for mode in standard 2code; do
  TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
    --neural data/tiger-micro-6l.tgrnn --app-profile general --code-mode "$mode" \
    --corpus benchmarks/external/chime_holdout.tsv
done

# 4. Legacy 387 MB 5-Gram + Tiger-Micro-6L (standard & 2code)
for mode in standard 2code; do
  TIGER_FIVEGRAM_BIN=data/sentence-fivegram-mobile.bin cargo run --release --bin sentence-bench -- \
    --neural data/tiger-micro-6l.tgrnn --app-profile general --code-mode "$mode" \
    --corpus benchmarks/external/chime_holdout.tsv
done

# 5. Cold-start, RSS, keystroke latency & edit-trace micro-benchmark
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin TIGER_NEURAL_BIN=data/tiger-micro-6l.tgrnn \
  cargo run --release --bin ime-bench
```

### Verified `AppProfile::General` (`NOLEARN`) Empirical Reference Table

| Regime | Disk Size | Chime `std` Top-1 | Chime `2code` Top-1 | Wanxiang `std` | Hufu 100 `std` | Built-in `std` | Key `p50` Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`3-gram` (`zh_lm.tsv`)** | `11.00 MB` | `96.53%` | `71.29%` | `95.99%` (`100%` Hit@5) | `91.92%` (`100%` Hit@5) | `93.41%` (`94.51%` no-case) | `~0.29–0.39 ms` |
| **`3-gram + Tiger-Micro-4L`** | `11 MB + 3.83 MB` | `97.72%` | `75.15%` | `96.99%` (`100%` Hit@5) | `94.95%` (`100%` Hit@5) | `95.60%` | `~0.34–0.39 ms` |
| **`3-gram + Tiger-Micro-6L`** | `11 MB + 7.94 MB` | **`98.32%`** | **`79.60%`** | **`98.75%`** (`100%` Hit@5) | **`96.97%`** (`100%` Hit@5) | **`97.80%`** (`98.90%` no-case) | `~0.39–0.56 ms` |
| **`TCSKNM03` v2 (`26.53 MB`) + `Tiger-Micro-4L` (`3.83 MB`)** | `30.36 MB` (+ `11 MB`) | `98.32%` | `88.12%` | `96.24%` | `94.95%` | `96.70%` (`97.80%` no-case) | `~1.15–1.45 ms` |
| **`TGRLM04` Trie (`37.79 MB`) + `Tiger-Micro-6L` (`7.94 MB`)** | **`45.73 MB`** (+ `11 MB`) | **`98.61%`** (`99.80%` Hit@5) | **`90.79%`** (`97.72%` Hit@5, `98.02%` Hit@16, `98.79%` char acc) | **`97.99%`** (`99.75%` Hit@5) | **`95.96%`** (`100%` Hit@5) | **`97.80%`** (`98.90%` no-case) | **`~0.47–0.60 ms`** (`~1.4–2.0 ms` `2code`) |
| **`Legacy 387 MB 5-Gram` (`sentence-fivegram-mobile.bin`)** | `387 MB` (+ `11 MB`) | `99.41%` | `93.47%` | `98.25%` | `97.98%` | `97.80%` | `~1.60–2.20 ms` |
| **`Legacy 387 MB 5-Gram + Tiger-Micro-6L` (`7.94 MB`)** | `395 MB` (+ `11 MB`) | **`99.70%`** (`100%` Hit@5, `99.96%` char acc) | **`95.64%`** (`99.60%` Hit@5) | — | — | — | `~1.61–2.90 ms` |
| *Teacher Ensemble Ceiling (`Qwen3.5-9B + Qwen3-14B` on `3g` Top-8)* | *GPU offline* | *`99.50%`* | *`87.23%`* | *`100.00%`* | *`98.99%`* | — | — |
