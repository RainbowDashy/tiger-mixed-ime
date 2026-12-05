# Language model and neural reranker training runbook

This runbook covers reproducing, pruning, distilling, calibrating, and verifying `tiger-mixed-ime`'s language models:

- **Stage-1 Reverse-History Context Trie 5-grams (`TGRLM04` and `TCSKNM03` v2):** `137.99 MB` `TGRLM04-Max` (`data/tiger-fivegram-trie135m.bin`, `19,500` vocab, `13.40M` 4+5-grams from `680M` decontaminated chars), `37.79 MB` `TGRLM04` (`data/tiger-fivegram-trie35m.bin`, `16,500` vocab, `2.25M` 4+5-grams), and `26.53 MB` bucketed 5-gram (`data/tiger-fivegram-prune25m.bin`), loaded via zero-copy `mmap` in [fivegram.rs](../crates/tiger-core/src/fivegram.rs).
- **Stage-2 BPE neural rerankers (`TGRNN02` v2):** `309.64 MB` `Tiger-Qwen3-0.6B-28L` (`data/tiger-qwen3-0.6b-28l.tgrnn`, accuracy-ceiling Exact-Z SLM), `191.57 MB` `Tiger-Qwen3-0.6B-16L` (`data/tiger-qwen3-0.6b-16l.tgrnn`, BI-selected 16L Exact-Z SLM), `28.77 MB` `Tiger-Qwen-BPE-8L` (`data/tiger-qwen-bpe-8l.tgrnn`, synchronous interactive default), and `77.43 MB` `Tiger-Qwen-BPE-12L-768` (`data/tiger-qwen-bpe-12l.tgrnn`), using tied `int8` embeddings, `Group-64 4-bit affine` (`e8_l4`) layers, and byte-level BPE in [neural.rs](../crates/tiger-core/src/neural.rs).
- **Stage-2 compact character rerankers (`TGRNN01` v1):** `7.94 MB` `Tiger-Micro-6L` (`data/tiger-micro-6l.tgrnn`) and `3.83 MB` `Tiger-Micro-4L` (`data/tiger-micro-4l.tgrnn`), per-row `int8` character Transformers for memory-constrained deployments.
- **Teacher ceiling evaluator:** 9B-14B causal-LM upper-bound scorer and error decomposition ([tools/colab_eval_teacher_ceiling.py](../tools/colab_eval_teacher_ceiling.py)).

For Google Colab machine selection, XLA static-shape rules, OOM prevention, and runtime teardown, read [docs/COLAB.md](COLAB.md). For decoding pipeline methodology and causal waterfall attribution, see [docs/METHODOLOGY.md](METHODOLOGY.md). For Tiger 2/3/4-code lattice rules and Scheme-A keybindings, see [docs/DESIGN.md](DESIGN.md).

---

## 1. Architecture and model tiers

Whole-sentence decoding splits work across two stages with distinct accuracy and latency responsibilities:

| Tier | Asset and format | Footprint | Execution point | Primary responsibility |
| :--- | :--- | :---: | :--- | :--- |
| **Stage-1 base** | [data/zh_lm.tsv](../data/zh_lm.tsv) (`U`/`B`/`T`/`W`/`X`) | `11 MB` | Every lattice edge inside beam search (`beam = 48`) | Monotonic word cohesion (`W`, including `CURATED_TECH_COMPOUNDS`), internal pair cohesion, `2code` 4-key `ZhCompound2` bridges, character 3-grams, and ZH/EN boundary bonuses (`X`). |
| **Stage-1 5-gram** *(optional)* | `data/tiger-fivegram-trie35m.bin` (`TGRLM04`), `data/tiger-fivegram-prune25m.bin` (`TCSKNM03` v2), or `data/sentence-fivegram-mobile.bin` (`TCSKNM03` v1) | `37.79 MB` / `26.53 MB` / `387 MB` | Every CJK character transition inside beam search (`beam = 64` std / `96` `2code`, 4-char `fg_hist` Markov state) | Beam recall and backoff-aware `W` cohesion, especially under high-collision `2code` cruise (`89.01% -> 97.13%` Hit@5 on `chime_holdout`). |
| **Stage-2 BPE reranker** *(default optional)* | `data/tiger-qwen-bpe-8l.tgrnn` (`28.77 MB`) or `data/tiger-qwen-bpe-12l.tgrnn` (`77.43 MB`) (`TGRNN02` v2 `e8_l4`) | `28.77 MB` / `77.43 MB` | Post-beam on Top-8 (`standard`) / Top-24 (`2code` cruise) complete hypotheses | Long-range semantic, cross-clause, and mixed ZH/EN subword disambiguation up to `64` tokens (`committed_history` + candidate). |
| **Stage-2 compact char reranker** *(optional)* | `data/tiger-micro-6l.tgrnn` (`7.94 MB`) or `data/tiger-micro-4l.tgrnn` (`3.83 MB`) (`TGRNN01` v1 `int8`) | `7.94 MB` / `3.83 MB` | Post-beam on Top-8 (`standard`) / Top-24 (`2code` cruise) complete hypotheses | Lightweight semantic reranking when disk or RAM footprint must stay under `10 MB`. |

### How Stage-2 keeps typing latency low

`maybe_rerank_with_neural` in [decoder.rs](../crates/tiger-core/src/decoder.rs), `TinyTransformerLm` in [neural.rs](../crates/tiger-core/src/neural.rs), and `AsyncEngineHost` in [pool.rs](../crates/tiger-core/src/pool.rs) keep steady-state typing fast and safe through six mechanisms:

1. **Regime-aware Stage-1 margin gate (`0 µs` fast path).** `active_fusion_params(has_fivegram, is_2code_cruise)` selects calibrated parameters for 3-gram (`64..76` and `132..144`), 5-gram standard (`76..88` and `144..156`), or 5-gram `2code` cruise (`120..132` and `156..168`). On 5-gram diverging spans that backed off (`matched_order <= 2` or `matched_order == 3 && hist_depth >= 3`) without lexical `W >= 1.2` anchoring, `eff_gate` widens by `backoff_gate_boost`. Reranking skips at `0 µs` whenever `s1_model_gap >= eff_gate`, when `#1` ends in `SpanKind::IncompleteTail`, or on single-segment Pinyin/Symbol lookups. This skips `86.2%` of `TGRLM04 + 8L` `chime_holdout` `standard` sentences.
2. **Prefix-tree batched `15-bit i16 -> i32` SIMD GEMM.** `forward_prefix_tree` deduplicates all eligible candidate token sequences into a single prefix tree, executing shared `<bos> + committed_history + common prefix` nodes once and streaming each layer's `Group-64 4-bit` (`e8_l4`) weight matrix once across all active tree nodes via `dot4_i16_simd` (`~7.3×` lower `p95` latency than per-candidate matvec). A lock-free `NeuralCancelToken` checks for preemption between layers so a new keystroke aborts stale reranking immediately.
3. **`O(d_model)` Self-Normalized Output Head (`SNLM`).** Instead of evaluating a full `24,576`- or `8,192`-token softmax at each step, the head computes one target-token dot product plus a `d_model` linear log-partition estimate (`pred_log_z = w_z · h + b_z`), yielding `ln P(y_t | h_t) ≈ z_{y_t} - pred_log_z(h_t)`. Set `TIGER_NEURAL_EXACT_Z=1` to evaluate exact `logsumexp` over the vocabulary instead.
4. **`AppProfile::General` guards.** Unlocked 2-key `jx` spans keep explicit 2-code `你` ahead of derived `您` (`jxy` / `jx;` unaffected), and symmetric `<unk>` CJK guards block flips involving unknown characters. Under `TGRNN01` (`!nn.is_bpe()`), candidates whose `(raw_start, raw_end)` spans of `EngAuto | EngTypo` differ from Stage-1 `#1` (`en_auto_signature`) are excluded because `TGRNN01` collapses all ASCII to `<en>`. Under `TGRNN02` (`nn.is_bpe()`), `en_auto_signature` is unlocked so the BPE subword model can disambiguate mixed ZH/EN spans directly.
5. **Orthogonal convex fusion and freeze unanimity.** Eligible candidates fuse via `S_chan + S_seg + (1 - lambda) * S_lm1 + alpha * cand_ll + gamma * len_units + eos_w * eos_lp + S_user` (where `len_units` is BPE token count for `TGRNN02` and CJK char count for `TGRNN01`), shifted by `stage1_max - fused_max`. `run_beam_dp` intersects `untruncated_stage1_frozen` with post-Stage-2 `collect_unanimous_frozen` so mid-sentence `<eos>` reranking never prematurely freezes prefixes.
6. **Preemptible two-phase async refinement (`AsyncEngineHost`).** `SessionSnapshot` tracks `revision: u64` and `neural_pending: bool`. `AsyncEngineHost::process_key_fast` (`IpcRequest::ProcessKeyFast`, HTTP `POST /api/key_fast`, C FFI `tiger_process_key_fast_json`) bumps the per-session lock-free `Arc<AtomicU64>` generation before locking `Session`, returns Stage-1 candidates immediately on non-committing preedit edits (`neural_pending = true`), and enqueues latest-wins Stage-2 refinement onto a single background worker (`poll_refined` / `IpcRequest::PollRefined` / `POST /api/poll_refined` / `tiger_poll_refined_json`). Commit actions (`Space`, candidate selection, punctuation commit) always run full Stage-2 synchronously for `100%` commit parity, cutting interactive `p99` `94×` in `std` (`36.90 ms -> 0.39 ms`) and `31×` in `2code` (`90.31 ms -> 2.91 ms`).

---

## 2. Data hygiene and benchmark decontamination

### Corpus roles

- **Blind holdouts (never train on, mine negatives from, or tune hyperparameters on):**
  - `benchmarks/external/chime_holdout.tsv` (`1,010` evaluated sentences)
  - `benchmarks/external/wanxiang_suite.tsv` (`399` evaluated sentences across `base`, `news`, `novel`, `prose`, `tech`)
  - `benchmarks/external/hufu_100.txt` (`99` evaluated sentences)
  - [benchmarks/sentences_suite.tsv](../benchmarks/sentences_suite.tsv) (`91` built-in mixed ZH/EN regression sentences)
- **Dev calibration only:**
  - `benchmarks/external/chime_dev.tsv` (`1,258` evaluated sentences), used solely for QAT validation monitoring, soup selection, and grid-calibrating fusion and gate parameters across `3g`, `5g_std`, and `5g_2code`.
- **Permitted distillation and streaming training sources (after blocklist filtering):**
  - `benchmarks/external/hufu_50k.txt` (filtered against `eval_decontam_blocklist.json.gz` before exporting N-best distillation splits)
  - Streamed HuggingFace corpora: `BAAI/CCI3-HQ` (fallback `Skywork/SkyPile-150B`), `opencsg/Fineweb-Edu-Chinese-V2.1`, `BAAI/IndustryCorpus2*`, and `BelleGroup/train_2M_CN`
  - **Excluded:** `COIG-CQIA` and `clue` (overlap risk with public Chinese NLP and IME evaluation suites).

### Regenerating `eval_decontam_blocklist.json.gz`

Fetch external benchmark suites via [tools/fetch_external_benchmarks.py](../tools/fetch_external_benchmarks.py), then generate the exact-line and CJK 5-gram blocklist (`2,711` normalized lines and `17,282` CJK substrings/5-grams) plus a decontaminated `hufu_50k` split:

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

All training scripts ([colab_build_fivegram.py](../tools/colab_build_fivegram.py), [colab_train_tgrnn02_qwen_bpe.py](../tools/colab_train_tgrnn02_qwen_bpe.py), [colab_train_tgrnn02_12l.py](../tools/colab_train_tgrnn02_12l.py), [colab_train_tiger_micro_tpu.py](../tools/colab_train_tiger_micro_tpu.py), and [colab_train_tiger_micro.py](../tools/colab_train_tiger_micro.py)) load `eval_decontam_blocklist.json.gz` and drop any clause or sentence matching `blocked_lines` or containing any 5-character CJK window in `blocked_5grams`.

### HuggingFace authentication (`HF_TOKEN`)

`BAAI/CCI3-HQ` and `BAAI/IndustryCorpus2` are gated repositories on HuggingFace:

1. Accept the dataset access terms on HuggingFace under your account before launching a corpus job.
2. Provide `HF_TOKEN` via Colab Secrets (`google.colab.userdata.get("HF_TOKEN")`) or upload an untracked dotenv file to `/content/.hf.env`. All Colab runners parse `/content/.hf.env` into `os.environ["HF_TOKEN"]` and `unlink()` it immediately after loading.

---

## 3. Exporting N-best lattices and teacher ceilings

### Exporting pure Stage-1 `tiger_nbest_v1` snapshots

Always pass `--no-neural` to `sentence-bench --dump-nbest` ([sentence-bench.rs](../crates/tiger-core/src/bin/sentence-bench.rs)) so an existing `.tgrnn` artifact on disk does not pre-rerank Stage-1 candidates (`--top-k` defaults to `16` when `--dump-nbest` is set):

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

# 2. TGRLM04 5-gram Stage-1 dev splits (for 5g_std & 5g_2code calibration)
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

# 3. Decontaminated hufu_50k and multi-domain distillation splits (58,328 Top-16 lattices total)
for mode in std 2code; do
  cm=$([ "$mode" = "std" ] && echo "standard" || echo "2code")
  TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
    --no-neural --app-profile general --code-mode "$cm" --limit 5000 --seed 20261204 \
    --corpus benchmarks/external/hufu_50k_decontam.txt \
    --dump-nbest "benchmarks/nbest/distill_hufu_3g_${mode}.jsonl"
  gzip -f "benchmarks/nbest/distill_hufu_3g_${mode}.jsonl"
done

TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
  --no-neural --app-profile general --code-mode 2code --limit 20000 --seed 20261204 \
  --corpus benchmarks/external/hufu_50k_decontam.txt \
  --dump-nbest benchmarks/nbest/distill_hufu_5g_2code_20k.jsonl
gzip -f benchmarks/nbest/distill_hufu_5g_2code_20k.jsonl

# Multi-domain 2code splits (tech_engineering + mixed ZH/EN, de_di_de_grammar, prose_essay_idioms, everyday_chat)
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
  --no-neural --app-profile general --code-mode 2code --limit 24000 --seed 20261205 \
  --corpus benchmarks/external/multidomain_24k_decontam.txt \
  --dump-nbest benchmarks/nbest/distill_multidomain_5g_2code_24k.jsonl
gzip -f benchmarks/nbest/distill_multidomain_5g_2code_24k.jsonl

TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --app-profile general --code-mode 2code --limit 8000 --seed 20261205 \
  --corpus benchmarks/external/multidomain_24k_decontam.txt \
  --dump-nbest benchmarks/nbest/distill_multidomain_3g_2code_8k.jsonl
gzip -f benchmarks/nbest/distill_multidomain_3g_2code_8k.jsonl
```

### Measuring teacher ceilings on Colab GPU

[tools/colab_eval_teacher_ceiling.py](../tools/colab_eval_teacher_ceiling.py) (notebook: [colab/eval_teacher_ceiling.ipynb](../colab/eval_teacher_ceiling.ipynb)) scores unique `(context_prefix, candidate_text, need_closure)` tuples with exact causal-LM token log-probabilities, sets `eos_lp = 0.0` whenever `has_incomplete_tail == true`, guards context-free symmetric substitutions (`你 <-> 您`, `他 <-> 她 <-> 它`), calibrates `(alpha, beta, gamma, margin_tau)` solely on `--dev`, and decomposes remaining errors into `Rerank_Gain`, `Recall_Gap`, and `Bayes_Floor`:

```bash
# Fast local verification (< 1s, no GPU or third-party packages)
python3 tools/colab_eval_teacher_ceiling.py --self-test

# Colab GPU (G4 / A100 BF16 recommended; add --load-in-4bit on <34 GB VRAM for 14B)
python3 tools/colab_eval_teacher_ceiling.py \
  --teacher Qwen/Qwen3-14B-Base --dtype auto --batch-size 32 \
  --dev /content/nbest/chime_dev_3g_std.jsonl.gz \
  --eval /content/nbest/chime_holdout_3g_std.jsonl.gz \
         /content/nbest/wanxiang_3g_std.jsonl.gz \
         /content/nbest/hufu100_3g_std.jsonl.gz \
  --score-cache /content/cache/scores_qwen3_14b.json.gz \
  --out-json /content/reports/report_qwen3_14b_3g_std.json
```

Averaging cached `(cand_ll, eos_lp)` tables across teachers (`Qwen/Qwen3.5-9B-Base` + `Qwen/Qwen3-14B-Base`, or adding `google/gemma-4-12B` and `MiniCPM5-2B`) establishes the blind-holdout reranking ceiling: `99.50%-99.60%` `T_Rerank@8` on `chime_holdout_3g_std` (up from `96.53%` Stage-1), `100.00%` on `wanxiang_3g_std`, and `98.99%` on `hufu100_3g_std`.

---

## 4. Stage-1 compact 5-gram runbook (High-RAM CPU)

[tools/colab_build_fivegram.py](../tools/colab_build_fivegram.py) (notebook: [colab/build_fivegram.ipynb](../colab/build_fivegram.ipynb)) builds `data/tiger-fivegram-trie35m.bin` (`37.79 MB` `TGRLM04` Reverse-History Context Trie, `--format tgrlm04`) or `data/tiger-fivegram-prune25m.bin` (`26.53 MB` `TCSKNM03` v2, `--format tcsknm03`) on a Colab `CPU + High-RAM` (`50+ GB` RAM) runtime without spending GPU compute units.

### End-to-end commands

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

# High-capacity TGRLM04-Max (137.99 MB, 19,500 vocab, 13.40M 4+5-grams from 680M chars)
python3 /content/colab_build_fivegram.py \
  --format tgrlm04 \
  --corpus-mix v2 \
  --tigress-dict /content/tigress.dict.yaml \
  --zh-lm /content/zh_lm.tsv \
  --blocklist /content/eval_decontam_blocklist.json.gz \
  --hf-env /content/.hf.env \
  --work-dir /content/fivegram_work \
  --out-bin /content/tiger-fivegram-trie135m.bin \
  --out-report /content/track1_trie135m_report.json \
  --target-chars 680000000 \
  --target-mb 138.0 \
  --min-vocab 19500 --max-vocab 21500 \
  --order-costs 0.42 0.85 0.24 0.11 \
  --collide-boost-high 12.0 \
  --lmplz-mem 55% \
  --lmplz-prune 0 0 0 0 1

# Optional: emit 26.53 MB TCSKNM03 v2 from the same ARPA (--skip-corpus --skip-lmplz)
python3 /content/colab_build_fivegram.py \
  --format tcsknm03 --skip-corpus --skip-lmplz \
  --work-dir /content/fivegram_work \
  --out-bin /content/tiger-fivegram-prune25m.bin \
  --out-report /content/track1_fivegram_report.json \
  --target-mb 26.5
```

### Pipeline mechanics

1. **Domain-balanced streaming (`420M` CJK chars, `--corpus-mix v2`).** Streams `35%` `BAAI/CCI3-HQ` (`147M`), `30%` `BelleGroup/train_2M_CN` (`126M`, boosting everyday `2code` 4/5-gram recall), `20%` `opencsg/Fineweb-Edu-Chinese-V2.1` (`84M`), and `15%` `BAAI/IndustryCorpus2*` (`63M` across CS/communication, law, education, and medicine). Documents and `>= 15`-char boilerplate clauses are deduplicated via 64-bit `blake2b`, and `523K+` contaminated clauses are dropped.
2. **Bridged CJK clause cleaning and `<unk>` floor.**
   - `fg_hist` in [decoder.rs](../crates/tiger-core/src/decoder.rs) queries CJK codepoints plus `BOS_CP (0x02)` and `EOS_CP (0x03)`, while `bridge_fivegram_hist` bridges 5-gram history across inline English spans (`用 [Rust] 写` preserves `用 -> 写`). `extract_clean_clauses` splits at punctuation and multi-char ASCII runs (`length >= 2`) into `3..=45`-char `<s> ... </s>` clauses and strips stray single ASCII characters on `>= 85%` CJK segments.
   - Observed corpus unigrams are backfilled up to `16,500` tokens from ranked `tigress.dict.yaml` and `zh_lm.tsv` single characters so dictionary characters do not collapse to `<unk>`. `<unk>` is anchored at `-10.2` $\log_{10}$ at compile time, and `FivegramLm::unigram_log10_for` in [fivegram.rs](../crates/tiger-core/src/fivegram.rs) clamps `<unk>` at `UNK_LOG10_FLOOR = -9.8`.
3. **KenLM estimation and Tiger-weighted Stolcke pruning.**
   - `lmplz -o 5 -S 50% --prune 0 0 0 1 1 --discount_fallback` builds the unpruned Modified Kneser-Ney ARPA (`~3.14 GB`, `100.2M` $n$-grams across `16,500` vocab tokens).
   - Each $n$-gram $(h, w)$ of order $o \in \{2,3,4,5\}$ receives utility:
     $$U(h, w) = \frac{P(h, w)^{\alpha} \cdot \left|\log_{10} P_{\text{full}}(w \mid h) - \log_{10} P_{\text{bo}}(w \mid h)\right|^{\beta} \cdot B(w_{-1}, w)}{c_o}$$
     with $(\alpha, \beta) = (0.75, 1.10)$, `TGRLM04` order byte-cost weights $c = (0.20, 0.70, 0.34, 0.15)$ (`(1.0, 1.30, 1.65, 2.00)` for `TCSKNM03`), and Tiger 2-code collision boost $B(w_{-1}, w) = 8.0$ on `zh_lm.tsv` `W` / CS compound edges and top-6,500 2-code-collided targets at orders `3..=5` (`5.0` at order `2`), `3.0-3.5` on other 2-code collisions or `</s>`, and `1.0` otherwise.
   - For `TGRLM04`, non-leading continuations sharing an already-retained context receive a `2.4×` context-amortization bonus (capped at `0.999 × max_in_context`, because extra leaves cost `3 B` vs `10-14 B` for a new context node), while marginal 4/5-grams whose suffix context is absent require `orphan_mult = 3.0 × θ`.
   - Log-space binary search on threshold $\theta$ uses byte-exact size accounting (`compute_exact_tgrlm04_bytes` / `compute_exact_bin_bytes`) to hit `37.79 MB` (`39,622,404` bytes: `1.69M` 2-grams, `2.88M` 3-grams, `1.42M` 4-grams, `830K` 5-grams = `2.25M` 4+5-grams), followed by bottom-up float64 Stolcke backoff renormalization ($\text{bow}(h) = \operatorname{clamp}(\min(0, \log_{10}(M_{\text{num}} / M_{\text{den}})), -4.5, 0.0)$).

### `TGRLM04` Reverse-History Context Trie layout and closure invariants

All integers are little-endian (`qbytes = 1`, `4 B` section alignment):

| Section | Offset / size | Layout |
| :--- | :--- | :--- |
| **Header** | `0 .. 384` (`384 B`) | `0..8`: `b"TGRLM04\0"` · `8..12`: `version = 1` · `12..16`: `header_size = 384` · `16..24`: `total_file_bytes: u64` · `24..28`: `max_order = 5` · `28..32`: `vocab_count: u32` · `32..40`: `(unknown_id, bos_id, eos_id, flags = 0): [u16; 4]` · `40..56`: `(vocab_offset = 384, vocab_bytes): (u64, u64)` · `56..72`: `ctx_counts: [u32; 4]` (`ctx_counts[0] == vocab_count`) · `72..88`: `succ_counts: [u32; 4]` · `88..168`: 5 quantization structs (`<iIiI>`: `pmin_i32 / 1e7`, `pstep_u32 / 1e9`, `bmin_i32 / 1e7`, `bstep_u32 / 1e9`) · `168..328`: 4 level descriptors (`40 B` each `<5Q>`: `ext_tok_off`, `bow_off`, `succ_starts_off`, `child_starts_off`, `succ_data_off`) · `328..384`: zero-padded. |
| **Vocab table** | `384 .. +vocab_bytes` | `vocab_count` entries: `len: u16`, UTF-8 bytes, `prob_q: u8`, `pad_zero: u8`. |
| **Trie levels `0..=3`** | `4 B`-aligned arrays | Level `lvl` (`ctx_len = lvl + 1`, order `lvl + 2`) represents reverse-chronological contexts `(c_1, c_2, ..., c_{lvl+1})` where `c_1 = history[n - 1]`: `ext_tok: [u16; ctx_count]` (`0` at `lvl = 0`), `bow: [u8; ctx_count]` (`quant[lvl]`), `succ_starts: [u32; ctx_count + 1]`, `child_starts: [u32; ctx_count + 1]` (`0` at `lvl = 3`), and `succ_data: [(target: u16, prob_q: u8); succ_count]` (`3 B` records, `quant[lvl + 1]`). |

> [!IMPORTANT]
> **Single-pass walk and dual closure invariants in [fivegram.rs](../crates/tiger-core/src/fivegram.rs):**
> `FivegramLm::step_ln_prob_with_order` initializes `(best_log10, matched_order) = (unigram(target), 1)` (`0` for `<unk>`) and walks downward once (`c_1 -> c_2 -> c_3 -> c_4`). At each reachable `lvl`, if `target` is found in `succ_data`, `best_log10` is overwritten with `p(target | ctx)` and `matched_order` is set to `lvl + 2`; otherwise `best_log10 += bow(ctx)` accumulates before descending to `prev_id = history[n - 2 - lvl]`. `ZhLm::finish_score_zh_5g` uses `matched_order` to cap `W` cohesion at `<= 0.60` when `matched_order >= 4` while restoring monotonic `W` rescue on pruned backoffs. Exact equivalence (`< 1e-6`) with standard Kneser-Ney backoff requires two builder invariants:
> 1. **Topological prefix closure ($5 \to 4 \to 3 \to 2$):** Retaining $(w_1, \dots, w_{k-1}, w_k)$ retains its chronological prefix $(w_1, \dots, w_{k-1})$ so lower-order probabilities and Stolcke backoff weights stay consistent.
> 2. **Mandatory suffix closure ($d = 4 \to 3 \to 2 \to 1$):** Every reverse context node $(c_1, \dots, c_d)$ at `lvl` has its suffix $(c_1, \dots, c_{d-1})$ materialized as a parent node at `lvl - 1` (with `bow_q = 0` and an empty `succ_starts` slice if unobserved directly), so the downward walk from `c_1` reaches every surviving 4-gram and 5-gram context in `2.5×` lower `p50` latency than 4-order `TCSKNM03` bucket lookups.

### `TCSKNM03` v2 binary layout reference

Legacy v1 (`qbytes = 2`, `step_div = 1e12`, `387 MB`) and compact v2 (`qbytes = 1`, `step_div = 1e9`, `26.53 MB`) share the bucketed `TCSKNM03` layout:

| Section | Offset / size | Layout |
| :--- | :--- | :--- |
| **Header** | `0 .. 256` (`256 B`) | `0..8`: `b"TCSKNM03"` · `8..12`: `version` (`1` or `2`) · `12..16`: `header_size = 256` · `16..24`: `total_file_bytes: u64` · `24..28`: `max_order = 5` · `28..32`: `vocab_count: u32` · `32..36`: `num_buckets = 256` · `36..40`: `index_stride = 64` · `40..56`: `(vocab_offset, vocab_bytes)` · `56..62`: `(unknown_id, bos_id, eos_id)` · `64..160`: 4 directory offsets (`64 + o * 24`) · `160..240`: 5 `<iIiI>` quantization structs. |
| **Directories and buckets** | Remaining bytes | `4 × 256 × 40 B` bucket descriptors (`<QQQIIQ>`). Inside each non-empty bucket, sorted context blocks are immediately followed by `index_count` sparse-index entries (`index_offset == blocks_offset + block_bytes`), and `bow_q` in an order-`order` block header decodes against `quant[order - 2]`. |

---

## 5. Stage-2 `TGRNN02` BPE reranker runbook (GPU)

Two `TGRNN02` `e8_l4` trainers target the BPE reader and prefix-tree GEMM engine in [neural.rs](../crates/tiger-core/src/neural.rs):

- **`Tiger-Qwen-BPE-8L` (`28.77 MB` / `28,769,972 B`, `data/tiger-qwen-bpe-8l.tgrnn`, `SHA-256: 77b17cf0c60735664d5b315bb368b32b067c533294f3eb40d3b7a7d559b35f9c`, default Pareto model):** `8L`, `d_model = 512`, `8Q / 4KV` GQA (`head_dim = 64`), SwiGLU `d_ff = 1536`, `vocab = 24,576` merge-closed Qwen3 byte-level BPE (`8,154` single CJK chars), per-head `QK-Norm`, tied `int8` embeddings, `Group-64 4-bit affine` (`e8_l4`) layers, and `O(d_model)` `SNLM` head. Trained via [tools/colab_train_tgrnn02_qwen_bpe.py](../tools/colab_train_tgrnn02_qwen_bpe.py) on **Colab `A100` / `G4`**.
- **`Tiger-Qwen-BPE-12L-768` (`77.43 MB` / `77,429,660 B`, `data/tiger-qwen-bpe-12l.tgrnn`, high-capacity reference):** `12L`, `d_model = 768`, `12Q / 4KV` GQA (`head_dim = 64`), SwiGLU `d_ff = 2304`, `vocab = 32,768` merge-closed Qwen3 BPE (`~112M` params). Trained via [tools/colab_train_tgrnn02_12l.py](../tools/colab_train_tgrnn02_12l.py) on **Colab `A100-40GB/80GB`**, reusing the `Qwen3-14B` lattice score cache. On blind holdouts it reaches `84.95%` (`858/1010`) on `3g` Chime `2code`, `99.00%` (`395/399`) on `3g` Wanxiang, and `91.98%` on `5g` Chime `2code`, while multi-domain `Tiger-Qwen-BPE-8L` beats it across all three (`85.74%`, `99.50%`, and `92.87%`) at `2.7×` smaller disk size and lower CPU latency.

### `Tiger-Qwen-BPE-8L` four-phase GPU pipeline

Upload `tools/colab_train_tgrnn02_qwen_bpe.py`, `data/zh_lm.tsv`, `data/tigress.dict.yaml`, `data/en_lexicon.tsv`, `benchmarks/nbest/eval_decontam_blocklist.json.gz`, `benchmarks/external/hufu_50k_decontam.txt`, `benchmarks/external/multidomain_24k_decontam.txt`, `benchmarks/nbest/distill_multidomain_{5g_2code_24k,3g_2code_8k}.jsonl.gz`, `benchmarks/nbest/distill_hufu_{5g_2code_20k,5g_2code,3g_2code,3g_std}.jsonl.gz`, and `benchmarks/nbest/chime_dev_{3g_std,trie35m_std,trie35m_2code}.jsonl.gz` to `/content/`:

```bash
# Local zero-GPU verification (< 2s; verifies TGRNN02 layout, BPE merges, and pure-NumPy parity)
python3 tools/colab_train_tgrnn02_qwen_bpe.py --self-test

# Colab A100 / G4 (40+ GB VRAM recommended for Qwen3-8B online KL and Qwen3-14B BF16 lattice scoring)
pip install -q -U transformers accelerate huggingface_hub safetensors datasets

# Phase 1: Compact Qwen3-0.6B 151,936 BPE -> 24,576 merge-closed BPE & SVD-project (1024 -> 512, 8 layers)
python3 /content/colab_train_tgrnn02_qwen_bpe.py \
  --phase vocab_init --work-dir /content --base-model Qwen/Qwen3-0.6B-Base

# Phase 2: Score 58,328 Top-16 distillation lattices (736,727 unique candidates) with Qwen3-14B-Base in BF16
python3 /content/colab_train_tgrnn02_qwen_bpe.py \
  --phase score_teacher --work-dir /content --teacher Qwen/Qwen3-14B-Base

# Phase 3: Online token-level KL + CE + SNLM distillation from Qwen3-8B-Base (6,000 steps, 2M decontaminated rows)
python3 /content/colab_train_tgrnn02_qwen_bpe.py \
  --phase distill_pretrain --work-dir /content \
  --online-teacher Qwen/Qwen3-8B-Base --pretrain-rows 2000000 --pretrain-steps 6000

# Phase 4: Multi-domain e8_l4 STE QAT (2,200 steps + 100k confusion pairs), chime_dev calibration & export
python3 /content/colab_train_tgrnn02_qwen_bpe.py \
  --phase qat_soup_export --work-dir /content --qat-steps 2200
```

#### Four-phase `Tiger-Qwen-BPE-8L` mechanics

1. **`vocab_init` (merge-closed BPE compaction and SVD projection).** Compacts `Qwen3-0.6B-Base`'s `151,936` BPE vocabulary down to `24,576` merge-closed tokens covering all `256` single bytes, `8,154` single CJK characters from `tigress.dict.yaml` and `zh_lm.tsv`, high-frequency Chinese compounds, and mixed English subwords. Initializes the 8-layer `d=512` student via frequency-weighted SVD subspace projection (`1024 -> 512`) over 8 stratified `Qwen3-0.6B-Base` layers `[0, 3, 7, 11, 15, 19, 23, 27]`.
2. **`score_teacher` (`Qwen3-14B-Base` multi-domain lattice scoring).** Scores `58,328` `Top-16` Stage-1 lattices (`24k` `5g_2code` and `8k` `3g_2code` multi-domain sentences spanning `tech_engineering` + mixed ZH/EN, `de_di_de_grammar`, `prose_essay_idioms`, and `everyday_chat`, plus `hufu` `5g_2code`, `3g_2code`, and `3g_std`; `736,727` unique `(context_prefix, candidate_text, need_closure)` candidates) using `Qwen/Qwen3-14B-Base` with a 64-sample pre-flight probe, row-chunked `logsumexp`, and 90-second checkpointing into `/content/ckpt_tgrnn02/teacher_scores_14b.json.gz`.
3. **`distill_pretrain` (online `Qwen3-8B-Base` KL + CE + SNLM).** Streams `2,000,000` decontaminated Chinese and mixed ZH/EN sentences (filtering assistant honorific boilerplate such as `您的/为您` and enforcing `eval_decontam_blocklist.json.gz`) and runs `6,000` steps of online token-level KL distillation from `Qwen/Qwen3-8B-Base` over the `24,576`-token vocabulary alongside CE and constant-anchor `SNLM` loss.
4. **`qat_soup_export` (multi-domain `e8_l4` STE QAT, calibration, and export).** Runs `2,200`-step two-parent `e8_l4` STE QAT (`Parent-A` SNLM-calibrated and `Parent-B` `14B` `2code` ListNet/margin) over the `58,328` teacher-scored lattices plus `100,000` synthesized multi-domain 2-code confusion pairs, verifies PyTorch-vs-NumPy `TGRNN02` parity (`< 1e-4`), and joint-calibrates all three regime slots on `chime_dev` (`N = 1,258`, `bos_first_tok_scale = 0.35`, `top_k_rerank = 24`):
   - `3g_std` (`1251/1258` = `99.44%`): `alpha = 0.38, eos_w = -0.08, gate_tau = 3.0, lambda_s1 = 0.15, char_gamma = 0.03, bo_gate = 0.0`
   - `5g_std` (`1252/1258` = `99.52%`): `alpha = 0.45, eos_w = 0.28, gate_tau = 2.2, lambda_s1 = 0.22, char_gamma = -0.26, bo_gate = 1.1`
   - `5g_2code` (`1225/1258` = `97.38%` live with freeze, `100.00%` Hit@5): `alpha = 0.56, eos_w = 0.20, gate_tau = 2.3, lambda_s1 = 0.18, char_gamma = -0.20, bo_gate = 0.0`

### `Tiger-Qwen-BPE-12L-768` high-capacity reference pipeline (`77.43 MB`)

Reuses `/content/ckpt_tgrnn02/teacher_scores_14b.json.gz` from the `8L` run, initializes `12L` (`d=768, vocab=32,768`) via SVD projection (`2048 -> 768`) from `Qwen/Qwen3-1.7B-Base`, distills online from `Qwen/Qwen3-8B-Base`, and runs two-parent `e8_l4` QAT (`Parent-A` winner, `max_abs_diff = 1.40e-3`, `bos_first_tok_scale = 0.35`, `chime_dev`: `3g_std 1252/1258`, `5g_std 1252/1258`, `5g_2code 1224/1258`):

```bash
python3 tools/colab_train_tgrnn02_12l.py --self-test

python3 /content/colab_train_tgrnn02_12l.py \
  --phase all --work-dir /content \
  --init-model Qwen/Qwen3-1.7B-Base \
  --online-teacher Qwen/Qwen3-8B-Base \
  --pretrain-rows 2000000 --pretrain-steps 6000 --qat-steps 2000
```

### Intact-width `Tiger-Qwen3-0.6B-28L` (`309.64 MB`) and `16L` (`191.57 MB`) Exact-Z pipeline

[tools/colab_train_tgrnn02_qwen06b.py](../tools/colab_train_tgrnn02_qwen06b.py) preserves `Qwen/Qwen3-0.6B-Base`'s native width (`d_model = 1024`, `16Q / 8KV`, `explicit_head_dim = 128`, `d_ff = 3072`) with zero SVD projection loss, compacts a CJK-first `32,768`-token merge-closed BPE (`9,004` single CJK chars + `~16.5K` native Chinese compound merges at Qwen3 ranks `99K-151K`), maps `BOS_ID` and `EOS_ID` to `"。"` (`hf_id = 1773`) to eliminate `<|endoftext|>` document-start bias, and sets `arch_flags = 63` (`31 | FLAG_EXACT_LOG_Z`):

```bash
# Local zero-GPU Exact-Z & header verification (< 2s)
python3 tools/colab_train_tgrnn02_qwen06b.py --self-test

# Colab GPU (A100 / G4 / L4 / T4): Phase 1 intact init + Block Influence (BI) 16L selection,
# hybrid K=24 lattice teacher scoring, 28L Step0-PTQ / Exact-Z QAT, and 16L KL healing + QAT soup
python3 /content/colab_train_tgrnn02_qwen06b.py \
  --phase all --work-dir /content --base-model Qwen/Qwen3-0.6B-Base
```

- **`Tiger-Qwen3-0.6B-28L` (`309,643,964 B` = `309.64 MB`):** All 28 intact layers (`Step0-PTQ` winner on `chime_dev` `2code`: `1,241/1,258 = 98.65%`, `+52/-1`, Exact-Z NumPy-vs-PyTorch parity `2.29e-5`), calibrated with `bos_first_tok_scale = 0.75` (`5g_2code`: `alpha = 0.84, lambda = 0.40, eos_w = 0.15, gamma = 0.12, gate_tau = 5.5, bo_gate = 1.4`; `5g_std`: `alpha = 0.68, lambda = 0.40, eos_w = 0.0, gamma = -0.15, gate_tau = 4.5, bo_gate = 1.1`; `3g_std`: `alpha = 0.54, lambda = 0.10, eos_w = 0.15, gamma = -0.15, gate_tau = 4.5`).
- **`Tiger-Qwen3-0.6B-16L` (`191,568,572 B` = `191.57 MB`):** 16 intact-width layers `[0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 16, 19, 20, 21, 26, 27]` selected via Block Influence `1 - cos_sim(x_in, x_out)`, online KL-healed + Exact-Z STE QAT (`SOUP-50` winner on `chime_dev` `2code`: `1,232/1,258 = 97.93%`, parity `1.80e-5`).

### `TGRNN02` v2 binary layout and BPE contract

Shared between the Python exporters and [neural.rs](../crates/tiger-core/src/neural.rs) (`256 B` LE header, `4 B`-aligned float vectors):

- **Header (`0 .. 256`):**
  - `0..8`: magic `b"TGRNN02\0"` · `8..16`: `version = 2`, `header_size = 256` · `16..24`: `total_file_bytes: u64`
  - `24..52`: `vocab_size (24576 | 32768)`, `d_model (512 | 768)`, `n_layers (8 | 12)`, `n_heads (8 | 12)`, `n_kv_heads (4)`, `d_ff (1536 | 2304)`, `max_seq_len (64)` (`u32` each)
  - `52..64`: `rope_theta: f32 (1000000.0)`, `rms_eps: f32 (1e-6)`, `top_k_rerank: u32 (24)`
  - `64..88`: `(alpha_3g, eos_w_3g, gate_tau_3g, alpha_5g, eos_w_5g, gate_tau_5g): [f32; 6]`
  - `88..120`: `vocab_offset: u64 (256)`, `vocab_bytes: u64`, `weights_offset: u64` (`8 B` aligned), `weights_bytes: u64`
  - `120..132`: `(alpha_5g_2code, eos_w_5g_2code, gate_tau_5g_2code): [f32; 3]`
  - `132..168`: `(lambda_3g, gamma_3g, bo_gate_3g, lambda_5g, gamma_5g, bo_gate_5g, lambda_5g_2code, gamma_5g_2code, bo_gate_5g_2code): [f32; 9]`
  - `168..204`: `explicit_head_dim: u32 (64)` · `arch_flags: u32` · `merges_offset: u64` · `merges_bytes: u64` · `merges_count: u32` · `bos_id: u16` · `eos_id: u16` · `bos_first_tok_scale: f32` (`204..256` zero-padded).
- **Architecture flags (`arch_flags` bitmask):**
  - `FLAG_BPE_TOKENIZER = 1` (`1 << 0`)
  - `FLAG_TIED_LM_HEAD = 2` (`1 << 1`)
  - `FLAG_QK_NORM = 4` (`1 << 2`)
  - `FLAG_LAYER_INT4_G64 = 8` (`1 << 3`)
  - `FLAG_NO_LM_BIAS = 16` (`1 << 4`)
  - `FLAG_EXACT_LOG_Z = 32` (`1 << 5`)
  - Standard SNLM `e8_l4` BPE models (`8L`, `12L`) set `arch_flags = 31`; Exact-Z `e8_l4` BPE models (`16L`, `28L`) set `arch_flags = 63` (`31 | FLAG_EXACT_LOG_Z`) and `explicit_head_dim = 128`.
- **Vocab, merges, and canonical mixed-script normalization:**
  - `vocab_offset .. +vocab_bytes`: `vocab_size` raw byte entries (`len: u16` + raw token bytes), including all `256` single-byte tokens.
  - `merges_offset .. +merges_bytes`: `merges_count` priority-ordered `6 B` records `(left: u16, right: u16, merged: u16)`.
  - `normalize_bpe_text` strips leading and trailing whitespace and collapses interior whitespace to a single ASCII `' '` only when both adjacent kept characters are ASCII, removing Pangu spaces between CJK and English while keeping spaces between ASCII words.
  - `bos_first_tok_scale` scales the first candidate token's log-probability when `committed_history` is empty (runtime override `TIGER_NEURAL_BOS_SCALE`), mitigating `<bos>` first-token calibration bias on isolated sentences.
- **Weight stream (`weights_offset .. +weights_bytes`, `align4`):**
  - `tok_emb(V, d)` as per-row `int8` (`QLinearInt8`: `scales: f32[V]` + `i8[V × d]`).
  - Per layer `0..n_layers`: `attn_norm_w(d)` -> `w_q(q_dim, d)`, `w_k(kv_dim, d)`, `w_v(kv_dim, d)` -> (if `FLAG_QK_NORM`) `q_norm_w(head_dim)`, `k_norm_w(head_dim)` -> `w_o(d, q_dim)` -> `ffn_norm_w(d)` -> `w_gate(d_ff, d)`, `w_up(d_ff, d)`, `w_down(d, d_ff)`. When `FLAG_LAYER_INT4_G64` is set, each linear matrix stores `scales: f32[rows × (cols/64)]`, `mins: f32[rows × (cols/64)]`, and packed 4-bit nibbles `u8[rows × (cols/2)]` (`w = min + scale * q`, `q ∈ [0, 15]`).
  - Tail: `final_norm_w(d)` -> (if `!FLAG_TIED_LM_HEAD`) `lm_head(V, d)` -> (if `!FLAG_NO_LM_BIAS`) `lm_bias(V)` -> `snlm_w_z(d)` -> `snlm_b_z(1)`.

---

## 6. Compact `TGRNN01` character reranker runbook (TPU / GPU)

For footprint-constrained deployments under `10 MB`, two `TGRNN01` v1 trainers target the same reader in [neural.rs](../crates/tiger-core/src/neural.rs):

- **`Tiger-Micro-6L` (`7.94 MB`, `7,936,268 B`, `data/tiger-micro-6l.tgrnn`):** `d_model = 256`, `n_layers = 6`, `4Q / 2KV` GQA (`head_dim = 64`), SwiGLU `d_ff = 512`. Trained with pure `JAX` + `Optax` static shapes via [tools/colab_train_tiger_micro_tpu.py](../tools/colab_train_tiger_micro_tpu.py) and [colab/train_tiger_micro_tpu.ipynb](../colab/train_tiger_micro_tpu.ipynb) on **Colab `TPU v6e-1`** or **CUDA GPUs (`G4 / A100 / L4`)**.
- **`Tiger-Micro-4L` (`3.83 MB`, `3,834,380 B`, `data/tiger-micro-4l.tgrnn`):** `d_model = 160`, `n_layers = 4`, `4Q / 2KV` GQA (`head_dim = 40`), SwiGLU `d_ff = 384`. Trained with PyTorch via [tools/colab_train_tiger_micro.py](../tools/colab_train_tiger_micro.py) and [colab/train_tiger_micro.ipynb](../colab/train_tiger_micro.ipynb) on **Colab `G4 / A100 / L4`**.

### `Tiger-Micro-6L` pure-JAX static-shape pipeline (`TPU v6e-1` / `GPU`)

`colab_train_tiger_micro_tpu.py` aligns matrix dimensions (`d_model = 256`, `d_ff = 512`, `B = 512 / 64`) to `128`/`256` multiples and loads dense HuggingFace `.safetensors` directly into `jax.jit` with zero `torch_xla` ops. On `>= 30.8 GiB` HBM (`TPU v6e-1`) it auto-selects `Qwen/Qwen3-14B-Base`; on smaller GPUs it auto-selects `Qwen/Qwen3-8B-Base`:

```bash
python3 tools/colab_train_tiger_micro_tpu.py --self-test

pip install -q -U optax transformers huggingface_hub safetensors datasets

python3 /content/colab_train_tiger_micro_tpu.py \
  --phase score_teacher --work-dir /content --teacher auto --teacher-bs 64 --max-k-distill 8

python3 /content/colab_train_tiger_micro_tpu.py \
  --phase pretrain --work-dir /content --pretrain-rows 3000000 --pretrain-steps 12000

python3 /content/colab_train_tiger_micro_tpu.py \
  --phase qat --work-dir /content --qat-steps 4000

python3 /content/colab_train_tiger_micro_tpu.py \
  --phase eval_export --work-dir /content
```

1. **`score_teacher`:** Compiles two static `@jax.jit` buckets `(B=64, T=32)` and `(B=64, T=64)` (`jax.lax.scan` + 4-way row-chunked `lm_head` `logsumexp`), runs a 4-pair CPU HuggingFace parity check (`max_per_tok_diff < 0.05`), and checkpoints `(cand_ll, eos_lp)`.
2. **`pretrain`:** Streams `3,000,000` decontaminated sentences (`~89.3M` tokens packed into `[N, 64]` `uint16`) and runs `12,000` steps (`B = 512, T = 64`) under:
   $$\mathcal{L}_{\text{pre}} = \operatorname{CE}(z, y) + 0.5\,\operatorname{MSE}\big(\hat{z}_{\log}, \operatorname{sg}(\ln Z)\big) + 0.05\,\mathbb{E}\big[(\ln Z)^2\big]$$
3. **`qat`:** Enables per-row symmetric `int8` STE fake-quantization (`[-127, 127]`) across all weights, optimizing $0.30\,\mathcal{L}_{\text{pre}} + 0.45\,\mathcal{L}_{\text{ListNet}} + 0.25\,\mathcal{L}_{\text{margin}}$ across `5g_2code` (`40%`), `3g_std` (`35%`), `3g_2code` (`25%`), and `120,000` mined 2-code confusion pairs.
4. **`eval_export`:** Verifies `< 1e-4` NumPy parity (`1.65e-5` achieved), calibrates `3g`, `5g_std`, and `5g_2code` slots on `chime_dev_*`, and patches header bytes `64..88` and `120..132`.

### `Tiger-Micro-4L` PyTorch pipeline (`3.83 MB`, `GPU`)

```bash
python3 tools/colab_train_tiger_micro.py --self-test
pip install -q -U transformers accelerate huggingface_hub datasets
python3 /content/colab_train_tiger_micro.py --phase all --work-dir /content \
  --teacher Qwen/Qwen3.5-9B-Base --pretrain-rows 1600000 --pretrain-steps 5000 --qat-steps 3000
```

### `TGRNN01` v1 binary layout reference

`TGRNN01` uses the same `256 B` LE header prefix (`0..168`) as `TGRNN02` with magic `b"TGRNN01\0"`, `version = 1`, `rope_theta = 10000.0`, `rms_eps = 1e-5`, and bytes `168..256` zero-padded (`arch_flags = 0`, untied `int8` `lm_head`, `lm_bias(V)` present, no `QK-Norm`). Vocabulary IDs `0..=5` are fixed to `["<pad>", "<unk>", "<bos>", "<eos>", "<en>", "<num>"]`, and IDs `6..8192` are single Unicode characters. ASCII identifiers collapse to `<en> (4)` and numbers collapse to `<num> (5)`.

---

## 7. End-to-end Rust verification matrix and reference baselines

### Runtime environment variables and CLI overrides

`Engine::load_from_dir` ([lib.rs](../crates/tiger-core/src/lib.rs)) auto-mounts `data/sentence-fivegram-mobile.bin` for Stage-1 5-gram and prefers `data/tiger-qwen-bpe-8l.tgrnn` (falling back to `data/tiger-micro-4l.tgrnn`) for Stage-2 when present on disk:

| Control | Effect |
| :--- | :--- |
| `TIGER_FIVEGRAM_BIN=<path>` | Load an alternate `TGRLM04` or `TCSKNM03` v1/v2 binary (set `/nonexistent` to force pure 3-gram mode). |
| `TIGER_NEURAL_BIN=<path>` | Load an alternate `TGRNN02` or `TGRNN01` binary (set `/nonexistent` or `""` to disable Stage-2 neural reranking). |
| `TIGER_NEURAL_ALPHA` / `TIGER_NEURAL_EOS_W` / `TIGER_NEURAL_GATE` | Override all three regime slots (`3g`, `5g`, `5g_2code`) of `alpha`, `eos_w`, or `gate_tau` (`f32`) at load time. |
| `TIGER_NEURAL_LAMBDA` / `TIGER_NEURAL_GAMMA` / `TIGER_NEURAL_BO_GATE` | Override all three regime slots of `lambda_s1`, `char_gamma`, or `backoff_gate_boost` (`f32`). |
| `TIGER_NEURAL_BOS_SCALE` | Override `TGRNN02` `bos_first_tok_scale` (`f32` clamped to `[0.0, 2.0]`). |
| `TIGER_NEURAL_EXACT_Z=1` | Evaluate exact vocabulary `logsumexp` (cached per prefix-tree hidden state) instead of linear `SNLM` `pred_log_z`. |
| `--neural <path>` / `--no-neural` | `sentence-bench` shortcuts for setting or disabling `TIGER_NEURAL_BIN`. |
| `--neural-{alpha,eos-w,gate,lambda,gamma,bo-gate} <f32>` | `sentence-bench` runtime overrides (pass `--neural-gate 0` to force ungated reranking). |

### Verification commands across regimes

```bash
# 0. Unit and release-gate integration tests
cargo test --release

# 1. Pure 3-gram (11 MB)
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --app-profile general --corpus benchmarks/external/chime_holdout.tsv

# 2. 3-gram + Tiger-Qwen-BPE-8L (11 MB + 28.77 MB)
for suite in chime_holdout.tsv wanxiang_suite.tsv hufu_100.txt; do
  TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
    --neural data/tiger-qwen-bpe-8l.tgrnn --app-profile general \
    --corpus "benchmarks/external/$suite"
done

# 3. TGRLM04 Trie 5-gram (37.79 MB) + Tiger-Qwen-BPE-8L (28.77 MB = 66.56 MB combined), std & 2code
for mode in standard 2code; do
  TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
    --neural data/tiger-qwen-bpe-8l.tgrnn --app-profile general --code-mode "$mode" \
    --corpus benchmarks/external/chime_holdout.tsv
done

# 4. Compact TGRLM04 (37.79 MB) + Tiger-Micro-6L (7.94 MB = 45.73 MB combined), std & 2code
for mode in standard 2code; do
  TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
    --neural data/tiger-micro-6l.tgrnn --app-profile general --code-mode "$mode" \
    --corpus benchmarks/external/chime_holdout.tsv
done

# 5. Cold-start, RSS, keystroke latency, and edit-trace micro-benchmark
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin TIGER_NEURAL_BIN=data/tiger-qwen-bpe-8l.tgrnn \
  cargo run --release --bin ime-bench
```

### Verified `AppProfile::General` (`NOLEARN`) empirical reference table

Key `p50` latencies below are single-core uncontended synchronous measurements. Cold start for `TGRLM04 + Tiger-Qwen-BPE-8L` is `~223-230 ms` with `~162-181 MB` RSS. Under `AsyncEngineHost::process_key_fast` (`ime-bench`, `13/13` = `100.00%` `Space`-commit parity), interactive keystroke latency drops to `p50 = 0.14 ms` / `p99 = 0.39 ms` (`1,576 keys/sec`) in standard mode (`94×` lower `p99`) and `p50 = 1.47 ms` / `p99 = 2.91 ms` (`457 keys/sec`) in `2code` mode (`31×` lower `p99`).

| Regime | Optional model size | Chime `std` Top-1 | Chime `2code` Top-1 | Wanxiang `std` | Hufu 100 `std` | Built-in `std` | Key `p50` latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`3-gram` (`zh_lm.tsv`)** | `0 MB` (`11 MB` base) | `96.53%` (`99.60%` Hit@5) | `71.29%` (`89.01%` Hit@5) | `95.99%` (`100%` Hit@5) | `91.92%` (`100%` Hit@5) | `93.41%` (`94.51%` no-case) | `~0.12-0.16 ms` (`0.92 ms` `2code`) |
| **`3-gram + Tiger-Micro-4L`** | `3.83 MB` | `98.42%` (`99.70%` Hit@5) | `76.63%` | `97.49%` (`100%` Hit@5) | `97.98%` (`100%` Hit@5) | `96.70%` | `~0.43-0.83 ms` |
| **`3-gram + Tiger-Micro-6L`** | `7.94 MB` | `98.51%` (`99.70%` Hit@5) | `80.40%` (`90.10%` Hit@5) | `98.75%` (`100%` Hit@5) | `96.97%` (`100%` Hit@5) | `97.80%` (`98.90%` no-case) | `~0.44-0.95 ms` |
| **`3-gram + Tiger-Qwen-BPE-8L`** | `28.77 MB` | `98.81%` (`99.70%` Hit@5, `99.86%` char) | `85.74%` (`90.30%` Hit@5, `97.85%` char) | **`99.50%`** (`100%` Hit@5, `99.92%` char) | `96.97%` (`100%` Hit@5) | `97.80%` (`98.90%` no-case) | `~0.33-0.58 ms` (`< 2.9 ms` async) |
| **`3-gram + Tiger-Qwen-BPE-12L-768`** | `77.43 MB` | n/a | `84.95%` (`858/1010`) | `99.00%` (`395/399`) | n/a | n/a | *High-capacity reference* |
| **`3-gram + Tiger-Qwen3-0.6B-28L`** | `309.64 MB` | **`99.11%`** (`99.70%` Hit@5, `99.89%` char) | **`88.12%`** (`90.30%` Hit@5, `+172/-4`) | `98.75%` (`100%` Hit@5) | **`98.99%`** (`100%` Hit@5) | **`98.90%`** (`90/91`) | *Exact-Z `K=24` ceiling on `3g`* |
| **`TGRLM04` Trie 5-gram only** | `37.79 MB` | `98.51%` (`100.00%` Hit@5) | `86.24%` (`97.13%` Hit@5) | `95.74%` (`99.25%` Hit@5) | `93.94%` (`98.99%` Hit@5) | `95.60%` (`96.70%` no-case) | `~0.17-0.20 ms` (`1.67 ms` `2code`) |
| **`TGRLM04-Max` Trie 5-gram only** | `137.99 MB` | `98.51%` (`100.00%` Hit@5) | `88.91%` (`98.22%` Hit@5, `98.43%` char) | `96.99%` (`99.50%` Hit@5) | `91.92%` (`100%` Hit@5) | `97.80%` (`98.90%` no-case) | `~0.55 ms` |
| **`TGRLM04 + Tiger-Micro-6L`** | `45.73 MB` | `98.81%` (`100.00%` Hit@5) | `90.79%` (`97.82%` Hit@5, `98.79%` char) | `98.25%` (`99.75%` Hit@5) | `95.96%` (`100%` Hit@5) | `97.80%` (`98.90%` no-case) | `~0.55-0.74 ms` (`2.37-3.08 ms` `2code`) |
| **`TGRLM04 + Tiger-Qwen-BPE-8L`** | `66.56 MB` | `99.11%` (`100.00%` Hit@5, `99.89%` char) | `92.87%` (`97.92%` Hit@5, `99.05%` char) | `98.50%` (`99.75%` Hit@5) | `97.98%` (`100%` Hit@5) | `97.80%` (`98.90%` no-case) | `~0.23-0.31 ms` (async `p99` `0.39` / `2.91 ms`) |
| **`TGRLM04-Max + Tiger-Qwen-BPE-8L`** *(sync default)* | **`166.76 MB`** | **`99.41%`** (`100.00%` Hit@5, `99.94%` char) | **`94.46%`** (`98.71%` Hit@5, `99.20%` char) | `97.74%` (`100%` Hit@5) | **`97.98%`** (`100%` Hit@5) | **`97.80%`** (`98.90%` no-case) | `key_p50 ~0.73 ms`, `p99 ~30.0 ms` (async `p99 ~1.02 ms`) |
| **`TGRLM04 + Tiger-Qwen3-0.6B-16L`** | `229.36 MB` | `99.41%` (`100.00%` Hit@5, `99.94%` char) | `95.05%` (`98.12%` Hit@5, `99.32%` char) | n/a | n/a | n/a | *Sent `p50 ~683 ms` (`2code`)* |
| **`TGRLM04 + Tiger-Qwen3-0.6B-28L`** | `347.43 MB` | **`99.70%`** (`100.00%` Hit@5, `99.96%` char, `+12/-0`) | **`96.34%`** (`97.92%` Hit@5, `99.52%` char, `+107/-2`) | n/a | n/a | n/a | *Sent `p50 ~8.6 ms` std / `1.11 s` `2code`* |
| **`TGRLM04-Max + Tiger-Qwen3-0.6B-16L`** | `329.56 MB` | `99.41%` (`100.00%` Hit@5, `+9/-0`) | **`95.45%`** (`98.71%` Hit@5; **`96.04%`** `ctx`) | `98.25%` (`90.73%` `2code`) | **`98.99%`** (`100%` Hit@5) | `97.80%` (`98.90%` no-case) | *Sent `p50 ~8.0 ms` std / `567 ms` `2code`* |
| **`TGRLM04-Max + Tiger-Qwen3-0.6B-28L`** *(ceiling)* | **`447.63 MB`** | **`99.50%`** (`100.00%` Hit@5, `99.96%` char) | **`97.13%`** (`98.61%` Hit@5, `99.58%` char, `+85/-1`; **`97.62%` (`+86/-0`)** `ctx`) | **`98.50%`** (`100%` Hit@5; **`92.73%`** `2code`) | **`97.98%`** (`100%` Hit@5) | **`97.80%`** (`98.90%` no-case) | *Sent `p50 ~8.0 ms` std / `820 ms` `2code`* |
| **`Legacy 387 MB 5-gram + Tiger-Micro-6L`** | `395 MB` | `99.70%` (`100%` Hit@5, `99.96%` char) | `95.64%` (`99.60%` Hit@5) | `98.75%` (`100%` Hit@5) | `97.98%` (`100%` Hit@5) | `97.80%` | `~1.78-2.49 ms` (`6.88 ms` `2code`) |
| *Teacher ensemble ceiling (`3g` Top-8)* | *GPU offline* | *`99.50%`* | *`87.23%`* | *`100.00%`* | *`98.99%`* | n/a | n/a |
