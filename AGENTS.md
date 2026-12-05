# AGENTS.md — `tiger-mixed-ime`

Pure safe Rust (`#![forbid(unsafe_code)]`) whole-sentence Tiger 2/3/4-code + modeless English mixed IME engine. See [docs/DESIGN.md](docs/DESIGN.md) for architecture and Scheme-A keybindings, [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for end-to-end decoding pipeline methodology and causal waterfall error attribution, [docs/TRAINING.md](docs/TRAINING.md) for 5-gram (`TGRLM04` / `TCSKNM03`) and `Tiger-Micro-6L` / `Tiger-Micro-4L` (`TGRNN01`) LM training/distillation/verification runbooks, and [docs/COLAB.md](docs/COLAB.md) for Google Colab GPU/TPU machine selection, XLA static-shape rules, OOM prevention, and execution hygiene.

## Build & Verification

```bash
# Run workspace unit & integration tests
cargo test --release

# Fast core library test loop
cargo test --release -p tiger-core --lib
```

Every crate in `crates/` (except platform FFI shells where needed) enforces `#![forbid(unsafe_code)]`. Keep `tiger-core` zero-platform-coupling.

## Benchmarking Discipline

`Engine::load_from_dir` automatically mounts `data/sentence-fivegram-mobile.bin` (or `TIGER_FIVEGRAM_BIN` supporting `TGRLM04` and `TCSKNM03`) and `data/tiger-micro-4l.tgrnn` (or `TIGER_NEURAL_BIN`, e.g. `data/tiger-micro-6l.tgrnn`; runtime overrides `TIGER_NEURAL_ALPHA`, `TIGER_NEURAL_EOS_W`, `TIGER_NEURAL_GATE`, `TIGER_NEURAL_LAMBDA`, `TIGER_NEURAL_GAMMA`, `TIGER_NEURAL_BO_GATE`, `TIGER_NEURAL_EXACT_Z`) when present on disk. Because 3-gram (`zh_lm.tsv`), 5-gram (`TGRLM04` / `TCSKNM03`), and Stage-2 neural reranking (`TGRNN01`) have different score scales and latency profiles, **every decoder, dictionary, or LM change must be benchmarked across 3-gram and 5-gram regimes** under `--app-profile general` (`NOLEARN` baseline; pass `--no-neural` to isolate Stage-1 or `--neural <path>` to enable Stage-2):

```bash
# Fetch external corpora into gitignored benchmarks/external/
python3 tools/fetch_external_benchmarks.py

# 1. Force pure 3-gram Stage-1 (ignore 5-gram & neural binaries)
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --app-profile general --corpus benchmarks/external/chime_holdout.tsv

TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --app-profile general --corpus benchmarks/external/hufu_100.txt

# 2. 3-gram + Tiger-Micro-6L Stage-2 reranker (7.94 MB TGRNN01; or data/tiger-micro-4l.tgrnn at 3.83 MB)
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --neural data/tiger-micro-6l.tgrnn --app-profile general \
  --corpus benchmarks/external/chime_holdout.tsv

# 3. TGRLM04 Trie 5-gram (37.79 MB) + Tiger-Micro-6L (45.73 MB combined; or omit TIGER_FIVEGRAM_BIN for legacy 387 MB)
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-micro-6l.tgrnn --app-profile general \
  --corpus benchmarks/external/chime_holdout.tsv

# 4. Latency / cold-start / edit-trace micro-benchmark
cargo run --release --bin ime-bench
```

* Use `--record benchmarks/history.jsonl --tag <label>` to log comparable runs (`sentence-bench` supports `alt1|alt2` pipe alternatives in expected columns, plus `--dump-nbest`, `--neural-alpha`, `--neural-eos-w`, `--neural-gate`, `--neural-lambda`, `--neural-gamma`, and `--neural-bo-gate`).
* Pass `--waterfall` (optionally with `--json`) on `sentence-bench` to decompose `1 - Top1` into the 11 mutually exclusive causal pipeline stages (`Encode_OOV` through `HomocodeSymmetryTie` / `ModelRankMiss`; see [docs/METHODOLOGY.md](docs/METHODOLOGY.md)) — never tune a downstream stage to mask an upstream miss or `HomocodeSymmetryTie`.
* Model artifacts (gitignored; see [docs/TRAINING.md](docs/TRAINING.md) to reproduce from scratch):
  * `data/tiger-fivegram-trie35m.bin` (`37.79 MB`, `TGRLM04` Reverse-History Context Trie, `16,500` vocab, `2.25M` 4+5-grams, `2.5×` faster `p50` lookup than `TCSKNM03` v2) and `data/tiger-micro-6l.tgrnn` (`7.94 MB`, `TGRNN01` `int8` `6L` `d=256` GQA + SNLM with bytes `120..132` `5g_2code` slot and bytes `132..168` orthogonal fusion + backoff-gate calibration).
  * `data/tiger-fivegram-prune25m.bin` (`26.53 MB`, `TCSKNM03` v2 `qbytes=1`) and `data/tiger-micro-4l.tgrnn` (`3.83 MB`, `TGRNN01` `int8` `4L` `d=160` GQA + SNLM).
  * `data/sentence-fivegram-mobile.bin` (`~387 MB`, `TCSKNM03` v1) from `viui798/viui-tiger-sentense` release `v0.3.28` (nested directory prefix inside release zip).
* Current `AppProfile::General` (`NOLEARN`) reference baselines (full matrix in [docs/TRAINING.md](docs/TRAINING.md)):
  * **Built-in 3-gram (`11 MB`):** Chime `96.53%` (`99.60%` Hit@5; `71.29%` `2code`), Wanxiang `95.99%` (`100%` Hit@5), Hufu 100 `91.92%` (`100%` Hit@5), Built-in `93.41%` (`94.51%` no-case); `p50 ~0.31–0.41 ms`.
  * **3-gram + `Tiger-Micro-4L` (`+3.83 MB`):** Chime **`98.42%`** (`994/1010`, `99.70%` Hit@5; `76.63%` `2code`), Wanxiang **`97.49%`** (`100%` Hit@5), Hufu 100 **`97.98%`** (`100%` Hit@5), Built-in **`96.70%`**; `p50 ~0.43–0.83 ms`.
  * **3-gram + `Tiger-Micro-6L` (`+7.94 MB`):** Chime **`98.51%`** (`995/1010`, `99.70%` Hit@5; **`80.40%`** `2code`), Wanxiang **`98.75%`** (`100%` Hit@5), Hufu 100 **`96.97%`** (`100%` Hit@5), Built-in **`97.80%`** (`98.90%` no-case); `p50 ~0.44–0.95 ms`.
  * **`TGRLM04` Trie 5-gram (`37.79 MB`) + `Tiger-Micro-6L` (`7.94 MB`):** Chime **`98.81%`** (`998/1010`, **`100.00%` Hit@5**), Chime `2code` **`90.79%`** (`917/1010`, **`97.82%` Hit@5**, `98.79%` char acc; `+19.50pp` over 3-gram baseline), Wanxiang **`98.25%`** (`99.75%` Hit@5), Hufu 100 **`95.96%`** (`100%` Hit@5), Built-in **`97.80%`** (`98.90%` no-case); `p50 ~0.55–0.74 ms` (`~2.37 ms` on `2code`).
  * **Legacy `387 MB` 5-gram + `Tiger-Micro-6L` (`7.94 MB`):** Chime **`99.70%`** (`1007/1010`, `100%` Hit@5, `99.96%` char acc), Chime `2code` **`95.64%`** (`966/1010`, `99.60%` Hit@5), Wanxiang **`98.75%`** (`100%` Hit@5), Hufu 100 **`97.98%`** (`100%` Hit@5); `p50 ~1.78–2.49 ms`.

### Do Not Tune Against the Bayes Error Floor

`sentence-bench` resets `Session::new` for every line. Isolated sentences inevitably contain context-free same-code ties where both readings are valid (e.g. `武先生` vs `万先生`, `开发账号` vs `开设账号`, `找出来` vs `挑出来`).

* **Never** hand-tune unigram or tier weights to force Top-1 on contextless proper-noun or near-synonym ties — doing so regresses the mirror case. *(Exception: explicit dictionary priority `你 > 您` on unlocked 2-key `jx` — `你` is explicit 2-code `jx` while `您` is `jxy`/`jxyh`.)*
* If the expected sentence is already at `#2` (**Hit@5 = 99%–100%**), letting the user disambiguate with `;` or a 3rd/4th code (or session `committed_history` across sentences) is the intended behavior.

### Colab GPU, TPU & High-RAM Runs

* Read [docs/COLAB.md](docs/COLAB.md) before starting any Colab workload: pick `G4 > A100 > H100 > L4` for GPU jobs (`T4` FP16-only last resort), `TPU v6e-1` with pure-JAX static shapes (`(B, T)` buckets, `128`/`256` MXU alignment, direct `.safetensors` loading) for XLA runs, and `CPU` + `High-RAM` (`50+ GB`) for CPU-bound KenLM/corpus builds.
* Guard against the `12.7 GB` `Standard` host-RAM OOM (`low_cpu_mem_usage=True`, explicit `dtype`) and `[B, T, V]` logit explosions (row-chunked `logsumexp`), and run the 64-sample pre-flight probe before long jobs.
* Process datasets in `~90–120s` checkpointed chunks with a resident model, and shut down/delete self-created runtimes immediately after downloading outputs.

## Core Engine Invariants

1. **Keep modeless ZH/EN mixing; keep `General` English/typo gates strict ([decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * Modeless ZH/EN mixing is a core differentiator over pure-ZH Tiger engines. Do not strip it out, and do not re-enable mid-sentence `EngTypo` in `AppProfile::General` (it causes the bulk of pure-ZH hijacks and English latency overhead for zero accuracy gain on clean mixed text).
   * Keep `min_en_auto_len = 3` and the 3/4-letter non-tech English guards active when `!has_fivegram` in `AppProfile::General`.
2. **Monotonic word cohesion (`W`) across dictionary sources ([lm.rs](crates/tiger-core/src/lm.rs)):**
   * Any secondary phrase table merged at load time (e.g. `tigress_ci`) must map onto the **same monotonic `W` curve** as `zh_lm.tsv`. Never assign higher `W` to low-weight tail phrases than to high-frequency `zh_lm.tsv` words — inverted `W` breaks both 3-gram segmentation and 5-gram OOV/backoff rescue (`step_ln_prob_with_order` keeps `W <= 0.60` when `matched_order >= 4` and restores monotonic `W` only on pruned backoffs).
3. **Strict dictionary subtier ordering ([dict.rs](crates/tiger-core/src/dict.rs), [decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * Within a code bucket, explicit short codes (`is_explicit_short && weight > 0`) must strictly outrank `Stem2` and derived 2/3-code prefixes. On unlocked 2-key `jx`, `你` (`jx`) strictly outranks derived 2-prefix `您` (`jxy`/`jxyh`), and Stage-2 neural reranking must never flip unlocked `jx:你 -> 您`.
   * When `!config.enable_1jian_stem2`, `SpanKind::Stem2` entries must carry a soft penalty rather than competing at parity.
   * Any `tier_delta` edit on derived prefixes must be verified on **both** 3-gram and 5-gram suites, as 5-gram log-prob scales are sensitive to tier offsets.
4. **Beam Markov state & freeze-horizon safety ([decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * `prune_nodes_into` must key 5-gram state diversity on all 4 `fg_hist` codepoints so 4-character bridges (`V + 了 + 一 + 个`) do not merge distinct prefixes prematurely.
   * Require prefix unanimity across **both** `untruncated_stage1_frozen` (computed over all `scored_finals` before Top-K truncation) and post-Stage-2 `collect_unanimous_frozen` when neural reranking is mounted, so mid-sentence `<eos>` reranking or Top-K truncation never prematurely freezes prefixes.
   * Never freeze `EngAuto`, `EngTypo`, or a hypothesis ending in `SpanKind::IncompleteTail`, so backward disambiguation can still repair ZH/EN and partial-code boundaries.

## Multi-Agent Changes

When splitting accuracy work across parallel agents, keep file ownership non-overlapping by stage:
* **LM / word cohesion / 5-gram / neural reranker:** `crates/tiger-core/src/lm.rs`, `crates/tiger-core/src/fivegram.rs`, `crates/tiger-core/src/neural.rs`
* **Dictionary tiers & session FSM:** `crates/tiger-core/src/dict.rs`, `crates/tiger-core/src/session.rs`
* **Lattice, EN/ZH gates, beam search & freeze window:** `crates/tiger-core/src/decoder.rs`
