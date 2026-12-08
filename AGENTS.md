# AGENTS.md (`tiger-mixed-ime`)

Pure safe Rust (`#![forbid(unsafe_code)]`) whole-sentence Tiger 2/3/4-code + modeless English mixed IME engine. See [docs/DESIGN.md](docs/DESIGN.md) for architecture and Scheme-A keybindings, [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for end-to-end decoding pipeline methodology and causal waterfall error attribution, [docs/TRAINING.md](docs/TRAINING.md) for 5-gram (`TGRLM05` / `TGRLM04` / `TCSKNM03`) and neural reranker (`TGRNN02` `Tiger-Qwen-BPE-8L-v3` / `10L` / `16L-768` `e4_l4` Exact-Z, `Tiger-Qwen3-0.6B-28L` / `16L`, `Tiger-Qwen-BPE-8L` / `12L-768`, and `TGRNN01` `Tiger-Micro-6L` / `4L`) training and verification runbooks, and [docs/COLAB.md](docs/COLAB.md) for Google Colab GPU/TPU machine selection, XLA static-shape rules, OOM prevention, and execution hygiene.

## Build and verification

```bash
# Run workspace unit and integration tests
cargo test --release

# Fast core library test loop
cargo test --release -p tiger-core --lib
```

Every crate in `crates/` (except platform FFI shells where needed) enforces `#![forbid(unsafe_code)]`. Keep `tiger-core` zero-platform-coupling.

## Benchmarking discipline

`Engine::load_from_dir` auto-mounts `data/tiger-fivegram-trie98m.bin` (falling back through `trie135m`, `trie48m`, `trie35m`, `trie25m`, and `sentence-fivegram-mobile.bin`, or `TIGER_FIVEGRAM_BIN` supporting `TGRLM05`, `TGRLM04`, and `TCSKNM03`) and `data/tiger-qwen-bpe-8l-v3.tgrnn` (falling back through `tiger-qwen-bpe-10l.tgrnn`, `tiger-qwen-bpe-8l.tgrnn`, `tiger-qwen3-16l-768.tgrnn`, `tiger-qwen3-0.6b-16l.tgrnn`, `tiger-qwen3-0.6b-28l.tgrnn`, and `tiger-micro-{6l,4l}.tgrnn`, or `TIGER_NEURAL_BIN` supporting `TGRNN02` and `TGRNN01`; runtime overrides `TIGER_NEURAL_ALPHA`, `TIGER_NEURAL_EOS_W`, `TIGER_NEURAL_GATE`, `TIGER_NEURAL_LAMBDA`, `TIGER_NEURAL_GAMMA`, `TIGER_NEURAL_BO_GATE`, `TIGER_NEURAL_BOS_SCALE`, `TIGER_NEURAL_EXACT_Z`) when present on disk, alongside `TGRDCT01` v4 quantized zero-copy `core.tigerdict` (`9.19 MiB`). Because 3-gram (`zh_lm.tsv`), 5-gram (`TGRLM05` / `TGRLM04` / `TCSKNM03`), and Stage-2 neural reranking (`TGRNN02` / `TGRNN01`) have different score scales and latency profiles, **every decoder, dictionary, or LM change must be benchmarked across 3-gram and 5-gram regimes** under the default `NOLEARN` baseline (pass `--no-neural` to isolate Stage-1 or `--neural <path>` to enable Stage-2):

```bash
# Fetch external corpora into gitignored benchmarks/external/
python3 tools/fetch_external_benchmarks.py

# 1. Force pure 3-gram Stage-1 (ignore 5-gram and neural binaries)
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --corpus benchmarks/external/chime_holdout.tsv

TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --corpus benchmarks/external/hufu_100.txt

# 2. 3-gram + Tiger-Qwen-BPE-8L-v3 Stage-2 reranker (21.21 MB TGRNN02 e4_l4 Exact-Z; or tiger-qwen-bpe-8l.tgrnn at 28.77 MB)
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen-bpe-8l-v3.tgrnn \
  --corpus benchmarks/external/chime_holdout.tsv

# 3. TGRLM05 Succinct 5-gram (26.48 MiB) + Tiger-Qwen-BPE-8L-v3 (20.23 MiB = 46.71 MiB combined; standard & 2code)
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie25m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen-bpe-8l-v3.tgrnn \
  --corpus benchmarks/external/chime_holdout.tsv

TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie25m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen-bpe-8l-v3.tgrnn --code-mode 2code \
  --corpus benchmarks/external/chime_holdout.tsv

# 4. High-capacity TGRLM05-Max (96.85 MiB) + Tiger-Qwen3-0.6B-28L (309.64 MB, Exact-Z)
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie98m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-0.6b-28l.tgrnn --code-mode 2code \
  --fast-seq --corpus benchmarks/external/chime_holdout.tsv

# 5. Latency, cold-start, and edit-trace micro-benchmark
cargo run --release --bin ime-bench
```

* Use `--record benchmarks/history.jsonl --tag <label>` to log comparable runs (`sentence-bench` supports `alt1|alt2` pipe alternatives in expected columns, plus `--pack <id>` e.g. `--pack developer`, `--dump-nbest`, `--respect-left-ctx`, `--fast-seq`, `--neural-alpha`, `--neural-eos-w`, `--neural-gate`, `--neural-lambda`, `--neural-gamma`, and `--neural-bo-gate`).
* Pass `--waterfall` (optionally with `--json`) on `sentence-bench` to decompose `1 - Top1` into the 11 mutually exclusive causal pipeline stages (`Encode_OOV` through `HomocodeSymmetryTie` / `ModelRankMiss`; see [docs/METHODOLOGY.md](docs/METHODOLOGY.md)). Never tune a downstream stage to mask an upstream miss or `HomocodeSymmetryTie`.
* Model artifacts (gitignored; pre-built binaries published at [`p0ny/tiger-mixed-ime`](https://huggingface.co/p0ny/tiger-mixed-ime) via `hf download p0ny/tiger-mixed-ime --local-dir data/`, or see [docs/TRAINING.md](docs/TRAINING.md) to reproduce from scratch):
  * `data/tiger-qwen-bpe-8l-v3.tgrnn` (`21.21 MB` / `20.23 MiB`, `TGRNN02` `e4_l4` `FLAG_EMB_INT4_G64` + `Exact-Z` `arch_flags=127`, `8L` `d=512` `8h/4kv` `head_dim=64` `d_ff=1536`, `vocab=16,384` CJK-first Qwen3 BPE + `4x4` pure-`i32` / `4x16` FMA3/NEON GEMM & cross-keystroke KV reuse; compact default), `data/tiger-qwen-bpe-10l.tgrnn` (`25.15 MB`, `10L` `d=512` `e4_l4` Exact-Z), and `data/tiger-qwen3-16l-768.tgrnn` (`76.99 MB`, `16L` `d=768` `12h/4kv` `e4_l4` Exact-Z).
  * `data/tiger-fivegram-trie98m.bin` (`96.85 MiB`, `TGRLM05-Max` succinct 32-node block-degree CSR + popcount `bow` + 6-bit Lloyd-Max recompression of `TGRLM04-Max`, `19,500` vocab, `13.40M` 4+5-grams), `data/tiger-fivegram-trie48m.bin` (`48.11 MiB`, `TGRLM05` Tiger homocode-margin pruned, `4.74M` 4+5-grams), and `data/tiger-fivegram-trie25m.bin` (`26.48 MiB`, `TGRLM05` compact default, `2.17M` 4+5-grams), plus backward-compatible `TGRLM04` `tiger-fivegram-trie135m.bin` (`137.99 MiB`) and `tiger-fivegram-trie35m.bin` (`37.79 MiB`).
  * `data/tiger-qwen3-0.6b-28l.tgrnn` (`309.64 MB`, intact-width `Qwen3-0.6B` `28L` `d=1024` `16Q/8KV` `explicit_head_dim=128` `d_ff=3072`, `vocab=32,768` CJK-first BPE, `"。"` BOS/EOS framing, `arch_flags=63` Exact-Z; accuracy-ceiling Stage-2 SLM), `data/tiger-qwen3-0.6b-16l.tgrnn` (`191.57 MB`, BI-selected `16L` intact-width `d=1024`), `data/tiger-qwen-bpe-8l.tgrnn` (`28.77 MB`, `e8_l4` SNLM), and `data/tiger-qwen-bpe-12l.tgrnn` (`77.43 MB`, `12L` `d=768`).
  * Compact `TGRNN01` / `TCSKNM03` v2 alternatives: `data/tiger-micro-6l.tgrnn` (`7.94 MB`, `6L` `d=256` `int8`), `data/tiger-micro-4l.tgrnn` (`3.83 MB`, `4L` `d=160` `int8`), and `data/tiger-fivegram-prune25m.bin` (`26.53 MB`, `TCSKNM03` v2 `qbytes=1`).
  * `data/sentence-fivegram-mobile.bin` (`~387 MB`, `TCSKNM03` v1) from `viui798/viui-tiger-sentense` release `v0.3.28` (nested directory prefix inside release zip).
* Current `NOLEARN` reference baselines (full matrix in [docs/TRAINING.md](docs/TRAINING.md)):
  * **Built-in 3-gram (`core.tigerdict` v4 `9.19 MiB`):** Chime `96.53%` (`99.60%` Hit@5; `71.29%` `2code`), Wanxiang `95.99%` (`100%` Hit@5), Hufu 100 `91.92%` (`100%` Hit@5), Built-in `93.41%` (`94.51%` no-case).
  * **3-gram + `Tiger-Qwen-BPE-8L-v3` (`+20.23 MiB`, `e4_l4` Exact-Z):** Chime `98.91%` (`99.41%` Hit@5; `99.01%` with `10L`/`16L-768`), Chime `2code` `84.06%`, Wanxiang `99.25%` (`100%` Hit@5), Hufu 100 `95.96%` (`97.98%` with `10L`), Built-in **`98.90%`** (`100%` Hit@5); **3-gram + `Tiger-Qwen-BPE-8L` (`+27.44 MiB` SNLM):** Chime `98.81%`, Chime `2code` `85.74%`, Wanxiang `99.50%`; **3-gram + `Tiger-Qwen3-0.6B-28L`:** Chime `99.11%` (`88.12%` `2code`), Hufu 100 `98.99%`, Built-in `98.90%`.
  * **`TGRLM05 trie25m` (`26.48 MiB`) + `Tiger-Qwen-BPE-8L-v3` (`20.23 MiB`, `46.71 MiB` compact default):** Chime **`99.21%`** (`100.00%` Hit@5), Chime `2code` **`92.48%`** (`98.51%` Hit@5), Wanxiang `98.25%`, Hufu 100 `96.97%` (`97.98%` with `10L`), Built-in **`98.90%`** (`100.00%` with `10L`/`16L-768`); sync `key_p50 ~0.18 ms`, `AsyncEngineHost` interactive `fast_p99 = 0.15 ms`.
  * **`TGRLM05 trie48m` (`48.11 MiB`) + `8L-v3` / `10L` / `16L-768` (`68.3–121.5 MiB`):** Chime **`99.41%`** (`8L-v3` & `16L-768`, `100.00%` Hit@5), Chime `2code` **`93.56%`** (`10L`, `98.91%` Hit@5) / **`93.66%`** (`16L-768`), Wanxiang `98.50–98.75%`, Hufu 100 `96.97–97.98%`, Built-in `98.90–100.00%`.
  * **`TGRLM04-Max` (`137.99 MB`) + `Tiger-Qwen-BPE-8L` (`28.77 MB`, `166.76 MB` synchronous default):** Chime **`99.41%`** (`100.00%` Hit@5), Chime `2code` **`94.46%`** (`98.71%` Hit@5), Wanxiang `97.74%` (`100%` Hit@5), Hufu 100 **`97.98%`** (`100%` Hit@5), Built-in `97.80%` (`98.90%` no-case); sync `key_p50 ~0.73 ms`, `p95 ~19.4 ms`, `p99 ~30.0 ms` (`Fast Key p50 ~0.37 ms`, `p99 ~1.02 ms` via `AsyncEngineHost`).
  * **`TGRLM04` (`37.79 MB`) + `Tiger-Qwen3-0.6B-28L` (`309.64 MB`):** Chime **`99.70%`** (`1007/1010`, `100.00%` Hit@5, `99.96%` char acc, `+12/-0`), Chime `2code` **`96.34%`** (`973/1010`, `+107/-2`).
  * **`TGRLM04-Max` (`137.99 MB`) + `Tiger-Qwen3-0.6B-16L` (`191.57 MB`):** Chime **`99.41%`** (`1004/1010`, `100.00%` Hit@5), Chime `2code` **`95.45%`** (`98.71%` Hit@5; **`96.04%`** with `--respect-left-ctx`), Wanxiang `98.25%` (`90.73%` `2code`), Hufu 100 **`98.99%`** (`98/99`, `100%` Hit@5), Built-in `97.80%`.
  * **`TGRLM04-Max` (`137.99 MB`) + `Tiger-Qwen3-0.6B-28L` (`309.64 MB`, ceiling):** Chime **`99.50%`** (`1005/1010`, `100.00%` Hit@5, `99.96%` char acc), Chime `2code` **`97.13%`** (`98.61%` Hit@5, `99.58%` char acc; **`97.62%` (`+86/-0`)** with `--respect-left-ctx`), Wanxiang **`98.50%`** (`100%` Hit@5; **`92.73%`** `2code`), Hufu 100 **`97.98%`** (`100%` Hit@5), Built-in `97.80%` (`98.90%` no-case).

### Do not tune against the Bayes error floor

`sentence-bench` resets `Session::new` for every line. Isolated sentences inevitably contain context-free same-code ties where both readings are valid (for example `武先生` vs `万先生`, `开发账号` vs `开设账号`, `找出来` vs `挑出来`).

* Never hand-tune unigram or tier weights to force Top-1 on contextless proper-noun or near-synonym ties, because doing so regresses the mirror case. *(Exception: explicit dictionary priority `你 > 您` on unlocked 2-key `jx`, where `你` is explicit 2-code `jx` and `您` is `jxy`/`jxyh`.)*
* When the expected sentence is already at `#2` (`Hit@5 = 99%-100%`), letting the user disambiguate with `;`, a 3rd/4th code, or cross-sentence `committed_history` is the intended behavior.

### Colab GPU, TPU, and High-RAM runs

* Read [docs/COLAB.md](docs/COLAB.md) before starting any Colab workload: pick `G4 > A100 > H100 > L4` for GPU jobs (`T4` FP16-only last resort), `TPU v6e-1` with pure-JAX static shapes (`(B, T)` buckets, `128`/`256` MXU alignment, direct `.safetensors` loading) for XLA runs, and `CPU` + `High-RAM` (`50+ GB`) for CPU-bound KenLM/corpus builds.
* Guard against the `12.7 GB` `Standard` host-RAM OOM (`low_cpu_mem_usage=True`, explicit `dtype`) and `[B, T, V]` logit explosions (row-chunked `logsumexp`), and run the 64-sample pre-flight probe before long jobs.
* Process datasets in `~90-120s` checkpointed chunks with a resident model, and shut down/delete self-created runtimes immediately after downloading outputs.

## Core engine invariants

1. **Keep modeless ZH/EN mixing and strict English gates ([decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * Do not strip out modeless ZH/EN mixing, and do not re-introduce mid-sentence English typo correction (it causes pure-ZH hijacks and English latency overhead for zero accuracy gain on clean mixed text).
   * Keep `min_en_auto_len = 3` and the 3/4-letter non-tech English guards active when `!has_fivegram`.
   * Under `TGRNN01` (`!nn.is_bpe()`), keep `en_auto_signature` locked; under `TGRNN02` (`nn.is_bpe()`), keep `en_auto_signature` unlocked so BPE subword models can disambiguate mixed ZH/EN spans, with per-BPE-token `len_units` (`nn.count_candidate_tokens`) and `3.6..=5.5` / `10.5`-nat Stage-1 rerank envelopes (`std`/`2code`).
2. **Monotonic word cohesion (`W`), pair indexing, and `2code` compound index ([lm.rs](crates/tiger-core/src/lm.rs)):**
   * Any secondary phrase table merged at load time (such as `tigress_ci`) and opt-in domain packs (`data/packs/developer/`) must map onto the same monotonic `W` curve as `zh_lm.tsv`. Never assign higher `W` to low-weight tail phrases than to high-frequency `zh_lm.tsv` words (`step_ln_prob_with_order` caps `W <= 0.60` when `matched_order >= 4` and restores monotonic `W` only on pruned backoffs).
   * Keep 3/4-char internal pair cohesion indexing (`(key[1], key[2])` and `(key[2], key[3])` at `0.70 * w >= 0.85`) aligned with `pair_cohesion` lookahead, and keep `ZhLm::build_compound2_index(&dict)` indexing 2-char CJK words (`W >= 1.05`, at least one character with active 2-code `dict_rank >= 3`, top `6` per 4-byte `[u8; 4]` key sorted by `w + 0.25 * (u(c1) + u(c2))`).
3. **Strict dictionary subtier ordering ([dict.rs](crates/tiger-core/src/dict.rs), [decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * Within a code bucket, explicit short codes (`is_explicit_short && weight > 0`) must strictly outrank `Stem2` and derived 2/3-code prefixes (including `-0.55` on `cruise_only_prefix` in `2code` and `-2.20` on derived `Primary2` at standalone `total_keys == 2`). On unlocked 2-key `jx`, `你` (`jx`) strictly outranks derived 2-prefix `您` (`jxy`/`jxyh`, `-9.00` `nin_demotion` under 5-gram), and Stage-2 neural reranking must never flip unlocked `jx:你 -> 您`.
   * Outside the internal `2code` beam pass (`!env.two_code_pass`), `SpanKind::Stem2` entries must carry a soft penalty rather than competing at parity.
   * Any `tier_delta` edit on derived prefixes must be verified on both 3-gram and 5-gram suites, because 5-gram log-prob scales are sensitive to tier offsets.
4. **Beam Markov state, `ZhCompound2` bridges, `Cache-LM`, and freeze-horizon safety ([decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * `prune_nodes_into` must key 5-gram state diversity on all 4 `fg_hist` codepoints so 4-character bridges (`V + 了 + 一 + 个`) do not merge distinct prefixes prematurely, and keep the smooth `2code` beam funnel (`pos <= 10`: `(beam_width * 2).min(192)` + `+2` `max_per_state`; `pos <= 16`: `(beam_width * 3 / 2).min(144)`).
   * Emit `EdgePayload::ZhCompound2` strictly in the internal `2code` beam pass (`env.two_code_pass && slen == 4 && lock_at_end.is_none()`). Step both characters sequentially through the shared `eval_zh_step` helper (`< 1e-12` score parity with two 2-key `EdgePayload::Zh` edges, honoring `cruise_only_prefix` and `nin_demotion`), apply `hash_span_step` twice for `seen_hashes` deduplication, and expand transparently into two 2-key spans in `materialize_spans`, `untruncated_stage1_frozen`, and `matches_frozen`.
   * Keep the rolling `96`-char `committed_history` `Cache-LM` bonus (`+1.05` nats per distinct non-function CJK bigram, capped at `2.00`) isolated inside `BeamHyp.user_score` so it never distorts `s1_model_gap`.
   * Require prefix unanimity across both `untruncated_stage1_frozen` (computed over all `scored_finals` before Top-K truncation) and post-Stage-2 `collect_unanimous_frozen` when neural reranking is mounted, and never freeze `EngAuto` or a hypothesis ending in `SpanKind::IncompleteTail`.
5. **Preemptible two-phase async Stage-2 runtime ([pool.rs](crates/tiger-core/src/pool.rs), [session.rs](crates/tiger-core/src/session.rs)):**
   * Keep all `AsyncEngineHost` metadata locks (`sessions`, `live_context`, `refined_ready`, `queue`) leaf-only and non-nested, and bump the per-session lock-free `Arc<AtomicU64>` generation (`NeuralCancelToken`) before locking `Session`.
   * Keep the background refinement queue bounded to one latest-wins worker (`Condvar` + `HashMap<u64, u64>`), expose `revision: u64` and `neural_pending: bool` on `SessionSnapshot`, and always run full Stage-2 synchronously on commit actions (`Space`, candidate selection, punctuation commit) inside `process_key_fast`.
6. **Extra dictionary packs (`data/packs/`) and P0/P1 habit-learning invariants ([packs.rs](crates/tiger-core/src/packs.rs), [store.rs](crates/tiger-store/src/store.rs), [session.rs](crates/tiger-core/src/session.rs)):**
   * Extra domain dictionaries live under `data/packs/<id>/` (e.g. `data/packs/developer/` with `manifest.json`, `en.tsv`, `zh_phrases.tsv`) and are opt-in via `DecodeConfig.enabled_packs` (`Engine::list_packs` / `set_enabled_packs`, `POST /api/packs/toggle`, `tiger-cli packs`, `--pack developer` in `sentence-bench`) so the general core stays clean by default.
   * Habit learning decays on logical committed-sentence `commit_tick` EMA (`habit_half_life_ticks`, default `10_000`) rather than wall-clock days, enforces zero passive reinforcement (only explicit disambiguation, `;` locks, or non-Top1 picks reinforce), guards single-char muscle memory (`dict_rank == 1` core chars cannot be hijacked by runaway habit boosts), and invalidates `PrefixReuse` caches whenever `store_revision` advances (including after `forget_user_habit` or sync import).

## Multi-agent changes

When splitting accuracy work across parallel agents, keep file ownership non-overlapping by stage:
* **LM / word cohesion / 5-gram / neural reranker:** `crates/tiger-core/src/lm.rs`, `crates/tiger-core/src/fivegram.rs`, `crates/tiger-core/src/neural.rs`
* **Dictionary tiers, session FSM, and async host:** `crates/tiger-core/src/dict.rs`, `crates/tiger-core/src/session.rs`, `crates/tiger-core/src/pool.rs`
* **Lattice, EN/ZH gates, beam search, and freeze window:** `crates/tiger-core/src/decoder.rs`
