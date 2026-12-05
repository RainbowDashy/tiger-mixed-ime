# AGENTS.md (`tiger-mixed-ime`)

Pure safe Rust (`#![forbid(unsafe_code)]`) whole-sentence Tiger 2/3/4-code + modeless English mixed IME engine. See [docs/DESIGN.md](docs/DESIGN.md) for architecture and Scheme-A keybindings, [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for end-to-end decoding pipeline methodology and causal waterfall error attribution, [docs/TRAINING.md](docs/TRAINING.md) for 5-gram (`TGRLM04` / `TCSKNM03`) and neural reranker (`TGRNN02` `Tiger-Qwen-BPE-8L` / `12L-768` and `TGRNN01` `Tiger-Micro-6L` / `4L`) training and verification runbooks, and [docs/COLAB.md](docs/COLAB.md) for Google Colab GPU/TPU machine selection, XLA static-shape rules, OOM prevention, and execution hygiene.

## Build and verification

```bash
# Run workspace unit and integration tests
cargo test --release

# Fast core library test loop
cargo test --release -p tiger-core --lib
```

Every crate in `crates/` (except platform FFI shells where needed) enforces `#![forbid(unsafe_code)]`. Keep `tiger-core` zero-platform-coupling.

## Benchmarking discipline

`Engine::load_from_dir` auto-mounts `data/sentence-fivegram-mobile.bin` (or `TIGER_FIVEGRAM_BIN` supporting `TGRLM04` and `TCSKNM03`) and `data/tiger-qwen-bpe-8l.tgrnn` (falling back to `data/tiger-micro-4l.tgrnn`, or `TIGER_NEURAL_BIN` supporting `TGRNN02` and `TGRNN01`; runtime overrides `TIGER_NEURAL_ALPHA`, `TIGER_NEURAL_EOS_W`, `TIGER_NEURAL_GATE`, `TIGER_NEURAL_LAMBDA`, `TIGER_NEURAL_GAMMA`, `TIGER_NEURAL_BO_GATE`, `TIGER_NEURAL_BOS_SCALE`, `TIGER_NEURAL_EXACT_Z`) when present on disk. Because 3-gram (`zh_lm.tsv`), 5-gram (`TGRLM04` / `TCSKNM03`), and Stage-2 neural reranking (`TGRNN02` / `TGRNN01`) have different score scales and latency profiles, **every decoder, dictionary, or LM change must be benchmarked across 3-gram and 5-gram regimes** under `--app-profile general` (`NOLEARN` baseline; pass `--no-neural` to isolate Stage-1 or `--neural <path>` to enable Stage-2):

```bash
# Fetch external corpora into gitignored benchmarks/external/
python3 tools/fetch_external_benchmarks.py

# 1. Force pure 3-gram Stage-1 (ignore 5-gram and neural binaries)
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --app-profile general --corpus benchmarks/external/chime_holdout.tsv

TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --app-profile general --corpus benchmarks/external/hufu_100.txt

# 2. 3-gram + Tiger-Qwen-BPE-8L Stage-2 reranker (28.77 MB TGRNN02; or data/tiger-micro-6l.tgrnn at 7.94 MB)
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen-bpe-8l.tgrnn --app-profile general \
  --corpus benchmarks/external/chime_holdout.tsv

# 3. TGRLM04 Trie 5-gram (37.79 MB) + Tiger-Qwen-BPE-8L (28.77 MB = 66.56 MB combined; standard & 2code)
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen-bpe-8l.tgrnn --app-profile general \
  --corpus benchmarks/external/chime_holdout.tsv

TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen-bpe-8l.tgrnn --app-profile general --code-mode 2code \
  --corpus benchmarks/external/chime_holdout.tsv

# 4. Latency, cold-start, and edit-trace micro-benchmark
cargo run --release --bin ime-bench
```

* Use `--record benchmarks/history.jsonl --tag <label>` to log comparable runs (`sentence-bench` supports `alt1|alt2` pipe alternatives in expected columns, plus `--dump-nbest`, `--neural-alpha`, `--neural-eos-w`, `--neural-gate`, `--neural-lambda`, `--neural-gamma`, and `--neural-bo-gate`).
* Pass `--waterfall` (optionally with `--json`) on `sentence-bench` to decompose `1 - Top1` into the 11 mutually exclusive causal pipeline stages (`Encode_OOV` through `HomocodeSymmetryTie` / `ModelRankMiss`; see [docs/METHODOLOGY.md](docs/METHODOLOGY.md)). Never tune a downstream stage to mask an upstream miss or `HomocodeSymmetryTie`.
* Model artifacts (gitignored; pre-built binaries published at [`p0ny/tiger-mixed-ime`](https://huggingface.co/p0ny/tiger-mixed-ime) via `hf download p0ny/tiger-mixed-ime --local-dir data/`, or see [docs/TRAINING.md](docs/TRAINING.md) to reproduce from scratch):
  * `data/tiger-qwen-bpe-8l.tgrnn` (`28.77 MB`, `TGRNN02` `e8_l4`, `8L` `d=512` `8h/4kv` `head_dim=64` `d_ff=1536`, `vocab=24,576` Qwen3 byte-level BPE + `QK-Norm` + prefix-tree `15-bit i16 -> i32` SIMD GEMM, multi-domain QAT over `58,328` `Top-16` lattices + `100k` confusion pairs, `SHA-256: 77b17cf0c60735664d5b315bb368b32b067c533294f3eb40d3b7a7d559b35f9c`; default Pareto Stage-2 reranker) and `data/tiger-fivegram-trie35m.bin` (`37.79 MB`, `TGRLM04` Reverse-History Context Trie, `16,500` vocab, `2.25M` 4+5-grams, `2.5×` faster `p50` lookup than `TCSKNM03` v2).
  * `data/tiger-qwen-bpe-12l.tgrnn` (`77.43 MB`, `TGRNN02` `e8_l4`, `12L` `d=768` `12h/4kv` `d_ff=2304`, `vocab=32,768`, `~112M` params; high-capacity reference: `84.95%` on `3g` Chime `2code`, `99.00%` on `3g` Wanxiang, `91.98%` on `5g` Chime `2code`).
  * Compact `TGRNN01` / `TCSKNM03` v2 alternatives: `data/tiger-micro-6l.tgrnn` (`7.94 MB`, `6L` `d=256` `int8`), `data/tiger-micro-4l.tgrnn` (`3.83 MB`, `4L` `d=160` `int8`), and `data/tiger-fivegram-prune25m.bin` (`26.53 MB`, `TCSKNM03` v2 `qbytes=1`).
  * `data/sentence-fivegram-mobile.bin` (`~387 MB`, `TCSKNM03` v1) from `viui798/viui-tiger-sentense` release `v0.3.28` (nested directory prefix inside release zip).
* Current `AppProfile::General` (`NOLEARN`) reference baselines (uncontended single-core synchronous `key_p50`; full matrix in [docs/TRAINING.md](docs/TRAINING.md)):
  * **Built-in 3-gram (`11 MB`):** Chime `96.53%` (`975/1010`, `99.60%` Hit@5; `71.29%` `2code`, `89.01%` Hit@5), Wanxiang `95.99%` (`383/399`, `100%` Hit@5), Hufu 100 `91.92%` (`91/99`, `100%` Hit@5), Built-in `93.41%` (`85/91`, `94.51%` no-case); `p50 ~0.12-0.16 ms` (`0.92 ms` `2code`).
  * **Pure `TGRLM04` 5-gram (`37.79 MB`, `--no-neural`):** Chime `98.51%` (`995/1010`, `100%` Hit@5), Chime `2code` **`86.24%`** (`871/1010`, `97.13%` Hit@5, `98.16%` char acc), Wanxiang `95.74%` (`382/399`), Hufu 100 `93.94%` (`93/99`), Built-in `95.60%` (`87/91`, `96.70%` no-case); `p50 ~0.17-0.20 ms` (`1.67 ms` `2code`).
  * **3-gram + `Tiger-Qwen-BPE-8L` (`+28.77 MB`):** Chime **`98.81%`** (`998/1010`, `99.70%` Hit@5, `99.86%` char acc, `+25/-1`), Chime `2code` **`85.74%`** (`866/1010`, `90.30%` Hit@5, `97.85%` char acc, `+148/-3`, `+5.34pp` over `3g + 6L`), Wanxiang **`99.50%`** (`397/399`, `100%` Hit@5, `99.92%` char acc, `+14/-0`), Hufu 100 `96.97%` (`96/99`, `100%` Hit@5, `99.78%` char acc, `+6/-1`), Built-in `97.80%` (`89/91`, `98.90%` no-case, `+4/-0`); `p50 ~0.33-0.58 ms` (`10.23 ms` `2code` sync; `< 2.9 ms` `AsyncEngineHost`).
  * **`TGRLM04` (`37.79 MB`) + `Tiger-Qwen-BPE-8L` (`28.77 MB`, `66.56 MB` combined, default):** Chime **`99.21%`** (`1002/1010`, `100.00%` Hit@5, `99.91%` char acc, `+7/-0`, `ModelRankMiss=8`), Chime `2code` **`92.87%`** (`938/1010`, `97.92%` Hit@5, `99.05%` char acc, `+75/-8`, `+21.58pp` over 3-gram, `+2.08pp` over `TGRLM04 + 6L`), Wanxiang **`98.50%`** (`393/399`, `99.75%` Hit@5, `99.88%` char acc, `+11/-0`), Hufu 100 **`97.98%`** (`97/99`, `100.00%` Hit@5, `99.89%` char acc, `+4/-0`), Built-in `97.80%` (`89/91`, `98.90%` no-case, `99.89%` char acc, `+2/-0`); sync `p50 ~0.23-0.31 ms` (`1.96 ms` `2code`), `AsyncEngineHost` interactive `p99 = 0.39 ms` (`std`, `94×` lower than sync `36.90 ms`) / `2.91 ms` (`2code`, `31×` lower than sync `90.31 ms`, `13/13` = `100.00%` `Space`-commit parity), cold start `~223-230 ms`, RSS `~162-181 MB`.
  * **`TGRLM04` (`37.79 MB`) + `Tiger-Micro-6L` (`7.94 MB`, compact `45.73 MB` combined):** Chime `98.81%` (`998/1010`, `100.00%` Hit@5), Chime `2code` `90.79%` (`917/1010`, `97.82%` Hit@5), Wanxiang `98.25%`, Hufu 100 `95.96%`, Built-in `97.80%`; `p50 ~0.55-0.74 ms` (`2.37-3.08 ms` `2code`).
  * **Legacy `387 MB` 5-gram + `Tiger-Micro-6L` (`7.94 MB`):** Chime `99.70%` (`1007/1010`, `100%` Hit@5, `99.96%` char acc), Chime `2code` `95.64%` (`966/1010`, `99.60%` Hit@5), Wanxiang `98.75%`, Hufu 100 `97.98%`; `p50 ~1.78-2.49 ms`.

### Do not tune against the Bayes error floor

`sentence-bench` resets `Session::new` for every line. Isolated sentences inevitably contain context-free same-code ties where both readings are valid (for example `武先生` vs `万先生`, `开发账号` vs `开设账号`, `找出来` vs `挑出来`).

* Never hand-tune unigram or tier weights to force Top-1 on contextless proper-noun or near-synonym ties, because doing so regresses the mirror case. *(Exception: explicit dictionary priority `你 > 您` on unlocked 2-key `jx`, where `你` is explicit 2-code `jx` and `您` is `jxy`/`jxyh`.)*
* When the expected sentence is already at `#2` (`Hit@5 = 99%-100%`), letting the user disambiguate with `;`, a 3rd/4th code, or cross-sentence `committed_history` is the intended behavior.

### Colab GPU, TPU, and High-RAM runs

* Read [docs/COLAB.md](docs/COLAB.md) before starting any Colab workload: pick `G4 > A100 > H100 > L4` for GPU jobs (`T4` FP16-only last resort), `TPU v6e-1` with pure-JAX static shapes (`(B, T)` buckets, `128`/`256` MXU alignment, direct `.safetensors` loading) for XLA runs, and `CPU` + `High-RAM` (`50+ GB`) for CPU-bound KenLM/corpus builds.
* Guard against the `12.7 GB` `Standard` host-RAM OOM (`low_cpu_mem_usage=True`, explicit `dtype`) and `[B, T, V]` logit explosions (row-chunked `logsumexp`), and run the 64-sample pre-flight probe before long jobs.
* Process datasets in `~90-120s` checkpointed chunks with a resident model, and shut down/delete self-created runtimes immediately after downloading outputs.

## Core engine invariants

1. **Keep modeless ZH/EN mixing and strict `General` English/typo gates ([decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * Do not strip out modeless ZH/EN mixing, and do not re-enable mid-sentence `EngTypo` in `AppProfile::General` (it causes pure-ZH hijacks and English latency overhead for zero accuracy gain on clean mixed text).
   * Keep `min_en_auto_len = 3` and the 3/4-letter non-tech English guards active when `!has_fivegram` in `AppProfile::General`.
   * Under `TGRNN01` (`!nn.is_bpe()`), keep `en_auto_signature` locked; under `TGRNN02` (`nn.is_bpe()`), keep `en_auto_signature` unlocked so BPE subword models can disambiguate mixed ZH/EN spans, with per-BPE-token `len_units` (`nn.count_candidate_tokens`) and `5.5`/`7.5`-nat Stage-1 rerank envelopes (`std`/`2code`).
2. **Monotonic word cohesion (`W`), pair indexing, and `2code` compound index ([lm.rs](crates/tiger-core/src/lm.rs)):**
   * Any secondary phrase table merged at load time (such as `tigress_ci`) and `CURATED_TECH_COMPOUNDS` must map onto the same monotonic `W` curve as `zh_lm.tsv`. Never assign higher `W` to low-weight tail phrases than to high-frequency `zh_lm.tsv` words (`step_ln_prob_with_order` caps `W <= 0.60` when `matched_order >= 4` and restores monotonic `W` only on pruned backoffs).
   * Keep 3/4-char internal pair cohesion indexing (`(key[1], key[2])` and `(key[2], key[3])` at `0.70 * w >= 0.85`) aligned with `pair_cohesion` lookahead, and keep `ZhLm::build_compound2_index(&dict)` indexing 2-char CJK words (`W >= 1.05`, at least one character with active 2-code `dict_rank >= 3`, top `6` per 4-byte `[u8; 4]` key sorted by `w + 0.25 * (u(c1) + u(c2))`).
3. **Strict dictionary subtier ordering ([dict.rs](crates/tiger-core/src/dict.rs), [decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * Within a code bucket, explicit short codes (`is_explicit_short && weight > 0`) must strictly outrank `Stem2` and derived 2/3-code prefixes. On unlocked 2-key `jx`, `你` (`jx`) strictly outranks derived 2-prefix `您` (`jxy`/`jxyh`, `-3.60` `nin_demotion` under 5-gram), and Stage-2 neural reranking must never flip unlocked `jx:你 -> 您`.
   * When `!config.enable_1jian_stem2`, `SpanKind::Stem2` entries must carry a soft penalty rather than competing at parity.
   * Any `tier_delta` edit on derived prefixes must be verified on both 3-gram and 5-gram suites, because 5-gram log-prob scales are sensitive to tier offsets.
4. **Beam Markov state, `ZhCompound2` bridges, `Cache-LM`, and freeze-horizon safety ([decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * `prune_nodes_into` must key 5-gram state diversity on all 4 `fg_hist` codepoints so 4-character bridges (`V + 了 + 一 + 个`) do not merge distinct prefixes prematurely, and keep the early-sentence `2code` beam funnel (`pos <= 8`: `(beam_width * 2).min(192)` and `+2` `max_per_state`).
   * Emit `EdgePayload::ZhCompound2` strictly when `config.enable_1jian_stem2 && slen == 4 && lock_at_end.is_none()`. Step both characters sequentially through the shared `eval_zh_step` helper (`< 1e-12` score parity with two 2-key `EdgePayload::Zh` edges), apply `hash_span_step` twice for `seen_hashes` deduplication, and expand transparently into two 2-key spans in `materialize_spans`, `untruncated_stage1_frozen`, and `matches_frozen`.
   * Keep the rolling `96`-char `committed_history` `Cache-LM` bonus (`+1.05` nats per distinct non-function CJK bigram, capped at `2.00`) isolated inside `BeamHyp.user_score` so it never distorts `s1_model_gap`.
   * Require prefix unanimity across both `untruncated_stage1_frozen` (computed over all `scored_finals` before Top-K truncation) and post-Stage-2 `collect_unanimous_frozen` when neural reranking is mounted, and never freeze `EngAuto`, `EngTypo`, or a hypothesis ending in `SpanKind::IncompleteTail`.
5. **Preemptible two-phase async Stage-2 runtime ([pool.rs](crates/tiger-core/src/pool.rs), [session.rs](crates/tiger-core/src/session.rs)):**
   * Keep all `AsyncEngineHost` metadata locks (`sessions`, `live_context`, `refined_ready`, `queue`) leaf-only and non-nested, and bump the per-session lock-free `Arc<AtomicU64>` generation (`NeuralCancelToken`) before locking `Session`.
   * Keep the background refinement queue bounded to one latest-wins worker (`Condvar` + `HashMap<u64, u64>`), expose `revision: u64` and `neural_pending: bool` on `SessionSnapshot`, and always run full Stage-2 synchronously on commit actions (`Space`, candidate selection, punctuation commit) inside `process_key_fast`.

## Multi-agent changes

When splitting accuracy work across parallel agents, keep file ownership non-overlapping by stage:
* **LM / word cohesion / 5-gram / neural reranker:** `crates/tiger-core/src/lm.rs`, `crates/tiger-core/src/fivegram.rs`, `crates/tiger-core/src/neural.rs`
* **Dictionary tiers, session FSM, and async host:** `crates/tiger-core/src/dict.rs`, `crates/tiger-core/src/session.rs`, `crates/tiger-core/src/pool.rs`
* **Lattice, EN/ZH gates, beam search, and freeze window:** `crates/tiger-core/src/decoder.rs`
