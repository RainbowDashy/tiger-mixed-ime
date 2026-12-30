# AGENTS.md (`tiger-mixed-ime`)

Pure safe Rust (`#![forbid(unsafe_code)]`) whole-sentence Tiger 2/3/4-code & Mohu ZRM (`InputScheme::{Tiger, MohuZrm}`) + modeless English mixed IME engine. See [docs/DESIGN.md](docs/DESIGN.md) for architecture, dual-scheme rules, and Scheme-A keybindings, [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for end-to-end decoding pipeline methodology and causal waterfall error attribution, [docs/TRAINING.md](docs/TRAINING.md) for 5-gram (`TGRLM06`) and neural reranker (`TGRNN03` `Tiger-Qwen3-TGRNN03-10L` / `12L` / `20L-1024`) training and verification runbooks (legacy pre-`TGRLM06`/`TGRNN03` formats and offline Colab scripts archived in tag `archive/pre-cleanup-817b426`), [docs/LEARNING.md](docs/LEARNING.md) for dual-scheme user learning architecture, `SchemeLearningAdapter` / `LearningWriteGate`, and stateful learning evaluation methodology, [docs/AMEND.md](docs/AMEND.md) for the 2-state Slot Magnifier (`Normal ↔ SlotFocus`) Smart Amend FSM, candidate diff highlighting, `SpanAuxConstraint` lattice anchoring, isolated `SlotDraft` raw editing, and exact resegmentation, [docs/SHELL_DESKTOP.md](docs/SHELL_DESKTOP.md) for macOS / Windows / Linux desktop native shell architecture, key routing, structured preedit, two-phase render-ack, and `Pin/Hide` candidate context menus, [docs/SHELL_ANDROID.md](docs/SHELL_ANDROID.md) for the Android UniFFI/Kotlin native shell, mobile Smart Amend UX, diff highlighting, race-free Stage-2 ack, and `Pin/Hide` candidate long-press menus, [docs/COLAB.md](docs/COLAB.md) for Google Colab GPU/TPU machine selection, XLA static-shape rules, OOM prevention, and execution hygiene, and [docs/CLEANUP_PLAN.md](docs/CLEANUP_PLAN.md) for the Wave C1–C6 slimming plan and archive index.

## Build and verification

```bash
# Run workspace unit and integration tests
cargo test --release

# Fast core library test loop
cargo test --release -p tiger-core --lib
```

Every crate in `crates/` (except platform FFI shells where needed) enforces `#![forbid(unsafe_code)]`. Keep `tiger-core` zero-platform-coupling.

## Benchmarking discipline

`Engine::load_from_dir` auto-mounts `data/tiger-fivegram-tgrlm06-max.bin` (falling back through `tiger-fivegram-tgrlm06-25m.bin` and `tiger-fivegram-tgrlm06-21m.bin`, or `TIGER_FIVEGRAM_BIN` supporting `TGRLM06`) and `data/tiger-qwen3-tgrnn03-10l.tgrnn` (falling back through `tiger-qwen3-tgrnn03-12l.tgrnn` and `tiger-qwen3-tgrnn03-20l.tgrnn`, or `TIGER_NEURAL_BIN` supporting `TGRNN03`; runtime overrides `TIGER_NEURAL_ALPHA`, `TIGER_NEURAL_EOS_W`, `TIGER_NEURAL_GATE`, `TIGER_NEURAL_LAMBDA`, `TIGER_NEURAL_GAMMA`, `TIGER_NEURAL_BO_GATE`, `TIGER_NEURAL_BOS_SCALE`, `TIGER_NEURAL_THREADS`) when present on disk, alongside `TGRDCT01` v5 quantized zero-copy `core.tigerdict` (`9.27 MiB`, including embedded `TGRCMP01` zero-copy roots, pinyin reverse-lookup, and quick-symbol tables) and lazy-mounted `data/mohu_zrm.dict.yaml` for `InputScheme::MohuZrm`. Because 3-gram (`zh_lm.tsv`), 5-gram (`TGRLM06`), and Stage-2 neural reranking (`TGRNN03`) have different score scales and latency profiles, **every decoder, dictionary, or LM change must be benchmarked across 3-gram and 5-gram regimes** under the default `NOLEARN` baseline (`sentence-bench` disables both `enable_user_learning` and `enable_fast_phrases`; pass `--no-neural` to isolate Stage-1, `--neural <path>` to enable Stage-2, or `--scheme mohu-zrm` for Mohu ZRM):

```bash
# Fetch external corpora into gitignored benchmarks/external/
python3 tools/fetch_external_benchmarks.py

# 1. Force pure 3-gram Stage-1 (ignore 5-gram and neural binaries)
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --corpus benchmarks/external/chime_holdout.tsv

TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --no-neural --corpus benchmarks/external/hufu_100.txt

# 2. 3-gram + Tiger-Qwen3-TGRNN03-10L Stage-2 reranker (22.66 MiB TGRNN03 Tile4x128 WHT-128 Exact-Z)
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-tgrnn03-10l.tgrnn \
  --corpus benchmarks/external/chime_holdout.tsv

# 3. TGRLM06-Max (26.88 MiB) + Tiger-Qwen3-TGRNN03-10L (22.66 MiB = 49.54 MiB compact default; standard & 2code)
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-tgrlm06-max.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-tgrnn03-10l.tgrnn \
  --corpus benchmarks/external/chime_holdout.tsv

TIGER_FIVEGRAM_BIN=data/tiger-fivegram-tgrlm06-max.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-tgrnn03-10l.tgrnn --code-mode 2code \
  --corpus benchmarks/external/chime_holdout.tsv

# 4. High-capacity TGRLM06-Max (26.88 MiB) + Tiger-Qwen3-TGRNN03-20L (145.10 MiB, Exact-Z)
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-tgrlm06-max.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-tgrnn03-20l.tgrnn --code-mode 2code \
  --fast-seq --corpus benchmarks/external/chime_holdout.tsv

# 5. Latency, cold-start, and edit-trace micro-benchmark
cargo run --release --bin ime-bench
```

* Use `--record benchmarks/history.jsonl --tag <label>` to log comparable runs (`sentence-bench` supports `alt1|alt2` pipe alternatives in expected columns, plus `--scheme <tiger|mohu-zrm>`, `--pack <id>` e.g. `--pack developer`, `--dump-nbest`, `--respect-left-ctx`, `--fast-seq`, `--neural-alpha`, `--neural-eos-w`, `--neural-gate`, `--neural-lambda`, `--neural-gamma`, and `--neural-bo-gate`; `ime-bench` also supports `--code-mode 2code` and `--paced-ms <ms>` with async Join/takeover/odd-key stats).
* Pass `--waterfall` (optionally with `--json`) on `sentence-bench` to decompose `1 - Top1` into the 10 mutually exclusive causal pipeline stages (`Encode_OOV` through `HomocodeSymmetryTie` / `ModelRankMiss`; see [docs/METHODOLOGY.md](docs/METHODOLOGY.md)). Never tune a downstream stage to mask an upstream miss or `HomocodeSymmetryTie`.
* Model artifacts (gitignored; pre-built `TGRLM06` / `TGRNN03` binaries published at [`p0ny/tiger-mixed-ime`](https://huggingface.co/p0ny/tiger-mixed-ime) via `hf download p0ny/tiger-mixed-ime --local-dir data/`; retired legacy formats & offline Colab training scripts archived in Git tag `archive/pre-cleanup-817b426`):
  * `data/tiger-fivegram-tgrlm06-max.bin` (`26.88 MiB` / `28,184,974 B`, `TGRLM06-Max` zero-header `G_2`-rank succinct 5-gram with `100%` bigram closure and adaptive `ext_tok`, `19,500` vocab, `2.52M` 4+5-grams, `7.58M` 2–5-grams, `SHA-256: 9e35815681108c9a59045758d85588b4197ac0c3553e0e074cbf21101feb1062`; default) and `data/tiger-fivegram-tgrlm06-21m.bin` (`21.55 MiB` / `22,592,103 B`, `TGRLM06`, `19,500` vocab, `1.85M` 4+5-grams, `6.11M` 2–5-grams, `SHA-256: 96acd4e47c8c4ac999d9d361fed2379c28d1bafdba979b5206a58d2240643bfe`).
  * `data/tiger-qwen3-tgrnn03-10l.tgrnn` (`22.66 MiB` / `23,763,632 B`, `TGRNN03` v3 `272 B` `Tile4x128` `s4+f16` multi-arch SIMD + `WHT-128` + `Exact-Z`, `arch_flags=439`, `10L` `d=512` `8Q/4KV` `head_dim=64` `d_ff=1536`, `vocab=24,576` CJK-first BPE, 4-regime 5-fold CV calibration, `SHA-256: 255bf4f59be80b324b588ae3994d0a0ee3d457405135570c2f5998b99ab8f034`; compact default) and `data/tiger-qwen3-tgrnn03-20l.tgrnn` (`145.10 MiB` / `152,148,672 B`, `TGRNN03` v3 `Tile4x128` `s4+f16` + `WHT-128` + `Exact-Z`, `arch_flags=439`, intact-geometry `20L` `d=1024` `16Q/8KV` `head_dim=128` `d_ff=2048`, `vocab=32,768` CJK-first BPE, `SHA-256: 7b8fb6f96ab24ac0dea903809e85c7913e5ecb4f420663c7621c0a39b23dbd28`; high-capacity ceiling), plus optional `data/tiger-qwen3-tgrnn03-12l.tgrnn` (`~35.2 MiB`, `12L` `d=640` `10Q/2KV` `d_ff=1792`, `vocab=24,576`).
* Current `NOLEARN` reference baselines (full historical matrix in [docs/TRAINING.md](docs/TRAINING.md)):
  * **Built-in 3-gram (`core.tigerdict` v5 `9.27 MiB`):** Chime `95.84%` (`99.31%` Hit@5; `70.40%` `2code`), Wanxiang `95.99%` (`100.00%` Hit@5), Hufu 100 `91.92%` (`100.00%` Hit@5), Built-in `91.21%` (`92.31%` no-case); `key_p50 = 0.125 ms`.
  * **Pure `TGRLM06-Max` (`26.88 MiB`) / `TGRLM06-21m` (`21.55 MiB`, `--no-neural`):** Chime `98.12%` / `98.32%` (`99.90%` Hit@5), Chime `2code` `84.85%` / `84.55%` (`96.24%` / `95.94%` Hit@5), Wanxiang `96.49%` (`83.21%` `2code`), Hufu 100 `93.94%` (`100.00%` Hit@5), Built-in `96.70%` (`97.80%` nc) / `94.51%` (`95.60%` nc); `key_p50 = 0.112 ms` / `0.116 ms` (`0.975 ms` / `0.992 ms` `2code`).
  * **3-gram + `Tiger-Qwen3-TGRNN03-10L` (`+22.66 MiB`):** Chime `99.01%` (`99.41%` Hit@5, `+33/-0`), Chime `2code` `84.75%` (`88.91%` Hit@5, `+150/-6`), Wanxiang `99.25%` (`100.00%` Hit@5, `+13/-0`), Hufu 100 `96.97%` (`100.00%` Hit@5, `+5/-0`), Built-in `97.80%` (`+6/-0`); `key_p50 = 2.397 ms` (`key_p99 = 17.70 ms` std / `20.68 ms` `2code`). **3-gram + `TGRNN03-20L` (`+145.10 MiB`):** Chime `99.21%` (`+35/-0`), Chime `2code` `87.03%` (`+171/-3`), Wanxiang `99.25%`, Hufu 100 `98.99%`, Built-in `98.90%`.
  * **`TGRLM06-21m` (`21.55 MiB`) + `Tiger-Qwen3-TGRNN03-10L` (`22.66 MiB`, `44.21 MiB` ultra-compact):** Chime `98.91%` (`99.90%` Hit@5), Chime `2code` `92.67%` (`98.12%` Hit@5; `93.37%` `--respect-left-ctx`), Wanxiang `98.25%` (`89.47%` `2code`), Hufu 100 `96.97%` (`100.00%` Hit@5), Built-in `97.80%` (`98.90%` no-case); Chime std `key_p50 = 0.234 ms`, `AsyncEngineHost` interactive `fast_p99 = 0.143 ms`.
  * **`TGRLM06-Max` (`26.88 MiB`) + `Tiger-Qwen3-TGRNN03-10L` (`22.66 MiB`, `49.54 MiB` compact default):** Chime `98.91%` (`99.90%` Hit@5), Chime `2code` **`93.27%`** (`98.32%` Hit@5; **`93.86%`** `--respect-left-ctx`), Wanxiang `98.25%` (`90.23%` `2code`), Hufu 100 `96.97%` (`100.00%` Hit@5), Built-in `97.80%` (`98.90%` no-case); Chime std `key_p50 = 0.217 ms` (`key_p99 = 18.09 ms`), `2code` `key_p99 = 47.26 ms`, `AsyncEngineHost` interactive `fast_p99 = 0.132 ms` (`12/13` = `92.31%` `Space`-commit parity, cold start `39.91 ms`, load RSS `20.3 MB`).
  * **`TGRLM06-Max` (`26.88 MiB`) + `Tiger-Qwen3-TGRNN03-20L` (`145.10 MiB`, `171.98 MiB` combined):** Chime **`99.60%`** (`1006/1010`, `99.90%` Hit@5, `99.95%` char acc, `+15/-0`), Chime `2code` **`95.74%`** (`967/1010`, `98.32%` Hit@5, `+113/-3`; **`96.44%`** `--respect-left-ctx`), Wanxiang **`99.00%`** (`395/399`, `+10/-0`; **`93.48%`** `2code`, `+41/-0`), Hufu 100 **`98.99%`** (`98/99`, `+5/-0`), Built-in `97.80%` (`+1/-0`); Chime std `key_p50 = 0.251 ms`, `AsyncEngineHost` interactive `fast_p99 = 0.133 ms`, cold start `12.22 ms`, load RSS `21.0 MB`.

### Do not tune against the Bayes error floor

`sentence-bench` resets `Session::new` for every line. Isolated sentences inevitably contain context-free same-code ties where both readings are valid (for example `武先生` vs `万先生`, `开发账号` vs `开设账号`, `找出来` vs `挑出来`).

* Never hand-tune unigram or tier weights to force Top-1 on contextless proper-noun or near-synonym ties, because doing so regresses the mirror case. *(Exception: explicit dictionary priority `你 > 您` on 2-key `jx`, where `你` is explicit 2-code `jx` and `您` is `jxy`/`jxyh`.)*
* When the expected sentence is already at `#2` (`Hit@5 = 99%-100%`), letting the user disambiguate with a 3rd/4th code, candidate selection, or cross-sentence `committed_history` is the intended behavior.

### Colab GPU, TPU, and High-RAM runs

* Read [docs/COLAB.md](docs/COLAB.md) before starting any Colab workload: pick `G4 > A100 > H100 > L4` for GPU jobs (`T4` FP16-only last resort), `TPU v6e-1` with pure-JAX static shapes (`(B, T)` buckets, `128`/`256` MXU alignment, direct `.safetensors` loading) for XLA runs, and `CPU` + `High-RAM` (`50+ GB`) for CPU-bound KenLM/corpus builds.
* Guard against the `12.7 GB` `Standard` host-RAM OOM (`low_cpu_mem_usage=True`, explicit `dtype`) and `[B, T, V]` logit explosions (row-chunked `logsumexp`), and run the 64-sample pre-flight probe before long jobs.
* Process datasets in `~90-120s` checkpointed chunks with a resident model, and shut down/delete self-created runtimes immediately after downloading outputs.

## Core engine invariants

1. **Keep modeless ZH/EN mixing and strict English gates ([decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * Do not strip out modeless ZH/EN mixing, and do not re-introduce mid-sentence English typo correction (it causes pure-ZH hijacks and English latency overhead for zero accuracy gain on clean mixed text).
   * Keep `min_en_auto_len = 3` and the 3/4-letter non-tech English guards active when `!has_fivegram`.
   * Under `TGRNN03` (mandatory BPE + `Exact-Z`), keep `en_auto_signature` unlocked so BPE subword models can disambiguate mixed ZH/EN spans, with `char_gamma = 0.0` (`Exact-Z`) and `3.6..=5.5` (`5g std`) / `5.5` (`3g std`) / `10.5`-nat (`is_2code`) Stage-1 tail-gap envelopes. `neural_rerank_k_cap` widens the rerank pool to `Top-32` (`top_k.max(32)`) whenever `is_neural_2code_regime` holds (`2code` pass, 3+ 2-key BPE Tiger utterances, or multi-char `MohuZrm` utterances with `>= 50%` 2-key ZH spans).
2. **Monotonic word cohesion (`W`), pair indexing, and `2code` compound index ([lm.rs](crates/tiger-core/src/lm.rs)):**
   * Any secondary phrase table merged at load time (such as `tigress_ci`) and opt-in domain packs (`data/packs/developer/`) must map onto the same monotonic `W` curve as `zh_lm.tsv`. Never assign higher `W` to low-weight tail phrases than to high-frequency `zh_lm.tsv` words (`step_ln_prob_with_order` caps `W <= 0.60` when `matched_order >= 4` and restores monotonic `W` only on pruned backoffs).
   * Keep 3/4-char internal pair cohesion indexing (`(key[1], key[2])` and `(key[2], key[3])` at `0.70 * w >= 0.85`) aligned with `pair_cohesion` lookahead, and keep `ZhLm::build_compound2_index(&dict)` indexing 2-char CJK words (`W >= 1.05`, at least one character with active 2-code `dict_rank >= 3`, top `6` per 4-byte `[u8; 4]` key for `Tiger`; `make_mohu_zrm_compound2_index` keeps up to `10` per key with `MAX_SLOT_RANK = 96` for `MohuZrm`, sorted by `w + 0.25 * (u(c1) + u(c2)) + rp1 + rp2` where `rp = 0.0` on `Tiger`).
3. **Strict dictionary subtier ordering and scheme-specific polyphone guards ([dict.rs](crates/tiger-core/src/dict.rs), [decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * Under `Tiger`, within a code bucket, explicit short codes (`is_explicit_short && weight > 0`) must strictly outrank `Stem2` and derived 2/3-code prefixes (including `-0.55` on `cruise_only_prefix` in `2code` and `-2.20` on derived `Primary2` at standalone `total_keys == 2`). On 2-key `jx`, `你` (`jx`) strictly outranks derived 2-prefix `您` (`jxy`/`jxyh`, `-11.50` `nin_demotion` under 5-gram), and Stage-2 neural reranking must never flip `jx:你 -> 您`.
   * Under `MohuZrm` (`data/mohu_zrm.dict.yaml`, slot caps `(64, 16, 10)` / `(64, 0, 0)` in `2code`), preserve reading-prior weights and `cruise_only_prefix` filtering (`weight == 0 || (weight <= 1 && char_max_w >= 1000)`) on bare 2-key prefixes so archaic/rare polyphone readings (e.g. `车/車=ju/jv`, `万=mo`) never hijack common words while keeping 3/4-key `YYX`/`YYXX` directly reachable.
   * Outside the internal `2code` beam pass (`!env.two_code_pass`), `SpanKind::Stem2` entries must carry a soft penalty rather than competing at parity.
   * Any `tier_delta` edit on derived prefixes must be verified on both 3-gram and 5-gram suites, because 5-gram log-prob scales are sensitive to tier offsets.
4. **Beam Markov state, `ZhCompound2` bridges, and `Cache-LM` ([decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * `prune_nodes_into` must key 5-gram state diversity on all 4 `fg_hist` codepoints (widening `state_cap` to `36` once `has_fg && is_2code && fg_len >= 4 && span_count >= 5`) so 4-character bridges (`V + 了 + 一 + 个`) do not merge distinct prefixes prematurely, keep the smooth `2code` beam funnel (`Tiger`: base `48` `3g std` / `64` `3g 2code` / `48` `5g std` / `112` `5g 2code`, `pos <= 10 => min(192)`, `pos <= 16 => min(144)`; `MohuZrm`: base `80 / 128 / 96 / 160`, `pos <= 10 => min(256)`, `pos <= 16 => min(208)`; `fast_preedit` narrow preview `6..=12`), and keep `effective_reuse = common_keys.saturating_sub(2)` for `2code` and `MohuZrm` incremental DP parity.
   * Emit `EdgePayload::ZhCompound2` strictly in the internal `2code` beam pass (`env.two_code_pass && slen == 4`). Step both characters sequentially through the shared `eval_zh_step` helper (`< 1e-12` score parity with two 2-key `EdgePayload::Zh` edges, honoring `cruise_only_prefix` and `nin_demotion`), apply `hash_span_step` twice for `seen_hashes` deduplication, and expand transparently into two 2-key spans in `materialize_spans`.
   * Keep the rolling `96`-char `committed_history` `Cache-LM` bonus (`populate_context_cache_bigrams`, `+1.05` nats per distinct non-function CJK bigram, capped at `2.00`) isolated inside `BeamHyp.user_score` so it never distorts `s1_model_gap`.
5. **Preemptible two-phase async Stage-2 runtime & `ComputeTeam` parallelism ([pool.rs](crates/tiger-core/src/pool.rs), [session.rs](crates/tiger-core/src/session.rs), [neural.rs](crates/tiger-core/src/neural.rs)):**
   * Keep all `AsyncEngineHost` metadata locks (`sessions`, `live_context`, `refined_ready`, `queue`, `full_cache_pool`, per-session `full_slot`) leaf-only and never nested or held across `entry.session` (`FullCacheGuard` must always check in `full_cache_pool` before releasing `full_slot`). Keep split `key_gen` / `worker_cancel_gen` (`NeuralCancelToken`) / `last_polled_gen` atomics so same-generation commit/paging actions Join an in-flight worker without cancelling it, odd-key `IncompleteTail` edits exempt prior even-key warming, and cross-generation commits take over the bounded 2-slot LRU `FullCachePool`.
   * Keep `Session` split across `fast_cache` / `decode_cache` / `refined_exact_cache`, expose `revision: u64` and `neural_pending: bool` on `SessionSnapshot`, and guarantee Stage-2 top-1 parity on `Space`, page-0 `SelectCandidate { index: 1 }`, and punctuation auto-commit inside `process_key_fast` (while preserving Stage-1 WYSIWYG on `page_index > 0 || index > 1`).
   * Keep `ComputeTeam` row-block parallelism (`TIGER_NEURAL_THREADS`, default `1..=4` for `d < 1024` / `1..=6` for `d >= 1024`), 2-stage async KV-Trie slab reservation with RAII rollback, and `set_worker_thread_init` QoS hooks bit-exact with single-threaded synchronous evaluation.
6. **Extra dictionary packs, scheme-isolated fast phrases, and P0/P1 habit-learning invariants ([packs.rs](crates/tiger-core/src/packs.rs), [fast_phrases.rs](crates/tiger-core/src/fast_phrases.rs), [store.rs](crates/tiger-store/src/store.rs), [session.rs](crates/tiger-core/src/session.rs)):**
   * Extra domain dictionaries live under `data/packs/<id>/` (e.g. `data/packs/developer/` with `manifest.json`, `en.tsv`, `zh_phrases.tsv`) and are opt-in via `DecodeConfig.enabled_packs` (`Engine::list_packs` / `set_enabled_packs`, `tiger-wasm` Web Demo, `tiger-cli packs`, `--pack developer` in `sentence-bench`) so the general core stays clean by default.
   * `FastPhraseTable` (`DecodeConfig.enable_fast_phrases`, default `true`; disabled in `sentence-bench`) is strictly scheme-isolated (`data/fast_phrases.tsv` 1/3/4-key for `Tiger`; `data/mohu_zrm_fast_phrases.tsv` 1/2/3/4-key for `MohuZrm`; per-code `<user_dir>` overlay + `code<TAB>-` disable), injected post-decode only on exact full-input matches (`apply_fast_phrases`), yields to full-span `CustomPhrase`, never mutates `PrefixBeamState`, and is excluded from `UserStore` habit reinforcement and `pending_retype`.
   * Habit learning decays on logical committed-sentence `commit_tick` EMA (`habit_half_life_ticks`, default `10_000`) rather than wall-clock days, enforces zero passive reinforcement (only explicit disambiguation, non-Top1 picks, retype corrections, or `AmendCorrection` reinforce), guards single-char muscle memory (`dict_rank == 1` core chars cannot be hijacked by runaway habit boosts), namespaces `MohuZrm` code-keyed records with `mohu_zrm:` (keeping `Tiger` keys unprefixed for SQLite & `.tigersync` v5 backward compatibility), and invalidates `PrefixReuse` caches whenever `store_revision` advances (including after `forget_user_habit`, `pin_candidate_at`/`hide_candidate`, or sync import).
   * Explicit candidate bar hard controls (`SQLite` v6 `candidate_overrides` + `.tigersync` v5 LWW tombstones, exposed via `Engine`/`AsyncEngineHost` `pin_candidate_at`/`unpin_candidate`/`hide_candidate`/`unhide_candidate`/`list_candidate_overrides`/`execute_override_op`, shared `tiger_core::overrides_ui`, Web Demo `tiger-wasm`, desktop/Android shells, and `tiger-cli overrides`) normalize surfaces via `filter::traditional_to_simplified` before storage, intercept `Hide` both pre-DP/pre-Stage-2 and post-`FastPhrase`/pre-OpenCC (enforcing Hide never-resurrect in `LearningWriteGate`, `UserStore`, and sync import; wildcard `"*"` Hide allowed only for `MohuZrm` multi-char phrases), and place `Pin-at-N` (`1..=20`) in two stages with un-recalled `SpanDebug` synthesis (`Pin > FastPhrase > Learned > Static`).
   * Lattice admission rescue (P1-4a) allows confirmed (`!is_draft`) personal entities through `cruise_only_prefix` (preserving `Tiger jx:您` rejection), rescues confirmed-entity first chars and high-habit single chars past `slot_caps`/`scan_limit` without evicting regular slots, and exempts rescued single chars from `edge_node_limit` `dict_rank` throttling. Stage-2 coupling (P1-4a/P1-4b) skips neural reranking when `#1` is a full confirmed personal entity leading `#2` by `> 4.0` nats with no competitor `user_score >= 1.0`, exempts `user_score > 0` candidates from `top0_isolated_2char_w`, tags `mohu_pass1_fallbacks` with `is_regime_fallback` (fixed `2.2`-nat jump), applies a char-conserving BPE continuation NLL floor (`BPE_CONT_NLL_FLOOR_PER_CHAR = 3.5`) strictly inside normalized `[cont_byte_start, byte_end]` without touching BPE tokenization or `NeuralKvTrie` (never flooring tokens crossing either boundary), and exempts confirmed (`>= 2`) `#2` entities from the UNK CJK drop while preserving symmetric UNK protection.

## Multi-agent changes

When splitting accuracy work across parallel agents, keep file ownership non-overlapping by stage:
* **LM / word cohesion / 5-gram / neural reranker:** `crates/tiger-core/src/lm.rs`, `crates/tiger-core/src/fivegram.rs`, `crates/tiger-core/src/neural.rs`
* **Dictionary tiers, fast phrases, post-filters, session FSM, and async host:** `crates/tiger-core/src/dict.rs`, `crates/tiger-core/src/fast_phrases.rs`, `crates/tiger-core/src/filter.rs`, `crates/tiger-core/src/session.rs`, `crates/tiger-core/src/pool.rs`
* **Lattice, EN/ZH gates, and beam search:** `crates/tiger-core/src/decoder.rs`
