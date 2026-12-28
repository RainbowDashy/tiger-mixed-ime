# AGENTS.md (`tiger-mixed-ime`)

Pure safe Rust (`#![forbid(unsafe_code)]`) whole-sentence Tiger 2/3/4-code & Mohu ZRM (`InputScheme::{Tiger, MohuZrm}`) + modeless English mixed IME engine. See [docs/DESIGN.md](docs/DESIGN.md) for architecture, dual-scheme rules, and Scheme-A keybindings, [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for end-to-end decoding pipeline methodology and causal waterfall error attribution, [docs/TRAINING.md](docs/TRAINING.md) for 5-gram (`TGRLM06` / `TGRLM05` / `TGRLM04` / `TCSKNM03`) and neural reranker (`TGRNN03` `Tiger-Qwen3-TGRNN03-10L` / `12L` / `20L-1024`, `TGRNN02` `Tiger-Qwen-BPE-8L-v3` / `10L` / `16L-768` / `Tiger-Qwen3-0.6B-28L` / `16L` / `8L` / `12L-768`, and `TGRNN01` `Tiger-Micro-6L` / `4L`) training and verification runbooks, and [docs/COLAB.md](docs/COLAB.md) for Google Colab GPU/TPU machine selection, XLA static-shape rules, OOM prevention, and execution hygiene.

## Build and verification

```bash
# Run workspace unit and integration tests
cargo test --release

# Fast core library test loop
cargo test --release -p tiger-core --lib
```

Every crate in `crates/` (except platform FFI shells where needed) enforces `#![forbid(unsafe_code)]`. Keep `tiger-core` zero-platform-coupling.

## Benchmarking discipline

`Engine::load_from_dir` auto-mounts `data/tiger-fivegram-tgrlm06-max.bin` (falling back through `tgrlm06-25m`, `tgrlm06-21m`, `trie98m`, `trie135m`, `trie48m`, `trie35m`, `trie25m`, and `sentence-fivegram-mobile.bin`, or `TIGER_FIVEGRAM_BIN` supporting `TGRLM06`, `TGRLM05`, `TGRLM04`, and `TCSKNM03`) and `data/tiger-qwen3-tgrnn03-10l.tgrnn` (falling back through `tiger-qwen3-tgrnn03-12l.tgrnn`, `tiger-qwen3-tgrnn03-20l.tgrnn`, `tiger-qwen-bpe-8l-v3.tgrnn`, `tiger-qwen-bpe-10l.tgrnn`, `tiger-qwen-bpe-8l.tgrnn`, `tiger-qwen3-16l-768.tgrnn`, `tiger-qwen3-0.6b-16l.tgrnn`, `tiger-qwen3-0.6b-28l.tgrnn`, and `tiger-micro-{6l,4l}.tgrnn`, or `TIGER_NEURAL_BIN` supporting `TGRNN03`, `TGRNN02`, and `TGRNN01`; runtime overrides `TIGER_NEURAL_ALPHA`, `TIGER_NEURAL_EOS_W`, `TIGER_NEURAL_GATE`, `TIGER_NEURAL_LAMBDA`, `TIGER_NEURAL_GAMMA`, `TIGER_NEURAL_BO_GATE`, `TIGER_NEURAL_BOS_SCALE`, `TIGER_NEURAL_EXACT_Z`, `TIGER_NEURAL_THREADS`) when present on disk, alongside `TGRDCT01` v5 quantized zero-copy `core.tigerdict` (`9.27 MiB`, including embedded `TGRCMP01` zero-copy roots, pinyin reverse-lookup, and quick-symbol tables) and lazy-mounted `data/mohu_zrm.dict.yaml` for `InputScheme::MohuZrm`. Because 3-gram (`zh_lm.tsv`), 5-gram (`TGRLM06` / `TGRLM05` / `TGRLM04` / `TCSKNM03`), and Stage-2 neural reranking (`TGRNN03` / `TGRNN02` / `TGRNN01`) have different score scales and latency profiles, **every decoder, dictionary, or LM change must be benchmarked across 3-gram and 5-gram regimes** under the default `NOLEARN` baseline (`sentence-bench` disables both `enable_user_learning` and `enable_fast_phrases`; pass `--no-neural` to isolate Stage-1, `--neural <path>` to enable Stage-2, or `--scheme mohu-zrm` for Mohu ZRM):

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

# 4. High-capacity TGRLM06-Max (26.88 MiB) or TGRLM05-Max (96.85 MiB) + Tiger-Qwen3-TGRNN03-20L (145.10 MiB, Exact-Z)
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-tgrlm06-max.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-tgrnn03-20l.tgrnn --code-mode 2code \
  --fast-seq --corpus benchmarks/external/chime_holdout.tsv

TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie98m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-tgrnn03-20l.tgrnn --code-mode 2code \
  --fast-seq --corpus benchmarks/external/chime_holdout.tsv

# 5. Latency, cold-start, and edit-trace micro-benchmark
cargo run --release --bin ime-bench
```

* Use `--record benchmarks/history.jsonl --tag <label>` to log comparable runs (`sentence-bench` supports `alt1|alt2` pipe alternatives in expected columns, plus `--scheme <tiger|mohu-zrm>`, `--pack <id>` e.g. `--pack developer`, `--dump-nbest`, `--respect-left-ctx`, `--fast-seq`, `--neural-alpha`, `--neural-eos-w`, `--neural-gate`, `--neural-lambda`, `--neural-gamma`, and `--neural-bo-gate`; `ime-bench` also supports `--code-mode 2code` and `--paced-ms <ms>` with async Join/takeover/odd-key stats).
* Pass `--waterfall` (optionally with `--json`) on `sentence-bench` to decompose `1 - Top1` into the 11 mutually exclusive causal pipeline stages (`Encode_OOV` through `HomocodeSymmetryTie` / `ModelRankMiss`; see [docs/METHODOLOGY.md](docs/METHODOLOGY.md)). Never tune a downstream stage to mask an upstream miss or `HomocodeSymmetryTie`.
* Model artifacts (gitignored; pre-built binaries published at [`p0ny/tiger-mixed-ime`](https://huggingface.co/p0ny/tiger-mixed-ime) via `hf download p0ny/tiger-mixed-ime --local-dir data/`, or see [docs/TRAINING.md](docs/TRAINING.md) to reproduce from scratch):
  * `data/tiger-fivegram-tgrlm06-max.bin` (`26.88 MiB` / `28,184,974 B`, `TGRLM06-Max` zero-header `G_2`-rank succinct 5-gram with `100%` bigram closure and adaptive `ext_tok`, `19,500` vocab, `2.52M` 4+5-grams, `7.58M` 2–5-grams, `SHA-256: 9e35815681108c9a59045758d85588b4197ac0c3553e0e074cbf21101feb1062`; default) and `data/tiger-fivegram-tgrlm06-21m.bin` (`21.55 MiB` / `22,592,103 B`, `TGRLM06`, `19,500` vocab, `1.85M` 4+5-grams, `6.11M` 2–5-grams, `SHA-256: 96acd4e47c8c4ac999d9d361fed2379c28d1bafdba979b5206a58d2240643bfe`).
  * `data/tiger-qwen3-tgrnn03-10l.tgrnn` (`22.66 MiB` / `23,763,632 B`, `TGRNN03` v3 `272 B` `Tile4x128` `s4+f16` multi-arch SIMD + `WHT-128` + `Exact-Z`, `arch_flags=439`, `10L` `d=512` `8Q/4KV` `head_dim=64` `d_ff=1536`, `vocab=24,576` CJK-first BPE, 4-regime 5-fold CV calibration, `SHA-256: 255bf4f59be80b324b588ae3994d0a0ee3d457405135570c2f5998b99ab8f034`; compact default) and `data/tiger-qwen3-tgrnn03-20l.tgrnn` (`145.10 MiB` / `152,148,672 B`, `TGRNN03` v3 `Tile4x128` `s4+f16` + `WHT-128` + `Exact-Z`, `arch_flags=439`, intact-geometry `20L` `d=1024` `16Q/8KV` `head_dim=128` `d_ff=2048`, `vocab=32,768` CJK-first BPE, `SHA-256: 7b8fb6f96ab24ac0dea903809e85c7913e5ecb4f420663c7621c0a39b23dbd28`; high-capacity ceiling, `4.4×–9.6×` faster than `TGRNN02-0.6B-28L` at `2.04×` smaller footprint), plus optional `data/tiger-qwen3-tgrnn03-12l.tgrnn` (`~35.2 MiB`, `12L` `d=640` `10Q/2KV` `d_ff=1792`, `vocab=24,576`).
  * `data/tiger-fivegram-trie98m.bin` (`96.85 MiB`, `TGRLM05-Max` succinct 32-node block-degree CSR + popcount `bow` + 6-bit Lloyd-Max recompression of `TGRLM04-Max`, `19,500` vocab, `13.40M` 4+5-grams), `data/tiger-fivegram-trie48m.bin` (`48.11 MiB`, `TGRLM05` Tiger homocode-margin pruned, `4.74M` 4+5-grams), and `data/tiger-fivegram-trie25m.bin` (`26.48 MiB`, `TGRLM05`, `2.17M` 4+5-grams), plus backward-compatible `TGRLM04` `tiger-fivegram-trie135m.bin` (`137.99 MiB`) and `tiger-fivegram-trie35m.bin` (`37.79 MiB`).
  * `TGRNN02` models: `data/tiger-qwen-bpe-8l-v3.tgrnn` (`21.21 MB` / `20.23 MiB`, `e4_l4` `FLAG_EMB_INT4_G64` + `Exact-Z` `arch_flags=127`, `8L` `d=512` `8h/4kv` `d_ff=1536`, `vocab=16,384`), `data/tiger-qwen-bpe-10l.tgrnn` (`25.15 MB`, `10L` `d=512` `e4_l4` Exact-Z), `data/tiger-qwen3-16l-768.tgrnn` (`76.99 MB`, `16L` `d=768` `12h/4kv` `e4_l4` Exact-Z), `data/tiger-qwen3-0.6b-28l.tgrnn` (`309.64 MB`, intact-width `Qwen3-0.6B` `28L` `d=1024` `16Q/8KV` `d_ff=3072`, `vocab=32,768`, `arch_flags=63` Exact-Z), `data/tiger-qwen3-0.6b-16l.tgrnn` (`191.57 MB`, BI-selected `16L` `d=1024`), `data/tiger-qwen-bpe-8l.tgrnn` (`28.77 MB`, `e8_l4` SNLM), and `data/tiger-qwen-bpe-12l.tgrnn` (`77.43 MB`, `12L` `d=768`).
  * Compact `TGRNN01` / `TCSKNM03` v2 alternatives: `data/tiger-micro-6l.tgrnn` (`7.94 MB`, `6L` `d=256` `int8`), `data/tiger-micro-4l.tgrnn` (`3.83 MB`, `4L` `d=160` `int8`), and `data/tiger-fivegram-prune25m.bin` (`26.53 MB`, `TCSKNM03` v2 `qbytes=1`).
  * `data/sentence-fivegram-mobile.bin` (`~387 MB`, `TCSKNM03` v1) from `viui798/viui-tiger-sentense` release `v0.3.28` (nested directory prefix inside release zip).
* Current `NOLEARN` reference baselines (full matrix in [docs/TRAINING.md](docs/TRAINING.md)):
  * **Built-in 3-gram (`core.tigerdict` v5 `9.27 MiB`):** Chime `95.84%` (`99.31%` Hit@5; `70.40%` `2code`), Wanxiang `95.99%` (`100.00%` Hit@5), Hufu 100 `91.92%` (`100.00%` Hit@5), Built-in `91.21%` (`92.31%` no-case); `key_p50 = 0.125 ms`.
  * **Pure `TGRLM06-Max` (`26.88 MiB`) / `TGRLM06-21m` (`21.55 MiB`, `--no-neural`):** Chime `98.12%` / `98.32%` (`99.90%` Hit@5), Chime `2code` `84.85%` / `84.55%` (`96.24%` / `95.94%` Hit@5), Wanxiang `96.49%` (`83.21%` `2code`), Hufu 100 `93.94%` (`100.00%` Hit@5), Built-in `96.70%` (`97.80%` nc) / `94.51%` (`95.60%` nc); `key_p50 = 0.112 ms` / `0.116 ms` (`0.975 ms` / `0.992 ms` `2code`).
  * **3-gram + `Tiger-Qwen3-TGRNN03-10L` (`+22.66 MiB`):** Chime `99.01%` (`99.41%` Hit@5, `+33/-0`), Chime `2code` `84.75%` (`88.91%` Hit@5, `+150/-6`), Wanxiang `99.25%` (`100.00%` Hit@5, `+13/-0`), Hufu 100 `96.97%` (`100.00%` Hit@5, `+5/-0`), Built-in `97.80%` (`+6/-0`); `key_p50 = 2.397 ms` (`key_p99 = 17.70 ms` std / `20.68 ms` `2code`). **3-gram + `TGRNN03-20L` (`+145.10 MiB`):** Chime `99.21%` (`+35/-0`), Chime `2code` `87.03%` (`+171/-3`), Wanxiang `99.25%`, Hufu 100 `98.99%`, Built-in `98.90%`.
  * **`TGRLM06-21m` (`21.55 MiB`) + `Tiger-Qwen3-TGRNN03-10L` (`22.66 MiB`, `44.21 MiB` ultra-compact):** Chime `98.91%` (`99.90%` Hit@5), Chime `2code` `92.67%` (`98.12%` Hit@5; `93.37%` `--respect-left-ctx`), Wanxiang `98.25%` (`89.47%` `2code`), Hufu 100 `96.97%` (`100.00%` Hit@5), Built-in `97.80%` (`98.90%` no-case); Chime std `key_p50 = 0.234 ms`, `AsyncEngineHost` interactive `fast_p99 = 0.143 ms`.
  * **`TGRLM06-Max` (`26.88 MiB`) + `Tiger-Qwen3-TGRNN03-10L` (`22.66 MiB`, `49.54 MiB` compact default):** Chime `98.91%` (`99.90%` Hit@5), Chime `2code` **`93.27%`** (`98.32%` Hit@5; **`93.86%`** `--respect-left-ctx`), Wanxiang `98.25%` (`90.23%` `2code`), Hufu 100 `96.97%` (`100.00%` Hit@5), Built-in `97.80%` (`98.90%` no-case); Chime std `key_p50 = 0.217 ms` (`key_p99 = 18.09 ms`), `2code` `key_p99 = 47.26 ms` (`2.28×` faster than `trie25m + 8L-v3`), `AsyncEngineHost` interactive `fast_p99 = 0.132 ms` (`12/13` = `92.31%` `Space`-commit parity, cold start `39.91 ms`, load RSS `20.3 MB`).
  * **`TGRLM06-Max` (`26.88 MiB`) + `Tiger-Qwen3-TGRNN03-20L` (`145.10 MiB`, `171.98 MiB` combined):** Chime **`99.60%`** (`1006/1010`, `99.90%` Hit@5, `99.95%` char acc, `+15/-0`), Chime `2code` **`95.74%`** (`967/1010`, `98.32%` Hit@5, `+113/-3`; **`96.44%`** `--respect-left-ctx`), Wanxiang **`99.00%`** (`395/399`, `+10/-0`; **`93.48%`** `2code`, `+41/-0`), Hufu 100 **`98.99%`** (`98/99`, `+5/-0`), Built-in `97.80%` (`+1/-0`); Chime std `key_p50 = 0.251 ms`, `AsyncEngineHost` interactive `fast_p99 = 0.133 ms`, cold start `12.22 ms`, load RSS `21.0 MB`.
  * **`TGRLM05 trie98m` (`96.85 MiB`) + `Tiger-Qwen3-TGRNN03-20L` (`145.10 MiB`, `241.95 MiB` high-capacity ceiling):** Chime **`99.50%`** (`1005/1010`, `100.00%` Hit@5, `+11/-0`), Chime `2code` **`96.44%`** (`974/1010`, `98.71%` Hit@5, `+82/-0`; **`97.13%`** `--respect-left-ctx`, `+87/-0`); `4.4×–9.6×` faster than `TGRNN02-0.6B-28L` on identical Stage-1 lattices (`9.58×` cold-batch `Sent p50`, `4.88×` incremental `2code` `key_p99`).
  * **Reference `TGRLM05`/`TGRLM04` + `TGRNN02` baselines:** `TGRLM05 trie25m + 8L-v3` (`46.71 MiB`): Chime `99.21%` / `92.48%` `2code`; `TGRLM05 trie48m + 10L / 16L-768` (`72.1–121.5 MiB`): Chime `99.01–99.41%` / `93.56–93.66%` `2code`; `TGRLM04-Max + Qwen3-0.6B-28L` (`447.63 MB`): Chime `99.50%` / `97.13%` `2code` (`97.62%` `ctx`).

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
   * Under `TGRNN01` (`!nn.is_bpe()`), keep `en_auto_signature` locked; under `TGRNN03` / `TGRNN02` (`nn.is_bpe()`), keep `en_auto_signature` unlocked so BPE subword models can disambiguate mixed ZH/EN spans, with `char_gamma = 0.0` (`Exact-Z`) on `TGRNN03`, per-BPE-token `len_units` (`nn.count_candidate_tokens`) on `TGRNN02`, and `3.6..=5.5` (`5g std`) / `5.5` (`3g std`) / `10.5`-nat (`is_2code`) Stage-1 tail-gap envelopes. Across all neural formats (`TGRNN03` / `TGRNN02` / `TGRNN01`), `neural_rerank_k_cap` widens the rerank pool to `Top-32` (`top_k.max(32)`) whenever `is_neural_2code_regime` holds (`2code` pass, 3+ 2-key BPE Tiger utterances, or multi-char `MohuZrm` utterances with `>= 50%` 2-key ZH spans).
2. **Monotonic word cohesion (`W`), pair indexing, and `2code` compound index ([lm.rs](crates/tiger-core/src/lm.rs)):**
   * Any secondary phrase table merged at load time (such as `tigress_ci`) and opt-in domain packs (`data/packs/developer/`) must map onto the same monotonic `W` curve as `zh_lm.tsv`. Never assign higher `W` to low-weight tail phrases than to high-frequency `zh_lm.tsv` words (`step_ln_prob_with_order` caps `W <= 0.60` when `matched_order >= 4` and restores monotonic `W` only on pruned backoffs).
   * Keep 3/4-char internal pair cohesion indexing (`(key[1], key[2])` and `(key[2], key[3])` at `0.70 * w >= 0.85`) aligned with `pair_cohesion` lookahead, and keep `ZhLm::build_compound2_index(&dict)` indexing 2-char CJK words (`W >= 1.05`, at least one character with active 2-code `dict_rank >= 3`, top `6` per 4-byte `[u8; 4]` key for `Tiger`; `make_mohu_zrm_compound2_index` keeps up to `10` per key with `MAX_SLOT_RANK = 96` for `MohuZrm`, sorted by `w + 0.25 * (u(c1) + u(c2)) + rp1 + rp2` where `rp = 0.0` on `Tiger`).
3. **Strict dictionary subtier ordering and scheme-specific polyphone guards ([dict.rs](crates/tiger-core/src/dict.rs), [decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * Under `Tiger`, within a code bucket, explicit short codes (`is_explicit_short && weight > 0`) must strictly outrank `Stem2` and derived 2/3-code prefixes (including `-0.55` on `cruise_only_prefix` in `2code` and `-2.20` on derived `Primary2` at standalone `total_keys == 2`). On 2-key `jx`, `你` (`jx`) strictly outranks derived 2-prefix `您` (`jxy`/`jxyh`, `-11.50` `nin_demotion` under 5-gram), and Stage-2 neural reranking must never flip `jx:你 -> 您`.
   * Under `MohuZrm` (`data/mohu_zrm.dict.yaml`, slot caps `(64, 16, 10)` / `(64, 0, 0)` in `2code`, default freeze horizon widened to `12` keys), preserve reading-prior weights and `cruise_only_prefix` filtering (`weight == 0 || (weight <= 1 && char_max_w >= 1000)`) on bare 2-key prefixes so archaic/rare polyphone readings (e.g. `车/車=ju/jv`, `万=mo`) never hijack common words while keeping 3/4-key `YYX`/`YYXX` directly reachable.
   * Outside the internal `2code` beam pass (`!env.two_code_pass`), `SpanKind::Stem2` entries must carry a soft penalty rather than competing at parity.
   * Any `tier_delta` edit on derived prefixes must be verified on both 3-gram and 5-gram suites, because 5-gram log-prob scales are sensitive to tier offsets.
4. **Beam Markov state, `ZhCompound2` bridges, `Cache-LM`, and freeze-horizon safety ([decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * `prune_nodes_into` must key 5-gram state diversity on all 4 `fg_hist` codepoints (widening `state_cap` to `36` once `has_fg && is_2code && fg_len >= 4 && span_count >= 5`) so 4-character bridges (`V + 了 + 一 + 个`) do not merge distinct prefixes prematurely, keep the smooth `2code` beam funnel (`Tiger`: base `48` `3g std` / `64` `3g 2code` / `48` `5g std` / `112` `5g 2code`, `pos <= 10 => min(192)`, `pos <= 16 => min(144)`; `MohuZrm`: base `80 / 128 / 96 / 160`, `pos <= 10 => min(256)`, `pos <= 16 => min(208)`; `fast_preedit` narrow preview `6..=12`), and keep `effective_reuse = common_keys.saturating_sub(2)` for `2code` incremental DP parity.
   * Emit `EdgePayload::ZhCompound2` strictly in the internal `2code` beam pass (`env.two_code_pass && slen == 4`). Step both characters sequentially through the shared `eval_zh_step` helper (`< 1e-12` score parity with two 2-key `EdgePayload::Zh` edges, honoring `cruise_only_prefix` and `nin_demotion`), apply `hash_span_step` twice for `seen_hashes` deduplication, and expand transparently into two 2-key spans in `materialize_spans`, `untruncated_stage1_frozen`, and `matches_frozen`.
   * Keep the rolling `96`-char `committed_history` `Cache-LM` bonus (`populate_context_cache_bigrams`, `+1.05` nats per distinct non-function CJK bigram, capped at `2.00`) isolated inside `BeamHyp.user_score` so it never distorts `s1_model_gap`.
   * Require prefix unanimity across both `untruncated_stage1_frozen` (computed over all `scored_finals` before Top-K truncation) and post-Stage-2 `collect_unanimous_frozen` when neural reranking is mounted, and never freeze `EngAuto` or a hypothesis ending in `SpanKind::IncompleteTail`.
5. **Preemptible two-phase async Stage-2 runtime & `ComputeTeam` parallelism ([pool.rs](crates/tiger-core/src/pool.rs), [session.rs](crates/tiger-core/src/session.rs), [neural.rs](crates/tiger-core/src/neural.rs)):**
   * Keep all `AsyncEngineHost` metadata locks (`sessions`, `live_context`, `refined_ready`, `queue`, `full_cache_pool`, per-session `full_slot`) leaf-only and never nested or held across `entry.session` (`FullCacheGuard` must always check in `full_cache_pool` before releasing `full_slot`). Keep split `key_gen` / `worker_cancel_gen` (`NeuralCancelToken`) / `last_polled_gen` atomics so same-generation commit/paging actions Join an in-flight worker without cancelling it, odd-key `IncompleteTail` edits exempt prior even-key warming, and cross-generation commits take over the bounded 2-slot LRU `FullCachePool`.
   * Keep `Session` split across `fast_cache` / `decode_cache` / `refined_exact_cache`, expose `revision: u64` and `neural_pending: bool` on `SessionSnapshot`, and guarantee Stage-2 top-1 parity on `Space`, page-0 `SelectCandidate { index: 1 }`, and punctuation auto-commit inside `process_key_fast` (while preserving Stage-1 WYSIWYG on `page_index > 0 || index > 1`).
   * Keep `ComputeTeam` row-block parallelism (`TIGER_NEURAL_THREADS`, default `1..=4` for `d < 1024` / `1..=6` for `d >= 1024`), 2-stage async KV-Trie slab reservation with RAII rollback, and `set_worker_thread_init` QoS hooks bit-exact with single-threaded synchronous evaluation.
6. **Extra dictionary packs, scheme-isolated fast phrases, and P0/P1 habit-learning invariants ([packs.rs](crates/tiger-core/src/packs.rs), [fast_phrases.rs](crates/tiger-core/src/fast_phrases.rs), [store.rs](crates/tiger-store/src/store.rs), [session.rs](crates/tiger-core/src/session.rs)):**
   * Extra domain dictionaries live under `data/packs/<id>/` (e.g. `data/packs/developer/` with `manifest.json`, `en.tsv`, `zh_phrases.tsv`) and are opt-in via `DecodeConfig.enabled_packs` (`Engine::list_packs` / `set_enabled_packs`, `POST /api/packs/toggle`, `tiger-cli packs`, `--pack developer` in `sentence-bench`) so the general core stays clean by default.
   * `FastPhraseTable` (`DecodeConfig.enable_fast_phrases`, default `true`; disabled in `sentence-bench`) is strictly scheme-isolated (`data/fast_phrases.tsv` 1/3/4-key for `Tiger`; `data/mohu_zrm_fast_phrases.tsv` 1/2/3/4-key for `MohuZrm`; per-code `<user_dir>` overlay + `code<TAB>-` disable), injected post-decode only on exact full-input matches (`apply_fast_phrases`), yields to full-span `CustomPhrase`, never mutates `PrefixBeamState` and never triggers freezing (a `pin_slot == 1` fast phrase clears `updated_frozen`), and is excluded from `UserStore` habit reinforcement and `pending_retype`.
   * Habit learning decays on logical committed-sentence `commit_tick` EMA (`habit_half_life_ticks`, default `10_000`) rather than wall-clock days, enforces zero passive reinforcement (only explicit disambiguation, non-Top1 picks, or retype corrections reinforce), guards single-char muscle memory (`dict_rank == 1` core chars cannot be hijacked by runaway habit boosts), namespaces `MohuZrm` code-keyed records with `mohu_zrm:` (keeping `Tiger` keys unprefixed for SQLite & `.tigersync` backward compatibility), and invalidates `PrefixReuse` caches whenever `store_revision` advances (including after `forget_user_habit` or sync import).

## Multi-agent changes

When splitting accuracy work across parallel agents, keep file ownership non-overlapping by stage:
* **LM / word cohesion / 5-gram / neural reranker:** `crates/tiger-core/src/lm.rs`, `crates/tiger-core/src/fivegram.rs`, `crates/tiger-core/src/neural.rs`
* **Dictionary tiers, fast phrases, post-filters, session FSM, and async host:** `crates/tiger-core/src/dict.rs`, `crates/tiger-core/src/fast_phrases.rs`, `crates/tiger-core/src/filter.rs`, `crates/tiger-core/src/session.rs`, `crates/tiger-core/src/pool.rs`
* **Lattice, EN/ZH gates, beam search, and freeze window:** `crates/tiger-core/src/decoder.rs`
