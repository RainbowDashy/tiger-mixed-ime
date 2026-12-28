# End-to-end decoding pipeline methodology

This document describes the architecture, scoring equations, causal error attribution, and evaluation protocol for `tiger-mixed-ime`'s decoding pipeline across `InputScheme::{Tiger, MohuZrm}` and 3-gram (`TGRDCT01` v5 `9.27 MiB` `core.tigerdict`), 5-gram (`TGRLM06` / `TGRLM05` / `TGRLM04` / `TCSKNM03`), and Stage-2 neural (`TGRNN03` `Tile4x128` `WHT-128` + `ComputeTeam` / `TGRNN02` `e4_l4` & `e8_l4` / `TGRNN01`) regimes. For Tiger / Mohu ZRM encoding rules, `FastPhraseTable`, and Scheme-A keybindings see [docs/DESIGN.md](DESIGN.md). For model training, pruning, distillation, and binary formats see [docs/TRAINING.md](TRAINING.md).

## 1. Pipeline architecture and stage ownership

```mermaid
flowchart LR
    S0["Stage 0: Input FSM & Atom Parser (session.rs)"] --> S1["Stage 1: Lexicon & Dual-Track Admission (dict.rs / lexicon.rs)"]
    S1 --> S2["Stage 2: Lattice & Word Cohesion (decoder.rs / lm.rs)"]
    S2 --> S3["Stage 3: Beam DP & Stage-1.5 Rescore (decoder.rs / fivegram.rs)"]
    S3 --> S4["Stage 4: Margin-Gated Neural Rerank (neural.rs / decoder.rs)"]
    S4 --> S5["Stage 5: Freeze Horizon & Habit Store (decoder.rs / tiger-store)"]
    S5 -. "frozen_prefix" .-> S2
    S5 -. "user_delta (< 100 ns)" .-> S3
```

| Stage | Owned files | Input -> output | Complexity / latency budget | Primary failure modes (`WaterfallStage`) |
| :--- | :--- | :--- | :--- | :--- |
| Stage 0: Input FSM and atom parser | [session.rs](../crates/tiger-core/src/session.rs) | Raw keystrokes (`a-z`, `A-Z`, `'`, `;`, `` ` ``, `/`, punct, `⌫`) -> `LatticeSegment`s, `committed_history`, scheme & fast-phrase routing | `O(L)` keystrokes (`< 5 us`); incremental atom stack | `Encode_OOV` (`skipped_oov`), boundary mis-parse |
| Stage 1: Lexicon and dual-track admission | [dict.rs](../crates/tiger-core/src/dict.rs), [lexicon.rs](../crates/tiger-core/src/lexicon.rs) | Segment key slices -> subtier-ordered `Tiger` (`DERIVED_PREFIX_TOP_CHARS = 3,500` `std` / `7,500` `2code`) or `MohuZrm` (`YY`/`YYX`/`YYXX` reading-prior + `cruise_only_prefix`) `DictEntry` buckets + English lexicon spans (`min_en_auto_len = 3`) | `O(1)` hash lookup per span (`len <= 4` ZH, `len >= 3` EN); slot caps `(36, 12, 8)` (`Tiger`) or `(64, 16, 10)` / `(64, 0, 0)` (`MohuZrm`) | `DictOrGateMiss`, `SlotCapMiss` |
| Stage 2: Lattice construction and word cohesion | [decoder.rs](../crates/tiger-core/src/decoder.rs), [lm.rs](../crates/tiger-core/src/lm.rs) | Admitted entries + `frozen_prefix` -> DAG `edges_by_start` / `tail_edges_by_start` with channel priors (`tier_delta`, `nin_demotion`, `rank_penalty`, `cs_delta`), monotonic `W` cohesion (plus opt-in domain packs under `data/packs/developer/`), `O(1)` 2-char + internal 3/4-char `pair_cohesion` index, and `2code` 4-key (`2+2`) `EdgePayload::ZhCompound2` bridges (`build_compound2_index` / `make_mohu_zrm_compound2_index`) | `O(L * slot_cap)` edge emission; single-pass DAG build | `DictOrGateMiss`, `SlotCapMiss`, `FreezeLockMiss` |
| Stage 3: Beam DP, state recombination, and Stage-1.5 rescore | [decoder.rs](../crates/tiger-core/src/decoder.rs), [fivegram.rs](../crates/tiger-core/src/fivegram.rs) | Lattice DAG + per-`ArenaNode` hoisted `resolve_ctx` (`TGRLM06` `100%` `G_2` closure + `lvl 0` bigram-miss early exit) + `FivegramProbCache` + `96`-char `committed_history` `Cache-LM` -> `final_nodes` (`fast_preedit` narrow preview `6..=12`; Tiger full `48` `3g std` / `64` `3g 2code` / `48` `5g std` / `112` `5g 2code` with `pos <= 10 => 192`, `pos <= 16 => 144` funnel; MohuZrm `80 / 128 / 96 / 160` with `256 / 208` funnel + Floyd max-heap lazy Top-K lookahead) -> Stage-1.5 EOS, char-isolation, and partition rescore -> `unique_hyps` | `O(L * B * slot_cap)`; uncontended `key_p50 = 0.112–0.125 ms` (`std`), `0.656–1.014 ms` (`2code`); 4-char `fg_hist` key (`state_cap = 36` for `5g 2code` at `span_count >= 5`) | `BeamPruneMiss`, `RerankPoolTruncMiss`, `ModelRankMiss` (Stage-1) |
| Stage 4: Margin-gated neural reranking | [neural.rs](../crates/tiger-core/src/neural.rs), [decoder.rs](../crates/tiger-core/src/decoder.rs), [pool.rs](../crates/tiger-core/src/pool.rs) | Stage-1 `Top-5`/`Top-8` (`5g`/`3g` `std`) or `Top-32` (`is_neural_2code_regime`: `2code` / majority-2-key multi-char `MohuZrm`) + `committed_history` -> backoff-aware margin gate (`s1_model_gap < eff_gate`, `bo_boost_mult`, `top0_isolated_2char_w`), guard-filtered (`ni_to_nin` on Tiger, isolated 4-key 2-char compound, symmetric `<unk>` CJK, and `en_auto_signature` on `TGRNN01`), prefix-tree `272 B` `Tile4x128` (`IS_FIRST`) multi-arch SIMD (`sdot.4s`/`vpmaddwd`/`simd128`) + `WHT-128` rotation (`TGRNN03`) or `4x16` FMA3/NEON GEMM (`TGRNN02`) + `ComputeTeam` row-block parallelism (`TIGER_NEURAL_THREADS`) + 2-stage async KV-Trie slabs + streaming `Exact-Z` -> reranked `unique_hyps` | `0 us` on margin skip; `key_p99 = 18.09 ms` (`std`) / `47.26 ms` (`2code`) sync with `TGRNN03-10L`; `AsyncEngineHost` interactive `fast_p99 = 0.132 ms`; 2-slot LRU `FullCachePool`, Join/takeover/odd-key exemption | `NeuralFlipRegression`, `NeuralGateBlock`, `NeuralGuardBlock`, `NeuralSnlmApproxMiss`, `ModelRankMiss` (Stage-2) |
| Stage 5: Freeze horizon, fast phrases, filters, and habit store | [decoder.rs](../crates/tiger-core/src/decoder.rs), [fast_phrases.rs](../crates/tiger-core/src/fast_phrases.rs), [filter.rs](../crates/tiger-core/src/filter.rs), [store.rs](../crates/tiger-store/src/store.rs) | `untruncated_stage1_frozen` (all `scored_finals`) intersected with post-Stage-2 `unique_hyps` -> `updated_frozen` (`freeze_horizon_keys = 8` Tiger `std` / `12` Tiger `2code` & `MohuZrm`) -> post-decode `apply_fast_phrases` (`SpanKind::FastPhrase`) & `apply_post_filters` (`traditional_output`) + commit/`⌫` feedback -> `SQLite WAL` / `RwLock` habit deltas (`mohu_zrm:` namespaced for MohuZrm) | Zero-alloc pre-truncation scan + `O(K * \|spans\|)` post-Stage-2 unanimity; `< 100 ns` hot-cache read | `FreezeLockMiss`, habit drift or over-suppression |

## 2. Causal waterfall error attribution (`sentence-bench --waterfall`)

Every Top-1 sentence miss is attributed to one mutually exclusive causal stage by `Engine::diagnose_waterfall` ([lib.rs](../crates/tiger-core/src/lib.rs)) and `diagnose_waterfall_segments` ([decoder.rs](../crates/tiger-core/src/decoder.rs)). Pre-lattice encoding failures are counted in `encode_oov_skipped`; post-encode misses cascade through 11 `WaterfallStage` variants in causal order:

| # | Stage | Counterfactual criterion |
| :---: | :--- | :--- |
| 1 | `Encode_OOV` | Sentence cannot be encoded to Tiger keystrokes (`skipped_oov`, pre-lattice). |
| 2 | `DictOrGateMiss` | Target cannot be rendered even in the untruncated active lattice (`slot_caps = usize::MAX`), such as `DERIVED_PREFIX_TOP_CHARS` cutoff, OOV English word, or `EngAuto` gate. |
| 3 | `SlotCapMiss` | Target exists in the untruncated lattice (`usize::MAX`) but disappears under active scheme slot caps (`(36, 12, 8)` for `Tiger`; `(64, 16, 10)` or `(64, 0, 0)` for `MohuZrm`). |
| 4 | `FreezeLockMiss` | Target exists in the capped lattice and either wins unfrozen (`freeze_horizon_keys = usize::MAX / 2`) or was killed by a contradictory live `frozen_prefix` while surviving unfrozen `final_nodes`. |
| 5 | `BeamPruneMiss` | Target survives the capped lattice and live freeze, but is pruned out of Stage-1 `final_nodes` during left-to-right `run_beam_dp`. |
| 6 | `RerankPoolTruncMiss` | *(Neural mounted)* Target survives Stage-1 `final_nodes`, but ranks outside Stage-2's `Top-5`/`Top-8` (`std`) / `Top-32` (`is_neural_2code_regime`) rerank pool (or outside the Stage-1 score envelope). |
| 7 | `NeuralFlipRegression` | *(Neural mounted)* Stage-1 ranked target `#1`, and Stage-2 neural reranking flipped `#1` to a non-matching candidate. |
| 8 | `NeuralGateBlock` | *(Neural mounted)* Target is in Stage-1 `2..=K`, skipped by `eff_gate`, and reranking with `gate_tau = inf` promotes target to `#1`. |
| 9 | `NeuralGuardBlock` | *(Neural mounted)* Target is in Stage-1 `2..=K`, excluded by `en_auto_signature` (`TGRNN01`), `ni_to_nin`, or symmetric `<unk>` CJK guard, and relaxing both `eff_gate` and guards promotes target to `#1`. |
| 10 | `NeuralSnlmApproxMiss` | *(Neural mounted)* Target is in Stage-2 `Top-K`, linear SNLM `pred_log_z` fails, and exact vocabulary `log Z` (`exact_log_z = true`, `gate_tau = inf`) promotes target to `#1`. |
| 11 | `HomocodeSymmetryTie` / `ModelRankMiss` | Terminal in-pool ranking buckets: `HomocodeSymmetryTie` if `#1` vs target is a single-char symmetric homocode (`{你, 您}`, `{他, 她, 它}`, `{的, 地, 得}`, `{那, 哪}`) or final score deficit `<= 0.15` nats; otherwise `ModelRankMiss`. |

```bash
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-tgrlm06-max.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen3-tgrnn03-10l.tgrnn --code-mode 2code \
  --corpus benchmarks/external/chime_holdout.tsv --waterfall --json
```

> [!IMPORTANT]
> Never tune a downstream stage to mask an upstream waterfall miss, and never tune unigram or tier weights against `HomocodeSymmetryTie` or Bayes-floor ties.

### Table 2A: `chime_holdout.tsv` (`N = 1,010`) standard and `2code` waterfall

Measured under the default `NOLEARN` baseline (`enable_user_learning = false`, `enable_fast_phrases = false`). `DictOrGateMiss` and `SlotCapMiss` are `0` across every row and omitted. `TGRLM06-Max` rows were measured on `TGRDCT01` v5 (`9.27 MiB`, matching [README.md](../README.md) and [docs/TRAINING.md](TRAINING.md)); older `3-gram` (`96.53%`), `TGRLM04`, and `6L`/`8L`/`28L` rows are historical pre-v5 attribution references retained for cross-generation comparison. `key_p50` reports single-core uncontended median keystroke latency; rows marked `--fast-seq` evaluate single-shot unfrozen `Session::handle_sequence_fast` for batch waterfall attribution (in default per-keystroke interactive evaluation with the 12-key `freeze_horizon`, `TGRLM04-Max + 8L` `2code` reached `94.46%` = `954/1010`, `98.71%` Hit@5, `key_p50 = 0.73 ms`).

| Regime (`mode`) | Top-1 (`hits/N`) | Errs | `key_p50` | `frz%` | `esc%` (`+resc/-reg`) | `Freeze` | `BeamPrune` | `PoolTrunc` | `FlipReg` | `GateBlk` | `GuardBlk` | `SnlmApp` | `HomoTie` | `ModelRank` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3-gram` (`std`) | `96.53%` (`975/1010`) | `35` | `0.12 ms` | `88.5%` | n/a | `1` | `3` | `0` | `0` | `0` | `0` | `0` | `7` | `24` |
| `3-gram + 6L` (`std`) | `98.51%` (`995/1010`) | `15` | `0.44 ms` | `84.2%` | `15.9%` (`+21/-0`) | `0` | `3` | `0` | `0` | `0` | `0` | `1` | `0` | `11` |
| `3-gram + 8L` (`std`) | `98.81%` (`998/1010`) | `12` | `0.33 ms` | `84.5%` | `33.9%` (`+25/-1`) | `0` | `3` | `0` | `1` | `0` | `0` | `0` | `0` | `8` |
| `TGRLM06-Max` (`26.9 MiB`, `std`) | `98.12%` (`991/1010`) | `19` | `0.112 ms` | `85.25%` | n/a | `1` | `0` | `0` | `0` | `0` | `0` | `0` | `1` | `17` |
| `TGRLM04` (`37.8 MB`, `std`) | `98.51%` (`995/1010`) | `15` | `0.17 ms` | `87.6%` | n/a | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `3` | `12` |
| `TGRLM04 + 6L` (`std`) | `98.81%` (`998/1010`) | `12` | `0.55 ms` | `87.4%` | `11.4%` (`+6/-2`) | `0` | `0` | `0` | `2` | `0` | `0` | `0` | `1` | `9` |
| `TGRLM04 + 8L` (`std`) | `99.11%` (`1001/1010`) | `9` | `0.23 ms` | `87.6%` | `15.5%` (`+6/-0`) | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `9` |
| `TGRLM04 + 28L` (`std`) | `99.70%` (`1007/1010`) | `3` | `--fast-seq` | n/a | `36.9%` (`+12/-0`) | `0` | `0` | `0` | `0` | `1` | `0` | `0` | `0` | `2` |
| `TGRLM04-Max + 28L` (`std`) | `99.50%` (`1005/1010`) | `5` | `--fast-seq` | n/a | `26.0%` (`+11/-1`) | `0` | `0` | `0` | `1` | `1` | `0` | `0` | `1` | `2` |
| `387 MB + 6L` (`std`) | `99.70%` (`1007/1010`) | `3` | `1.78 ms` | `88.8%` | `4.1%` (`+1/-1`) | `0` | `0` | `0` | `1` | `0` | `0` | `0` | `1` | `1` |
| `3-gram` (`2code`) | `71.29%` (`720/1010`) | `290` | `0.92 ms` | `49.1%` | n/a | `2` | `96` | `0` | `0` | `0` | `0` | `0` | `22` | `170` |
| `3-gram + 6L` (`2code`) | `80.40%` (`812/1010`) | `198` | `2.06 ms` | `42.0%` | `63.6%` (`+101/-10`) | `1` | `97` | `0` | `10` | `3` | `0` | `4` | `8` | `75` |
| `3-gram + 8L` (`2code`) | `85.74%` (`866/1010`) | `144` | `10.23 ms` | `42.5%` | `80.1%` (`+148/-3`) | `1` | `96` | `0` | `3` | `0` | `2` | `0` | `1` | `41` |
| `3-gram + 28L` (`2code`) | `88.12%` (`890/1010`) | `120` | `--fast-seq` | n/a | `94.4%` (`+172/-4`) | `0` | `96` | `0` | `4` | `0` | `2` | `0` | `2` | `16` |
| `TGRLM06-Max` (`26.9 MiB`, `2code`) | `84.85%` (`857/1010`) | `153` | `0.975 ms` | `59.50%` | n/a | `2` | `8` | `0` | `0` | `0` | `0` | `0` | `13` | `130` |
| `TGRLM06-Max + TGRNN03-20L` (`2code`, `--fast-seq`) | `95.74%` (`967/1010`) | `43` | `--fast-seq` | `48.81%` | `60.4%` (`+113/-3`) | `1` | `8` | `6` | `3` | `1` | `0` | `0` | `1` | `23` |
| `TGRLM04` (`2code`) | `86.24%` (`871/1010`) | `139` | `1.67 ms` | `62.5%` | n/a | `1` | `17` | `0` | `0` | `0` | `0` | `0` | `16` | `105` |
| `TGRLM04 + 6L` (`2code`) | `90.79%` (`917/1010`) | `93` | `3.08 ms` | `60.7%` | `38.3%` (`+57/-11`) | `1` | `17` | `1` | `11` | `0` | `0` | `0` | `4` | `59` |
| `TGRLM04 + 8L` (`2code`) | `92.87%` (`938/1010`) | `72` | `1.96 ms` | `61.5%` | `35.6%` (`+75/-8`) | `1` | `17` | `1` | `8` | `2` | `0` | `1` | `5` | `37` |
| `TGRLM04 + 28L` (`2code`) | `96.34%` (`973/1010`) | `37` | `--fast-seq` | n/a | `75.5%` (`+107/-2`) | `0` | `17` | `1` | `2` | `0` | `0` | `0` | `0` | `17` |
| `TGRLM04-Max` (`138 MB`, `2code`) | `88.91%` (`898/1010`) | `112` | `--fast-seq` | n/a | n/a | `0` | `10` | `0` | `0` | `0` | `0` | `0` | `5` | `97` |
| `TGRLM04-Max + 8L` (`2code`, `--fast-seq`; `94.46%` `954/1010` interactive) | `94.26%` (`952/1010`) | `58` | `--fast-seq` (`0.73 ms` sync) | n/a | `34.8%` (`+59/-5`) | `0` | `10` | `1` | `5` | `1` | `0` | `2` | `2` | `37` |
| `TGRLM04-Max + 16L` (`2code`) | `95.45%` (`964/1010`) | `46` | `--fast-seq` | n/a | `66.4%` (`+71/-4`) | `0` | `10` | `1` | `4` | `0` | `0` | `0` | `0` | `31` |
| `TGRLM04-Max + 28L` (`2code`) | `97.13%` (`981/1010`) | `29` | `--fast-seq` | n/a | `66.4%` (`+85/-1`) | `0` | `10` | `1` | `1` | `0` | `0` | `0` | `1` | `16` |
| `TGRLM04-Max + 28L` (`2code`, `ctx`) | `97.62%` (`986/1010`) | `24` | `--fast-seq` | n/a | `67.0%` (`+86/-0`) | `0` | `10` | `1` | `0` | `0` | `0` | `0` | `1` | `12` |
| `387 MB + 6L` (`2code`) | `95.64%` (`966/1010`) | `44` | `6.88 ms` | `71.0%` | `18.7%` (`+26/-10`) | `0` | `3` | `0` | `10` | `0` | `0` | `0` | `2` | `29` |

### Table 2B: Cross-suite `standard` attribution and 4-way teacher ceilings

The 4-way teacher ceiling combines `Qwen3-14B + Qwen3.5-9B + Gemma4-12B + MiniCPM5-2B` over Stage-1 `Top-8` candidates ([tools/colab_eval_teacher_ceiling.py](../tools/colab_eval_teacher_ceiling.py)).

| Suite (`N`) | Regime | Top-1 | `esc%` (`+resc/-reg`) | `Freeze` | `FlipReg` | `SnlmApp` | `HomoTie` | `ModelRank` | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `wanxiang_suite` (`399`) | `3-gram` | `95.99%` | n/a | `0` | `0` | `0` | `3` | `13` | `100%` Hit@5 |
| `wanxiang_suite` (`399`) | `3-gram + 6L` | `98.75%` | `15.3%` (`+11/-0`) | `0` | `0` | `0` | `1` | `4` | `100%` Hit@5 |
| `wanxiang_suite` (`399`) | `3-gram + 8L` | `99.50%` | `32.8%` (`+14/-0`) | `0` | `0` | `0` | `0` | `2` | `100%` Hit@5, `99.92%` char |
| `wanxiang_suite` (`399`) | `TGRLM04 + 6L` | `98.25%` | `17.3%` (`+10/-0`) | `1` | `0` | `0` | `1` | `5` | `99.75%` Hit@5 |
| `wanxiang_suite` (`399`) | `TGRLM04 + 8L` | `98.50%` | `20.6%` (`+11/-0`) | `1` | `0` | `0` | `0` | `5` | `99.75%` Hit@5, `99.88%` char |
| `wanxiang_suite` (`399`) | `387 MB + 6L` | `98.75%` | `7.5%` (`+1/-2`) | `0` | `2` | `0` | `0` | `3` | `100%` Hit@5 |
| `wanxiang_suite` (`399`) | *4-way teacher ceiling* | *`100.00%`* | *`33.8%`* | *`0`* | *`0`* | *`0`* | *`0`* | *`0`* | |
| `hufu_100` (`99`) | `3-gram` | `91.92%` | n/a | `0` | `0` | `0` | `2` | `6` | `100%` Hit@5 |
| `hufu_100` (`99`) | `3-gram + 6L` | `96.97%` | `25.3%` (`+5/-0`) | `0` | `0` | `0` | `0` | `3` | `100%` Hit@5 |
| `hufu_100` (`99`) | `3-gram + 8L` | `96.97%` | `54.5%` (`+6/-1`) | `0` | `1` | `0` | `0` | `2` | `100%` Hit@5, `99.78%` char |
| `hufu_100` (`99`) | `TGRLM04 + 6L` | `95.96%` | `29.3%` (`+3/-1`) | `0` | `1` | `0` | `0` | `3` | `100%` Hit@5 |
| `hufu_100` (`99`) | `TGRLM04 + 8L` | `97.98%` | `33.3%` (`+4/-0`) | `0` | `0` | `0` | `0` | `2` | `100%` Hit@5, `99.89%` char |
| `hufu_100` (`99`) | `387 MB + 6L` | `97.98%` | `12.1%` (`+0/-0`) | `0` | `0` | `0` | `0` | `2` | `100%` Hit@5 |
| `hufu_100` (`99`) | *4-way teacher ceiling* | *`98.99%`* | n/a | *`0`* | *`0`* | *`0`* | *`1`* | *`0`* | *`1` Bayes-floor tie* |
| `sentences_suite` (`91`) | `3-gram` | `93.41%` | n/a | `0` | `0` | `0` | `1` | `5` | `94.51%` no-case |
| `sentences_suite` (`91`) | `3-gram + 8L` | `97.80%` | `52.7%` (`+4/-0`) | `0` | `0` | `0` | `0` | `2` | `98.90%` no-case, `99.89%` char |
| `sentences_suite` (`91`) | `TGRLM04 + 8L` | `97.80%` | `22.0%` (`+2/-0`) | `0` | `0` | `0` | `0` | `2` | `98.90%` no-case, `99.89%` char |

### Empirical takeaways

1. Standard `(36, 12, 8)` slot caps and `3,500 / 7,500` derived-prefix cutoffs drop zero ground-truth sentences across all holdout suites (`DictOrGateMiss = 0`, `SlotCapMiss = 0`). Widening `slot_cap` adds keystroke latency for zero recall gain.
2. Intersecting `untruncated_stage1_frozen` with post-Stage-2 `collect_unanimous_frozen` keeps `FreezeLockMiss = 0` on `chime_std` across all 5-gram and neural regimes. `TGRLM04 + 8L` reaches `99.11%` (`1001/1010`, `100.00%` Hit@5, `99.89%` char acc, `+6/-0`) with every upstream, guard, and tie bucket at `0`.
3. Zero-distortion 4-key (`2+2`) `ZhCompound2` bridges lift pure Stage-1 `TGRLM04` (`--no-neural`) on `chime_holdout` `2code` from `85.45%` to `86.24%` (`97.13%` Hit@5) and eliminate `BeamPruneMiss` (`0/1258`, `100.00%` Hit@5) on `chime_dev` `2code`. Across `3g -> TGRLM04 -> TGRLM04-Max -> 387 MB` on `chime_holdout` `2code`, `BeamPruneMiss` drops `96 -> 17 -> 10 -> 3`, while widening the `2code` Stage-2 pool (from `Top-24` in historical `TGRLM04` runs to `Top-32` currently) holds `RerankPoolTruncMiss` low.
4. Compared with `Tiger-Micro-6L`, `Tiger-Qwen-BPE-8L` lifts `3-gram` `2code` by `+5.34pp` (`80.40% -> 85.74%`, `+148/-3`) and `TGRLM04` `2code` by `+2.08pp` (`90.79% -> 92.87%`), while intact-width `Tiger-Qwen3-0.6B-28L` with `TGRLM04-Max` reaches `97.13%` (`97.62%` with `--respect-left-ctx`).

## 3. Unified orthogonal log-linear scoring formulation

The decoder separates every hypothesis score into mutually orthogonal terms across Stage-1 beam DP, Stage-1.5 rescoring, and Stage-2 neural reranking:

1. In Stage-1 beam (`extend_node`), `ZhLm` returns a `ZhStepBreakdown` separating `pure_lm1_score` from segmentation and cohesion adjustments (`seg_delta`, `matched_word_w`, `matched_order`, `hist_depth`). Each beam node tracks `score`, `pure_lm1_score`, and `user_score` independently (`total_span_score = pure_lm1_score + seg_delta + tier_delta + rank_penalty + cs_delta + char_rew + user_delta`).
2. In Stage-1.5 rescore (`run_beam_dp`), EOS log-probability (`0.65 * eos_ln_prob_5g` in `5g`; `0.45 * eos_ln_prob_3g` in `3g`) enters `pure_lm1_score`, while `-char_isolation_penalty` (plus `0.65 * nbest_partition_adjustment` in `3g`) enters $S_{\text{seg}}(Y)$.
3. In Stage-2 neural fusion (`maybe_rerank_with_neural_with_opts`), the decoder recovers $S_{\text{chan}} + S_{\text{seg}} = (\text{score} - \text{user\_score}) - \text{pure\_lm1\_score}$ (fixed $\beta_{\text{seg}} = 1.0$), scores eligible candidates via `TGRNN03`, `TGRNN02`, or `TGRNN01`, evaluates the convex score, and shifts fused scores by `stage1_max - fused_max`:

$$S(Y, \pi \mid X, H) = S_{\text{chan}}(\pi \mid X) + S_{\text{seg}}(Y) + (1 - \lambda)\,\big(S_{\text{lm1}}(Y \mid H) + \alpha\,S_{\text{lm2}}(Y \mid H)\big) + \gamma\,L_{\text{unit}}(Y) + w_{\text{eos}}\,\ln P_{\text{lm2}}(\text{eos} \mid H, Y) + S_{\text{user}}(Y, \pi \mid H)$$

| Term | Role | Concrete Rust source |
| :--- | :--- | :--- |
| $S_{\text{chan}}(\pi \mid X)$ | Input channel log-prior $\ln P(X \mid Y, \pi)$ | `tier_delta + nin_demotion + rank_penalty + cs_delta + char_rew` |
| $S_{\text{seg}}(Y)$ | Word-boundary and isolation regularizers (`beta_seg = 1.0`) | `ZhStepBreakdown.seg_delta` (monotonic `W` backoff rescue), `-char_isolation_penalty`, `nbest_partition_adjustment` |
| $S_{\text{lm1}}(Y \mid H)$ | Stage-1 n-gram LM + Stage-1.5 EOS | `BeamHyp.pure_lm1_score` (`score_zh_5g` / `score_zh_char` + `eos_ln_prob_{5g,3g}`) |
| $S_{\text{lm2}}(Y \mid H)$ | Stage-2 neural conditional log-prob (with character-normalized `bos_char_scale_{3g,5g}` on `TGRNN03` or `bos_first_tok_scale` on `TGRNN02` when `committed_history` is empty) | `TGRNN03` / `TGRNN02` / `TGRNN01` `cand_ll` (+ `eos_lp` with $w_{\text{eos}}$) |
| $\gamma\,L_{\text{unit}}(Y)$ | SNLM length-bias compensation (`char_gamma = 0.0` on `TGRNN03` `Exact-Z` headers) | `0.0` (`TGRNN03` default; CJK+ASCII word count if overridden), `char_gamma * nn.count_candidate_tokens` (`TGRNN02`), or `char_gamma * cjk_len` (`TGRNN01`) |
| $S_{\text{user}}(Y, \pi \mid H)$ | Online personal habits, live entities, and `Cache-LM` | `BeamHyp.user_score` (`query_span_delta_at`, `query_bigram_bonus`, `paired_correction_delta`, `live_entities`, `committed_history` `Cache-LM`) |

`TinyTransformerLm` parses independent 4-regime fusion tuples `[3g_std, 3g_2code, 5g_std, 5g_2code]` (`TGRNN03` bytes `64..88`, `120..168`, `204..228`) along with per-regime character-normalized BOS scales `bos_char_scale_3g` (bytes `200..204`) and `bos_char_scale_5g` (bytes `228..232`), scaling the first non-EOS token on empty history by $1 - (1 - s_{\text{bos}}) / c_{\text{first}}$ where $c_{\text{first}}$ is the token's character count (`TGRNN02` shares `3g`, `5g`, and `5g_2code` plus `bos_first_tok_scale`). All parameters can be overridden via `TIGER_NEURAL_{ALPHA,EOS_W,GATE,LAMBDA,GAMMA,BO_GATE,BOS_SCALE,EXACT_Z,THREADS}` or `sentence-bench --neural-{alpha,eos-w,gate,lambda,gamma,bo-gate}`.

### Five orthogonality invariants

1. `tier_delta`, `rank_penalty`, `cs_delta`, and $S_{\text{seg}}(Y)$ sit outside $(1 - \lambda)$ with fixed $\beta_{\text{seg}} = 1.0$ so Stage-2 LM interpolation preserves input-channel priors and word-boundary structure.
2. Stage-2 scales `pure_lm1_score` by $(1 - \lambda)$ alongside $\alpha\,S_{\text{lm2}}$, preventing unigram double-counting and limiting `NeuralFlipRegression` on rare compounds.
3. `TGRNN03` mandates `Exact-Z` with header `char_gamma = 0.0` (zero SNLM length drift; explicit `--neural-gamma` overrides count CJK chars + ASCII words), while `TGRNN02` uses per-BPE-token counts (`nn.count_candidate_tokens`) and `TGRNN01` uses CJK character counts to offset `SNLM` `pred_log_z` drift.
4. Secondary phrase tables merged into `words_short` map onto `zh_lm.tsv`'s monotonic `W` curve, scale smoothly by `(hist_depth - matched_order)` under 5-gram backoff (`step_ln_prob_with_order` caps `W <= 0.60` when `matched_order >= 4`), and avoid overlapping double-counts in beam DP.
5. Both `UserStore` habit deltas and the rolling `96`-char `committed_history` `Cache-LM` bonus sit inside `BeamHyp.user_score`, excluded from `s1_model_gap` and added back after convex LM fusion.

## 4. Stage-by-stage architecture rules

### Stages 1 and 2: Lexicon, dual-scheme admission, dual-track ZH/EN, and compound lookahead

- Keep `min_en_auto_len = 3` and the 3-letter all-caps acronym guard active.
- Under `InputScheme::Tiger`, on 2-key `jx` under 5-gram, `decoder.rs` applies `-11.50` `nin_demotion` (`-2.40` under 3-gram) to derived 2-prefix `您` (`jxy`/`jxyh`), keeping explicit 2-code `你` ahead without affecting explicit 3/4-code `jxy`/`jxyh`. In the `2code` beam pass, `Primary2` entries outside standard `3,500` derived prefixes carry `-0.55`, and standalone `total_keys == 2` demotes non-explicit derived `Primary2` by `-2.20`.
- Under `InputScheme::MohuZrm` (`data/mohu_zrm.dict.yaml`), 4-code `YYXX` entries derive `YY`/`YYX`/`YYXX` with reading-prior weights and mark rare/archaic secondary readings (`weight == 0 || (weight <= 1 && char_max_w >= 1000)`) as `cruise_only_prefix` so bare 2-key spans do not hijack common words while 3/4-key `YYX`/`YYXX` remain directly reachable; slot caps widen to `(64, 16, 10)` (`(64, 0, 0)` in `2code`) and the default freeze horizon widens from `8` to `12` keys.
- `ZhLm` indexes `O(1)` 2-character compound cohesion (`pair_cohesion`, `max_pair_cohesion_first`) for `W >= 1.5` 2-char words and internal pairs `(key[1], key[2])` and `(key[2], key[3])` of 3/4-char `W` compounds at `0.70 * w >= 0.85`. During `2code` or `MohuZrm` pruning, `prune_nodes_into` runs `O(N)` Floyd binary max-heapify with lazy top-K extraction ranked by `score + (scale * (w - floor_w) - 0.04 * ln_rank(rk)).clamp(0.0, max_la)` (`(1.15, 0.55, 2.60)` in `2code`; `(0.28, 0.90, 0.85)` in non-`2code` `MohuZrm`, querying both `lm` and `pack_overlay` for `w >= 0.85`) without mutating `ArenaNode.score`, and incremental DP cache reuse rolls back by `effective_reuse = common_keys.saturating_sub(2)` so incremental and cold `2code` decoding stay bit-consistent.
- At load time, `ZhLm::build_compound2_index(&dict)` indexes 2-char CJK words (`W >= 1.05`; opt-in ML/systems compounds live in `data/packs/developer/`) where at least one character has active 2-code `dict_rank >= 3`, retaining up to `6` entries per 4-byte `[u8; 4]` key (`MAX_SLOT_RANK = 36`) for `Tiger` — and `make_mohu_zrm_compound2_index` retains up to `10` per key (`MAX_SLOT_RANK = 96`) for `MohuZrm` — sorted by `w + 0.25 * (u(c1) + u(c2)) + rp1 + rp2` (`rp = 0.0` on `Tiger`). `decoder.rs` emits `EdgePayload::ZhCompound2` strictly in the internal `2code` beam pass (`env.two_code_pass && slen == 4`), stepping both characters sequentially through `eval_zh_step` (`< 1e-12` score parity with two 2-key `EdgePayload::Zh` edges), applying `hash_span_step` twice for `seen_hashes` deduplication, and expanding transparently into two 2-key spans in `materialize_spans`, `untruncated_stage1_frozen`, and `matches_frozen`.

### Stages 3, 4, and 5: Beam funnel, Cache-LM, parallel BPE reranking, async runtime, fast phrases, and freeze safety

- `prune_nodes_into` keys 5-gram diversity on all 4 `fg_hist` codepoints (widening `state_cap` to `36` once `has_fg && is_2code && fg_len >= 4 && span_count >= 5`) so 4-character bridges (`V + 了 + 一 + 个`) do not merge distinct prefixes. Base beam widths are: `fast_preedit` narrow preview (`clamp(8, 12)` `5g 2code`, `clamp(6, 8)` `5g std` / `3g 2code`, `min(6)` `3g std`); `Tiger` full (`48` `3g std` [min 12], `64` `3g 2code`, `48` `5g std`, `112` `5g 2code`, tapering on `2code` via `pos <= 10 => min(192)`, `pos <= 16 => min(144)`); and `MohuZrm` full (`80 / 128 / 96 / 160`, tapering on `2code` via `pos <= 10 => min(256)`, `pos <= 16 => min(208)`). Before expanding a beam node's outgoing CJK edges, `decoder.rs` hoists `FivegramLm::resolve_ctx` once per `ArenaNode` so sibling candidate lookups reuse pre-decoded CSR ranges and backoff sums; under `TGRLM06`, `100%` `G_2`-root bigram closure also enables an immediate `lvl 0` bigram-miss early exit without probing `lvl 1..=3` bitpacked `succ_targets`.
- `populate_context_cache_bigrams` indexes non-function CJK bigrams from the last `96` committed characters and awards `+1.05` nats per distinct matching bigram (capped at `2.00`), isolated in `BeamHyp.user_score`.
- Stage-2 checks `s1_model_gap < eff_gate`. On 5-gram diverging spans between `#1` and `#2` without lexical anchoring (`matched_word_w < 1.2`), `compute_stage2_bo_boost_mult` returns `1.0` when `is_bos_initial || matched_order <= 2` and `0.5` when `hist_depth >= 3 && matched_order == 3`, widening `eff_gate` by `+bo_boost_mult * eff_bo_boost` (`1.25` fallback in `2code` when header `bo_gate == 0.0`). `compute_top0_isolated_2char_w` guards isolated empty-history 4-key 2-char compounds (`w0 >= 0.72`). Both `bo_boost_mult` and `top0_isolated_2char_w` are emitted in `sentence-bench --dump-nbest` JSONL records so offline 5-fold CV calibration mirrors live Rust gating exactly. Across all neural formats (`TGRNN03` / `TGRNN02` / `TGRNN01`), `neural_rerank_k_cap` widens the rerank pool to `Top-32` (`top_k.max(32)`) whenever `is_neural_2code_regime` holds (`2code` pass, 3+ 2-key BPE Tiger utterances, or multi-char `MohuZrm` utterances with `>= 50%` 2-key ZH spans; single-char empty-history or majority-3/4-code `MohuZrm` utterances stay at `Top-5`/`Top-8`). Under `TGRNN03` / `TGRNN02` (`nn.is_bpe()`), Stage-2 applies a Stage-1 tail-gap envelope (`3.6..=5.5` nats in `5g std`, `5.5` in `3g std`, `10.5` in `is_2code`) and unlocks `en_auto_signature`. All formats enforce `jx:你 -> 您` (under `Tiger`), isolated 4-key 2-char compound, and symmetric `<unk>` CJK guards.
- `forward_prefix_tree` deduplicates candidates into a prefix tree and reuses cached causal `(K, V, h_final, exact_log_z)` states via `NeuralKvTrie`, with 2-stage async slab reservation and RAII rollback (`ASYNC_SLAB_SPLIT_MIN_DELTA = 24`, `SlabReservationGuard`) so cancelled background decodes commit Slab 0 safely for subsequent foreground reuse. On native targets, a resident `ComputeTeam` thread pool (`TIGER_NEURAL_THREADS`, default `1..=4` for `d_model < 1024` and `1..=6` for `d_model >= 1024`, wired with `set_worker_thread_init` QoS hooks) parallelizes row-block matmuls and streaming `Exact-Z` scoring while preserving bit-exact single-thread parity. Under `TGRNN03`, every linear layer and tied embedding packs `272 B` `[4 x 128]` `Tile4x128` signed 4-bit + `f16` tiles evaluated by const-generic `IS_FIRST` hoisted-L1 multi-arch SIMD kernels (`aarch64` `sdot.4s`, `x86_64` `vpmaddwd`, `wasm32` `simd128`), and `FLAG_WHT128_WDOWN` applies an in-place `fwht128_in_place` post-SwiGLU rotation matched to offline-rotated `w_down` weights to suppress activation outliers before 4-bit quantization. Under `TGRNN02` / `TGRNN01`, `forward_prefix_tree` runs `fma_4x16_kernel` / `fma_4x8_kernel` / `fma_4x4_kernel` and pure-integer `4x4` (`dot_u4_i16_4x4`, `dot_i8_i16_4x4`) microkernels. Models with `FLAG_EXACT_LOG_Z = 1 << 5` (mandatory on `TGRNN03` `arch_flags = 439`, optional on `TGRNN02` `63`/`127`) evaluate streaming `logsumexp` over non-history prefix-tree nodes (`MAX_HIST_TOKENS = 24`) without `[V, M]` heap allocation.
- `AsyncEngineHost` ([pool.rs](../crates/tiger-core/src/pool.rs)) enforces leaf-only non-nested metadata locks (`sessions`, `live_context`, `refined_ready`, `queue`, `full_cache_pool`, per-session `full_slot`), maintains split `key_gen` / `worker_cancel_gen` (`NeuralCancelToken`) / `last_polled_gen` atomics and a bounded 2-slot LRU `FullCachePool` (sharing `NeuralKvTrie` + `PrefixBeamState` across foreground/background handoffs while `Session` splits `fast_cache` / `decode_cache` / `refined_exact_cache`), and schedules Stage-2 refinement on a single latest-wins worker. `process_key_fast` returns narrow-beam Stage-1 candidates immediately on preedit edits (`neural_pending = true`), exempts odd-key `IncompleteTail` edits from cancelling prior even-key warming, lets same-generation commits Join an in-flight worker without cancellation (and cross-generation commits take over the pooled cache), and guarantees Stage-2 top-1 parity on `Space`, page-0 `SelectCandidate { index: 1 }`, and punctuation auto-commit while preserving Stage-1 WYSIWYG on `page_index > 0 || index > 1`.
- `run_beam_dp` computes zero-allocation `untruncated_stage1_frozen` across all `scored_finals` before Top-K truncation and intersects it with post-Stage-2 `collect_unanimous_frozen`. Spans of kind `SpanKind::IncompleteTail` or `EngAuto` are never frozen. After decoding and freeze updates, `apply_fast_phrases` injects scheme-isolated exact full-input `SpanKind::FastPhrase` entries (`data/fast_phrases.tsv` for `Tiger`; `data/mohu_zrm_fast_phrases.tsv` for `MohuZrm`, yielding to full-span `CustomPhrase` and excluded from habit learning), followed by `apply_post_filters` (`traditional_output` S2T conversion and deduplication).

## 5. Multi-regime calibration and evaluation protocol

- `benchmarks/external/chime_dev.tsv` (`1,258` lines) plus decontaminated `val_mod=20` multi-domain distillation holdout rows (`1,685` lines, `2,943` joint calibration rows per regime) are used for stratified 5-fold CV calibration of all four regimes `[3g_std, 3g_2code, 5g_std, 5g_2code]` and weight soup selection.
- `chime_holdout.tsv`, `wanxiang_suite.tsv`, `hufu_100.txt`, and [benchmarks/sentences_suite.tsv](../benchmarks/sentences_suite.tsv) are strictly read-only blind holdouts.
- Every decoder, dictionary, or LM change must report Top-1, Hit@5, `key_p50`, and `--waterfall` bucket deltas under `NOLEARN` (`enable_user_learning = false`, `enable_fast_phrases = false`) across: (1) pure `3-gram` Stage-1 (`TIGER_FIVEGRAM_BIN=/nonexistent --no-neural`), (2) `3-gram + Tiger-Qwen3-TGRNN03-10L`, (3) `TGRLM06-Max + Tiger-Qwen3-TGRNN03-10L` (`standard` and `2code`, plus `--scheme mohu-zrm` when touching shared lattice or Mohu ZRM code), and (4) `cargo run --release --bin ime-bench` (and `--code-mode 2code --paced-ms 90` for async Join/takeover latency).

### Additional evaluation modes

1. Contextual evaluation with `sentence-bench --respect-left-ctx` honors `cols[3]` (`left_ctx`) in Chime 6-col TSV (lifting `TGRLM04-Max + 28L` `2code` from `97.13%` to `97.62%` with `+86/-0`); future multi-clause traces will also benchmark punctuation auto-commit (`，。` -> `committed_history`) across paragraph streams.
2. Interactive disambiguation traces measure effective KSPC (`keys + candidate selection / 3rd-4th code + Backspace`) alongside zero-selection Top-1 across mixed `2/3/4`-code typing profiles.
3. Multi-turn `enable_user_learning = true` regression traces verify `commit_tick` EMA decay, paired `Backspace` suppression, and zero collateral flips in neutral contexts.
