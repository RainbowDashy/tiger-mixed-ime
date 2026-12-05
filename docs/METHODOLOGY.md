# End-to-end decoding pipeline methodology

This document describes the architecture, scoring equations, causal error attribution, and evaluation protocol for `tiger-mixed-ime`'s decoding pipeline across 3-gram, 5-gram (`TGRLM04` / `TCSKNM03`), and Stage-2 neural (`TGRNN02` / `TGRNN01`) regimes. For Tiger 2/3/4-code lattice rules and Scheme-A keybindings see [docs/DESIGN.md](DESIGN.md). For model training, pruning, distillation, and binary formats see [docs/TRAINING.md](TRAINING.md).

---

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
| **Stage 0: Input FSM and atom parser** | [session.rs](../crates/tiger-core/src/session.rs) | Raw keystrokes (`a-z`, `A-Z`, `'`, `;`, `` ` ``, `/`, punct, `⌫`) -> `LatticeSegment`s, `;` lock ranks, `committed_history` | `O(L)` keystrokes (`< 5 µs`); incremental atom stack | `Encode_OOV` (`skipped_oov`), boundary or lock mis-parse |
| **Stage 1: Lexicon and dual-track admission** | [dict.rs](../crates/tiger-core/src/dict.rs), [lexicon.rs](../crates/tiger-core/src/lexicon.rs) | Segment key slices -> subtier-ordered Tiger `DictEntry` buckets (`DERIVED_PREFIX_TOP_CHARS = 3,500` `std` / `7,500` `2code`) + English lexicon spans (`min_en_auto_len = 3`) | `O(1)` hash lookup per span (`len <= 4` ZH, `len >= 3` EN); slot caps `(36, 12, 8)` | `DictOrGateMiss`, `SlotCapMiss` |
| **Stage 2: Lattice construction and word cohesion** | [decoder.rs](../crates/tiger-core/src/decoder.rs), [lm.rs](../crates/tiger-core/src/lm.rs) | Admitted entries + `frozen_prefix` -> DAG `edges_by_start` / `tail_edges_by_start` with channel priors (`tier_delta`, `nin_demotion`, `rank_penalty`, `cs_delta`), monotonic `W` cohesion (including `CURATED_TECH_COMPOUNDS`), `O(1)` 2-char + internal 3/4-char `pair_cohesion` index, and `2code` 4-key (`2+2`) `EdgePayload::ZhCompound2` bridges (`build_compound2_index`) | `O(L * slot_cap)` edge emission; single-pass DAG build | `DictOrGateMiss`, `SlotCapMiss`, `FreezeLockMiss` |
| **Stage 3: Beam DP, state recombination, and Stage-1.5 rescore** | [decoder.rs](../crates/tiger-core/src/decoder.rs), [fivegram.rs](../crates/tiger-core/src/fivegram.rs) | Lattice DAG + `FivegramProbCache` + `96`-char `committed_history` `Cache-LM` -> `final_nodes` (`beam = 48` `3g`, `64` `5g std`, `96` `5g 2code` with smooth `pos <= 10 => 192`, `pos <= 16 => 144` funnel + 1-step A* lookahead) -> Stage-1.5 EOS, char-isolation, and partition rescore -> `unique_hyps` | `O(L * B * slot_cap)`; uncontended `key_p50 ~0.12-0.55 ms` (`std`), `~0.92-2.28 ms` (`2code`); 4-char `fg_hist` key | `BeamPruneMiss`, `RerankPoolTruncMiss`, `ModelRankMiss` (Stage-1) |
| **Stage 4: Margin-gated neural reranking** | [neural.rs](../crates/tiger-core/src/neural.rs), [decoder.rs](../crates/tiger-core/src/decoder.rs), [pool.rs](../crates/tiger-core/src/pool.rs) | Stage-1 `Top-5`/`Top-8` (`5g`/`3g` `std`) or `Top-24` (`2code`) + `committed_history` -> backoff-aware margin gate (`s1_model_gap < eff_gate`), guard-filtered (`ni_to_nin`, isolated 4-key 2-char compound, symmetric `<unk>` CJK, and `en_auto_signature` on `TGRNN01`), prefix-tree `4x16` FMA3/NEON GEMM + cross-keystroke KV reuse + streaming `Exact-Z` (`FLAG_EXACT_LOG_Z`) -> reranked `unique_hyps` | `0 µs` on margin skip; `< 40 ms` sync `key_p99` with `Tiger-Qwen-BPE-8L`; `AsyncEngineHost` interactive `p99 = 0.39 ms` (`std`) / `2.91 ms` (`2code`); `O(d_model)` `SNLM` or batched streaming `Exact-Z`; `NeuralCancelToken` preemption | `NeuralFlipRegression`, `NeuralGateBlock`, `NeuralGuardBlock`, `NeuralSnlmApproxMiss`, `ModelRankMiss` (Stage-2) |
| **Stage 5: Freeze horizon and habit store** | [decoder.rs](../crates/tiger-core/src/decoder.rs), [store.rs](../crates/tiger-store/src/store.rs) | `untruncated_stage1_frozen` (all `scored_finals`) intersected with post-Stage-2 `unique_hyps` + commit/`⌫` feedback -> `updated_frozen` (`freeze_horizon_keys = 8` `std` / `12` `2code`) + `SQLite WAL` / `RwLock` habit deltas | Zero-alloc pre-truncation scan + `O(K * \|spans\|)` post-Stage-2 unanimity; `< 100 ns` hot-cache read | `FreezeLockMiss`, habit drift or over-suppression |

---

## 2. Causal waterfall error attribution (`sentence-bench --waterfall`)

Every Top-1 sentence miss is attributed to one mutually exclusive causal stage by `Engine::diagnose_waterfall` ([lib.rs](../crates/tiger-core/src/lib.rs)) and `diagnose_waterfall_segments` ([decoder.rs](../crates/tiger-core/src/decoder.rs)). Pre-lattice encoding failures are counted in `encode_oov_skipped`; post-encode misses cascade through 11 `WaterfallStage` variants in strict causal order:

| # | Stage | Counterfactual criterion |
| :---: | :--- | :--- |
| 1 | `Encode_OOV` | Sentence cannot be encoded to Tiger keystrokes (`skipped_oov`, pre-lattice). |
| 2 | `DictOrGateMiss` | Target cannot be rendered even in the untruncated active lattice (`slot_caps = usize::MAX`), such as `DERIVED_PREFIX_TOP_CHARS` cutoff, OOV English word, or `AppProfile::General` `EngAuto` gate. |
| 3 | `SlotCapMiss` | Target exists in the untruncated lattice (`usize::MAX`) but disappears under standard `(36, 12, 8)` slot caps. |
| 4 | `FreezeLockMiss` | Target exists in the capped lattice and either wins unfrozen (`freeze_horizon_keys = usize::MAX / 2`) or was killed by a contradictory live `frozen_prefix` while surviving unfrozen `final_nodes`. |
| 5 | `BeamPruneMiss` | Target survives the capped lattice and live freeze, but is pruned out of Stage-1 `final_nodes` during left-to-right `run_beam_dp`. |
| 6 | `RerankPoolTruncMiss` | *(Neural mounted)* Target survives Stage-1 `final_nodes`, but ranks outside Stage-2's `Top-8` (`std`) / `Top-24` (`2code`) rerank pool (or outside the Stage-1 score envelope). |
| 7 | `NeuralFlipRegression` | *(Neural mounted)* Stage-1 ranked target `#1`, and Stage-2 neural reranking flipped `#1` to a non-matching candidate. |
| 8 | `NeuralGateBlock` | *(Neural mounted)* Target is in Stage-1 `2..=K`, skipped by `eff_gate`, and reranking with `gate_tau = inf` promotes target to `#1`. |
| 9 | `NeuralGuardBlock` | *(Neural mounted)* Target is in Stage-1 `2..=K`, excluded by `en_auto_signature` (`TGRNN01`), `ni_to_nin`, or symmetric `<unk>` CJK guard, and relaxing both `eff_gate` and guards promotes target to `#1`. |
| 10 | `NeuralSnlmApproxMiss` | *(Neural mounted)* Target is in Stage-2 `Top-K`, linear SNLM `pred_log_z` fails, and exact vocabulary `log Z` (`exact_log_z = true`, `gate_tau = inf`) promotes target to `#1`. |
| 11 | `HomocodeSymmetryTie` / `ModelRankMiss` | Terminal in-pool ranking buckets: `HomocodeSymmetryTie` if `#1` vs target is a single-char symmetric homocode (`{你, 您}`, `{他, 她, 它}`, `{的, 地, 得}`, `{那, 哪}`) or final score deficit `<= 0.15` nats; otherwise `ModelRankMiss`. |

```bash
# Run causal waterfall attribution with per-error JSON diagnostics
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-qwen-bpe-8l.tgrnn --app-profile general --code-mode 2code \
  --corpus benchmarks/external/chime_holdout.tsv --waterfall --json
```

> [!IMPORTANT]
> **Mandatory attribution rule:** Never tune a downstream stage to mask an upstream waterfall miss, and never tune unigram or tier weights against `HomocodeSymmetryTie` / Bayes-floor ties.

### Table 2A: `chime_holdout.tsv` (`N = 1,010`) standard and `2code` waterfall

Measured under `--app-profile general` (`NOLEARN`). `DictOrGateMiss` and `SlotCapMiss` are `0` across every row and omitted. `key_p50` reports single-core uncontended median keystroke latency.

| Regime (`mode`) | Top-1 (`hits/N`) | Errs | `key_p50` | `frz%` | `esc%` (`+resc/-reg`) | `Freeze` | `BeamPrune` | `PoolTrunc` | `FlipReg` | `GateBlk` | `GuardBlk` | `SnlmApp` | `HomoTie` | `ModelRank` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3-gram` (`std`) | `96.53%` (`975/1010`) | `35` | `0.12 ms` | `88.5%` | n/a | `1` | `3` | `0` | `0` | `0` | `0` | `0` | `7` | `24` |
| `3-gram + 6L` (`std`) | `98.51%` (`995/1010`) | `15` | `0.44 ms` | `84.2%` | `15.9%` (`+21/-0`) | `0` | `3` | `0` | `0` | `0` | `0` | `1` | `0` | `11` |
| `3-gram + 8L` (`std`) | `98.81%` (`998/1010`) | `12` | `0.33 ms` | `84.5%` | `33.9%` (`+25/-1`) | `0` | `3` | `0` | `1` | `0` | `0` | `0` | `0` | `8` |
| `TGRLM04` (`37.8 MB`, `std`) | `98.51%` (`995/1010`) | `15` | `0.17 ms` | `87.6%` | n/a | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `3` | `12` |
| `TGRLM04 + 6L` (`std`) | `98.81%` (`998/1010`) | `12` | `0.55 ms` | `87.4%` | `11.4%` (`+6/-2`) | `0` | `0` | `0` | `2` | `0` | `0` | `0` | `1` | `9` |
| **`TGRLM04 + 8L` (`std`)** | **`99.11%` (`1001/1010`)** | **`9`** | **`0.23 ms`** | `87.6%` | `15.5%` (`+6/-0`) | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** | **`9`** |
| `TGRLM04 + 28L` (`std`) | **`99.70%` (`1007/1010`)** | **`3`** | `--fast-seq` | n/a | `36.9%` (`+12/-0`) | `0` | `0` | `0` | `0` | `1` | `0` | `0` | `0` | `2` |
| **`TGRLM04-Max + 28L` (`std`)** | **`99.50%` (`1005/1010`)** | **`5`** | `--fast-seq` | n/a | `26.0%` (`+11/-1`) | `0` | `0` | `0` | `1` | `1` | `0` | `0` | `1` | `2` |
| `387 MB + 6L` (`std`) | `99.70%` (`1007/1010`) | `3` | `1.78 ms` | `88.8%` | `4.1%` (`+1/-1`) | `0` | `0` | `0` | `1` | `0` | `0` | `0` | `1` | `1` |
| `3-gram` (`2code`) | `71.29%` (`720/1010`) | `290` | `0.92 ms` | `49.1%` | n/a | `2` | `96` | `0` | `0` | `0` | `0` | `0` | `22` | `170` |
| `3-gram + 6L` (`2code`) | `80.40%` (`812/1010`) | `198` | `2.06 ms` | `42.0%` | `63.6%` (`+101/-10`) | `1` | `97` | `0` | `10` | `3` | `0` | `4` | `8` | `75` |
| `3-gram + 8L` (`2code`) | `85.74%` (`866/1010`) | `144` | `10.23 ms` | `42.5%` | `80.1%` (`+148/-3`) | `1` | `96` | `0` | `3` | `0` | `2` | `0` | `1` | `41` |
| `3-gram + 28L` (`2code`) | `88.12%` (`890/1010`) | `120` | `--fast-seq` | n/a | `94.4%` (`+172/-4`) | `0` | `96` | `0` | `4` | `0` | `2` | `0` | `2` | `16` |
| `TGRLM04` (`2code`) | `86.24%` (`871/1010`) | `139` | `1.67 ms` | `62.5%` | n/a | `1` | `17` | `0` | `0` | `0` | `0` | `0` | `16` | `105` |
| `TGRLM04 + 6L` (`2code`) | `90.79%` (`917/1010`) | `93` | `3.08 ms` | `60.7%` | `38.3%` (`+57/-11`) | `1` | `17` | `1` | `11` | `0` | `0` | `0` | `4` | `59` |
| **`TGRLM04 + 8L` (`2code`)** | **`92.87%` (`938/1010`)** | **`72`** | **`1.96 ms`** | `61.5%` | `35.6%` (`+75/-8`) | `1` | `17` | `1` | `8` | `2` | `0` | `1` | `5` | **`37`** |
| `TGRLM04 + 28L` (`2code`) | `96.34%` (`973/1010`) | `37` | `--fast-seq` | n/a | `75.5%` (`+107/-2`) | `0` | `17` | `1` | `2` | `0` | `0` | `0` | `0` | `17` |
| `TGRLM04-Max` (`138 MB`, `2code`) | `88.91%` (`898/1010`) | `112` | `--fast-seq` | n/a | n/a | `0` | `10` | `0` | `0` | `0` | `0` | `0` | `5` | `97` |
| **`TGRLM04-Max + 8L` (`2code`)** | **`94.26%` (`952/1010`)** | **`58`** | `--fast-seq` | n/a | `34.8%` (`+59/-5`) | `0` | `10` | `1` | `5` | `1` | `0` | `2` | `2` | `37` |
| `TGRLM04-Max + 16L` (`2code`) | `95.45%` (`964/1010`) | `46` | `--fast-seq` | n/a | `66.4%` (`+71/-4`) | `0` | `10` | `1` | `4` | `0` | `0` | `0` | `0` | `31` |
| **`TGRLM04-Max + 28L` (`2code`)** | **`97.13%` (`981/1010`)** | **`29`** | `--fast-seq` | n/a | `66.4%` (`+85/-1`) | **`0`** | **`10`** | **`1`** | **`1`** | **`0`** | **`0`** | **`0`** | **`1`** | **`16`** |
| **`TGRLM04-Max + 28L` (`2code`, `ctx`)** | **`97.62%` (`986/1010`)** | **`24`** | `--fast-seq` | n/a | `67.0%` (`+86/-0`) | **`0`** | **`10`** | **`1`** | **`0`** | **`0`** | **`0`** | **`0`** | **`1`** | **`12`** |
| `387 MB + 6L` (`2code`) | `95.64%` (`966/1010`) | `44` | `6.88 ms` | `71.0%` | `18.7%` (`+26/-10`) | `0` | `3` | `0` | `10` | `0` | `0` | `0` | `2` | `29` |

### Table 2B: Cross-suite `standard` attribution and 4-way teacher ceilings

The 4-way teacher ceiling combines `Qwen3-14B + Qwen3.5-9B + Gemma4-12B + MiniCPM5-2B` over Stage-1 `Top-8` candidates ([tools/colab_eval_teacher_ceiling.py](../tools/colab_eval_teacher_ceiling.py)).

| Suite (`N`) | Regime | Top-1 | `esc%` (`+resc/-reg`) | `Freeze` | `FlipReg` | `SnlmApp` | `HomoTie` | `ModelRank` | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `wanxiang_suite` (`399`) | `3-gram` | `95.99%` | n/a | `0` | `0` | `0` | `3` | `13` | `100%` Hit@5 |
| `wanxiang_suite` (`399`) | `3-gram + 6L` | `98.75%` | `15.3%` (`+11/-0`) | `0` | `0` | `0` | `1` | `4` | `100%` Hit@5 |
| `wanxiang_suite` (`399`) | `3-gram + 8L` | **`99.50%`** | `32.8%` (`+14/-0`) | `0` | `0` | `0` | `0` | `2` | `100%` Hit@5, `99.92%` char |
| `wanxiang_suite` (`399`) | `TGRLM04 + 6L` | `98.25%` | `17.3%` (`+10/-0`) | `1` | `0` | `0` | `1` | `5` | `99.75%` Hit@5 |
| `wanxiang_suite` (`399`) | `TGRLM04 + 8L` | `98.50%` | `20.6%` (`+11/-0`) | `1` | `0` | `0` | `0` | `5` | `99.75%` Hit@5, `99.88%` char |
| `wanxiang_suite` (`399`) | `387 MB + 6L` | `98.75%` | `7.5%` (`+1/-2`) | `0` | `2` | `0` | `0` | `3` | `100%` Hit@5 |
| `wanxiang_suite` (`399`) | *4-way teacher ceiling* | *`100.00%`* | *`33.8%`* | *`0`* | *`0`* | *`0`* | *`0`* | *`0`* | |
| `hufu_100` (`99`) | `3-gram` | `91.92%` | n/a | `0` | `0` | `0` | `2` | `6` | `100%` Hit@5 |
| `hufu_100` (`99`) | `3-gram + 6L` | `96.97%` | `25.3%` (`+5/-0`) | `0` | `0` | `0` | `0` | `3` | `100%` Hit@5 |
| `hufu_100` (`99`) | `3-gram + 8L` | `96.97%` | `54.5%` (`+6/-1`) | `0` | `1` | `0` | `0` | `2` | `100%` Hit@5, `99.78%` char |
| `hufu_100` (`99`) | `TGRLM04 + 6L` | `95.96%` | `29.3%` (`+3/-1`) | `0` | `1` | `0` | `0` | `3` | `100%` Hit@5 |
| `hufu_100` (`99`) | `TGRLM04 + 8L` | **`97.98%`** | `33.3%` (`+4/-0`) | `0` | `0` | `0` | `0` | `2` | `100%` Hit@5, `99.89%` char |
| `hufu_100` (`99`) | `387 MB + 6L` | `97.98%` | `12.1%` (`+0/-0`) | `0` | `0` | `0` | `0` | `2` | `100%` Hit@5 |
| `hufu_100` (`99`) | *4-way teacher ceiling* | *`98.99%`* | n/a | *`0`* | *`0`* | *`0`* | *`1`* | *`0`* | *`1` Bayes-floor tie* |
| `sentences_suite` (`91`) | `3-gram` | `93.41%` | n/a | `0` | `0` | `0` | `1` | `5` | `94.51%` no-case |
| `sentences_suite` (`91`) | `3-gram + 8L` | `97.80%` | `52.7%` (`+4/-0`) | `0` | `0` | `0` | `0` | `2` | `98.90%` no-case, `99.89%` char |
| `sentences_suite` (`91`) | `TGRLM04 + 8L` | `97.80%` | `22.0%` (`+2/-0`) | `0` | `0` | `0` | `0` | `2` | `98.90%` no-case, `99.89%` char |

### Four empirical takeaways

1. **Full lattice admission recall (`DictOrGateMiss = 0`, `SlotCapMiss = 0`).** Standard `(36, 12, 8)` slot caps and `3,500 / 7,500` derived-prefix cutoffs drop zero ground-truth sentences across all holdout suites. Widening `slot_cap` adds keystroke latency for zero recall gain.
2. **Zero `FreezeLockMiss` and zero regressions on `TGRLM04 + 8L` `chime_std`.** Intersecting `untruncated_stage1_frozen` with post-Stage-2 `collect_unanimous_frozen` keeps `FreezeLockMiss = 0` on `chime_std` across all 5-gram and neural regimes. `TGRLM04 + 8L` hits `99.21%` (`1002/1010`, `100.00%` Hit@5, `99.91%` char acc, `+7/-0`) with every upstream, guard, and tie bucket at `0` and all `8` remaining errors in `ModelRankMiss`.
3. **Compound bridges and beam recall govern `2code` headroom.** Zero-distortion 4-key (`2+2`) `ZhCompound2` bridges lift pure Stage-1 `TGRLM04` (`--no-neural`) on `chime_holdout` `2code` from `85.45%` (`863/1010`) to `86.24%` (`871/1010`, `97.13%` Hit@5, `98.16%` char acc) and eliminate `BeamPruneMiss` (`0/1258`, `100.00%` Hit@5) on `chime_dev` `2code`. Across `3g -> TGRLM04 -> 387 MB` on `chime_holdout` `2code`, `BeamPruneMiss` drops `96 -> 17 -> 3`, while `Top-24` pooling holds `RerankPoolTruncMiss` to `0-1`.
4. **Multi-domain BPE reranking (`Tiger-Qwen-BPE-8L`) sharpens high-ambiguity `2code` and cross-domain ranking.** Compared with `Tiger-Micro-6L`, `Tiger-Qwen-BPE-8L` lifts `3-gram` `2code` by `+5.34pp` (`80.40% -> 85.74%`, `+148/-3` vs `+101/-10`) and `TGRLM04` `2code` by `+2.08pp` (`90.79% -> 92.87%`, cutting `ModelRankMiss` from `59` to `37` and `NeuralFlipRegression` from `11` to `8`). On `standard` cross-domain suites, it reaches `99.50%` (`397/399`, `+14/-0`) on `3-gram` Wanxiang and `97.98%` (`97/99`, `+4/-0`) on `TGRLM04` Hufu 100.

---

## 3. Unified orthogonal log-linear scoring formulation

### Score decomposition and convex LM interpolation

The decoder separates every hypothesis score into mutually orthogonal terms across Stage-1 beam DP, Stage-1.5 rescoring, and Stage-2 neural reranking:

1. **Stage-1 beam (`extend_node`).** `ZhLm` returns a `ZhStepBreakdown` separating `pure_lm1_score` from segmentation/cohesion adjustments (`seg_delta`, `matched_word_w`, `matched_order`, `hist_depth`). Each beam node tracks `score`, `pure_lm1_score`, and `user_score` independently (`total_span_score = pure_lm1_score + seg_delta + tier_delta + rank_penalty + cs_delta + char_rew + user_delta`).
2. **Stage-1.5 rescore (`run_beam_dp`).** Adds EOS log-probability (`0.65 * eos_ln_prob_5g` in `5g`; `0.45 * eos_ln_prob_3g` in `3g`) into `pure_lm1_score`, and applies `-char_isolation_penalty` (plus `0.65 * nbest_partition_adjustment` in `3g`) into $S_{\text{seg}}(Y)$.
3. **Stage-2 neural fusion (`maybe_rerank_with_neural_with_opts`).** Recovers $S_{\text{chan}} + S_{\text{seg}} = (\text{score} - \text{user\_score}) - \text{pure\_lm1\_score}$, scores eligible candidates via `TGRNN02` or `TGRNN01`, evaluates the orthogonal convex score, and shifts fused scores by `stage1_max - fused_max`:

$$S(Y, \pi \mid X, H) = S_{\text{chan}}(\pi \mid X) + S_{\text{seg}}(Y) + (1 - \lambda)\,\big(S_{\text{lm1}}(Y \mid H) + \alpha\,S_{\text{lm2}}(Y \mid H)\big) + \gamma\,L_{\text{unit}}(Y) + w_{\text{eos}}\,\ln P_{\text{lm2}}(\text{eos} \mid H, Y) + S_{\text{user}}(Y, \pi \mid H, \text{app})$$

| Term | Role | Concrete Rust source |
| :--- | :--- | :--- |
| $S_{\text{chan}}(\pi \mid X)$ | Input channel log-prior $\ln P(X \mid Y, \pi)$ | `tier_delta + nin_demotion + rank_penalty + cs_delta + char_rew` |
| $S_{\text{seg}}(Y)$ | Word-boundary and isolation regularizers | `ZhStepBreakdown.seg_delta` (monotonic `W` backoff rescue), `-char_isolation_penalty`, `nbest_partition_adjustment` |
| $S_{\text{lm1}}(Y \mid H)$ | Stage-1 n-gram LM + Stage-1.5 EOS | `BeamHyp.pure_lm1_score` (`score_zh_5g` / `score_zh_char` + `eos_ln_prob_{5g,3g}`) |
| $S_{\text{lm2}}(Y \mid H)$ | Stage-2 neural conditional log-prob (with `bos_first_tok_scale` on empty `committed_history`) | `TGRNN02` / `TGRNN01` `cand_ll` (+ `eos_lp` with $w_{\text{eos}}$) |
| $\gamma\,L_{\text{unit}}(Y)$ | SNLM length-bias compensation | `char_gamma * nn.count_candidate_tokens` (`TGRNN02` BPE) or `char_gamma * cjk_len` (`TGRNN01`) |
| $S_{\text{user}}(Y, \pi \mid H, \text{app})$ | Online personal habits, live entities, and `Cache-LM` | `BeamHyp.user_score` (`query_span_delta_at`, `query_bigram_bonus`, `app_affinity_bonus`, `paired_correction_delta`, `live_entities`, `committed_history` `Cache-LM`) |

`TinyTransformerLm` parses per-regime fusion tuples `(lambda_s1, char_gamma, backoff_gate_boost)` from header bytes `132..168` (`9 × f32` for `3g`, `5g`, `5g_2code`) and `bos_first_tok_scale` from bytes `200..204` (`TGRNN02`). All parameters can be overridden via `TIGER_NEURAL_{ALPHA,EOS_W,GATE,LAMBDA,GAMMA,BO_GATE,BOS_SCALE}` or `sentence-bench --neural-{alpha,eos-w,gate,lambda,gamma,bo-gate}`.

### Five orthogonality invariants

1. **Channel and segmentation separation.** `tier_delta`, `rank_penalty`, `cs_delta`, and $S_{\text{seg}}(Y)$ sit outside $(1 - \lambda)$ so Stage-2 LM interpolation preserves input-channel priors and word-boundary structure.
2. **Convex LM interpolation.** Stage-2 scales `pure_lm1_score` by $(1 - \lambda)$ alongside $\alpha\,S_{\text{lm2}}$, preventing unigram double-counting and limiting `NeuralFlipRegression` on rare compounds.
3. **Tokenizer-matched length neutrality ($\gamma$).** `TGRNN02` uses per-BPE-token counts (`nn.count_candidate_tokens`) while `TGRNN01` uses CJK character counts to offset `SNLM` `pred_log_z` drift across candidates of differing token lengths.
4. **Monotonic `W` cohesion and non-overlapping partition.** Secondary phrase tables merged into `words_short` map onto `zh_lm.tsv`'s monotonic `W` curve, scale smoothly by `(hist_depth - matched_order)` under 5-gram backoff (`step_ln_prob_with_order` caps `W <= 0.60` when `matched_order >= 4`), and avoid overlapping double-counts in beam DP.
5. **Post-LM `user_delta` and `Cache-LM` isolation.** Both `UserStore` habit deltas and the rolling `96`-char `committed_history` `Cache-LM` bonus sit inside `BeamHyp.user_score`, excluded from the Stage-2 margin gate (`s1_model_gap = s1_model_score[0] - s1_model_score[1]`) and added back after convex LM fusion.

---

## 4. Stage-by-stage architecture rules

### Stages 1 and 2: Lexicon, dual-track ZH/EN, and compound lookahead

- **Strict `General` English and typo gates.** Keep `min_en_auto_len = 3`, the 3-letter all-caps acronym guard, and mid-sentence `EngTypo` disabled in `AppProfile::General`.
- **5-gram `jx:你 > 您` and `cruise_only_prefix` subtiers.** On unlocked 2-key `jx` under 5-gram, `decoder.rs` applies `-9.00` `nin_demotion` to derived 2-prefix `您` (`jxy`/`jxyh`), keeping explicit 2-code `你` ahead without affecting explicit 3/4-code `jxy`/`jxyh` or `;`-locked spans. In `2code` mode, `Primary2` entries outside standard `3,500` derived prefixes carry `-0.55`, and standalone `total_keys == 2` demotes non-explicit derived `Primary2` by `-2.20` (skipping 1-span `eos_ln_prob_5g` when `committed_history` is empty).
- **2-char and internal 3/4-char pair cohesion lookahead.** `ZhLm` indexes `O(1)` 2-character compound cohesion (`pair_cohesion`, `max_pair_cohesion_first`) for `W >= 1.5` 2-char words and internal pairs `(key[1], key[2])` and `(key[2], key[3])` of 3/4-char `W` compounds at `0.70 * w >= 0.85`. During `2code` pruning, `prune_nodes_into` ranks beam nodes by `score + 0.35 * best_pair_w` without mutating `ArenaNode.score`, and incremental DP cache reuse rolls back by `effective_reuse = common_keys.saturating_sub(4)` so incremental and cold `2code` decoding stay bit-consistent.
- **Zero-distortion 4-key (`2+2`) `2code` compound lattice bridges (`ZhCompound2`).** At load time, `ZhLm::build_compound2_index(&dict)` indexes 2-char CJK words (`W >= 1.05`, including modern ML and systems compounds injected from `CURATED_TECH_COMPOUNDS`) where at least one character has active 2-code `dict_rank >= 3`, retaining up to `6` entries per 4-byte `[u8; 4]` key sorted by `w + 0.25 * (u(c1) + u(c2))`. `decoder.rs` emits `EdgePayload::ZhCompound2` strictly when `config.enable_1jian_stem2 && slen == 4 && lock_at_end.is_none()`. During beam expansion, it steps both characters sequentially through the shared `eval_zh_step` helper (`< 1e-12` score parity with two 2-key `EdgePayload::Zh` edges), applies `hash_span_step` twice for automatic `seen_hashes` deduplication, and expands transparently into two standard 2-key spans in `materialize_spans`, `untruncated_stage1_frozen`, and `matches_frozen`.

### Stages 3 and 4: Beam funnel, Cache-LM, BPE reranking, and preemptible async execution

- **4-codepoint 5-gram state and smooth `2code` beam funnel.** `prune_nodes_into` keys 5-gram diversity on all 4 `fg_hist` codepoints so 4-character bridges (`V + 了 + 一 + 个`) do not merge distinct prefixes. On `2code` cruise, the beam tapers smoothly (`pos <= 10`: `(beam_width * 2).min(192)` + `+2` `max_per_state`; `pos <= 16`: `(beam_width * 3 / 2).min(144)`). Together with `ZhCompound2` bridges, this eliminates `BeamPruneMiss` on `chime_dev` `2code` (`0/1258`, `100.00%` Hit@5).
- **Rolling `96`-char `committed_history` `Cache-LM`.** `extract_context_cache_bigrams` indexes non-function CJK bigrams from the last `96` committed characters and awards `+1.05` nats per distinct matching bigram (capped at `2.00`), isolated in `BeamHyp.user_score` so domain terms recur cleanly across sentences without distorting `s1_model_gap`.
- **Backoff-order-aware margin gating and BPE rerank envelope.** Stage-2 checks `s1_model_gap < eff_gate`. On 5-gram diverging spans between `#1` and `#2` without lexical anchoring (`matched_word_w < 1.2`), including sentence-initial (`pos == 0`, `hist_depth == 1`) spans, `eff_gate` widens by `+eff_bo_boost` (`1.25` fallback in `2code` when header `bo_gate == 0.0`) when `matched_order <= 2` and `+0.5 * eff_bo_boost` when `matched_order == 3 && hist_depth >= 3`. When `nn.is_bpe()` (`TGRNN02`), Stage-2 widens the `2code` score envelope to `10.5` nats (`(18.0 * alpha * (1.0 - lambda)).clamp(3.6, 5.5)` in `5g std`) and unlocks `en_auto_signature` so BPE subword models disambiguate mixed ZH/EN spans directly. Both formats enforce unlocked `jx:你 -> 您`, isolated 4-key 2-char compound (`W >= 0.72` with empty `committed_history`), and symmetric `<unk>` CJK guards.
- **Prefix-tree `4x16` FMA3/NEON GEMM, cross-keystroke KV reuse, and streaming `Exact-Z`.** `forward_prefix_tree` deduplicates candidates into a prefix tree, reuses cached causal `(K, V, h_final, exact_log_z)` states along the primary root chain across consecutive keystrokes, and runs single-pass `fma_4x16_kernel` / `fma_4x8_kernel` / `fma_4x4_kernel` microkernels over `Group-64 4-bit` (`e8_l4`) and `int8` matrices. Models setting `FLAG_EXACT_LOG_Z = 1 << 5` (`arch_flags = 63`) evaluate online streaming `logsumexp` over non-history prefix-tree nodes (`MAX_HIST_TOKENS = 24`) with zero `[V, M]` heap allocation.
- **Preemptible two-phase async Stage-2 runtime (`AsyncEngineHost`).** `SessionSnapshot` exposes `revision: u64` and `neural_pending: bool`. `AsyncEngineHost` ([pool.rs](../crates/tiger-core/src/pool.rs)) enforces leaf-only non-nested metadata locks, increments a per-session lock-free `Arc<AtomicU64>` generation (`NeuralCancelToken`) before locking `Session`, and schedules Stage-2 refinement on a bounded single-worker latest-wins queue (`Condvar` + `HashMap<u64, u64>`). `process_key_fast` (`IpcRequest::ProcessKeyFast`, HTTP `POST /api/key_fast`, C FFI `tiger_process_key_fast_json`) returns Stage-1 candidates immediately on non-committing preedit edits (`neural_pending = true`) while refining Stage-2 asynchronously (`poll_refined`, `IpcRequest::PollRefined`, `POST /api/poll_refined`, `tiger_poll_refined_json`). Commit actions (`Space`, candidate selection, punctuation commit) always run full Stage-2 synchronously for `100%` commit parity, cutting interactive keystroke `p99` to `0.39 ms` (`std`) and `2.91 ms` (`2code`).

### Stage 5: Untruncated freeze horizon safety

- **Pre-truncation Stage-1 and post-Stage-2 unanimity.** `run_beam_dp` computes zero-allocation `untruncated_stage1_frozen` across all `scored_finals` before Top-K truncation (`gap <= 3.0` for pure 3-gram; `gap <= 4.5` when 5-gram or neural is mounted, plus `rank_idx < 8 && gap <= 6.5` for 5-gram) and intersects it with post-Stage-2 `collect_unanimous_frozen`. Spans of kind `SpanKind::IncompleteTail`, `EngAuto`, or `EngTypo` are never frozen.

---

## 5. Multi-regime calibration and evaluation protocol

### Split hygiene

- **Calibration split (exclusive):** `benchmarks/external/chime_dev.tsv` (`1,258` lines) is the only split permitted for joint weight/gate optimization (coordinate ascent, Powell, or MERT over cached N-best lattices) and model soup selection.
- **Blind holdouts:** `chime_holdout.tsv`, `wanxiang_suite.tsv`, `hufu_100.txt`, and [benchmarks/sentences_suite.tsv](../benchmarks/sentences_suite.tsv) are strictly read-only evaluation holdouts.

### Mandatory 4-regime gate

Every decoder, dictionary, or LM change must report Top-1, Hit@5, `key_p50`, and `--waterfall` bucket deltas across four regimes under `--app-profile general` (`NOLEARN`):

1. **`3-gram` Stage-1:** `TIGER_FIVEGRAM_BIN=/nonexistent` + `--no-neural` (`chime_holdout.tsv`, `hufu_100.txt`, `wanxiang_suite.tsv`).
2. **`3-gram + Tiger-Qwen-BPE-8L`:** `TIGER_FIVEGRAM_BIN=/nonexistent` + `--neural data/tiger-qwen-bpe-8l.tgrnn`.
3. **`TGRLM04 + Tiger-Qwen-BPE-8L` (`standard` and `2code`):** `TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin` + `--neural data/tiger-qwen-bpe-8l.tgrnn`.
4. **Micro-benchmark:** `cargo run --release --bin ime-bench` (cold-start, RSS, keystroke and edit-trace latency).

### Next evaluation tiers

1. **Contextual `left_ctx` and clause-commit evaluation.** Honor `cols[3]` (`left_ctx`) in Chime 6-col TSV and evaluate clause-level punctuation auto-commit (`，。` -> `committed_history`), matching `TGRLM04`'s `<= 45`-char clause distribution and exercising the `96`-char `Cache-LM`.
2. **Effective KSPC (`keys + ; locks + Backspace`).** Measure interactive disambiguation effort alongside zero-lock Top-1, including mixed `2/3/4`-code stochastic typing profiles.
3. **Stateful personalization regression suite.** Multi-turn `enable_user_learning = true` traces verifying 2-commit adaptation, paired `Backspace` suppression, and zero collateral flips in neutral contexts.
