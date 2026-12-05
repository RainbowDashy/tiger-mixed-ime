# End-to-End Decoding Pipeline Methodology

Engineering methodology for diagnosing, scoring, calibrating, and evolving `tiger-mixed-ime`'s core decoding pipeline across 3-gram, 5-gram (`TGRLM04` / `TCSKNM03`), and Stage-2 neural (`TGRNN01`) regimes. For Tiger 2/3/4-code lattice rules and Scheme-A keybindings see [docs/DESIGN.md](DESIGN.md); for model training, pruning, distillation, and binary formats see [docs/TRAINING.md](TRAINING.md).

---

## 1. Pipeline Architecture & Stage Ownership Map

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

| Stage | Owned Files | Input → Output | Complexity / Latency Budget | Primary Failure Modes (`WaterfallStage`) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 0: Input FSM & Atom Parser** | [session.rs](../crates/tiger-core/src/session.rs) | Raw keystrokes (`a-z`, `A-Z`, `'`, `;`, `` ` ``, `/`, punct, `⌫`) → `LatticeSegment`s, `;` lock ranks, `committed_history` | `O(L)` keystrokes (`< 5 µs`); incremental atom stack | `Encode_OOV` (`skipped_oov`), boundary or lock mis-parse |
| **Stage 1: Lexicon & Dual-Track Admission** | [dict.rs](../crates/tiger-core/src/dict.rs), [lexicon.rs](../crates/tiger-core/src/lexicon.rs) | Segment key slices → subtier-ordered Tiger `DictEntry` buckets (`DERIVED_PREFIX_TOP_CHARS = 3,500` `std` / `7,500` `2code`) + English lexicon spans (`min_en_auto_len = 3`) | `O(1)` hash lookup per span (`len ≤ 4` ZH, `len ≥ 3` EN); slot caps `(36, 12, 8)` | `DictOrGateMiss`, `SlotCapMiss` |
| **Stage 2: Lattice Construction & Word Cohesion** | [decoder.rs](../crates/tiger-core/src/decoder.rs), [lm.rs](../crates/tiger-core/src/lm.rs) | Admitted entries + `frozen_prefix` → DAG `edges_by_start` / `tail_edges_by_start` with channel priors (`tier_delta`, `rank_penalty`, `cs_delta`), monotonic `W` cohesion, and `O(1)` 2-char `pair_cohesion` index | `O(L · slot_cap)` edge emission; single-pass DAG build | `DictOrGateMiss`, `SlotCapMiss`, `FreezeLockMiss` |
| **Stage 3: Beam DP, State Recombination & Stage-1.5 Rescoring** | [decoder.rs](../crates/tiger-core/src/decoder.rs), [fivegram.rs](../crates/tiger-core/src/fivegram.rs) | Lattice DAG + `FivegramProbCache` → `final_nodes` (`beam = 48` `3g`, `64` `5g std`, `96` `5g 2code`; `2code` 1-step A* lookahead) → Stage-1.5 EOS, char-isolation & partition rescore → `unique_hyps` | `O(L · B · slot_cap)`; `key_p50 ~0.31–0.46 ms` (`std`), `~0.96–1.67 ms` (`2code`); 4-char `fg_hist` key (`max_per_state = 5` `5g` / `3` `3g`) | `BeamPruneMiss`, `RerankPoolTruncMiss`, `ModelRankMiss` (Stage-1) |
| **Stage 4: Margin-Gated Neural Reranking** | [neural.rs](../crates/tiger-core/src/neural.rs), [decoder.rs](../crates/tiger-core/src/decoder.rs) | Stage-1 `Top-8` (`std`) / `Top-24` (`2code`) + `committed_history` → backoff-aware margin gate (`s1_model_gap < eff_gate`), guard-filtered (`en_auto_signature`, `ni_to_nin`, symmetric `<unk>` CJK), LCP KV-cached `TGRNN01` orthogonal convex fusion → reranked `unique_hyps` | `0 µs` on margin skip; `+90–140 µs` `key_p50` (`std`), `+700–1,110 µs` (`2code`); `O(d_model)` SNLM head | `NeuralFlipRegression`, `NeuralGateBlock`, `NeuralGuardBlock`, `NeuralSnlmApproxMiss`, `ModelRankMiss` (Stage-2) |
| **Stage 5: Freeze Horizon & Online Habit Store** | [decoder.rs](../crates/tiger-core/src/decoder.rs), [store.rs](../crates/tiger-store/src/store.rs) | `untruncated_stage1_frozen` (all `scored_finals`) ∧ post-Stage-2 `unique_hyps` + commit/`⌫` feedback → `updated_frozen` (`freeze_horizon_keys = 8` `std` / `12` `2code`) + `SQLite WAL` / `RwLock` habit deltas | Zero-alloc pre-truncation scan + `O(K · \|spans\|)` post-Stage-2 unanimity; `< 100 ns` hot-cache read | `FreezeLockMiss`, habit drift / over-suppression |

---

## 2. Causal Waterfall Error Attribution (`sentence-bench --waterfall`)

Every Top-1 sentence miss is attributed to exactly one mutually exclusive causal stage by `Engine::diagnose_waterfall` ([lib.rs](../crates/tiger-core/src/lib.rs)) and `diagnose_waterfall_segments` ([decoder.rs](../crates/tiger-core/src/decoder.rs)). Pre-lattice encoding failures are counted in `encode_oov_skipped`; post-encode misses cascade through the 11 `WaterfallStage` variants in exact causal order:

| # | Stage | Counterfactual Criterion |
| :---: | :--- | :--- |
| 1 | `Encode_OOV` | Sentence cannot be encoded to Tiger keystrokes (`skipped_oov`, pre-lattice). |
| 2 | `DictOrGateMiss` | Target cannot be rendered even in the untruncated active lattice (`slot_caps = usize::MAX`), e.g. `DERIVED_PREFIX_TOP_CHARS` cutoff, OOV English word, or `AppProfile::General` `EngAuto` gate. |
| 3 | `SlotCapMiss` | Target exists in the untruncated lattice (`usize::MAX`) but disappears under standard `(36, 12, 8)` slot caps. |
| 4 | `FreezeLockMiss` | Target exists in the capped lattice and either wins unfrozen (`freeze_horizon_keys = usize::MAX / 2`) or was killed by a contradictory live `frozen_prefix` while surviving unfrozen `final_nodes`. |
| 5 | `BeamPruneMiss` | Target survives the capped lattice and live freeze, but is pruned out of Stage-1 `final_nodes` during left-to-right `run_beam_dp`. |
| 6 | `RerankPoolTruncMiss` | *(Neural mounted)* Target survives Stage-1 `final_nodes`, but ranks outside Stage-2's `Top-8` (`std`) / `Top-24` (`2code`) rerank pool. |
| 7 | `NeuralFlipRegression` | *(Neural mounted)* Stage-1 ranked target `#1`, and Stage-2 neural reranking flipped `#1` to a non-matching candidate. |
| 8 | `NeuralGateBlock` | *(Neural mounted)* Target is in Stage-1 `2..=K`, skipped by `eff_gate`, and reranking with `gate_tau = inf` promotes target to `#1`. |
| 9 | `NeuralGuardBlock` | *(Neural mounted)* Target is in Stage-1 `2..=K`, excluded by `en_auto_signature`, `ni_to_nin`, or symmetric `<unk>` CJK guard, and relaxing both `eff_gate` and guards promotes target to `#1`. |
| 10 | `NeuralSnlmApproxMiss` | *(Neural mounted)* Target is in Stage-2 `Top-K`, linear SNLM `pred_log_z` fails, and exact `int8` softmax `log Z` (`exact_log_z = true`, `gate_tau = inf`) promotes target to `#1`. |
| 11 | `HomocodeSymmetryTie` / `ModelRankMiss` | Terminal in-pool ranking buckets: `HomocodeSymmetryTie` if `#1` vs target is a single-char symmetric homocode (`{你, 您}`, `{他, 她, 它}`, `{的, 地, 得}`, `{那, 哪}`) or final score deficit `≤ 0.15` nats; otherwise `ModelRankMiss` (Stage-1 or Stage-2 ranking deficit). |

```bash
# Run causal waterfall attribution with full per-error JSON diagnostics
TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin cargo run --release --bin sentence-bench -- \
  --neural data/tiger-micro-6l.tgrnn --app-profile general --code-mode 2code \
  --corpus benchmarks/external/chime_holdout.tsv --waterfall --json
```

> [!IMPORTANT]
> **Mandatory Attribution Rule:** Never tune a downstream stage to compensate for an upstream waterfall miss, and never tune unigram or tier weights against `HomocodeSymmetryTie` / Bayes-floor ties.

### Table 2A — `chime_holdout.tsv` (`N = 1,010`) Standard vs `2code` Waterfall

Measured under `--app-profile general` (`NOLEARN`). Columns omit zero-count buckets (`DictOrGateMiss = 0`, `SlotCapMiss = 0`, `NeuralGuardBlock = 0` across all rows).

| Regime (`mode`) | Top-1 (`hits/N`) | Errs | `key_p50` | `frz%` | `esc%` (`+rescue/-reg`) | `Freeze` | `BeamPrune` | `PoolTrunc` | `FlipReg` | `GateBlk` | `SnlmApp` | `HomoTie` | `ModelRank` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3-gram` (`std`) | `96.53%` (`975/1010`) | `35` | `307 µs` | `88.4%` | — | `1` | `3` | `0` | `0` | `0` | `0` | `7` | `24` |
| `3-gram + 6L` (`std`) | `98.51%` (`995/1010`) | `15` | `443 µs` | `84.2%` | `15.9%` (`+21/-0`) | `0` | `3` | `0` | `0` | `0` | `1` | `0` | `11` |
| `TGRLM04` (`37.8 MB`, `std`) | `98.42%` (`994/1010`) | `16` | `460 µs` | `87.5%` | — | `0` | `0` | `0` | `0` | `0` | `0` | `4` | `12` |
| `TGRLM04 + 6L` (`std`) | `98.81%` (`998/1010`) | `12` | `552 µs` | `87.4%` | `11.4%` (`+6/-2`) | `0` | `0` | `0` | `2` | `0` | `0` | `1` | `9` |
| `387 MB + 6L` (`std`) | `99.70%` (`1007/1010`) | `3` | `1784 µs` | `88.8%` | `4.1%` (`+1/-1`) | `0` | `0` | `0` | `1` | `0` | `0` | `1` | `1` |
| `3-gram` (`2code`) | `71.29%` (`720/1010`) | `290` | `955 µs` | `49.2%` | — | `2` | `97` | `0` | `0` | `0` | `0` | `22` | `169` |
| `3-gram + 6L` (`2code`) | `80.40%` (`812/1010`) | `198` | `2064 µs` | `42.0%` | `63.6%` (`+101/-10`) | `1` | `97` | `0` | `10` | `3` | `4` | `8` | `75` |
| `TGRLM04` (`2code`) | `86.24%` (`871/1010`) | `139` | `1670 µs` | `62.4%` | — | `1` | `17` | `0` | `0` | `0` | `0` | `16` | `105` |
| `TGRLM04 + 6L` (`2code`) | `90.79%` (`917/1010`) | `93` | `2371 µs` | `60.7%` | `38.3%` (`+57/-11`) | `1` | `17` | `1` | `11` | `0` | `0` | `4` | `59` |
| `387 MB + 6L` (`2code`) | `95.64%` (`966/1010`) | `44` | `6883 µs` | `71.0%` | `18.7%` (`+26/-10`) | `0` | `3` | `0` | `10` | `0` | `0` | `2` | `29` |

### Table 2B — Cross-Suite `standard` Attribution & 4-Way Teacher Ensemble Ceilings

Teacher ensemble ceiling combines `Qwen3-14B + Qwen3.5-9B + Gemma4-12B + MiniCPM5-2B` over Stage-1 `Top-8` candidates ([tools/colab_eval_teacher_ceiling.py](../tools/colab_eval_teacher_ceiling.py)).

| Suite (`N`) | Regime | Top-1 | `esc%` (`+rescue/-reg`) | `Freeze` | `FlipReg` | `HomoTie` | `ModelRank` | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `wanxiang_suite` (`399`) | `3-gram` | `95.99%` | — | `0` | `0` | `3` | `13` | `100%` Hit@5 |
| `wanxiang_suite` (`399`) | `3-gram + 6L` | **`98.75%`** | `15.3%` (`+11/-0`) | `0` | `0` | `1` | `4` | `100%` Hit@5 |
| `wanxiang_suite` (`399`) | `TGRLM04` | `95.74%` | — | `1` | `0` | `1` | `15` | `99.25%` Hit@5 |
| `wanxiang_suite` (`399`) | `TGRLM04 + 6L` | `98.25%` | `17.3%` (`+10/-0`) | `1` | `0` | `1` | `5` | `99.75%` Hit@5 |
| `wanxiang_suite` (`399`) | `387 MB + 6L` | **`98.75%`** | `7.5%` (`+1/-2`) | `0` | `2` | `0` | `3` | `100%` Hit@5 |
| `wanxiang_suite` (`399`) | *4-Way Teacher Ceiling* | ***`100.00%`*** | *`33.8%`* | *`0`* | *`0`* | *`0`* | *`0`* | — |
| `hufu_100` (`99`) | `3-gram` | `91.92%` | — | `0` | `0` | `2` | `6` | `100%` Hit@5 |
| `hufu_100` (`99`) | `3-gram + 6L` | **`96.97%`** | `25.3%` (`+5/-0`) | `0` | `0` | `0` | `3` | `100%` Hit@5 |
| `hufu_100` (`99`) | `TGRLM04 + 6L` | `95.96%` | `29.3%` (`+3/-1`) | `0` | `1` | `0` | `3` | `100%` Hit@5 |
| `hufu_100` (`99`) | `387 MB + 6L` | **`97.98%`** | `12.1%` (`+0/-0`) | `0` | `0` | `0` | `2` | `100%` Hit@5 |
| `hufu_100` (`99`) | *4-Way Teacher Ceiling* | ***`98.99%`*** | — | *`0`* | *`0`* | *`1`* | *`0`* | *`1` Bayes-floor tie* |
| `sentences_suite` (`91`) | `3-gram` | `93.41%` | — | `0` | `0` | `1` | `5` | `94.51%` no-case |
| `sentences_suite` (`91`) | `3-gram + 6L` | **`97.80%`** | `28.6%` (`+4/-0`) | `0` | `0` | `0` | `2` | `98.90%` no-case |
| `sentences_suite` (`91`) | `TGRLM04 + 6L` | **`97.80%`** | `17.6%` (`+2/-0`) | `0` | `0` | `0` | `2` | `98.90%` no-case |

### Four Empirical Takeaways

1. **100% Lattice Admission Recall (`DictOrGateMiss = 0`, `SlotCapMiss = 0`):** Standard `(36, 12, 8)` slot caps and `3,500 / 7,500` prefix cutoffs drop zero ground-truth sentences across all suites; widening `slot_cap` adds per-key latency for zero recall gain.
2. **Zero `FreezeLockMiss` on `chime_std` Across 5-Gram & Neural Regimes:** Pre-truncation `untruncated_stage1_frozen` unanimity intersected with Stage-2 holds `FreezeLockMiss` at `0` on `chime_std` across `3-gram + 6L`, `TGRLM04`, `TGRLM04 + 6L`, and `387 MB + 6L` (`100.00%` Hit@5 for `TGRLM04` and `TGRLM04 + 6L`).
3. **Higher-Order Context & 1-Step Lookahead Govern `2code` Beam Recall:** `BeamPruneMiss` drops `97 → 17 → 3` from `3g → TGRLM04 → 387 MB`, while `Top-24` rerank pooling keeps `RerankPoolTruncMiss` at `0–1`. The remaining `17` `BeamPruneMiss`es on `TGRLM04` occur on multi-character `2code` ambiguities that exceed 1-step compound prefix lookahead.
4. **Residual Errors Concentrate in `ModelRankMiss` and `2code` `NeuralFlipRegression`:** Backoff-aware margin gating escalates `TGRLM04 + 6L` on pruned backoffs (`11.4%` on `chime_std` → `98.81%`; `17.3%` on `wanxiang_suite` → `98.25%`), while orthogonal convex fusion and symmetric `<unk>` CJK guarding hold `3-gram + 6L` to `0` `NeuralFlipRegression` on `chime_std` (`98.51%`). Remaining non-tie errors are dominated by `ModelRankMiss` (`9/12` on `TGRLM04 + 6L` `chime_std`, `5/7` on `wanxiang_suite`) and `10–11` `2code` `NeuralFlipRegression` cases.

---

## 3. Unified Orthogonal Log-Linear Scoring Formulation

### Score Decomposition & Convex LM Interpolation

The runtime decoder decomposes every hypothesis score into mutually orthogonal terms across Stage-1 beam DP, Stage-1.5 rescoring, and Stage-2 neural reranking:

1. **Stage-1 Beam (`extend_node`):** `ZhLm` returns a `ZhStepBreakdown` separating `pure_lm1_score` from segmentation/cohesion adjustments (`seg_delta`, `matched_word_w`, `matched_order`, `hist_depth`). Each beam node tracks total `score`, `pure_lm1_score`, and `user_score` independently (`total_span_score = pure_lm1_score + seg_delta + tier_delta + rank_penalty + cs_delta + char_rew + user_delta`).
2. **Stage-1.5 Rescore (`run_beam_dp`):** Adds EOS log-probability (`0.65 * eos_ln_prob_5g` in `5g`; `0.45 * eos_ln_prob_3g` in `3g`) into `pure_lm1_score`, and applies `-char_isolation_penalty` (plus `0.65 * nbest_partition_adjustment` in `3g`) into $S_{\text{seg}}(Y)$.
3. **Stage-2 Neural Fusion (`maybe_rerank_with_neural_with_opts`):** Recovers $S_{\text{chan}} + S_{\text{seg}} = (\text{score} - \text{user\_score}) - \text{pure\_lm1\_score}$, scores eligible candidates with `TGRNN01`, evaluates the orthogonal convex score, and shifts fused scores by `stage1_max - fused_max`:

$$S(Y, \pi \mid X, H) = S_{\text{chan}}(\pi \mid X) + S_{\text{seg}}(Y) + (1 - \lambda)\,\big(S_{\text{lm1}}(Y \mid H) + \alpha\,S_{\text{lm2}}(Y \mid H)\big) + \gamma\,|Y|_{\text{cjk}} + w_{\text{eos}}\,\ln P_{\text{lm2}}(\text{eos} \mid H, Y) + S_{\text{user}}(Y, \pi \mid H, \text{app})$$

| Term | Role | Concrete Rust Source |
| :--- | :--- | :--- |
| $S_{\text{chan}}(\pi \mid X)$ | Input channel log-prior $\ln P(X \mid Y, \pi)$ | `tier_delta + rank_penalty + cs_delta + char_rew` |
| $S_{\text{seg}}(Y)$ | Word-boundary & isolation regularizers | `ZhStepBreakdown.seg_delta` (monotonic `W` backoff rescue), `-char_isolation_penalty`, `nbest_partition_adjustment` |
| $S_{\text{lm1}}(Y \mid H)$ | Stage-1 n-gram LM + Stage-1.5 EOS | `BeamHyp.pure_lm1_score` (`score_zh_5g` / `score_zh_char` + `eos_ln_prob_{5g,3g}`) |
| $S_{\text{lm2}}(Y \mid H)$ | Stage-2 neural conditional log-prob | `TGRNN01` `cand_ll` (+ `eos_lp` with $w_{\text{eos}}$) |
| $\gamma\,|Y|_{\text{cjk}}$ | SNLM per-CJK-character length calibration | `char_gamma * cjk_len` |
| $S_{\text{user}}(Y, \pi \mid H, \text{app})$ | Online personal habits & live entities | `BeamHyp.user_score` (`query_span_delta_at`, `query_bigram_bonus`, `app_affinity_bonus`, `paired_correction_delta`, `live_entities`) |

`TinyTransformerLm` parses per-regime fusion tuples `(lambda_s1, char_gamma, backoff_gate_boost)` from `TGRNN01` header bytes `132..168` (`9 × f32` for `3g`, `5g`, `5g_2code`), falling back to `chime_dev`-calibrated defaults `(0.20, 0.04, 0.00)`, `(0.15, 0.04, 1.10)`, and `(0.00, 0.00, 0.00)` when zeroed. All fusion parameters can be overridden at runtime via `TIGER_NEURAL_{ALPHA,EOS_W,GATE,LAMBDA,GAMMA,BO_GATE}` or `sentence-bench --neural-{alpha,eos-w,gate,lambda,gamma,bo-gate}`.

### Five Orthogonality Invariants

1. **Channel & Segmentation Separation:** `tier_delta`, `rank_penalty`, `cs_delta`, and $S_{\text{seg}}(Y)$ sit outside $(1 - \lambda)$ so Stage-2 LM interpolation preserves input-channel priors and word-boundary structure.
2. **Convex LM Interpolation:** Stage-2 scales `pure_lm1_score` by $(1 - \lambda)$ alongside $\alpha\,S_{\text{lm2}}$, avoiding unigram double-counting and curbing `NeuralFlipRegression` on rare compounds.
3. **Length-Bias Neutrality ($\gamma$):** `char_gamma * cjk_len` offsets SNLM linear log-partition (`pred_log_z = w_z · h + b_z`) drift across candidates with different CJK character counts.
4. **Monotonic `W` Cohesion & Non-Overlapping Partition:** Any secondary phrase dictionary merged into `words_short` maps onto `zh_lm.tsv`'s monotonic `W` curve, scales smoothly by `(hist_depth - matched_order)` under 5-gram backoff (`step_ln_prob_with_order` caps `W ≤ 0.60` at `matched_order >= 4`), and avoids overlapping double-counts inside beam DP.
5. **Post-LM `user_delta` Isolation:** `UserStore` habit deltas (`BeamHyp.user_score`) are excluded from the Stage-2 margin gate (`s1_model_gap = s1_model_score[0] - s1_model_score[1]`) and added back after convex LM fusion so learned habits neither silence Stage-2 nor get reverted by OOV `cand_ll`.

---

## 4. Stage-by-Stage Architecture Rules & Roadmap

### Stages 1 & 2 — Lexicon, Dual-Track ZH/EN & `2code` Compound Lookahead

- **Strict `General` English & Typo Gates:** Keep `min_en_auto_len = 3`, the 3-letter all-caps acronym guard, and mid-sentence `EngTypo` disabled in `AppProfile::General`.
- **`en_auto_signature` Locking for `TGRNN01`:** `TGRNN01` maps every ASCII token `[A-Za-z0-9_.-]*` to a single `EN_ID = 4` (`<en>`), so Stage-2 preserves `#1`'s `en_auto_signature` in `AppProfile::General`.
- **`2code` 1-Step A* Compound Prefix Lookahead:** `ZhLm` builds an `O(1)` 2-character compound cohesion index (`pair_cohesion`, `max_pair_cohesion_first`) for `W >= 1.5` two-character words. During `2code` pruning, `prune_nodes_into` ranks beam nodes by `score + 0.35 · best_pair_w` without mutating `ArenaNode.score`, and incremental DP cache reuse rolls back by `effective_reuse = common_keys.saturating_sub(4)` so incremental and cold `2code` decoding stay bit-consistent.

### Stages 3 & 4 — Beam State, Backoff-Aware Gating & Guarded Reranking

- **4-Codepoint 5-Gram Beam State:** `prune_nodes_into` keys 5-gram diversity on all 4 `fg_hist` codepoints so 4-character bridges (`V + 了 + 一 + 个`) never collapse distinct prefixes prematurely.
- **Backoff-Order-Aware Margin Gating:** Stage-2 checks `s1_model_gap < eff_gate`. On 5-gram diverging spans between `#1` and `#2` that are not lexically anchored (`matched_word_w < 1.2`), `eff_gate` widens from `gate_tau` by `+backoff_gate_boost` when `matched_order <= 2`, and by `+0.5 · backoff_gate_boost` when `matched_order == 3 && hist_depth >= 3`.
- **Top-24 `2code` Pool & Symmetric `<unk>` CJK Guard:** Stage-2 evaluates up to `Top-8` (`std`) or `Top-24` (`2code`) eligible hypotheses, enforcing `en_auto_signature` equality (`General`), unlocked `jx:你 -> 您` protection, and symmetric unlocked CJK `<unk>` blocking (rejecting both `#1 <unk> -> known` and `#1 known -> <unk>` flips).

### Stage 5 — Untruncated Freeze Horizon Safety

- **Pre-Truncation Stage-1 ∧ Post-Stage-2 Unanimity:** `run_beam_dp` computes zero-allocation `untruncated_stage1_frozen` across all `scored_finals` before Top-K truncation (`gap <= 3.0` for pure 3-gram; `gap <= 4.5` when 5-gram or neural is mounted, plus `rank_idx < 8 && gap <= 6.5` for 5-gram) and intersects it with post-Stage-2 `collect_unanimous_frozen`. Spans of kind `SpanKind::IncompleteTail`, `EngAuto`, or `EngTypo` are never frozen.

### Roadmap

- **`TGRNN02` Sub-Lexicon English Buckets:** Split `EN_ID = 4` into `<en_tech>` and `<en_common>` tokens so `en_auto_signature` locking can be relaxed safely for mixed ZH/EN disambiguation.
- **Listwise N-Best QAT Fine-Tuning:** Quantization-aware fine-tune `TGRNN` directly on hard Stage-1 N-best contrasts to reduce the remaining `ModelRankMiss` and `2code` `NeuralFlipRegression` gap toward the 4-way teacher ensemble ceiling.

---

## 5. Multi-Regime Calibration & Evaluation Protocol

### Strict Split Hygiene

- **Calibration Split (Exclusive):** `benchmarks/external/chime_dev.tsv` (`1,258` lines) is the *only* split permitted for joint weight/gate optimization (coordinate ascent, Powell, or MERT over cached N-best lattices).
- **Blind Holdouts:** `chime_holdout.tsv`, `wanxiang_suite.tsv`, `hufu_100.txt`, and [benchmarks/sentences_suite.tsv](../benchmarks/sentences_suite.tsv) are strictly read-only evaluation holdouts.

### Mandatory 4-Regime Gate

Every decoder, dictionary, or LM change must report Top-1, Hit@5, `key_p50`, and `--waterfall` bucket deltas across all four regimes under `--app-profile general` (`NOLEARN`):

1. **`3-gram` Stage-1:** `TIGER_FIVEGRAM_BIN=/nonexistent` + `--no-neural` (`chime_holdout.tsv`, `hufu_100.txt`, `wanxiang_suite.tsv`).
2. **`3-gram + Tiger-Micro-6L`:** `TIGER_FIVEGRAM_BIN=/nonexistent` + `--neural data/tiger-micro-6l.tgrnn`.
3. **`TGRLM04 + Tiger-Micro-6L` (`standard` & `2code`):** `TIGER_FIVEGRAM_BIN=data/tiger-fivegram-trie35m.bin` + `--neural data/tiger-micro-6l.tgrnn`.
4. **Micro-benchmark:** `cargo run --release --bin ime-bench` (cold-start, RSS, keystroke & edit-trace latency).

### Closing the Evaluation Reality Gap (Next-Gen Benchmark Tiers)

1. **Contextual `left_ctx` & Clause-Commit Evaluation:** Honor `cols[3]` (`left_ctx`) in Chime 6-col TSV and evaluate clause-level punctuation auto-commit (`，。` → `committed_history`), matching `TGRLM04`'s `≤ 45`-char clause training distribution.
2. **Effective KSPC (`keys + ; locks + Backspace`):** Measure interactive disambiguation effort alongside zero-lock Top-1, including mixed `2/3/4`-code stochastic typing profiles.
3. **Stateful Personalization Regression Suite:** Multi-turn `enable_user_learning = true` traces verifying 2-commit adaptation, paired `Backspace` suppression, and zero collateral flips in neutral contexts.
