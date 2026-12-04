# AGENTS.md — `tiger-mixed-ime`

Pure safe Rust (`#![forbid(unsafe_code)]`) whole-sentence Tiger 2/3/4-code + modeless English mixed IME engine. See [docs/DESIGN.md](docs/DESIGN.md) for architecture and Scheme-A keybindings.

## Build & Verification

```bash
# Run workspace unit & integration tests
cargo test --release

# Fast core library test loop
cargo test --release -p tiger-core --lib
```

Every crate in `crates/` (except platform FFI shells where needed) enforces `#![forbid(unsafe_code)]`. Keep `tiger-core` zero-platform-coupling.

## Benchmarking Discipline

`Engine::load` automatically mounts `data/sentence-fivegram-mobile.bin` if it exists on disk (or via `TIGER_FIVEGRAM_BIN`). Because 3-gram (`zh_lm.tsv`) and 5-gram (`TCSKNM03`) have different score scales and latency profiles, **every decoder, dictionary, or LM change must be benchmarked in both regimes** under `--app-profile general` (`NOLEARN` baseline):

```bash
# Fetch external corpora into gitignored benchmarks/external/
python3 tools/fetch_external_benchmarks.py

# 1. Force 3-gram mode (ignore data/sentence-fivegram-mobile.bin)
TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --app-profile general --corpus benchmarks/external/chime_holdout.tsv

TIGER_FIVEGRAM_BIN=/nonexistent cargo run --release --bin sentence-bench -- \
  --app-profile general --corpus benchmarks/external/hufu_100.txt

# 2. 5-gram mode (requires data/sentence-fivegram-mobile.bin)
cargo run --release --bin sentence-bench -- \
  --app-profile general --corpus benchmarks/external/chime_holdout.tsv

# 3. Latency / cold-start / edit-trace micro-benchmark
cargo run --release --bin ime-bench
```

* Use `--record benchmarks/history.jsonl --tag <label>` to log comparable runs (`sentence-bench` supports `alt1|alt2` pipe alternatives in expected columns).
* `data/sentence-fivegram-mobile.bin` (~387 MB, gitignored, format `TCSKNM03`) is sourced from `viui798/viui-tiger-sentense` release `v0.3.28` (note: the release zip contains a nested directory prefix).
* Current `AppProfile::General` (`NOLEARN`, `standard`) baseline (`2bb4e06`):
  * **3-gram:** Chime `96.44%` (`98.91%` Hit@5), Wanxiang `95.74%` (`99.25%`), Hufu 100 `91.92%` (`97.98%`), Built-in `94.51%` (`96.70%`); latency `~0.3–0.4 ms` p50 (`2–3.5 ms` p99).
  * **5-gram:** Chime `99.41%` (`100.00%` Hit@5), Wanxiang `98.25%` (`100.00%`), Hufu 100 `97.98%` (`100.00%`), Built-in `97.80%` (`98.90%`); latency `~2.2–2.9 ms` p50 (`7.5–20 ms` p99).

### Do Not Tune Against the Bayes Error Floor

`sentence-bench` resets `Session::new` for every line. Isolated sentences inevitably contain context-free same-code ties where both readings are valid (e.g. `武先生` vs `万先生`, `给你回电话` vs `给您回电话`, `开发账号` vs `开设账号`).

* **Never** hand-tune unigram or tier weights to force Top-1 on contextless proper-noun or politeness ties — doing so regresses the mirror case.
* If the expected sentence is already at `#2` (**Hit@5 = 99%–100%**), letting the user disambiguate with `;` or a 3rd/4th code (or session `committed_history` across sentences) is the intended behavior.

## Core Engine Invariants

1. **Keep modeless ZH/EN mixing; keep `General` English/typo gates strict ([decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * Modeless ZH/EN mixing is a core differentiator over pure-ZH Tiger engines. Do not strip it out, and do not re-enable mid-sentence `EngTypo` in `AppProfile::General` (it causes the bulk of pure-ZH hijacks and English latency overhead for zero accuracy gain on clean mixed text).
   * Keep `min_en_auto_len = 3` and the 3/4-letter non-tech English guards active when `!has_fivegram` in `AppProfile::General`.
2. **Monotonic word cohesion (`W`) across dictionary sources ([lm.rs](crates/tiger-core/src/lm.rs)):**
   * Any secondary phrase table merged at load time (e.g. `tigress_ci`) must map onto the **same monotonic `W` curve** as `zh_lm.tsv`. Never assign higher `W` to low-weight tail phrases than to high-frequency `zh_lm.tsv` words — inverted `W` breaks both 3-gram segmentation and 5-gram OOV rescue.
3. **Strict dictionary subtier ordering ([dict.rs](crates/tiger-core/src/dict.rs), [decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * Within a code bucket, explicit short codes (`is_explicit_short && weight > 0`) must strictly outrank `Stem2` and derived 2/3-code prefixes.
   * When `!config.enable_1jian_stem2`, `SpanKind::Stem2` entries must carry a soft penalty rather than competing at parity.
   * Any `tier_delta` edit on derived prefixes must be verified on **both** 3-gram and 5-gram suites, as 5-gram log-prob scales are sensitive to tier offsets.
4. **Freeze-horizon safety ([decoder.rs](crates/tiger-core/src/decoder.rs)):**
   * Check prefix unanimity across full `final_nodes` before Top-N truncation.
   * Never freeze `EngAuto`, `EngTypo`, or a hypothesis ending in `SpanKind::IncompleteTail`, so backward disambiguation can still repair ZH/EN and partial-code boundaries.

## Multi-Agent Changes

When splitting accuracy work across parallel agents, keep file ownership non-overlapping by stage:
* **LM / word cohesion / N-best scoring:** `crates/tiger-core/src/lm.rs`
* **Dictionary tiers & session FSM:** `crates/tiger-core/src/dict.rs`, `crates/tiger-core/src/session.rs`
* **Lattice, EN/ZH gates, beam search & freeze window:** `crates/tiger-core/src/decoder.rs`
