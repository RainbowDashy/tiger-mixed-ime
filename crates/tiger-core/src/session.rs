use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(not(target_arch = "wasm32"))]
struct StepTimer(Instant);
#[cfg(not(target_arch = "wasm32"))]
impl StepTimer {
    #[inline]
    fn start() -> Self {
        Self(Instant::now())
    }
    #[inline]
    fn elapsed_us(&self) -> u64 {
        self.0.elapsed().as_micros() as u64
    }
}

#[cfg(target_arch = "wasm32")]
struct StepTimer;
#[cfg(target_arch = "wasm32")]
impl StepTimer {
    #[inline]
    fn start() -> Self {
        Self
    }
    #[inline]
    fn elapsed_us(&self) -> u64 {
        0
    }
}
use tiger_store::{CommitSpanRecord, CommitUndoOps, SmartPunctuator};
use tiger_types::{
    CandidateView, DecodeConfig, InputMode, KeyAction, SessionSnapshot, SpanDebug, SpanKind,
};

use crate::decoder::{
    append_with_pangu, decode_lattice_with_extras, needs_pangu_space, trailing_clause_cjk,
    DecodeOutput, DecodeStepTelemetry, ExtraScoringContext, FrozenConstraint,
    IncrementalDecodeCache, LatticeSegment,
};
use crate::dict::TigerDict;
use crate::lexicon::EnglishLexicon;
use crate::lm::is_cjk_char;
use crate::neural::NeuralCancelToken;
use crate::packs::PackOverlay;
use crate::Engine;

static SKIP_NEURAL_SEQ: AtomicU64 = AtomicU64::new(1);

#[inline]
fn skip_neural_token() -> NeuralCancelToken<'static> {
    NeuralCancelToken::new(&SKIP_NEURAL_SEQ, 0)
}

#[inline]
fn is_composing_mode(mode: InputMode) -> bool {
    !matches!(mode, InputMode::Idle | InputMode::QuickSymbol)
}

/// Self-describing reversible atomic input event stored in the uncommitted preedit buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputAtom {
    /// Starts a new uppercase `Cap` segment (`A-Z`).
    CapStart(char),
    /// Appends a character onto the current `Cap` segment (including dual-track lowercase tail).
    CapAppend(char),
    /// Explicit `'` closing an active `CapSpan`.
    CloseCapQuote,
    /// Explicit `'` opening a new `VerbatimSpan` capsule.
    OpenVerbatimQuote,
    /// Explicit `'` closing a non-empty `VerbatimSpan` capsule.
    CloseVerbatimQuote,
    /// Literal character inside an open `VerbatimSpan` capsule.
    VerbatimChar(char),
    /// Lowercase `a-z` character in `DualTrack`.
    DualChar(char),
    /// Mid-sentence `;` rank lock step (`None -> 2 -> 3 -> 4`).
    Semicolon { split_cap_at: Option<usize> },
    /// Upgrades the trailing `tail_len` keys into an `Ident` token and appends `ch`.
    TailIdent { tail_len: usize, ch: char },
    /// Appends `ch` onto an existing trailing `Ident` segment.
    IdentChar(char),
    /// Opens a backtick `` ` `` Pinyin reverse-lookup span (standalone or mid-sentence).
    OpenPinyinBacktick,
    /// Appends `a-z` inside an open `ReverseLookup` Pinyin span.
    PinyinChar(char),
    /// Cycles `locked_rank` (`None -> 2 -> 3 -> 4 -> None`) inside `ReverseLookup`.
    PinyinSemicolon,
    /// Explicitly closes `ReverseLookup` back to `DualTrack` via `'` or `` ` ``.
    ClosePinyinLookup { delimiter: char },
    /// Enters `QuickSymbol` from `Idle` via `;` or `/`.
    QuickSymStart(char),
    /// Appends trigger char inside `QuickSymbol`.
    QuickSymChar(char),
}

#[derive(Debug, Clone)]
struct ParsedBuffer {
    segments: Vec<LatticeSegment>,
    raw_display: String,
    literal_ascii: String,
    structural_mode: InputMode,
}

#[derive(Debug, Clone)]
struct CommittedSpanSlice {
    pre_pangu_start: usize,
    hist_byte_start: usize,
    #[allow(dead_code)]
    hist_byte_end: usize,
    raw_code: String,
    surface: String,
    kind: SpanKind,
}

#[derive(Debug, Clone)]
struct CommitUndoRecord {
    history_len_before: usize,
    spans: Vec<CommittedSpanSlice>,
    /// Per-span undo ops aligned 1:1 with `spans`.
    per_span_undo: Vec<CommitUndoOps>,
    /// Cross-span diverging-slice undo ops `(span_end_exclusive, ops)` for paired
    /// corrections and personal entities; reverted once backspace reaches `idx < span_end_exclusive`.
    scoped_slice_undo: Vec<(usize, CommitUndoOps)>,
    /// Lowest span index already reverted (`spans.len()` initially).
    reverted_from_idx: usize,
}

#[derive(Debug, Clone)]
struct PendingRetype {
    tail_raw_keys: String,
    tail_text: String,
    tail_spans: Vec<(String, String, SpanKind)>,
    left_cjk: Option<char>,
}

#[derive(Debug, Clone, Copy, Default)]
struct TrailingCapSummary {
    cap_len: usize,
    zh_span_count: usize,
    all_tail_complete_zh: bool,
}

pub struct Session {
    config: DecodeConfig,
    atoms: Vec<InputAtom>,
    committed_history: String,
    frozen_prefix: Vec<FrozenConstraint>,
    decode_cache: IncrementalDecodeCache,
    last_committed: Option<String>,
    last_event_note: String,
    last_decode_us: u64,
    cached_mode: InputMode,
    cached_cand_count: usize,
    cached_top_last_span: Option<(SpanKind, usize)>,
    cached_last_eng_cap_len: Option<usize>,
    cached_trailing_cap: Option<TrailingCapSummary>,
    cached_stage1_cand_count: usize,
    cached_stage1_top_last_span: Option<(SpanKind, usize)>,
    page_index: usize,
    punct: SmartPunctuator,
    last_commit: Option<CommitUndoRecord>,
    pending_retype: Option<PendingRetype>,
    last_stage1_candidates: Vec<CandidateView>,
    last_step_telemetry: DecodeStepTelemetry,
    revision: u64,
}

impl Session {
    pub fn new(config: DecodeConfig) -> Self {
        Self {
            config,
            atoms: Vec::new(),
            committed_history: String::new(),
            frozen_prefix: Vec::new(),
            decode_cache: IncrementalDecodeCache::new(),
            last_committed: None,
            last_event_note: "Session initialized (Idle)".to_string(),
            last_decode_us: 0,
            cached_mode: InputMode::Idle,
            cached_cand_count: 0,
            cached_top_last_span: None,
            cached_last_eng_cap_len: None,
            cached_trailing_cap: None,
            cached_stage1_cand_count: 0,
            cached_stage1_top_last_span: None,
            page_index: 0,
            punct: SmartPunctuator::new(),
            last_commit: None,
            pending_retype: None,
            last_stage1_candidates: Vec::new(),
            last_step_telemetry: DecodeStepTelemetry::default(),
            revision: 0,
        }
    }

    /// Monotonic per-session state revision (`0` initially).
    pub fn revision(&self) -> u64 {
        self.revision
    }

    #[inline]
    fn bump_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    /// Lightweight zero-overhead telemetry from the most recent decode step:
    /// `(neural_escalated, stage1_top1_text, stage1_top2_gap, frozen_prefix_len)`.
    pub fn last_step_telemetry(&self) -> (bool, Option<&str>, Option<f64>, usize) {
        (
            self.last_step_telemetry.neural_escalated,
            self.last_step_telemetry.stage1_top1_text.as_deref(),
            self.last_step_telemetry.stage1_top2_gap,
            self.frozen_prefix.len(),
        )
    }

    /// Exact orthogonal score terms `(pure_lm1_score, user_score)` for full candidates from the
    /// most recent decode step (aligned 1:1 with full candidates where `consumed_keys == active_key_count`).
    pub fn last_candidate_orthogonal_scores(&self) -> &[(f64, f64)] {
        &self.last_step_telemetry.candidate_orthogonal_scores
    }

    /// Number of prefix keys reused from `IncrementalDecodeCache` on the most recent decode step.
    pub fn last_prefix_reused_keys(&self) -> usize {
        self.decode_cache.last_prefix_reused_keys()
    }

    pub(crate) fn parsed_segments(&self) -> Vec<LatticeSegment> {
        parse_atoms(&self.atoms).segments
    }

    pub(crate) fn committed_history_str(&self) -> &str {
        &self.committed_history
    }

    pub(crate) fn frozen_prefix_slice(&self) -> &[FrozenConstraint] {
        &self.frozen_prefix
    }

    pub(crate) fn step_telemetry_ref(&self) -> &DecodeStepTelemetry {
        &self.last_step_telemetry
    }

    #[inline]
    fn clear_stage1_display_cache(&mut self) {
        self.last_stage1_candidates.clear();
        self.cached_stage1_cand_count = 0;
        self.cached_stage1_top_last_span = None;
    }

    #[allow(dead_code)]
    pub(crate) fn invalidate_decode_cache(&mut self) {
        self.frozen_prefix.clear();
        self.decode_cache.clear();
        self.clear_stage1_display_cache();
    }

    /// Synchronize surrounding left context from the host editor (tail-capped to 64 chars)
    /// without altering the uncommitted preedit buffer.
    pub fn sync_context(&mut self, surrounding_left: &str) {
        self.pending_retype = None;
        self.clear_stage1_display_cache();
        let chars: Vec<char> = surrounding_left.chars().collect();
        let start = chars.len().saturating_sub(64);
        let tail: String = chars[start..].iter().collect();
        if self.committed_history != tail {
            self.committed_history = tail;
            self.punct.sync_from_history(&self.committed_history);
            self.last_commit = None;
            self.decode_cache.clear();
            self.bump_revision();
        }
    }

    pub fn config(&self) -> &DecodeConfig {
        &self.config
    }

    pub fn set_config(&mut self, engine: &Engine, config: DecodeConfig) -> SessionSnapshot {
        self.bump_revision();
        self.config = config;
        self.frozen_prefix.clear();
        self.decode_cache.clear();
        self.clear_stage1_display_cache();
        self.page_index = 0;
        self.last_committed = None;
        self.last_event_note = "Updated decoder configuration".to_string();
        self.recompute_and_snapshot(engine)
    }

    pub fn reset(&mut self, clear_history: bool, engine: &Engine) -> SessionSnapshot {
        self.bump_revision();
        self.atoms.clear();
        self.frozen_prefix.clear();
        self.decode_cache.clear();
        self.pending_retype = None;
        self.clear_stage1_display_cache();
        self.last_step_telemetry = DecodeStepTelemetry::default();
        self.page_index = 0;
        self.last_committed = None;
        if clear_history {
            self.committed_history.clear();
            self.last_commit = None;
            self.last_event_note = "Reset session and cleared history".to_string();
        } else {
            self.last_event_note = "Cleared preedit buffer".to_string();
        }
        self.punct.sync_from_history(&self.committed_history);
        self.recompute_and_snapshot(engine)
    }

    /// Fast batch evaluation of a complete keystroke sequence (skips redundant intermediate prefix DP
    /// passes when the sequence contains only standard letters, quotes, and semicolons).
    pub fn handle_sequence_fast(&mut self, engine: &Engine, seq: &str) -> SessionSnapshot {
        let mode_blocking_fast = !self.atoms.is_empty()
            && matches!(
                self.cached_mode,
                InputMode::QuickSymbol | InputMode::ReverseLookup
            );
        let starts_idle_semi = self.atoms.is_empty() && seq.starts_with(';');
        let mut saw_upper = false;
        let mut saw_lower_after_upper = false;
        let mut second_upper_after_lower = false;
        let mut has_quote_or_semi = false;
        for ch in seq.chars() {
            if ch == '\'' || ch == ';' {
                has_quote_or_semi = true;
            } else if ch.is_ascii_uppercase() {
                if saw_lower_after_upper {
                    second_upper_after_lower = true;
                }
                saw_upper = true;
            } else if ch.is_ascii_lowercase() && saw_upper {
                saw_lower_after_upper = true;
            }
        }
        let needs_per_key_cap = saw_upper && (has_quote_or_semi || second_upper_after_lower);
        let simple = !seq.is_empty()
            && !mode_blocking_fast
            && !starts_idle_semi
            && !needs_per_key_cap
            && !seq.contains("''")
            && seq
                .chars()
                .all(|c| c.is_ascii_alphabetic() || c == '\'' || c == ';');
        if !simple {
            let mut snap = self.snapshot(engine);
            for ch in seq.chars() {
                let act = if ch == ' ' {
                    KeyAction::Space
                } else {
                    KeyAction::Char { ch }
                };
                snap = self.handle_key(engine, act);
            }
            return snap;
        }

        let mut in_verbatim = false;
        let mut in_cap = false;
        for ch in seq.chars() {
            if in_verbatim {
                if ch == '\'' {
                    if matches!(self.atoms.last(), Some(InputAtom::OpenVerbatimQuote)) {
                        self.atoms.pop();
                    } else {
                        self.atoms.push(InputAtom::CloseVerbatimQuote);
                    }
                    in_verbatim = false;
                } else {
                    self.atoms.push(InputAtom::VerbatimChar(ch));
                }
                continue;
            }
            if ch == '\'' {
                if in_cap {
                    self.atoms.push(InputAtom::CloseCapQuote);
                    in_cap = false;
                } else {
                    self.atoms.push(InputAtom::OpenVerbatimQuote);
                    in_verbatim = true;
                }
                continue;
            }
            if ch == ';' {
                in_cap = false;
                let parsed = parse_atoms(&self.atoms);
                if let Some(LatticeSegment::Dual { keys, locks }) = parsed.segments.last() {
                    if !keys.is_empty() {
                        let cur_lock = locks.last().copied().flatten();
                        if cur_lock == Some(4) {
                            for _ in 0..3 {
                                if matches!(self.atoms.last(), Some(InputAtom::Semicolon { .. })) {
                                    self.atoms.pop();
                                }
                            }
                        } else {
                            self.atoms.push(InputAtom::Semicolon { split_cap_at: None });
                        }
                    }
                }
                continue;
            }
            if ch.is_ascii_uppercase() {
                if in_cap {
                    self.atoms.push(InputAtom::CapAppend(ch));
                } else {
                    self.atoms.push(InputAtom::CapStart(ch));
                    in_cap = true;
                }
            } else if ch.is_ascii_lowercase() {
                if in_cap {
                    self.atoms.push(InputAtom::CapAppend(ch));
                } else {
                    self.atoms.push(InputAtom::DualChar(ch));
                }
            }
        }
        self.page_index = 0;
        self.bump_revision();
        self.recompute_and_snapshot(engine)
    }

    pub fn handle_key(&mut self, engine: &Engine, action: KeyAction) -> SessionSnapshot {
        self.process_key_with_live_context(engine, action, false, None)
    }

    pub fn process_key(&mut self, engine: &Engine, action: KeyAction) -> SessionSnapshot {
        self.process_key_with_live_context(engine, action, false, None)
    }

    pub fn process_key_with_flags(
        &mut self,
        engine: &Engine,
        action: KeyAction,
        secure_input: bool,
    ) -> SessionSnapshot {
        self.process_key_with_live_context(engine, action, secure_input, None)
    }

    pub fn process_key_with_live_context(
        &mut self,
        engine: &Engine,
        action: KeyAction,
        secure_input: bool,
        live_entities: Option<&HashMap<String, f64>>,
    ) -> SessionSnapshot {
        self.process_key_with_options(engine, action, secure_input, live_entities, None, false)
    }

    /// Process a keystroke when the client UI may still be displaying an unrefined Stage-1
    /// candidate list (`client_saw_stage1_only == true`), pinning `SelectCandidate` by displayed
    /// Stage-1 surface text (WYSIWYG) while scoring against synchronous Stage-2.
    pub fn process_key_with_displayed_stage1(
        &mut self,
        engine: &Engine,
        action: KeyAction,
        client_saw_stage1_only: bool,
    ) -> SessionSnapshot {
        self.process_key_with_displayed_stage1_options(
            engine,
            action,
            false,
            None,
            None,
            false,
            client_saw_stage1_only,
        )
    }

    /// Process a keystroke with optional lock-free Stage-2 neural cancellation and two-phase
    /// preedit deferral (`defer_neural_on_preedit`).
    ///
    /// When `defer_neural_on_preedit && engine.has_neural()` and the keystroke is a non-committing
    /// preedit edit in an active composing mode, Stage-2 neural reranking is skipped in `0 ns`
    /// without poisoning `IncrementalDecodeCache`, and the returned snapshot carries
    /// `neural_pending == true`. Commit actions (`Space`, candidate selection, punctuation commit)
    /// ALWAYS run full Stage-2 reranking.
    pub fn process_key_with_options(
        &mut self,
        engine: &Engine,
        action: KeyAction,
        secure_input: bool,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
    ) -> SessionSnapshot {
        self.process_key_with_displayed_stage1_options(
            engine,
            action,
            secure_input,
            live_entities,
            cancel_token,
            defer_neural_on_preedit,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn process_key_with_displayed_stage1_options(
        &mut self,
        engine: &Engine,
        action: KeyAction,
        secure_input: bool,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
        client_saw_stage1_only: bool,
    ) -> SessionSnapshot {
        if secure_input {
            return SessionSnapshot {
                committed: None,
                committed_history: String::new(),
                raw_display: String::new(),
                active_key_count: 0,
                mode: InputMode::Idle,
                preedit_segments: Vec::new(),
                candidates: Vec::new(),
                decode_us: 0,
                last_event_note: "Secure input active: passthrough (no state mutated or recorded)"
                    .to_string(),
                config: self.config.clone(),
                page_index: 0,
                total_pages: 1,
                revision: self.revision,
                neural_pending: false,
            };
        }

        self.bump_revision();
        self.last_committed = None;

        match action {
            KeyAction::Escape => {
                self.atoms.clear();
                self.frozen_prefix.clear();
                self.decode_cache.clear();
                self.pending_retype = None;
                self.clear_stage1_display_cache();
                self.page_index = 0;
                self.last_event_note = "Escape: cleared preedit buffer".to_string();
                self.recompute_and_snapshot_with_options(engine, live_entities, cancel_token, false)
            }
            KeyAction::Backspace => {
                self.handle_backspace(engine, live_entities, cancel_token, defer_neural_on_preedit)
            }
            KeyAction::Space => self.handle_space(engine, live_entities),
            KeyAction::Enter => self.handle_enter(engine, live_entities),
            KeyAction::SelectCandidate { index } => self.handle_select_candidate(
                engine,
                index,
                live_entities,
                client_saw_stage1_only,
            ),
            KeyAction::PageNext => {
                self.handle_page_next(engine, live_entities, cancel_token, defer_neural_on_preedit)
            }
            KeyAction::PagePrev => {
                self.handle_page_prev(engine, live_entities, cancel_token, defer_neural_on_preedit)
            }
            KeyAction::Char { ch } => match ch {
                ' ' => self.handle_space(engine, live_entities),
                '\u{0008}' | '⌫' => self.handle_backspace(
                    engine,
                    live_entities,
                    cancel_token,
                    defer_neural_on_preedit,
                ),
                '\n' => self.handle_enter(engine, live_entities),
                '\u{001b}' => {
                    self.atoms.clear();
                    self.frozen_prefix.clear();
                    self.decode_cache.clear();
                    self.pending_retype = None;
                    self.clear_stage1_display_cache();
                    self.page_index = 0;
                    self.last_event_note = "Escape: cleared preedit buffer".to_string();
                    self.recompute_and_snapshot_with_options(
                        engine,
                        live_entities,
                        cancel_token,
                        false,
                    )
                }
                c => self.handle_printable_char(
                    engine,
                    c,
                    live_entities,
                    cancel_token,
                    defer_neural_on_preedit,
                    client_saw_stage1_only,
                ),
            },
        }
    }

    /// Re-decode the current uncommitted preedit on the warm `IncrementalDecodeCache` with
    /// full Stage-2 neural reranking under `cancel_token`.
    ///
    /// Returns `None` if no neural model is mounted, the buffer is idle/non-composing, or
    /// `cancel_token` is cancelled before/during scoring (leaving `self.frozen_prefix` and
    /// cached candidate metadata untouched).
    pub fn refine_pending_neural(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
    ) -> Option<SessionSnapshot> {
        if !engine.has_neural() || self.atoms.is_empty() {
            return None;
        }
        if cancel_token.is_some_and(|c| c.is_cancelled()) {
            return None;
        }
        let parsed = parse_atoms(&self.atoms);
        if !is_composing_mode(parsed.structural_mode) {
            return None;
        }

        let t0 = StepTimer::start();
        let decoded = self.decode_segments_cached_with_cancel(
            engine,
            &parsed.segments,
            live_entities,
            cancel_token,
        );
        if cancel_token.is_some_and(|c| c.is_cancelled()) {
            return None;
        }

        let elapsed_us = t0.elapsed_us();
        self.last_decode_us = elapsed_us;
        self.frozen_prefix = decoded.updated_frozen.clone();
        self.last_step_telemetry = decoded.telemetry.clone();
        let mode = resolve_effective_mode(&parsed, &decoded);

        let page_size = self.config.page_size.max(1);
        let total_cands = decoded.candidates.len();
        let total_pages = ((total_cands + page_size - 1) / page_size).max(1);
        self.page_index = self.page_index.min(total_pages - 1);
        let start = self.page_index * page_size;
        let end = (start + page_size).min(total_cands);
        let page_candidates = if start < total_cands {
            decoded.candidates[start..end].to_vec()
        } else {
            Vec::new()
        };

        self.cached_mode = mode;
        self.cached_cand_count = page_candidates.len();
        self.cached_top_last_span = decoded
            .candidates
            .first()
            .and_then(|c| c.spans.last())
            .map(|sp| (sp.kind, sp.raw_code.chars().count()));
        self.cached_last_eng_cap_len = decoded.candidates.first().and_then(|c| {
            c.spans
                .iter()
                .rev()
                .find(|sp| sp.kind == SpanKind::EngCap)
                .map(|sp| sp.raw_code.chars().count())
        });
        self.cached_trailing_cap = compute_trailing_cap_summary(&parsed, &decoded);

        Some(SessionSnapshot {
            committed: None,
            committed_history: self.committed_history.clone(),
            raw_display: parsed.raw_display,
            active_key_count: decoded.active_key_count,
            mode,
            preedit_segments: decoded.preedit_segments,
            candidates: page_candidates,
            decode_us: elapsed_us,
            last_event_note: self.last_event_note.clone(),
            config: self.config.clone(),
            page_index: self.page_index,
            total_pages,
            revision: self.revision,
            neural_pending: false,
        })
    }

    pub fn snapshot(&self, engine: &Engine) -> SessionSnapshot {
        let t0 = StepTimer::start();
        let parsed = parse_atoms(&self.atoms);
        let decoded = self.decode_segments_readonly(engine, &parsed.segments, None);
        let decode_us = if self.last_decode_us > 0 {
            self.last_decode_us
        } else {
            t0.elapsed_us()
        };
        let mode = resolve_effective_mode(&parsed, &decoded);
        let page_size = self.config.page_size.max(1);
        let total_cands = decoded.candidates.len();
        let total_pages = ((total_cands + page_size - 1) / page_size).max(1);
        let page_index = self.page_index.min(total_pages - 1);
        let start = page_index * page_size;
        let end = (start + page_size).min(total_cands);
        let page_candidates = if start < total_cands {
            decoded.candidates[start..end].to_vec()
        } else {
            Vec::new()
        };

        SessionSnapshot {
            committed: self.last_committed.clone(),
            committed_history: self.committed_history.clone(),
            raw_display: parsed.raw_display,
            active_key_count: decoded.active_key_count,
            mode,
            preedit_segments: decoded.preedit_segments,
            candidates: page_candidates,
            decode_us,
            last_event_note: self.last_event_note.clone(),
            config: self.config.clone(),
            page_index,
            total_pages,
            revision: self.revision,
            neural_pending: false,
        }
    }

    fn decode_segments_readonly(
        &self,
        engine: &Engine,
        segments: &[LatticeSegment],
        live_entities: Option<&HashMap<String, f64>>,
    ) -> DecodeOutput {
        let (pack_overlay, pack_revision) = engine
            .packs
            .resolve_overlay(&self.config.enabled_packs, &engine.dict);
        let extras = ExtraScoringContext {
            live_entities,
            extra_span_scorer: None,
            cancel_token: None,
        };
        decode_lattice_with_extras(
            segments,
            &self.committed_history,
            &self.frozen_prefix,
            &self.config,
            &engine.dict,
            &engine.lexicon,
            &engine.lm,
            &engine.companion,
            &engine.store,
            &pack_overlay,
            pack_revision,
            engine.engine_revision(),
            &extras,
            None,
        )
    }

    fn decode_segments_cached_with_cancel(
        &mut self,
        engine: &Engine,
        segments: &[LatticeSegment],
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
    ) -> DecodeOutput {
        let (pack_overlay, pack_revision) = engine
            .packs
            .resolve_overlay(&self.config.enabled_packs, &engine.dict);
        let extras = ExtraScoringContext {
            live_entities,
            extra_span_scorer: None,
            cancel_token,
        };
        decode_lattice_with_extras(
            segments,
            &self.committed_history,
            &self.frozen_prefix,
            &self.config,
            &engine.dict,
            &engine.lexicon,
            &engine.lm,
            &engine.companion,
            &engine.store,
            &pack_overlay,
            pack_revision,
            engine.engine_revision(),
            &extras,
            Some(&mut self.decode_cache),
        )
    }

    fn lookup_exact_cached_decode(
        &self,
        engine: &Engine,
        segments: &[LatticeSegment],
        live_entities: Option<&HashMap<String, f64>>,
    ) -> Option<DecodeOutput> {
        let (_, pack_revision) = engine
            .packs
            .resolve_overlay(&self.config.enabled_packs, &engine.dict);
        let extras = ExtraScoringContext {
            live_entities,
            extra_span_scorer: None,
            cancel_token: None,
        };
        self.decode_cache.lookup_exact_full(
            segments,
            &self.committed_history,
            &self.frozen_prefix,
            &self.config,
            &engine.store,
            pack_revision,
            engine.engine_revision(),
            &extras,
        )
    }

    fn recompute_and_snapshot(&mut self, engine: &Engine) -> SessionSnapshot {
        self.recompute_and_snapshot_with_options(engine, None, None, false)
    }

    fn recompute_and_snapshot_with_options(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
    ) -> SessionSnapshot {
        let t0 = StepTimer::start();
        let parsed = parse_atoms(&self.atoms);
        let should_defer = defer_neural_on_preedit
            && engine.has_neural()
            && self.last_committed.is_none()
            && !self.atoms.is_empty()
            && is_composing_mode(parsed.structural_mode);
        let effective_cancel = if should_defer {
            Some(skip_neural_token())
        } else {
            cancel_token
        };
        let decoded = self.decode_segments_cached_with_cancel(
            engine,
            &parsed.segments,
            live_entities,
            effective_cancel,
        );
        let elapsed_us = t0.elapsed_us();
        self.last_decode_us = elapsed_us;
        if !should_defer && !effective_cancel.is_some_and(|c| c.is_cancelled()) {
            self.frozen_prefix = decoded.updated_frozen.clone();
        }
        self.last_step_telemetry = decoded.telemetry.clone();
        let mode = resolve_effective_mode(&parsed, &decoded);

        let page_size = self.config.page_size.max(1);
        let total_cands = decoded.candidates.len();
        let total_pages = ((total_cands + page_size - 1) / page_size).max(1);
        self.page_index = self.page_index.min(total_pages - 1);
        let start = self.page_index * page_size;
        let end = (start + page_size).min(total_cands);
        let page_candidates = if start < total_cands {
            decoded.candidates[start..end].to_vec()
        } else {
            Vec::new()
        };

        self.cached_mode = mode;
        self.cached_cand_count = page_candidates.len();
        self.cached_top_last_span = decoded
            .candidates
            .first()
            .and_then(|c| c.spans.last())
            .map(|sp| (sp.kind, sp.raw_code.chars().count()));
        self.cached_last_eng_cap_len = decoded.candidates.first().and_then(|c| {
            c.spans
                .iter()
                .rev()
                .find(|sp| sp.kind == SpanKind::EngCap)
                .map(|sp| sp.raw_code.chars().count())
        });
        self.cached_trailing_cap = compute_trailing_cap_summary(&parsed, &decoded);
        if should_defer {
            self.last_stage1_candidates = decoded.candidates.clone();
            self.cached_stage1_cand_count = self.cached_cand_count;
            self.cached_stage1_top_last_span = self.cached_top_last_span;
        } else {
            self.clear_stage1_display_cache();
        }

        SessionSnapshot {
            committed: self.last_committed.clone(),
            committed_history: self.committed_history.clone(),
            raw_display: parsed.raw_display,
            active_key_count: decoded.active_key_count,
            mode,
            preedit_segments: decoded.preedit_segments,
            candidates: page_candidates,
            decode_us: elapsed_us,
            last_event_note: self.last_event_note.clone(),
            config: self.config.clone(),
            page_index: self.page_index,
            total_pages,
            revision: self.revision,
            neural_pending: should_defer,
        }
    }

    fn slice_cached_page_snapshot(
        &mut self,
        parsed: ParsedBuffer,
        decoded: DecodeOutput,
    ) -> SessionSnapshot {
        self.last_step_telemetry = decoded.telemetry.clone();
        let mode = resolve_effective_mode(&parsed, &decoded);

        let page_size = self.config.page_size.max(1);
        let total_cands = decoded.candidates.len();
        let total_pages = ((total_cands + page_size - 1) / page_size).max(1);
        self.page_index = self.page_index.min(total_pages - 1);
        let start = self.page_index * page_size;
        let end = (start + page_size).min(total_cands);
        let page_candidates = if start < total_cands {
            decoded.candidates[start..end].to_vec()
        } else {
            Vec::new()
        };

        self.cached_mode = mode;
        self.cached_cand_count = page_candidates.len();
        self.cached_top_last_span = decoded
            .candidates
            .first()
            .and_then(|c| c.spans.last())
            .map(|sp| (sp.kind, sp.raw_code.chars().count()));
        self.cached_last_eng_cap_len = decoded.candidates.first().and_then(|c| {
            c.spans
                .iter()
                .rev()
                .find(|sp| sp.kind == SpanKind::EngCap)
                .map(|sp| sp.raw_code.chars().count())
        });
        self.cached_trailing_cap = compute_trailing_cap_summary(&parsed, &decoded);
        self.clear_stage1_display_cache();

        SessionSnapshot {
            committed: self.last_committed.clone(),
            committed_history: self.committed_history.clone(),
            raw_display: parsed.raw_display,
            active_key_count: decoded.active_key_count,
            mode,
            preedit_segments: decoded.preedit_segments,
            candidates: page_candidates,
            decode_us: 0,
            last_event_note: self.last_event_note.clone(),
            config: self.config.clone(),
            page_index: self.page_index,
            total_pages,
            revision: self.revision,
            neural_pending: false,
        }
    }

    fn handle_page_next(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
    ) -> SessionSnapshot {
        if self.atoms.is_empty() {
            self.page_index = 0;
            self.last_event_note = "PageNext: buffer idle".to_string();
            return self.recompute_and_snapshot_with_options(
                engine,
                live_entities,
                cancel_token,
                false,
            );
        }
        self.page_index = self.page_index.saturating_add(1);
        self.last_event_note = "PageNext: advanced candidate page".to_string();
        let parsed = parse_atoms(&self.atoms);
        if let Some(decoded) =
            self.lookup_exact_cached_decode(engine, &parsed.segments, live_entities)
        {
            return self.slice_cached_page_snapshot(parsed, decoded);
        }
        self.recompute_and_snapshot_with_options(
            engine,
            live_entities,
            cancel_token,
            defer_neural_on_preedit,
        )
    }

    fn handle_page_prev(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
    ) -> SessionSnapshot {
        if self.atoms.is_empty() {
            self.page_index = 0;
            self.last_event_note = "PagePrev: buffer idle".to_string();
            return self.recompute_and_snapshot_with_options(
                engine,
                live_entities,
                cancel_token,
                false,
            );
        }
        self.page_index = self.page_index.saturating_sub(1);
        self.last_event_note = "PagePrev: moved to previous candidate page".to_string();
        let parsed = parse_atoms(&self.atoms);
        if let Some(decoded) =
            self.lookup_exact_cached_decode(engine, &parsed.segments, live_entities)
        {
            return self.slice_cached_page_snapshot(parsed, decoded);
        }
        self.recompute_and_snapshot_with_options(
            engine,
            live_entities,
            cancel_token,
            defer_neural_on_preedit,
        )
    }

    fn handle_backspace(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
    ) -> SessionSnapshot {
        self.page_index = 0;
        if self.atoms.pop().is_some() {
            let parsed = parse_atoms(&self.atoms);
            let new_total = count_active_keys(&parsed.segments);
            let new_horizon = new_total.saturating_sub(self.config.freeze_horizon_keys);
            self.frozen_prefix.retain(|fc| fc.raw_end <= new_horizon);
            self.last_event_note = "Backspace: reverted last input event".to_string();
        } else if let Some(popped) = self.committed_history.pop() {
            self.decode_cache.clear();
            self.punct.sync_from_history(&self.committed_history);
            let cur_len = self.committed_history.len();
            let mut reverted_now = false;
            if let Some(ref mut last_commit) = self.last_commit {
                if cur_len < last_commit.history_len_before {
                    self.last_commit = None;
                    self.pending_retype = None;
                } else {
                    let exact_boundary_idx = last_commit.spans.iter().position(|s| {
                        cur_len == s.hist_byte_start || cur_len == s.pre_pangu_start
                    });
                    let revert_target_idx = exact_boundary_idx.or_else(|| {
                        last_commit
                            .spans
                            .iter()
                            .position(|s| cur_len >= s.pre_pangu_start && cur_len < s.hist_byte_end)
                    });
                    if let Some(idx) = revert_target_idx {
                        if idx < last_commit.reverted_from_idx {
                            let mut to_revert = CommitUndoOps::default();
                            for s_idx in idx..last_commit.reverted_from_idx {
                                if let Some(ops) = last_commit.per_span_undo.get_mut(s_idx) {
                                    to_revert.habit_ops.append(&mut ops.habit_ops);
                                    to_revert.bigram_ops.append(&mut ops.bigram_ops);
                                    to_revert.entity_ops.append(&mut ops.entity_ops);
                                    to_revert.neg_feedback_ops.append(&mut ops.neg_feedback_ops);
                                }
                            }
                            let mut kept_scoped =
                                Vec::with_capacity(last_commit.scoped_slice_undo.len());
                            for (span_hi, mut ops) in last_commit.scoped_slice_undo.drain(..) {
                                if span_hi > idx {
                                    to_revert.habit_ops.append(&mut ops.habit_ops);
                                    to_revert.bigram_ops.append(&mut ops.bigram_ops);
                                    to_revert.entity_ops.append(&mut ops.entity_ops);
                                    to_revert.neg_feedback_ops.append(&mut ops.neg_feedback_ops);
                                } else {
                                    kept_scoped.push((span_hi, ops));
                                }
                            }
                            last_commit.scoped_slice_undo = kept_scoped;
                            last_commit.reverted_from_idx = idx;
                            if !to_revert.is_empty() {
                                engine.store.revert_commit_with_half_life_ticks(
                                    &to_revert,
                                    self.config.habit_half_life_ticks,
                                );
                                reverted_now = true;
                            }
                        }
                    }
                    if let Some(idx) = exact_boundary_idx {
                        let tail_slice = &last_commit.spans[idx..];
                        let mut tail_raw_keys = String::new();
                        let mut tail_text = String::new();
                        let mut tail_spans = Vec::with_capacity(tail_slice.len());
                        for s in tail_slice {
                            tail_raw_keys.push_str(&normalize_raw_keys(&s.raw_code));
                            append_with_pangu(&mut tail_text, &s.surface, self.config.pangu_spacing);
                            tail_spans.push((s.raw_code.clone(), s.surface.clone(), s.kind));
                        }
                        let left_cjk = trailing_clause_cjk(&self.committed_history).map(|c| {
                            if self.config.traditional_output {
                                crate::filter::convert_char_t2s(c)
                            } else {
                                c
                            }
                        });
                        if !tail_raw_keys.is_empty() {
                            self.pending_retype = Some(PendingRetype {
                                tail_raw_keys,
                                tail_text,
                                tail_spans,
                                left_cjk,
                            });
                        } else {
                            self.pending_retype = None;
                        }
                    } else {
                        self.pending_retype = None;
                    }
                }
            } else {
                self.pending_retype = None;
            }
            if reverted_now {
                self.last_event_note =
                    format!("Backspace: deleted committed char '{popped}' & reverted commit habits");
            } else {
                self.last_event_note = format!("Backspace: deleted committed char '{popped}'");
            }
        } else {
            self.last_event_note = "Backspace: buffer already idle".to_string();
        }
        self.recompute_and_snapshot_with_options(
            engine,
            live_entities,
            cancel_token,
            defer_neural_on_preedit,
        )
    }

    fn handle_space(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
    ) -> SessionSnapshot {
        self.page_index = 0;
        if self.atoms.is_empty() {
            self.committed_history.push(' ');
            self.decode_cache.clear();
            self.last_committed = Some(" ".to_string());
            self.last_commit = None;
            self.pending_retype = None;
            self.clear_stage1_display_cache();
            self.last_event_note = "Space (Idle): committed literal space".to_string();
            return self.recompute_and_snapshot_with_options(
                engine,
                live_entities,
                None,
                false,
            );
        }

        let parsed = parse_atoms(&self.atoms);

        // Special handling for bare `;` in QuickSymbol mode when `CompanionAssets` has no `;` entry:
        if let [LatticeSegment::Symbol { trigger }] = parsed.segments.as_slice() {
            if trigger == ";" {
                let custom = engine.store.list_custom_phrases();
                let syms = engine.companion.lookup_symbols(";", &custom, 9);
                self.atoms.clear();
                self.frozen_prefix.clear();
                self.decode_cache.clear();
                let out = if let Some(first) = syms.first() {
                    first.surface.clone()
                } else {
                    self.map_semicolon_punct()
                };
                let committed_chunk = self.append_to_history(&out);
                self.punct.sync_from_history(&self.committed_history);
                self.last_committed = Some(committed_chunk.clone());
                self.last_commit = None;
                self.pending_retype = None;
                self.clear_stage1_display_cache();
                self.last_event_note = format!("Space: committed symbol \"{committed_chunk}\"");
                return self.recompute_and_snapshot_with_options(
                    engine,
                    live_entities,
                    None,
                    false,
                );
            }
        }

        let decoded = self.decode_segments_cached_with_cancel(
            engine,
            &parsed.segments,
            live_entities,
            None,
        );
        self.atoms.clear();
        self.frozen_prefix.clear();
        self.decode_cache.clear();
        self.clear_stage1_display_cache();

        if !decoded.candidates.is_empty() {
            let committed_chunk = self.record_and_commit_candidate(engine, &decoded.candidates, 0);
            if committed_chunk.is_empty() {
                self.last_committed = None;
                self.last_event_note = "Space: cancelled empty span".to_string();
            } else {
                self.last_committed = Some(committed_chunk.clone());
                self.last_event_note =
                    format!("Space: committed #1 candidate \"{committed_chunk}\"");
            }
        } else if parsed.literal_ascii.is_empty() {
            self.pending_retype = None;
            self.last_committed = None;
            self.last_event_note = "Space: cancelled empty capsule".to_string();
        } else {
            let committed_chunk = self.append_to_history(&parsed.literal_ascii);
            self.last_committed = Some(committed_chunk.clone());
            self.last_commit = None;
            self.pending_retype = None;
            self.last_event_note = format!("Space: committed \"{committed_chunk}\"");
        }
        self.recompute_and_snapshot_with_options(engine, live_entities, None, false)
    }

    fn handle_enter(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
    ) -> SessionSnapshot {
        self.page_index = 0;
        self.pending_retype = None;
        self.clear_stage1_display_cache();
        if self.atoms.is_empty() {
            self.last_event_note = "Enter (Idle): no raw preedit to commit".to_string();
            return self.recompute_and_snapshot_with_options(
                engine,
                live_entities,
                None,
                false,
            );
        }

        let parsed = parse_atoms(&self.atoms);
        let raw_text = parsed.literal_ascii;
        self.atoms.clear();
        self.frozen_prefix.clear();
        self.decode_cache.clear();
        self.last_commit = None;

        if !raw_text.is_empty() {
            let committed_chunk = self.append_to_history(&raw_text);
            self.last_committed = Some(committed_chunk.clone());
            self.last_event_note = format!("Enter: committed raw ASCII \"{committed_chunk}\"");
        } else {
            self.last_event_note = "Enter: cleared empty control marker".to_string();
        }
        self.recompute_and_snapshot_with_options(engine, live_entities, None, false)
    }

    fn handle_select_candidate(
        &mut self,
        engine: &Engine,
        index: usize,
        live_entities: Option<&HashMap<String, f64>>,
        client_saw_stage1_only: bool,
    ) -> SessionSnapshot {
        if index == 0 || self.atoms.is_empty() {
            self.last_event_note = format!("SelectCandidate({index}): ignored");
            return self.recompute_and_snapshot_with_options(
                engine,
                live_entities,
                None,
                false,
            );
        }

        let pinned_s1_cand = if client_saw_stage1_only && !self.last_stage1_candidates.is_empty() {
            let page_size = self.config.page_size.max(1);
            let s1_total = self.last_stage1_candidates.len();
            let s1_pages = ((s1_total + page_size - 1) / page_size).max(1);
            let clamped_page = self.page_index.min(s1_pages - 1);
            let s1_global_idx = clamped_page * page_size + (index - 1);
            Some(self.last_stage1_candidates.get(s1_global_idx).cloned())
        } else {
            None
        };

        let parsed = parse_atoms(&self.atoms);
        let decoded = self.decode_segments_cached_with_cancel(
            engine,
            &parsed.segments,
            live_entities,
            None,
        );
        if let Some(s1_opt) = pinned_s1_cand {
            let s1_len = self.last_stage1_candidates.len();
            self.clear_stage1_display_cache();
            if let Some(s1_cand) = s1_opt {
                self.commit_pinned_stage1_candidate(engine, &decoded, &s1_cand, index);
            } else {
                self.last_event_note = format!("Candidate #{index} out of range (have {s1_len})");
            }
        } else {
            self.clear_stage1_display_cache();
            self.commit_candidate_from_decoded(engine, &decoded, index);
        }
        self.recompute_and_snapshot_with_options(engine, live_entities, None, false)
    }

    fn commit_pinned_stage1_candidate(
        &mut self,
        engine: &Engine,
        decoded: &DecodeOutput,
        s1_cand: &CandidateView,
        index: usize,
    ) {
        let matched_s2_idx = decoded
            .candidates
            .iter()
            .position(|c| c.text == s1_cand.text && c.consumed_keys == s1_cand.consumed_keys)
            .or_else(|| decoded.candidates.iter().position(|c| c.text == s1_cand.text));

        let (committed_chunk, consumed_keys) = if let Some(s2_idx) = matched_s2_idx {
            let effective_idx = if decoded
                .candidates
                .first()
                .is_some_and(|top| top.text == decoded.candidates[s2_idx].text)
            {
                0
            } else {
                s2_idx
            };
            let ck = decoded.candidates[s2_idx].consumed_keys;
            let chunk = if effective_idx == s2_idx {
                self.record_and_commit_candidate(engine, &decoded.candidates, s2_idx)
            } else {
                // Stage-2 already ranked the clicked surface at #1: commit without override habit!
                let single = std::slice::from_ref(&decoded.candidates[s2_idx]);
                self.record_and_commit_candidate(engine, single, 0)
            };
            (chunk, ck)
        } else {
            let ck = s1_cand.consumed_keys;
            let chunk = if decoded
                .candidates
                .first()
                .map_or(true, |top| top.text == s1_cand.text)
            {
                let single = std::slice::from_ref(s1_cand);
                self.record_and_commit_candidate(engine, single, 0)
            } else {
                let pair = [decoded.candidates[0].clone(), s1_cand.clone()];
                self.record_and_commit_candidate(engine, &pair, 1)
            };
            (chunk, ck)
        };

        let is_partial = consumed_keys > 0 && consumed_keys < decoded.active_key_count;
        if is_partial {
            drop_leading_key_atoms(&mut self.atoms, consumed_keys);
        } else {
            self.atoms.clear();
        }
        self.frozen_prefix.clear();
        self.decode_cache.clear();
        self.page_index = 0;
        self.last_committed = Some(committed_chunk.clone());
        if is_partial {
            self.last_event_note = format!(
                "Selected partial candidate #{index} (consumed {consumed_keys} keys): committed \"{committed_chunk}\""
            );
        } else {
            self.last_event_note =
                format!("Selected candidate #{index}: committed \"{committed_chunk}\"");
        }
    }

    fn commit_candidate_from_decoded(
        &mut self,
        engine: &Engine,
        decoded: &DecodeOutput,
        index: usize,
    ) {
        let page_size = self.config.page_size.max(1);
        let total_cands = decoded.candidates.len();
        let total_pages = ((total_cands + page_size - 1) / page_size).max(1);
        let clamped_page = self.page_index.min(total_pages - 1);
        let global_idx = clamped_page * page_size + (index - 1);

        if global_idx < total_cands {
            let consumed_keys = decoded.candidates[global_idx].consumed_keys;
            let is_partial = consumed_keys > 0 && consumed_keys < decoded.active_key_count;
            let committed_chunk =
                self.record_and_commit_candidate(engine, &decoded.candidates, global_idx);
            if is_partial {
                drop_leading_key_atoms(&mut self.atoms, consumed_keys);
            } else {
                self.atoms.clear();
            }
            self.frozen_prefix.clear();
            self.decode_cache.clear();
            self.page_index = 0;
            self.last_committed = Some(committed_chunk.clone());
            if is_partial {
                self.last_event_note = format!(
                    "Selected partial candidate #{index} (consumed {consumed_keys} keys): committed \"{committed_chunk}\""
                );
            } else {
                self.last_event_note =
                    format!("Selected candidate #{index}: committed \"{committed_chunk}\"");
            }
        } else {
            self.last_event_note = format!(
                "Candidate #{index} out of range (have {})",
                total_cands
            );
        }
    }

    fn handle_printable_char(
        &mut self,
        engine: &Engine,
        ch: char,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
        client_saw_stage1_only: bool,
    ) -> SessionSnapshot {
        if !ch.is_ascii_digit() {
            self.page_index = 0;
        }
        let parsed = parse_atoms(&self.atoms);
        let cur_mode = if self.atoms.is_empty() {
            InputMode::Idle
        } else {
            self.cached_mode
        };

        // 1. Inside `VerbatimSpan`: single quote `'` closes (or commits paired single quote if empty `''` and smart_punctuation); all other printable chars append!
        if cur_mode == InputMode::VerbatimSpan {
            self.page_index = 0;
            if ch == '\'' {
                if matches!(self.atoms.last(), Some(InputAtom::OpenVerbatimQuote)) {
                    self.atoms.pop();
                    if self.config.smart_punctuation {
                        let mut combined = String::new();
                        if !self.atoms.is_empty() {
                            let rem_parsed = parse_atoms(&self.atoms);
                            let rem_decoded = self.decode_segments_cached_with_cancel(
                                engine,
                                &rem_parsed.segments,
                                live_entities,
                                None,
                            );
                            combined.push_str(&self.flush_preedit_for_punct(
                                engine,
                                &rem_decoded,
                                &rem_parsed,
                            ));
                        } else {
                            self.last_commit = None;
                        }
                        self.pending_retype = None;
                        let sq = self.punct.next_paired_single_quote();
                        combined.push_str(&self.append_to_history(sq));
                        self.last_committed = Some(combined.clone());
                        self.last_event_note =
                            format!("Empty '' shortcut: committed paired quote \"{combined}\"");
                    } else {
                        self.last_event_note = "Cancelled empty '' verbatim capsule".to_string();
                    }
                } else {
                    self.atoms.push(InputAtom::CloseVerbatimQuote);
                    self.last_event_note =
                        "Closed '...' verbatim English capsule -> DualTrack".to_string();
                }
            } else {
                self.atoms.push(InputAtom::VerbatimChar(ch));
                self.last_event_note = format!("VerbatimSpan: appended literal '{ch}'");
            }
            return self.recompute_and_snapshot_with_options(
                engine,
                live_entities,
                cancel_token,
                defer_neural_on_preedit,
            );
        }

        // 2. Inside `ReverseLookup` (`` `... `` Pinyin reverse lookup, standalone or mid-sentence):
        if cur_mode == InputMode::ReverseLookup {
            let (py_raw_empty, py_lock) = match parsed.segments.last() {
                Some(LatticeSegment::Pinyin {
                    raw, locked_rank, ..
                }) => (raw.is_empty(), *locked_rank),
                _ => (true, None),
            };

            if ch == '`' {
                if py_raw_empty {
                    self.atoms.pop();
                    let mut combined = String::new();
                    if !self.atoms.is_empty() {
                        let rem_parsed = parse_atoms(&self.atoms);
                        let rem_decoded = self.decode_segments_cached_with_cancel(
                            engine,
                            &rem_parsed.segments,
                            live_entities,
                            None,
                        );
                        combined.push_str(&self.flush_preedit_for_punct(
                            engine,
                            &rem_decoded,
                            &rem_parsed,
                        ));
                    } else {
                        self.last_commit = None;
                    }
                    self.pending_retype = None;
                    combined.push_str(&self.append_to_history("`"));
                    self.last_committed = Some(combined);
                    self.last_event_note = "Double backtick ``: committed literal '`'".to_string();
                } else {
                    self.atoms
                        .push(InputAtom::ClosePinyinLookup { delimiter: '`' });
                    self.last_event_note =
                        "Closed `...` Pinyin reverse lookup -> DualTrack".to_string();
                }
                return self.recompute_and_snapshot_with_options(
                    engine,
                    live_entities,
                    cancel_token,
                    defer_neural_on_preedit,
                );
            }

            if ch == '\'' {
                if py_raw_empty {
                    self.atoms.pop();
                    self.last_event_note = "Cancelled empty ` reverse lookup".to_string();
                } else {
                    self.atoms
                        .push(InputAtom::ClosePinyinLookup { delimiter: '\'' });
                    self.last_event_note =
                        "Closed `...' Pinyin reverse lookup -> DualTrack".to_string();
                }
                return self.recompute_and_snapshot_with_options(
                    engine,
                    live_entities,
                    cancel_token,
                    defer_neural_on_preedit,
                );
            }

            if ch == ';' {
                if !py_raw_empty {
                    if py_lock == Some(4) {
                        for _ in 0..3 {
                            if matches!(self.atoms.last(), Some(InputAtom::PinyinSemicolon)) {
                                self.atoms.pop();
                            }
                        }
                        self.last_event_note =
                            "ReverseLookup ';': cycled rank lock back to unlocked".to_string();
                    } else {
                        self.atoms.push(InputAtom::PinyinSemicolon);
                        let next_r = match py_lock {
                            None => 2,
                            Some(2) => 3,
                            _ => 4,
                        };
                        self.last_event_note =
                            format!("ReverseLookup ';': pinned homophone rank lock to #{next_r}");
                    }
                } else {
                    self.last_event_note =
                        "ReverseLookup: type pinyin letters before ';'".to_string();
                }
                return self.recompute_and_snapshot_with_options(
                    engine,
                    live_entities,
                    cancel_token,
                    defer_neural_on_preedit,
                );
            }

            if ch.is_ascii_lowercase() {
                self.atoms.push(InputAtom::PinyinChar(ch));
                self.last_event_note = format!("ReverseLookup: appended '{ch}'");
                return self.recompute_and_snapshot_with_options(
                    engine,
                    live_entities,
                    cancel_token,
                    defer_neural_on_preedit,
                );
            }

            if ch.is_ascii_uppercase() {
                if py_raw_empty {
                    self.atoms.pop();
                } else {
                    self.atoms
                        .push(InputAtom::ClosePinyinLookup { delimiter: '\'' });
                }
                self.atoms.push(InputAtom::CapStart(ch));
                self.last_event_note = format!("Closed ReverseLookup -> CapSpan '{ch}'");
                return self.recompute_and_snapshot_with_options(
                    engine,
                    live_entities,
                    cancel_token,
                    defer_neural_on_preedit,
                );
            }

            if ch.is_ascii_digit() {
                let digit_val = (ch as u8 - b'0') as usize;
                if !py_raw_empty
                    && (1..=9).contains(&digit_val)
                    && (parsed.segments.len() == 1 || digit_val <= self.cached_cand_count)
                {
                    return self.handle_select_candidate(
                        engine,
                        digit_val,
                        live_entities,
                        client_saw_stage1_only,
                    );
                }
                if py_raw_empty {
                    self.atoms.pop();
                }
                let rem_parsed = parse_atoms(&self.atoms);
                let rem_decoded = self.decode_segments_cached_with_cancel(
                    engine,
                    &rem_parsed.segments,
                    live_entities,
                    None,
                );
                return self.commit_current_and_punct(
                    engine,
                    &rem_decoded,
                    &rem_parsed,
                    ch,
                    live_entities,
                );
            }

            if py_raw_empty {
                self.atoms.pop();
            }
            let rem_parsed = parse_atoms(&self.atoms);
            let rem_decoded = self.decode_segments_cached_with_cancel(
                engine,
                &rem_parsed.segments,
                live_entities,
                None,
            );
            return self.commit_current_and_punct(
                engine,
                &rem_decoded,
                &rem_parsed,
                ch,
                live_entities,
            );
        }

        // 3. Inside `QuickSymbol` (`;x` or `/xx` started from `Idle`):
        if cur_mode == InputMode::QuickSymbol {
            let trigger = match parsed.segments.last() {
                Some(LatticeSegment::Symbol { trigger }) => trigger.clone(),
                _ => String::new(),
            };

            if trigger.starts_with(';') {
                if trigger == ";" && (ch.is_ascii_lowercase() || ch == ';') {
                    self.atoms.push(InputAtom::QuickSymChar(ch));
                    let new_trigger = format!(";{ch}");
                    let custom = engine.store.list_custom_phrases();
                    let syms = engine.companion.lookup_symbols(&new_trigger, &custom, 9);
                    if self.config.quick_symbol_auto_commit
                        && !syms.is_empty()
                        && syms[0].trigger == new_trigger
                    {
                        self.atoms.clear();
                        self.frozen_prefix.clear();
                        self.decode_cache.clear();
                        let sym_out =
                            if self.config.enable_post_filters && self.config.traditional_output {
                                crate::filter::simplified_to_traditional(&syms[0].surface)
                            } else {
                                syms[0].surface.clone()
                            };
                        let committed_chunk = self.append_to_history(&sym_out);
                        self.punct.sync_from_history(&self.committed_history);
                        self.last_committed = Some(committed_chunk.clone());
                        self.last_commit = None;
                        self.pending_retype = None;
                        self.last_event_note = format!(
                            "QuickSymbol \"{new_trigger}\": auto-committed \"{committed_chunk}\""
                        );
                    } else {
                        self.last_event_note = format!("QuickSymbol: trigger \"{new_trigger}\"");
                    }
                    return self.recompute_and_snapshot_with_options(
                        engine,
                        live_entities,
                        cancel_token,
                        false,
                    );
                }

                if trigger.len() >= 2 && ch.is_ascii_digit() {
                    let digit_val = (ch as u8 - b'0') as usize;
                    if (1..=9).contains(&digit_val) && digit_val <= self.cached_cand_count {
                        return self.handle_select_candidate(
                            engine,
                            digit_val,
                            live_entities,
                            client_saw_stage1_only,
                        );
                    }
                }

                // Commit `;` (via SmartPunctuator when `trigger == ";"`, or #1 symbol when `trigger.len() >= 2`) and process `ch`!
                let prefix_commit = if trigger == ";" {
                    self.atoms.clear();
                    self.frozen_prefix.clear();
                    self.decode_cache.clear();
                    let semi_out = self.map_semicolon_punct();
                    let c = self.append_to_history(&semi_out);
                    self.punct.sync_from_history(&self.committed_history);
                    self.last_commit = None;
                    self.pending_retype = None;
                    c
                } else {
                    let decoded = self.decode_segments_cached_with_cancel(
                        engine,
                        &parsed.segments,
                        live_entities,
                        None,
                    );
                    self.flush_preedit_for_punct(engine, &decoded, &parsed)
                };

                let mut snap = self.handle_printable_char(
                    engine,
                    ch,
                    live_entities,
                    cancel_token,
                    false,
                    false,
                );
                let mut combined = prefix_commit;
                if let Some(c2) = &snap.committed {
                    combined.push_str(c2);
                }
                self.last_committed = Some(combined.clone());
                snap.committed = Some(combined);
                snap.neural_pending = false;
                return snap;
            }

            if trigger.starts_with('/') {
                if ch.is_ascii_digit() {
                    let digit_val = (ch as u8 - b'0') as usize;
                    let custom = engine.store.list_custom_phrases();
                    let extended = format!("{trigger}{ch}");
                    let continues_trigger = custom
                        .iter()
                        .any(|p| p.enabled && p.code.starts_with(&extended))
                        || !engine.companion.lookup_symbols(&extended, &custom, 1).is_empty();
                    let cur_syms = engine.companion.lookup_symbols(&trigger, &custom, 9);
                    if !continues_trigger
                        && (1..=9).contains(&digit_val)
                        && digit_val <= cur_syms.len()
                    {
                        return self.handle_select_candidate(
                            engine,
                            digit_val,
                            live_entities,
                            client_saw_stage1_only,
                        );
                    }
                    self.atoms.push(InputAtom::QuickSymChar(ch));
                    self.page_index = 0;
                    self.last_event_note = format!("Slash symbol: appended '{ch}'");
                    return self.recompute_and_snapshot_with_options(
                        engine,
                        live_entities,
                        cancel_token,
                        false,
                    );
                }

                if ch.is_ascii_lowercase() || matches!(ch, '_' | '-' | '.') {
                    self.atoms.push(InputAtom::QuickSymChar(ch));
                    self.page_index = 0;
                    self.last_event_note = format!("Slash symbol: appended '{ch}'");
                    return self.recompute_and_snapshot_with_options(
                        engine,
                        live_entities,
                        cancel_token,
                        false,
                    );
                }

                let decoded = self.decode_segments_cached_with_cancel(
                    engine,
                    &parsed.segments,
                    live_entities,
                    None,
                );
                return self.commit_current_and_punct(
                    engine,
                    &decoded,
                    &parsed,
                    ch,
                    live_entities,
                );
            }
        }

        // 4. Backtick `` ` `` in `Idle`, `DualTrack`, or `CapSpan` opens `ReverseLookup`!
        if ch == '`' {
            self.atoms.push(InputAtom::OpenPinyinBacktick);
            self.last_event_note =
                "Opened ` Pinyin reverse lookup (shows Tiger code + root split)".to_string();
            return self.recompute_and_snapshot_with_options(
                engine,
                live_entities,
                cancel_token,
                defer_neural_on_preedit,
            );
        }

        // 5. Single quote `'` in `CapSpan` (or unclosed unknown `Cap` word) vs `Idle`/`DualTrack`:
        if ch == '\'' {
            let close_unclosed_cap = if cur_mode == InputMode::CapSpan {
                true
            } else if let Some(LatticeSegment::Cap {
                raw,
                explicit_close: false,
            }) = parsed.segments.last()
            {
                !self.trailing_cap_resolved_as_known_word_plus_zh(engine, raw, true)
            } else {
                false
            };
            if close_unclosed_cap {
                self.atoms.push(InputAtom::CloseCapQuote);
                self.last_event_note =
                    "Quote in CapSpan: explicitly locked EngCap token -> DualTrack".to_string();
            } else {
                self.atoms.push(InputAtom::OpenVerbatimQuote);
                self.last_event_note =
                    "Opened '...' VerbatimSpan capsule (shielded from Tiger Code)".to_string();
            }
            return self.recompute_and_snapshot_with_options(
                engine,
                live_entities,
                cancel_token,
                defer_neural_on_preedit,
            );
        }

        // 6. `;` from `Idle` enters `QuickSymbol`; `;` in `DualTrack` cycles mid-sentence rank lock!
        if ch == ';' {
            if self.atoms.is_empty() {
                self.atoms.push(InputAtom::QuickSymStart(';'));
                self.last_event_note = "Entered ';' QuickSymbol mode".to_string();
                return self.recompute_and_snapshot_with_options(
                    engine,
                    live_entities,
                    cancel_token,
                    false,
                );
            }

            if let Some(LatticeSegment::Dual { keys, locks }) = parsed.segments.last() {
                if !keys.is_empty() {
                    let cur_lock = locks.last().copied().flatten();
                    if cur_lock == Some(4) {
                        for _ in 0..3 {
                            if matches!(self.atoms.last(), Some(InputAtom::Semicolon { .. })) {
                                self.atoms.pop();
                            }
                        }
                        self.last_event_note =
                            "Semicolon: cycled rank lock back to unlocked".to_string();
                    } else {
                        self.atoms.push(InputAtom::Semicolon { split_cap_at: None });
                        let next_r = match cur_lock {
                            None => 2,
                            Some(2) => 3,
                            _ => 4,
                        };
                        self.last_event_note =
                            format!("Semicolon: pinned mid-sentence rank lock to #{next_r}");
                    }
                    return self.recompute_and_snapshot_with_options(
                        engine,
                        live_entities,
                        cancel_token,
                        defer_neural_on_preedit,
                    );
                }
            }

            if let Some(LatticeSegment::Cap {
                raw,
                explicit_close: false,
            }) = parsed.segments.last()
            {
                if cur_mode == InputMode::DualTrack {
                    let cap_chars_len = raw.chars().count();
                    let cap_span_len = self.cached_last_eng_cap_len.unwrap_or(1);
                    if cap_span_len < cap_chars_len {
                        self.atoms.push(InputAtom::Semicolon {
                            split_cap_at: Some(cap_span_len),
                        });
                        self.last_event_note =
                            "Semicolon: pinned mid-sentence rank lock to #2".to_string();
                        return self.recompute_and_snapshot_with_options(
                            engine,
                            live_entities,
                            cancel_token,
                            defer_neural_on_preedit,
                        );
                    }
                }
            }

            self.last_event_note = "Semicolon: no active Tiger span boundary to lock".to_string();
            return self.recompute_and_snapshot_with_options(
                engine,
                live_entities,
                cancel_token,
                defer_neural_on_preedit,
            );
        }

        // 7. `/` from `Idle` enters `QuickSymbol` (`/rq`, `/sj`, `/gh`, etc.)!
        if self.atoms.is_empty() && ch == '/' {
            self.atoms.push(InputAtom::QuickSymStart('/'));
            self.last_event_note = "Entered '/' slash symbol/phrase mode".to_string();
            return self.recompute_and_snapshot_with_options(
                engine,
                live_entities,
                cancel_token,
                false,
            );
        }

        // 8. Inside `CapSpan`: `A-Z`, `a-z`, `0-9`, `_`, `-`, `.` stay in `Cap`!
        if cur_mode == InputMode::CapSpan {
            self.page_index = 0;
            if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.') {
                self.atoms.push(InputAtom::CapAppend(ch));
                self.last_event_note = format!("CapSpan: appended '{ch}'");
                return self.recompute_and_snapshot_with_options(
                    engine,
                    live_entities,
                    cancel_token,
                    defer_neural_on_preedit,
                );
            }
            let decoded = self.decode_segments_cached_with_cancel(
                engine,
                &parsed.segments,
                live_entities,
                None,
            );
            return self.commit_current_and_punct(
                engine,
                &decoded,
                &parsed,
                ch,
                live_entities,
            );
        }

        // 9. In `Idle` or `DualTrack`:
        if ch.is_ascii_uppercase() {
            let continue_unclosed_cap = matches!(
                parsed.segments.last(),
                Some(LatticeSegment::Cap {
                    raw,
                    explicit_close: false,
                }) if !self.trailing_cap_resolved_as_known_word_plus_zh(engine, raw, false)
            );
            if continue_unclosed_cap {
                self.atoms.push(InputAtom::CapAppend(ch));
                self.last_event_note = format!("CapSpan: appended '{ch}'");
            } else {
                self.atoms.push(InputAtom::CapStart(ch));
                self.last_event_note = format!("Uppercase '{ch}': entered CapSpan");
            }
            return self.recompute_and_snapshot_with_options(
                engine,
                live_entities,
                cancel_token,
                defer_neural_on_preedit,
            );
        }

        if ch.is_ascii_lowercase() {
            if matches!(
                parsed.segments.last(),
                Some(LatticeSegment::Cap {
                    explicit_close: false,
                    ..
                })
            ) {
                self.atoms.push(InputAtom::CapAppend(ch));
            } else {
                self.atoms.push(InputAtom::DualChar(ch));
            }
            self.last_event_note = format!("DualTrack: appended '{ch}'");
            return self.recompute_and_snapshot_with_options(
                engine,
                live_entities,
                cancel_token,
                defer_neural_on_preedit,
            );
        }

        // 10. Digits `0..=9` in `Idle` or `DualTrack`:
        if ch.is_ascii_digit() {
            if self.atoms.is_empty() {
                self.page_index = 0;
                let s = ch.to_string();
                let committed_chunk = self.append_to_history(&s);
                self.last_committed = Some(committed_chunk);
                self.last_commit = None;
                self.pending_retype = None;
                self.last_event_note = format!("Digit '{ch}' (Idle): committed");
                return self.recompute_and_snapshot_with_options(
                    engine,
                    live_entities,
                    cancel_token,
                    false,
                );
            }

            if matches!(parsed.segments.last(), Some(LatticeSegment::Ident { .. })) {
                self.atoms.push(InputAtom::IdentChar(ch));
                self.page_index = 0;
                self.last_event_note = format!("Ident token: appended digit '{ch}'");
                return self.recompute_and_snapshot_with_options(
                    engine,
                    live_entities,
                    cancel_token,
                    defer_neural_on_preedit,
                );
            }

            let use_stage1_display =
                client_saw_stage1_only && !self.last_stage1_candidates.is_empty();
            let displayed_top_last_span = if use_stage1_display {
                self.cached_stage1_top_last_span
            } else {
                self.cached_top_last_span
            };
            let displayed_cand_count = if use_stage1_display {
                self.cached_stage1_cand_count
            } else {
                self.cached_cand_count
            };

            let top_ends_with_en = displayed_top_last_span
                .map(|(kind, _)| kind == SpanKind::EngAuto)
                .unwrap_or(false);

            let digit_val = (ch as u8 - b'0') as usize;
            if top_ends_with_en || digit_val == 0 || digit_val > displayed_cand_count {
                let tail_len = if top_ends_with_en {
                    displayed_top_last_span.map(|(_, len)| len).unwrap_or(1)
                } else {
                    0
                };
                self.atoms.push(InputAtom::TailIdent { tail_len, ch });
                self.page_index = 0;
                self.last_event_note =
                    format!("Appended digit '{ch}' to trailing identifier token");
                return self.recompute_and_snapshot_with_options(
                    engine,
                    live_entities,
                    cancel_token,
                    defer_neural_on_preedit,
                );
            }

            return self.handle_select_candidate(
                engine,
                digit_val,
                live_entities,
                client_saw_stage1_only,
            );
        }

        // 11. Identifier connectors `.`, `-`, `_`, `/`, `:` right after an Ident or English token:
        if matches!(ch, '.' | '-' | '_' | '/' | ':') {
            if matches!(parsed.segments.last(), Some(LatticeSegment::Ident { .. })) {
                self.atoms.push(InputAtom::IdentChar(ch));
                self.last_event_note = format!("Ident token: appended '{ch}'");
                return self.recompute_and_snapshot_with_options(
                    engine,
                    live_entities,
                    cancel_token,
                    defer_neural_on_preedit,
                );
            }
            let use_stage1_display =
                client_saw_stage1_only && !self.last_stage1_candidates.is_empty();
            let displayed_top_last_span = if use_stage1_display {
                self.cached_stage1_top_last_span
            } else {
                self.cached_top_last_span
            };
            if let Some((kind, tail_len)) = displayed_top_last_span {
                if kind == SpanKind::EngAuto {
                    self.atoms.push(InputAtom::TailIdent { tail_len, ch });
                    self.last_event_note = format!("Extended English token with '{ch}'");
                    return self.recompute_and_snapshot_with_options(
                        engine,
                        live_entities,
                        cancel_token,
                        defer_neural_on_preedit,
                    );
                }
            }
        }

        // 12. Standalone / auto-commit smart punctuation:
        let decoded = self.decode_segments_cached_with_cancel(
            engine,
            &parsed.segments,
            live_entities,
            None,
        );
        self.commit_current_and_punct(engine, &decoded, &parsed, ch, live_entities)
    }

    fn flush_preedit_for_punct(
        &mut self,
        engine: &Engine,
        decoded: &DecodeOutput,
        parsed: &ParsedBuffer,
    ) -> String {
        let mut chunk = String::new();
        if !self.atoms.is_empty() {
            if !decoded.candidates.is_empty() {
                chunk = self.record_and_commit_candidate(engine, &decoded.candidates, 0);
            } else if !parsed.literal_ascii.is_empty() {
                chunk = self.append_to_history(&parsed.literal_ascii);
                self.last_commit = None;
                self.pending_retype = None;
            } else {
                self.pending_retype = None;
            }
            self.atoms.clear();
            self.frozen_prefix.clear();
            self.decode_cache.clear();
            self.clear_stage1_display_cache();
        }
        chunk
    }

    fn commit_current_and_punct(
        &mut self,
        engine: &Engine,
        decoded: &DecodeOutput,
        parsed: &ParsedBuffer,
        punct: char,
        live_entities: Option<&HashMap<String, f64>>,
    ) -> SessionSnapshot {
        self.page_index = 0;
        let had_preedit = !self.atoms.is_empty();
        let mut combined = self.flush_preedit_for_punct(engine, decoded, parsed);
        if !had_preedit {
            self.last_commit = None;
        }
        self.pending_retype = None;
        self.clear_stage1_display_cache();
        let mapped = self.map_smart_punct(punct);
        combined.push_str(&self.append_to_history(&mapped));
        self.decode_cache.clear();
        self.last_committed = Some(combined.clone());
        self.last_event_note = format!("Committed \"{combined}\"");
        self.recompute_and_snapshot_with_options(engine, live_entities, None, false)
    }

    fn map_smart_punct(&mut self, punct: char) -> String {
        if !self.config.smart_punctuation {
            return punct.to_string();
        }
        self.punct
            .map_punct(punct, &self.committed_history, true)
            .unwrap_or_else(|| punct.to_string())
    }

    fn map_semicolon_punct(&mut self) -> String {
        if !self.config.smart_punctuation {
            return ";".to_string();
        }
        self.punct
            .map_punct(';', &self.committed_history, true)
            .unwrap_or_else(|| "；".to_string())
    }

    fn record_and_commit_candidate(
        &mut self,
        engine: &Engine,
        candidates: &[CandidateView],
        cand_idx: usize,
    ) -> String {
        let prev_pending = self.pending_retype.take();
        let Some(chosen) = candidates.get(cand_idx) else {
            return String::new();
        };
        if chosen.text.is_empty() {
            return String::new();
        }

        let top1_spans: &[SpanDebug] = candidates
            .first()
            .map(|c| c.spans.as_slice())
            .unwrap_or(&[]);
        let mut top1_intervals: Vec<(usize, usize, &SpanDebug)> =
            Vec::with_capacity(top1_spans.len());
        let mut t_off = 0usize;
        for tsp in top1_spans {
            let t_len = tsp.raw_code.chars().count();
            top1_intervals.push((t_off, t_off + t_len, tsp));
            t_off += t_len;
        }

        let mut chosen_intervals: Vec<(usize, usize, usize, usize, &SpanDebug)> =
            Vec::with_capacity(chosen.spans.len());
        let mut c_off = 0usize;
        let mut c_norm_off = 0usize;
        let mut new_stripped_raw = String::new();
        for sp in &chosen.spans {
            let c_len = sp.raw_code.chars().count();
            let norm = normalize_raw_keys(&sp.raw_code);
            let n_len = norm.chars().count();
            new_stripped_raw.push_str(&norm);
            chosen_intervals.push((c_off, c_off + c_len, c_norm_off, c_norm_off + n_len, sp));
            c_off += c_len;
            c_norm_off += n_len;
        }

        let chosen_simplified_text = if chosen.spans.is_empty() {
            chosen.text.clone()
        } else {
            let mut s = String::with_capacity(chosen.text.len());
            for sp in &chosen.spans {
                if !sp.surface.is_empty() {
                    append_with_pangu(&mut s, &sp.surface, self.config.pangu_spacing);
                }
            }
            s
        };

        let mut span_to_slice_idx: Vec<Option<usize>> = Vec::with_capacity(chosen.spans.len());
        let mut next_slice_idx = 0usize;
        for sp in &chosen.spans {
            if sp.surface.is_empty() {
                span_to_slice_idx.push(None);
            } else {
                span_to_slice_idx.push(Some(next_slice_idx));
                next_slice_idx += 1;
            }
        }
        let total_slices = next_slice_idx;

        let initial_prev_cjk = trailing_clause_cjk(&self.committed_history).map(|c| {
            if self.config.traditional_output {
                crate::filter::convert_char_t2s(c)
            } else {
                c
            }
        });
        let matched_pending = prev_pending.as_ref().filter(|p| {
            !p.tail_raw_keys.is_empty()
                && new_stripped_raw == p.tail_raw_keys
                && chosen_simplified_text != p.tail_text
                && initial_prev_cjk == p.left_cjk
        });

        let pending_intervals: Vec<(usize, usize, &str, &str, SpanKind)> =
            if let Some(p) = matched_pending {
                let mut v = Vec::with_capacity(p.tail_spans.len());
                let mut p_off = 0usize;
                for (rc, surf, k) in &p.tail_spans {
                    let plen = normalize_raw_keys(rc).chars().count();
                    v.push((p_off, p_off + plen, rc.as_str(), surf.as_str(), *k));
                    p_off += plen;
                }
                v
            } else {
                Vec::new()
            };

        let top1_score_gap = if cand_idx > 0 {
            candidates
                .first()
                .map(|top1| (top1.score - chosen.score).max(0.0))
                .unwrap_or(0.0)
        } else {
            0.0
        };
        let override_total_jump = if cand_idx > 0 {
            (top1_score_gap + 0.65).clamp(1.0, 5.5)
        } else if matched_pending.is_some() {
            2.2
        } else {
            0.0
        };

        let mut records: Vec<(Option<usize>, CommitSpanRecord)> =
            Vec::with_capacity(chosen.spans.len());
        let mut record_jump_kind: Vec<u8> = Vec::with_capacity(chosen.spans.len());
        let mut diff_span_count = 0usize;
        let mut running_prev_cjk = initial_prev_cjk;

        for (span_idx, &(raw_start, raw_end, norm_start, norm_end, sp)) in
            chosen_intervals.iter().enumerate()
        {
            if sp.kind == SpanKind::PinyinLookup && !sp.surface.is_empty() {
                engine
                    .store
                    .record_reverse_lookup(&sp.surface, &engine.companion);
            }
            if !sp.raw_code.is_empty() && sp.kind != SpanKind::QuickSymbol {
                let exact_top1 = top1_intervals
                    .iter()
                    .find(|&&(ts, te, _)| ts == raw_start && te == raw_end)
                    .map(|&(_, _, tsp)| tsp);
                let differs_from_top1 = if cand_idx > 0 && raw_end > raw_start {
                    match exact_top1 {
                        Some(tsp) => tsp.surface != sp.surface,
                        None => top1_intervals
                            .iter()
                            .any(|&(ts, te, _)| ts < raw_end && te > raw_start),
                    }
                } else {
                    false
                };

                let exact_pending = pending_intervals
                    .iter()
                    .find(|&&(ps, pe, _, _, _)| ps == norm_start && pe == norm_end);
                let differs_from_retype = if matched_pending.is_some() && norm_end > norm_start {
                    match exact_pending {
                        Some(&(_, _, _, psurf, _)) => psurf != sp.surface,
                        None => pending_intervals
                            .iter()
                            .any(|&(ps, pe, _, _, _)| ps < norm_end && pe > norm_start),
                    }
                } else {
                    false
                };

                let beaten_top1_surface = if cand_idx > 0 {
                    exact_top1
                        .filter(|tsp| tsp.raw_code == sp.raw_code && tsp.surface != sp.surface)
                        .map(|tsp| tsp.surface.clone())
                } else if matched_pending.is_some() {
                    exact_pending
                        .filter(|&&(_, _, prc, psurf, _)| prc == sp.raw_code && psurf != sp.surface)
                        .map(|&(_, _, _, psurf, _)| psurf.to_string())
                } else {
                    None
                };

                let mid_sentence_semi_lock = sp.locked_rank.is_some() && running_prev_cjk.is_some();
                let is_active_override =
                    differs_from_top1 || mid_sentence_semi_lock || differs_from_retype;

                let top1_mod_or_case = differs_from_top1
                    && top1_intervals
                        .iter()
                        .filter(|&&(ts, te, _)| ts < raw_end && te > raw_start)
                        .any(|&(_, _, tsp)| {
                            crosses_modality_or_case(sp.kind, &sp.surface, tsp.kind, &tsp.surface)
                        });
                let retype_mod_or_case = differs_from_retype
                    && pending_intervals
                        .iter()
                        .filter(|&&(ps, pe, _, _, _)| ps < norm_end && pe > norm_start)
                        .any(|&(_, _, _, psurf, pkind)| {
                            crosses_modality_or_case(sp.kind, &sp.surface, pkind, psurf)
                        });
                let is_modality_or_case_override = top1_mod_or_case || retype_mod_or_case;

                let is_single_cjk = {
                    let mut chars = sp.surface.chars();
                    matches!((chars.next(), chars.next()), (Some(c), None) if is_cjk_char(c))
                };
                let is_standalone_single_cjk =
                    chosen.spans.len() == 1 && running_prev_cjk.is_none() && is_single_cjk;

                let jump_tag = if is_standalone_single_cjk && !is_modality_or_case_override {
                    0u8
                } else if differs_from_top1 {
                    diff_span_count += 1;
                    1u8
                } else if differs_from_retype {
                    diff_span_count += 1;
                    2u8
                } else {
                    0u8
                };

                records.push((
                    span_to_slice_idx[span_idx],
                    CommitSpanRecord {
                        prev_char: running_prev_cjk,
                        raw_code: sp.raw_code.clone(),
                        surface: sp.surface.clone(),
                        was_semicolon_locked: sp.locked_rank.is_some(),
                        beaten_top1_surface,
                        is_active_override,
                        is_modality_or_case_override,
                        is_standalone_single_cjk,
                        margin_jump_nats: None,
                    },
                ));
                record_jump_kind.push(jump_tag);
            }
            running_prev_cjk = sp.surface.chars().last().filter(|&c| is_cjk_char(c));
        }

        if diff_span_count > 0 {
            let denom = diff_span_count as f64;
            for ((_, rec), tag) in records.iter_mut().zip(record_jump_kind.into_iter()) {
                rec.margin_jump_nats = match tag {
                    1 => Some((override_total_jump / denom).clamp(0.8, 5.5)),
                    2 => Some((2.2 / denom).clamp(0.8, 5.5)),
                    _ => None,
                };
            }
        }

        let mut per_span_undo: Vec<CommitUndoOps> = vec![CommitUndoOps::default(); total_slices];
        let mut scoped_slice_undo: Vec<(usize, CommitUndoOps)> = Vec::new();
        let half_life_ticks = self.config.habit_half_life_ticks;

        if self.config.enable_user_learning {
            engine.store.advance_commit_tick();
            if !records.is_empty() {
                for (slice_idx_opt, rec) in &records {
                    if !rec.is_active_override {
                        continue;
                    }
                    let mut span_ops = engine.store.record_commit_with_half_life_ticks(
                        std::slice::from_ref(rec),
                        &chosen_simplified_text,
                        half_life_ticks,
                    );
                    if !span_ops.is_empty() {
                        if let Some(s_idx) = *slice_idx_opt {
                            let slot = &mut per_span_undo[s_idx];
                            slot.habit_ops.append(&mut span_ops.habit_ops);
                            slot.bigram_ops.append(&mut span_ops.bigram_ops);
                            slot.entity_ops.append(&mut span_ops.entity_ops);
                            slot.neg_feedback_ops.append(&mut span_ops.neg_feedback_ops);
                        } else {
                            scoped_slice_undo.push((total_slices, span_ops));
                        }
                    }
                }

                let map_span_end_to_slice_end = |c_hi: usize| -> usize {
                    span_to_slice_idx[..c_hi.min(span_to_slice_idx.len())]
                        .iter()
                        .rev()
                        .find_map(|&opt| opt.map(|i| i + 1))
                        .unwrap_or(total_slices)
                };

                let mut promoted_entity: Option<(String, String)> = None;
                let mut recorded_paired: Option<(String, String, String)> = None;
                if cand_idx > 0 {
                    if let Some((div_raw, rej_text, pref_text, _c_lo, c_hi)) =
                        minimal_diverging_slice(
                            &chosen.spans,
                            top1_spans,
                            self.config.pangu_spacing,
                        )
                    {
                        let mut slice_ops = CommitUndoOps::default();
                        if let Some(nf_op) =
                            engine.store.record_paired_correction_with_half_life_ticks(
                                &div_raw,
                                &rej_text,
                                &pref_text,
                                half_life_ticks,
                            )
                        {
                            slice_ops.neg_feedback_ops.push(nf_op);
                            recorded_paired =
                                Some((div_raw.clone(), rej_text.clone(), pref_text.clone()));
                        }
                        if is_personal_entity_surface(&pref_text) {
                            if let Some(eop) =
                                engine.store.record_personal_entity_with_half_life_ticks(
                                    &div_raw,
                                    &pref_text,
                                    Some(override_total_jump),
                                    half_life_ticks,
                                )
                            {
                                slice_ops.entity_ops.push(eop);
                                promoted_entity = Some((div_raw, pref_text));
                            }
                        }
                        if !slice_ops.is_empty() {
                            scoped_slice_undo
                                .push((map_span_end_to_slice_end(c_hi), slice_ops));
                        }
                    }
                }
                if let Some(pending) = matched_pending {
                    let (div_raw, rej_text, pref_text, _c_lo, c_hi) =
                        minimal_diverging_slice_pending(
                            &chosen.spans,
                            &pending.tail_spans,
                            self.config.pangu_spacing,
                        )
                        .unwrap_or_else(|| {
                            (
                                pending.tail_raw_keys.clone(),
                                pending.tail_text.clone(),
                                chosen_simplified_text.clone(),
                                0,
                                chosen.spans.len(),
                            )
                        });
                    let mut slice_ops = CommitUndoOps::default();
                    let already_paired = recorded_paired.as_ref().is_some_and(|(r, rej, pref)| {
                        r == &div_raw && rej == &rej_text && pref == &pref_text
                    });
                    if !already_paired {
                        if let Some(nf_op) =
                            engine.store.record_paired_correction_with_half_life_ticks(
                                &div_raw,
                                &rej_text,
                                &pref_text,
                                half_life_ticks,
                            )
                        {
                            slice_ops.neg_feedback_ops.push(nf_op);
                        }
                    }
                    if is_personal_entity_surface(&pref_text)
                        && promoted_entity.as_ref() != Some(&(div_raw.clone(), pref_text.clone()))
                    {
                        if let Some(eop) =
                            engine.store.record_personal_entity_with_half_life_ticks(
                                &div_raw,
                                &pref_text,
                                Some(override_total_jump),
                                half_life_ticks,
                            )
                        {
                            slice_ops.entity_ops.push(eop);
                        }
                    }
                    if !slice_ops.is_empty() {
                        scoped_slice_undo.push((map_span_end_to_slice_end(c_hi), slice_ops));
                    }
                }
            }
        }

        let convert_trad = self.config.enable_post_filters && self.config.traditional_output;
        let history_len_before = self.committed_history.len();
        let mut committed_slices: Vec<CommittedSpanSlice> = Vec::with_capacity(chosen.spans.len());
        if chosen.spans.is_empty() {
            append_with_pangu(
                &mut self.committed_history,
                &chosen.text,
                self.config.pangu_spacing,
            );
        } else {
            for sp in &chosen.spans {
                if sp.surface.is_empty() {
                    continue;
                }
                let display_surface = if convert_trad {
                    crate::filter::simplified_to_traditional(&sp.surface)
                } else {
                    sp.surface.clone()
                };
                let pre_pangu_start = self.committed_history.len();
                if self.config.pangu_spacing {
                    if let (Some(left), Some(right)) = (
                        self.committed_history.chars().last(),
                        display_surface.chars().next(),
                    ) {
                        if needs_pangu_space(left, right) {
                            self.committed_history.push(' ');
                        }
                    }
                }
                let hist_byte_start = self.committed_history.len();
                self.committed_history.push_str(&display_surface);
                let hist_byte_end = self.committed_history.len();
                committed_slices.push(CommittedSpanSlice {
                    pre_pangu_start,
                    hist_byte_start,
                    hist_byte_end,
                    raw_code: sp.raw_code.clone(),
                    surface: sp.surface.clone(),
                    kind: sp.kind,
                });
            }
        }
        let committed_chunk = self.committed_history[history_len_before..].to_string();
        if chosen
            .text
            .chars()
            .any(|c| matches!(c, '“' | '”' | '‘' | '’'))
        {
            self.punct.sync_from_history(&self.committed_history);
        }

        if !committed_slices.is_empty() {
            let span_count = committed_slices.len();
            self.last_commit = Some(CommitUndoRecord {
                history_len_before,
                spans: committed_slices,
                per_span_undo,
                scoped_slice_undo,
                reverted_from_idx: span_count,
            });
        } else {
            self.last_commit = None;
        }

        committed_chunk
    }

    fn append_to_history(&mut self, addition: &str) -> String {
        if addition.is_empty() {
            return String::new();
        }
        let prev_len = self.committed_history.len();
        append_with_pangu(&mut self.committed_history, addition, self.config.pangu_spacing);
        self.committed_history[prev_len..].to_string()
    }

    fn trailing_cap_resolved_as_known_word_plus_zh(
        &self,
        engine: &Engine,
        raw: &str,
        require_tech_for_single_zh: bool,
    ) -> bool {
        let Some(summary) = self.cached_trailing_cap else {
            return false;
        };
        let raw_len = raw.chars().count();
        if summary.cap_len <= 1
            || summary.cap_len >= raw_len
            || !summary.all_tail_complete_zh
            || summary.zh_span_count == 0
        {
            return false;
        }
        let cap_prefix: String = raw.chars().take(summary.cap_len).collect();
        let cap_lower = cap_prefix.to_ascii_lowercase();
        let (pack_overlay, _) = engine
            .packs
            .resolve_overlay(&self.config.enabled_packs, &engine.dict);
        let lex = pack_overlay
            .lookup_en(&cap_lower)
            .or_else(|| engine.lexicon.exact(&cap_lower));
        let Some(entry) = lex else {
            return false;
        };
        if entry.is_tech || entry.surface != cap_lower {
            return true;
        }
        if summary.cap_len >= 5 {
            if require_tech_for_single_zh {
                summary.zh_span_count >= 2
            } else {
                summary.zh_span_count >= 1
            }
        } else if require_tech_for_single_zh {
            summary.zh_span_count >= 3
        } else {
            summary.zh_span_count >= 1
        }
    }
}

fn compute_trailing_cap_summary(
    parsed: &ParsedBuffer,
    decoded: &DecodeOutput,
) -> Option<TrailingCapSummary> {
    let Some(LatticeSegment::Cap {
        raw,
        explicit_close: false,
    }) = parsed.segments.last()
    else {
        return None;
    };
    let seg_len = raw.chars().count();
    let seg_start = decoded.active_key_count.saturating_sub(seg_len);
    let top = decoded.candidates.first()?;
    let mut cursor = 0usize;
    let mut cap_len: Option<usize> = None;
    let mut zh_span_count = 0usize;
    let mut all_tail_complete_zh = true;
    let mut has_tail = false;
    for sp in &top.spans {
        let slen = sp.raw_code.chars().count();
        let sp_start = cursor;
        let sp_end = cursor + slen;
        cursor = sp_end;
        if sp_end <= seg_start {
            continue;
        }
        if cap_len.is_none() {
            if sp_start == seg_start && sp.kind == SpanKind::EngCap {
                cap_len = Some(slen);
                continue;
            } else {
                return None;
            }
        }
        has_tail = true;
        if matches!(
            sp.kind,
            SpanKind::Single1
                | SpanKind::Primary2
                | SpanKind::Stem2
                | SpanKind::Primary3
                | SpanKind::Primary4
                | SpanKind::Redundant3
                | SpanKind::Redundant4
                | SpanKind::EngAuto
                | SpanKind::CustomPhrase
        ) {
            zh_span_count += 1;
        } else {
            all_tail_complete_zh = false;
        }
    }
    Some(TrailingCapSummary {
        cap_len: cap_len?,
        zh_span_count,
        all_tail_complete_zh: has_tail && all_tail_complete_zh,
    })
}

/// Feed a raw keystroke sequence through a fresh non-learning `Session` without mutating user store.
pub(crate) fn replay_keystrokes_readonly(
    engine: &Engine,
    keystrokes: &str,
    config: &DecodeConfig,
) -> Session {
    let mut cfg = config.clone();
    cfg.enable_user_learning = false;
    let mut session = Session::new(cfg);
    for ch in keystrokes.chars() {
        let action = match ch {
            ' ' => KeyAction::Space,
            '\n' => KeyAction::Enter,
            '\u{0008}' | '⌫' => KeyAction::Backspace,
            c => KeyAction::Char { ch: c },
        };
        let _ = session.handle_key(engine, action);
    }
    session
}

/// Deterministically fold self-describing `InputAtom`s into structured lattice segments.
fn parse_atoms(atoms: &[InputAtom]) -> ParsedBuffer {
    let mut segments: Vec<LatticeSegment> = Vec::new();
    let mut pinyin_close_delims: Vec<char> = Vec::new();
    let mut mode = InputMode::Idle;

    for &atom in atoms {
        match atom {
            InputAtom::CapStart(c) => {
                segments.push(LatticeSegment::Cap {
                    raw: c.to_string(),
                    explicit_close: false,
                });
                pinyin_close_delims.push('\'');
                mode = InputMode::CapSpan;
            }
            InputAtom::CapAppend(c) => {
                if let Some(LatticeSegment::Cap { raw, .. }) = segments.last_mut() {
                    raw.push(c);
                } else {
                    segments.push(LatticeSegment::Cap {
                        raw: c.to_string(),
                        explicit_close: false,
                    });
                    pinyin_close_delims.push('\'');
                }
                mode = InputMode::CapSpan;
            }
            InputAtom::CloseCapQuote => {
                if let Some(LatticeSegment::Cap { explicit_close, .. }) = segments.last_mut() {
                    *explicit_close = true;
                }
                mode = InputMode::DualTrack;
            }
            InputAtom::OpenVerbatimQuote => {
                segments.push(LatticeSegment::Verbatim {
                    raw: String::new(),
                    is_open: true,
                });
                pinyin_close_delims.push('\'');
                mode = InputMode::VerbatimSpan;
            }
            InputAtom::CloseVerbatimQuote => {
                if let Some(LatticeSegment::Verbatim { is_open, .. }) = segments.last_mut() {
                    *is_open = false;
                }
                mode = InputMode::DualTrack;
            }
            InputAtom::VerbatimChar(c) => {
                if let Some(LatticeSegment::Verbatim { raw, .. }) = segments.last_mut() {
                    raw.push(c);
                }
                mode = InputMode::VerbatimSpan;
            }
            InputAtom::DualChar(c) => {
                if let Some(LatticeSegment::Dual { keys, locks }) = segments.last_mut() {
                    keys.push(c);
                    locks.push(None);
                } else {
                    segments.push(LatticeSegment::Dual {
                        keys: c.to_string(),
                        locks: vec![None, None],
                    });
                    pinyin_close_delims.push('\'');
                }
                mode = InputMode::DualTrack;
            }
            InputAtom::Semicolon { split_cap_at } => {
                if let Some(split_idx) = split_cap_at {
                    if let Some(LatticeSegment::Cap {
                        raw,
                        explicit_close,
                    }) = segments.last_mut()
                    {
                        let chars: Vec<char> = raw.chars().collect();
                        if split_idx < chars.len() {
                            let cap_part: String = chars[..split_idx].iter().collect();
                            let dual_part: String = chars[split_idx..].iter().collect();
                            *raw = cap_part;
                            *explicit_close = true;
                            let mut locks = vec![None; dual_part.len() + 1];
                            locks[dual_part.len()] = Some(2);
                            segments.push(LatticeSegment::Dual {
                                keys: dual_part,
                                locks,
                            });
                            pinyin_close_delims.push('\'');
                        }
                    }
                } else if let Some(LatticeSegment::Dual { keys, locks }) = segments.last_mut() {
                    if !keys.is_empty() {
                        let pos = keys.len();
                        locks[pos] = match locks[pos] {
                            None => Some(2),
                            Some(2) => Some(3),
                            Some(3) => Some(4),
                            _ => None,
                        };
                    }
                }
                mode = InputMode::DualTrack;
            }
            InputAtom::TailIdent { tail_len, ch } => {
                match segments.last_mut() {
                    Some(LatticeSegment::Dual { keys, locks }) if tail_len > 0 => {
                        let take = tail_len.min(keys.len());
                        let split_at = keys.len() - take;
                        let ident_prefix = keys[split_at..].to_string();
                        keys.truncate(split_at);
                        locks.truncate(split_at + 1);
                        if keys.is_empty() {
                            segments.pop();
                            pinyin_close_delims.pop();
                        }
                        let mut ident = ident_prefix;
                        ident.push(ch);
                        segments.push(LatticeSegment::Ident { raw: ident });
                        pinyin_close_delims.push('\'');
                    }
                    Some(LatticeSegment::Cap {
                        raw,
                        explicit_close,
                    }) if !*explicit_close && tail_len > 0 => {
                        let chars: Vec<char> = raw.chars().collect();
                        let take = tail_len.min(chars.len().saturating_sub(1));
                        let split_at = chars.len() - take;
                        let cap_part: String = chars[..split_at].iter().collect();
                        let mut ident: String = chars[split_at..].iter().collect();
                        *raw = cap_part;
                        *explicit_close = true;
                        ident.push(ch);
                        segments.push(LatticeSegment::Ident { raw: ident });
                        pinyin_close_delims.push('\'');
                    }
                    Some(LatticeSegment::Ident { raw }) => {
                        raw.push(ch);
                    }
                    _ => {
                        segments.push(LatticeSegment::Ident {
                            raw: ch.to_string(),
                        });
                        pinyin_close_delims.push('\'');
                    }
                }
                mode = InputMode::DualTrack;
            }
            InputAtom::IdentChar(c) => {
                if let Some(LatticeSegment::Ident { raw }) = segments.last_mut() {
                    raw.push(c);
                } else {
                    segments.push(LatticeSegment::Ident {
                        raw: c.to_string(),
                    });
                    pinyin_close_delims.push('\'');
                }
                mode = InputMode::DualTrack;
            }
            InputAtom::OpenPinyinBacktick => {
                segments.push(LatticeSegment::Pinyin {
                    raw: String::new(),
                    is_open: true,
                    locked_rank: None,
                });
                pinyin_close_delims.push('\'');
                mode = InputMode::ReverseLookup;
            }
            InputAtom::PinyinChar(c) => {
                if let Some(LatticeSegment::Pinyin {
                    raw, locked_rank, ..
                }) = segments.last_mut()
                {
                    raw.push(c);
                    *locked_rank = None;
                } else {
                    segments.push(LatticeSegment::Pinyin {
                        raw: c.to_string(),
                        is_open: true,
                        locked_rank: None,
                    });
                    pinyin_close_delims.push('\'');
                }
                mode = InputMode::ReverseLookup;
            }
            InputAtom::PinyinSemicolon => {
                if let Some(LatticeSegment::Pinyin {
                    raw, locked_rank, ..
                }) = segments.last_mut()
                {
                    if !raw.is_empty() {
                        *locked_rank = match *locked_rank {
                            None => Some(2),
                            Some(2) => Some(3),
                            Some(3) => Some(4),
                            _ => None,
                        };
                    }
                }
                mode = InputMode::ReverseLookup;
            }
            InputAtom::ClosePinyinLookup { delimiter } => {
                if let Some(LatticeSegment::Pinyin { is_open, .. }) = segments.last_mut() {
                    *is_open = false;
                    if let Some(d) = pinyin_close_delims.last_mut() {
                        *d = delimiter;
                    }
                }
                mode = InputMode::DualTrack;
            }
            InputAtom::QuickSymStart(c) => {
                segments.push(LatticeSegment::Symbol {
                    trigger: c.to_string(),
                });
                pinyin_close_delims.push('\'');
                mode = InputMode::QuickSymbol;
            }
            InputAtom::QuickSymChar(c) => {
                if let Some(LatticeSegment::Symbol { trigger }) = segments.last_mut() {
                    trigger.push(c);
                } else {
                    segments.push(LatticeSegment::Symbol {
                        trigger: c.to_string(),
                    });
                    pinyin_close_delims.push('\'');
                }
                mode = InputMode::QuickSymbol;
            }
        }
    }

    let mut raw_display = String::new();
    let mut literal_ascii = String::new();

    for (seg_idx, seg) in segments.iter().enumerate() {
        match seg {
            LatticeSegment::Verbatim { raw, is_open } => {
                raw_display.push('\'');
                raw_display.push_str(raw);
                if !*is_open {
                    raw_display.push('\'');
                }
                literal_ascii.push_str(raw);
            }
            LatticeSegment::Ident { raw } => {
                raw_display.push_str(raw);
                literal_ascii.push_str(raw);
            }
            LatticeSegment::Cap {
                raw,
                explicit_close,
            } => {
                raw_display.push_str(raw);
                if *explicit_close {
                    raw_display.push('\'');
                }
                literal_ascii.push_str(raw);
            }
            LatticeSegment::Dual { keys, locks } => {
                for (i, ch) in keys.chars().enumerate() {
                    raw_display.push(ch);
                    literal_ascii.push(ch);
                    if let Some(Some(r)) = locks.get(i + 1) {
                        raw_display.push(';');
                        raw_display.push_str(&r.to_string());
                    }
                }
            }
            LatticeSegment::Pinyin {
                raw,
                is_open,
                locked_rank,
            } => {
                raw_display.push('`');
                raw_display.push_str(raw);
                if let Some(r) = locked_rank {
                    raw_display.push(';');
                    raw_display.push_str(&r.to_string());
                }
                if !*is_open {
                    let delim = pinyin_close_delims.get(seg_idx).copied().unwrap_or('\'');
                    raw_display.push(delim);
                }
                literal_ascii.push_str(raw);
            }
            LatticeSegment::Symbol { trigger } => {
                raw_display.push_str(trigger);
                literal_ascii.push_str(trigger);
            }
        }
    }

    ParsedBuffer {
        segments,
        raw_display,
        literal_ascii,
        structural_mode: mode,
    }
}

fn resolve_effective_mode(parsed: &ParsedBuffer, decoded: &DecodeOutput) -> InputMode {
    match parsed.structural_mode {
        InputMode::Idle => InputMode::Idle,
        InputMode::VerbatimSpan => InputMode::VerbatimSpan,
        InputMode::ReverseLookup => InputMode::ReverseLookup,
        InputMode::QuickSymbol => InputMode::QuickSymbol,
        InputMode::DualTrack => InputMode::DualTrack,
        InputMode::CapSpan => {
            if decoded.trailing_cap_active {
                InputMode::CapSpan
            } else {
                InputMode::DualTrack
            }
        }
    }
}

fn count_active_keys(segments: &[LatticeSegment]) -> usize {
    segments
        .iter()
        .map(|s| match s {
            LatticeSegment::Verbatim { raw, .. }
            | LatticeSegment::Ident { raw }
            | LatticeSegment::Cap { raw, .. }
            | LatticeSegment::Pinyin { raw, .. } => raw.chars().count(),
            LatticeSegment::Symbol { trigger } => trigger.chars().count(),
            LatticeSegment::Dual { keys, .. } => keys.len(),
        })
        .sum()
}

fn atom_key_count(atom: InputAtom) -> usize {
    match atom {
        InputAtom::CapStart(_)
        | InputAtom::CapAppend(_)
        | InputAtom::VerbatimChar(_)
        | InputAtom::DualChar(_)
        | InputAtom::TailIdent { .. }
        | InputAtom::IdentChar(_)
        | InputAtom::PinyinChar(_)
        | InputAtom::QuickSymStart(_)
        | InputAtom::QuickSymChar(_) => 1,
        InputAtom::CloseCapQuote
        | InputAtom::OpenVerbatimQuote
        | InputAtom::CloseVerbatimQuote
        | InputAtom::Semicolon { .. }
        | InputAtom::OpenPinyinBacktick
        | InputAtom::PinyinSemicolon
        | InputAtom::ClosePinyinLookup { .. } => 0,
    }
}

fn is_closing_or_lock_atom(atom: InputAtom) -> bool {
    matches!(
        atom,
        InputAtom::CloseCapQuote
            | InputAtom::CloseVerbatimQuote
            | InputAtom::Semicolon { .. }
            | InputAtom::PinyinSemicolon
            | InputAtom::ClosePinyinLookup { .. }
    )
}

fn drop_leading_key_atoms(atoms: &mut Vec<InputAtom>, keys_to_drop: usize) {
    if keys_to_drop == 0 {
        return;
    }
    let mut dropped_keys = 0usize;
    let mut cut = 0usize;
    while cut < atoms.len() && dropped_keys < keys_to_drop {
        dropped_keys += atom_key_count(atoms[cut]);
        cut += 1;
    }
    while cut < atoms.len() && is_closing_or_lock_atom(atoms[cut]) {
        cut += 1;
    }
    atoms.drain(0..cut);

    // If draining split an unclosed `CapSpan` (e.g., `"GitHubwfjg"` or `"GitHubwf;jg"` -> select `"GitHub"`),
    // restore leading lowercase `CapAppend` chars to `DualChar`, clear `split_cap_at` on any
    // following `Semicolon` lock, and promote any leading uppercase `CapAppend` to `CapStart`.
    let mut converted_cap_lower = false;
    for atom in atoms.iter_mut() {
        match *atom {
            InputAtom::CapAppend(c) if c.is_ascii_lowercase() => {
                *atom = InputAtom::DualChar(c);
                converted_cap_lower = true;
            }
            InputAtom::Semicolon {
                ref mut split_cap_at,
            } if converted_cap_lower && split_cap_at.is_some() => {
                *split_cap_at = None;
                break;
            }
            InputAtom::CapAppend(c) if c.is_ascii_uppercase() => {
                *atom = InputAtom::CapStart(c);
                break;
            }
            InputAtom::CapAppend(_) => break,
            _ => break,
        }
    }
}

/// Convert any mixed Chinese/English sentence into recommended Scheme A keystrokes!
pub fn encode_sentence_hint_impl(
    sentence: &str,
    enable_stem2: bool,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
    pack_overlay: &PackOverlay,
) -> String {
    #[derive(Debug)]
    enum HintPiece {
        Zh(char),
        Ascii(String),
        Space,
        Other(char),
    }

    let mut pieces: Vec<HintPiece> = Vec::new();
    let mut chars = sentence.chars().peekable();

    while let Some(ch) = chars.next() {
        if is_cjk_char(ch) || dict.contains_char(ch) {
            pieces.push(HintPiece::Zh(ch));
        } else if is_ascii_token_char(ch) {
            let mut tok = String::from(ch);
            while let Some(&next_c) = chars.peek() {
                if is_ascii_token_char(next_c) {
                    tok.push(next_c);
                    chars.next();
                } else {
                    break;
                }
            }
            pieces.push(HintPiece::Ascii(tok));
        } else if ch == ' ' {
            pieces.push(HintPiece::Space);
        } else {
            pieces.push(HintPiece::Other(ch));
        }
    }

    // Filter out Pangu spaces that sit between `Zh <-> Ascii` (since Pangu spacing inserts them automatically!).
    let mut filtered: Vec<HintPiece> = Vec::with_capacity(pieces.len());
    for i in 0..pieces.len() {
        if matches!(pieces[i], HintPiece::Space) {
            let left_zh = i > 0 && matches!(filtered.last(), Some(HintPiece::Zh(_)));
            let left_en = i > 0 && matches!(filtered.last(), Some(HintPiece::Ascii(_)));
            let right_zh = pieces.get(i + 1).is_some_and(|p| matches!(p, HintPiece::Zh(_)));
            let right_en = pieces
                .get(i + 1)
                .is_some_and(|p| matches!(p, HintPiece::Ascii(_)));
            if (left_zh && right_en) || (left_en && right_zh) {
                continue;
            }
        }
        filtered.push(match &pieces[i] {
            HintPiece::Zh(c) => HintPiece::Zh(*c),
            HintPiece::Ascii(s) => HintPiece::Ascii(s.clone()),
            HintPiece::Space => HintPiece::Space,
            HintPiece::Other(c) => HintPiece::Other(*c),
        });
    }

    let mut out = String::new();
    for (i, piece) in filtered.iter().enumerate() {
        let next_is_zh_or_lower = filtered.get(i + 1).is_some_and(|next| match next {
            HintPiece::Zh(_) => true,
            HintPiece::Ascii(s) => s.chars().next().is_some_and(|c| c.is_ascii_lowercase()),
            _ => false,
        });

        match piece {
            HintPiece::Zh(ch) => {
                if filtered.len() == 1 {
                    if let Some(meta) = dict.char_meta(*ch) {
                        if let Some(c1) = &meta.one_jian_code {
                            out.push_str(c1);
                            continue;
                        }
                    }
                }
                if let Some(code) = dict.optimal_sentence_code(*ch, enable_stem2) {
                    out.push_str(&code);
                } else {
                    out.push(*ch);
                }
            }
            HintPiece::Ascii(tok) => {
                let first = tok.chars().next().unwrap_or(' ');
                let all_lower = tok.bytes().all(|b| b.is_ascii_lowercase());
                let valid_cap_chars = tok
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));

                if first.is_ascii_uppercase() && valid_cap_chars {
                    out.push_str(tok);
                    if next_is_zh_or_lower {
                        out.push('\'');
                    }
                } else if all_lower {
                    if tok.len() <= 2 {
                        out.push('\'');
                        out.push_str(tok);
                        out.push('\'');
                    } else if tok.len() >= 5
                        && (pack_overlay.lookup_en(tok).is_some() || lexicon.exact(tok).is_some())
                    {
                        out.push_str(tok);
                    } else if let Some(entry) = pack_overlay
                        .lookup_en(tok)
                        .or_else(|| lexicon.exact(tok))
                    {
                        if entry.surface == *tok && (entry.is_tech || tok.len() == 4) {
                            out.push_str(tok);
                        } else if entry.surface.eq_ignore_ascii_case(tok) && entry.surface != *tok {
                            out.push_str(tok);
                        } else {
                            out.push('\'');
                            out.push_str(tok);
                            out.push('\'');
                        }
                    } else {
                        out.push('\'');
                        out.push_str(tok);
                        out.push('\'');
                    }
                } else {
                    out.push('\'');
                    out.push_str(tok);
                    out.push('\'');
                }
            }
            HintPiece::Space => out.push(' '),
            HintPiece::Other(c) => out.push(*c),
        }
    }

    out
}

fn normalize_raw_keys(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

#[inline]
fn is_en_span_kind(kind: SpanKind) -> bool {
    matches!(
        kind,
        SpanKind::EngAuto | SpanKind::EngCap | SpanKind::EngVerbatim
    )
}

#[inline]
fn is_cjk_tiger_span_kind(kind: SpanKind) -> bool {
    matches!(
        kind,
        SpanKind::Single1
            | SpanKind::Primary2
            | SpanKind::Stem2
            | SpanKind::Primary3
            | SpanKind::Primary4
            | SpanKind::Redundant3
            | SpanKind::Redundant4
    )
}

#[inline]
fn crosses_modality_or_case(
    cur_kind: SpanKind,
    cur_surface: &str,
    other_kind: SpanKind,
    other_surface: &str,
) -> bool {
    let crosses_zh_en = (is_en_span_kind(cur_kind) && is_cjk_tiger_span_kind(other_kind))
        || (is_cjk_tiger_span_kind(cur_kind) && is_en_span_kind(other_kind));
    let changes_ascii_case = cur_surface.chars().any(|c| c.is_ascii_alphabetic())
        && other_surface.eq_ignore_ascii_case(cur_surface)
        && other_surface != cur_surface;
    crosses_zh_en || changes_ascii_case
}

fn minimal_diverging_slice(
    chosen_spans: &[SpanDebug],
    top1_spans: &[SpanDebug],
    pangu_spacing: bool,
) -> Option<(String, String, String, usize, usize)> {
    let mut chosen_iv: Vec<(usize, usize, &SpanDebug)> = Vec::with_capacity(chosen_spans.len());
    let mut c_end = 0usize;
    for sp in chosen_spans {
        let len = sp.raw_code.chars().count();
        chosen_iv.push((c_end, c_end + len, sp));
        c_end += len;
    }
    if c_end == 0 {
        return None;
    }

    let mut top1_iv: Vec<(usize, usize, &SpanDebug)> = Vec::with_capacity(top1_spans.len());
    let mut t_end = 0usize;
    let mut t_hi_opt: Option<usize> = None;
    for tsp in top1_spans {
        let len = tsp.raw_code.chars().count();
        top1_iv.push((t_end, t_end + len, tsp));
        t_end += len;
        if t_end == c_end {
            t_hi_opt = Some(top1_iv.len());
            break;
        } else if t_end > c_end {
            break;
        }
    }
    let t_hi_init = t_hi_opt?;

    let mut c_lo = 0usize;
    let mut t_lo = 0usize;
    let mut c_hi = chosen_iv.len();
    let mut t_hi = t_hi_init;

    while c_lo < c_hi && t_lo < t_hi {
        let (cs, ce, csp) = chosen_iv[c_lo];
        let (ts, te, tsp) = top1_iv[t_lo];
        if cs == ts && ce == te && csp.surface == tsp.surface {
            c_lo += 1;
            t_lo += 1;
        } else {
            break;
        }
    }
    if c_lo == c_hi && t_lo == t_hi {
        return None;
    }

    while c_hi > c_lo && t_hi > t_lo {
        let (cs, ce, csp) = chosen_iv[c_hi - 1];
        let (ts, te, tsp) = top1_iv[t_hi - 1];
        if cs == ts && ce == te && csp.surface == tsp.surface {
            c_hi -= 1;
            t_hi -= 1;
        } else {
            break;
        }
    }

    let mut div_raw = String::new();
    let mut pref_text = String::new();
    for &(_, _, csp) in &chosen_iv[c_lo..c_hi] {
        div_raw.push_str(&normalize_raw_keys(&csp.raw_code));
        append_with_pangu(&mut pref_text, &csp.surface, pangu_spacing);
    }
    let mut rej_text = String::new();
    for &(_, _, tsp) in &top1_iv[t_lo..t_hi] {
        append_with_pangu(&mut rej_text, &tsp.surface, pangu_spacing);
    }

    if !div_raw.is_empty() && !rej_text.is_empty() && !pref_text.is_empty() && rej_text != pref_text
    {
        Some((div_raw, rej_text, pref_text, c_lo, c_hi))
    } else {
        None
    }
}

#[inline]
fn is_personal_entity_surface(surface: &str) -> bool {
    let mut count = 0usize;
    for ch in surface.chars() {
        if !is_cjk_char(ch) {
            return false;
        }
        count += 1;
        if count > 6 {
            return false;
        }
    }
    count >= 2
}

fn minimal_diverging_slice_pending(
    chosen_spans: &[SpanDebug],
    pending_spans: &[(String, String, SpanKind)],
    pangu_spacing: bool,
) -> Option<(String, String, String, usize, usize)> {
    let mut chosen_iv: Vec<(usize, usize, &SpanDebug)> = Vec::with_capacity(chosen_spans.len());
    let mut c_end = 0usize;
    for sp in chosen_spans {
        let len = normalize_raw_keys(&sp.raw_code).chars().count();
        chosen_iv.push((c_end, c_end + len, sp));
        c_end += len;
    }
    if c_end == 0 {
        return None;
    }

    let mut pend_iv: Vec<(usize, usize, &str)> = Vec::with_capacity(pending_spans.len());
    let mut p_end = 0usize;
    for (rc, surf, _) in pending_spans {
        let len = normalize_raw_keys(rc).chars().count();
        pend_iv.push((p_end, p_end + len, surf.as_str()));
        p_end += len;
    }
    if p_end != c_end {
        return None;
    }

    let mut c_lo = 0usize;
    let mut p_lo = 0usize;
    let mut c_hi = chosen_iv.len();
    let mut p_hi = pend_iv.len();

    while c_lo < c_hi && p_lo < p_hi {
        let (cs, ce, csp) = chosen_iv[c_lo];
        let (ps, pe, psurf) = pend_iv[p_lo];
        if cs == ps && ce == pe && csp.surface == psurf {
            c_lo += 1;
            p_lo += 1;
        } else {
            break;
        }
    }
    if c_lo == c_hi && p_lo == p_hi {
        return None;
    }
    while c_hi > c_lo && p_hi > p_lo {
        let (cs, ce, csp) = chosen_iv[c_hi - 1];
        let (ps, pe, psurf) = pend_iv[p_hi - 1];
        if cs == ps && ce == pe && csp.surface == psurf {
            c_hi -= 1;
            p_hi -= 1;
        } else {
            break;
        }
    }

    let mut div_raw = String::new();
    let mut pref_text = String::new();
    for &(_, _, csp) in &chosen_iv[c_lo..c_hi] {
        div_raw.push_str(&normalize_raw_keys(&csp.raw_code));
        append_with_pangu(&mut pref_text, &csp.surface, pangu_spacing);
    }
    let mut rej_text = String::new();
    for &(_, _, psurf) in &pend_iv[p_lo..p_hi] {
        append_with_pangu(&mut rej_text, psurf, pangu_spacing);
    }
    if !div_raw.is_empty() && !rej_text.is_empty() && !pref_text.is_empty() && rej_text != pref_text
    {
        Some((div_raw, rej_text, pref_text, c_lo, c_hi))
    } else {
        None
    }
}

fn is_ascii_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | ':')
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINI_YAML: &str = "\
...\n\
人\t2289348\tjr\n\
仅\t92355\tjr\n\
写\t109315\twf\n\
个\t1485568\tjg\n\
服\t127960\tvz\n\
务\t178334\ths\n\
调\t121390\tsmg\n\
用\t607554\tty\n\
";

    const MINI_EN: &str = "\
rust\trust\t-7.6\t1\n\
code\tcode\t-6.6\t1\n\
";

    const MINI_LM: &str = "\
U\t人\t-4.7\n\
U\t仅\t-6.0\n\
U\t写\t-7.3\n\
U\t个\t-5.1\n\
U\t服\t-7.1\n\
U\t务\t-6.9\n\
U\t调\t-7.2\n\
U\t用\t-5.9\n\
B\t写个\t-2.2\n\
B\t服务\t-1.0\n\
B\t调用\t-1.1\n\
W\t服务\t2.0\n\
W\t调用\t2.0\n\
";

    fn mini_engine() -> Engine {
        Engine::from_parts(MINI_YAML, MINI_EN, MINI_LM).expect("mini engine")
    }

    #[test]
    fn test_sync_context_preserves_preedit() {
        let engine = mini_engine();
        let mut session = Session::new(DecodeConfig::default());

        // Start typing preedit `wf` ("写")
        session.process_key(&engine, KeyAction::Char { ch: 'w' });
        session.process_key(&engine, KeyAction::Char { ch: 'f' });

        // Sync long surrounding left context (> 64 chars)
        let long_ctx: String = "测".repeat(80);
        session.sync_context(&long_ctx);
        let snap = session.snapshot(&engine);
        assert_eq!(snap.committed_history.chars().count(), 64);
        assert_eq!(snap.raw_display, "wf");
        assert_eq!(snap.candidates[0].text, "写");
    }

    #[test]
    fn test_secure_input_passthrough_no_mutation() {
        let engine = mini_engine();
        let mut session = Session::new(DecodeConfig::default());
        session.process_key(&engine, KeyAction::Char { ch: 'w' });
        session.process_key(&engine, KeyAction::Char { ch: 'f' });

        let sec_snap =
            session.process_key_with_flags(&engine, KeyAction::Char { ch: 'j' }, true);
        assert_eq!(sec_snap.mode, InputMode::Idle);
        assert!(sec_snap.candidates.is_empty());
        assert!(sec_snap.committed.is_none());

        // Original preedit is completely untouched
        let after = session.snapshot(&engine);
        assert_eq!(after.raw_display, "wf");
        assert!(after.committed_history.is_empty());
        assert_eq!(engine.user_store_summary().habit_count, 0);
    }

    #[test]
    fn test_live_context_entity_boost() {
        let engine = mini_engine();
        let mut session = Session::new(DecodeConfig::default());

        // Without live context, `jr` prefers `人` over `仅`
        session.process_key(&engine, KeyAction::Char { ch: 'j' });
        let base = session.process_key(&engine, KeyAction::Char { ch: 'r' });
        assert_eq!(base.candidates[0].text, "人");

        // With strong live-context boost on `仅`, `仅` overtakes `人`
        session.reset(true, &engine);
        let mut live = HashMap::new();
        live.insert("仅".to_string(), 4.5);
        session.process_key_with_live_context(
            &engine,
            KeyAction::Char { ch: 'j' },
            false,
            Some(&live),
        );
        let boosted = session.process_key_with_live_context(
            &engine,
            KeyAction::Char { ch: 'r' },
            false,
            Some(&live),
        );
        assert_eq!(boosted.candidates[0].text, "仅");
    }

    #[test]
    fn test_freeze_min_score_gap_guard_and_incremental_cache_parity() {
        let engine = mini_engine();
        let mut cfg = DecodeConfig::default();
        cfg.freeze_horizon_keys = 4;
        // Unrealistically high gap prevents freezing when multiple candidates exist
        cfg.freeze_min_score_gap = 1000.0;

        let mut cached_session = Session::new(cfg.clone());
        let mut snap = cached_session.snapshot(&engine);
        for ch in "wfjgvzhssmgty".chars() {
            snap = cached_session.process_key(&engine, KeyAction::Char { ch });
        }
        assert_eq!(snap.candidates[0].text, "写个服务调用");
        if snap.candidates.len() >= 2 {
            assert!(
                snap.candidates[0].spans.iter().all(|s| !s.is_frozen),
                "high freeze_min_score_gap must prevent premature freezing"
            );
        }

        // Verify incremental cache output matches uncached batch decode identically
        let mut fresh_session = Session::new(cfg);
        let fresh_snap = fresh_session.handle_sequence_fast(&engine, "wfjgvzhssmgty");
        assert_eq!(snap.candidates[0].text, fresh_snap.candidates[0].text);
        assert!((snap.candidates[0].score - fresh_snap.candidates[0].score).abs() < 1e-9);
    }

    #[test]
    fn test_candidate_paging_next_prev_bounds_and_selection() {
        let engine = mini_engine();
        let mut cfg = DecodeConfig::default();
        cfg.page_size = 1; // `jr` has 2 candidates ("人", "仅") -> 2 pages!
        let mut session = Session::new(cfg);

        session.process_key(&engine, KeyAction::Char { ch: 'j' });
        let p0 = session.process_key(&engine, KeyAction::Char { ch: 'r' });
        assert_eq!(p0.page_index, 0);
        assert!(p0.total_pages >= 2);
        let total_pages = p0.total_pages;
        assert_eq!(p0.candidates.len(), 1);
        assert_eq!(p0.candidates[0].text, "人");

        // PagePrev at page 0 clamps to 0.
        let still_p0 = session.process_key(&engine, KeyAction::PagePrev);
        assert_eq!(still_p0.page_index, 0);
        assert_eq!(still_p0.candidates[0].text, "人");

        // PageNext advances to page 1 ("仅").
        let p1 = session.process_key(&engine, KeyAction::PageNext);
        assert_eq!(p1.page_index, 1);
        assert_eq!(p1.total_pages, total_pages);
        assert_eq!(p1.candidates.len(), 1);
        assert_eq!(p1.candidates[0].text, "仅");

        // Advance to the last page and verify clamping at total_pages - 1.
        let mut last = p1;
        while last.page_index + 1 < total_pages {
            last = session.process_key(&engine, KeyAction::PageNext);
        }
        let clamped = session.process_key(&engine, KeyAction::PageNext);
        assert_eq!(clamped.page_index, total_pages - 1);

        // Step back to page 1 ("仅") and select candidate 1 to verify page-relative selection.
        let mut back = clamped;
        while back.page_index > 1 {
            back = session.process_key(&engine, KeyAction::PagePrev);
        }
        assert_eq!(back.page_index, 1);
        assert_eq!(back.candidates[0].text, "仅");

        // SelectCandidate(1) on page 1 commits the 2nd global candidate ("仅") and resets page_index.
        let committed = session.process_key(&engine, KeyAction::SelectCandidate { index: 1 });
        assert_eq!(committed.committed.as_deref(), Some("仅"));
        assert_eq!(committed.page_index, 0);
        assert_eq!(committed.total_pages, 1);
        assert!(committed.raw_display.is_empty());
    }

    #[test]
    fn test_partial_prefix_commit_preserves_trailing_raw_keys() {
        let engine = mini_engine();
        let mut session = Session::new(DecodeConfig::default());

        // Type `wfjg` ("写个", 4 active keys).
        for ch in "wfjg".chars() {
            session.process_key(&engine, KeyAction::Char { ch });
        }
        let before = session.snapshot(&engine);
        assert_eq!(before.raw_display, "wfjg");
        assert_eq!(before.active_key_count, 4);

        // Construct a DecodeOutput where candidate #2 is a partial-prefix candidate consuming only `wf` (2 keys).
        let partial_cand = CandidateView {
            text: "写".to_string(),
            score: -1.0,
            confidence: 0.3,
            comment: None,
            spans: vec![SpanDebug {
                raw_code: "wf".to_string(),
                surface: "写".to_string(),
                kind: SpanKind::Primary2,
                dict_rank: 1,
                locked_rank: None,
                is_frozen: false,
                lm_score: -1.0,
                tier_delta: 0.0,
                rank_penalty: 0.0,
                cs_delta: 0.0,
                user_delta: 0.0,
                annotation: None,
                total_span_score: -1.0,
            }],
            consumed_keys: 2,
        };
        let decoded = DecodeOutput {
            candidates: vec![before.candidates[0].clone(), partial_cand],
            preedit_segments: before.preedit_segments.clone(),
            updated_frozen: Vec::new(),
            active_key_count: 4,
            trailing_cap_active: false,
            telemetry: DecodeStepTelemetry::default(),
        };

        // Select candidate #2 (partial prefix): commits "写", drops `wf`, leaves `jg` ("个") in preedit!
        session.commit_candidate_from_decoded(&engine, &decoded, 2);
        let after = session.recompute_and_snapshot(&engine);
        assert_eq!(after.committed.as_deref(), Some("写"));
        assert_eq!(after.committed_history, "写");
        assert_eq!(after.raw_display, "jg");
        assert_eq!(after.active_key_count, 2);
        assert_eq!(after.page_index, 0);
        assert_eq!(after.candidates[0].text, "个");
    }

    #[test]
    fn test_session_revision_two_phase_defer_refine_and_space_commit() {
        use std::sync::atomic::AtomicU64;
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::TinyTransformerLm;

        let mut engine = mini_engine();
        let nn_cfg = SyntheticConfig {
            alpha_3g: 1.0,
            eos_w_3g: 0.0,
            gate_tau_3g: 20.0,
            ..SyntheticConfig::default()
        };
        // Vocab: 0..6 specials, 6='人', 7='仅'. Strongly prefer '仅' over '人'.
        let bytes = build_synthetic_tgrnn01(&nn_cfg, &['人', '仅'], &[(6, 0.0), (7, 8.0)], true);
        engine.set_neural(TinyTransformerLm::from_bytes(bytes).expect("synthetic nn"));

        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = false;
        let mut session = Session::new(cfg.clone());
        assert_eq!(session.revision(), 0);

        // 1. Two-phase preedit edits defer Stage-2 and bump revision monotonically.
        let s1 = session.process_key_with_options(
            &engine,
            KeyAction::Char { ch: 'j' },
            false,
            None,
            None,
            true,
        );
        assert_eq!(s1.revision, 1);
        assert!(s1.neural_pending);

        let s2 = session.process_key_with_options(
            &engine,
            KeyAction::Char { ch: 'r' },
            false,
            None,
            None,
            true,
        );
        assert_eq!(s2.revision, 2);
        assert!(s2.neural_pending);
        assert_eq!(s2.candidates[0].text, "人");
        assert!(!session.last_step_telemetry().0);

        // Secure input passthrough must not bump revision or mutate state.
        let sec = session.process_key_with_options(
            &engine,
            KeyAction::Char { ch: 'x' },
            true,
            None,
            None,
            true,
        );
        assert_eq!(sec.revision, 2);
        assert!(!sec.neural_pending);

        // 2. Cancelled refine returns None without mutating telemetry.
        let seq = AtomicU64::new(10);
        let cancelled = NeuralCancelToken::new(&seq, 9);
        assert!(session
            .refine_pending_neural(&engine, None, Some(cancelled))
            .is_none());
        assert!(!session.last_step_telemetry().0);

        // 3. Active refine executes Stage-2 on warm cache and flips #1 to '仅'.
        let active = NeuralCancelToken::new(&seq, 10);
        let refined = session
            .refine_pending_neural(&engine, None, Some(active))
            .expect("active refine should produce refined snapshot");
        assert_eq!(refined.revision, 2);
        assert!(!refined.neural_pending);
        assert!(refined.committed.is_none());
        assert_eq!(refined.candidates[0].text, "仅");
        assert!(session.last_step_telemetry().0);

        // 4. Reset + two-phase preedit + Space commit immediately uses full Stage-2!
        let rst = session.reset(true, &engine);
        assert_eq!(rst.revision, 3);
        assert!(!rst.neural_pending);

        let _ = session.process_key_with_options(
            &engine,
            KeyAction::Char { ch: 'j' },
            false,
            None,
            None,
            true,
        );
        let fast_jr = session.process_key_with_options(
            &engine,
            KeyAction::Char { ch: 'r' },
            false,
            None,
            None,
            true,
        );
        assert!(fast_jr.neural_pending);
        assert_eq!(fast_jr.candidates[0].text, "人");

        let commit = session.process_key_with_options(
            &engine,
            KeyAction::Space,
            false,
            None,
            None,
            true,
        );
        assert!(!commit.neural_pending);
        assert_eq!(commit.committed.as_deref(), Some("仅"));
        assert!(commit.revision > fast_jr.revision);
    }

    #[test]
    fn test_p0_6_commit_stage2_never_preempted_by_cancelled_token() {
        use std::sync::atomic::AtomicU64;
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::TinyTransformerLm;

        let mut engine = mini_engine();
        let nn_cfg = SyntheticConfig {
            alpha_3g: 1.0,
            eos_w_3g: 0.0,
            gate_tau_3g: 20.0,
            ..SyntheticConfig::default()
        };
        // Strongly prefer '仅' (token 7) over '人' (token 6).
        let bytes = build_synthetic_tgrnn01(&nn_cfg, &['人', '仅'], &[(6, 0.0), (7, 8.0)], true);
        engine.set_neural(TinyTransformerLm::from_bytes(bytes).expect("synthetic nn"));

        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = false;
        let seq = AtomicU64::new(99);
        let cancelled = || Some(NeuralCancelToken::new(&seq, 1));

        // 1. Space commit under already-cancelled token MUST still run Stage-2 ("仅").
        let mut s1 = Session::new(cfg.clone());
        s1.process_key_with_options(&engine, KeyAction::Char { ch: 'j' }, false, None, None, true);
        s1.process_key_with_options(&engine, KeyAction::Char { ch: 'r' }, false, None, None, true);
        let c_space =
            s1.process_key_with_options(&engine, KeyAction::Space, false, None, cancelled(), true);
        assert_eq!(c_space.committed.as_deref(), Some("仅"));

        // 2. Punctuation commit under already-cancelled token MUST still run Stage-2 ("仅。").
        let mut s2 = Session::new(cfg.clone());
        s2.process_key_with_options(&engine, KeyAction::Char { ch: 'j' }, false, None, None, true);
        s2.process_key_with_options(&engine, KeyAction::Char { ch: 'r' }, false, None, None, true);
        let c_punct = s2.process_key_with_options(
            &engine,
            KeyAction::Char { ch: '.' },
            false,
            None,
            cancelled(),
            true,
        );
        assert_eq!(c_punct.committed.as_deref(), Some("仅。"));

        // 3. SelectCandidate #1 under already-cancelled token (when not Stage-1 pinned) MUST still run Stage-2 ("仅").
        let mut s3 = Session::new(cfg);
        s3.process_key_with_options(&engine, KeyAction::Char { ch: 'j' }, false, None, None, true);
        s3.process_key_with_options(&engine, KeyAction::Char { ch: 'r' }, false, None, None, true);
        let c_sel = s3.process_key_with_options(
            &engine,
            KeyAction::SelectCandidate { index: 1 },
            false,
            None,
            cancelled(),
            true,
        );
        assert_eq!(c_sel.committed.as_deref(), Some("仅"));
    }

    #[test]
    fn test_p1_5_capspan_partial_prefix_drain_githubwfjg() {
        let en = "github\tGitHub\t-5.0\t1\n";
        let engine = Engine::from_parts(MINI_YAML, en, MINI_LM).expect("github engine");
        let mut cfg = DecodeConfig::default();
        cfg.page_size = 16;
        let mut session = Session::new(cfg);

        for ch in "GitHubwfjg".chars() {
            session.process_key(&engine, KeyAction::Char { ch });
        }
        let snap = session.snapshot(&engine);
        assert_eq!(snap.candidates[0].text, "GitHub 写个");
        let gh_idx = snap
            .candidates
            .iter()
            .position(|c| c.text == "GitHub" && c.consumed_keys == 6)
            .expect("partial candidate 'GitHub' must exist")
            + 1;

        // Selecting partial `"GitHub"` must normalize trailing `CapAppend('w','f','j','g')`
        // into `DualChar` so the remaining buffer decodes cleanly as `"写个"`!
        let after = session.process_key(&engine, KeyAction::SelectCandidate { index: gh_idx });
        assert_eq!(after.committed.as_deref(), Some("GitHub"));
        assert_eq!(after.raw_display, "wfjg");
        assert_eq!(after.candidates[0].text, "写个");
        assert_eq!(after.mode, InputMode::DualTrack);
    }

    #[test]
    fn test_r2_p0_2_capspan_explicit_quote_and_camelcase_identifiers() {
        let yaml = "\
...
写\t500000\twf
个\t500000\tjg
用\t500000\tty
在\t500000\tng
记\t500000\tsv
录\t500000\tjb
做\t500000\tjf
模\t500000\tlm
型\t500000\tmq
上\t500000\tyf
的\t500000\tuni
人\t500000\tjj
甲\t500000\tgr
乙\t500000\tbr
丙\t500000\tew
丁\t500000\tug
戊\t500000\tgi
";
        let en = "\
github\tGitHub\t-5.05\t1
post\tpost\t-7.90\t0
safe\tsafe\t-9.43\t0
ghost\tghost\t-10.66\t0
home\thome\t-6.92\t0
tail\ttail\t-10.92\t0
byte\tbyte\t-10.93\t0
wind\twind\t-9.75\t0
base\tbase\t-9.21\t0
face\tface\t-9.20\t0
sql\tSQL\t-5.35\t1
huge\thuge\t-9.34\t0
observed\tobserved\t-10.25\t0
";
        let engine = Engine::from_parts(yaml, en, "").expect("cap engine");

        let type_seq = |seq: &str| {
            let mut s = Session::new(DecodeConfig::default());
            let mut last = s.snapshot(&engine);
            for ch in seq.chars() {
                last = s.handle_key(&engine, KeyAction::Char { ch });
            }
            (s, last)
        };

        // 1. `jftyObsidian'svjb` -> `Obsidian` closed cleanly, followed by Chinese `记录` (NOT VerbatimSpan!).
        let (s_obs, snap_obs) = type_seq("jftyObsidian'svjb");
        assert_eq!(snap_obs.mode, InputMode::DualTrack);
        assert_eq!(snap_obs.candidates[0].text, "做用 Obsidian 记录");
        assert!(matches!(
            s_obs.parsed_segments().as_slice(),
            [
                LatticeSegment::Dual { .. },
                LatticeSegment::Cap {
                    raw,
                    explicit_close: true
                },
                LatticeSegment::Dual { .. }
            ] if raw == "Obsidian"
        ));

        // 2. `jjHuggingFace'lmmq` -> SINGLE `Cap { raw: "HuggingFace", explicit_close: true }`!
        let (s_hf, snap_hf) = type_seq("jjHuggingFace'lmmq");
        assert_eq!(snap_hf.mode, InputMode::DualTrack);
        assert_eq!(snap_hf.candidates[0].text, "人 HuggingFace 模型");
        assert!(matches!(
            s_hf.parsed_segments().as_slice(),
            [
                LatticeSegment::Dual { .. },
                LatticeSegment::Cap {
                    raw,
                    explicit_close: true
                },
                LatticeSegment::Dual { .. }
            ] if raw == "HuggingFace"
        ));

        // 3. `PostgreSQL'` -> SINGLE `Cap { raw: "PostgreSQL", explicit_close: true }`!
        let (s_pg, snap_pg) = type_seq("PostgreSQL'");
        assert_eq!(snap_pg.mode, InputMode::DualTrack);
        assert_eq!(snap_pg.candidates[0].text, "PostgreSQL");
        assert!(matches!(
            s_pg.parsed_segments().as_slice(),
            [LatticeSegment::Cap {
                raw,
                explicit_close: true
            }] if raw == "PostgreSQL"
        ));

        // 4. Other prefix-colliding unknown identifiers closed with `'` stay single `Cap` tokens!
        for word in ["Safetensors", "Ghostty", "Homebrew", "Tailwind", "Bytebase"] {
            let seq = format!("{word}'wfjg");
            let (s_w, snap_w) = type_seq(&seq);
            assert_eq!(
                snap_w.candidates[0].text,
                format!("{word} 写个"),
                "failed for {seq}"
            );
            assert!(matches!(
                s_w.parsed_segments().as_slice(),
                [
                    LatticeSegment::Cap {
                        raw,
                        explicit_close: true
                    },
                    LatticeSegment::Dual { .. }
                ] if raw == word
            ));
        }

        // 5. Known tech Cap + Chinese + Verbatim (`GitHubyf'go'wfjg`) & multi-Cap (`GitHubyfuniPR`) still work!
        let (_, snap_gh_verb) = type_seq("GitHubyf'go'wfjg");
        assert_eq!(snap_gh_verb.candidates[0].text, "GitHub 上 go 写个");

        let (_, snap_gh_pr) = type_seq("GitHubyfuniPR");
        assert_eq!(snap_gh_pr.candidates[0].text, "GitHub 上的 PR");
    }

    #[test]
    fn test_r2_p1_2_closed_cap_verbatim_digit_select_and_githubwf_semi_lock() {
        let yaml = "...\n写\t500000\twf\n些\t100000\twf\n个\t500000\tjg\n";
        let en = "github\tGitHub\t-5.0\t1\n";
        let engine = Engine::from_parts(yaml, en, "").expect("digit+semi engine");

        // 1. `"wfjgGitHub'1"` selects candidate `#1` (commits `"写个 GitHub"`), does NOT append `'1'`!
        let mut s1 = Session::new(DecodeConfig::default());
        for ch in "wfjgGitHub'".chars() {
            s1.handle_key(&engine, KeyAction::Char { ch });
        }
        let after_digit = s1.handle_key(&engine, KeyAction::Char { ch: '1' });
        assert_eq!(after_digit.committed.as_deref(), Some("写个 GitHub"));
        assert!(after_digit.raw_display.is_empty());

        // 2. `"wfjg'go'1"` selects candidate `#1` (commits `"写个 go"`), does NOT append `'1'`!
        let mut s2 = Session::new(DecodeConfig::default());
        for ch in "wfjg'go'".chars() {
            s2.handle_key(&engine, KeyAction::Char { ch });
        }
        let after_verb_digit = s2.handle_key(&engine, KeyAction::Char { ch: '1' });
        assert_eq!(after_verb_digit.committed.as_deref(), Some("写个 go"));
        assert!(after_verb_digit.raw_display.is_empty());

        // 3. `"GitHubwf;jg"` -> selecting partial `"GitHub"` MUST keep `;` rank lock `#2` (`"些"`) on `"wf"`!
        let mut cfg = DecodeConfig::default();
        cfg.page_size = 16;
        let mut s3 = Session::new(cfg);
        for ch in "GitHubwf;jg".chars() {
            s3.handle_key(&engine, KeyAction::Char { ch });
        }
        let snap = s3.snapshot(&engine);
        assert_eq!(snap.candidates[0].text, "GitHub 些个");
        let gh_idx = snap
            .candidates
            .iter()
            .position(|c| c.text == "GitHub" && c.consumed_keys == 6)
            .expect("partial 'GitHub' candidate must exist")
            + 1;
        let after_partial = s3.handle_key(&engine, KeyAction::SelectCandidate { index: gh_idx });
        assert_eq!(after_partial.committed.as_deref(), Some("GitHub"));
        assert_eq!(
            after_partial.candidates[0].text, "些个",
            "partial commit of 'GitHub' must preserve `;` lock on trailing `wf`"
        );
    }

    #[test]
    fn test_r2_p1_1_traditional_output_cross_commit_context_and_symbols() {
        let yaml = "...\n问\t500000\tadk\n题\t500000\tot\n提\t500000\tot\n";
        let lm = "U\t问\t-4.0\nU\t题\t-5.0\nU\t提\t-3.0\nB\t问\t题\t-0.5\nW\t问题\t1.9\n";
        let engine = Engine::from_parts(yaml, "", lm).expect("trad engine");
        let mut cfg = DecodeConfig::default();
        cfg.traditional_output = true;
        cfg.enable_post_filters = true;
        cfg.enable_user_learning = true;

        let mut sess = Session::new(cfg);
        // Commit 1: `adk` -> `"問"` (Traditional in `committed_history`).
        for ch in "adk".chars() {
            sess.handle_key(&engine, KeyAction::Char { ch });
        }
        let c1 = sess.handle_key(&engine, KeyAction::Space);
        assert_eq!(c1.committed.as_deref(), Some("問"));
        assert_eq!(c1.committed_history, "問");

        // Commit 2: `ot` after Traditional `"問"` MUST normalize `"問"` -> `"问"` for LM left-context
        // so bigram `("问", "题")` + `W("问题")` beats higher-unigram `"提"` -> `"題"`!
        for ch in "ot".chars() {
            sess.handle_key(&engine, KeyAction::Char { ch });
        }
        let snap2 = sess.snapshot(&engine);
        assert_eq!(
            snap2.candidates[0].text, "題",
            "Traditional committed_history must normalize to Simplified for cross-commit LM context"
        );
        assert_eq!(snap2.preedit_segments[0].display, "ot");

        // `/xx` custom symbol trigger converts candidate to Traditional while preedit shows raw trigger.
        engine
            .upsert_custom_phrase(tiger_types::UpsertPhraseRequest {
                id: None,
                code: "/wt".to_string(),
                content: "问题测试".to_string(),
                comment: "test".to_string(),
                sort_order: 1,
                enabled: true,
            })
            .expect("upsert /wt");
        let mut sym_sess = Session::new(sess.config().clone());
        for ch in "/wt".chars() {
            sym_sess.handle_key(&engine, KeyAction::Char { ch });
        }
        let sym_snap = sym_sess.snapshot(&engine);
        assert_eq!(sym_snap.candidates[0].text, "問題測試");
        assert_eq!(sym_snap.preedit_segments[0].display, "/wt");

        // `;x` quick-symbol auto-commit converts to Traditional.
        engine
            .upsert_custom_phrase(tiger_types::UpsertPhraseRequest {
                id: None,
                code: ";w".to_string(),
                content: "问题".to_string(),
                comment: "quick".to_string(),
                sort_order: 1,
                enabled: true,
            })
            .expect("upsert ;w");
        let mut q_sess = Session::new(sess.config().clone());
        q_sess.handle_key(&engine, KeyAction::Char { ch: ';' });
        let q_snap = q_sess.handle_key(&engine, KeyAction::Char { ch: 'w' });
        assert_eq!(q_snap.committed.as_deref(), Some("問題"));
        assert_eq!(q_snap.committed_history, "問題");
    }

    #[test]
    fn test_r2_p2_4_no_double_paired_correction_and_mid_span_backspace_undo() {
        let yaml = "...\n写\t500000\twf\n些\t100000\twf\n";
        let en = "github\tGitHub\t-5.0\t1\n";
        let engine = Engine::from_parts(yaml, en, "").expect("p2_4 engine");

        // 1. Mid-span single Backspace of a multi-char span (`"代码库"`) reverts its undo ops
        //    and disarms `PendingRetype`!
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = true;
        engine
            .upsert_custom_phrase(tiger_types::UpsertPhraseRequest {
                id: None,
                code: "wf".to_string(),
                content: "工具箱".to_string(),
                comment: String::new(),
                sort_order: 1,
                enabled: true,
            })
            .unwrap();
        engine
            .upsert_custom_phrase(tiger_types::UpsertPhraseRequest {
                id: None,
                code: "wf".to_string(),
                content: "代码库".to_string(),
                comment: String::new(),
                sort_order: 2,
                enabled: true,
            })
            .unwrap();
        let mut s_multi = Session::new(cfg.clone());
        for ch in "wf".chars() {
            s_multi.handle_key(&engine, KeyAction::Char { ch });
        }
        let snap_m = s_multi.snapshot(&engine);
        let idx_custom = snap_m
            .candidates
            .iter()
            .position(|c| c.text == "代码库")
            .expect("custom phrase candidate")
            + 1;
        assert!(idx_custom >= 2, "must be non-Top-1 so active override records habit undo ops");
        s_multi.handle_key(&engine, KeyAction::SelectCandidate { index: idx_custom });
        let delta_after_commit = engine
            .store
            .query_span_delta_with_half_life_ticks(None, "wf", "代码库", cfg.habit_half_life_ticks);
        assert!(delta_after_commit > 0.0);

        // Single mid-span Backspace (`"代码库"` -> `"代码"`): MUST revert habit delta AND disarm PendingRetype!
        let bs1 = s_multi.handle_key(&engine, KeyAction::Backspace);
        assert_eq!(bs1.committed_history, "代码");
        let delta_after_mid_bs = engine
            .store
            .query_span_delta_with_half_life_ticks(None, "wf", "代码库", cfg.habit_half_life_ticks);
        assert!(
            delta_after_mid_bs.abs() < 1e-6,
            "mid-span Backspace of multi-char span must revert undo ops cleanly, got {delta_after_mid_bs}"
        );
        assert!(
            s_multi.pending_retype.is_none(),
            "mid-span Backspace must disarm PendingRetype"
        );

        // 2. When BOTH `PendingRetype` and `cand_idx > 0` trigger on the same commit,
        //    `paired_correction` MUST be recorded once (same delta as a single `cand_idx > 0` pick)!
        let engine_single = Engine::from_parts(yaml, "", "").unwrap();
        let engine_retype = Engine::from_parts(yaml, "", "").unwrap();

        let mut s_once = Session::new(cfg.clone());
        for ch in "wf".chars() {
            s_once.handle_key(&engine_single, KeyAction::Char { ch });
        }
        s_once.handle_key(&engine_single, KeyAction::SelectCandidate { index: 2 });
        let expected_pen = engine_single
            .store
            .paired_correction_delta_with_half_life_ticks("wf", "写", cfg.habit_half_life_ticks);

        let mut s_ret = Session::new(cfg.clone());
        for ch in "wf".chars() {
            s_ret.handle_key(&engine_retype, KeyAction::Char { ch });
        }
        s_ret.handle_key(&engine_retype, KeyAction::Space); // commits `"写"`
        s_ret.handle_key(&engine_retype, KeyAction::Backspace); // arms `PendingRetype` for `"wf" -> "写"`
        for ch in "wf".chars() {
            s_ret.handle_key(&engine_retype, KeyAction::Char { ch });
        }
        s_ret.handle_key(&engine_retype, KeyAction::SelectCandidate { index: 2 }); // BOTH PendingRetype AND cand_idx > 0!
        let actual_pen = engine_retype
            .store
            .paired_correction_delta_with_half_life_ticks("wf", "写", cfg.habit_half_life_ticks);
        assert!(
            (actual_pen - expected_pen).abs() < 1e-6,
            "must not double-record paired_correction when PendingRetype + cand_idx > 0 overlap: actual={actual_pen}, expected={expected_pen}"
        );
    }

    #[test]
    fn test_r3_p1_1_capspan_non_tech_resolution_eng_tail_and_fast_seq_parity() {
        let yaml = "\
...
写\t500000\twf
些\t100000\twf
个\t500000\tjg
用\t500000\tty
上\t500000\tyf
里\t500000\twb
面\t500000\tsg
";
        let en = "\
github\tGitHub\t-5.05\t1
rust\tRust\t-5.10\t1
obsidian\tObsidian\t-8.50\t0
google\tgoogle\t-6.20\t0
";
        let engine = Engine::from_parts(yaml, en, "").expect("r3 p1_1 engine");

        let type_seq = |seq: &str| {
            let mut s = Session::new(DecodeConfig::default());
            let mut last = s.snapshot(&engine);
            for ch in seq.chars() {
                last = s.handle_key(&engine, KeyAction::Char { ch });
            }
            (s, last)
        };

        // 1. Non-tech capitalized lexicon entry (`Obsidian`) + ZH + `'foo'` -> VerbatimSpan!
        let (s_obs_verb, snap_obs_verb) = type_seq("Obsidianwbsg'foo'");
        assert_eq!(snap_obs_verb.candidates[0].text, "Obsidian 里面 foo");
        assert!(matches!(
            s_obs_verb.parsed_segments().as_slice(),
            [
                LatticeSegment::Cap { explicit_close: false, .. },
                LatticeSegment::Verbatim { raw, is_open: false }
            ] if raw == "foo"
        ));

        // 2. Non-tech lowercase >= 5-letter lexicon entry (`google`) + ZH + `'foo'` -> VerbatimSpan!
        let (s_google_verb, snap_google_verb) = type_seq("Googlewfjgtyyf'foo'");
        assert_eq!(snap_google_verb.candidates[0].text, "Google 写个用上 foo");
        assert!(matches!(
            s_google_verb.parsed_segments().as_slice(),
            [
                LatticeSegment::Cap { explicit_close: false, .. },
                LatticeSegment::Verbatim { raw, is_open: false }
            ] if raw == "foo"
        ));

        // 3. Non-tech (`Obsidian`) + ZH + second CamelCase `MyClass` -> new CapStart!
        let (s_obs_cls, snap_obs_cls) = type_seq("ObsidianwbsgMyClass");
        assert_eq!(snap_obs_cls.candidates[0].text, "Obsidian 里面 MyClass");
        assert!(matches!(
            s_obs_cls.parsed_segments().as_slice(),
            [
                LatticeSegment::Cap { raw: c1, explicit_close: false },
                LatticeSegment::Cap { raw: c2, explicit_close: false }
            ] if c1 == "Obsidianwbsg" && c2 == "MyClass"
        ));

        // 4. `EngAuto` inside tail (`GitHubyfrust`) counts as resolved tail for `'foo'` & `PR`!
        let (s_gh_rust_verb, snap_gh_rust_verb) = type_seq("GitHubyfrust'foo'");
        assert_eq!(snap_gh_rust_verb.candidates[0].text, "GitHub 上 Rustfoo");
        assert!(matches!(
            s_gh_rust_verb.parsed_segments().as_slice(),
            [
                LatticeSegment::Cap { raw: c1, explicit_close: false },
                LatticeSegment::Verbatim { raw: v, is_open: false }
            ] if c1 == "GitHubyfrust" && v == "foo"
        ));

        let (s_gh_rust_pr, snap_gh_rust_pr) = type_seq("GitHubyfrustPR");
        assert_eq!(snap_gh_rust_pr.candidates[0].text, "GitHub 上 RustPR");
        assert!(matches!(
            s_gh_rust_pr.parsed_segments().as_slice(),
            [
                LatticeSegment::Cap { raw: c1, explicit_close: false },
                LatticeSegment::Cap { raw: c2, explicit_close: false }
            ] if c1 == "GitHubyfrust" && c2 == "PR"
        ));

        // 5. `handle_sequence_fast` 100% parity with per-key `handle_key`!
        for seq in ["GitHubwbsg'foo'", "GitHubwfMyClass", "GitHubwf;jg"] {
            let (_, snap_key) = type_seq(seq);
            let mut s_fast = Session::new(DecodeConfig::default());
            let snap_fast = s_fast.handle_sequence_fast(&engine, seq);
            assert_eq!(
                snap_fast.candidates[0].text, snap_key.candidates[0].text,
                "handle_sequence_fast text mismatch for {seq}"
            );
            assert_eq!(
                snap_fast.raw_display, snap_key.raw_display,
                "handle_sequence_fast raw_display mismatch for {seq}"
            );
            assert_eq!(
                snap_fast.mode, snap_key.mode,
                "handle_sequence_fast mode mismatch for {seq}"
            );
        }
    }

    #[test]
    fn test_r3_p1_2_tail_ident_zero_and_out_of_range_digit_guard() {
        let yaml = "...\n第\t500000\tux\n";
        let en = "github\tGitHub\t-5.05\t1\n";
        let engine = Engine::from_parts(yaml, en, "").expect("r3 p1_2 engine");

        // 1. `"GitHub'2"` (out-of-range digit after closed `Cap'`): must NOT shred into `"G'itHub2"`!
        let mut s1 = Session::new(DecodeConfig::default());
        for ch in "GitHub'2".chars() {
            s1.handle_key(&engine, KeyAction::Char { ch });
        }
        let snap1 = s1.snapshot(&engine);
        assert_eq!(snap1.raw_display, "GitHub'2");
        assert_eq!(snap1.candidates[0].text, "GitHub2");
        assert!(matches!(
            s1.parsed_segments().as_slice(),
            [
                LatticeSegment::Cap {
                    raw,
                    explicit_close: true
                },
                LatticeSegment::Ident { raw: digit }
            ] if raw == "GitHub" && digit == "2"
        ));
        let commit1 = s1.handle_key(&engine, KeyAction::Space);
        assert_eq!(commit1.committed.as_deref(), Some("GitHub2"));

        // 2. `"ux0"` (`'0'` after Chinese `Dual`): must keep `"第"` + `"0"`, NOT steal `"ux"` into `"ux0"`!
        let mut s2 = Session::new(DecodeConfig::default());
        for ch in "ux0".chars() {
            s2.handle_key(&engine, KeyAction::Char { ch });
        }
        let snap2 = s2.snapshot(&engine);
        assert_eq!(snap2.candidates[0].text, "第 0");
        assert!(matches!(
            s2.parsed_segments().as_slice(),
            [
                LatticeSegment::Dual { keys, .. },
                LatticeSegment::Ident { raw: digit }
            ] if keys == "ux" && digit == "0"
        ));
    }
}
