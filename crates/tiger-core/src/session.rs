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
use tiger_store::{CommitSpanRecord, SmartPunctuator};
use tiger_types::{
    CandidateView, DecodeConfig, InputMode, KeyAction, SessionSnapshot, SpanDebug, SpanKind,
};

use crate::decoder::{
    append_with_pangu, decode_lattice_with_extras, DecodeOutput, DecodeStepTelemetry,
    ExtraScoringContext, FrozenConstraint, IncrementalDecodeCache, LatticeSegment,
};
use crate::dict::TigerDict;
use crate::lexicon::EnglishLexicon;
use crate::lm::is_cjk_char;
use crate::neural::NeuralCancelToken;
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
struct LastCommitInfo {
    history_len_before: usize,
    committed_chunk: String,
    span_tuples_for_neg_feedback: Vec<(Option<char>, String, String)>,
}

pub struct Session {
    config: DecodeConfig,
    app_id: Option<String>,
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
    page_index: usize,
    punct: SmartPunctuator,
    last_commit_info: Option<LastCommitInfo>,
    neg_feedback_applied: bool,
    last_step_telemetry: DecodeStepTelemetry,
    revision: u64,
}

impl Session {
    pub fn new(config: DecodeConfig) -> Self {
        Self::with_app_id(config, None)
    }

    pub fn with_app_id(config: DecodeConfig, app_id: Option<String>) -> Self {
        Self {
            config,
            app_id,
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
            page_index: 0,
            punct: SmartPunctuator::new(),
            last_commit_info: None,
            neg_feedback_applied: false,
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

    pub fn app_id(&self) -> Option<&str> {
        self.app_id.as_deref()
    }

    pub fn set_app_id(&mut self, app_id: Option<String>) {
        if self.app_id != app_id {
            self.app_id = app_id;
            self.decode_cache.clear();
        }
    }

    /// Synchronize surrounding left context from the host editor (tail-capped to 64 chars)
    /// without altering the uncommitted preedit buffer.
    pub fn sync_context(&mut self, surrounding_left: &str) {
        let chars: Vec<char> = surrounding_left.chars().collect();
        let start = chars.len().saturating_sub(64);
        let tail: String = chars[start..].iter().collect();
        if self.committed_history != tail {
            self.committed_history = tail;
            self.punct.sync_from_history(&self.committed_history);
            self.last_commit_info = None;
            self.neg_feedback_applied = false;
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
        self.last_step_telemetry = DecodeStepTelemetry::default();
        self.page_index = 0;
        self.last_committed = None;
        if clear_history {
            self.committed_history.clear();
            self.last_commit_info = None;
            self.neg_feedback_applied = false;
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
        let simple = !seq.is_empty()
            && !mode_blocking_fast
            && !starts_idle_semi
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
                self.page_index = 0;
                self.last_event_note = "Escape: cleared preedit buffer".to_string();
                self.recompute_and_snapshot_with_options(engine, live_entities, cancel_token, false)
            }
            KeyAction::Backspace => {
                self.handle_backspace(engine, live_entities, cancel_token, defer_neural_on_preedit)
            }
            KeyAction::Space => self.handle_space(engine, live_entities, cancel_token),
            KeyAction::Enter => self.handle_enter(engine, live_entities, cancel_token),
            KeyAction::SelectCandidate { index } => {
                self.handle_select_candidate(engine, index, live_entities, cancel_token)
            }
            KeyAction::PageNext => {
                self.handle_page_next(engine, live_entities, cancel_token, defer_neural_on_preedit)
            }
            KeyAction::PagePrev => {
                self.handle_page_prev(engine, live_entities, cancel_token, defer_neural_on_preedit)
            }
            KeyAction::Char { ch } => match ch {
                ' ' => self.handle_space(engine, live_entities, cancel_token),
                '\u{0008}' | '⌫' => self.handle_backspace(
                    engine,
                    live_entities,
                    cancel_token,
                    defer_neural_on_preedit,
                ),
                '\n' => self.handle_enter(engine, live_entities, cancel_token),
                '\u{001b}' => {
                    self.atoms.clear();
                    self.frozen_prefix.clear();
                    self.decode_cache.clear();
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
        let store = &engine.store;
        let enable_learning = self.config.enable_user_learning;
        let scale = self.config.user_learning_scale;
        let scorer = |raw_code: &str, surface: &str, app_id: Option<&str>| -> f64 {
            let mut delta = store.paired_correction_delta(raw_code, surface);
            if let Some(app) = app_id {
                delta += store.app_affinity_bonus(app, surface);
            }
            delta * scale
        };
        let extras = ExtraScoringContext {
            live_entities,
            app_id: self.app_id.as_deref(),
            extra_span_scorer: if enable_learning { Some(&scorer) } else { None },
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
        let store = &engine.store;
        let enable_learning = self.config.enable_user_learning;
        let scale = self.config.user_learning_scale;
        let scorer = |raw_code: &str, surface: &str, app_id: Option<&str>| -> f64 {
            let mut delta = store.paired_correction_delta(raw_code, surface);
            if let Some(app) = app_id {
                delta += store.app_affinity_bonus(app, surface);
            }
            delta * scale
        };
        let extras = ExtraScoringContext {
            live_entities,
            app_id: self.app_id.as_deref(),
            extra_span_scorer: if enable_learning { Some(&scorer) } else { None },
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
            &extras,
            Some(&mut self.decode_cache),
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
            let mut recorded_neg = false;
            if self.config.enable_user_learning && !self.neg_feedback_applied {
                if let Some(info) = &self.last_commit_info {
                    if !info.span_tuples_for_neg_feedback.is_empty() {
                        engine
                            .store
                            .record_negative_feedback(&info.span_tuples_for_neg_feedback);
                        self.neg_feedback_applied = true;
                        recorded_neg = true;
                    }
                }
            }
            if let Some(info) = &self.last_commit_info {
                if self.committed_history.len() <= info.history_len_before
                    || info.committed_chunk.is_empty()
                {
                    self.last_commit_info = None;
                }
            }
            if recorded_neg {
                self.last_event_note = "Backspace: deleted committed char & recorded SQLite negative feedback (re-typing will demote prior choice)".to_string();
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
        cancel_token: Option<NeuralCancelToken<'_>>,
    ) -> SessionSnapshot {
        self.page_index = 0;
        if self.atoms.is_empty() {
            self.committed_history.push(' ');
            self.decode_cache.clear();
            self.last_committed = Some(" ".to_string());
            self.last_commit_info = None;
            self.neg_feedback_applied = false;
            self.last_event_note = "Space (Idle): committed literal space".to_string();
            return self.recompute_and_snapshot_with_options(
                engine,
                live_entities,
                cancel_token,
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
                self.last_commit_info = None;
                self.neg_feedback_applied = false;
                self.last_event_note = format!("Space: committed symbol \"{committed_chunk}\"");
                return self.recompute_and_snapshot_with_options(
                    engine,
                    live_entities,
                    cancel_token,
                    false,
                );
            }
        }

        let decoded = self.decode_segments_cached_with_cancel(
            engine,
            &parsed.segments,
            live_entities,
            cancel_token,
        );
        self.atoms.clear();
        self.frozen_prefix.clear();
        self.decode_cache.clear();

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
            self.last_committed = None;
            self.last_event_note = "Space: cancelled empty capsule".to_string();
        } else {
            let committed_chunk = self.append_to_history(&parsed.literal_ascii);
            self.last_committed = Some(committed_chunk.clone());
            self.last_commit_info = None;
            self.neg_feedback_applied = false;
            self.last_event_note = format!("Space: committed \"{committed_chunk}\"");
        }
        self.recompute_and_snapshot_with_options(engine, live_entities, cancel_token, false)
    }

    fn handle_enter(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
    ) -> SessionSnapshot {
        self.page_index = 0;
        if self.atoms.is_empty() {
            self.last_event_note = "Enter (Idle): no raw preedit to commit".to_string();
            return self.recompute_and_snapshot_with_options(
                engine,
                live_entities,
                cancel_token,
                false,
            );
        }

        let parsed = parse_atoms(&self.atoms);
        let raw_text = parsed.literal_ascii;
        self.atoms.clear();
        self.frozen_prefix.clear();
        self.decode_cache.clear();
        self.last_commit_info = None;
        self.neg_feedback_applied = false;

        if !raw_text.is_empty() {
            let committed_chunk = self.append_to_history(&raw_text);
            self.last_committed = Some(committed_chunk.clone());
            self.last_event_note = format!("Enter: committed raw ASCII \"{committed_chunk}\"");
        } else {
            self.last_event_note = "Enter: cleared empty control marker".to_string();
        }
        self.recompute_and_snapshot_with_options(engine, live_entities, cancel_token, false)
    }

    fn handle_select_candidate(
        &mut self,
        engine: &Engine,
        index: usize,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
    ) -> SessionSnapshot {
        if index == 0 || self.atoms.is_empty() {
            self.last_event_note = format!("SelectCandidate({index}): ignored");
            return self.recompute_and_snapshot_with_options(
                engine,
                live_entities,
                cancel_token,
                false,
            );
        }

        let parsed = parse_atoms(&self.atoms);
        let decoded = self.decode_segments_cached_with_cancel(
            engine,
            &parsed.segments,
            live_entities,
            cancel_token,
        );
        self.commit_candidate_from_decoded(engine, &decoded, index);
        self.recompute_and_snapshot_with_options(engine, live_entities, cancel_token, false)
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
                                cancel_token,
                            );
                            combined.push_str(&self.flush_preedit_for_punct(
                                engine,
                                &rem_decoded,
                                &rem_parsed,
                            ));
                        } else {
                            self.last_commit_info = None;
                            self.neg_feedback_applied = false;
                        }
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
                            cancel_token,
                        );
                        combined.push_str(&self.flush_preedit_for_punct(
                            engine,
                            &rem_decoded,
                            &rem_parsed,
                        ));
                    } else {
                        self.last_commit_info = None;
                        self.neg_feedback_applied = false;
                    }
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
                        cancel_token,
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
                    cancel_token,
                );
                return self.commit_current_and_punct(
                    engine,
                    &rem_decoded,
                    &rem_parsed,
                    ch,
                    live_entities,
                    cancel_token,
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
                cancel_token,
            );
            return self.commit_current_and_punct(
                engine,
                &rem_decoded,
                &rem_parsed,
                ch,
                live_entities,
                cancel_token,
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
                        let committed_chunk = self.append_to_history(&syms[0].surface);
                        self.punct.sync_from_history(&self.committed_history);
                        self.last_committed = Some(committed_chunk.clone());
                        self.last_commit_info = None;
                        self.neg_feedback_applied = false;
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
                            cancel_token,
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
                    self.last_commit_info = None;
                    self.neg_feedback_applied = false;
                    c
                } else {
                    let decoded = self.decode_segments_cached_with_cancel(
                        engine,
                        &parsed.segments,
                        live_entities,
                        cancel_token,
                    );
                    self.flush_preedit_for_punct(engine, &decoded, &parsed)
                };

                let mut snap =
                    self.handle_printable_char(engine, ch, live_entities, cancel_token, false);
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
                            cancel_token,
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
                    cancel_token,
                );
                return self.commit_current_and_punct(
                    engine,
                    &decoded,
                    &parsed,
                    ch,
                    live_entities,
                    cancel_token,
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
            let unknown_unclosed_cap = matches!(
                parsed.segments.last(),
                Some(LatticeSegment::Cap {
                    explicit_close: false,
                    ..
                })
            ) && self.cached_last_eng_cap_len.unwrap_or(1) <= 1;
            if cur_mode == InputMode::CapSpan || unknown_unclosed_cap {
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
                cancel_token,
            );
            return self.commit_current_and_punct(
                engine,
                &decoded,
                &parsed,
                ch,
                live_entities,
                cancel_token,
            );
        }

        // 9. In `Idle` or `DualTrack`:
        if ch.is_ascii_uppercase() {
            self.atoms.push(InputAtom::CapStart(ch));
            self.last_event_note = format!("Uppercase '{ch}': entered CapSpan");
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
                self.last_commit_info = None;
                self.neg_feedback_applied = false;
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

            let top_ends_with_en = self
                .cached_top_last_span
                .map(|(kind, _)| {
                    matches!(
                        kind,
                        SpanKind::EngAuto
                            | SpanKind::EngTypo
                            | SpanKind::EngCap
                            | SpanKind::EngVerbatim
                    )
                })
                .unwrap_or(false);

            let digit_val = (ch as u8 - b'0') as usize;
            if top_ends_with_en || digit_val == 0 || digit_val > self.cached_cand_count {
                let tail_len = self
                    .cached_top_last_span
                    .map(|(_, len)| len)
                    .unwrap_or(1);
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

            return self.handle_select_candidate(engine, digit_val, live_entities, cancel_token);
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
            if let Some((kind, tail_len)) = self.cached_top_last_span {
                if matches!(kind, SpanKind::EngAuto | SpanKind::EngTypo) {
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
            cancel_token,
        );
        self.commit_current_and_punct(engine, &decoded, &parsed, ch, live_entities, cancel_token)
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
                self.last_commit_info = None;
                self.neg_feedback_applied = false;
            }
            self.atoms.clear();
            self.frozen_prefix.clear();
            self.decode_cache.clear();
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
        cancel_token: Option<NeuralCancelToken<'_>>,
    ) -> SessionSnapshot {
        self.page_index = 0;
        let had_preedit = !self.atoms.is_empty();
        let mut combined = self.flush_preedit_for_punct(engine, decoded, parsed);
        if !had_preedit {
            self.last_commit_info = None;
            self.neg_feedback_applied = false;
        }
        let mapped = self.map_smart_punct(punct);
        combined.push_str(&self.append_to_history(&mapped));
        self.decode_cache.clear();
        self.last_committed = Some(combined.clone());
        self.last_event_note = format!("Committed \"{combined}\"");
        self.recompute_and_snapshot_with_options(engine, live_entities, cancel_token, false)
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
        let Some(chosen) = candidates.get(cand_idx) else {
            return String::new();
        };
        if chosen.text.is_empty() {
            return String::new();
        }

        let top1_spans: &[SpanDebug] = candidates.first().map(|c| c.spans.as_slice()).unwrap_or(&[]);
        let mut top1_offsets: Vec<(usize, &SpanDebug)> = Vec::with_capacity(top1_spans.len());
        let mut t_off = 0usize;
        for tsp in top1_spans {
            top1_offsets.push((t_off, tsp));
            t_off += tsp.raw_code.chars().count();
        }

        let mut records: Vec<CommitSpanRecord> = Vec::with_capacity(chosen.spans.len());
        let mut span_tuples: Vec<(Option<char>, String, String)> =
            Vec::with_capacity(chosen.spans.len());
        let mut running_prev_cjk = self.committed_history.chars().rev().find(|&c| is_cjk_char(c));
        let mut raw_offset = 0usize;

        for sp in &chosen.spans {
            let sp_raw_len = sp.raw_code.chars().count();
            if sp.kind == SpanKind::PinyinLookup && !sp.surface.is_empty() {
                engine
                    .store
                    .record_reverse_lookup(&sp.surface, &engine.companion);
            }
            if !sp.raw_code.is_empty() && sp.kind != SpanKind::QuickSymbol {
                let beaten_top1_surface = if cand_idx > 0 {
                    top1_offsets
                        .iter()
                        .find(|(off, tsp)| {
                            *off == raw_offset
                                && tsp.raw_code == sp.raw_code
                                && tsp.surface != sp.surface
                        })
                        .map(|(_, tsp)| tsp.surface.clone())
                        .or_else(|| {
                            top1_spans
                                .iter()
                                .find(|tsp| tsp.raw_code == sp.raw_code && tsp.surface != sp.surface)
                                .map(|tsp| tsp.surface.clone())
                        })
                } else {
                    None
                };

                records.push(CommitSpanRecord {
                    prev_char: running_prev_cjk,
                    raw_code: sp.raw_code.clone(),
                    surface: sp.surface.clone(),
                    was_semicolon_locked: sp.locked_rank.is_some(),
                    beaten_top1_surface,
                });
                span_tuples.push((
                    running_prev_cjk,
                    sp.raw_code.clone(),
                    sp.surface.clone(),
                ));
            }
            running_prev_cjk = sp.surface.chars().last().filter(|&c| is_cjk_char(c));
            raw_offset += sp_raw_len;
        }

        if self.config.enable_user_learning && !records.is_empty() {
            engine.store.record_commit(&records, &chosen.text);
            if let Some(app_id) = self.app_id.as_deref() {
                let surfaces: Vec<String> = records.iter().map(|r| r.surface.clone()).collect();
                engine.store.record_app_commit(app_id, &surfaces);
            }
            if self.neg_feedback_applied {
                if let Some(prev_info) = &self.last_commit_info {
                    for (_, rej_code, rej_surface) in &prev_info.span_tuples_for_neg_feedback {
                        if let Some(rec) = records
                            .iter()
                            .find(|r| &r.raw_code == rej_code && &r.surface != rej_surface)
                        {
                            engine.store.record_paired_correction(
                                rej_code,
                                rej_surface,
                                &rec.surface,
                            );
                        }
                    }
                }
            }
        }

        let history_len_before = self.committed_history.len();
        let committed_chunk = self.append_to_history(&chosen.text);
        if chosen
            .text
            .chars()
            .any(|c| matches!(c, '“' | '”' | '‘' | '’'))
        {
            self.punct.sync_from_history(&self.committed_history);
        }

        if !span_tuples.is_empty() {
            self.last_commit_info = Some(LastCommitInfo {
                history_len_before,
                committed_chunk: committed_chunk.clone(),
                span_tuples_for_neg_feedback: span_tuples,
            });
            self.neg_feedback_applied = false;
        } else {
            self.last_commit_info = None;
            self.neg_feedback_applied = false;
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
                    Some(LatticeSegment::Dual { keys, locks }) => {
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
                    }) => {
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
}

/// Convert any mixed Chinese/English sentence into recommended Scheme A keystrokes!
pub fn encode_sentence_hint_impl(
    sentence: &str,
    enable_stem2: bool,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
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
                    } else if tok.len() >= 5 && lexicon.exact(tok).is_some() {
                        out.push_str(tok);
                    } else if let Some(entry) = lexicon.exact(tok) {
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
    fn test_app_id_and_sync_context_preserves_preedit() {
        let engine = mini_engine();
        let mut session = Session::with_app_id(
            DecodeConfig::default(),
            Some("com.microsoft.VSCode".to_string()),
        );
        assert_eq!(session.app_id(), Some("com.microsoft.VSCode"));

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

        session.set_app_id(Some("com.apple.Terminal".to_string()));
        assert_eq!(session.app_id(), Some("com.apple.Terminal"));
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
        use tiger_types::AppProfile;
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
        cfg.app_profile = AppProfile::General;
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
}
