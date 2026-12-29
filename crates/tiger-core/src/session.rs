use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::AtomicU64;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use tiger_store::{CommitSpanRecord, CommitUndoOps, DraftWriteMode, LearningBatchAction, LearningCommitBatch, SmartPunctuator};
use tiger_types::{
    AmendPhase, AmendUiState, CandidateView, DecodeConfig, InputMode, InputScheme, KeyAction,
    LearningPrivacyMode, PreeditFocusKind, SessionSnapshot, SpanDebug, SpanKind,
};

use crate::amend::{
    build_focused_span_candidates, compute_plan_a_suspects, compute_span_key_intervals,
    compute_steady_zone_suspect_mask, is_editable_cjk_span, plan_b_stage1_search,
    plan_b_stage2_rerank, populate_candidate_diff_ranges, ConstraintKind, PlanAResult,
    PlanBCandidate, PlanBSearchOutput, SpanAuxConstraint, SpanCharCandidate,
};
use crate::decoder::{
    append_with_pangu, decode_lattice_with_extras, decode_lattice_with_extras_paged,
    effective_store_scoring_revision, needs_pangu_space, scheme_code_key, trailing_clause_cjk,
    DecodeOutput, DecodeStepTelemetry, ExactDecodeCache, ExtraScoringContext,
    IncrementalDecodeCache, LatticeSegment,
};
use crate::dict::TigerDict;
use crate::learning::{
    engine_regime_tag, expand_single_char_diverging_window, extend_undo_ops,
    extract_canonical_2code, extract_canonical_2code_sequence_from_raw,
    extract_canonical_2code_sequence_from_spans, fill_canonical_2code, is_cjk_tiger_span_kind,
    is_symmetry_only_diff, normalize_bare_code, same_symmetry_group, single_cjk_char,
    AcceptedAmendSummary, AmendCorrection, LearningWriteGate,
};
use crate::lexicon::EnglishLexicon;
use crate::lm::is_cjk_char;
use crate::neural::NeuralCancelToken;
use crate::packs::PackOverlay;
use crate::Engine;

#[cfg(not(target_arch = "wasm32"))]
struct StepTimer(Instant);
#[cfg(not(target_arch = "wasm32"))]
impl StepTimer {
    #[inline] fn start() -> Self { Self(Instant::now()) }
    #[inline] fn elapsed_us(&self) -> u64 { self.0.elapsed().as_micros() as u64 }
}

#[cfg(target_arch = "wasm32")]
struct StepTimer;
#[cfg(target_arch = "wasm32")]
impl StepTimer {
    #[inline] fn start() -> Self { Self }
    #[inline] fn elapsed_us(&self) -> u64 { 0 }
}

static SKIP_NEURAL_SEQ: AtomicU64 = AtomicU64::new(1);

const DUAL_APPEND_NOTES: [&str; 26] = [
    "DualTrack: appended 'a'", "DualTrack: appended 'b'", "DualTrack: appended 'c'",
    "DualTrack: appended 'd'", "DualTrack: appended 'e'", "DualTrack: appended 'f'",
    "DualTrack: appended 'g'", "DualTrack: appended 'h'", "DualTrack: appended 'i'",
    "DualTrack: appended 'j'", "DualTrack: appended 'k'", "DualTrack: appended 'l'",
    "DualTrack: appended 'm'", "DualTrack: appended 'n'", "DualTrack: appended 'o'",
    "DualTrack: appended 'p'", "DualTrack: appended 'q'", "DualTrack: appended 'r'",
    "DualTrack: appended 's'", "DualTrack: appended 't'", "DualTrack: appended 'u'",
    "DualTrack: appended 'v'", "DualTrack: appended 'w'", "DualTrack: appended 'x'",
    "DualTrack: appended 'y'", "DualTrack: appended 'z'",
];

#[inline] fn skip_neural_token() -> NeuralCancelToken<'static> { NeuralCancelToken::new(&SKIP_NEURAL_SEQ, 0) }
#[inline] fn is_composing_mode(mode: InputMode) -> bool { !matches!(mode, InputMode::Idle | InputMode::QuickSymbol) }

#[inline]
fn extend_undo(dst: &mut CommitUndoOps, src: &mut CommitUndoOps) {
    extend_undo_ops(dst, src);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputAtom {
    CapStart(char), CapAppend(char), CloseCapQuote,
    OpenVerbatimQuote, CloseVerbatimQuote, VerbatimChar(char),
    DualChar(char),
    TailIdent { tail_len: usize, ch: char }, IdentChar(char),
    OpenPinyinBacktick, PinyinChar(char),
    QuickSymStart(char), QuickSymChar(char),
}

#[derive(Debug, Clone)]
struct ParsedBuffer {
    segments: Vec<LatticeSegment>, raw_display: String, literal_ascii: String, structural_mode: InputMode,
}

#[derive(Debug, Clone)]
struct CommittedSpanSlice {
    pre_pangu_start: usize, hist_byte_start: usize, hist_byte_end: usize, raw_code: String, surface: String, kind: SpanKind,
}

#[derive(Debug, Clone)]
struct CommitUndoRecord {
    history_len_before: usize,
    spans: Vec<CommittedSpanSlice>,
    per_span_undo: Vec<CommitUndoOps>,
    scoped_slice_undo: Vec<(usize, CommitUndoOps)>,
    reverted_from_idx: usize,
}

#[derive(Debug, Clone)]
struct PendingRetype {
    tail_raw_keys: String,
    tail_text: String,
    tail_spans: Vec<(String, String, SpanKind)>,
    kept_prefix_spans: Vec<(String, String, SpanKind)>,
    left_cjk: Option<char>,
}

#[derive(Debug, Clone)]
struct CascadeMergeInfo {
    merged_raw_range: Range<usize>,
    original_merged_rejected: String,
}

#[derive(Debug, Clone)]
struct PinnedPatch {
    raw_key_range: Range<usize>,
    constraint: SpanAuxConstraint,
    original_rejected_surface: String,
    cascade_merge: Option<CascadeMergeInfo>,
    score_gap: Option<f64>,
    aux_len: u8,
}

#[derive(Debug, Clone)]
struct PendingAux2Resolve {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    optimistic_range: Range<usize>,
    scheme: InputScheme,
    aux1: String,
    aux2_char: char,
    aux1_top_span_index: Option<usize>,
    plan_a: PlanAResult,
    aux1_out: PlanBSearchOutput,
    aux1_refined: bool,
    base_text: String,
    base_decode: DecodeOutput,
    preserve_two_code_regime: bool,
    shortlist: Vec<PlanBCandidate>,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    aux_keys: String,
    prev_pinned_patches: Vec<PinnedPatch>,
}

struct Aux2CascadeMeta {
    target_range: Range<usize>,
    base_spans: Vec<SpanDebug>,
    base_score: f64,
    base_neural: bool,
}

enum Aux2ResolveStatus {
    Cancelled,
    DeferredHold(Box<Aux2HoldOutcome>),
    Applied(Option<Aux2CascadeMeta>),
}

#[inline]
fn should_trigger_mohu_layer2_hold(
    scheme: InputScheme,
    aux1_top_span_index: Option<usize>,
    aux2_winner: &PlanBCandidate,
) -> bool {
    scheme == InputScheme::MohuZrm
        && aux1_top_span_index.is_some_and(|a1_span| a1_span != aux2_winner.span_index)
        && aux2_winner.delta_lm < -3.5
}

/// Checked 1-based candidate selection index within the currently displayed page (P0-2):
/// rejects `0`, rejects indices exceeding the displayed page size (`index > page_size`),
/// and prevents integer overflow on huge serialized `index` values.
#[inline]
fn checked_page_slot(page_index: usize, page_size: usize, index: usize, total: usize) -> Option<usize> {
    let ps = page_size.max(1);
    if index == 0 || index > ps || total == 0 {
        return None;
    }
    let total_pages = total.div_ceil(ps);
    let clamped_page = page_index.min(total_pages - 1);
    let global = clamped_page.checked_mul(ps)?.checked_add(index - 1)?;
    (global < total).then_some(global)
}

#[derive(Debug, Clone)]
enum ClosedAux2Undo {
    Global {
        prev_pinned_patches: Vec<PinnedPatch>,
        prev_aux1: String,
        prev_aux1_output: PlanBSearchOutput,
        prev_aux1_refined: bool,
        prev_plan_a: PlanAResult,
        prev_base_decode: DecodeOutput,
        prev_base_used_two_code: bool,
    },
    Locked {
        prev_pinned_patches: Vec<PinnedPatch>,
        focus_span_index: usize,
        prev_locked_aux: String,
        prev_plan_a: PlanAResult,
        prev_base_decode: DecodeOutput,
        prev_base_used_two_code: bool,
    },
}

#[derive(Debug, Clone, Default)]
enum AmendState {
    #[default]
    Normal,
    SlotEmpty {
        focus_span_index: usize,
        plan_a: PlanAResult,
        char_cands: Vec<SpanCharCandidate>,
        base_decode: DecodeOutput,
        base_used_two_code: bool,
    },
    CapsuleAux1 {
        aux1: String,
        plan_a: PlanAResult,
        search_out: PlanBSearchOutput,
        /// Stage-1 shortlist preserved until client acknowledges Stage-2 via `poll_refined` (P1-2).
        unpolled_stage1_shortlist: Option<Vec<PlanBCandidate>>,
        refined: bool,
        base_decode: DecodeOutput,
        base_used_two_code: bool,
    },
    CapsuleAux2Hold {
        aux1: String,
        aux2_char: char,
        plan_a: PlanAResult,
        aux1_out: PlanBSearchOutput,
        aux1_refined: bool,
        aux2_out: PlanBSearchOutput,
        base_decode: DecodeOutput,
        base_used_two_code: bool,
    },
    LockedFocus {
        focus_span_index: usize,
        locked_aux: String,
        plan_a: PlanAResult,
        char_cands: Vec<SpanCharCandidate>,
        base_decode: DecodeOutput,
        base_used_two_code: bool,
    },
}

#[inline]
fn model_history_cow<'a>(history: &'a str, config: &DecodeConfig) -> Cow<'a, str> {
    if config.traditional_output && !history.is_empty() {
        Cow::Owned(crate::filter::traditional_to_simplified(history))
    } else {
        Cow::Borrowed(history)
    }
}

fn build_pinned_patches_with_addition(
    existing: &[PinnedPatch],
    base_top1: &CandidateView,
    base_candidates: &[CandidateView],
    base_active_key_count: usize,
    target_raw_range: Range<usize>,
    preferred_char: char,
    aux_len: u8,
    preserve_two_code_regime: bool,
) -> (Vec<PinnedPatch>, Option<Range<usize>>) {
    let preferred_surface = preferred_char.to_string();
    let mut out = Vec::with_capacity(existing.len() + 1);
    let mut inherited_rejected: Option<String> = None;

    for p in existing {
        if p.raw_key_range.start < target_raw_range.end && p.raw_key_range.end > target_raw_range.start {
            if inherited_rejected.is_none() {
                inherited_rejected = Some(p.original_rejected_surface.clone());
            }
        } else {
            out.push(p.clone());
        }
    }

    let original_rejected_surface = inherited_rejected.unwrap_or_else(|| {
        let ivs = compute_span_key_intervals(&base_top1.spans);
        let mut s = String::new();
        for (idx, iv) in ivs.iter().enumerate() {
            if iv.start >= target_raw_range.start && iv.end <= target_raw_range.end {
                s.push_str(&base_top1.spans[idx].surface);
            }
        }
        s
    });

    if preferred_surface == original_rejected_surface {
        return (out, None);
    }

    let mut best_cand_score: Option<f64> = None;
    for cand in base_candidates.iter().skip(1) {
        if cand.consumed_keys != base_active_key_count {
            continue;
        }
        let mut cursor = 0usize;
        for sp in &cand.spans {
            let slen = sp.raw_code.chars().count();
            let end = cursor + slen;
            if cursor == target_raw_range.start && end == target_raw_range.end {
                if sp.surface == preferred_surface {
                    best_cand_score = Some(best_cand_score.map_or(cand.score, |b| b.max(cand.score)));
                }
                break;
            }
            if cursor > target_raw_range.start {
                break;
            }
            cursor = end;
        }
    }
    let score_gap = best_cand_score.map(|sc| (base_top1.score - sc).max(0.0));

    let constraint = SpanAuxConstraint {
        raw_start: target_raw_range.start,
        raw_end: target_raw_range.end,
        kind: ConstraintKind::ExactSurface { surface: preferred_surface.clone() },
        preserve_two_code_regime,
    };
    out.push(PinnedPatch {
        raw_key_range: target_raw_range.clone(),
        constraint,
        original_rejected_surface,
        cascade_merge: None,
        score_gap,
        aux_len,
    });
    // P1-5: Preserve strict insertion order so decoder LIFO fallback drops the newest patch.
    (out, Some(target_raw_range))
}

fn attach_cascade_merge(
    patches: &mut [PinnedPatch],
    target_raw_range: &Range<usize>,
    base_spans: &[SpanDebug],
    new_spans: &[SpanDebug],
    fallback_score_gap: Option<f64>,
) {
    let Some(patch_idx) = patches.iter().position(|p| &p.raw_key_range == target_raw_range) else {
        return;
    };
    if patches[patch_idx].score_gap.is_none() {
        if let Some(gap) = fallback_score_gap.filter(|g| g.is_finite() && *g >= 0.0) {
            patches[patch_idx].score_gap = Some(gap);
        }
    }
    let other_ranges: Vec<Range<usize>> = patches
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != patch_idx)
        .map(|(_, p)| p.raw_key_range.clone())
        .collect();
    let base_ivs = compute_span_key_intervals(base_spans);
    let new_ivs = compute_span_key_intervals(new_spans);
    let Some(target_new_idx) = new_ivs.iter().position(|iv| iv == target_raw_range) else {
        return;
    };
    if !is_cjk_tiger_span_kind(new_spans[target_new_idx].kind) {
        return;
    }

    let aligned_base_diff = |new_i: usize| -> Option<&str> {
        let sp = &new_spans[new_i];
        if !is_cjk_tiger_span_kind(sp.kind) || single_cjk_char(&sp.surface).is_none() {
            return None;
        }
        let iv = &new_ivs[new_i];
        if other_ranges.iter().any(|r| r.start < iv.end && r.end > iv.start) {
            return None;
        }
        let b_idx = base_ivs.iter().position(|biv| biv == iv)?;
        let bsp = &base_spans[b_idx];
        if !is_cjk_tiger_span_kind(bsp.kind) || single_cjk_char(&bsp.surface).is_none() {
            return None;
        }
        (bsp.surface != sp.surface).then_some(bsp.surface.as_str())
    };

    let mut lo = target_new_idx;
    let mut hi = target_new_idx + 1;
    while lo > 0 && (hi - lo) < 6 {
        if aligned_base_diff(lo - 1).is_some() {
            lo -= 1;
        } else {
            break;
        }
    }
    while hi < new_spans.len() && (hi - lo) < 6 {
        if aligned_base_diff(hi).is_some() {
            hi += 1;
        } else {
            break;
        }
    }
    if hi - lo < 2 {
        return;
    }

    let mut orig_merged = String::new();
    let mut pref_merged = String::new();
    for idx in lo..hi {
        let iv = &new_ivs[idx];
        if idx == target_new_idx {
            orig_merged.push_str(&patches[patch_idx].original_rejected_surface);
        } else if let Some(b_idx) = base_ivs.iter().position(|biv| biv == iv) {
            orig_merged.push_str(&base_spans[b_idx].surface);
        } else {
            return;
        }
        pref_merged.push_str(&new_spans[idx].surface);
    }
    if orig_merged.is_empty() || pref_merged.is_empty() || orig_merged == pref_merged {
        return;
    }
    patches[patch_idx].cascade_merge = Some(CascadeMergeInfo {
        merged_raw_range: new_ivs[lo].start..new_ivs[hi - 1].end,
        original_merged_rejected: orig_merged,
    });
}

#[derive(Debug, Clone, Copy, Default)]
struct TrailingCapSummary { cap_len: usize, zh_span_count: usize, all_tail_complete_zh: bool }

#[derive(Clone, Copy)]
enum Stage1CachePolicy { Preserve, StoreDeferred, Clear }

fn take_page(candidates: &mut Vec<CandidateView>, page_size: usize, page_index: usize) -> (usize, usize, Vec<CandidateView>) {
    let (ps, total) = (page_size.max(1), candidates.len());
    let total_pages = total.div_ceil(ps).max(1);
    let clamped_idx = page_index.min(total_pages - 1);
    let start = clamped_idx * ps;
    let end = (start + ps).min(total);
    let page = if start == 0 && total > 0 {
        candidates.truncate(end);
        std::mem::take(candidates)
    } else if start < total {
        let p = candidates.drain(start..end).collect();
        candidates.clear();
        p
    } else {
        candidates.clear();
        Vec::new()
    };
    (clamped_idx, total_pages, page)
}

#[allow(clippy::too_many_arguments)]
fn run_lattice_decode_with_fp_opt(
    engine: &Engine,
    config: &DecodeConfig,
    committed_history: &str,
    segments: &[LatticeSegment],
    live_entities: Option<&HashMap<String, f64>>,
    cancel_token: Option<NeuralCancelToken<'_>>,
    fast_preedit: bool,
    suppress_drafts: bool,
    include_fast_phrases: bool,
    amend_constraints: &[SpanAuxConstraint],
    cache: Option<&mut IncrementalDecodeCache>,
) -> DecodeOutput {
    let (dict, compound2_override) = engine.dict_and_compound2_for_scheme(config.input_scheme);
    let (pack_overlay, pack_revision) = engine.packs.resolve_overlay(&config.enabled_packs, dict);
    let extras = ExtraScoringContext {
        live_entities,
        cancel_token,
        fast_preedit,
        fast_phrases: include_fast_phrases.then(|| engine.fast_phrases_for_scheme(dict.scheme())),
        compound2_override,
        suppress_drafts,
        amend_constraints,
    };
    decode_lattice_with_extras(
        segments, committed_history, config, dict, &engine.lexicon,
        &engine.lm, &engine.companion, &engine.store, &pack_overlay, pack_revision,
        engine.engine_revision(), &extras, cache,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_lattice_decode(
    engine: &Engine,
    config: &DecodeConfig,
    committed_history: &str,
    segments: &[LatticeSegment],
    live_entities: Option<&HashMap<String, f64>>,
    cancel_token: Option<NeuralCancelToken<'_>>,
    fast_preedit: bool,
    suppress_drafts: bool,
    amend_constraints: &[SpanAuxConstraint],
    cache: Option<&mut IncrementalDecodeCache>,
) -> DecodeOutput {
    run_lattice_decode_with_fp_opt(
        engine, config, committed_history, segments, live_entities, cancel_token,
        fast_preedit, suppress_drafts, true, amend_constraints, cache,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_lattice_decode_paged(
    engine: &Engine,
    config: &DecodeConfig,
    committed_history: &str,
    segments: &[LatticeSegment],
    live_entities: Option<&HashMap<String, f64>>,
    cancel_token: Option<NeuralCancelToken<'_>>,
    fast_preedit: bool,
    suppress_drafts: bool,
    amend_constraints: &[SpanAuxConstraint],
    cache: Option<&mut IncrementalDecodeCache>,
    page_index: usize,
) -> (usize, usize, DecodeOutput) {
    let (dict, compound2_override) = engine.dict_and_compound2_for_scheme(config.input_scheme);
    let (pack_overlay, pack_revision) = engine.packs.resolve_overlay(&config.enabled_packs, dict);
    let extras = ExtraScoringContext {
        live_entities,
        cancel_token,
        fast_preedit,
        fast_phrases: Some(engine.fast_phrases_for_scheme(dict.scheme())),
        compound2_override,
        suppress_drafts,
        amend_constraints,
    };
    decode_lattice_with_extras_paged(
        segments, committed_history, config, dict, &engine.lexicon,
        &engine.lm, &engine.companion, &engine.store, &pack_overlay, pack_revision,
        engine.engine_revision(), &extras, cache, page_index,
    )
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
enum PendingNeuralPayload {
    NormalLattice {
        atoms: Vec<InputAtom>,
        amend_constraints: Vec<SpanAuxConstraint>,
        pending_aux2_resolve: Option<PendingAux2Resolve>,
    },
    AmendAuxSearch {
        aux1: String,
        base_text: String,
        shortlist: Vec<PlanBCandidate>,
    },
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) struct PendingNeuralInput {
    revision: u64,
    store_revision: (u64, u64),
    pack_revision: u64,
    pack_overlay_revision: u64,
    engine_revision: u64,
    config: DecodeConfig,
    committed_history: String,
    payload: PendingNeuralPayload,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct ResolvedAux2Outcome {
    optimistic_range: Range<usize>,
    aux_keys: String,
    resolved_patches: Vec<PinnedPatch>,
}

#[derive(Clone)]
struct Aux2HoldOutcome {
    optimistic_range: Range<usize>,
    aux_keys: String,
    prev_pinned_patches: Vec<PinnedPatch>,
    aux1: String,
    aux2_char: char,
    plan_a: PlanAResult,
    aux1_out: PlanBSearchOutput,
    aux1_refined: bool,
    aux2_out: PlanBSearchOutput,
    base_decode: DecodeOutput,
    base_used_two_code: bool,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
enum RefinedNeuralPayload {
    NormalLattice {
        exact_cache: ExactDecodeCache,
        parsed: ParsedBuffer,
        decoded: DecodeOutput,
        resolved_aux2: Option<ResolvedAux2Outcome>,
    },
    AmendAuxSearch {
        aux1: String,
        shortlist: Vec<PlanBCandidate>,
    },
    /// P0-1: Post-Stage-2 rerank of a pending MohuZrm aux2 triggered the Layer-2 safety guard.
    Aux2HoldTransition(Box<Aux2HoldOutcome>),
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) struct RefinedNeuralOutput {
    revision: u64,
    store_revision: (u64, u64),
    pack_revision: u64,
    pack_overlay_revision: u64,
    engine_revision: u64,
    payload: RefinedNeuralPayload,
    elapsed_us: u64,
}

#[cfg(test)]
impl RefinedNeuralOutput {
    pub(crate) fn normal_decoded(&self) -> Option<&DecodeOutput> {
        match &self.payload {
            RefinedNeuralPayload::NormalLattice { decoded, .. } => Some(decoded),
            RefinedNeuralPayload::AmendAuxSearch { .. } | RefinedNeuralPayload::Aux2HoldTransition(_) => None,
        }
    }
}

impl PendingNeuralInput {
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn engine_revisions(&self) -> (u64, u64, u64, u64, u64) {
        (
            self.store_revision.0,
            self.store_revision.1,
            self.pack_revision,
            self.pack_overlay_revision,
            self.engine_revision,
        )
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn decode(
        self, engine: &Engine, live_entities: Option<&HashMap<String, f64>>,
        cancel: NeuralCancelToken<'_>, cache: &mut IncrementalDecodeCache,
    ) -> Option<RefinedNeuralOutput> {
        if cancel.is_cancelled() { return None; }
        let timer = StepTimer::start();
        match self.payload {
            PendingNeuralPayload::AmendAuxSearch { aux1, base_text, mut shortlist } => {
                let model_hist = model_history_cow(&self.committed_history, &self.config);
                plan_b_stage2_rerank(
                    &mut shortlist,
                    &base_text,
                    &model_hist,
                    &engine.lm,
                    cache.neural_scratch_mut(),
                    Some(cancel),
                )?;
                if cancel.is_cancelled()
                    || effective_store_scoring_revision(&engine.store, self.config.enable_user_learning) != self.store_revision
                {
                    cache.trim_transient_buffers();
                    return None;
                }
                cache.trim_transient_buffers();
                Some(RefinedNeuralOutput {
                    revision: self.revision,
                    store_revision: self.store_revision,
                    pack_revision: self.pack_revision,
                    pack_overlay_revision: self.pack_overlay_revision,
                    engine_revision: self.engine_revision,
                    payload: RefinedNeuralPayload::AmendAuxSearch { aux1, shortlist },
                    elapsed_us: timer.elapsed_us(),
                })
            }
            PendingNeuralPayload::NormalLattice { atoms, mut amend_constraints, pending_aux2_resolve } => {
                let parsed = parse_atoms(&atoms);
                if !is_composing_mode(parsed.structural_mode) { return None; }

                let mut resolved_aux2_info: Option<(Range<usize>, String, Vec<PinnedPatch>, Option<Range<usize>>, Vec<SpanDebug>, f64, bool)> = None;
                if let Some(mut p_aux2) = pending_aux2_resolve {
                    let parsed_active_keys: usize = atoms.iter().map(|&a| atom_key_count(a)).sum();
                    let same_composition = parsed_active_keys == p_aux2.base_decode.active_key_count;
                    let model_hist = model_history_cow(&self.committed_history, &self.config);
                    plan_b_stage2_rerank(
                        &mut p_aux2.shortlist,
                        &p_aux2.base_text,
                        &model_hist,
                        &engine.lm,
                        cache.neural_scratch_mut(),
                        Some(cancel),
                    )?;
                    if cancel.is_cancelled() {
                        cache.trim_transient_buffers();
                        return None;
                    }
                    if let Some(winner) = p_aux2.shortlist.first() {
                        // P0-1 & R2-P0-1: Re-validate MohuZrm Layer-2 safety guard on the final Stage-2 winner.
                        // Only emit `Aux2HoldTransition` when the composition is unchanged; if the user already
                        // typed additional keys (carried-over aux2), silently apply the safe aux1 default and
                        // decode the current full composition so subsequent keys are never discarded!
                        if should_trigger_mohu_layer2_hold(p_aux2.scheme, p_aux2.aux1_top_span_index, winner) {
                            if same_composition {
                                if effective_store_scoring_revision(&engine.store, self.config.enable_user_learning) != self.store_revision {
                                    cache.trim_transient_buffers();
                                    return None;
                                }
                                let aux2_out = PlanBSearchOutput {
                                    total_active_matches: p_aux2.shortlist.len(),
                                    shortlist: p_aux2.shortlist,
                                    base_text: p_aux2.base_text,
                                };
                                cache.trim_transient_buffers();
                                return Some(RefinedNeuralOutput {
                                    revision: self.revision,
                                    store_revision: self.store_revision,
                                    pack_revision: self.pack_revision,
                                    pack_overlay_revision: self.pack_overlay_revision,
                                    engine_revision: self.engine_revision,
                                    payload: RefinedNeuralPayload::Aux2HoldTransition(Box::new(Aux2HoldOutcome {
                                        optimistic_range: p_aux2.optimistic_range,
                                        aux_keys: p_aux2.aux_keys,
                                        prev_pinned_patches: p_aux2.prev_pinned_patches,
                                        aux1: p_aux2.aux1,
                                        aux2_char: p_aux2.aux2_char,
                                        plan_a: p_aux2.plan_a,
                                        aux1_out: p_aux2.aux1_out,
                                        aux1_refined: p_aux2.aux1_refined,
                                        aux2_out,
                                        base_decode: p_aux2.base_decode,
                                        base_used_two_code: p_aux2.preserve_two_code_regime,
                                    })),
                                    elapsed_us: timer.elapsed_us(),
                                });
                            }
                            if let (Some(base_top1), Some(safe_pick)) = (
                                p_aux2.base_decode.candidates.first(),
                                p_aux2.aux1_out.shortlist.first(),
                            ) {
                                let (patches, added_range) = build_pinned_patches_with_addition(
                                    &p_aux2.prev_pinned_patches,
                                    base_top1,
                                    &p_aux2.base_decode.candidates,
                                    p_aux2.base_decode.active_key_count,
                                    safe_pick.raw_range.clone(),
                                    safe_pick.target_char,
                                    1,
                                    p_aux2.preserve_two_code_regime,
                                );
                                amend_constraints = patches.iter().map(|p| p.constraint.clone()).collect();
                                resolved_aux2_info = Some((
                                    p_aux2.optimistic_range,
                                    p_aux2.aux_keys,
                                    patches,
                                    added_range,
                                    base_top1.spans.clone(),
                                    base_top1.score,
                                    p_aux2.base_decode.telemetry.neural_escalated,
                                ));
                            } else {
                                let patches = p_aux2.prev_pinned_patches;
                                amend_constraints = patches.iter().map(|p| p.constraint.clone()).collect();
                                resolved_aux2_info = Some((
                                    p_aux2.optimistic_range,
                                    p_aux2.aux_keys,
                                    patches,
                                    None,
                                    Vec::new(),
                                    0.0,
                                    false,
                                ));
                            }
                        } else if let Some(base_top1) = p_aux2.base_decode.candidates.first() {
                            let (patches, added_range) = build_pinned_patches_with_addition(
                                &p_aux2.prev_pinned_patches,
                                base_top1,
                                &p_aux2.base_decode.candidates,
                                p_aux2.base_decode.active_key_count,
                                winner.raw_range.clone(),
                                winner.target_char,
                                2,
                                p_aux2.preserve_two_code_regime,
                            );
                            amend_constraints = patches.iter().map(|p| p.constraint.clone()).collect();
                            resolved_aux2_info = Some((
                                p_aux2.optimistic_range,
                                p_aux2.aux_keys,
                                patches,
                                added_range,
                                base_top1.spans.clone(),
                                base_top1.score,
                                p_aux2.base_decode.telemetry.neural_escalated,
                            ));
                        }
                    }
                }

                let decoded = run_lattice_decode(
                    engine, &self.config, &self.committed_history,
                    &parsed.segments, live_entities, Some(cancel), false, false,
                    &amend_constraints, Some(cache),
                );
                if cancel.is_cancelled()
                    || effective_store_scoring_revision(&engine.store, self.config.enable_user_learning) != self.store_revision
                {
                    cache.trim_transient_buffers();
                    return None;
                }
                let resolved_aux2 = resolved_aux2_info.map(|(opt_range, aux_keys, mut patches, added_range, base_spans, base_score, base_nn)| {
                    if let (Some(ref tr), Some(new_top1)) = (added_range, decoded.candidates.first()) {
                        let base_keys: usize = base_spans.iter().map(|s| s.raw_code.chars().count()).sum();
                        let fallback_gap = (base_nn == decoded.telemetry.neural_escalated
                            && base_keys == decoded.active_key_count)
                            .then(|| (base_score - new_top1.score).max(0.0));
                        attach_cascade_merge(&mut patches, tr, &base_spans, &new_top1.spans, fallback_gap);
                    }
                    if decoded.surviving_amend_constraints < patches.len() {
                        patches.truncate(decoded.surviving_amend_constraints);
                    }
                    ResolvedAux2Outcome { optimistic_range: opt_range, aux_keys, resolved_patches: patches }
                });
                let exact_cache = cache.snapshot_exact();
                cache.trim_transient_buffers();
                Some(RefinedNeuralOutput {
                    revision: self.revision,
                    store_revision: self.store_revision,
                    pack_revision: self.pack_revision,
                    pack_overlay_revision: self.pack_overlay_revision,
                    engine_revision: self.engine_revision,
                    payload: RefinedNeuralPayload::NormalLattice {
                        exact_cache,
                        parsed,
                        decoded,
                        resolved_aux2,
                    },
                    elapsed_us: timer.elapsed_us(),
                })
            }
        }
    }
}

#[derive(Clone, Copy)]
struct RefreshedRoutingMeta {
    mode: InputMode,
    cand_count: usize,
    top_last_span: Option<(SpanKind, usize)>,
    trailing_cap: Option<TrailingCapSummary>,
    page_index: usize,
}

#[derive(Default)]
struct DisplayedCandidateState {
    candidates: Vec<CandidateView>,
    override_rev: u64,
    context_stale: bool,
    pending_refined: Option<(u64, u64, Vec<CandidateView>)>,
    refreshed_meta: Option<RefreshedRoutingMeta>,
}

pub struct Session {
    config: DecodeConfig,
    atoms: Vec<InputAtom>,
    committed_history: String,
    fast_cache: IncrementalDecodeCache,
    decode_cache: IncrementalDecodeCache,
    refined_exact_cache: Option<ExactDecodeCache>,
    last_committed: Option<String>,
    last_event_note: String,
    last_decode_us: u64,
    cached_mode: InputMode,
    cached_cand_count: usize,
    cached_top_last_span: Option<(SpanKind, usize)>,
    cached_trailing_cap: Option<TrailingCapSummary>,
    cached_stage1_cand_count: usize,
    cached_stage1_top_last_span: Option<(SpanKind, usize)>,
    page_index: usize,
    punct: SmartPunctuator,
    last_commit: Option<CommitUndoRecord>,
    pending_retype: Option<PendingRetype>,
    pending_amends: Vec<AmendCorrection>,
    composition_gen: u64,
    pending_amends_gen: u64,
    last_stage1_candidates: Vec<CandidateView>,
    /// Most recent Normal-mode full candidate list actually delivered to the client (Stage-1,
    /// synchronous 3g/5g, acknowledged Stage-2, or explicit `snapshot()` refresh) paired with
    /// `UserStore::override_revision()`, plus any pending background Stage-2 list awaiting
    /// display acknowledgment via `acknowledge_refined_display(revision)`.
    /// Wrapped in a leaf `Mutex` so `Session::snapshot(&self, engine)` refreshes display state
    /// without altering its `&self` API.
    displayed_state: std::sync::Mutex<DisplayedCandidateState>,
    last_step_telemetry: DecodeStepTelemetry,
    revision: u64,
    /// Diagnostic read-only probe flag (R-M7): suppresses all `UserStore` mutations and `commit_tick`
    /// advancement on commit while keeping `UserStore` reads identical to normal decoding.
    readonly_store: bool,
    /// Diagnostic counterfactual audit flag (R-M10): suppresses draft-phrase surfacing.
    suppress_drafts_for_audit: bool,
    /// Smart mid-sentence auxiliary-code amend FSM state (`docs/AMEND.md` §2).
    amend_state: AmendState,
    /// Confirmed per-span patches anchored by immutable raw-key intervals (`docs/AMEND.md` §4.2).
    pinned_patches: Vec<PinnedPatch>,
    /// Multi-collision `aux2` async Stage-2 arbitration pending resolution (`docs/AMEND.md` §3.3).
    pending_aux2_resolve: Option<PendingAux2Resolve>,
    /// Stage-1 `pinned_patches` snapshot paired with `last_stage1_candidates` for WYSIWYG partial
    /// commit isolation even after background refinement mutates `pinned_patches` (R2-P1-1).
    last_stage1_pinned_patches: Option<Vec<PinnedPatch>>,
    /// Deferred post-Stage-2 MohuZrm Layer-2 hold transition awaiting client acknowledgment via
    /// `acknowledge_refined_display` (`poll_refined` / WASM `ack_refined`) so unpolled inputs
    /// still dispatch against the displayed Normal state (R2-P0-2).
    pending_unpolled_aux2_hold: Option<Box<Aux2HoldOutcome>>,
    /// One-step rollback marker immediately after `aux2` auto-closes (`docs/AMEND.md` §2.4.2).
    last_closed_by_aux2: Option<ClosedAux2Undo>,
    /// Ephemeral single-step amend hint/warning surfaced via `AmendUiState.warning`.
    amend_warning: Option<String>,
}

impl Session {
    pub fn new(config: DecodeConfig) -> Self {
        Self {
            config, atoms: Vec::new(), committed_history: String::new(),
            fast_cache: IncrementalDecodeCache::new(),
            decode_cache: IncrementalDecodeCache::new(), refined_exact_cache: None, last_committed: None,
            last_event_note: "Session initialized (Idle)".to_string(), last_decode_us: 0,
            cached_mode: InputMode::Idle, cached_cand_count: 0, cached_top_last_span: None,
            cached_trailing_cap: None, cached_stage1_cand_count: 0,
            cached_stage1_top_last_span: None, page_index: 0, punct: SmartPunctuator::new(),
            last_commit: None, pending_retype: None, pending_amends: Vec::new(),
            composition_gen: 0, pending_amends_gen: 0,
            last_stage1_candidates: Vec::new(),
            displayed_state: std::sync::Mutex::new(DisplayedCandidateState::default()),
            last_step_telemetry: DecodeStepTelemetry::default(), revision: 0,
            readonly_store: false,
            suppress_drafts_for_audit: false,
            amend_state: AmendState::Normal,
            pinned_patches: Vec::new(),
            pending_aux2_resolve: None,
            last_stage1_pinned_patches: None,
            pending_unpolled_aux2_hold: None,
            last_closed_by_aux2: None,
            amend_warning: None,
        }
    }

    /// Create a strictly read-only probe session that reads `UserStore` identically to `Session::new`
    /// while suppressing all store mutations and `commit_tick` advancement (R-M7).
    pub fn new_readonly(config: DecodeConfig) -> Self {
        let mut s = Self::new(config);
        s.readonly_store = true;
        s
    }

    #[inline]
    pub fn set_readonly_store(&mut self, readonly: bool) {
        self.readonly_store = readonly;
    }

    /// Suppress draft-phrase surfacing during causal counterfactual audits (R-M10).
    #[inline]
    pub fn set_suppress_drafts_for_audit(&mut self, suppress: bool) {
        if self.suppress_drafts_for_audit != suppress {
            self.suppress_drafts_for_audit = suppress;
            self.invalidate_decode_cache();
        }
    }

    /// Queue an explicit mid-sentence `AmendCorrection` (Wave 2 contract) to be consumed atomically
    /// when the current sentence commits (`Space` / punctuation / candidate select) or discarded on `Escape`.
    pub fn push_amend_correction(&mut self, amend: AmendCorrection) {
        if self.atoms.is_empty() {
            return;
        }
        if self.pending_amends.is_empty() || self.pending_amends_gen != self.composition_gen {
            self.pending_amends.clear();
            self.pending_amends_gen = self.composition_gen;
        }
        self.pending_amends.push(amend);
    }

    pub fn pop_last_amend_correction(&mut self) -> Option<AmendCorrection> {
        self.pending_amends.pop()
    }

    pub fn clear_pending_amends(&mut self) {
        self.pending_amends.clear();
    }

    pub fn pending_amends(&self) -> &[AmendCorrection] {
        &self.pending_amends
    }

    #[inline]
    pub fn in_amend_mode(&self) -> bool {
        !matches!(self.amend_state, AmendState::Normal)
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn has_pending_aux2_resolve(&self) -> bool {
        self.pending_aux2_resolve.is_some()
    }

    #[inline]
    fn clear_amend_state_and_patches(&mut self) {
        self.amend_state = AmendState::Normal;
        self.pinned_patches.clear();
        self.pending_aux2_resolve = None;
        self.pending_unpolled_aux2_hold = None;
        self.last_closed_by_aux2 = None;
        self.amend_warning = None;
    }

    #[inline]
    fn set_displayed_candidates(&self, candidates: Vec<CandidateView>, override_rev: u64) {
        let mut ds = self.displayed_state.lock().unwrap_or_else(|p| p.into_inner());
        ds.candidates = candidates;
        ds.override_rev = override_rev;
        ds.context_stale = false;
        ds.pending_refined = None;
        ds.refreshed_meta = None;
    }

    #[inline]
    fn clear_displayed_candidates(&self) {
        let mut ds = self.displayed_state.lock().unwrap_or_else(|p| p.into_inner());
        ds.candidates.clear();
        ds.context_stale = false;
        ds.pending_refined = None;
        ds.refreshed_meta = None;
    }

    #[inline]
    fn mark_displayed_context_stale(&self) {
        let mut ds = self.displayed_state.lock().unwrap_or_else(|p| p.into_inner());
        if !ds.candidates.is_empty() {
            ds.context_stale = true;
        }
        ds.pending_refined = None;
    }

    #[inline]
    fn sync_refreshed_snapshot_meta(&mut self) {
        let meta = {
            let mut ds = self.displayed_state.lock().unwrap_or_else(|p| p.into_inner());
            ds.refreshed_meta.take()
        };
        if let Some(m) = meta {
            self.cached_mode = m.mode;
            self.cached_cand_count = m.cand_count;
            self.cached_top_last_span = m.top_last_span;
            self.cached_trailing_cap = m.trailing_cap;
            self.page_index = m.page_index;
        }
    }

    #[inline]
    fn set_pending_refined_display(&self, revision: u64, override_rev: u64, candidates: Vec<CandidateView>) {
        let mut ds = self.displayed_state.lock().unwrap_or_else(|p| p.into_inner());
        ds.pending_refined = Some((revision, override_rev, candidates));
    }

    /// Acknowledge that the UI has displayed the refined Stage-2 snapshot at `acked_revision`:
    /// promotes any deferred Layer-2 hold transition into `AmendState::CapsuleAux2Hold` and
    /// releases preserved Stage-1 WYSIWYG shortlists/patches (R2-P0-2 / R2-P1-3).
    pub fn acknowledge_refined_display(&mut self, acked_revision: u64) {
        if self.revision != acked_revision {
            return;
        }
        {
            let mut ds = self.displayed_state.lock().unwrap_or_else(|p| p.into_inner());
            if let Some((rev, ov_rev, cands)) = ds.pending_refined.take() {
                if rev == acked_revision {
                    ds.candidates = cands;
                    ds.override_rev = ov_rev;
                    ds.context_stale = false;
                }
            }
        }
        if let Some(hold) = self.pending_unpolled_aux2_hold.take() {
            let cur_keys: usize = self.atoms.iter().map(|&a| atom_key_count(a)).sum();
            if matches!(self.amend_state, AmendState::Normal) && cur_keys == hold.base_decode.active_key_count {
                self.pinned_patches = hold.prev_pinned_patches;
                self.pending_aux2_resolve = None;
                self.last_closed_by_aux2 = None;
                self.refined_exact_cache = None;
                self.page_index = 0;
                self.amend_warning = Some(format!(
                    "+{} · {}? 低置信跨位，默认保 1 码",
                    hold.aux1, hold.aux2_char
                ));
                self.amend_state = AmendState::CapsuleAux2Hold {
                    aux1: hold.aux1,
                    aux2_char: hold.aux2_char,
                    plan_a: hold.plan_a,
                    aux1_out: hold.aux1_out,
                    aux1_refined: hold.aux1_refined,
                    aux2_out: hold.aux2_out,
                    base_decode: hold.base_decode,
                    base_used_two_code: hold.base_used_two_code,
                };
                self.last_event_note =
                    "Amend Layer-2 guard (MohuZrm post-Stage-2): holding aux2 for confirmation".to_string();
                self.clear_stage1_display_cache();
                return;
            }
        }
        if let AmendState::CapsuleAux1 {
            ref mut unpolled_stage1_shortlist,
            ..
        } = self.amend_state
        {
            *unpolled_stage1_shortlist = None;
        }
        self.last_stage1_pinned_patches = None;
    }

    /// Settle an unpolled Layer-2 hold into its safe `aux1` default when the user commits or
    /// continues typing in Normal mode before observing the hold snapshot (R2-P0-2).
    fn settle_unpolled_aux2_hold_to_safe_default(&mut self) -> Option<Aux2CascadeMeta> {
        let hold = self.pending_unpolled_aux2_hold.take()?;
        self.pending_aux2_resolve = None;
        self.refined_exact_cache = None;
        if let (Some(base_top1), Some(safe_pick)) = (
            hold.base_decode.candidates.first(),
            hold.aux1_out.shortlist.first(),
        ) {
            let (patches, added_range) = build_pinned_patches_with_addition(
                &hold.prev_pinned_patches,
                base_top1,
                &hold.base_decode.candidates,
                hold.base_decode.active_key_count,
                safe_pick.raw_range.clone(),
                safe_pick.target_char,
                1,
                hold.base_used_two_code,
            );
            self.pinned_patches = patches;
            added_range.map(|tr| Aux2CascadeMeta {
                target_range: tr,
                base_spans: base_top1.spans.clone(),
                base_score: base_top1.score,
                base_neural: hold.base_decode.telemetry.neural_escalated,
            })
        } else {
            self.pinned_patches = hold.prev_pinned_patches;
            None
        }
    }

    #[inline]
    fn active_constraints(&self) -> Vec<SpanAuxConstraint> {
        if self.pinned_patches.is_empty() {
            Vec::new()
        } else {
            self.pinned_patches.iter().map(|p| p.constraint.clone()).collect()
        }
    }

    #[inline]
    fn pinned_ranges(&self) -> Vec<Range<usize>> {
        self.pinned_patches.iter().map(|p| p.raw_key_range.clone()).collect()
    }

    #[inline]
    fn clear_pending_amends_and_bump_comp(&mut self) {
        self.pending_amends.clear();
        self.composition_gen = self.composition_gen.wrapping_add(1);
        self.pending_amends_gen = self.composition_gen;
    }

    fn take_or_rebase_pending_amends(
        &mut self,
        committed_span_count: usize,
        is_partial: bool,
    ) -> Vec<AmendCorrection> {
        let all = std::mem::take(&mut self.pending_amends);
        let gen_matches = self.pending_amends_gen == self.composition_gen;
        if !is_partial {
            self.composition_gen = self.composition_gen.wrapping_add(1);
            self.pending_amends_gen = self.composition_gen;
            return if gen_matches { all } else { Vec::new() };
        }
        if !gen_matches {
            self.pending_amends_gen = self.composition_gen;
            return Vec::new();
        }
        let mut for_this = Vec::new();
        let mut kept = Vec::new();
        for mut amend in all {
            if amend.span_range.is_empty() {
                continue;
            }
            if amend.span_range.end <= committed_span_count {
                for_this.push(amend);
            } else if amend.span_range.start >= committed_span_count {
                amend.span_range = (amend.span_range.start - committed_span_count)
                    ..(amend.span_range.end - committed_span_count);
                amend.left_cjk = None;
                kept.push(amend);
            }
        }
        self.pending_amends = kept;
        for_this
    }

    pub fn revision(&self) -> u64 { self.revision }
    #[inline] fn bump_revision(&mut self) { self.revision = self.revision.wrapping_add(1); }

    pub fn last_step_telemetry(&self) -> (bool, Option<&str>, Option<f64>) {
        (
            self.last_step_telemetry.neural_escalated,
            self.last_step_telemetry.stage1_top1_text.as_deref(),
            self.last_step_telemetry.stage1_top2_gap,
        )
    }

    pub fn last_candidate_orthogonal_scores(&self) -> &[(f64, f64)] { &self.last_step_telemetry.candidate_orthogonal_scores }
    pub fn last_prefix_reused_keys(&self) -> usize { self.decode_cache.last_prefix_reused_keys() }
    pub(crate) fn parsed_segments(&self) -> Vec<LatticeSegment> { parse_atoms(&self.atoms).segments }
    pub fn committed_history(&self) -> &str { &self.committed_history }
    pub(crate) fn committed_history_str(&self) -> &str { &self.committed_history }
    pub(crate) fn step_telemetry_ref(&self) -> &DecodeStepTelemetry { &self.last_step_telemetry }
    pub fn config(&self) -> &DecodeConfig { &self.config }
    pub fn invalidate_decode_cache(&mut self) {
        self.fast_cache.clear();
        self.decode_cache.clear();
        self.refined_exact_cache = None;
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn has_preedit(&self) -> bool { !self.atoms.is_empty() }

    #[cfg(test)]
    #[inline]
    pub(crate) fn has_private_decode_neural_scratch(&self) -> bool {
        self.decode_cache.has_neural_scratch()
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn has_refined_exact_cache(&self) -> bool { self.refined_exact_cache.is_some() }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn last_span_is_single_incomplete_tail(&self) -> bool {
        self.cached_top_last_span == Some((SpanKind::IncompleteTail, 1))
    }

    /// O(1) read-only probe (`< 0.5 us`) deciding whether `action` requires a full decode of the
    /// unchanged current preedit buffer (e.g. `Space`, paging, candidate selection, or committing
    /// punctuation including `;`). Returns `false` when idle, in `QuickSymbol`, or when the action
    /// edits/appends to preedit (`v1.2`, `rust2`, letters, `'`, `Backspace`, `Escape`, `Enter`).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn action_needs_unchanged_full_decode(&self, action: &KeyAction, client_saw_stage1_only: bool) -> bool {
        if self.atoms.is_empty() || self.cached_mode == InputMode::QuickSymbol {
            return false;
        }
        if self.in_amend_mode() {
            return match *action {
                KeyAction::Space | KeyAction::Char { ch: ' ' } => true,
                KeyAction::Tab
                | KeyAction::Left
                | KeyAction::Right
                | KeyAction::PageNext
                | KeyAction::PagePrev
                | KeyAction::SelectCandidate { .. }
                | KeyAction::Backspace
                | KeyAction::Escape
                | KeyAction::Enter => false,
                KeyAction::Char { ch } => {
                    !(ch.is_ascii_alphanumeric()
                        || matches!(ch, '\u{001b}' | '\u{0008}' | '⌫' | '\n' | '-' | '=' | '\'' | '`' | '/'))
                }
            };
        }
        match *action {
            KeyAction::Escape
            | KeyAction::Char { ch: '\u{001b}' }
            | KeyAction::Backspace
            | KeyAction::Char { ch: '\u{0008}' | '⌫' }
            | KeyAction::Enter
            | KeyAction::Char { ch: '\n' }
            | KeyAction::Right => false,
            KeyAction::Tab | KeyAction::Left => {
                self.config.enable_smart_amend && self.cached_mode == InputMode::DualTrack
            }
            KeyAction::Space | KeyAction::Char { ch: ' ' } | KeyAction::PageNext | KeyAction::PagePrev => true,
            KeyAction::SelectCandidate { index } => index >= 1,
            KeyAction::Char { ch } => {
                match self.cached_mode {
                    InputMode::VerbatimSpan => {
                        ch == '\''
                            && self.config.smart_punctuation
                            && self.atoms.len() > 1
                            && matches!(self.atoms.last(), Some(InputAtom::OpenVerbatimQuote))
                    }
                    InputMode::ReverseLookup => {
                        let py_empty = matches!(self.atoms.last(), Some(InputAtom::OpenPinyinBacktick));
                        if ch == '`' && py_empty {
                            self.atoms.len() > 1
                        } else if ch == '\'' || ch.is_ascii_lowercase() {
                            false
                        } else if ch.is_ascii_digit() {
                            let d = (ch as u8 - b'0') as usize;
                            if !py_empty && (1..=9).contains(&d) {
                                true
                            } else {
                                !py_empty || self.atoms.len() > 1
                            }
                        } else {
                            !py_empty || self.atoms.len() > 1
                        }
                    }
                    InputMode::CapSpan => {
                        if ch == '\'' {
                            false
                        } else {
                            !(ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.'))
                        }
                    }
                    InputMode::DualTrack | InputMode::Idle => {
                        if ch == '\'' || ch.is_ascii_alphabetic() {
                            return false;
                        }
                        let ends_with_ident = matches!(
                            self.atoms.last(),
                            Some(InputAtom::IdentChar(_) | InputAtom::TailIdent { .. })
                        );
                        if ch.is_ascii_digit() {
                            if ends_with_ident {
                                return false;
                            }
                            let (top_last, cand_count) = self.displayed_tail_state(client_saw_stage1_only);
                            let top_ends_with_en = top_last.is_some_and(|(k, _)| k == SpanKind::EngAuto);
                            let d = (ch as u8 - b'0') as usize;
                            !top_ends_with_en && (1..=9).contains(&d) && d <= cand_count
                        } else if matches!(ch, '.' | '-' | '_' | '/' | ':') {
                            if ends_with_ident {
                                return false;
                            }
                            !matches!(self.displayed_tail_state(client_saw_stage1_only).0, Some((SpanKind::EngAuto, _)))
                        } else {
                            true
                        }
                    }
                    InputMode::QuickSymbol => false,
                }
            }
        }
    }

    /// Inject a same-generation background `RefinedNeuralOutput` obtained via Join directly into
    /// `refined_exact_cache` (or `CapsuleAux1` shortlist) without overwriting `last_stage1_candidates`
    /// (preserving `SelectCandidate` WYSIWYG anchoring and zero-spurious-habit semantics).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn inject_joined_exact_cache(
        &mut self,
        output: RefinedNeuralOutput,
        expected_rev: u64,
        engine: &Engine,
    ) -> bool {
        let (cur_store_rev, cur_store_tick, cur_pack_rev, cur_overlay_rev, cur_engine_rev) = self.engine_revisions(engine);
        if self.revision != expected_rev
            || self.revision != output.revision
            || (cur_store_rev, cur_store_tick) != output.store_revision
            || cur_pack_rev != output.pack_revision
            || cur_overlay_rev != output.pack_overlay_revision
            || cur_engine_rev != output.engine_revision
        {
            return false;
        }
        match (&mut self.amend_state, output.payload) {
            (
                AmendState::Normal,
                RefinedNeuralPayload::NormalLattice { exact_cache, resolved_aux2, .. },
            ) => {
                if let Some(resolved) = resolved_aux2 {
                    let matches_pending = self.pending_aux2_resolve.as_ref().is_some_and(|p| {
                        p.optimistic_range == resolved.optimistic_range && p.aux_keys == resolved.aux_keys
                    });
                    if !matches_pending {
                        return false;
                    }
                    self.pinned_patches = resolved.resolved_patches;
                    self.pending_aux2_resolve = None;
                }
                self.refined_exact_cache = Some(exact_cache);
                self.last_decode_us = output.elapsed_us;
                true
            }
            (
                AmendState::Normal,
                RefinedNeuralPayload::Aux2HoldTransition(hold),
            ) => {
                let matches_pending = self.pending_aux2_resolve.as_ref().is_some_and(|p| {
                    p.optimistic_range == hold.optimistic_range && p.aux_keys == hold.aux_keys
                });
                if !matches_pending {
                    return false;
                }
                // P0-1: During a Path-A Join commit/action, preserve the Layer-2 safe aux1 default.
                if let (Some(base_top1), Some(safe_pick)) = (
                    hold.base_decode.candidates.first(),
                    hold.aux1_out.shortlist.first(),
                ) {
                    let (patches, _) = build_pinned_patches_with_addition(
                        &hold.prev_pinned_patches,
                        base_top1,
                        &hold.base_decode.candidates,
                        hold.base_decode.active_key_count,
                        safe_pick.raw_range.clone(),
                        safe_pick.target_char,
                        1,
                        hold.base_used_two_code,
                    );
                    self.pinned_patches = patches;
                } else {
                    self.pinned_patches = hold.prev_pinned_patches;
                }
                self.pending_aux2_resolve = None;
                self.refined_exact_cache = None;
                self.last_decode_us = output.elapsed_us;
                true
            }
            (
                AmendState::CapsuleAux1 {
                    aux1: cur_aux1,
                    search_out,
                    unpolled_stage1_shortlist,
                    refined,
                    ..
                },
                RefinedNeuralPayload::AmendAuxSearch { aux1, shortlist },
            ) if *cur_aux1 == aux1 => {
                if !*refined && unpolled_stage1_shortlist.is_none() {
                    *unpolled_stage1_shortlist = Some(std::mem::replace(&mut search_out.shortlist, shortlist));
                } else {
                    search_out.shortlist = shortlist;
                }
                *refined = true;
                self.last_decode_us = output.elapsed_us;
                true
            }
            _ => false,
        }
    }

    #[inline]
    fn clear_stage1_display_cache(&mut self) {
        self.last_stage1_candidates.clear();
        self.last_stage1_pinned_patches = None;
        self.cached_stage1_cand_count = 0;
        self.cached_stage1_top_last_span = None;
    }

    #[inline]
    fn clear_preedit_buffers(&mut self) {
        self.clear_preedit_buffers_with_cache(None);
    }

    #[inline]
    fn clear_preedit_buffers_with_cache(&mut self, full_cache: Option<&mut IncrementalDecodeCache>) {
        self.atoms.clear();
        self.fast_cache.trim_idle(false);
        if let Some(ext) = full_cache {
            ext.trim_idle(false);
        }
        self.decode_cache.trim_idle(false);
        self.refined_exact_cache = None;
        self.clear_stage1_display_cache();
        self.clear_displayed_candidates();
    }

    #[inline]
    pub(crate) fn engine_revisions(&self, engine: &Engine) -> (u64, u64, u64, u64, u64) {
        let dict = engine.dict_for_scheme(self.config.input_scheme);
        let (_, overlay_rev) = engine.packs.resolve_overlay(&self.config.enabled_packs, dict);
        let (store_rev, store_tick) =
            effective_store_scoring_revision(&engine.store, self.config.enable_user_learning);
        (store_rev, store_tick, engine.packs.revision(), overlay_rev, engine.engine_revision())
    }

    #[inline]
    fn trailing_simp_cjk(&self) -> Option<char> {
        trailing_clause_cjk(&self.committed_history).map(|c| {
            if self.config.traditional_output { crate::filter::convert_char_t2s(c) } else { c }
        })
    }

    pub fn sync_context(&mut self, surrounding_left: &str) {
        let _ = self.sync_context_inner(surrounding_left);
    }

    /// Update left context from the host editor without producing a new displayed snapshot.
    /// Returns `true` iff `committed_history` actually changed. Preserves displayed Stage-1 /
    /// Normal candidate lists across no-op and active-preedit context syncs so WYSIWYG selection
    /// is never silently invalidated before the UI refreshes (R7-#3).
    pub(crate) fn sync_context_inner(&mut self, surrounding_left: &str) -> bool {
        self.pending_retype = None;
        let chars: Vec<char> = surrounding_left.chars().collect();
        let tail: String = chars[chars.len().saturating_sub(64)..].iter().collect();
        if self.committed_history != tail {
            self.committed_history = tail;
            self.punct.sync_from_history(&self.committed_history);
            self.last_commit = None;
            self.fast_cache.trim_idle(false);
            self.decode_cache.trim_idle(false);
            self.refined_exact_cache = None;
            if self.atoms.is_empty() {
                if self.in_amend_mode() {
                    self.amend_state = AmendState::Normal;
                }
                self.pending_unpolled_aux2_hold = None;
                self.clear_stage1_display_cache();
                self.clear_displayed_candidates();
            } else {
                // R8-#3: Preserve active AmendState (and its displayed replacement shortlist)
                // across non-snapshot context updates so candidate selection still pins the
                // displayed replacement instead of unexpectedly committing a Normal sentence.
                self.mark_displayed_context_stale();
            }
            self.bump_revision();
            true
        } else {
            false
        }
    }

    /// Seed the rolling `committed_history` up to the full internal `KEEP_CHARS` (`128`-char)
    /// window without truncating to `sync_context`'s 64-char host surrounding-text contract,
    /// preserving bit-exact `96`-char `Cache-LM` parity for cold counterfactual and PrefixReuse checks.
    pub fn seed_history_exact(&mut self, history: &str) {
        const KEEP_CHARS: usize = 128;
        self.pending_retype = None;
        let chars: Vec<char> = history.chars().collect();
        let tail: String = chars[chars.len().saturating_sub(KEEP_CHARS)..].iter().collect();
        if self.committed_history != tail {
            self.committed_history = tail;
            self.punct.sync_from_history(&self.committed_history);
            self.last_commit = None;
            self.fast_cache.trim_idle(false);
            self.decode_cache.trim_idle(false);
            self.refined_exact_cache = None;
            if self.atoms.is_empty() {
                if self.in_amend_mode() {
                    self.amend_state = AmendState::Normal;
                }
                self.pending_unpolled_aux2_hold = None;
                self.clear_stage1_display_cache();
                self.clear_displayed_candidates();
            } else {
                self.mark_displayed_context_stale();
            }
            self.bump_revision();
        }
    }

    /// Record a literal character passed straight through to the host application while Idle
    /// without clobbering the rolling `Cache-LM` history or `SmartPunctuator` quote-pairing state.
    pub fn note_passthrough_char(&mut self, ch: char) {
        let _ = self.note_passthrough_char_inner(ch);
    }

    pub(crate) fn note_passthrough_char_inner(&mut self, ch: char) -> bool {
        if ch.is_control() && ch != '\n' && ch != '\t' {
            return false;
        }
        self.committed_history.push(ch);
        self.trim_committed_history();
        self.last_commit = None;
        self.pending_retype = None;
        self.fast_cache.trim_idle(false);
        self.decode_cache.trim_idle(false);
        self.refined_exact_cache = None;
        if self.atoms.is_empty() {
            self.clear_stage1_display_cache();
            self.clear_displayed_candidates();
        } else {
            self.mark_displayed_context_stale();
        }
        self.bump_revision();
        true
    }

    /// Reconcile a 1-character host-reported preceding character (e.g. TSF/IMK post-digit tracker)
    /// for smart-punctuation exemptions (`3.14`, `12:30`, `foo_bar`) without wiping `committed_history`,
    /// `SmartPunctuator` open-quote parity, or `pending_retype` undo-learning state.
    pub fn note_host_prev_char(&mut self, prev: char) {
        let _ = self.note_host_prev_char_inner(prev);
    }

    pub(crate) fn note_host_prev_char_inner(&mut self, prev: char) -> bool {
        if self.committed_history.chars().last() == Some(prev) {
            return false;
        }
        if prev.is_ascii_alphanumeric() || matches!(prev, '_' | '/' | ':' | '.') {
            return self.note_passthrough_char_inner(prev);
        }
        false
    }

    fn trim_committed_history(&mut self) {
        const MAX_HIST_BYTES: usize = 512;
        const KEEP_CHARS: usize = 128;
        if self.committed_history.len() > MAX_HIST_BYTES {
            let chars: Vec<char> = self.committed_history.chars().collect();
            if chars.len() > KEEP_CHARS {
                self.committed_history = chars[chars.len() - KEEP_CHARS..].iter().collect();
            }
        }
    }

    pub fn set_config(&mut self, engine: &Engine, config: DecodeConfig) -> SessionSnapshot {
        self.set_config_with_external_full_cache(engine, config, None)
    }

    pub(crate) fn set_config_with_external_full_cache(
        &mut self,
        engine: &Engine,
        config: DecodeConfig,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let scheme_changed = self.config.input_scheme != config.input_scheme;
        let amend_disabled = !config.enable_smart_amend;
        self.bump_revision();
        self.config = config;
        // P1-9: Clear one-step aux2 undo marker unconditionally on every config change (AMEND.md §2.4).
        self.last_closed_by_aux2 = None;
        if scheme_changed || amend_disabled {
            self.clear_amend_state_and_patches();
        } else {
            let _ = self.settle_unpolled_aux2_hold_to_safe_default();
            if self.in_amend_mode() {
                // Re-anchor amend mode cleanly to Normal if config changed mid-amend (e.g. page_size/trad).
                self.amend_state = AmendState::Normal;
                self.amend_warning = None;
            }
        }
        if scheme_changed {
            self.last_commit = None;
            self.pending_retype = None;
            self.clear_pending_amends_and_bump_comp();
        }
        self.fast_cache.clear();
        self.decode_cache.clear();
        if let Some(fc) = full_cache.as_deref_mut() {
            fc.clear();
        }
        self.refined_exact_cache = None;
        self.clear_stage1_display_cache();
        self.page_index = 0;
        self.last_committed = None;
        self.last_event_note = "Updated decoder configuration".to_string();
        self.recompute_and_snapshot_with_options(engine, None, None, false, full_cache)
    }

    pub fn reset(&mut self, clear_history: bool, engine: &Engine) -> SessionSnapshot {
        self.bump_revision();
        self.clear_preedit_buffers();
        if clear_history {
            self.fast_cache.trim_idle(true);
            self.decode_cache.trim_idle(true);
        }
        self.pending_retype = None;
        self.clear_amend_state_and_patches();
        self.clear_pending_amends_and_bump_comp();
        self.last_step_telemetry = DecodeStepTelemetry::default();
        self.page_index = 0;
        self.last_committed = None;
        if clear_history {
            self.committed_history.clear();
            if self.committed_history.capacity() > 1024 {
                self.committed_history.shrink_to_fit();
            }
            self.last_commit = None;
            self.last_event_note = "Reset session and cleared history".to_string();
        } else {
            self.last_event_note = "Cleared preedit buffer".to_string();
        }
        self.punct.sync_from_history(&self.committed_history);
        self.recompute_and_snapshot(engine)
    }

    pub fn handle_sequence_fast(&mut self, engine: &Engine, seq: &str) -> SessionSnapshot {
        self.sync_refreshed_snapshot_meta();
        let amend_active = self.in_amend_mode() || !self.pinned_patches.is_empty();
        let mode_blocking = !self.atoms.is_empty() && matches!(self.cached_mode, InputMode::QuickSymbol | InputMode::ReverseLookup);
        let (mut saw_upper, mut saw_lower_after_upper, mut second_upper, mut has_quote) = (false, false, false, false);
        for ch in seq.chars() {
            if ch == '\'' { has_quote = true; }
            else if ch.is_ascii_uppercase() { second_upper |= saw_lower_after_upper; saw_upper = true; }
            else if ch.is_ascii_lowercase() && saw_upper { saw_lower_after_upper = true; }
        }
        let simple = !seq.is_empty() && !mode_blocking && !amend_active
            && !(saw_upper && (has_quote || second_upper)) && !seq.contains("''")
            && seq.chars().all(|c| c.is_ascii_alphabetic() || c == '\'');
        if !simple {
            let mut snap: Option<SessionSnapshot> = None;
            for ch in seq.chars() {
                if let Some(action) = tiger_types::map_sequence_char(ch) {
                    snap = Some(self.handle_key(engine, action));
                }
            }
            return snap.unwrap_or_else(|| self.snapshot(engine));
        }
        self.last_closed_by_aux2 = None;

        let (mut in_verbatim, mut in_cap) = (false, false);
        for ch in seq.chars() {
            if in_verbatim {
                if ch == '\'' {
                    if matches!(self.atoms.last(), Some(InputAtom::OpenVerbatimQuote)) { self.atoms.pop(); }
                    else { self.atoms.push(InputAtom::CloseVerbatimQuote); }
                    in_verbatim = false;
                } else {
                    self.atoms.push(InputAtom::VerbatimChar(ch));
                }
            } else if ch == '\'' {
                if in_cap { self.atoms.push(InputAtom::CloseCapQuote); in_cap = false; }
                else { self.atoms.push(InputAtom::OpenVerbatimQuote); in_verbatim = true; }
            } else if ch.is_ascii_uppercase() {
                self.atoms.push(if in_cap { InputAtom::CapAppend(ch) } else { InputAtom::CapStart(ch) });
                in_cap = true;
            } else if ch.is_ascii_lowercase() {
                self.atoms.push(if in_cap { InputAtom::CapAppend(ch) } else { InputAtom::DualChar(ch) });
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

    pub fn process_key_with_live_context(
        &mut self, engine: &Engine, action: KeyAction, secure_input: bool, live_entities: Option<&HashMap<String, f64>>,
    ) -> SessionSnapshot {
        self.process_key_with_options(engine, action, secure_input, live_entities, None, false)
    }

    pub fn process_key_with_options(
        &mut self, engine: &Engine, action: KeyAction, secure_input: bool,
        live_entities: Option<&HashMap<String, f64>>, cancel_token: Option<NeuralCancelToken<'_>>, defer_neural_on_preedit: bool,
    ) -> SessionSnapshot {
        self.process_key_with_displayed_stage1_options(engine, action, secure_input, live_entities, cancel_token, defer_neural_on_preedit, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn process_key_with_displayed_stage1_options(
        &mut self, engine: &Engine, action: KeyAction, secure_input: bool,
        live_entities: Option<&HashMap<String, f64>>, cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool, client_saw_stage1_only: bool,
    ) -> SessionSnapshot {
        self.process_key_with_external_full_cache(
            engine, action, secure_input, live_entities, cancel_token,
            defer_neural_on_preedit, client_saw_stage1_only, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn process_key_with_external_full_cache(
        &mut self, engine: &Engine, action: KeyAction, secure_input: bool,
        live_entities: Option<&HashMap<String, f64>>, cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool, client_saw_stage1_only: bool,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        if secure_input {
            return SessionSnapshot {
                committed: None, committed_history: String::new(), raw_display: String::new(),
                active_key_count: 0, mode: InputMode::Idle, preedit_segments: Vec::new(), candidates: Vec::new(),
                decode_us: 0, last_event_note: "Secure input active: passthrough (no state mutated or recorded)".to_string(),
                config: self.config.clone(), page_index: 0, total_pages: 1, revision: self.revision, neural_pending: false,
                amend_ui: None,
            };
        }

        // Apply any routing metadata produced by an explicit `&self` `Session::snapshot()` refresh
        // (R4-#4) before routing digits, punctuation, or candidate selection.
        self.sync_refreshed_snapshot_meta();

        self.bump_revision();
        self.last_committed = None;
        self.amend_warning = None;

        // Enter always commits raw ASCII verbatim and clears all amend state & patches (0 DB writes).
        if matches!(action, KeyAction::Enter | KeyAction::Char { ch: '\n' }) {
            self.clear_amend_state_and_patches();
            return self.handle_enter(engine, live_entities, full_cache);
        }

        // Dispatch all keys through the orthogonal AmendState FSM whenever non-Normal.
        if self.in_amend_mode() {
            return self.handle_amend_mode_key(
                engine, action, live_entities, cancel_token, defer_neural_on_preedit, client_saw_stage1_only, full_cache,
            );
        }

        // Clear one-step aux2 undo marker on any non-(Backspace/Escape) interaction in Normal mode.
        if !matches!(
            action,
            KeyAction::Backspace
                | KeyAction::Char { ch: '\u{0008}' | '⌫' }
                | KeyAction::Escape
                | KeyAction::Char { ch: '\u{001b}' }
        ) {
            self.last_closed_by_aux2 = None;
        }

        match action {
            KeyAction::Tab => self.handle_normal_tab(engine, live_entities, full_cache),
            KeyAction::Left => self.handle_normal_left(engine, live_entities, full_cache),
            KeyAction::Right => {
                let _ = self.settle_unpolled_aux2_hold_to_safe_default();
                if self.atoms.is_empty() {
                    self.finish_recompute_str(engine, live_entities, cancel_token, false, "Right (Idle): passthrough", full_cache)
                } else {
                    self.finish_recompute_str(engine, live_entities, cancel_token, false, "Right: already at end of preedit", full_cache)
                }
            }
            KeyAction::Escape | KeyAction::Char { ch: '\u{001b}' } => {
                if let Some(undo) = self.last_closed_by_aux2.take() {
                    let prev_patches = match undo {
                        ClosedAux2Undo::Global { prev_pinned_patches, .. }
                        | ClosedAux2Undo::Locked { prev_pinned_patches, .. } => prev_pinned_patches,
                    };
                    self.pinned_patches = prev_patches;
                    self.pending_aux2_resolve = None;
                    self.pending_unpolled_aux2_hold = None;
                    self.page_index = 0;
                    return self.finish_recompute_str(
                        engine, live_entities, cancel_token, defer_neural_on_preedit,
                        "Escape: reverted last aux2 amend patch", full_cache,
                    );
                }
                self.clear_preedit_buffers_with_cache(full_cache.as_deref_mut());
                self.pending_retype = None;
                self.clear_amend_state_and_patches();
                self.clear_pending_amends_and_bump_comp();
                self.page_index = 0;
                self.finish_recompute(engine, live_entities, cancel_token, false, "Escape: cleared preedit buffer", full_cache)
            }
            KeyAction::Backspace | KeyAction::Char { ch: '\u{0008}' | '⌫' } => {
                self.handle_backspace(engine, live_entities, cancel_token, defer_neural_on_preedit, full_cache)
            }
            KeyAction::Space | KeyAction::Char { ch: ' ' } => self.handle_space(engine, live_entities, full_cache),
            KeyAction::Enter | KeyAction::Char { ch: '\n' } => unreachable!(),
            KeyAction::SelectCandidate { index } => {
                self.handle_select_candidate(engine, index, live_entities, client_saw_stage1_only, full_cache)
            }
            KeyAction::PageNext => self.step_page(engine, 1, live_entities, cancel_token, defer_neural_on_preedit, full_cache),
            KeyAction::PagePrev => self.step_page(engine, -1, live_entities, cancel_token, defer_neural_on_preedit, full_cache),
            KeyAction::Char { ch } => {
                self.handle_printable_char(
                    engine, ch, live_entities, cancel_token, defer_neural_on_preedit, client_saw_stage1_only, full_cache,
                )
            }
        }
    }

    pub fn refine_pending_neural(
        &mut self, engine: &Engine, live_entities: Option<&HashMap<String, f64>>, cancel_token: Option<NeuralCancelToken<'_>>,
    ) -> Option<SessionSnapshot> {
        if !engine.has_neural() || self.atoms.is_empty() || cancel_token.is_some_and(|c| c.is_cancelled()) { return None; }
        let parsed = parse_atoms(&self.atoms);
        if !is_composing_mode(parsed.structural_mode) { return None; }

        let t0 = StepTimer::start();
        if let AmendState::CapsuleAux1 {
            ref mut search_out,
            ref mut unpolled_stage1_shortlist,
            ref mut refined,
            ..
        } = self.amend_state
        {
            if *refined || search_out.shortlist.len() <= 1 {
                return None;
            }
            let model_hist = model_history_cow(&self.committed_history, &self.config);
            let mut shortlist = search_out.shortlist.clone();
            let base_text = search_out.base_text.clone();
            let _ = unpolled_stage1_shortlist;
            plan_b_stage2_rerank(
                &mut shortlist,
                &base_text,
                &model_hist,
                &engine.lm,
                self.decode_cache.neural_scratch_mut(),
                cancel_token,
            )?;
            if cancel_token.is_some_and(|c| c.is_cancelled()) {
                return None;
            }
            // R2-P1-3: Preserve the displayed Stage-1 shortlist until the UI acknowledges the
            // refined snapshot via `ack_refined` / `poll_refined`, matching `AsyncEngineHost`.
            if let AmendState::CapsuleAux1 {
                ref mut search_out,
                ref mut unpolled_stage1_shortlist,
                ref mut refined,
                ..
            } = self.amend_state
            {
                if !*refined && unpolled_stage1_shortlist.is_none() {
                    *unpolled_stage1_shortlist = Some(std::mem::replace(&mut search_out.shortlist, shortlist));
                } else {
                    search_out.shortlist = shortlist;
                }
                *refined = true;
            }
            let elapsed_us = t0.elapsed_us();
            return Some(self.finalize_amend_snapshot(&parsed, elapsed_us, None, false, engine));
        }

        if self.in_amend_mode() {
            return None;
        }

        if self.pending_aux2_resolve.is_some() {
            match self.resolve_pending_aux2_inner(engine, cancel_token, None, true) {
                Aux2ResolveStatus::Cancelled => return None,
                Aux2ResolveStatus::DeferredHold(hold) => {
                    let elapsed_us = t0.elapsed_us();
                    self.last_decode_us = elapsed_us;
                    let preview = self.build_aux2_hold_preview_snapshot(&hold, &parsed, elapsed_us, engine);
                    self.pending_unpolled_aux2_hold = Some(hold);
                    return Some(preview);
                }
                Aux2ResolveStatus::Applied(added_meta) => {
                    let ov_rev = engine.store.override_revision();
                    let decoded = self.decode_segments(engine, &parsed.segments, live_entities, cancel_token, None);
                    if cancel_token.is_some_and(|c| c.is_cancelled()) { return None; }
                    self.apply_aux2_cascade_after_decode(added_meta, &decoded);
                    let elapsed_us = t0.elapsed_us();
                    self.last_decode_us = elapsed_us;
                    let eff_scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
                    self.set_displayed_candidates(decoded.candidates.clone(), ov_rev);
                    return Some(self.build_paged_snapshot(
                        parsed, decoded, elapsed_us, None, Stage1CachePolicy::Preserve, false, eff_scheme, ov_rev,
                    ));
                }
            }
        }
        let ov_rev = engine.store.override_revision();
        let decoded = self.decode_segments(engine, &parsed.segments, live_entities, cancel_token, None);
        if cancel_token.is_some_and(|c| c.is_cancelled()) { return None; }
        let elapsed_us = t0.elapsed_us();
        self.last_decode_us = elapsed_us;
        let eff_scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        self.set_displayed_candidates(decoded.candidates.clone(), ov_rev);
        Some(self.build_paged_snapshot(
            parsed, decoded, elapsed_us, None, Stage1CachePolicy::Preserve, false, eff_scheme, ov_rev,
        ))
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn capture_pending_neural_input(&mut self, engine: &Engine) -> Option<PendingNeuralInput> {
        if !engine.has_neural() || self.atoms.is_empty() { return None; }
        let (store_rev, store_tick, pack_revision, pack_overlay_revision, engine_revision) = self.engine_revisions(engine);
        let payload = match &self.amend_state {
            AmendState::Normal => PendingNeuralPayload::NormalLattice {
                atoms: self.atoms.clone(),
                amend_constraints: self.active_constraints(),
                pending_aux2_resolve: self.pending_aux2_resolve.clone(),
            },
            AmendState::CapsuleAux1 { aux1, search_out, refined: false, .. }
                if search_out.shortlist.len() > 1 =>
            {
                PendingNeuralPayload::AmendAuxSearch {
                    aux1: aux1.clone(),
                    base_text: search_out.base_text.clone(),
                    shortlist: search_out.shortlist.clone(),
                }
            }
            _ => return None,
        };
        Some(PendingNeuralInput {
            revision: self.revision,
            store_revision: (store_rev, store_tick),
            pack_revision,
            pack_overlay_revision,
            engine_revision,
            config: self.config.clone(),
            committed_history: self.committed_history.clone(),
            payload,
        })
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn commit_refined_neural_output(
        &mut self, engine: &Engine, pending: &mut Option<RefinedNeuralOutput>, cancel: NeuralCancelToken<'_>,
    ) -> Option<SessionSnapshot> {
        let out = pending.as_ref()?;
        let (cur_store_rev, cur_store_tick, cur_pack_rev, cur_overlay_rev, cur_engine_rev) = self.engine_revisions(engine);
        if cancel.is_cancelled()
            || self.revision != out.revision
            || (cur_store_rev, cur_store_tick) != out.store_revision
            || cur_pack_rev != out.pack_revision
            || cur_overlay_rev != out.pack_overlay_revision
            || cur_engine_rev != out.engine_revision
        {
            return None;
        }
        // Validate strict amend_state <-> payload match BEFORE consuming `pending`.
        let payload_matches = match (&self.amend_state, &out.payload) {
            (AmendState::Normal, RefinedNeuralPayload::NormalLattice { resolved_aux2, .. }) => {
                match resolved_aux2 {
                    Some(r) => self.pending_aux2_resolve.as_ref().is_some_and(|p| {
                        p.optimistic_range == r.optimistic_range && p.aux_keys == r.aux_keys
                    }),
                    None => true,
                }
            }
            (AmendState::Normal, RefinedNeuralPayload::Aux2HoldTransition(hold)) => {
                self.pending_aux2_resolve.as_ref().is_some_and(|p| {
                    p.optimistic_range == hold.optimistic_range && p.aux_keys == hold.aux_keys
                })
            }
            (
                AmendState::CapsuleAux1 { aux1: cur_aux1, .. },
                RefinedNeuralPayload::AmendAuxSearch { aux1, .. },
            ) => cur_aux1 == aux1,
            _ => false,
        };
        if !payload_matches {
            return None;
        }

        let output = pending.take()?;
        let eff_scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        match output.payload {
            RefinedNeuralPayload::NormalLattice { exact_cache, parsed, decoded, resolved_aux2 } => {
                if let Some(resolved) = resolved_aux2 {
                    self.pinned_patches = resolved.resolved_patches;
                    self.pending_aux2_resolve = None;
                }
                self.refined_exact_cache = Some(exact_cache);
                self.last_decode_us = output.elapsed_us;
                let ov_rev = engine.store.override_revision();
                self.set_pending_refined_display(output.revision, ov_rev, decoded.candidates.clone());
                Some(self.build_paged_snapshot(
                    parsed, decoded, output.elapsed_us, None, Stage1CachePolicy::Preserve, false, eff_scheme, ov_rev,
                ))
            }
            RefinedNeuralPayload::Aux2HoldTransition(hold) => {
                // R2-P0-1 & R2-P0-2: Never reopen a stale hold on a modified composition, and never
                // mutate `self.amend_state` into `CapsuleAux2Hold` before the client acknowledges
                // displaying this snapshot via `poll_refined` (`acknowledge_refined_display`).
                let cur_keys: usize = self.atoms.iter().map(|&a| atom_key_count(a)).sum();
                if cur_keys != hold.base_decode.active_key_count {
                    return None;
                }
                self.pending_aux2_resolve = None;
                self.refined_exact_cache = None;
                self.last_decode_us = output.elapsed_us;
                let parsed = parse_atoms(&self.atoms);
                let preview = self.build_aux2_hold_preview_snapshot(&hold, &parsed, output.elapsed_us, engine);
                self.pending_unpolled_aux2_hold = Some(hold);
                Some(preview)
            }
            RefinedNeuralPayload::AmendAuxSearch { shortlist, .. } => {
                if let AmendState::CapsuleAux1 {
                    ref mut search_out,
                    ref mut unpolled_stage1_shortlist,
                    ref mut refined,
                    ..
                } = self.amend_state
                {
                    if !*refined && unpolled_stage1_shortlist.is_none() {
                        *unpolled_stage1_shortlist = Some(std::mem::replace(&mut search_out.shortlist, shortlist));
                    } else {
                        search_out.shortlist = shortlist;
                    }
                    *refined = true;
                }
                let parsed = parse_atoms(&self.atoms);
                Some(self.finalize_amend_snapshot(&parsed, output.elapsed_us, None, false, engine))
            }
        }
    }

    pub fn snapshot(&self, engine: &Engine) -> SessionSnapshot {
        let t0 = StepTimer::start();
        let parsed = parse_atoms(&self.atoms);
        if self.in_amend_mode() {
            let decode_us = if self.last_decode_us > 0 { self.last_decode_us } else { t0.elapsed_us() };
            return self.build_amend_mode_snapshot(&parsed, decode_us, self.last_committed.clone(), false, engine).0;
        }
        let ov_rev = engine.store.override_revision();
        let constraints = self.active_constraints();
        let mut decoded = run_lattice_decode(
            engine, &self.config, &self.committed_history, &parsed.segments,
            None, None, false, self.suppress_drafts_for_audit, &constraints, None,
        );
        let decode_us = if self.last_decode_us > 0 { self.last_decode_us } else { t0.elapsed_us() };
        let mode = resolve_effective_mode(&parsed, &decoded);
        let eff_scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        let suspect_mask = self.compute_normal_suspect_mask(mode, &decoded.candidates, decoded.active_key_count, eff_scheme);
        let top1_intervals = decoded
            .candidates
            .first()
            .map(|c| compute_span_key_intervals(&c.spans))
            .unwrap_or_default();
        let top_last_span = decoded
            .candidates
            .first()
            .and_then(|c| c.spans.last())
            .map(|sp| (sp.kind, sp.raw_code.chars().count()));
        let trailing_cap = compute_trailing_cap_summary(&parsed, &decoded);
        let full_displayed = if self.atoms.is_empty() {
            Vec::new()
        } else {
            decoded.candidates.clone()
        };
        let (page_index, total_pages, candidates) = take_page(&mut decoded.candidates, self.config.page_size, self.page_index);
        {
            let mut ds = self.displayed_state.lock().unwrap_or_else(|p| p.into_inner());
            ds.candidates = full_displayed;
            ds.override_rev = ov_rev;
            ds.context_stale = false;
            ds.pending_refined = None;
            ds.refreshed_meta = Some(RefreshedRoutingMeta {
                mode,
                cand_count: candidates.len(),
                top_last_span,
                trailing_cap,
                page_index,
            });
        }
        let mut snap = SessionSnapshot {
            committed: self.last_committed.clone(), committed_history: self.committed_history.clone(),
            raw_display: parsed.raw_display, active_key_count: decoded.active_key_count, mode,
            preedit_segments: decoded.preedit_segments, candidates, decode_us,
            last_event_note: self.last_event_note.clone(), config: self.config.clone(),
            page_index, total_pages, revision: self.revision, neural_pending: false,
            amend_ui: None,
        };
        self.decorate_normal_snapshot(&mut snap, &suspect_mask, &top1_intervals);
        snap
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn snapshot_and_ack_display(&mut self, engine: &Engine) -> (SessionSnapshot, bool) {
        let snap = self.snapshot(engine);
        self.sync_refreshed_snapshot_meta();
        if !self.in_amend_mode() && self.pending_unpolled_aux2_hold.is_none() {
            self.clear_stage1_display_cache();
            (snap, true)
        } else {
            (snap, false)
        }
    }

    fn compute_normal_suspect_mask(
        &self,
        mode: InputMode,
        full_candidates: &[CandidateView],
        active_key_count: usize,
        scheme: InputScheme,
    ) -> Vec<u8> {
        if !self.config.enable_suspect_underline
            || mode != InputMode::DualTrack
            || active_key_count <= self.config.suspect_tail_guard_keys.max(4)
        {
            return Vec::new();
        }
        let pinned = self.pinned_ranges();
        compute_steady_zone_suspect_mask(
            full_candidates,
            active_key_count,
            &pinned,
            scheme,
            self.config.suspect_warn_threshold,
            self.config.suspect_tail_guard_keys,
        )
    }

    fn decorate_normal_snapshot(
        &self,
        snap: &mut SessionSnapshot,
        suspect_mask: &[u8],
        top1_intervals: &[Range<usize>],
    ) {
        if !self.config.enable_smart_amend {
            snap.amend_ui = None;
            return;
        }
        if snap.mode == InputMode::DualTrack && !self.atoms.is_empty() {
            let pinned_ranges = self.pinned_ranges();
            for seg in &mut snap.preedit_segments {
                let Some(sp_idx) = seg.span_index else { continue };
                if let Some(iv) = top1_intervals.get(sp_idx) {
                    if pinned_ranges.iter().any(|p| p.start < iv.end && p.end > iv.start) {
                        seg.focus_kind = PreeditFocusKind::Pinned;
                        seg.suspect_level = 0;
                        continue;
                    }
                }
                if suspect_mask.get(sp_idx).copied().unwrap_or(0) > 0 {
                    seg.suspect_level = 1;
                }
            }
            if !self.pinned_patches.is_empty() || self.amend_warning.is_some() {
                snap.amend_ui = Some(AmendUiState {
                    phase: AmendPhase::Normal,
                    aux_keys: String::new(),
                    focus_span_index: None,
                    pinned_count: self.pinned_patches.len(),
                    warning: self.amend_warning.clone(),
                    digit_pins_only: false,
                });
            }
        }
    }

    #[inline]
    fn reconcile_surviving_patches(&mut self, decoded: &DecodeOutput) {
        if !self.pinned_patches.is_empty() && decoded.surviving_amend_constraints < self.pinned_patches.len() {
            self.pinned_patches.truncate(decoded.surviving_amend_constraints);
            if self.pinned_patches.is_empty() {
                self.pending_aux2_resolve = None;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_paged_snapshot(
        &mut self, parsed: ParsedBuffer, mut decoded: DecodeOutput, decode_us: u64,
        committed: Option<String>, stage1_policy: Stage1CachePolicy, neural_pending: bool,
        eff_scheme: InputScheme, override_rev: u64,
    ) -> SessionSnapshot {
        self.reconcile_surviving_patches(&decoded);
        self.last_step_telemetry = decoded.telemetry;
        decoded.telemetry = DecodeStepTelemetry::default();
        let mode = resolve_effective_mode(&parsed, &decoded);
        self.cached_top_last_span = decoded.candidates.first().and_then(|c| c.spans.last()).map(|sp| (sp.kind, sp.raw_code.chars().count()));
        self.cached_trailing_cap = compute_trailing_cap_summary(&parsed, &decoded);
        let suspect_mask = self.compute_normal_suspect_mask(mode, &decoded.candidates, decoded.active_key_count, eff_scheme);
        let top1_intervals = if self.pinned_patches.is_empty() {
            Vec::new()
        } else {
            decoded
                .candidates
                .first()
                .map(|c| compute_span_key_intervals(&c.spans))
                .unwrap_or_default()
        };

        let (page_index, total_pages, page_candidates) = match stage1_policy {
            Stage1CachePolicy::Preserve => take_page(&mut decoded.candidates, self.config.page_size, self.page_index),
            Stage1CachePolicy::Clear => {
                self.clear_stage1_display_cache();
                if self.atoms.is_empty() {
                    self.set_displayed_candidates(Vec::new(), override_rev);
                } else {
                    self.set_displayed_candidates(decoded.candidates.clone(), override_rev);
                }
                take_page(&mut decoded.candidates, self.config.page_size, self.page_index)
            }
            Stage1CachePolicy::StoreDeferred => {
                let (ps, total) = (self.config.page_size.max(1), decoded.candidates.len());
                let total_pages = total.div_ceil(ps).max(1);
                let clamped_idx = self.page_index.min(total_pages - 1);
                let start = clamped_idx * ps;
                let end = (start + ps).min(total);
                let page = if start < total { decoded.candidates[start..end].to_vec() } else { Vec::new() };
                self.set_displayed_candidates(decoded.candidates.clone(), override_rev);
                self.last_stage1_candidates = decoded.candidates;
                self.last_stage1_pinned_patches = Some(self.pinned_patches.clone());
                (clamped_idx, total_pages, page)
            }
        };
        self.page_index = page_index;
        self.cached_mode = mode;
        self.cached_cand_count = page_candidates.len();
        if matches!(stage1_policy, Stage1CachePolicy::StoreDeferred) {
            self.cached_stage1_cand_count = self.cached_cand_count;
            self.cached_stage1_top_last_span = self.cached_top_last_span;
        }

        let mut snap = SessionSnapshot {
            committed, committed_history: self.committed_history.clone(), raw_display: parsed.raw_display,
            active_key_count: decoded.active_key_count, mode, preedit_segments: decoded.preedit_segments,
            candidates: page_candidates, decode_us, last_event_note: self.last_event_note.clone(),
            config: self.config.clone(), page_index: self.page_index, total_pages, revision: self.revision, neural_pending,
            amend_ui: None,
        };
        self.decorate_normal_snapshot(&mut snap, &suspect_mask, &top1_intervals);
        snap
    }

    #[allow(clippy::too_many_arguments)]
    fn build_snapshot_from_page(
        &mut self, parsed: ParsedBuffer, mut decoded: DecodeOutput,
        page_index: usize, total_pages: usize, decode_us: u64,
        committed: Option<String>, neural_pending: bool,
        suspect_mask: &[u8], top1_intervals: &[Range<usize>],
    ) -> SessionSnapshot {
        self.reconcile_surviving_patches(&decoded);
        self.last_step_telemetry = decoded.telemetry;
        decoded.telemetry = DecodeStepTelemetry::default();
        let mode = resolve_effective_mode(&parsed, &decoded);
        self.cached_top_last_span = decoded.candidates.first().and_then(|c| c.spans.last()).map(|sp| (sp.kind, sp.raw_code.chars().count()));
        self.cached_trailing_cap = compute_trailing_cap_summary(&parsed, &decoded);
        self.clear_stage1_display_cache();
        self.page_index = page_index;
        self.cached_mode = mode;
        self.cached_cand_count = decoded.candidates.len();
        let mut snap = SessionSnapshot {
            committed, committed_history: self.committed_history.clone(), raw_display: parsed.raw_display,
            active_key_count: decoded.active_key_count, mode, preedit_segments: decoded.preedit_segments,
            candidates: decoded.candidates, decode_us, last_event_note: self.last_event_note.clone(),
            config: self.config.clone(), page_index: self.page_index, total_pages, revision: self.revision, neural_pending,
            amend_ui: None,
        };
        self.decorate_normal_snapshot(&mut snap, suspect_mask, top1_intervals);
        snap
    }

    fn decode_segments(
        &mut self, engine: &Engine, segments: &[LatticeSegment],
        live_entities: Option<&HashMap<String, f64>>, cancel_token: Option<NeuralCancelToken<'_>>,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> DecodeOutput {
        self.decode_segments_with_mode(engine, segments, live_entities, cancel_token, false, full_cache)
    }

    fn decode_segments_for_commit(
        &mut self, engine: &Engine, segments: &[LatticeSegment],
        live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> DecodeOutput {
        let constraints = self.active_constraints();
        let (dict, compound2_override) = engine.dict_and_compound2_for_scheme(self.config.input_scheme);
        let (_, pack_revision) = engine.packs.resolve_overlay(&self.config.enabled_packs, dict);
        let extras = ExtraScoringContext {
            live_entities, cancel_token: None, fast_preedit: false,
            fast_phrases: Some(engine.fast_phrases_for_scheme(dict.scheme())),
            compound2_override, suppress_drafts: self.suppress_drafts_for_audit,
            amend_constraints: &constraints,
        };
        if let Some(decoded) = self.refined_exact_cache.as_mut().and_then(|c| {
            c.take_exact_full(
                segments, &self.committed_history, &self.config,
                &engine.store, pack_revision, engine.engine_revision(), &extras,
            )
        }) {
            return decoded;
        }
        self.refined_exact_cache = None;
        let target_cache: &mut IncrementalDecodeCache = match full_cache.as_deref_mut() {
            Some(ext) => ext,
            None => &mut self.decode_cache,
        };
        if let Some(decoded) = target_cache.take_exact_full(
            segments, &self.committed_history, &self.config,
            &engine.store, pack_revision, engine.engine_revision(), &extras,
        ) {
            return decoded;
        }
        let out = run_lattice_decode(
            engine, &self.config, &self.committed_history,
            segments, live_entities, None, false, self.suppress_drafts_for_audit,
            &constraints, Some(target_cache),
        );
        self.reconcile_surviving_patches(&out);
        out
    }

    fn decode_segments_paged(
        &mut self, engine: &Engine, segments: &[LatticeSegment],
        live_entities: Option<&HashMap<String, f64>>, cancel_token: Option<NeuralCancelToken<'_>>,
        page_index: usize, mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> (usize, usize, DecodeOutput, bool) {
        if self.refined_exact_cache.is_some() && !cancel_token.is_some_and(|c| c.is_cancelled()) {
            if let Some((p, tp, out, from_refined)) = self.lookup_exact_cached_decode_paged(
                engine, segments, live_entities, page_index, full_cache.as_deref(),
            ) {
                if !from_refined {
                    self.refined_exact_cache = None;
                }
                return (p, tp, out, from_refined);
            }
            self.refined_exact_cache = None;
        }
        let constraints = self.active_constraints();
        let target_cache: &mut IncrementalDecodeCache = match full_cache.as_deref_mut() {
            Some(ext) => ext,
            None => &mut self.decode_cache,
        };
        let (p, tp, out) = run_lattice_decode_paged(
            engine, &self.config, &self.committed_history,
            segments, live_entities, cancel_token, false, self.suppress_drafts_for_audit,
            &constraints, Some(target_cache), page_index,
        );
        (p, tp, out, false)
    }

    fn decode_segments_with_mode(
        &mut self, engine: &Engine, segments: &[LatticeSegment],
        live_entities: Option<&HashMap<String, f64>>, cancel_token: Option<NeuralCancelToken<'_>>,
        fast_preedit: bool, mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> DecodeOutput {
        if !fast_preedit && self.refined_exact_cache.is_some() && !cancel_token.is_some_and(|c| c.is_cancelled()) {
            if let Some((decoded, from_refined)) = self.lookup_exact_cached_decode(engine, segments, live_entities, full_cache.as_deref()) {
                if !from_refined {
                    self.refined_exact_cache = None;
                }
                return decoded;
            }
            self.refined_exact_cache = None;
        }
        let constraints = self.active_constraints();
        let target_cache: &mut IncrementalDecodeCache = if fast_preedit {
            &mut self.fast_cache
        } else if let Some(ext) = full_cache.as_deref_mut() {
            ext
        } else {
            &mut self.decode_cache
        };
        let out = run_lattice_decode(
            engine, &self.config, &self.committed_history,
            segments, live_entities, cancel_token, fast_preedit, self.suppress_drafts_for_audit,
            &constraints, Some(target_cache),
        );
        self.reconcile_surviving_patches(&out);
        out
    }

    fn lookup_exact_cached_decode(
        &self, engine: &Engine, segments: &[LatticeSegment], live_entities: Option<&HashMap<String, f64>>,
        full_cache: Option<&IncrementalDecodeCache>,
    ) -> Option<(DecodeOutput, bool)> {
        let constraints = self.active_constraints();
        let (dict, compound2_override) = engine.dict_and_compound2_for_scheme(self.config.input_scheme);
        let (_, pack_revision) = engine.packs.resolve_overlay(&self.config.enabled_packs, dict);
        let extras = ExtraScoringContext {
            live_entities, cancel_token: None, fast_preedit: false,
            fast_phrases: Some(engine.fast_phrases_for_scheme(dict.scheme())),
            compound2_override, suppress_drafts: self.suppress_drafts_for_audit,
            amend_constraints: &constraints,
        };
        if let Some(hit) = self.refined_exact_cache.as_ref().and_then(|c| {
            c.lookup_exact_full(
                segments, &self.committed_history, &self.config,
                &engine.store, pack_revision, engine.engine_revision(), &extras,
            )
        }) {
            return Some((hit, true));
        }
        let active_full = full_cache.unwrap_or(&self.decode_cache);
        active_full
            .lookup_exact_full(
                segments, &self.committed_history, &self.config,
                &engine.store, pack_revision, engine.engine_revision(), &extras,
            )
            .map(|hit| (hit, false))
    }

    fn lookup_exact_cached_decode_paged(
        &self, engine: &Engine, segments: &[LatticeSegment], live_entities: Option<&HashMap<String, f64>>,
        page_index: usize, full_cache: Option<&IncrementalDecodeCache>,
    ) -> Option<(usize, usize, DecodeOutput, bool)> {
        let constraints = self.active_constraints();
        let (dict, compound2_override) = engine.dict_and_compound2_for_scheme(self.config.input_scheme);
        let (_, pack_revision) = engine.packs.resolve_overlay(&self.config.enabled_packs, dict);
        let extras = ExtraScoringContext {
            live_entities, cancel_token: None, fast_preedit: false,
            fast_phrases: Some(engine.fast_phrases_for_scheme(dict.scheme())),
            compound2_override, suppress_drafts: self.suppress_drafts_for_audit,
            amend_constraints: &constraints,
        };
        if let Some((p, tp, hit)) = self.refined_exact_cache.as_ref().and_then(|c| {
            c.lookup_exact_full_paged(
                segments, &self.committed_history, &self.config,
                &engine.store, pack_revision, engine.engine_revision(), &extras, page_index,
            )
        }) {
            return Some((p, tp, hit, true));
        }
        let active_full = full_cache.unwrap_or(&self.decode_cache);
        active_full
            .lookup_exact_full_paged(
                segments, &self.committed_history, &self.config,
                &engine.store, pack_revision, engine.engine_revision(), &extras, page_index,
            )
            .map(|(p, tp, hit)| (p, tp, hit, false))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_recompute(
        &mut self, engine: &Engine, live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>, defer_neural_on_preedit: bool, note: impl Into<String>,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        self.last_event_note = note.into();
        self.recompute_and_snapshot_with_options(engine, live_entities, cancel_token, defer_neural_on_preedit, full_cache)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_recompute_str(
        &mut self, engine: &Engine, live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>, defer_neural_on_preedit: bool, note: &str,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        self.last_event_note.clear();
        self.last_event_note.push_str(note);
        self.recompute_and_snapshot_with_options(engine, live_entities, cancel_token, defer_neural_on_preedit, full_cache)
    }

    #[allow(clippy::too_many_arguments)]
    fn push_and_recompute(
        &mut self, atom: InputAtom, engine: &Engine, live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>, defer_neural_on_preedit: bool, note: impl Into<String>,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let _ = self.settle_unpolled_aux2_hold_to_safe_default();
        self.atoms.push(atom);
        self.finish_recompute(engine, live_entities, cancel_token, defer_neural_on_preedit, note, full_cache)
    }

    #[allow(clippy::too_many_arguments)]
    fn push_and_recompute_str(
        &mut self, atom: InputAtom, engine: &Engine, live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>, defer_neural_on_preedit: bool, note: &str,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let _ = self.settle_unpolled_aux2_hold_to_safe_default();
        self.atoms.push(atom);
        self.finish_recompute_str(engine, live_entities, cancel_token, defer_neural_on_preedit, note, full_cache)
    }

    fn recompute_and_snapshot(&mut self, engine: &Engine) -> SessionSnapshot {
        self.recompute_and_snapshot_with_options(engine, None, None, false, None)
    }

    fn recompute_and_snapshot_with_options(
        &mut self, engine: &Engine, live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>, defer_neural_on_preedit: bool,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let t0 = StepTimer::start();
        let parsed = parse_atoms(&self.atoms);
        let eff_scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        let should_defer = defer_neural_on_preedit && engine.has_neural() && self.last_committed.is_none()
            && !self.atoms.is_empty() && is_composing_mode(parsed.structural_mode);
        let effective_cancel = if should_defer { Some(skip_neural_token()) } else { cancel_token };
        let ov_rev = engine.store.override_revision();
        if !should_defer && self.page_index == 0 {
            let (page_index, total_pages, decoded, from_refined_cache) = self.decode_segments_paged(
                engine, &parsed.segments, live_entities, effective_cancel, 0, full_cache.as_deref_mut(),
            );
            let elapsed_us = t0.elapsed_us();
            self.last_decode_us = elapsed_us;
            let committed = self.last_committed.clone();
            let mode = resolve_effective_mode(&parsed, &decoded);
            let full_cands_ref: &[CandidateView] = if decoded.active_key_count == 0 {
                decoded.candidates.as_slice()
            } else if from_refined_cache {
                self.refined_exact_cache
                    .as_ref()
                    .and_then(|c| c.last_output_ref())
                    .map_or(decoded.candidates.as_slice(), |o| o.candidates.as_slice())
            } else {
                full_cache
                    .as_deref()
                    .unwrap_or(&self.decode_cache)
                    .last_output_ref()
                    .map_or(decoded.candidates.as_slice(), |o| o.candidates.as_slice())
            };
            let suspect_mask = self.compute_normal_suspect_mask(mode, full_cands_ref, decoded.active_key_count, eff_scheme);
            let top1_intervals = if self.pinned_patches.is_empty() {
                Vec::new()
            } else {
                decoded
                    .candidates
                    .first()
                    .map(|c| compute_span_key_intervals(&c.spans))
                    .unwrap_or_default()
            };
            let full_displayed = full_cands_ref.to_vec();
            self.set_displayed_candidates(full_displayed, ov_rev);
            return self.build_snapshot_from_page(
                parsed, decoded, page_index, total_pages, elapsed_us, committed, false,
                &suspect_mask, &top1_intervals,
            );
        }
        let decoded = self.decode_segments_with_mode(
            engine, &parsed.segments, live_entities, effective_cancel, should_defer, full_cache,
        );
        let elapsed_us = t0.elapsed_us();
        self.last_decode_us = elapsed_us;
        let policy = if should_defer { Stage1CachePolicy::StoreDeferred } else { Stage1CachePolicy::Clear };
        let committed = self.last_committed.clone();
        self.build_paged_snapshot(
            parsed, decoded, elapsed_us, committed, policy, should_defer, eff_scheme, ov_rev,
        )
    }

    fn step_page(
        &mut self, engine: &Engine, delta: isize, live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>, defer_neural_on_preedit: bool,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let _ = self.settle_unpolled_aux2_hold_to_safe_default();
        let label = if delta > 0 { "PageNext" } else { "PagePrev" };
        if self.atoms.is_empty() {
            self.page_index = 0;
            return self.finish_recompute(engine, live_entities, cancel_token, false, format!("{label}: buffer idle"), full_cache);
        }
        self.page_index = if delta > 0 { self.page_index.saturating_add(delta as usize) } else { self.page_index.saturating_sub((-delta) as usize) };
        self.last_event_note = if delta > 0 { "PageNext: advanced candidate page" } else { "PagePrev: moved to previous candidate page" }.to_string();
        let parsed = parse_atoms(&self.atoms);
        let eff_scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        let ov_rev = engine.store.override_revision();
        if let Some((decoded, from_refined)) = self.lookup_exact_cached_decode(engine, &parsed.segments, live_entities, full_cache.as_deref()) {
            if !from_refined {
                self.refined_exact_cache = None;
            }
            let committed = self.last_committed.clone();
            return self.build_paged_snapshot(
                parsed, decoded, 0, committed, Stage1CachePolicy::Clear, false, eff_scheme, ov_rev,
            );
        }
        self.recompute_and_snapshot_with_options(engine, live_entities, cancel_token, defer_neural_on_preedit, full_cache)
    }

    fn handle_backspace(
        &mut self, engine: &Engine, live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>, defer_neural_on_preedit: bool,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        self.page_index = 0;
        if let Some(undo) = self.last_closed_by_aux2.take() {
            self.pending_aux2_resolve = None;
            self.pending_unpolled_aux2_hold = None;
            let parsed = parse_atoms(&self.atoms);
            match undo {
                ClosedAux2Undo::Global {
                    prev_pinned_patches,
                    prev_aux1,
                    prev_aux1_output,
                    prev_aux1_refined,
                    prev_plan_a,
                    prev_base_decode,
                    prev_base_used_two_code,
                } => {
                    self.pinned_patches = prev_pinned_patches;
                    let needs_refine = defer_neural_on_preedit
                        && engine.has_neural()
                        && !prev_aux1_refined
                        && prev_aux1_output.shortlist.len() > 1;
                    self.amend_state = AmendState::CapsuleAux1 {
                        aux1: prev_aux1,
                        plan_a: prev_plan_a,
                        search_out: prev_aux1_output,
                        unpolled_stage1_shortlist: None,
                        refined: prev_aux1_refined,
                        base_decode: prev_base_decode,
                        base_used_two_code: prev_base_used_two_code,
                    };
                    self.last_event_note = "Backspace: reverted aux2 back to 1-code amend capsule".to_string();
                    return self.finalize_amend_snapshot(&parsed, 0, None, needs_refine, engine);
                }
                ClosedAux2Undo::Locked {
                    prev_pinned_patches,
                    focus_span_index,
                    prev_locked_aux,
                    prev_plan_a,
                    prev_base_decode,
                    prev_base_used_two_code,
                } => {
                    self.pinned_patches = prev_pinned_patches;
                    let dict = engine.dict_for_scheme(self.config.input_scheme);
                    let scheme = dict.scheme();
                    let (pack_overlay, _) = engine.packs.resolve_overlay(&self.config.enabled_packs, dict);
                    let model_hist = model_history_cow(&self.committed_history, &self.config);
                    let char_cands = prev_base_decode
                        .candidates
                        .first()
                        .map(|top1| {
                            build_focused_span_candidates(
                                top1,
                                focus_span_index,
                                &prev_locked_aux,
                                true,
                                &prev_plan_a,
                                &self.config,
                                scheme,
                                dict,
                                &engine.lm,
                                &engine.store,
                                &model_hist,
                                &pack_overlay,
                            )
                        })
                        .unwrap_or_default();
                    self.amend_state = AmendState::LockedFocus {
                        focus_span_index,
                        locked_aux: prev_locked_aux,
                        plan_a: prev_plan_a,
                        char_cands,
                        base_decode: prev_base_decode,
                        base_used_two_code: prev_base_used_two_code,
                    };
                    self.last_event_note = "Backspace: reverted final aux key in locked focus".to_string();
                    return self.finalize_amend_snapshot(&parsed, 0, None, false, engine);
                }
            }
        }
        if self.atoms.pop().is_some() {
            let _ = self.settle_unpolled_aux2_hold_to_safe_default();
            if self.atoms.is_empty() {
                self.clear_amend_state_and_patches();
                self.clear_pending_amends_and_bump_comp();
            } else if !self.pinned_patches.is_empty() || self.pending_aux2_resolve.is_some() {
                let new_total_keys: usize = self.atoms.iter().map(|&a| atom_key_count(a)).sum();
                self.pinned_patches.retain(|p| p.raw_key_range.end <= new_total_keys);
                for p in &mut self.pinned_patches {
                    if p.cascade_merge.as_ref().is_some_and(|cm| cm.merged_raw_range.end > new_total_keys) {
                        p.cascade_merge = None;
                    }
                }
                if self.pending_aux2_resolve.as_ref().is_some_and(|p| p.base_decode.active_key_count > new_total_keys) {
                    self.pending_aux2_resolve = None;
                }
            }
            self.last_event_note.clear();
            self.last_event_note.push_str("Backspace: reverted last input event");
        } else if let Some(popped) = self.committed_history.pop() {
            self.fast_cache.trim_idle(false);
            if let Some(ext) = full_cache.as_deref_mut() {
                ext.trim_idle(false);
            }
            self.decode_cache.trim_idle(false);
            self.refined_exact_cache = None;
            self.punct.sync_from_history(&self.committed_history);
            let cur_len = self.committed_history.len();
            let mut reverted_now = false;
            let left_cjk = self.trailing_simp_cjk();
            if let Some(ref mut last_commit) = self.last_commit {
                if cur_len < last_commit.history_len_before {
                    self.last_commit = None;
                    self.pending_retype = None;
                } else {
                    let exact_idx = last_commit.spans.iter().position(|s| cur_len == s.hist_byte_start || cur_len == s.pre_pangu_start);
                    let target_idx = exact_idx.or_else(|| {
                        last_commit.spans.iter().rposition(|s| cur_len >= s.pre_pangu_start && cur_len < s.hist_byte_end)
                    });
                    if !self.readonly_store {
                        if let Some(idx) = target_idx.filter(|&i| i < last_commit.reverted_from_idx) {
                            // B3: Assemble `to_revert` in the EXACT ascending forward-execution
                            // boundary order `(b, PerSpan(b-1))` then `(b, ScopedSlot(b, slot))`
                            // so `apply_revert_commit` (iterating `.rev()`) ALWAYS unwinds
                            // dependent multi-slot updates in exact reverse execution order.
                            let prev_reverted_from = last_commit.reverted_from_idx;
                            let mut to_revert = CommitUndoOps::default();
                            let mut kept = Vec::with_capacity(last_commit.scoped_slice_undo.len());
                            let mut matching_scoped: Vec<(usize, CommitUndoOps)> = Vec::new();
                            for (span_hi, ops) in last_commit.scoped_slice_undo.drain(..) {
                                if span_hi > idx {
                                    matching_scoped.push((span_hi, ops));
                                } else {
                                    kept.push((span_hi, ops));
                                }
                            }
                            last_commit.scoped_slice_undo = kept;
                            let mut scoped_iter = matching_scoped.into_iter().peekable();
                            for s_idx in idx..prev_reverted_from {
                                let boundary = s_idx + 1;
                                while scoped_iter.peek().is_some_and(|(hi, _)| *hi < boundary) {
                                    if let Some((_, mut ops)) = scoped_iter.next() {
                                        extend_undo(&mut to_revert, &mut ops);
                                    }
                                }
                                if let Some(ops) = last_commit.per_span_undo.get_mut(s_idx) {
                                    extend_undo(&mut to_revert, ops);
                                }
                                while scoped_iter.peek().is_some_and(|(hi, _)| *hi == boundary) {
                                    if let Some((_, mut ops)) = scoped_iter.next() {
                                        extend_undo(&mut to_revert, &mut ops);
                                    }
                                }
                            }
                            for (_, mut ops) in scoped_iter {
                                extend_undo(&mut to_revert, &mut ops);
                            }
                            last_commit.reverted_from_idx = idx;
                            if !to_revert.is_empty() {
                                engine.store.revert_commit_with_half_life_ticks(&to_revert, self.config.habit_half_life_ticks);
                                reverted_now = true;
                            }
                        }
                    }
                    self.pending_retype = exact_idx.and_then(|idx| {
                        let tail_slice = &last_commit.spans[idx..];
                        if tail_slice.iter().any(|s| s.kind == SpanKind::FastPhrase) {
                            return None;
                        }
                        let (mut tail_raw_keys, mut tail_text, mut tail_spans) = (String::new(), String::new(), Vec::with_capacity(tail_slice.len()));
                        for s in tail_slice {
                            tail_raw_keys.push_str(&normalize_raw_keys(&s.raw_code));
                            append_with_pangu(&mut tail_text, &s.surface, self.config.pangu_spacing);
                            tail_spans.push((s.raw_code.clone(), s.surface.clone(), s.kind));
                        }
                        let keep_start = idx.saturating_sub(5);
                        let kept_prefix_spans: Vec<(String, String, SpanKind)> = last_commit.spans[keep_start..idx]
                            .iter()
                            .map(|s| (s.raw_code.clone(), s.surface.clone(), s.kind))
                            .collect();
                        (!tail_raw_keys.is_empty()).then_some(PendingRetype {
                            tail_raw_keys,
                            tail_text,
                            tail_spans,
                            kept_prefix_spans,
                            left_cjk,
                        })
                    });
                }
            } else {
                self.pending_retype = None;
            }
            self.last_event_note = if reverted_now {
                format!("Backspace: deleted committed char '{popped}' & reverted commit habits")
            } else {
                format!("Backspace: deleted committed char '{popped}'")
            };
        } else {
            self.last_event_note = "Backspace: buffer already idle".to_string();
        }
        self.recompute_and_snapshot_with_options(engine, live_entities, cancel_token, defer_neural_on_preedit, full_cache)
    }

    fn commit_untracked_literal(&mut self, text: &str, sync_punct: bool) -> String {
        let chunk = self.append_to_history(text);
        if sync_punct { self.punct.sync_from_history(&self.committed_history); }
        self.last_committed = Some(chunk.clone());
        self.last_commit = None;
        self.pending_retype = None;
        chunk
    }

    fn handle_space(
        &mut self, engine: &Engine, live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        self.page_index = 0;
        if self.atoms.is_empty() {
            self.committed_history.push(' ');
            self.fast_cache.trim_idle(false);
            if let Some(ext) = full_cache.as_deref_mut() {
                ext.trim_idle(false);
            }
            self.decode_cache.trim_idle(false);
            self.refined_exact_cache = None;
            self.last_committed = Some(" ".to_string());
            self.last_commit = None;
            self.pending_retype = None;
            self.clear_stage1_display_cache();
            return self.finish_recompute_str(engine, live_entities, None, false, "Space (Idle): committed literal space", full_cache);
        }

        let parsed = parse_atoms(&self.atoms);
        if matches!(parsed.segments.as_slice(), [LatticeSegment::Symbol { trigger }] if trigger == ";") {
            let custom = engine.store.list_custom_phrases();
            let syms = engine.companion.lookup_symbols(";", &custom, 9);
            self.clear_preedit_buffers_with_cache(full_cache.as_deref_mut());
            self.clear_amend_state_and_patches();
            self.clear_pending_amends_and_bump_comp();
            let raw_out = syms.first().map_or_else(|| self.map_semicolon_punct(), |s| s.surface.clone());
            let out = if self.config.enable_post_filters && self.config.traditional_output {
                crate::filter::simplified_to_traditional(&raw_out)
            } else {
                raw_out
            };
            let chunk = self.commit_untracked_literal(&out, true);
            return self.finish_recompute(engine, live_entities, None, false, format!("Space: committed symbol \"{chunk}\""), full_cache);
        }

        let decoded = self.resolve_pending_aux2_and_decode_for_commit(engine, &parsed.segments, live_entities, full_cache.as_deref_mut());
        self.clear_preedit_buffers_with_cache(full_cache.as_deref_mut());

        if !decoded.candidates.is_empty() {
            let chunk = self.record_and_commit_candidate(
                engine, &decoded.candidates, 0, &decoded.telemetry.fallback_genuine_scores, false,
            );
            if chunk.is_empty() {
                self.last_committed = None;
                self.last_event_note = "Space: cancelled empty span".to_string();
            } else {
                self.last_committed = Some(chunk.clone());
                self.last_event_note = format!("Space: committed #1 candidate \"{chunk}\"");
            }
        } else if parsed.literal_ascii.is_empty() {
            self.pending_retype = None;
            self.clear_amend_state_and_patches();
            self.clear_pending_amends_and_bump_comp();
            self.last_committed = None;
            self.last_event_note = "Space: cancelled empty capsule".to_string();
        } else {
            self.clear_amend_state_and_patches();
            self.clear_pending_amends_and_bump_comp();
            let chunk = self.commit_untracked_literal(&parsed.literal_ascii, false);
            self.last_event_note = format!("Space: committed \"{chunk}\"");
        }
        self.recompute_and_snapshot_with_options(engine, live_entities, None, false, full_cache)
    }

    fn handle_enter(
        &mut self, engine: &Engine, live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        self.page_index = 0;
        self.pending_retype = None;
        self.clear_pending_amends_and_bump_comp();
        self.clear_stage1_display_cache();
        if self.atoms.is_empty() {
            return self.finish_recompute(engine, live_entities, None, false, "Enter (Idle): no raw preedit to commit", full_cache);
        }
        let raw_text = parse_atoms(&self.atoms).literal_ascii;
        self.clear_preedit_buffers_with_cache(full_cache.as_deref_mut());
        self.last_commit = None;
        if !raw_text.is_empty() {
            let chunk = self.commit_untracked_literal(&raw_text, false);
            self.last_event_note = format!("Enter: committed raw ASCII \"{chunk}\"");
        } else {
            self.last_event_note = "Enter: cleared empty control marker".to_string();
        }
        self.recompute_and_snapshot_with_options(engine, live_entities, None, false, full_cache)
    }

    fn handle_select_candidate(
        &mut self, engine: &Engine, index: usize, live_entities: Option<&HashMap<String, f64>>, client_saw_stage1_only: bool,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        if index == 0 || self.atoms.is_empty() {
            return self.finish_recompute(engine, live_entities, None, false, format!("SelectCandidate({index}): ignored"), full_cache);
        }

        let ps = self.config.page_size.max(1);
        // For page-0 #1 (Android tap-#1 / desktop click-#1 / digit `1`), commit authoritative
        // Stage-2 top-1 just like `Space` instead of pinning to the narrow-beam `fast_preedit`
        // Stage-1 preview (which both degrades accuracy and records a spurious habit override
        // whenever Stage-1 differs from Stage-2). Preserve WYSIWYG Stage-1 pinning for explicit
        // non-top-1 selections (`page_index > 0 || index > 1`).
        let is_unacked_stage1_top1 = client_saw_stage1_only && self.page_index == 0 && index == 1;
        let pin_wysiwyg = client_saw_stage1_only
            && (self.page_index > 0 || index > 1)
            && !self.last_stage1_candidates.is_empty();
        // Out-of-band Pin/Hide override change after the UI rendered its current candidate list
        // (covers acknowledged Stage-2, synchronous 3g/5g, and explicit `snapshot()` refreshes):
        // anchor numbered selection to the actually displayed list (revalidated against active Hide
        // rules) so a newly pinned or displaced slot never commits the wrong candidate before the UI
        // refreshes. Never activate stale-display anchoring for unacknowledged Stage-1 page-0 #1 so
        // unrelated overrides cannot break Stage-2 commit parity with `Space`.
        let (displayed_ov_rev, displayed_ctx_stale, displayed_has_cands) = {
            let ds = self.displayed_state.lock().unwrap_or_else(|p| p.into_inner());
            (ds.override_rev, ds.context_stale, !ds.candidates.is_empty())
        };
        let override_stale = !is_unacked_stage1_top1
            && (displayed_ov_rev != engine.store.override_revision() || displayed_ctx_stale)
            && displayed_has_cands;
        let pinned_s1 = if pin_wysiwyg {
            let total = self.last_stage1_candidates.len();
            let cand = checked_page_slot(self.page_index, ps, index, total)
                .and_then(|gi| self.last_stage1_candidates.get(gi))
                .cloned();
            Some((total, cand, true))
        } else if override_stale {
            let ds = self.displayed_state.lock().unwrap_or_else(|p| p.into_inner());
            let total = ds.candidates.len();
            let cand = checked_page_slot(self.page_index, ps, index, total)
                .and_then(|gi| ds.candidates.get(gi))
                .cloned();
            Some((total, cand, false))
        } else {
            None
        };

        // R2-P0-2 & R2-P1-1: When selecting a displayed Stage-1 WYSIWYG candidate (`page > 0 || index > 1`)
        // before refinement is acknowledged, restore the displayed Stage-1 patch set (even if the
        // background worker already mutated `pinned_patches` and cleared `pending_aux2_resolve`)
        // and discard any unpolled aux2 resolution or deferred hold transition.
        let parsed = parse_atoms(&self.atoms);
        let pinned_s1_matched = pinned_s1
            .as_ref()
            .is_some_and(|(_, opt, from_stage1)| *from_stage1 && opt.is_some());
        let aux2_cascade_meta = if pinned_s1_matched {
            self.pending_aux2_resolve = None;
            self.pending_unpolled_aux2_hold = None;
            if let Some(s1_patches) = self.last_stage1_pinned_patches.take() {
                self.pinned_patches = s1_patches;
                self.refined_exact_cache = None;
            }
            None
        } else if self.pending_unpolled_aux2_hold.is_some() {
            self.settle_unpolled_aux2_hold_to_safe_default()
        } else if self.pending_aux2_resolve.is_some() {
            match self.resolve_pending_aux2_inner(engine, None, full_cache.as_deref_mut(), false) {
                Aux2ResolveStatus::Applied(meta) => meta,
                Aux2ResolveStatus::Cancelled | Aux2ResolveStatus::DeferredHold(_) => None,
            }
        } else {
            None
        };
        let decoded = if !pin_wysiwyg && !override_stale && self.page_index == 0 && index == 1 {
            self.decode_segments_for_commit(engine, &parsed.segments, live_entities, full_cache.as_deref_mut())
        } else {
            self.decode_segments(engine, &parsed.segments, live_entities, None, full_cache.as_deref_mut())
        };
        self.apply_aux2_cascade_after_decode(aux2_cascade_meta, &decoded);
        self.clear_stage1_display_cache();

        let fb_genuine = &decoded.telemetry.fallback_genuine_scores;
        let scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        let full_dual_code = match parsed.segments.as_slice() {
            [LatticeSegment::Dual { keys }] if keys.len() == decoded.active_key_count => Some(keys.as_str()),
            _ => None,
        };
        let commit_res: Result<(String, usize), usize> = if let Some((s1_total, s1_opt, _)) = pinned_s1 {
            if let Some(s1_cand) = s1_opt {
                if crate::decoder::is_candidate_view_hidden_for_store(
                    &engine.store,
                    scheme,
                    full_dual_code,
                    decoded.active_key_count,
                    self.config.pangu_spacing,
                    &s1_cand,
                ) {
                    return self.finish_recompute(
                        engine,
                        live_entities,
                        None,
                        false,
                        format!("SelectCandidate({index}): hidden candidate blocked"),
                        full_cache,
                    );
                }
                // Strictly require matching BOTH text AND `consumed_keys` so a partial candidate
                // (e.g. 2-key `寫`) can never match a full-buffer Pin (`寫`, 4 keys) and discard
                // uncommitted suffix keys!
                let matched_s2 = decoded
                    .candidates
                    .iter()
                    .position(|c| c.text == s1_cand.text && c.consumed_keys == s1_cand.consumed_keys);
                let top_matches = |txt: &str| decoded.candidates.first().is_none_or(|top| top.text == txt);
                if let Some(s2_idx) = matched_s2 {
                    let ck = decoded.candidates[s2_idx].consumed_keys;
                    let is_partial = ck > 0 && ck < decoded.active_key_count;
                    let chunk = if top_matches(&decoded.candidates[s2_idx].text) {
                        self.record_and_commit_candidate(engine, std::slice::from_ref(&decoded.candidates[s2_idx]), 0, fb_genuine, is_partial)
                    } else {
                        self.record_and_commit_candidate(engine, &decoded.candidates, s2_idx, fb_genuine, is_partial)
                    };
                    Ok((chunk, ck))
                } else {
                    let ck = s1_cand.consumed_keys;
                    let is_partial = ck > 0 && ck < decoded.active_key_count;
                    let chunk = if top_matches(&s1_cand.text) {
                        self.record_and_commit_candidate(engine, std::slice::from_ref(&s1_cand), 0, fb_genuine, is_partial)
                    } else {
                        self.record_and_commit_candidate(engine, &[decoded.candidates[0].clone(), s1_cand.clone()], 1, fb_genuine, is_partial)
                    };
                    Ok((chunk, ck))
                }
            } else {
                Err(s1_total)
            }
        } else {
            let total = decoded.candidates.len();
            if let Some(global_idx) = checked_page_slot(self.page_index, ps, index, total) {
                let ck = decoded.candidates[global_idx].consumed_keys;
                let is_partial = ck > 0 && ck < decoded.active_key_count;
                Ok((self.record_and_commit_candidate(engine, &decoded.candidates, global_idx, fb_genuine, is_partial), ck))
            } else {
                Err(total)
            }
        };

        match commit_res {
            Ok((chunk, consumed_keys)) => {
                let is_partial = consumed_keys > 0 && consumed_keys < decoded.active_key_count;
                if is_partial { drop_leading_key_atoms(&mut self.atoms, consumed_keys); } else { self.atoms.clear(); }
                self.fast_cache.trim_idle(false);
                if let Some(ext) = full_cache.as_deref_mut() {
                    ext.trim_idle(false);
                }
                self.decode_cache.trim_idle(false);
                self.refined_exact_cache = None;
                self.page_index = 0;
                self.last_committed = Some(chunk.clone());
                self.last_event_note = if is_partial {
                    format!("Selected partial candidate #{index} (consumed {consumed_keys} keys): committed \"{chunk}\"")
                } else {
                    format!("Selected candidate #{index}: committed \"{chunk}\"")
                };
            }
            Err(have) => self.last_event_note = format!("Candidate #{index} out of range (have {have})"),
        }
        self.recompute_and_snapshot_with_options(engine, live_entities, None, false, full_cache)
    }

    fn flush_and_append_literal(
        &mut self, engine: &Engine, live_entities: Option<&HashMap<String, f64>>, literal: &str,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> String {
        let mut combined = if !self.atoms.is_empty() {
            let rem_parsed = parse_atoms(&self.atoms);
            let rem_decoded = self.resolve_pending_aux2_and_decode_for_commit(engine, &rem_parsed.segments, live_entities, full_cache.as_deref_mut());
            self.flush_preedit_for_punct(engine, &rem_decoded, &rem_parsed, full_cache)
        } else {
            self.last_commit = None;
            String::new()
        };
        self.pending_retype = None;
        combined.push_str(&self.append_to_history(literal));
        self.last_committed = Some(combined.clone());
        combined
    }

    fn decode_current_and_commit_punct(
        &mut self, engine: &Engine, ch: char, live_entities: Option<&HashMap<String, f64>>,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let parsed = parse_atoms(&self.atoms);
        self.commit_parsed_and_punct(engine, parsed, ch, live_entities, full_cache)
    }

    fn commit_parsed_and_punct(
        &mut self, engine: &Engine, parsed: ParsedBuffer, ch: char, live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let decoded = self.resolve_pending_aux2_and_decode_for_commit(engine, &parsed.segments, live_entities, full_cache.as_deref_mut());
        self.commit_current_and_punct(engine, &decoded, &parsed, ch, live_entities, full_cache)
    }

    #[inline]
    fn displayed_tail_state(&self, client_saw_stage1_only: bool) -> (Option<(SpanKind, usize)>, usize) {
        if client_saw_stage1_only && !self.last_stage1_candidates.is_empty() {
            (self.cached_stage1_top_last_span, self.cached_stage1_cand_count)
        } else {
            (self.cached_top_last_span, self.cached_cand_count)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_printable_char(
        &mut self, engine: &Engine, ch: char, live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>, defer_neural_on_preedit: bool, client_saw_stage1_only: bool,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        if !ch.is_ascii_digit() { self.page_index = 0; }
        let cur_mode = if self.atoms.is_empty() { InputMode::Idle } else { self.cached_mode };

        // Fast path for lowercase DualTrack / Idle typing: skips redundant pre-push `parse_atoms`
        // and reuses `last_event_note` buffer without `format!` allocation.
        if ch.is_ascii_lowercase() && matches!(cur_mode, InputMode::Idle | InputMode::DualTrack) {
            let atom = if matches!(self.atoms.last(), Some(InputAtom::CapStart(_) | InputAtom::CapAppend(_))) {
                InputAtom::CapAppend(ch)
            } else {
                InputAtom::DualChar(ch)
            };
            let note = DUAL_APPEND_NOTES[(ch as u8 - b'a') as usize];
            return self.push_and_recompute_str(
                atom, engine, live_entities, cancel_token, defer_neural_on_preedit, note, full_cache,
            );
        }

        if cur_mode == InputMode::VerbatimSpan {
            self.page_index = 0;
            if ch != '\'' {
                return self.push_and_recompute(InputAtom::VerbatimChar(ch), engine, live_entities, cancel_token, defer_neural_on_preedit, format!("VerbatimSpan: appended literal '{ch}'"), full_cache);
            }
            if matches!(self.atoms.last(), Some(InputAtom::OpenVerbatimQuote)) {
                self.atoms.pop();
                let note = if self.config.smart_punctuation {
                    let sq = self.punct.next_paired_single_quote().to_string();
                    let combined = self.flush_and_append_literal(engine, live_entities, &sq, full_cache.as_deref_mut());
                    format!("Empty '' shortcut: committed paired quote \"{combined}\"")
                } else {
                    "Cancelled empty '' verbatim capsule".to_string()
                };
                return self.finish_recompute(engine, live_entities, cancel_token, defer_neural_on_preedit, note, full_cache);
            }
            return self.push_and_recompute(InputAtom::CloseVerbatimQuote, engine, live_entities, cancel_token, defer_neural_on_preedit, "Closed '...' verbatim English capsule -> DualTrack", full_cache);
        }

        let parsed = parse_atoms(&self.atoms);

        if cur_mode == InputMode::ReverseLookup {
            let py_empty = match parsed.segments.last() {
                Some(LatticeSegment::Pinyin { raw, .. }) => raw.is_empty(),
                _ => true,
            };
            if ch == '`' && py_empty {
                self.atoms.pop();
                self.flush_and_append_literal(engine, live_entities, "`", full_cache.as_deref_mut());
                return self.finish_recompute(engine, live_entities, cancel_token, false, "Double backtick ``: committed literal '`'", full_cache);
            }
            if ch == '\'' {
                let note = if py_empty {
                    self.atoms.pop();
                    "Cancelled empty ` reverse lookup"
                } else if !matches!(self.atoms.last(), Some(InputAtom::PinyinChar('\''))) {
                    self.atoms.push(InputAtom::PinyinChar('\''));
                    "ReverseLookup: appended syllable separator '\''"
                } else {
                    "ReverseLookup: ignored duplicate syllable separator"
                };
                return self.finish_recompute(engine, live_entities, cancel_token, false, note, full_cache);
            }
            if ch.is_ascii_lowercase() {
                return self.push_and_recompute(InputAtom::PinyinChar(ch), engine, live_entities, cancel_token, false, format!("ReverseLookup: appended '{ch}'"), full_cache);
            }
            if ch.is_ascii_digit() {
                let d = (ch as u8 - b'0') as usize;
                if !py_empty && (1..=9).contains(&d) {
                    return self.handle_select_candidate(engine, d, live_entities, client_saw_stage1_only, full_cache);
                }
            }
            if py_empty { self.atoms.pop(); }
            return self.decode_current_and_commit_punct(engine, ch, live_entities, full_cache);
        }

        if cur_mode == InputMode::QuickSymbol {
            let trigger = match parsed.segments.last() { Some(LatticeSegment::Symbol { trigger }) => trigger.as_str(), _ => "" };
            if trigger.starts_with(';') {
                if trigger == ";" && (ch.is_ascii_lowercase() || ch == ';') {
                    self.atoms.push(InputAtom::QuickSymChar(ch));
                    let new_trigger = format!(";{ch}");
                    let custom = engine.store.list_custom_phrases();
                    let syms = engine.companion.lookup_symbols(&new_trigger, &custom, 9);
                    let note = if self.config.quick_symbol_auto_commit && syms.first().is_some_and(|s| s.trigger == new_trigger) {
                        self.clear_preedit_buffers_with_cache(full_cache.as_deref_mut());
                        self.clear_pending_amends_and_bump_comp();
                        let sym_out = if self.config.enable_post_filters && self.config.traditional_output {
                            crate::filter::simplified_to_traditional(&syms[0].surface)
                        } else {
                            syms[0].surface.clone()
                        };
                        let chunk = self.commit_untracked_literal(&sym_out, true);
                        format!("QuickSymbol \"{new_trigger}\": auto-committed \"{chunk}\"")
                    } else {
                        format!("QuickSymbol: trigger \"{new_trigger}\"")
                    };
                    return self.finish_recompute(engine, live_entities, cancel_token, false, note, full_cache);
                }
                if trigger.len() >= 2 && ch.is_ascii_digit() {
                    let d = (ch as u8 - b'0') as usize;
                    if (1..=9).contains(&d) && d <= self.cached_cand_count {
                        return self.handle_select_candidate(engine, d, live_entities, client_saw_stage1_only, full_cache);
                    }
                }
                let mut combined = if trigger == ";" {
                    self.clear_preedit_buffers_with_cache(full_cache.as_deref_mut());
                    self.clear_pending_amends_and_bump_comp();
                    let semi_out = self.map_semicolon_punct();
                    self.commit_untracked_literal(&semi_out, true)
                } else {
                    let decoded = self.decode_segments_for_commit(engine, &parsed.segments, live_entities, full_cache.as_deref_mut());
                    self.flush_preedit_for_punct(engine, &decoded, &parsed, full_cache.as_deref_mut())
                };
                let mut snap = self.handle_printable_char(engine, ch, live_entities, cancel_token, false, false, full_cache);
                if let Some(c2) = &snap.committed { combined.push_str(c2); }
                self.last_committed = Some(combined.clone());
                snap.committed = Some(combined);
                snap.neural_pending = false;
                return snap;
            }

            if trigger.starts_with('/') {
                if ch.is_ascii_digit() {
                    let d = (ch as u8 - b'0') as usize;
                    let custom = engine.store.list_custom_phrases();
                    let extended = format!("{trigger}{ch}");
                    let continues = custom.iter().any(|p| p.enabled && p.code.starts_with(&extended))
                        || !engine.companion.lookup_symbols(&extended, &custom, 1).is_empty();
                    if !continues && (1..=9).contains(&d) && d <= engine.companion.lookup_symbols(trigger, &custom, 9).len() {
                        return self.handle_select_candidate(engine, d, live_entities, client_saw_stage1_only, full_cache);
                    }
                    self.page_index = 0;
                    return self.push_and_recompute(InputAtom::QuickSymChar(ch), engine, live_entities, cancel_token, false, format!("Slash symbol: appended '{ch}'"), full_cache);
                }
                if ch.is_ascii_lowercase() || matches!(ch, '_' | '-' | '.') {
                    self.page_index = 0;
                    return self.push_and_recompute(InputAtom::QuickSymChar(ch), engine, live_entities, cancel_token, false, format!("Slash symbol: appended '{ch}'"), full_cache);
                }
                return self.commit_parsed_and_punct(engine, parsed, ch, live_entities, full_cache);
            }
        }

        if ch == '`' && self.atoms.is_empty() {
            let note = if engine.dict_for_scheme(self.config.input_scheme).scheme() == InputScheme::MohuZrm {
                "Opened ` Pinyin reverse lookup (shows Mohu ZRM code + root split)"
            } else {
                "Opened ` Pinyin reverse lookup (shows Tiger code + root split)"
            };
            return self.push_and_recompute(InputAtom::OpenPinyinBacktick, engine, live_entities, cancel_token, false, note, full_cache);
        }

        if ch == '\'' {
            let close_cap = cur_mode == InputMode::CapSpan || matches!(
                parsed.segments.last(),
                Some(LatticeSegment::Cap { raw, explicit_close: false }) if !self.trailing_cap_resolved_as_known_word_plus_zh(engine, raw, true)
            );
            return if close_cap {
                self.push_and_recompute(InputAtom::CloseCapQuote, engine, live_entities, cancel_token, defer_neural_on_preedit, "Quote in CapSpan: explicitly locked EngCap token -> DualTrack", full_cache)
            } else {
                self.push_and_recompute(InputAtom::OpenVerbatimQuote, engine, live_entities, cancel_token, defer_neural_on_preedit, "Opened '...' VerbatimSpan capsule (shielded from Tiger Code)", full_cache)
            };
        }

        if self.atoms.is_empty() && ch == ';' {
            return self.push_and_recompute(InputAtom::QuickSymStart(';'), engine, live_entities, cancel_token, false, "Entered ';' QuickSymbol mode", full_cache);
        }

        if self.atoms.is_empty() && ch == '/' {
            return self.push_and_recompute(InputAtom::QuickSymStart('/'), engine, live_entities, cancel_token, false, "Entered '/' slash symbol/phrase mode", full_cache);
        }

        if cur_mode == InputMode::CapSpan {
            self.page_index = 0;
            if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.') {
                return self.push_and_recompute(InputAtom::CapAppend(ch), engine, live_entities, cancel_token, defer_neural_on_preedit, format!("CapSpan: appended '{ch}'"), full_cache);
            }
            return self.commit_parsed_and_punct(engine, parsed, ch, live_entities, full_cache);
        }

        if ch.is_ascii_uppercase() {
            let continue_cap = matches!(
                parsed.segments.last(),
                Some(LatticeSegment::Cap { raw, explicit_close: false }) if !self.trailing_cap_resolved_as_known_word_plus_zh(engine, raw, false)
            );
            return if continue_cap {
                self.push_and_recompute(InputAtom::CapAppend(ch), engine, live_entities, cancel_token, defer_neural_on_preedit, format!("CapSpan: appended '{ch}'"), full_cache)
            } else {
                self.push_and_recompute(InputAtom::CapStart(ch), engine, live_entities, cancel_token, defer_neural_on_preedit, format!("Uppercase '{ch}': entered CapSpan"), full_cache)
            };
        }

        if ch.is_ascii_digit() {
            if self.atoms.is_empty() {
                self.page_index = 0;
                self.commit_untracked_literal(&ch.to_string(), false);
                return self.finish_recompute(engine, live_entities, cancel_token, false, format!("Digit '{ch}' (Idle): committed"), full_cache);
            }
            if matches!(parsed.segments.last(), Some(LatticeSegment::Ident { .. })) {
                self.page_index = 0;
                return self.push_and_recompute(InputAtom::IdentChar(ch), engine, live_entities, cancel_token, defer_neural_on_preedit, format!("Ident token: appended digit '{ch}'"), full_cache);
            }
            let (top_last, cand_count) = self.displayed_tail_state(client_saw_stage1_only);
            let top_ends_with_en = top_last.is_some_and(|(k, _)| k == SpanKind::EngAuto);
            let d = (ch as u8 - b'0') as usize;
            if top_ends_with_en || d == 0 || d > cand_count {
                let tail_len = if top_ends_with_en { top_last.map_or(1, |(_, l)| l) } else { 0 };
                self.page_index = 0;
                return self.push_and_recompute(InputAtom::TailIdent { tail_len, ch }, engine, live_entities, cancel_token, defer_neural_on_preedit, format!("Appended digit '{ch}' to trailing identifier token"), full_cache);
            }
            return self.handle_select_candidate(engine, d, live_entities, client_saw_stage1_only, full_cache);
        }

        if matches!(ch, '.' | '-' | '_' | '/' | ':') {
            if matches!(parsed.segments.last(), Some(LatticeSegment::Ident { .. })) {
                return self.push_and_recompute(InputAtom::IdentChar(ch), engine, live_entities, cancel_token, defer_neural_on_preedit, format!("Ident token: appended '{ch}'"), full_cache);
            }
            if let (Some((SpanKind::EngAuto, tail_len)), _) = self.displayed_tail_state(client_saw_stage1_only) {
                return self.push_and_recompute(InputAtom::TailIdent { tail_len, ch }, engine, live_entities, cancel_token, defer_neural_on_preedit, format!("Extended English token with '{ch}'"), full_cache);
            }
        }

        self.commit_parsed_and_punct(engine, parsed, ch, live_entities, full_cache)
    }

    fn flush_preedit_for_punct(
        &mut self, engine: &Engine, decoded: &DecodeOutput, parsed: &ParsedBuffer,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> String {
        if self.atoms.is_empty() { return String::new(); }
        let chunk = if !decoded.candidates.is_empty() {
            self.record_and_commit_candidate(
                engine, &decoded.candidates, 0, &decoded.telemetry.fallback_genuine_scores, false,
            )
        } else if !parsed.literal_ascii.is_empty() {
            self.last_commit = None;
            self.pending_retype = None;
            self.clear_amend_state_and_patches();
            self.clear_pending_amends_and_bump_comp();
            self.append_to_history(&parsed.literal_ascii)
        } else {
            self.pending_retype = None;
            self.clear_amend_state_and_patches();
            self.clear_pending_amends_and_bump_comp();
            String::new()
        };
        self.clear_preedit_buffers_with_cache(full_cache);
        chunk
    }

    fn commit_current_and_punct(
        &mut self, engine: &Engine, decoded: &DecodeOutput, parsed: &ParsedBuffer,
        punct: char, live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        self.page_index = 0;
        let had_preedit = !self.atoms.is_empty();
        let mut combined = self.flush_preedit_for_punct(engine, decoded, parsed, full_cache.as_deref_mut());
        if !had_preedit { self.last_commit = None; }
        self.pending_retype = None;
        self.clear_stage1_display_cache();
        let mapped = self.map_smart_punct(punct);
        combined.push_str(&self.append_to_history(&mapped));
        self.fast_cache.trim_idle(false);
        if let Some(ext) = full_cache.as_deref_mut() {
            ext.trim_idle(false);
        }
        self.decode_cache.trim_idle(false);
        self.refined_exact_cache = None;
        self.last_committed = Some(combined.clone());
        self.finish_recompute(engine, live_entities, None, false, format!("Committed \"{combined}\""), full_cache)
    }

    fn map_smart_punct(&mut self, punct: char) -> String {
        if !self.config.smart_punctuation { return punct.to_string(); }
        self.punct.map_punct(punct, &self.committed_history, true).unwrap_or_else(|| punct.to_string())
    }

    fn map_semicolon_punct(&mut self) -> String {
        if !self.config.smart_punctuation { return ";".to_string(); }
        self.punct.map_punct(';', &self.committed_history, true).unwrap_or_else(|| "；".to_string())
    }

    fn record_and_commit_candidate(
        &mut self,
        engine: &Engine,
        candidates: &[CandidateView],
        cand_idx: usize,
        fallback_genuine_scores: &[(String, f64)],
        is_partial_commit: bool,
    ) -> String {
        let prev_pending = self.pending_retype.take();
        let Some(chosen) = candidates.get(cand_idx).filter(|c| !c.text.is_empty()) else {
            if !is_partial_commit {
                self.clear_amend_state_and_patches();
                self.clear_pending_amends_and_bump_comp();
            }
            return String::new();
        };
        let patches_for_this = self.take_or_rebase_pinned_patches(chosen.consumed_keys, is_partial_commit);
        let mut pending_amends = self.take_or_rebase_pending_amends(chosen.spans.len(), is_partial_commit);

        let chosen_is_fast = chosen.spans.iter().any(|sp| sp.kind == SpanKind::FastPhrase);
        let top1_is_fast = candidates
            .first()
            .is_some_and(|c| c.spans.iter().any(|sp| sp.kind == SpanKind::FastPhrase));
        let (baseline_idx, baseline_cand) = if top1_is_fast {
            match candidates
                .iter()
                .enumerate()
                .find(|(_, c)| !c.spans.iter().any(|sp| sp.kind == SpanKind::FastPhrase))
            {
                Some((idx, c)) => (idx, Some(c)),
                None => (0, None),
            }
        } else {
            (0, candidates.first())
        };
        let effective_is_override = !chosen_is_fast && baseline_cand.is_some() && cand_idx > baseline_idx;

        let top1_spans = baseline_cand.map_or(&[][..], |c| c.spans.as_slice());
        let (mut top1_intervals, mut t_off) = (Vec::with_capacity(top1_spans.len()), 0usize);
        for tsp in top1_spans {
            let t_len = tsp.raw_code.chars().count();
            top1_intervals.push((t_off, t_off + t_len, tsp));
            t_off += t_len;
        }

        let mut chosen_intervals = Vec::with_capacity(chosen.spans.len());
        let (mut c_off, mut c_norm_off, mut new_stripped_raw) = (0usize, 0usize, String::new());
        for sp in &chosen.spans {
            let (c_len, norm) = (sp.raw_code.chars().count(), normalize_raw_keys(&sp.raw_code));
            let n_len = norm.chars().count();
            new_stripped_raw.push_str(&norm);
            chosen_intervals.push((c_off, c_off + c_len, c_norm_off, c_norm_off + n_len, sp));
            c_off += c_len;
            c_norm_off += n_len;
        }

        let assemble_simplified = |spans: &[SpanDebug], fallback_text: &str| -> String {
            if spans.is_empty() {
                fallback_text.to_string()
            } else {
                let mut s = String::with_capacity(fallback_text.len());
                for sp in spans.iter().filter(|sp| !sp.surface.is_empty()) {
                    append_with_pangu(&mut s, &sp.surface, self.config.pangu_spacing);
                }
                s
            }
        };
        let chosen_simplified_text = assemble_simplified(&chosen.spans, &chosen.text);
        let baseline_simplified_text = baseline_cand
            .map(|c| assemble_simplified(&c.spans, &c.text))
            .unwrap_or_default();

        let (mut span_to_slice_idx, mut total_slices) = (Vec::with_capacity(chosen.spans.len()), 0usize);
        for sp in &chosen.spans {
            span_to_slice_idx.push((!sp.surface.is_empty()).then(|| { let idx = total_slices; total_slices += 1; idx }));
        }

        let initial_prev_cjk = self.trailing_simp_cjk();
        let chosen_canon_seq = extract_canonical_2code_sequence_from_spans(&chosen.spans);
        let matched_pending_info: Option<(&PendingRetype, bool)> = prev_pending.as_ref().and_then(|p| {
            if chosen_is_fast
                || p.tail_raw_keys.is_empty()
                || p.tail_spans.iter().any(|(_, _, k)| *k == SpanKind::FastPhrase)
                || chosen_simplified_text == p.tail_text
                || initial_prev_cjk != p.left_cjk
            {
                return None;
            }
            if new_stripped_raw == p.tail_raw_keys {
                return Some((p, true));
            }
            // P0-4: Canonical 2-code span alignment for aux-code retypes (`qygfda` -> `qyogfda`).
            let old_seq = extract_canonical_2code_sequence_from_raw(&p.tail_spans)?;
            let new_seq = chosen_canon_seq.as_ref()?;
            if old_seq.len() == new_seq.len()
                && old_seq.iter().zip(new_seq.iter()).all(|(a, b)| a.0 == b.0)
            {
                return Some((p, false));
            }
            None
        });
        let matched_pending = matched_pending_info.map(|(p, _)| p);
        let pending_exact_raw = matched_pending_info.is_some_and(|(_, exact)| exact);
        let pending_canon_seq = matched_pending
            .filter(|_| !pending_exact_raw)
            .and_then(|p| extract_canonical_2code_sequence_from_raw(&p.tail_spans));

        let pending_intervals: Vec<(usize, usize, &str, &str, SpanKind)> = if pending_exact_raw {
            matched_pending.map_or_else(Vec::new, |p| {
                let mut p_off = 0usize;
                p.tail_spans.iter().map(|(rc, surf, k)| {
                    let plen = normalize_raw_keys(rc).chars().count();
                    let item = (p_off, p_off + plen, rc.as_str(), surf.as_str(), *k);
                    p_off += plen;
                    item
                }).collect()
            })
        } else {
            Vec::new()
        };

        // M4: Recover genuine pre-interpolation ranking scores for surfaced fallbacks without
        // distorting unrelated candidates when any draft exists in the store.
        let genuine_score_for = |cand: &CandidateView, simp_text: &str| -> f64 {
            fallback_genuine_scores
                .iter()
                .find(|(s, _)| s == simp_text)
                .map_or(cand.score, |(_, g)| *g)
        };
        let top1_score_gap = if effective_is_override {
            baseline_cand.map_or(0.0, |top1| {
                let top1_gen = genuine_score_for(top1, &baseline_simplified_text);
                let chosen_gen = genuine_score_for(chosen, &chosen_simplified_text);
                (top1_gen - chosen_gen).max(0.0)
            })
        } else {
            0.0
        };
        let override_total_jump = if effective_is_override {
            if chosen.is_regime_fallback || baseline_cand.is_some_and(|b| b.is_regime_fallback) {
                2.2
            } else {
                (top1_score_gap + 0.65).clamp(1.0, 5.5)
            }
        } else if matched_pending.is_some() {
            2.2
        } else {
            0.0
        };

        let effective_dict = engine.dict_for_scheme(self.config.input_scheme);
        let effective_scheme = effective_dict.scheme();
        let (pack_overlay, _) = engine.packs.resolve_overlay(&self.config.enabled_packs, effective_dict);
        let is_two_code_commit = chosen.spans.len() >= 2
            && chosen.spans.iter().all(|sp| is_cjk_tiger_span_kind(sp.kind) && sp.raw_code.len() == 2);
        let regime_tag = engine_regime_tag(engine, is_two_code_commit);

        if !chosen_is_fast && !patches_for_this.is_empty() {
            let projected = project_pinned_patches_to_amends(
                &patches_for_this,
                &chosen.spans,
                effective_scheme,
                regime_tag,
            );
            pending_amends.extend(projected);
        }

        let mut span_differs_from_top1 = vec![false; chosen.spans.len()];
        let (mut records, mut diff_span_count, mut running_prev_cjk) = (Vec::with_capacity(chosen.spans.len()), 0usize, initial_prev_cjk);
        for (span_idx, &(raw_start, raw_end, norm_start, norm_end, sp)) in chosen_intervals.iter().enumerate() {
            if !self.readonly_store && sp.kind == SpanKind::PinyinLookup && !sp.surface.is_empty() {
                if effective_scheme == InputScheme::MohuZrm {
                    engine.store.record_reverse_lookup_with_codes(&sp.surface, &engine.companion, |ch| {
                        let info = effective_dict.lookup_char_info(ch, true)?;
                        let short_code = info
                            .codes
                            .iter()
                            .find(|b| b.tier == SpanKind::Primary2)
                            .or_else(|| info.codes.first())
                            .map(|b| b.code.clone())
                            .unwrap_or_default();
                        let full_code = info
                            .codes
                            .iter()
                            .find(|b| b.tier == SpanKind::Primary4)
                            .or_else(|| info.codes.iter().find(|b| b.tier == SpanKind::Primary3))
                            .or_else(|| info.codes.last())
                            .map(|b| b.code.clone())
                            .unwrap_or_default();
                        Some((short_code, full_code))
                    });
                } else {
                    engine.store.record_reverse_lookup(&sp.surface, &engine.companion);
                }
            }
            if !sp.raw_code.is_empty() && !matches!(sp.kind, SpanKind::QuickSymbol | SpanKind::FastPhrase) {
                let exact_top1 = top1_intervals.iter().find(|&&(ts, te, _)| ts == raw_start && te == raw_end).map(|&(_, _, tsp)| tsp);
                let differs_from_top1 = effective_is_override && raw_end > raw_start && match exact_top1 {
                    Some(tsp) => tsp.surface != sp.surface,
                    None => top1_intervals.iter().any(|&(ts, te, _)| ts < raw_end && te > raw_start),
                };
                span_differs_from_top1[span_idx] = differs_from_top1;
                let exact_pending = pending_intervals.iter().find(|&&(ps, pe, _, _, _)| ps == norm_start && pe == norm_end);
                let differs_from_retype = pending_exact_raw && matched_pending.is_some() && norm_end > norm_start && match exact_pending {
                    Some(&(_, _, _, psurf, _)) => psurf != sp.surface,
                    None => pending_intervals.iter().any(|&(ps, pe, _, _, _)| ps < norm_end && pe > norm_start),
                };

                let beaten_top1_surface = if effective_is_override {
                    exact_top1.filter(|tsp| tsp.raw_code == sp.raw_code && tsp.surface != sp.surface).map(|tsp| tsp.surface.clone())
                } else if pending_exact_raw && matched_pending.is_some() {
                    exact_pending.filter(|&&(_, _, prc, psurf, _)| prc == sp.raw_code && psurf != sp.surface).map(|&(_, _, _, psurf, _)| psurf.to_string())
                } else {
                    None
                };

                let is_active_override = differs_from_top1 || differs_from_retype;
                let is_modality_or_case_override = (differs_from_top1
                    && top1_intervals.iter().filter(|&&(ts, te, _)| ts < raw_end && te > raw_start).any(|&(_, _, tsp)| crosses_modality_or_case(sp.kind, &sp.surface, tsp.kind, &tsp.surface)))
                    || (differs_from_retype
                        && pending_intervals.iter().filter(|&&(ps, pe, _, _, _)| ps < norm_end && pe > norm_start).any(|&(_, _, _, psurf, pk)| crosses_modality_or_case(sp.kind, &sp.surface, pk, psurf)));

                let is_single_cjk = single_cjk_char(&sp.surface).is_some();
                let is_standalone_single_cjk = chosen.spans.len() == 1 && running_prev_cjk.is_none() && is_single_cjk;

                let jump_tag = if is_standalone_single_cjk && !is_modality_or_case_override { 0 }
                    else if differs_from_top1 { diff_span_count += 1; 1 }
                    else if differs_from_retype { diff_span_count += 1; 2 }
                    else { 0 };

                records.push((
                    span_idx,
                    span_to_slice_idx[span_idx],
                    CommitSpanRecord {
                        prev_char: running_prev_cjk,
                        raw_code: sp.raw_code.clone(),
                        surface: sp.surface.clone(),
                        beaten_top1_surface, is_active_override,
                        is_modality_or_case_override, is_standalone_single_cjk, margin_jump_nats: None,
                    },
                    jump_tag,
                ));
            }
            running_prev_cjk = sp.surface.chars().last().filter(|&c| is_cjk_char(c));
        }

        if diff_span_count > 0 {
            let denom = diff_span_count as f64;
            for (_, _, rec, tag) in &mut records {
                rec.margin_jump_nats = match *tag {
                    1 => Some((override_total_jump / denom).clamp(0.8, 5.5)),
                    2 => Some((2.2 / denom).clamp(0.8, 5.5)),
                    _ => None,
                };
            }
        }

        let mut per_span_undo = vec![CommitUndoOps::default(); total_slices];
        let mut scoped_slice_undo: Vec<(usize, CommitUndoOps)> = Vec::new();
        let half_life_ticks = self.config.habit_half_life_ticks;

        if self.config.enable_user_learning && !self.readonly_store {
            #[derive(Clone, Copy)]
            enum UndoOwner {
                PerSpan(usize),
                ScopedSlot(usize),
            }

            let gate = LearningWriteGate::new(
                &engine.store,
                effective_dict,
                &engine.lm,
                Some(&pack_overlay),
                effective_scheme,
                LearningPrivacyMode::ReadWrite,
                half_life_ticks,
            );

            let slice_end_for = |c_hi: usize| -> usize {
                span_to_slice_idx[..c_hi.min(span_to_slice_idx.len())]
                    .iter()
                    .rev()
                    .find_map(|&opt| opt.map(|i| i + 1))
                    .unwrap_or(total_slices)
            };

            // Helper: align `pending.tail_spans` simplified text onto an exact `chosen.spans[range]`.
            let aligned_old_surface_for_range = |range: &std::ops::Range<usize>| -> Option<String> {
                if range.is_empty() || range.end > chosen_intervals.len() {
                    return None;
                }
                if let Some(old_seq) = pending_canon_seq.as_ref() {
                    if range.end <= old_seq.len() {
                        return Some(old_seq[range.clone()].iter().map(|(_, c)| *c).collect());
                    }
                    return None;
                }
                if pending_exact_raw && !pending_intervals.is_empty() {
                    let norm_lo = chosen_intervals[range.start].2;
                    let norm_hi = chosen_intervals[range.end - 1].3;
                    let p_lo = pending_intervals.iter().position(|&(ps, _, _, _, _)| ps == norm_lo)?;
                    let p_hi = pending_intervals.iter().position(|&(_, pe, _, _, _)| pe == norm_hi)? + 1;
                    if p_lo < p_hi {
                        let mut s = String::new();
                        for &(_, _, _, psurf, _) in &pending_intervals[p_lo..p_hi] {
                            append_with_pangu(&mut s, psurf, self.config.pangu_spacing);
                        }
                        return Some(s);
                    }
                }
                None
            };

            // Helper: align `baseline_cand.spans` simplified text onto `chosen.spans[range]` (M5).
            let aligned_baseline_surface_for_range = |range: &std::ops::Range<usize>| -> Option<String> {
                if range.is_empty() || range.end > chosen_intervals.len() || top1_intervals.is_empty() {
                    return None;
                }
                if range.start == 0 && range.end == chosen_intervals.len() {
                    return (!baseline_simplified_text.is_empty()).then(|| baseline_simplified_text.clone());
                }
                let raw_lo = chosen_intervals[range.start].0;
                let raw_hi = chosen_intervals[range.end - 1].1;
                let t_lo = top1_intervals.iter().position(|&(ts, _, _)| ts == raw_lo)?;
                let t_hi = top1_intervals.iter().position(|&(_, te, _)| te == raw_hi)? + 1;
                if t_lo < t_hi {
                    let mut s = String::new();
                    for &(_, _, tsp) in &top1_intervals[t_lo..t_hi] {
                        append_with_pangu(&mut s, &tsp.surface, self.config.pangu_spacing);
                    }
                    return Some(s);
                }
                None
            };

            struct BatchPlanState {
                batch_actions: Vec<LearningBatchAction>,
                batch_owners: Vec<UndoOwner>,
                scoped_slot_ends: Vec<usize>,
                recorded_positive_entities: Vec<(String, String, std::ops::Range<usize>)>,
                recorded_reject_pairs: Vec<(String, String, String)>,
                handled_drafts: Vec<(String, String)>,
                entity_internal_skip_mask: Vec<bool>,
            }
            let mut plan_state = BatchPlanState {
                batch_actions: Vec::new(),
                batch_owners: Vec::new(),
                scoped_slot_ends: Vec::new(),
                recorded_positive_entities: Vec::new(),
                recorded_reject_pairs: Vec::new(),
                handled_drafts: Vec::new(),
                entity_internal_skip_mask: vec![false; chosen.spans.len()],
            };

            // 1. Consume Wave 2 `AmendCorrection` batch (B10 + R-B6 + R-M5 + Round-5 B3):
            //    - Recompute `left_cjk` strictly from the immediately adjacent preceding span (never
            //      skipping across EN/non-CJK boundaries and never retaining stale preedit `Some(...)`).
            //    - Plan all amendments first and stably sort by ascending `(covered_range.end, covered_range.start)`
            //      BEFORE entity and paired-rejection deduplication so shared rejections ALWAYS bind
            //      to the earliest surviving Backspace boundary regardless of arrival order (B3).
            let mut amended_span_mask = vec![false; chosen.spans.len()];
            let mut applied_amends: Vec<(AcceptedAmendSummary, usize)> = Vec::new();
            let mut recorded_amend_span_overrides: Vec<(std::ops::Range<usize>, String, String)> = Vec::new();
            if !chosen_is_fast && !pending_amends.is_empty() {
                let mut planned_amends: Vec<(Vec<LearningBatchAction>, AcceptedAmendSummary)> =
                    Vec::with_capacity(pending_amends.len());
                for mut amend in pending_amends {
                    if amend.span_range.is_empty() || amend.span_range.end > chosen.spans.len() {
                        continue;
                    }
                    amend.left_cjk = if amend.span_range.start == 0 {
                        initial_prev_cjk
                    } else {
                        chosen.spans[amend.span_range.start - 1]
                            .surface
                            .chars()
                            .last()
                            .filter(|&c| is_cjk_char(c))
                    };
                    if let Some(planned) = gate.plan_amend_correction_with_blocked_neighbors(
                        &amend,
                        &chosen.spans,
                        &span_differs_from_top1,
                    ) {
                        planned_amends.push(planned);
                    }
                }
                planned_amends.sort_by_key(|(_, summary)| (summary.covered_range.end, summary.covered_range.start));
                for (raw_actions, summary) in planned_amends {
                    let entity_already_recorded = plan_state.recorded_positive_entities.iter().any(|(c, s, r)| {
                        c == &summary.canonical_bare_code
                            && s == &summary.effective_preferred
                            && r.start < summary.covered_range.end
                            && summary.covered_range.start < r.end
                    });
                    let span_override_already_recorded = recorded_amend_span_overrides.iter().any(|(r, c, s)| {
                        *r == summary.covered_range
                            && c == &summary.canonical_bare_code
                            && s == &summary.effective_preferred
                    });
                    let mut deduped_actions = Vec::with_capacity(raw_actions.len());
                    let mut added_entity = false;
                    let mut added_span_override = false;
                    for act in raw_actions {
                        match &act {
                            LearningBatchAction::PersonalEntity { .. }
                            | LearningBatchAction::DraftOrPromote { .. } => {
                                if !entity_already_recorded && !added_entity {
                                    added_entity = true;
                                    deduped_actions.push(act);
                                }
                            }
                            LearningBatchAction::PairedCorrection { rejected, preferred, .. } => {
                                if !plan_state.recorded_reject_pairs.iter().any(|(c, r, p)| {
                                    c == &summary.canonical_bare_code && r == rejected && p == preferred
                                }) {
                                    plan_state.recorded_reject_pairs.push((
                                        summary.canonical_bare_code.clone(),
                                        rejected.clone(),
                                        preferred.clone(),
                                    ));
                                    deduped_actions.push(act);
                                }
                            }
                            LearningBatchAction::SpanOverride(_) => {
                                if !span_override_already_recorded && !added_span_override {
                                    added_span_override = true;
                                    deduped_actions.push(act);
                                }
                            }
                            LearningBatchAction::NegativeFeedback { .. } => {
                                deduped_actions.push(act);
                            }
                        }
                    }
                    if deduped_actions.is_empty() {
                        continue;
                    }
                    for m in &mut amended_span_mask[summary.covered_range.start..summary.covered_range.end] {
                        *m = true;
                    }
                    if added_entity {
                        plan_state.recorded_positive_entities.push((
                            summary.canonical_bare_code.clone(),
                            summary.effective_preferred.clone(),
                            summary.covered_range.clone(),
                        ));
                    }
                    if added_span_override {
                        recorded_amend_span_overrides.push((
                            summary.covered_range.clone(),
                            summary.canonical_bare_code.clone(),
                            summary.effective_preferred.clone(),
                        ));
                    }
                    let slot = plan_state.scoped_slot_ends.len();
                    plan_state.scoped_slot_ends.push(slice_end_for(summary.covered_range.end));
                    for act in deduped_actions {
                        plan_state.batch_actions.push(act);
                        plan_state.batch_owners.push(UndoOwner::ScopedSlot(slot));
                    }
                    applied_amends.push((summary, slot));
                }
            }

            // 2. Plan multi-char diverging slices & draft confirmations FIRST so we know which
            //    internal spans are covered by `personal_entities` and skip B2 triple-stacking.
            let mut promoted_draft_mask = vec![false; chosen.spans.len()];
            // B5: Compute full-commit symmetry veto once and propagate across BOTH Step 1b
            // (promotion) AND Step 4 (staging) so a rejected symmetry-only correction can never
            // leak through to Step 4.
            let full_override_sym_only = effective_is_override
                && !baseline_simplified_text.is_empty()
                && baseline_simplified_text != chosen_simplified_text
                && is_symmetry_only_diff(&baseline_simplified_text, &chosen_simplified_text);
            let full_pending_sym_only = matched_pending.as_ref().is_some_and(|p| {
                !p.tail_text.is_empty()
                    && p.tail_text != chosen_simplified_text
                    && is_symmetry_only_diff(&p.tail_text, &chosen_simplified_text)
            });
            let mut symmetry_vetoed_drafts: Vec<(String, String)> = Vec::new();

            // Helper: whether span `i` had its raw keystrokes explicitly modified during a
            // canonical aux-code `PendingRetype` (`pending_exact_raw == false`, e.g. `tj -> tjk`).
            let pending_canon_span_raw_changed = |i: usize| -> bool {
                matched_pending.is_some_and(|p| {
                    !pending_exact_raw
                        && i < chosen.spans.len()
                        && i < p.tail_spans.len()
                        && normalize_bare_code(&chosen.spans[i].raw_code)
                            != normalize_bare_code(&p.tail_spans[i].0)
                })
            };
            // Collateral-drift mask: in a canonical aux-code `PendingRetype` (`!pending_exact_raw`),
            // adding an aux key on span A can disable `two_code_pass` and passively drift unrelated,
            // untouched 2-key spans elsewhere in the sentence. Mark every contiguous diverging run
            // with zero user evidence (no amendment, no non-Top1 diff, no changed raw keystrokes) so
            // neither Step 1b draft promotion nor Step 2b window creation/expansion can ever absorb
            // passive collateral drift.
            let mut collateral_drift_mask = vec![false; chosen.spans.len()];
            if let (Some(old_seq), Some(new_seq)) = (pending_canon_seq.as_ref(), chosen_canon_seq.as_ref()) {
                let mut d_idx = 0usize;
                while d_idx < new_seq.len() {
                    if old_seq[d_idx].1 == new_seq[d_idx].1 {
                        d_idx += 1;
                        continue;
                    }
                    let d_lo = d_idx;
                    while d_idx < new_seq.len() && old_seq[d_idx].1 != new_seq[d_idx].1 {
                        d_idx += 1;
                    }
                    let d_hi = d_idx;
                    if !(d_lo..d_hi).any(|i| {
                        amended_span_mask[i]
                            || span_differs_from_top1[i]
                            || pending_canon_span_raw_changed(i)
                    }) {
                        for m in &mut collateral_drift_mask[d_lo..d_hi] {
                            *m = true;
                        }
                    }
                }
            }

            // Helper: reconstruct the pre-amend surface over `chosen.spans[range]` when one or
            // more `patches_for_this` lie strictly within `range` (without straddling its edges).
            let amend_pre_surface_for_range = |range: Range<usize>| -> Option<(String, Option<f64>)> {
                if patches_for_this.is_empty() || range.is_empty() || range.end > chosen_intervals.len() {
                    return None;
                }
                let align_key_range = |rk: &Range<usize>| -> Option<Range<usize>> {
                    let lo = chosen_intervals.iter().position(|&(s, _, _, _, _)| s == rk.start)?;
                    let hi = chosen_intervals.iter().position(|&(_, e, _, _, _)| e == rk.end)? + 1;
                    (lo < hi).then_some(lo..hi)
                };
                let mut inside: Vec<(Range<usize>, &str, Option<f64>)> = Vec::new();
                for p in &patches_for_this {
                    // P1-4: Verify the final committed spans still match the exact pinned surface.
                    let Some(pin_sr) = align_key_range(&p.raw_key_range) else {
                        continue;
                    };
                    if let ConstraintKind::ExactSurface { ref surface } = p.constraint.kind {
                        let actual_pin: String = chosen.spans[pin_sr]
                            .iter()
                            .map(|sp| sp.surface.as_str())
                            .collect();
                        if actual_pin != *surface {
                            continue;
                        }
                    }
                    let resolved = p.cascade_merge.as_ref().and_then(|cm| {
                        let sr = align_key_range(&cm.merged_raw_range)?;
                        let all_cjk = chosen.spans[sr.clone()]
                            .iter()
                            .all(|sp| is_cjk_tiger_span_kind(sp.kind) && single_cjk_char(&sp.surface).is_some());
                        all_cjk.then(|| (sr, cm.original_merged_rejected.as_str()))
                    }).or_else(|| {
                        let sr = align_key_range(&p.raw_key_range)?;
                        Some((sr, p.original_rejected_surface.as_str()))
                    });
                    let Some((sr, rej)) = resolved else {
                        continue;
                    };
                    if sr.start >= range.end || sr.end <= range.start {
                        continue;
                    }
                    if sr.start < range.start || sr.end > range.end {
                        return None;
                    }
                    inside.push((sr, rej, p.score_gap));
                }
                if inside.is_empty() {
                    return None;
                }
                inside.sort_by_key(|(sr, _, _)| (sr.start, sr.end));
                let mut pre = String::new();
                let mut cur_surf = String::new();
                let mut max_gap: Option<f64> = None;
                let mut cursor = range.start;
                for (sr, rej, gap) in inside {
                    if sr.start < cursor {
                        return None;
                    }
                    while cursor < sr.start {
                        pre.push_str(&chosen.spans[cursor].surface);
                        cur_surf.push_str(&chosen.spans[cursor].surface);
                        cursor += 1;
                    }
                    pre.push_str(rej);
                    for sp in &chosen.spans[sr.clone()] {
                        cur_surf.push_str(&sp.surface);
                    }
                    if let Some(g) = gap.filter(|g| g.is_finite() && *g >= 0.0) {
                        max_gap = Some(max_gap.map_or(g, |m| m.max(g)));
                    }
                    cursor = sr.end;
                }
                while cursor < range.end {
                    pre.push_str(&chosen.spans[cursor].surface);
                    cur_surf.push_str(&chosen.spans[cursor].surface);
                    cursor += 1;
                }
                (!pre.is_empty() && pre != cur_surf).then_some((pre, max_gap))
            };

            // 1b. Promote any active draft phrase EXPLICITLY confirmed in this commit (B9 + M5 + B5):
            //     requires an explicit confirmation signal on `[start..end]` (non-Top1 override
            //     differing from baseline, matched `PendingRetype` differing from deleted tail,
            //     qualifying auxiliary-code disambiguation `had_long_code`, or an explicit Wave-2
            //     Smart Amend patch strictly contained inside `[start..end]`); passive bare-2code
            //     Top-1 Space commits NEVER promote a 1-hit draft.
            if !chosen_is_fast && engine.store.has_any_draft_phrases() && chosen.spans.len() >= 2 {
                let max_w = chosen.spans.len().min(6);
                let mut canon_buf = String::with_capacity(12);
                let mut surf_buf = String::with_capacity(18);
                for wlen in (2..=max_w).rev() {
                    for start in 0..=(chosen.spans.len() - wlen) {
                        let end = start + wlen;
                        let amend_info = amend_pre_surface_for_range(start..end);
                        let blocked_by_amend = if amend_info.is_some() {
                            // Allow an enclosing active draft (e.g. 3-char `林砚秋` over a 2-char
                            // sub-slice `砚秋` amend, or after Step-1 short-code rejection) while
                            // never colliding with an amend covering all of `start..end` or straddling it.
                            applied_amends.iter().any(|(acc, _)| {
                                let covered_all = acc.covered_range.start <= start && end <= acc.covered_range.end;
                                let overlaps = acc.covered_range.start < end && start < acc.covered_range.end;
                                let strictly_inside = acc.covered_range.start >= start && acc.covered_range.end <= end;
                                covered_all || (overlaps && !strictly_inside)
                            })
                        } else {
                            (start..end).any(|i| amended_span_mask[i])
                        };
                        if blocked_by_amend
                            || (start..end).any(|i| promoted_draft_mask[i] || collateral_drift_mask[i])
                        {
                            continue;
                        }
                        let Some(had_long_code) = fill_canonical_2code(
                            &chosen.spans[start..end], effective_scheme, &mut canon_buf, &mut surf_buf,
                        ) else {
                            continue;
                        };
                        if plan_state.handled_drafts.iter().any(|(c, s)| c == &canon_buf && s == &surf_buf)
                            || plan_state.recorded_positive_entities.iter().any(|(c, s, r)| c == &canon_buf && s == &surf_buf && *r == (start..end))
                        {
                            continue;
                        }
                        let canon_key = scheme_code_key(effective_scheme, &canon_buf);
                        if !engine.store.has_active_draft_phrase_at_offset(&canon_key, &surf_buf, 1) {
                            continue;
                        }
                        let baseline_diff = if effective_is_override && (start..end).any(|i| span_differs_from_top1[i]) {
                            aligned_baseline_surface_for_range(&(start..end))
                                .filter(|t| !t.is_empty() && t != &surf_buf)
                        } else {
                            None
                        };
                        let pending_aligned_old = if matched_pending.is_some() {
                            aligned_old_surface_for_range(&(start..end))
                                .filter(|t| !t.is_empty() && t != &surf_buf)
                        } else {
                            None
                        };
                        let amend_diff = amend_info
                            .as_ref()
                            .map(|(pre, _)| pre.as_str())
                            .filter(|t| !t.is_empty() && *t != surf_buf.as_str());
                        // Collateral-drift guard: in a canonical aux-code retype (`!pending_exact_raw`),
                        // only treat `pending_aligned_old` as an explicit confirmation/rejection signal
                        // if this window actually has user evidence (changed raw keys or non-Top1 diff).
                        let pending_window_has_evidence = pending_exact_raw
                            || (start..end).any(|i| span_differs_from_top1[i] || pending_canon_span_raw_changed(i));
                        let pending_diff = if pending_window_has_evidence {
                            pending_aligned_old.clone()
                        } else {
                            None
                        };
                        // R-B8 + B5: Validate competing baseline, amend, & deleted surfaces against the
                        // symmetry guard BEFORE scheduling draft promotion, and record any symmetry veto
                        // so Step 4 cannot reconsider the same window.
                        let mut competing: Vec<&str> = Vec::with_capacity(3);
                        if let Some(ref b) = baseline_diff {
                            competing.push(b.as_str());
                        }
                        if let Some(ref p) = pending_aligned_old {
                            competing.push(p.as_str());
                        }
                        if let Some(a) = amend_diff {
                            competing.push(a);
                        }
                        let comp_sym_veto = competing
                            .iter()
                            .any(|comp| !comp.is_empty() && *comp != surf_buf && is_symmetry_only_diff(comp, &surf_buf));
                        if full_override_sym_only || full_pending_sym_only || comp_sym_veto {
                            symmetry_vetoed_drafts.push((canon_buf.clone(), surf_buf.clone()));
                            continue;
                        }
                        let window_differs_from_top1 = baseline_diff.is_some();
                        let window_differs_from_pending = pending_diff.is_some();
                        let window_confirmed_by_amend = amend_diff.is_some();
                        if !(window_differs_from_top1
                            || window_differs_from_pending
                            || had_long_code
                            || window_confirmed_by_amend)
                        {
                            continue;
                        }
                        let incoming_jump = if window_differs_from_top1 {
                            Some(override_total_jump)
                        } else if window_confirmed_by_amend {
                            Some(
                                amend_info
                                    .as_ref()
                                    .and_then(|(_, g)| *g)
                                    .map_or(2.2, |g| (g + 0.65).clamp(1.0, 5.5)),
                            )
                        } else if window_differs_from_pending {
                            Some(2.2)
                        } else {
                            None
                        };
                        // M1: Couple baseline_diff, pending_diff, & amend_diff paired rejections inside
                        // the single conditional `DraftOrPromote` action so they execute under
                        // `write_order` ONLY if promotion actually succeeds.
                        let mut cand_rejs: Vec<&str> = Vec::with_capacity(3);
                        if let Some(ref rej_surf) = baseline_diff {
                            if !plan_state.recorded_reject_pairs.iter().any(|(c, r, p)| c == &canon_buf && r == rej_surf && p == &surf_buf) {
                                cand_rejs.push(rej_surf.as_str());
                            }
                        }
                        if let Some(ref old_surf) = pending_diff {
                            if !plan_state.recorded_reject_pairs.iter().any(|(c, r, p)| c == &canon_buf && r == old_surf && p == &surf_buf) {
                                cand_rejs.push(old_surf.as_str());
                            }
                        }
                        if let Some(a_rej) = amend_diff {
                            if !plan_state.recorded_reject_pairs.iter().any(|(c, r, p)| c == &canon_buf && r == a_rej && p == &surf_buf) {
                                cand_rejs.push(a_rej);
                            }
                        }
                        let d_actions = gate.plan_draft_or_promote_with_rejections(
                            &canon_buf,
                            &surf_buf,
                            &competing,
                            &cand_rejs,
                            incoming_jump,
                            regime_tag,
                            DraftWriteMode::PromoteActiveOnly,
                        );
                        if d_actions.is_empty() {
                            continue;
                        }
                        for act in &d_actions {
                            if let LearningBatchAction::DraftOrPromote { dependent_rejections, .. } = act {
                                for (rej, pref) in dependent_rejections {
                                    if !plan_state.recorded_reject_pairs.iter().any(|(c, r, p)| c == &canon_buf && r == rej && p == pref) {
                                        plan_state.recorded_reject_pairs.push((canon_buf.clone(), rej.clone(), pref.clone()));
                                    }
                                }
                            }
                        }
                        for i in start..end {
                            promoted_draft_mask[i] = true;
                            plan_state.entity_internal_skip_mask[i] = true;
                        }
                        let slot = plan_state.scoped_slot_ends.len();
                        plan_state.scoped_slot_ends.push(slice_end_for(end));
                        for act in d_actions {
                            plan_state.batch_actions.push(act);
                            plan_state.batch_owners.push(UndoOwner::ScopedSlot(slot));
                        }
                        plan_state.handled_drafts.push((canon_buf.clone(), surf_buf.clone()));
                        plan_state.recorded_positive_entities.push((canon_buf.clone(), surf_buf.clone(), start..end));
                    }
                }
            }

            #[derive(Clone, Copy)]
            enum InternalMaskPolicy {
                /// Multi-char entity inside `chosen.spans[c_lo..c_hi]`: skip internal `(c_lo + 1)..c_hi`
                /// (and `c_lo` itself when no left CJK context exists).
                EntityInternal,
                /// Partial-tail retype (`kept_prefix_spans + chosen.spans`): every newly committed span
                /// in `chosen.spans[0..c_hi]` is an internal member of the admitted entity (B12).
                AllChosenSpans,
            }

            let schedule_diverging_slice = |ps: &mut BatchPlanState,
                                            div_raw: String,
                                            rej_text: String,
                                            pref_text: String,
                                            c_lo: usize,
                                            c_hi: usize,
                                            jump: f64,
                                            record_draft: bool,
                                            mask_policy: InternalMaskPolicy| {
                let norm_raw = normalize_bare_code(&div_raw);
                if norm_raw.is_empty() || rej_text.is_empty() || pref_text.is_empty() || rej_text == pref_text {
                    return;
                }
                let range = c_lo..c_hi;
                let include_paired_reject = !ps.recorded_reject_pairs
                    .iter()
                    .any(|(r, rej, pref)| r == &norm_raw && rej == &rej_text && pref == &pref_text);

                let spans_opt = (c_lo < c_hi && c_hi <= chosen.spans.len()).then(|| &chosen.spans[c_lo..c_hi]);
                let canon_dest = spans_opt.and_then(|sp| extract_canonical_2code(sp, effective_scheme));
                let canon_info = record_draft.then_some(()).and_then(|()| canon_dest.clone());
                let canon_comp_sym_veto = aligned_old_surface_for_range(&range)
                    .is_some_and(|old_s| !old_s.is_empty() && old_s != pref_text && is_symmetry_only_diff(&old_s, &pref_text))
                    || (effective_is_override
                        && aligned_baseline_surface_for_range(&range)
                            .is_some_and(|base_s| !base_s.is_empty() && base_s != pref_text && is_symmetry_only_diff(&base_s, &pref_text)));
                let is_canon_2code_dest = canon_dest
                    .as_ref()
                    .is_some_and(|(canon_2code, surf, _)| *canon_2code == norm_raw && surf == &pref_text)
                    || (matches!(mask_policy, InternalMaskPolicy::AllChosenSpans)
                        && norm_raw.len() == pref_text.chars().count() * 2
                        && norm_raw.bytes().all(|b| b.is_ascii_alphabetic()));
                // B5 + Round-5 B2: Propagate full-commit, Step-1b, and range-level symmetry vetoes
                // into EVERY positive write targeting the canonical 2-code `(code, preferred_surface)`
                // destination (both direct `PersonalEntity` AND secondary canonical `DraftOrPromote`),
                // while preserving legitimate writes under distinct auxiliary-code destinations.
                let positive_sym_veto = is_canon_2code_dest
                    && (full_override_sym_only
                        || full_pending_sym_only
                        || canon_comp_sym_veto
                        || symmetry_vetoed_drafts.iter().any(|(c, s)| c == &norm_raw && s == &pref_text));
                let include_positive_entity = !positive_sym_veto
                    && !ps.recorded_positive_entities
                        .iter()
                        .any(|(c, s, r)| c == &norm_raw && s == &pref_text && *r == range);
                let include_canon_draft = !full_override_sym_only
                    && !full_pending_sym_only
                    && !canon_comp_sym_veto
                    && canon_info.as_ref().is_some_and(|(canon_2code, surf, _)| {
                        *canon_2code != norm_raw
                            && surf == &pref_text
                            && !symmetry_vetoed_drafts.iter().any(|(c, s)| c == canon_2code && s == surf)
                            && !ps.handled_drafts.iter().any(|(c, s)| c == canon_2code && s == surf)
                            && !ps.recorded_positive_entities
                                .iter()
                                .any(|(c, s, r)| c == canon_2code && s == surf && *r == range)
                    });
                if positive_sym_veto {
                    let hi = c_hi.min(ps.entity_internal_skip_mask.len());
                    let lo = if matches!(mask_policy, InternalMaskPolicy::AllChosenSpans) { 0 } else { c_lo.min(hi) };
                    for m in &mut ps.entity_internal_skip_mask[lo..hi] {
                        *m = true;
                    }
                }
                if !include_paired_reject && !include_positive_entity && !include_canon_draft {
                    return;
                }

                let actions = gate.plan_diverging_slice(
                    &norm_raw,
                    &rej_text,
                    &pref_text,
                    spans_opt,
                    Some(jump),
                    regime_tag,
                    include_paired_reject,
                    include_positive_entity,
                    include_canon_draft,
                );
                if actions.is_empty() {
                    return;
                }
                let planned_entity = actions
                    .iter()
                    .any(|a| matches!(a, LearningBatchAction::PersonalEntity { .. }));
                let planned_reject = actions
                    .iter()
                    .any(|a| matches!(a, LearningBatchAction::PairedCorrection { .. }));
                let planned_draft = actions
                    .iter()
                    .any(|a| matches!(a, LearningBatchAction::DraftOrPromote { .. }));

                if planned_entity {
                    ps.recorded_positive_entities.push((norm_raw.clone(), pref_text.clone(), range.clone()));
                    match mask_policy {
                        InternalMaskPolicy::EntityInternal => {
                            if c_lo + 1 < c_hi && c_hi <= ps.entity_internal_skip_mask.len() {
                                let skip_start = if c_lo > 0 || initial_prev_cjk.is_some() { c_lo + 1 } else { c_lo };
                                for m in &mut ps.entity_internal_skip_mask[skip_start..c_hi] {
                                    *m = true;
                                }
                            }
                        }
                        InternalMaskPolicy::AllChosenSpans => {
                            let hi = c_hi.min(ps.entity_internal_skip_mask.len());
                            for m in &mut ps.entity_internal_skip_mask[0..hi] {
                                *m = true;
                            }
                        }
                    }
                }
                if planned_reject {
                    ps.recorded_reject_pairs.push((norm_raw, rej_text, pref_text));
                }
                if planned_draft {
                    if let Some((canon_2code, surf, _)) = canon_info {
                        ps.handled_drafts.push((canon_2code.clone(), surf.clone()));
                        ps.recorded_positive_entities.push((canon_2code, surf, range));
                    }
                }
                let slot = ps.scoped_slot_ends.len();
                ps.scoped_slot_ends.push(slice_end_for(c_hi));
                for act in actions {
                    ps.batch_actions.push(act);
                    ps.batch_owners.push(UndoOwner::ScopedSlot(slot));
                }
            };

            if !records.is_empty() {
                // 2a. Explicit non-#1 selection override diverging slice (skipping spans owned by
                //     AmendCorrection or promoted drafts, partitioning uncovered sub-runs independently).
                if effective_is_override {
                    let mut process_override_slice = |div_raw: String, rej_text: String, pref_text: String, c_lo: usize, c_hi: usize| {
                        if c_hi - c_lo == 1 {
                            if let (Some(rej_ch), Some(_)) = (single_cjk_char(&rej_text), single_cjk_char(&pref_text)) {
                                // M7 + R-B9: validate short-code guard on BOTH raw and canonical 2-key destination BEFORE expansion.
                                let norm_div = normalize_bare_code(&div_raw);
                                let canon_slot_2 = norm_div.get(..2).unwrap_or("");
                                if !gate.adapter().violates_short_code_guard(effective_dict, &div_raw, &pref_text)
                                    && (canon_slot_2.is_empty()
                                        || !gate.adapter().violates_short_code_guard(effective_dict, canon_slot_2, &pref_text))
                                {
                                    let idx = c_lo;
                                    let has_prev = idx > 0 || initial_prev_cjk.is_some();
                                    let involves_known_2char = chosen.spans.len() == 2 && {
                                        let pref_pair: Vec<char> = chosen
                                            .spans
                                            .iter()
                                            .filter_map(|sp| single_cjk_char(&sp.surface))
                                            .collect();
                                        if pref_pair.len() == 2 {
                                            let mut rej_pair = pref_pair.clone();
                                            rej_pair[idx] = rej_ch;
                                            engine.lm.is_partitionable_known_phrase(&pref_pair, Some(&pack_overlay))
                                                || engine.lm.is_partitionable_known_phrase(&rej_pair, Some(&pack_overlay))
                                        } else {
                                            false
                                        }
                                    };
                                    let should_expand = !has_prev
                                        || chosen.spans.len() >= 3
                                        || top1_score_gap >= 2.0
                                        || involves_known_2char;
                                    if should_expand {
                                        if let Some(exp) = expand_single_char_diverging_window(&chosen.spans, idx, Some(rej_ch), &engine.lm, Some(&pack_overlay)) {
                                            if !(exp.start..exp.end).any(|i| amended_span_mask[i] || promoted_draft_mask[i]) {
                                                if let Some((canon_2code, exp_pref, _)) = extract_canonical_2code(&chosen.spans[exp.clone()], effective_scheme) {
                                                    let mut exp_rej = String::with_capacity(exp_pref.len());
                                                    for (ri, sp) in chosen.spans[exp.clone()].iter().enumerate() {
                                                        if exp.start + ri == idx { exp_rej.push_str(&rej_text); } else { exp_rej.push_str(&sp.surface); }
                                                    }
                                                    schedule_diverging_slice(
                                                        &mut plan_state,
                                                        canon_2code, exp_rej, exp_pref, exp.start, exp.end,
                                                        override_total_jump, false, InternalMaskPolicy::EntityInternal,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                // M8: Single non-CJK / CustomPhrase / cross-modality override — restore
                                // bidirectional paired correction (without creating a multi-char CJK entity).
                                let norm_raw = normalize_bare_code(&div_raw);
                                if !norm_raw.is_empty()
                                    && !plan_state.recorded_reject_pairs.iter().any(|(r, rej, pref)| r == &norm_raw && rej == &rej_text && pref == &pref_text)
                                {
                                    let nf_actions = gate.plan_paired_correction_only(&norm_raw, &rej_text, &pref_text);
                                    if !nf_actions.is_empty() {
                                        plan_state.recorded_reject_pairs.push((norm_raw, rej_text, pref_text));
                                        let slot = plan_state.scoped_slot_ends.len();
                                        plan_state.scoped_slot_ends.push(slice_end_for(c_hi));
                                        for act in nf_actions {
                                            plan_state.batch_actions.push(act);
                                            plan_state.batch_owners.push(UndoOwner::ScopedSlot(slot));
                                        }
                                    }
                                }
                            }
                        } else {
                            schedule_diverging_slice(
                                &mut plan_state,
                                div_raw, rej_text, pref_text, c_lo, c_hi,
                                override_total_jump, true, InternalMaskPolicy::EntityInternal,
                            );
                        }
                    };

                    if let Some((div_raw, rej_text, pref_text, c_lo, c_hi)) = minimal_diverging_slice(
                        &chosen.spans, top1_spans, |sp| sp.raw_code.chars().count(), |tsp| (tsp.raw_code.chars().count(), tsp.surface.as_str()), false, self.config.pangu_spacing,
                    ) {
                        let overlaps_owned = (c_lo..c_hi.min(amended_span_mask.len())).any(|i| amended_span_mask[i] || promoted_draft_mask[i]);
                        if !overlaps_owned {
                            process_override_slice(div_raw, rej_text, pref_text, c_lo, c_hi);
                        } else {
                            // Partition uncovered spans into maximal contiguous sub-runs aligned with `top1_intervals`
                            // so amended spans neither double-write nor suppress unrelated non-#1 overrides.
                            let mut idx = 0usize;
                            while idx < chosen.spans.len() {
                                if amended_span_mask[idx] || promoted_draft_mask[idx] {
                                    idx += 1;
                                    continue;
                                }
                                let seg_lo = idx;
                                while idx < chosen.spans.len() && !amended_span_mask[idx] && !promoted_draft_mask[idx] {
                                    idx += 1;
                                }
                                let seg_hi = idx;
                                let raw_lo = chosen_intervals[seg_lo].0;
                                let raw_hi = chosen_intervals[seg_hi - 1].1;
                                let Some(t_lo) = top1_intervals.iter().position(|&(ts, _, _)| ts == raw_lo) else { continue };
                                let Some(t_hi) = top1_intervals.iter().position(|&(_, te, _)| te == raw_hi).map(|i| i + 1) else { continue };
                                if t_lo >= t_hi {
                                    continue;
                                }
                                if let Some((s_raw, s_rej, s_pref, rel_lo, rel_hi)) = minimal_diverging_slice(
                                    &chosen.spans[seg_lo..seg_hi],
                                    &top1_spans[t_lo..t_hi],
                                    |sp| sp.raw_code.chars().count(),
                                    |tsp| (tsp.raw_code.chars().count(), tsp.surface.as_str()),
                                    true,
                                    self.config.pangu_spacing,
                                ) {
                                    process_override_slice(s_raw, s_rej, s_pref, seg_lo + rel_lo, seg_lo + rel_hi);
                                }
                            }
                        }
                    }
                }

                // 2b. `PendingRetype` diverging slice (canonical 2-code alignment, partial-tail expansion,
                //     B11 3-way `AmendCorrection` dedup on effective expanded ranges + independent uncovered ranges).
                if let Some(pending) = matched_pending {
                    // B11 step 1: 3-way dedup against each accepted `AmendCorrection`'s effective covered range.
                    for (acc, sc_slot) in &applied_amends {
                        if let Some(old_surf) = aligned_old_surface_for_range(&acc.covered_range) {
                            if !old_surf.is_empty()
                                && old_surf != acc.effective_rejected
                                && old_surf != acc.effective_preferred
                                && !plan_state.recorded_reject_pairs.iter().any(|(c, r, p)| {
                                    c == &acc.canonical_bare_code && r == &old_surf && p == &acc.effective_preferred
                                })
                            {
                                let nf_actions = gate.plan_paired_correction_only(
                                    &acc.canonical_bare_code,
                                    &old_surf,
                                    &acc.effective_preferred,
                                );
                                if !nf_actions.is_empty() {
                                    plan_state.recorded_reject_pairs.push((
                                        acc.canonical_bare_code.clone(),
                                        old_surf,
                                        acc.effective_preferred.clone(),
                                    ));
                                    for act in nf_actions {
                                        plan_state.batch_actions.push(act);
                                        plan_state.batch_owners.push(UndoOwner::ScopedSlot(*sc_slot));
                                    }
                                }
                            }
                        }
                    }

                    // B11 step 2: Independently process uncovered diverging ranges outside `amended_span_mask`
                    // and `promoted_draft_mask`.
                    let has_any_owned_mask = amended_span_mask.iter().any(|&m| m) || promoted_draft_mask.iter().any(|&m| m);
                    if pending_exact_raw {
                        if !has_any_owned_mask {
                            let (div_raw, rej_text, pref_text, c_lo, c_hi) = minimal_diverging_slice(
                                &chosen.spans, &pending.tail_spans,
                                |sp| normalize_raw_keys(&sp.raw_code).chars().count(),
                                |(rc, surf, _)| (normalize_raw_keys(rc).chars().count(), surf.as_str()),
                                true, self.config.pangu_spacing,
                            ).unwrap_or_else(|| (pending.tail_raw_keys.clone(), pending.tail_text.clone(), chosen_simplified_text.clone(), 0, chosen.spans.len()));

                            if c_hi - c_lo == 1 {
                                if let (Some(rej_ch), Some(pref_ch)) = (single_cjk_char(&rej_text), single_cjk_char(&pref_text)) {
                                    let norm_div = normalize_bare_code(&div_raw);
                                    let canon_slot_2 = norm_div.get(..2).unwrap_or("");
                                    if !same_symmetry_group(rej_ch, pref_ch)
                                        && !gate.adapter().violates_short_code_guard(effective_dict, &div_raw, &pref_text)
                                        && (canon_slot_2.is_empty()
                                            || !gate.adapter().violates_short_code_guard(effective_dict, canon_slot_2, &pref_text))
                                    {
                                        if let Some(exp) = expand_single_char_diverging_window(&chosen.spans, c_lo, Some(rej_ch), &engine.lm, Some(&pack_overlay)) {
                                            if let Some((canon_2code, exp_pref, _)) = extract_canonical_2code(&chosen.spans[exp.clone()], effective_scheme) {
                                                let exp_rej = aligned_old_surface_for_range(&exp).unwrap_or_else(|| {
                                                    let mut s = String::with_capacity(exp_pref.len());
                                                    for (ri, sp) in chosen.spans[exp.clone()].iter().enumerate() {
                                                        if exp.start + ri == c_lo { s.push_str(&rej_text); } else { s.push_str(&sp.surface); }
                                                    }
                                                    s
                                                });
                                                schedule_diverging_slice(
                                                    &mut plan_state,
                                                    canon_2code, exp_rej, exp_pref, exp.start, exp.end,
                                                    2.2, false, InternalMaskPolicy::EntityInternal,
                                                );
                                            }
                                        } else if chosen.spans.len() == 1 && !pending.kept_prefix_spans.is_empty() {
                                            if let Some((canon, exp_rej, exp_pref)) = expand_partial_tail_retype(
                                                &pending.kept_prefix_spans, &chosen.spans[0], rej_ch, effective_scheme, &engine.lm, Some(&pack_overlay),
                                            ) {
                                                schedule_diverging_slice(
                                                    &mut plan_state,
                                                    canon, exp_rej, exp_pref, 0, chosen.spans.len(),
                                                    2.2, false, InternalMaskPolicy::AllChosenSpans,
                                                );
                                            }
                                        }
                                    }
                                } else {
                                    schedule_diverging_slice(
                                        &mut plan_state,
                                        div_raw, rej_text, pref_text, c_lo, c_hi,
                                        2.2, true, InternalMaskPolicy::EntityInternal,
                                    );
                                }
                            } else {
                                schedule_diverging_slice(
                                    &mut plan_state,
                                    div_raw, rej_text, pref_text, c_lo, c_hi,
                                    2.2, true, InternalMaskPolicy::EntityInternal,
                                );
                            }
                        } else {
                            // Partition uncovered spans into maximal contiguous runs aligned with `pending_intervals`.
                            let mut idx = 0usize;
                            while idx < chosen.spans.len() {
                                if amended_span_mask[idx] || promoted_draft_mask[idx] {
                                    idx += 1;
                                    continue;
                                }
                                let seg_lo = idx;
                                while idx < chosen.spans.len() && !amended_span_mask[idx] && !promoted_draft_mask[idx] {
                                    idx += 1;
                                }
                                let seg_hi = idx;
                                let norm_lo = chosen_intervals[seg_lo].2;
                                let norm_hi = chosen_intervals[seg_hi - 1].3;
                                let Some(p_lo) = pending_intervals.iter().position(|&(ps, _, _, _, _)| ps == norm_lo) else { continue };
                                let Some(p_hi) = pending_intervals.iter().position(|&(_, pe, _, _, _)| pe == norm_hi).map(|i| i + 1) else { continue };
                                if p_lo >= p_hi {
                                    continue;
                                }
                                if let Some((div_raw, rej_text, pref_text, rel_lo, rel_hi)) = minimal_diverging_slice(
                                    &chosen.spans[seg_lo..seg_hi],
                                    &pending.tail_spans[p_lo..p_hi],
                                    |sp| normalize_raw_keys(&sp.raw_code).chars().count(),
                                    |(rc, surf, _)| (normalize_raw_keys(rc).chars().count(), surf.as_str()),
                                    true,
                                    self.config.pangu_spacing,
                                ) {
                                    let (c_lo, c_hi) = (seg_lo + rel_lo, seg_lo + rel_hi);
                                    if c_hi - c_lo == 1 {
                                        if let (Some(rej_ch), Some(pref_ch)) = (single_cjk_char(&rej_text), single_cjk_char(&pref_text)) {
                                            let norm_div = normalize_bare_code(&div_raw);
                                            let canon_slot_2 = norm_div.get(..2).unwrap_or("");
                                            if !same_symmetry_group(rej_ch, pref_ch)
                                                && !gate.adapter().violates_short_code_guard(effective_dict, &div_raw, &pref_text)
                                                && (canon_slot_2.is_empty()
                                                    || !gate.adapter().violates_short_code_guard(effective_dict, canon_slot_2, &pref_text))
                                            {
                                                if let Some(exp) = expand_single_char_diverging_window(&chosen.spans, c_lo, Some(rej_ch), &engine.lm, Some(&pack_overlay)) {
                                                    if !(exp.start..exp.end).any(|i| amended_span_mask[i] || promoted_draft_mask[i]) {
                                                        if let Some((canon_2code, exp_pref, _)) = extract_canonical_2code(&chosen.spans[exp.clone()], effective_scheme) {
                                                            let exp_rej = aligned_old_surface_for_range(&exp).unwrap_or_else(|| {
                                                                let mut s = String::with_capacity(exp_pref.len());
                                                                for (ri, sp) in chosen.spans[exp.clone()].iter().enumerate() {
                                                                    if exp.start + ri == c_lo { s.push_str(&rej_text); } else { s.push_str(&sp.surface); }
                                                                }
                                                                s
                                                            });
                                                            schedule_diverging_slice(
                                                                &mut plan_state,
                                                                canon_2code, exp_rej, exp_pref, exp.start, exp.end,
                                                                2.2, false, InternalMaskPolicy::EntityInternal,
                                                            );
                                                        }
                                                    }
                                                }
                                            }
                                        } else {
                                            schedule_diverging_slice(
                                                &mut plan_state,
                                                div_raw, rej_text, pref_text, c_lo, c_hi,
                                                2.2, true, InternalMaskPolicy::EntityInternal,
                                            );
                                        }
                                    } else {
                                        schedule_diverging_slice(
                                            &mut plan_state,
                                            div_raw, rej_text, pref_text, c_lo, c_hi,
                                            2.2, true, InternalMaskPolicy::EntityInternal,
                                        );
                                    }
                                }
                            }
                        }
                    } else if let (Some(old_seq), Some(new_seq)) = (
                        pending_canon_seq.as_ref(),
                        chosen_canon_seq.as_ref(),
                    ) {
                        // Canonical 2-code aligned aux-code retype (e.g. `qygfda` -> `qyogfda`,
                        // `qygfjj` -> `qyogfjjl`): collect all uncovered diverging/expanded windows,
                        // coalesce overlapping windows (R-B7), and construct rejected surfaces strictly
                        // from `old_seq[w_lo..w_hi]` so phantom phrases are never fabricated.
                        let mut raw_windows: Vec<std::ops::Range<usize>> = Vec::new();
                        let mut idx = 0usize;
                        while idx < new_seq.len() {
                            if amended_span_mask[idx]
                                || promoted_draft_mask[idx]
                                || collateral_drift_mask[idx]
                                || old_seq[idx].1 == new_seq[idx].1
                            {
                                idx += 1;
                                continue;
                            }
                            let c_lo = idx;
                            while idx < new_seq.len()
                                && !amended_span_mask[idx]
                                && !promoted_draft_mask[idx]
                                && !collateral_drift_mask[idx]
                                && old_seq[idx].1 != new_seq[idx].1
                            {
                                idx += 1;
                            }
                            let c_hi = idx;
                            // Collateral-drift guard: require explicit user evidence inside `[c_lo..c_hi]`
                            // (changed raw keystrokes or explicit non-Top1 override) before learning.
                            let has_user_evidence = (c_lo..c_hi)
                                .any(|i| span_differs_from_top1[i] || pending_canon_span_raw_changed(i));
                            if !has_user_evidence {
                                continue;
                            }
                            if c_hi - c_lo == 1 {
                                let rej_ch = old_seq[c_lo].1;
                                let pref_ch = new_seq[c_lo].1;
                                let orig_2code = std::str::from_utf8(&old_seq[c_lo].0).unwrap_or("");
                                let mut pref_buf = [0u8; 4];
                                let pref_str = pref_ch.encode_utf8(&mut pref_buf);
                                if !same_symmetry_group(rej_ch, pref_ch)
                                    && !gate.adapter().violates_short_code_guard(effective_dict, orig_2code, pref_str)
                                {
                                    if let Some(exp) = expand_single_char_diverging_window(&chosen.spans, c_lo, Some(rej_ch), &engine.lm, Some(&pack_overlay)) {
                                        let mut exp_lo = exp.start;
                                        let mut exp_hi = exp.end;
                                        while exp_lo < c_lo && collateral_drift_mask[exp_lo] {
                                            exp_lo += 1;
                                        }
                                        while exp_hi > c_lo + 1 && collateral_drift_mask[exp_hi - 1] {
                                            exp_hi -= 1;
                                        }
                                        if exp_hi - exp_lo >= 2
                                            && !(exp_lo..exp_hi).any(|i| {
                                                amended_span_mask[i]
                                                    || promoted_draft_mask[i]
                                                    || collateral_drift_mask[i]
                                            })
                                        {
                                            raw_windows.push(exp_lo..exp_hi);
                                        }
                                    } else if chosen.spans.len() == 1 && !pending.kept_prefix_spans.is_empty() {
                                        if let Some((canon, exp_rej, exp_pref)) = expand_partial_tail_retype(
                                            &pending.kept_prefix_spans, &chosen.spans[0], rej_ch, effective_scheme, &engine.lm, Some(&pack_overlay),
                                        ) {
                                            schedule_diverging_slice(
                                                &mut plan_state,
                                                canon, exp_rej, exp_pref, 0, chosen.spans.len(),
                                                2.2, false, InternalMaskPolicy::AllChosenSpans,
                                            );
                                        }
                                    }
                                }
                            } else {
                                raw_windows.push(c_lo..c_hi);
                            }
                        }

                        // Coalesce overlapping or identical windows (`next.start < cur.end`).
                        raw_windows.sort_by_key(|r| (r.start, r.end));
                        let mut merged_windows: Vec<std::ops::Range<usize>> = Vec::with_capacity(raw_windows.len());
                        for w in raw_windows {
                            if let Some(last) = merged_windows.last_mut() {
                                if w.start < last.end {
                                    let merged_end = last.end.max(w.end);
                                    if merged_end - last.start <= 6 {
                                        last.end = merged_end;
                                        continue;
                                    }
                                }
                            }
                            merged_windows.push(w);
                        }

                        for win in merged_windows {
                            if (win.start..win.end).any(|i| {
                                amended_span_mask[i]
                                    || promoted_draft_mask[i]
                                    || collateral_drift_mask[i]
                            }) {
                                continue;
                            }
                            if let Some((canon_2code, pref_text, _)) = extract_canonical_2code(&chosen.spans[win.clone()], effective_scheme) {
                                let rej_text: String = old_seq[win.clone()].iter().map(|(_, ch)| *ch).collect();
                                schedule_diverging_slice(
                                    &mut plan_state,
                                    canon_2code, rej_text, pref_text, win.start, win.end,
                                    2.2, false, InternalMaskPolicy::EntityInternal,
                                );
                            }
                        }
                    }
                }

                // 3. Regular per-span habits through `LearningWriteGate`, respecting `amended_span_mask`
                //    AND skipping internal spans of multi-char `personal_entities` (B2 & B12 fix).
                for (span_idx, slice_idx_opt, rec, _) in &records {
                    if !rec.is_active_override { continue; }
                    if amended_span_mask.get(*span_idx).copied().unwrap_or(false) { continue; }
                    if plan_state.entity_internal_skip_mask.get(*span_idx).copied().unwrap_or(false) { continue; }
                    let next_cjk = chosen
                        .spans
                        .get(*span_idx + 1)
                        .and_then(|sp| sp.surface.chars().next().filter(|&c| is_cjk_char(c)));
                    let span_actions = gate.plan_span_override_with_next(rec, next_cjk);
                    if !span_actions.is_empty() {
                        let owner = match *slice_idx_opt {
                            Some(s_idx) => UndoOwner::PerSpan(s_idx),
                            None => {
                                let slot = plan_state.scoped_slot_ends.len();
                                plan_state.scoped_slot_ends.push(total_slices);
                                UndoOwner::ScopedSlot(slot)
                            }
                        };
                        for act in span_actions {
                            plan_state.batch_actions.push(act);
                            plan_state.batch_owners.push(owner);
                        }
                    }
                }

                // 4. Stage a NEW 2-code re-indexed draft phrase when committing a standalone 2..=6-char OOV entity
                //    disambiguated with at least one 3/4-code (e.g. 3322 `mzktccqnsw` -> 2222 `mztcqnsw`) OR
                //    explicitly amended via Wave-2 Smart Amend (`patches_for_this` without full-span Step-1 write).
                //    B5: Respect full-commit and Step-1b symmetry vetoes, pass competing baseline/pending/amend surfaces,
                //    and execute strictly as `DraftWriteMode::StageOnly` so Step 4 can NEVER increment or promote
                //    an existing active draft under the store write lock.
                let step4_amend_info = amend_pre_surface_for_range(0..chosen.spans.len());
                let step4_full_amended = applied_amends
                    .iter()
                    .any(|(acc, _)| acc.covered_range.start == 0 && acc.covered_range.end == chosen.spans.len());
                let step4_allowed_by_amend = if step4_amend_info.is_some() {
                    !step4_full_amended
                } else {
                    !amended_span_mask.iter().any(|&m| m)
                };
                if !full_override_sym_only
                    && !full_pending_sym_only
                    && step4_allowed_by_amend
                    && !promoted_draft_mask.iter().any(|&m| m)
                {
                    if let Some((canon_2code, surf, had_long_code)) = extract_canonical_2code(&chosen.spans, effective_scheme) {
                        if (had_long_code || step4_amend_info.is_some())
                            && !symmetry_vetoed_drafts.iter().any(|(c, s)| c == &canon_2code && s == &surf)
                            && !plan_state.handled_drafts.iter().any(|(c, s)| c == &canon_2code && s == &surf)
                            && !plan_state.recorded_positive_entities.iter().any(|(c, s, _)| c == &canon_2code && s == &surf)
                        {
                            let surf_chars: Vec<char> = surf.chars().collect();
                            let boundary_is_function = surf_chars.first().is_some_and(|&c| tiger_store::is_function_cjk_char(c))
                                || surf_chars.last().is_some_and(|&c| tiger_store::is_function_cjk_char(c));
                            let has_oov_transition = chosen.spans[1..].iter().any(|sp| sp.lm_score < -6.5);
                            if !boundary_is_function
                                && has_oov_transition
                                && !engine.lm.is_partitionable_known_phrase(&surf_chars, Some(&pack_overlay))
                            {
                                let mut step4_competing: Vec<&str> = Vec::with_capacity(3);
                                if effective_is_override && !baseline_simplified_text.is_empty() {
                                    step4_competing.push(baseline_simplified_text.as_str());
                                }
                                if let Some(p) = matched_pending {
                                    if !p.tail_text.is_empty() {
                                        step4_competing.push(p.tail_text.as_str());
                                    }
                                }
                                if let Some((ref pre_amend, _)) = step4_amend_info {
                                    step4_competing.push(pre_amend.as_str());
                                }
                                let step4_jump = step4_amend_info
                                    .as_ref()
                                    .and_then(|(_, g)| *g)
                                    .map(|g| (g + 0.65).clamp(1.0, 5.5));
                                let d_actions = gate.plan_draft_or_promote_against(
                                    &canon_2code, &surf, &step4_competing, step4_jump, regime_tag, DraftWriteMode::StageOnly,
                                );
                                if !d_actions.is_empty() {
                                    let slot = plan_state.scoped_slot_ends.len();
                                    plan_state.scoped_slot_ends.push(total_slices);
                                    for act in d_actions {
                                        plan_state.batch_actions.push(act);
                                        plan_state.batch_owners.push(UndoOwner::ScopedSlot(slot));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // B3: Stably sort planned actions by ascending undo boundary `(span_hi, is_scoped, owner_id, orig_idx)`
            // BEFORE executing the store batch so forward execution order is ALWAYS the exact
            // reverse of right-to-left Backspace rollback order across partial and complete deletions.
            let mut order: Vec<usize> = (0..plan_state.batch_actions.len()).collect();
            order.sort_by_key(|&orig_idx| match plan_state.batch_owners[orig_idx] {
                UndoOwner::PerSpan(s_idx) => (s_idx + 1, 0u8, s_idx, orig_idx),
                UndoOwner::ScopedSlot(slot) => (plan_state.scoped_slot_ends[slot], 1u8, slot, orig_idx),
            });
            let mut action_slots: Vec<Option<LearningBatchAction>> =
                plan_state.batch_actions.into_iter().map(Some).collect();
            let mut ordered_actions = Vec::with_capacity(order.len());
            let mut ordered_owners = Vec::with_capacity(order.len());
            for orig_idx in order {
                if let Some(act) = action_slots[orig_idx].take() {
                    ordered_actions.push(act);
                    ordered_owners.push(plan_state.batch_owners[orig_idx]);
                }
            }

            // M2: Execute tick advancement + Steps 1..4 atomically under ONE `write_order` lock,
            // ONE logical `commit_tick`, ONE wall-clock timestamp, and ONE SQLite transaction.
            let batch = LearningCommitBatch {
                advance_tick: true,
                actions: ordered_actions,
            };
            let (_commit_tick, mut per_action_undos) =
                engine.store.apply_learning_commit_batch_detailed(&batch, half_life_ticks);
            let mut scoped_buckets = vec![CommitUndoOps::default(); plan_state.scoped_slot_ends.len()];
            for (owner, u_ops) in ordered_owners.into_iter().zip(per_action_undos.iter_mut()) {
                if u_ops.is_empty() {
                    continue;
                }
                match owner {
                    UndoOwner::PerSpan(s_idx) => extend_undo(&mut per_span_undo[s_idx], u_ops),
                    UndoOwner::ScopedSlot(slot) => extend_undo(&mut scoped_buckets[slot], u_ops),
                }
            }
            let mut scoped_order: Vec<usize> = (0..plan_state.scoped_slot_ends.len()).collect();
            scoped_order.sort_by_key(|&slot| (plan_state.scoped_slot_ends[slot], slot));
            for slot in scoped_order {
                let ops = std::mem::take(&mut scoped_buckets[slot]);
                if !ops.is_empty() {
                    scoped_slice_undo.push((plan_state.scoped_slot_ends[slot], ops));
                }
            }
        }

        let convert_trad = self.config.enable_post_filters && self.config.traditional_output;
        let history_len_before = self.committed_history.len();
        let mut committed_slices = Vec::with_capacity(chosen.spans.len());
        if chosen.spans.is_empty() {
            append_with_pangu(&mut self.committed_history, &chosen.text, self.config.pangu_spacing);
        } else {
            for sp in chosen.spans.iter().filter(|sp| !sp.surface.is_empty()) {
                let display = if convert_trad { crate::filter::simplified_to_traditional(&sp.surface) } else { sp.surface.clone() };
                let pre_pangu_start = self.committed_history.len();
                if self.config.pangu_spacing {
                    if let (Some(l), Some(r)) = (self.committed_history.chars().last(), display.chars().next()) {
                        if needs_pangu_space(l, r) { self.committed_history.push(' '); }
                    }
                }
                let hist_byte_start = self.committed_history.len();
                self.committed_history.push_str(&display);
                let hist_byte_end = self.committed_history.len();
                committed_slices.push(CommittedSpanSlice {
                    pre_pangu_start, hist_byte_start, hist_byte_end, raw_code: sp.raw_code.clone(), surface: sp.surface.clone(), kind: sp.kind,
                });
            }
        }
        let committed_chunk = self.committed_history[history_len_before..].to_string();
        if chosen.text.chars().any(|c| matches!(c, '“' | '”' | '‘' | '’')) {
            self.punct.sync_from_history(&self.committed_history);
        }

        self.last_commit = (!committed_slices.is_empty()).then(|| {
            let reverted_from_idx = committed_slices.len();
            CommitUndoRecord { history_len_before, spans: committed_slices, per_span_undo, scoped_slice_undo, reverted_from_idx }
        });
        committed_chunk
    }

    fn append_to_history(&mut self, addition: &str) -> String {
        if addition.is_empty() { return String::new(); }
        let prev_len = self.committed_history.len();
        append_with_pangu(&mut self.committed_history, addition, self.config.pangu_spacing);
        self.committed_history[prev_len..].to_string()
    }

    fn trailing_cap_resolved_as_known_word_plus_zh(&self, engine: &Engine, raw: &str, require_tech_for_single_zh: bool) -> bool {
        let Some(summary) = self.cached_trailing_cap else { return false };
        if summary.cap_len <= 1 || summary.cap_len >= raw.chars().count() || !summary.all_tail_complete_zh || summary.zh_span_count == 0 {
            return false;
        }
        let cap_lower: String = raw.chars().take(summary.cap_len).map(|c| c.to_ascii_lowercase()).collect();
        let (pack_overlay, _) = engine.packs.resolve_overlay(&self.config.enabled_packs, engine.dict_for_scheme(self.config.input_scheme));
        let Some(entry) = pack_overlay.lookup_en(&cap_lower).or_else(|| engine.lexicon.exact(&cap_lower)) else { return false };
        if entry.is_tech || entry.surface != cap_lower { return true; }
        let min_zh = if !require_tech_for_single_zh { 1 } else if summary.cap_len >= 5 { 2 } else { 3 };
        summary.zh_span_count >= min_zh
    }

    fn take_or_rebase_pinned_patches(
        &mut self,
        consumed_keys: usize,
        is_partial: bool,
    ) -> Vec<PinnedPatch> {
        let all = std::mem::take(&mut self.pinned_patches);
        self.amend_state = AmendState::Normal;
        self.pending_aux2_resolve = None;
        self.pending_unpolled_aux2_hold = None;
        self.last_closed_by_aux2 = None;
        self.amend_warning = None;
        if !is_partial {
            return all;
        }
        let mut for_this = Vec::new();
        let mut kept = Vec::new();
        for mut p in all {
            if p.raw_key_range.end <= consumed_keys {
                for_this.push(p);
            } else if p.raw_key_range.start >= consumed_keys {
                p.raw_key_range = (p.raw_key_range.start - consumed_keys)..(p.raw_key_range.end - consumed_keys);
                p.constraint.raw_start -= consumed_keys;
                p.constraint.raw_end -= consumed_keys;
                if let Some(ref mut cm) = p.cascade_merge {
                    if cm.merged_raw_range.start >= consumed_keys {
                        cm.merged_raw_range =
                            (cm.merged_raw_range.start - consumed_keys)..(cm.merged_raw_range.end - consumed_keys);
                    } else {
                        p.cascade_merge = None;
                    }
                }
                kept.push(p);
            }
        }
        self.pinned_patches = kept;
        for_this
    }

    fn detect_base_used_two_code(
        &self,
        decoded: &DecodeOutput,
        full_cache: Option<&IncrementalDecodeCache>,
    ) -> bool {
        let active_cache = full_cache.unwrap_or(&self.decode_cache);
        if active_cache.used_two_code_pass() {
            return true;
        }
        decoded.candidates.first().is_some_and(|c| {
            let mut zh_count = 0usize;
            let mut all_two = true;
            for sp in &c.spans {
                if is_cjk_tiger_span_kind(sp.kind) {
                    zh_count += 1;
                    if sp.raw_code.len() != 2 {
                        all_two = false;
                        break;
                    }
                }
            }
            zh_count >= 2 && all_two
        })
    }

    fn resolve_pending_aux2_inner(
        &mut self,
        engine: &Engine,
        cancel_token: Option<NeuralCancelToken<'_>>,
        full_cache: Option<&mut IncrementalDecodeCache>,
        allow_hold_state: bool,
    ) -> Aux2ResolveStatus {
        let Some(mut p_aux2) = self.pending_aux2_resolve.clone() else {
            return Aux2ResolveStatus::Applied(None);
        };
        let model_hist = model_history_cow(&self.committed_history, &self.config);
        let scratch = match full_cache {
            Some(ext) => ext.neural_scratch_mut(),
            None => self.decode_cache.neural_scratch_mut(),
        };
        if plan_b_stage2_rerank(
            &mut p_aux2.shortlist,
            &p_aux2.base_text,
            &model_hist,
            &engine.lm,
            scratch,
            cancel_token,
        )
        .is_none()
        {
            return Aux2ResolveStatus::Cancelled;
        }
        let mut cascade_meta: Option<Aux2CascadeMeta> = None;
        if let Some(winner) = p_aux2.shortlist.first() {
            // P0-1 & R2-P0-1: Re-validate MohuZrm Layer-2 safety guard on the final Stage-2 winner.
            // Only defer into `CapsuleAux2Hold` when `allow_hold_state` is set AND the composition
            // length is unchanged; otherwise apply the safe `aux1` default cleanly.
            if should_trigger_mohu_layer2_hold(p_aux2.scheme, p_aux2.aux1_top_span_index, winner) {
                self.pending_aux2_resolve = None;
                self.refined_exact_cache = None;
                let cur_keys: usize = self.atoms.iter().map(|&a| atom_key_count(a)).sum();
                if allow_hold_state && cur_keys == p_aux2.base_decode.active_key_count {
                    let aux2_out = PlanBSearchOutput {
                        total_active_matches: p_aux2.shortlist.len(),
                        shortlist: p_aux2.shortlist,
                        base_text: p_aux2.base_text,
                    };
                    return Aux2ResolveStatus::DeferredHold(Box::new(Aux2HoldOutcome {
                        optimistic_range: p_aux2.optimistic_range,
                        aux_keys: p_aux2.aux_keys,
                        prev_pinned_patches: p_aux2.prev_pinned_patches,
                        aux1: p_aux2.aux1,
                        aux2_char: p_aux2.aux2_char,
                        plan_a: p_aux2.plan_a,
                        aux1_out: p_aux2.aux1_out,
                        aux1_refined: p_aux2.aux1_refined,
                        aux2_out,
                        base_decode: p_aux2.base_decode,
                        base_used_two_code: p_aux2.preserve_two_code_regime,
                    }));
                }
                // Synchronous commit / navigation takeover / carried-over composition: preserve safe aux1 default.
                if let (Some(base_top1), Some(safe_pick)) = (
                    p_aux2.base_decode.candidates.first(),
                    p_aux2.aux1_out.shortlist.first(),
                ) {
                    let (patches, added_range) = build_pinned_patches_with_addition(
                        &p_aux2.prev_pinned_patches,
                        base_top1,
                        &p_aux2.base_decode.candidates,
                        p_aux2.base_decode.active_key_count,
                        safe_pick.raw_range.clone(),
                        safe_pick.target_char,
                        1,
                        p_aux2.preserve_two_code_regime,
                    );
                    self.pinned_patches = patches;
                    cascade_meta = added_range.map(|tr| Aux2CascadeMeta {
                        target_range: tr,
                        base_spans: base_top1.spans.clone(),
                        base_score: base_top1.score,
                        base_neural: p_aux2.base_decode.telemetry.neural_escalated,
                    });
                } else {
                    self.pinned_patches = p_aux2.prev_pinned_patches;
                }
                return Aux2ResolveStatus::Applied(cascade_meta);
            }
            if let Some(base_top1) = p_aux2.base_decode.candidates.first() {
                let (patches, added_range) = build_pinned_patches_with_addition(
                    &p_aux2.prev_pinned_patches,
                    base_top1,
                    &p_aux2.base_decode.candidates,
                    p_aux2.base_decode.active_key_count,
                    winner.raw_range.clone(),
                    winner.target_char,
                    2,
                    p_aux2.preserve_two_code_regime,
                );
                self.pinned_patches = patches;
                cascade_meta = added_range.map(|tr| Aux2CascadeMeta {
                    target_range: tr,
                    base_spans: base_top1.spans.clone(),
                    base_score: base_top1.score,
                    base_neural: p_aux2.base_decode.telemetry.neural_escalated,
                });
            }
        }
        self.pending_aux2_resolve = None;
        self.refined_exact_cache = None;
        Aux2ResolveStatus::Applied(cascade_meta)
    }

    fn apply_aux2_cascade_after_decode(&mut self, meta: Option<Aux2CascadeMeta>, decoded: &DecodeOutput) {
        if let (Some(m), Some(new_top1)) = (meta, decoded.candidates.first()) {
            let fallback_gap = (m.base_neural == decoded.telemetry.neural_escalated)
                .then(|| (m.base_score - new_top1.score).max(0.0));
            attach_cascade_merge(&mut self.pinned_patches, &m.target_range, &m.base_spans, &new_top1.spans, fallback_gap);
        }
    }

    /// P1-7 & R2-P0-2: Centralized pending-aux2 / unpolled-hold resolution + commit decode +
    /// cascade reconciliation for every commit path.
    fn resolve_pending_aux2_and_decode_for_commit(
        &mut self,
        engine: &Engine,
        segments: &[LatticeSegment],
        live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> DecodeOutput {
        let meta = if self.pending_unpolled_aux2_hold.is_some() {
            self.settle_unpolled_aux2_hold_to_safe_default()
        } else if self.pending_aux2_resolve.is_some() {
            match self.resolve_pending_aux2_inner(engine, None, full_cache.as_deref_mut(), false) {
                Aux2ResolveStatus::Applied(m) => m,
                Aux2ResolveStatus::Cancelled | Aux2ResolveStatus::DeferredHold(_) => None,
            }
        } else {
            None
        };
        let decoded = self.decode_segments_for_commit(engine, segments, live_entities, full_cache);
        self.apply_aux2_cascade_after_decode(meta, &decoded);
        decoded
    }

    /// P1-6 & Final-P1-1: Produce a `FastPhrase`-free lattice baseline for amend-mode entry
    /// (`Tab` / `Left`) without overwriting `normal_decoded` or polluting `decode_cache`, so if no
    /// editable span exists (`b<TAB>`, `cx<TAB>`) we return the untouched normal snapshot verbatim.
    fn strip_fast_phrases_for_amend_baseline(
        &self,
        engine: &Engine,
        segments: &[LatticeSegment],
        normal_decoded: &DecodeOutput,
        live_entities: Option<&HashMap<String, f64>>,
    ) -> DecodeOutput {
        let has_fast = normal_decoded
            .candidates
            .iter()
            .any(|c| c.spans.iter().any(|sp| sp.kind == SpanKind::FastPhrase));
        if !has_fast {
            return normal_decoded.clone();
        }
        let mut stripped = normal_decoded.clone();
        stripped
            .candidates
            .retain(|c| !c.spans.iter().any(|sp| sp.kind == SpanKind::FastPhrase));
        if !stripped.candidates.is_empty() {
            return stripped;
        }
        let constraints = self.active_constraints();
        run_lattice_decode_with_fp_opt(
            engine,
            &self.config,
            &self.committed_history,
            segments,
            live_entities,
            None,
            false,
            self.suppress_drafts_for_audit,
            false,
            &constraints,
            None,
        )
    }

    fn handle_normal_tab(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        if self.atoms.is_empty() || !self.config.enable_smart_amend {
            return self.finish_recompute_str(
                engine, live_entities, None, false, "Tab: passthrough (idle or smart amend disabled)", full_cache,
            );
        }
        let t0 = StepTimer::start();
        let aux2_meta = if self.pending_unpolled_aux2_hold.is_some() {
            self.settle_unpolled_aux2_hold_to_safe_default()
        } else if self.pending_aux2_resolve.is_some() {
            match self.resolve_pending_aux2_inner(engine, None, full_cache.as_deref_mut(), false) {
                Aux2ResolveStatus::Applied(m) => m,
                Aux2ResolveStatus::Cancelled | Aux2ResolveStatus::DeferredHold(_) => None,
            }
        } else {
            None
        };
        let parsed = parse_atoms(&self.atoms);
        let normal_decoded = self.decode_segments(engine, &parsed.segments, live_entities, None, full_cache.as_deref_mut());
        self.apply_aux2_cascade_after_decode(aux2_meta, &normal_decoded);
        let eff_mode = resolve_effective_mode(&parsed, &normal_decoded);
        let dict = engine.dict_for_scheme(self.config.input_scheme);
        let scheme = dict.scheme();
        if eff_mode != InputMode::DualTrack {
            let elapsed_us = t0.elapsed_us();
            self.last_decode_us = elapsed_us;
            self.last_event_note = "Tab: ignored in active special input mode".to_string();
            return self.build_paged_snapshot(
                parsed, normal_decoded, elapsed_us, None, Stage1CachePolicy::Clear, false, scheme,
                engine.store.override_revision(),
            );
        }
        let amend_base = self.strip_fast_phrases_for_amend_baseline(
            engine, &parsed.segments, &normal_decoded, live_entities,
        );
        let base_used_two_code = self.detect_base_used_two_code(&amend_base, full_cache.as_deref());
        let (pack_overlay, _) = engine.packs.resolve_overlay(&self.config.enabled_packs, dict);
        let model_hist = model_history_cow(&self.committed_history, &self.config);
        let pinned_ranges = self.pinned_ranges();
        let plan_a = compute_plan_a_suspects(
            &amend_base.candidates,
            amend_base.active_key_count,
            &pinned_ranges,
            scheme,
            dict,
            &engine.lm,
            &model_hist,
            &pack_overlay,
        );
        let Some(&focus_idx) = plan_a.ranked_suspects.first() else {
            // Final-P1-1: Never enter amend mode and never return a FastPhrase-stripped fake
            // snapshot when no editable span exists — preserve the exact Normal candidates so
            // displayed items and subsequent digit selections stay 100% consistent.
            let elapsed_us = t0.elapsed_us();
            self.last_decode_us = elapsed_us;
            self.amend_warning = Some("无可补码字位".to_string());
            self.last_event_note = "Tab: 无可补码字位".to_string();
            return self.build_paged_snapshot(
                parsed, normal_decoded, elapsed_us, None, Stage1CachePolicy::Clear, false, scheme,
                engine.store.override_revision(),
            );
        };
        let char_cands = amend_base
            .candidates
            .first()
            .map(|top1| {
                build_focused_span_candidates(
                    top1, focus_idx, "", false, &plan_a, &self.config, scheme, dict,
                    &engine.lm, &engine.store, &model_hist, &pack_overlay,
                )
            })
            .unwrap_or_default();
        self.page_index = 0;
        self.amend_state = AmendState::SlotEmpty {
            focus_span_index: focus_idx,
            plan_a,
            char_cands,
            base_decode: amend_base,
            base_used_two_code,
        };
        self.last_event_note = format!("Tab: opened amend slot (suspect span {focus_idx})");
        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
    }

    fn handle_normal_left(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        if self.atoms.is_empty() || !self.config.enable_smart_amend {
            return self.finish_recompute_str(
                engine, live_entities, None, false, "Left: passthrough (idle or smart amend disabled)", full_cache,
            );
        }
        let t0 = StepTimer::start();
        let aux2_meta = if self.pending_unpolled_aux2_hold.is_some() {
            self.settle_unpolled_aux2_hold_to_safe_default()
        } else if self.pending_aux2_resolve.is_some() {
            match self.resolve_pending_aux2_inner(engine, None, full_cache.as_deref_mut(), false) {
                Aux2ResolveStatus::Applied(m) => m,
                Aux2ResolveStatus::Cancelled | Aux2ResolveStatus::DeferredHold(_) => None,
            }
        } else {
            None
        };
        let parsed = parse_atoms(&self.atoms);
        let normal_decoded = self.decode_segments(engine, &parsed.segments, live_entities, None, full_cache.as_deref_mut());
        self.apply_aux2_cascade_after_decode(aux2_meta, &normal_decoded);
        let eff_mode = resolve_effective_mode(&parsed, &normal_decoded);
        let dict = engine.dict_for_scheme(self.config.input_scheme);
        let scheme = dict.scheme();
        if eff_mode != InputMode::DualTrack {
            let elapsed_us = t0.elapsed_us();
            self.last_decode_us = elapsed_us;
            self.last_event_note = "Left: ignored in current input mode".to_string();
            return self.build_paged_snapshot(
                parsed, normal_decoded, elapsed_us, None, Stage1CachePolicy::Clear, false, scheme,
                engine.store.override_revision(),
            );
        }
        let amend_base = self.strip_fast_phrases_for_amend_baseline(
            engine, &parsed.segments, &normal_decoded, live_entities,
        );
        let top_span_len = amend_base.candidates.first().map_or(0, |c| c.spans.len());
        if top_span_len == 0 {
            let elapsed_us = t0.elapsed_us();
            self.last_decode_us = elapsed_us;
            self.last_event_note = "Left: ignored in current input mode".to_string();
            return self.build_paged_snapshot(
                parsed, normal_decoded, elapsed_us, None, Stage1CachePolicy::Clear, false, scheme,
                engine.store.override_revision(),
            );
        }
        let base_used_two_code = self.detect_base_used_two_code(&amend_base, full_cache.as_deref());
        let (pack_overlay, _) = engine.packs.resolve_overlay(&self.config.enabled_packs, dict);
        let model_hist = model_history_cow(&self.committed_history, &self.config);
        let pinned_ranges = self.pinned_ranges();
        let plan_a = compute_plan_a_suspects(
            &amend_base.candidates,
            amend_base.active_key_count,
            &pinned_ranges,
            scheme,
            dict,
            &engine.lm,
            &model_hist,
            &pack_overlay,
        );
        let focus_idx = top_span_len - 1;
        let char_cands = build_focused_span_candidates(
            &amend_base.candidates[0], focus_idx, "", true, &plan_a, &self.config, scheme, dict,
            &engine.lm, &engine.store, &model_hist, &pack_overlay,
        );
        self.page_index = 0;
        self.amend_state = AmendState::LockedFocus {
            focus_span_index: focus_idx,
            locked_aux: String::new(),
            plan_a,
            char_cands,
            base_decode: amend_base,
            base_used_two_code,
        };
        self.last_event_note = format!("Left: locked focus on span {focus_idx}");
        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
    }

    #[allow(clippy::too_many_arguments)]
    fn pin_and_return_normal(
        &mut self,
        engine: &Engine,
        base_decode: &DecodeOutput,
        target_raw_range: Range<usize>,
        preferred_char: char,
        aux_len: u8,
        aux_keys: &str,
        preserve_two_code_regime: bool,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
        note: String,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let Some(base_top1) = base_decode.candidates.first() else {
            self.amend_state = AmendState::Normal;
            self.page_index = 0;
            return self.finish_recompute(engine, live_entities, cancel_token, defer_neural_on_preedit, note, full_cache);
        };
        let scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        if engine.store.has_candidate_overrides() {
            let ivs = compute_span_key_intervals(&base_top1.spans);
            if let Some(sp_idx) = ivs.iter().position(|iv| *iv == target_raw_range) {
                let full_code_owned = (!aux_keys.is_empty())
                    .then(|| format!("{}{}", base_top1.spans[sp_idx].raw_code, aux_keys));
                let aux_ov = full_code_owned.as_deref().map(|fc| (sp_idx, fc));
                if crate::amend::is_amend_replacement_hidden(
                    &engine.store,
                    scheme,
                    &base_top1.spans,
                    &[(sp_idx, preferred_char)],
                    aux_ov,
                    self.config.pangu_spacing,
                ) {
                    self.amend_warning = Some("该候选已被隐藏".to_string());
                    self.amend_state = AmendState::Normal;
                    self.page_index = 0;
                    return self.finish_recompute(
                        engine,
                        live_entities,
                        cancel_token,
                        defer_neural_on_preedit,
                        "Amend: hidden replacement blocked".to_string(),
                        full_cache,
                    );
                }
            }
        }
        let (patches, added_range) = build_pinned_patches_with_addition(
            &self.pinned_patches,
            base_top1,
            &base_decode.candidates,
            base_decode.active_key_count,
            target_raw_range,
            preferred_char,
            aux_len,
            preserve_two_code_regime,
        );
        self.pinned_patches = patches;
        self.pending_aux2_resolve = None;
        self.amend_state = AmendState::Normal;
        self.page_index = 0;
        let snap = self.finish_recompute(engine, live_entities, cancel_token, defer_neural_on_preedit, note, full_cache);
        if let (Some(ref tr), Some(new_top1)) = (added_range, snap.candidates.first()) {
            let fallback_gap = (base_decode.telemetry.neural_escalated == self.last_step_telemetry.neural_escalated)
                .then(|| (base_top1.score - new_top1.score).max(0.0));
            attach_cascade_merge(&mut self.pinned_patches, tr, &base_top1.spans, &new_top1.spans, fallback_gap);
        }
        snap
    }

    #[allow(clippy::too_many_arguments)]
    fn pin_and_open_next_slot(
        &mut self,
        engine: &Engine,
        base_decode: &DecodeOutput,
        target_raw_range: Range<usize>,
        preferred_char: char,
        aux_len: u8,
        aux_keys: &str,
        preserve_two_code_regime: bool,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let t0 = StepTimer::start();
        if let Some(base_top1) = base_decode.candidates.first() {
            let scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
            if engine.store.has_candidate_overrides() {
                let ivs = compute_span_key_intervals(&base_top1.spans);
                if let Some(sp_idx) = ivs.iter().position(|iv| *iv == target_raw_range) {
                    let full_code_owned = (!aux_keys.is_empty())
                        .then(|| format!("{}{}", base_top1.spans[sp_idx].raw_code, aux_keys));
                    let aux_ov = full_code_owned.as_deref().map(|fc| (sp_idx, fc));
                    if crate::amend::is_amend_replacement_hidden(
                        &engine.store,
                        scheme,
                        &base_top1.spans,
                        &[(sp_idx, preferred_char)],
                        aux_ov,
                        self.config.pangu_spacing,
                    ) {
                        self.amend_warning = Some("该候选已被隐藏".to_string());
                        self.amend_state = AmendState::Normal;
                        self.page_index = 0;
                        return self.finish_recompute_str(
                            engine,
                            live_entities,
                            cancel_token,
                            defer_neural_on_preedit,
                            "Amend: hidden replacement blocked",
                            full_cache,
                        );
                    }
                }
            }
            let (patches, added_range) = build_pinned_patches_with_addition(
                &self.pinned_patches,
                base_top1,
                &base_decode.candidates,
                base_decode.active_key_count,
                target_raw_range,
                preferred_char,
                aux_len,
                preserve_two_code_regime,
            );
            self.pinned_patches = patches;
            self.pending_aux2_resolve = None;
            self.last_closed_by_aux2 = None;
            self.amend_state = AmendState::Normal;
            self.page_index = 0;

            let parsed = parse_atoms(&self.atoms);
            let eff_cancel = if defer_neural_on_preedit && engine.has_neural() {
                Some(skip_neural_token())
            } else {
                cancel_token
            };
            let new_decoded = self.decode_segments_with_mode(
                engine, &parsed.segments, live_entities, eff_cancel, false, full_cache.as_deref_mut(),
            );
            if let (Some(ref tr), Some(new_top1)) = (added_range, new_decoded.candidates.first()) {
                let fallback_gap = (base_decode.telemetry.neural_escalated == new_decoded.telemetry.neural_escalated)
                    .then(|| (base_top1.score - new_top1.score).max(0.0));
                attach_cascade_merge(&mut self.pinned_patches, tr, &base_top1.spans, &new_top1.spans, fallback_gap);
            }
            let dict = engine.dict_for_scheme(self.config.input_scheme);
            let scheme = dict.scheme();
            let (pack_overlay, _) = engine.packs.resolve_overlay(&self.config.enabled_packs, dict);
            let model_hist = model_history_cow(&self.committed_history, &self.config);
            let pinned_ranges = self.pinned_ranges();
            let plan_a = compute_plan_a_suspects(
                &new_decoded.candidates,
                new_decoded.active_key_count,
                &pinned_ranges,
                scheme,
                dict,
                &engine.lm,
                &model_hist,
                &pack_overlay,
            );
            let new_used_two = self.detect_base_used_two_code(&new_decoded, full_cache.as_deref());
            if let Some(&next_idx) = plan_a.ranked_suspects.first() {
                let char_cands = new_decoded
                    .candidates
                    .first()
                    .map(|top1| {
                        build_focused_span_candidates(
                            top1, next_idx, "", false, &plan_a, &self.config, scheme, dict,
                            &engine.lm, &engine.store, &model_hist, &pack_overlay,
                        )
                    })
                    .unwrap_or_default();
                self.amend_state = AmendState::SlotEmpty {
                    focus_span_index: next_idx,
                    plan_a,
                    char_cands,
                    base_decode: new_decoded,
                    base_used_two_code: new_used_two,
                };
                self.last_event_note = format!("Tab: pinned '{preferred_char}' & opened next amend slot (span {next_idx})");
                return self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine);
            }
            let elapsed_us = t0.elapsed_us();
            self.last_decode_us = elapsed_us;
            self.amend_warning = Some("无可补码字位".to_string());
            self.last_event_note = format!("Tab: pinned '{preferred_char}'; no remaining editable spans");
            let should_defer = defer_neural_on_preedit && engine.has_neural();
            let policy = if should_defer { Stage1CachePolicy::StoreDeferred } else { Stage1CachePolicy::Clear };
            return self.build_paged_snapshot(
                parsed, new_decoded, elapsed_us, None, policy, should_defer, scheme,
                engine.store.override_revision(),
            );
        }
        self.amend_state = AmendState::Normal;
        self.page_index = 0;
        self.finish_recompute_str(engine, live_entities, cancel_token, defer_neural_on_preedit, "Tab: returned to Normal", full_cache)
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_from_amend_with_optional_pin(
        &mut self,
        engine: &Engine,
        base_decode: &DecodeOutput,
        optional_pin: Option<(Range<usize>, char, u8, String, bool)>,
        expected_preview: Option<(&str, Option<(usize, char)>)>,
        punct_char: Option<char>,
        live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        if engine.store.has_candidate_overrides() {
            let blocked = optional_pin.as_ref().is_some_and(|(tr, ch, _, aux_keys, _)| {
                base_decode.candidates.first().is_some_and(|base_top1| {
                    compute_span_key_intervals(&base_top1.spans)
                        .iter()
                        .position(|iv| iv == tr)
                        .is_some_and(|sp_idx| {
                            let full_code_owned = (!aux_keys.is_empty())
                                .then(|| format!("{}{}", base_top1.spans[sp_idx].raw_code, aux_keys));
                            let aux_ov = full_code_owned.as_deref().map(|fc| (sp_idx, fc));
                            let mut edits = Vec::with_capacity(2);
                            edits.push((sp_idx, *ch));
                            if let Some((_, Some((nb_idx, nb_ch)))) = expected_preview {
                                if nb_idx != sp_idx {
                                    edits.push((nb_idx, nb_ch));
                                }
                            }
                            crate::amend::is_amend_replacement_hidden(
                                &engine.store,
                                scheme,
                                &base_top1.spans,
                                &edits,
                                aux_ov,
                                self.config.pangu_spacing,
                            )
                        })
                })
            });
            if blocked {
                self.amend_warning = Some("该候选已被隐藏".to_string());
                self.amend_state = AmendState::Normal;
                self.pending_aux2_resolve = None;
                self.pending_unpolled_aux2_hold = None;
                self.last_closed_by_aux2 = None;
                self.page_index = 0;
                return self.finish_recompute(
                    engine,
                    live_entities,
                    None,
                    false,
                    "Amend: hidden commit blocked".to_string(),
                    full_cache,
                );
            }
        }
        let pin_info_for_wysiwyg = optional_pin.as_ref().map(|(tr, ch, _, _, preserve_2c)| (tr.clone(), *ch, *preserve_2c));
        let added_for_cascade = if let (Some(base_top1), Some((tr, ch, aux_len, _, preserve_2c))) =
            (base_decode.candidates.first(), optional_pin)
        {
            let (patches, added_range) = build_pinned_patches_with_addition(
                &self.pinned_patches,
                base_top1,
                &base_decode.candidates,
                base_decode.active_key_count,
                tr,
                ch,
                aux_len,
                preserve_2c,
            );
            self.pinned_patches = patches;
            added_range.map(|r| (r, base_top1.spans.clone(), base_top1.score, base_decode.telemetry.neural_escalated))
        } else {
            None
        };
        self.amend_state = AmendState::Normal;
        self.pending_aux2_resolve = None;
        self.pending_unpolled_aux2_hold = None;
        self.last_closed_by_aux2 = None;
        self.page_index = 0;

        let parsed = parse_atoms(&self.atoms);
        // R2-P1-2: Always suppress FastPhrase injection during amend-mode commits (including 0-match
        // / no-pin commits like `zj<TAB>x<SPC>`) so the committed surface never reverts to a
        // FastPhrase that was stripped from the amend baseline.
        let constraints = self.active_constraints();
        let target_cache: &mut IncrementalDecodeCache = match full_cache.as_deref_mut() {
            Some(ext) => ext,
            None => &mut self.decode_cache,
        };
        let mut decoded = run_lattice_decode_with_fp_opt(
            engine,
            &self.config,
            &self.committed_history,
            &parsed.segments,
            live_entities,
            None,
            false,
            self.suppress_drafts_for_audit,
            false,
            &constraints,
            Some(target_cache),
        );
        self.reconcile_surviving_patches(&decoded);
        // P1-1 & R2-P0-1: Guarantee direct Space/punct commit from CapsuleAux1/CapsuleAux2Hold
        // matches the displayed preview sentence verbatim (WYSIWYG), strictly requiring full-key
        // consumption so a partial prefix can never be promoted and discard trailing keys.
        if let Some((want_text, cascade_nb)) = expected_preview {
            let cand_simp_text = |c: &CandidateView| -> String {
                let mut s = String::with_capacity(c.text.len());
                for sp in c.spans.iter().filter(|sp| !sp.surface.is_empty()) {
                    append_with_pangu(&mut s, &sp.surface, self.config.pangu_spacing);
                }
                s
            };
            let full_matches = |c: &CandidateView| -> bool {
                c.consumed_keys == decoded.active_key_count && cand_simp_text(c) == want_text
            };
            let matches_top = decoded.candidates.first().is_some_and(full_matches);
            if !matches_top {
                if let Some(hit_idx) = decoded.candidates.iter().position(full_matches) {
                    let chosen = decoded.candidates.remove(hit_idx);
                    decoded.candidates.insert(0, chosen);
                } else if let Some(base_top1) = base_decode.candidates.first() {
                    if base_decode.active_key_count == decoded.active_key_count {
                        let base_ivs = compute_span_key_intervals(&base_top1.spans);
                        let preserve_2c = pin_info_for_wysiwyg.as_ref().is_some_and(|(_, _, p)| *p);
                        let mut exact_constraints = self.active_constraints();
                        for (idx, sp) in base_top1.spans.iter().enumerate() {
                            let Some(iv) = base_ivs.get(idx) else { continue };
                            if exact_constraints.iter().any(|c| c.raw_start < iv.end && c.raw_end > iv.start) {
                                continue;
                            }
                            if is_cjk_tiger_span_kind(sp.kind) && single_cjk_char(&sp.surface).is_some() {
                                let surf = match cascade_nb {
                                    Some((nb_idx, nb_ch)) if nb_idx == idx => nb_ch.to_string(),
                                    _ => sp.surface.clone(),
                                };
                                exact_constraints.push(SpanAuxConstraint {
                                    raw_start: iv.start,
                                    raw_end: iv.end,
                                    kind: ConstraintKind::ExactSurface { surface: surf },
                                    preserve_two_code_regime: preserve_2c,
                                });
                            }
                        }
                        let anchored = run_lattice_decode_with_fp_opt(
                            engine,
                            &self.config,
                            &self.committed_history,
                            &parsed.segments,
                            live_entities,
                            None,
                            false,
                            self.suppress_drafts_for_audit,
                            false,
                            &exact_constraints,
                            None,
                        );
                        if anchored.candidates.first().is_some_and(|c| {
                            c.consumed_keys == anchored.active_key_count && cand_simp_text(c) == want_text
                        }) {
                            decoded = anchored;
                        }
                    }
                }
            }
        }
        if let (Some((ref tr, ref base_spans, base_score, base_nn)), Some(new_top1)) = (added_for_cascade, decoded.candidates.first()) {
            let fallback_gap = (base_nn == decoded.telemetry.neural_escalated)
                .then(|| (base_score - new_top1.score).max(0.0));
            attach_cascade_merge(&mut self.pinned_patches, tr, base_spans, &new_top1.spans, fallback_gap);
        }
        if let Some(pch) = punct_char {
            self.commit_current_and_punct(engine, &decoded, &parsed, pch, live_entities, full_cache)
        } else {
            self.clear_preedit_buffers_with_cache(full_cache.as_deref_mut());
            if !decoded.candidates.is_empty() {
                let chunk = self.record_and_commit_candidate(
                    engine, &decoded.candidates, 0, &decoded.telemetry.fallback_genuine_scores, false,
                );
                if chunk.is_empty() {
                    self.last_committed = None;
                    self.last_event_note = "Space: cancelled empty span".to_string();
                } else {
                    self.last_committed = Some(chunk.clone());
                    self.last_event_note = format!("Space: committed amended #1 \"{chunk}\"");
                }
            } else {
                self.clear_amend_state_and_patches();
                self.clear_pending_amends_and_bump_comp();
            }
            self.recompute_and_snapshot_with_options(engine, live_entities, None, false, full_cache)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_amend_mode_key(
        &mut self,
        engine: &Engine,
        action: KeyAction,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
        client_saw_stage1_only: bool,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let t0 = StepTimer::start();
        let parsed = parse_atoms(&self.atoms);
        let dict = engine.dict_for_scheme(self.config.input_scheme);
        let scheme = dict.scheme();
        let (pack_overlay, _) = engine.packs.resolve_overlay(&self.config.enabled_packs, dict);
        let model_hist = model_history_cow(&self.committed_history, &self.config).into_owned();
        let ps = self.config.page_size.max(1);

        // Normalize paging keys ('-' / '=') and control chars inside amend states so they never commit punct.
        let norm_action = match action {
            KeyAction::Char { ch: '-' } => KeyAction::PagePrev,
            KeyAction::Char { ch: '=' } => KeyAction::PageNext,
            KeyAction::Char { ch: '\u{001b}' } => KeyAction::Escape,
            KeyAction::Char { ch: '\u{0008}' | '⌫' } => KeyAction::Backspace,
            KeyAction::Char { ch: ' ' } => KeyAction::Space,
            KeyAction::Char { ch } if ('1'..='9').contains(&ch) => {
                KeyAction::SelectCandidate { index: (ch as u8 - b'0') as usize }
            }
            other => other,
        };

        // Guard illegal/undefined characters in ALL amend states (never leak to handle_printable_char).
        if let KeyAction::Char { ch } = norm_action {
            if ch.is_ascii_uppercase() || matches!(ch, '0' | '\'' | '`' | '/') {
                self.amend_warning = Some("补码态仅支持小写辅码、1-9 选字或 Space 上屏".to_string());
                self.last_event_note = format!("Amend: ignored '{ch}'");
                return self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine);
            }
        }

        let state = std::mem::take(&mut self.amend_state);
        match state {
            AmendState::Normal => unreachable!(),

            // ─── SlotEmpty ──────────────────────────────────────────────
            AmendState::SlotEmpty { focus_span_index, plan_a, char_cands, base_decode, base_used_two_code } => {
                let top_spans_len = base_decode.candidates.first().map_or(0, |c| c.spans.len());
                match norm_action {
                    KeyAction::Escape | KeyAction::Backspace => {
                        self.amend_state = AmendState::Normal;
                        self.page_index = 0;
                        self.finish_recompute_str(
                            engine, live_entities, cancel_token, false, "Amend SlotEmpty: closed slot", full_cache,
                        )
                    }
                    KeyAction::PageNext | KeyAction::PagePrev => {
                        let total_pages = char_cands.len().div_ceil(ps).max(1);
                        self.page_index = if matches!(norm_action, KeyAction::PageNext) {
                            (self.page_index + 1).min(total_pages - 1)
                        } else {
                            self.page_index.saturating_sub(1)
                        };
                        self.amend_state = AmendState::SlotEmpty {
                            focus_span_index, plan_a, char_cands, base_decode, base_used_two_code,
                        };
                        self.last_event_note = "Amend SlotEmpty: paged span candidates".to_string();
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::Tab => {
                        let next_idx = if plan_a.ranked_suspects.len() > 1 {
                            let pos = plan_a.ranked_suspects.iter().position(|&i| i == focus_span_index).unwrap_or(0);
                            plan_a.ranked_suspects[(pos + 1) % plan_a.ranked_suspects.len()]
                        } else {
                            focus_span_index
                        };
                        let new_cands = base_decode.candidates.first().map(|top1| {
                            build_focused_span_candidates(
                                top1, next_idx, "", true, &plan_a, &self.config, scheme, dict,
                                &engine.lm, &engine.store, &model_hist, &pack_overlay,
                            )
                        }).unwrap_or_default();
                        self.page_index = 0;
                        self.amend_state = AmendState::LockedFocus {
                            focus_span_index: next_idx,
                            locked_aux: String::new(),
                            plan_a,
                            char_cands: new_cands,
                            base_decode,
                            base_used_two_code,
                        };
                        self.last_event_note = format!("Tab: locked focus on suspect span {next_idx}");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::Left => {
                        let next_idx = focus_span_index.saturating_sub(1);
                        let new_cands = base_decode.candidates.first().map(|top1| {
                            build_focused_span_candidates(
                                top1, next_idx, "", true, &plan_a, &self.config, scheme, dict,
                                &engine.lm, &engine.store, &model_hist, &pack_overlay,
                            )
                        }).unwrap_or_default();
                        self.page_index = 0;
                        self.amend_state = AmendState::LockedFocus {
                            focus_span_index: next_idx,
                            locked_aux: String::new(),
                            plan_a,
                            char_cands: new_cands,
                            base_decode,
                            base_used_two_code,
                        };
                        self.last_event_note = format!("Left: locked focus on span {next_idx}");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::Right => {
                        if focus_span_index + 1 >= top_spans_len {
                            self.amend_state = AmendState::Normal;
                            self.page_index = 0;
                            return self.finish_recompute_str(
                                engine, live_entities, cancel_token, false, "Right: exited amend slot to Normal", full_cache,
                            );
                        }
                        let next_idx = focus_span_index + 1;
                        let new_cands = base_decode.candidates.first().map(|top1| {
                            build_focused_span_candidates(
                                top1, next_idx, "", true, &plan_a, &self.config, scheme, dict,
                                &engine.lm, &engine.store, &model_hist, &pack_overlay,
                            )
                        }).unwrap_or_default();
                        self.page_index = 0;
                        self.amend_state = AmendState::LockedFocus {
                            focus_span_index: next_idx,
                            locked_aux: String::new(),
                            plan_a,
                            char_cands: new_cands,
                            base_decode,
                            base_used_two_code,
                        };
                        self.last_event_note = format!("Right: locked focus on span {next_idx}");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::SelectCandidate { index } => {
                        if let (Some(chosen_ch), Some(top1)) = (
                            checked_page_slot(self.page_index, ps, index, char_cands.len())
                                .and_then(|gi| char_cands.get(gi)),
                            base_decode.candidates.first(),
                        ) {
                            let ivs = compute_span_key_intervals(&top1.spans);
                            if let Some(tr) = ivs.get(focus_span_index).cloned() {
                                let ch = chosen_ch.ch;
                                return self.pin_and_return_normal(
                                    engine, &base_decode, tr, ch, 0, "", base_used_two_code,
                                    live_entities, cancel_token, defer_neural_on_preedit,
                                    format!("Amend SlotEmpty: pinned '{ch}' at span {focus_span_index}"),
                                    full_cache,
                                );
                            }
                        }
                        self.amend_warning = Some("候选超界".to_string());
                        self.amend_state = AmendState::SlotEmpty {
                            focus_span_index, plan_a, char_cands, base_decode, base_used_two_code,
                        };
                        self.last_event_note = format!("Amend SlotEmpty: candidate #{index} out of range");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::Space => {
                        self.commit_from_amend_with_optional_pin(engine, &base_decode, None, None, None, live_entities, full_cache)
                    }
                    KeyAction::Char { ch } if ch.is_ascii_lowercase() => {
                        let aux1 = ch.to_string();
                        let pinned_ranges = self.pinned_ranges();
                        let mut search_out = base_decode.candidates.first().map(|top1| {
                            plan_b_stage1_search(
                                top1, &aux1, &pinned_ranges, &plan_a, &self.config, scheme,
                                dict, &engine.lm, &engine.store, &model_hist, &pack_overlay, base_used_two_code,
                            )
                        }).unwrap_or_else(|| PlanBSearchOutput {
                            total_active_matches: 0, shortlist: Vec::new(), base_text: String::new(),
                        });
                        let mut refined = true;
                        let mut neural_pending = false;
                        if engine.has_neural() && search_out.shortlist.len() > 1 {
                            if defer_neural_on_preedit {
                                refined = false;
                                neural_pending = true;
                            } else {
                                let scratch = match full_cache.as_deref_mut() {
                                    Some(ext) => ext.neural_scratch_mut(),
                                    None => self.decode_cache.neural_scratch_mut(),
                                };
                                let _ = plan_b_stage2_rerank(
                                    &mut search_out.shortlist,
                                    &search_out.base_text,
                                    &model_hist,
                                    &engine.lm,
                                    scratch,
                                    cancel_token,
                                );
                                refined = true;
                            }
                        }
                        if search_out.shortlist.is_empty() {
                            self.amend_warning = Some(format!("+{aux1} 无匹配"));
                        }
                        self.page_index = 0;
                        self.amend_state = AmendState::CapsuleAux1 {
                            aux1: aux1.clone(),
                            plan_a,
                            search_out,
                            unpolled_stage1_shortlist: None,
                            refined,
                            base_decode,
                            base_used_two_code,
                        };
                        self.last_event_note = format!("Amend CapsuleAux1: global search +{aux1}");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, neural_pending, engine)
                    }
                    KeyAction::Char { ch } => {
                        self.commit_from_amend_with_optional_pin(engine, &base_decode, None, None, Some(ch), live_entities, full_cache)
                    }
                    KeyAction::Enter => unreachable!(),
                }
            }

            // ─── CapsuleAux1 ────────────────────────────────────────────
            AmendState::CapsuleAux1 {
                aux1,
                plan_a,
                mut search_out,
                unpolled_stage1_shortlist,
                mut refined,
                base_decode,
                base_used_two_code,
            } => {
                // P1-2: Preserve the displayed Stage-1 shortlist for WYSIWYG digit picks & Layer-2
                // reference span until the client polls Stage-2 refinement.
                let displayed_list: &[PlanBCandidate] = if client_saw_stage1_only {
                    unpolled_stage1_shortlist.as_deref().unwrap_or(&search_out.shortlist)
                } else {
                    &search_out.shortlist
                };
                let displayed_aux1_top_span = displayed_list.first().map(|c| c.span_index);
                match norm_action {
                    KeyAction::Escape => {
                        self.amend_state = AmendState::Normal;
                        self.page_index = 0;
                        self.finish_recompute_str(
                            engine, live_entities, cancel_token, false, "Escape: dropped aux1 capsule -> Normal", full_cache,
                        )
                    }
                    KeyAction::Backspace => {
                        let focus_idx = plan_a.ranked_suspects.first().copied().unwrap_or(0);
                        let char_cands = base_decode.candidates.first().map(|top1| {
                            build_focused_span_candidates(
                                top1, focus_idx, "", false, &plan_a, &self.config, scheme, dict,
                                &engine.lm, &engine.store, &model_hist, &pack_overlay,
                            )
                        }).unwrap_or_default();
                        self.page_index = 0;
                        self.amend_state = AmendState::SlotEmpty {
                            focus_span_index: focus_idx, plan_a, char_cands, base_decode, base_used_two_code,
                        };
                        self.last_event_note = "Backspace: popped aux1 -> SlotEmpty".to_string();
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::PageNext | KeyAction::PagePrev => {
                        let total_items = if search_out.shortlist.is_empty() {
                            base_decode.candidates.len()
                        } else {
                            search_out.shortlist.len()
                        };
                        let total_pages = total_items.div_ceil(ps).max(1);
                        self.page_index = if matches!(norm_action, KeyAction::PageNext) {
                            (self.page_index + 1).min(total_pages - 1)
                        } else {
                            self.page_index.saturating_sub(1)
                        };
                        let pending = !refined && engine.has_neural() && search_out.shortlist.len() > 1;
                        self.amend_state = AmendState::CapsuleAux1 {
                            aux1, plan_a, search_out, unpolled_stage1_shortlist: None, refined, base_decode, base_used_two_code,
                        };
                        self.last_event_note = "Amend CapsuleAux1: paged candidates".to_string();
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, pending, engine)
                    }
                    KeyAction::Tab => {
                        if let Some(top_pick) = displayed_list.first().cloned() {
                            return self.pin_and_open_next_slot(
                                engine, &base_decode, top_pick.raw_range, top_pick.target_char, 1, &aux1,
                                base_used_two_code, live_entities, cancel_token, defer_neural_on_preedit, full_cache,
                            );
                        }
                        // 0-match aux1 + Tab: drop invalid aux1 and jump to Plan-A #1 in LockedFocus.
                        let next_idx = plan_a
                            .ranked_suspects
                            .first()
                            .copied()
                            .unwrap_or_else(|| base_decode.candidates.first().map_or(0, |c| c.spans.len().saturating_sub(1)));
                        let new_cands = base_decode.candidates.first().map(|top1| {
                            build_focused_span_candidates(
                                top1, next_idx, "", true, &plan_a, &self.config, scheme, dict,
                                &engine.lm, &engine.store, &model_hist, &pack_overlay,
                            )
                        }).unwrap_or_default();
                        self.page_index = 0;
                        self.amend_state = AmendState::LockedFocus {
                            focus_span_index: next_idx,
                            locked_aux: String::new(),
                            plan_a,
                            char_cands: new_cands,
                            base_decode,
                            base_used_two_code,
                        };
                        self.last_event_note = format!("Tab (0-match aux1): dropped aux1 -> LockedFocus span {next_idx}");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::Right => {
                        if let Some(top_pick) = displayed_list.first().cloned() {
                            let ch = top_pick.target_char;
                            return self.pin_and_return_normal(
                                engine, &base_decode, top_pick.raw_range, ch, 1, &aux1, base_used_two_code,
                                live_entities, cancel_token, defer_neural_on_preedit,
                                format!("Right: pinned +{aux1} '{ch}' & exited capsule"),
                                full_cache,
                            );
                        }
                        self.amend_state = AmendState::Normal;
                        self.page_index = 0;
                        self.finish_recompute_str(
                            engine, live_entities, cancel_token, false, "Right (0-match aux1): exited capsule -> Normal", full_cache,
                        )
                    }
                    KeyAction::Left => {
                        let base_span = displayed_list
                            .first()
                            .map(|c| c.span_index)
                            .unwrap_or_else(|| base_decode.candidates.first().map_or(0, |c| c.spans.len().saturating_sub(1)));
                        let next_idx = base_span.saturating_sub(1);
                        let new_cands = base_decode.candidates.first().map(|top1| {
                            build_focused_span_candidates(
                                top1, next_idx, "", true, &plan_a, &self.config, scheme, dict,
                                &engine.lm, &engine.store, &model_hist, &pack_overlay,
                            )
                        }).unwrap_or_default();
                        self.page_index = 0;
                        self.amend_state = AmendState::LockedFocus {
                            focus_span_index: next_idx,
                            locked_aux: String::new(),
                            plan_a,
                            char_cands: new_cands,
                            base_decode,
                            base_used_two_code,
                        };
                        self.last_event_note = format!("Left: dropped aux1 -> LockedFocus span {next_idx}");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::SelectCandidate { index } => {
                        if displayed_list.is_empty() {
                            self.amend_warning = Some(format!("+{aux1} 无匹配"));
                            self.amend_state = AmendState::CapsuleAux1 {
                                aux1, plan_a, search_out, unpolled_stage1_shortlist, refined, base_decode, base_used_two_code,
                            };
                            self.last_event_note = "Amend CapsuleAux1: ignored digit on 0-match".to_string();
                            return self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine);
                        }
                        if let Some(pick) = checked_page_slot(self.page_index, ps, index, displayed_list.len())
                            .and_then(|gi| displayed_list.get(gi))
                            .cloned()
                        {
                            let ch = pick.target_char;
                            return self.pin_and_return_normal(
                                engine, &base_decode, pick.raw_range, ch, 1, &aux1, base_used_two_code,
                                live_entities, cancel_token, defer_neural_on_preedit,
                                format!("Amend CapsuleAux1: pinned #{index} '{ch}'"),
                                full_cache,
                            );
                        }
                        self.amend_warning = Some("候选超界".to_string());
                        let pending = !refined && engine.has_neural() && search_out.shortlist.len() > 1;
                        self.amend_state = AmendState::CapsuleAux1 {
                            aux1, plan_a, search_out, unpolled_stage1_shortlist, refined, base_decode, base_used_two_code,
                        };
                        self.last_event_note = format!("Amend CapsuleAux1: candidate #{index} out of range");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, pending, engine)
                    }
                    KeyAction::Space => {
                        if !refined && engine.has_neural() && search_out.shortlist.len() > 1 {
                            let scratch = match full_cache.as_deref_mut() {
                                Some(ext) => ext.neural_scratch_mut(),
                                None => self.decode_cache.neural_scratch_mut(),
                            };
                            let _ = plan_b_stage2_rerank(
                                &mut search_out.shortlist,
                                &search_out.base_text,
                                &model_hist,
                                &engine.lm,
                                scratch,
                                None,
                            );
                            refined = true;
                        }
                        let _ = refined;
                        let top = search_out.shortlist.first();
                        let pin = top.map(|c| (c.raw_range.clone(), c.target_char, 1u8, aux1.clone(), base_used_two_code));
                        let expected_preview = top.map(|c| (c.text.as_str(), c.cascade_neighbor));
                        self.commit_from_amend_with_optional_pin(
                            engine, &base_decode, pin, expected_preview, None, live_entities, full_cache,
                        )
                    }
                    KeyAction::Char { ch } if ch.is_ascii_lowercase() => {
                        let aux2 = format!("{aux1}{ch}");
                        let pinned_ranges = self.pinned_ranges();
                        let mut aux2_out = base_decode.candidates.first().map(|top1| {
                            plan_b_stage1_search(
                                top1, &aux2, &pinned_ranges, &plan_a, &self.config, scheme,
                                dict, &engine.lm, &engine.store, &model_hist, &pack_overlay, base_used_two_code,
                            )
                        }).unwrap_or_else(|| PlanBSearchOutput {
                            total_active_matches: 0, shortlist: Vec::new(), base_text: String::new(),
                        });

                        // Layer 1 Guard (both schemes): 0 active matches -> reject aux2 and preserve aux1 preview!
                        if aux2_out.total_active_matches == 0 || aux2_out.shortlist.is_empty() {
                            self.amend_warning = Some(format!("+{aux1}! 无二码"));
                            let pending = !refined && engine.has_neural() && search_out.shortlist.len() > 1;
                            self.amend_state = AmendState::CapsuleAux1 {
                                aux1, plan_a, search_out, unpolled_stage1_shortlist, refined, base_decode, base_used_two_code,
                            };
                            self.last_event_note = format!("Amend Layer-1 guard: rejected +{aux2} (0 active matches)");
                            return self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, pending, engine);
                        }

                        // P0-1: When neural reranking runs synchronously, run Stage-2 BEFORE evaluating
                        // MohuZrm Layer 2 so neural reranking can never bypass CapsuleAux2Hold!
                        let is_multi_collision = aux2_out.shortlist.len() >= 2 && engine.has_neural();
                        if is_multi_collision && !defer_neural_on_preedit {
                            let scratch = match full_cache.as_deref_mut() {
                                Some(ext) => ext.neural_scratch_mut(),
                                None => self.decode_cache.neural_scratch_mut(),
                            };
                            let _ = plan_b_stage2_rerank(
                                &mut aux2_out.shortlist,
                                &aux2_out.base_text,
                                &model_hist,
                                &engine.lm,
                                scratch,
                                cancel_token,
                            );
                        }

                        // Layer 2 Guard (MohuZrm only): span jump + delta_lm < -3.5 -> CapsuleAux2Hold!
                        if should_trigger_mohu_layer2_hold(scheme, displayed_aux1_top_span, &aux2_out.shortlist[0]) {
                            let aux1_for_hold = if client_saw_stage1_only {
                                if let Some(s1) = unpolled_stage1_shortlist {
                                    PlanBSearchOutput {
                                        total_active_matches: search_out.total_active_matches,
                                        shortlist: s1,
                                        base_text: search_out.base_text,
                                    }
                                } else {
                                    search_out
                                }
                            } else {
                                search_out
                            };
                            self.page_index = 0;
                            self.amend_warning = Some(format!("+{aux1} · {ch}? 低置信跨位，默认保 1 码"));
                            self.amend_state = AmendState::CapsuleAux2Hold {
                                aux1,
                                aux2_char: ch,
                                plan_a,
                                aux1_out: aux1_for_hold,
                                aux1_refined: refined && !client_saw_stage1_only,
                                aux2_out,
                                base_decode,
                                base_used_two_code,
                            };
                            self.last_event_note = format!("Amend Layer-2 guard (MohuZrm): holding +{aux2} for confirmation");
                            return self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine);
                        }

                        // Valid aux2 hit -> auto-close back to Normal with one-step undo snapshot.
                        let prev_pinned = self.pinned_patches.clone();
                        let aux1_for_pending = if client_saw_stage1_only {
                            if let Some(s1) = unpolled_stage1_shortlist {
                                PlanBSearchOutput {
                                    total_active_matches: search_out.total_active_matches,
                                    shortlist: s1,
                                    base_text: search_out.base_text.clone(),
                                }
                            } else {
                                search_out.clone()
                            }
                        } else {
                            search_out.clone()
                        };
                        let plan_a_for_pending = plan_a.clone();
                        self.last_closed_by_aux2 = Some(ClosedAux2Undo::Global {
                            prev_pinned_patches: prev_pinned.clone(),
                            prev_aux1: aux1.clone(),
                            prev_aux1_output: aux1_for_pending.clone(),
                            prev_aux1_refined: refined && !client_saw_stage1_only,
                            prev_plan_a: plan_a,
                            prev_base_decode: base_decode.clone(),
                            prev_base_used_two_code: base_used_two_code,
                        });

                        let winner = aux2_out.shortlist[0].clone();
                        let ch_out = winner.target_char;
                        let snap = self.pin_and_return_normal(
                            engine,
                            &base_decode,
                            winner.raw_range.clone(),
                            ch_out,
                            2,
                            &aux2,
                            base_used_two_code,
                            live_entities,
                            cancel_token,
                            defer_neural_on_preedit,
                            format!("Amend aux2 (+{aux2}): auto-pinned '{ch_out}' -> Normal"),
                            full_cache,
                        );
                        if is_multi_collision && defer_neural_on_preedit {
                            self.pending_aux2_resolve = Some(PendingAux2Resolve {
                                optimistic_range: winner.raw_range,
                                scheme,
                                aux1,
                                aux2_char: ch,
                                aux1_top_span_index: displayed_aux1_top_span,
                                plan_a: plan_a_for_pending,
                                aux1_out: aux1_for_pending,
                                aux1_refined: refined && !client_saw_stage1_only,
                                base_text: aux2_out.base_text,
                                base_decode,
                                preserve_two_code_regime: base_used_two_code,
                                shortlist: aux2_out.shortlist,
                                aux_keys: aux2,
                                prev_pinned_patches: prev_pinned,
                            });
                        }
                        snap
                    }
                    KeyAction::Char { ch } => {
                        if !refined && engine.has_neural() && search_out.shortlist.len() > 1 {
                            let scratch = match full_cache.as_deref_mut() {
                                Some(ext) => ext.neural_scratch_mut(),
                                None => self.decode_cache.neural_scratch_mut(),
                            };
                            let _ = plan_b_stage2_rerank(
                                &mut search_out.shortlist,
                                &search_out.base_text,
                                &model_hist,
                                &engine.lm,
                                scratch,
                                None,
                            );
                        }
                        let top = search_out.shortlist.first();
                        let pin = top.map(|c| (c.raw_range.clone(), c.target_char, 1u8, aux1.clone(), base_used_two_code));
                        let expected_preview = top.map(|c| (c.text.as_str(), c.cascade_neighbor));
                        self.commit_from_amend_with_optional_pin(
                            engine, &base_decode, pin, expected_preview, Some(ch), live_entities, full_cache,
                        )
                    }
                    KeyAction::Enter => unreachable!(),
                }
            }

            // ─── CapsuleAux2Hold (MohuZrm Layer 2 confirmation) ─────────
            AmendState::CapsuleAux2Hold {
                aux1, aux2_char, plan_a, aux1_out, aux1_refined, aux2_out, base_decode, base_used_two_code,
            } => {
                let hold_list = build_aux2_hold_entries(&aux1, aux2_char, &aux1_out, &aux2_out);
                match norm_action {
                    KeyAction::Escape => {
                        self.amend_state = AmendState::Normal;
                        self.page_index = 0;
                        self.finish_recompute_str(
                            engine, live_entities, cancel_token, false, "Escape: dropped held aux2 -> Normal", full_cache,
                        )
                    }
                    KeyAction::Backspace | KeyAction::Left => {
                        let pending = !aux1_refined && engine.has_neural() && aux1_out.shortlist.len() > 1;
                        self.page_index = 0;
                        self.amend_state = AmendState::CapsuleAux1 {
                            aux1: aux1.clone(),
                            plan_a,
                            search_out: aux1_out,
                            unpolled_stage1_shortlist: None,
                            refined: aux1_refined,
                            base_decode,
                            base_used_two_code,
                        };
                        self.last_event_note = format!("Dropped suspicious aux2 '{aux2_char}' -> CapsuleAux1 +{aux1}");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, pending, engine)
                    }
                    KeyAction::PageNext | KeyAction::PagePrev => {
                        let total_pages = hold_list.len().div_ceil(ps).max(1);
                        self.page_index = if matches!(norm_action, KeyAction::PageNext) {
                            (self.page_index + 1).min(total_pages - 1)
                        } else {
                            self.page_index.saturating_sub(1)
                        };
                        self.amend_state = AmendState::CapsuleAux2Hold {
                            aux1, aux2_char, plan_a, aux1_out, aux1_refined, aux2_out, base_decode, base_used_two_code,
                        };
                        self.last_event_note = "Amend CapsuleAux2Hold: paged candidates".to_string();
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::Tab => {
                        if let Some((safe_pick, aux_len, _)) = hold_list.first().cloned() {
                            let aux_str = if aux_len >= 2 { format!("{aux1}{aux2_char}") } else { aux1.clone() };
                            return self.pin_and_open_next_slot(
                                engine, &base_decode, safe_pick.raw_range, safe_pick.target_char, aux_len, &aux_str,
                                base_used_two_code, live_entities, cancel_token, defer_neural_on_preedit, full_cache,
                            );
                        }
                        self.amend_state = AmendState::Normal;
                        self.page_index = 0;
                        self.finish_recompute_str(engine, live_entities, cancel_token, false, "Tab: exited hold", full_cache)
                    }
                    KeyAction::Right => {
                        if let Some((safe_pick, aux_len, _)) = hold_list.first().cloned() {
                            let ch = safe_pick.target_char;
                            let aux_str = if aux_len >= 2 { format!("{aux1}{aux2_char}") } else { aux1.clone() };
                            return self.pin_and_return_normal(
                                engine, &base_decode, safe_pick.raw_range, ch, aux_len, &aux_str, base_used_two_code,
                                live_entities, cancel_token, defer_neural_on_preedit,
                                format!("Right: accepted safe #1 '{ch}' & exited capsule"),
                                full_cache,
                            );
                        }
                        self.amend_state = AmendState::Normal;
                        self.page_index = 0;
                        self.finish_recompute_str(engine, live_entities, cancel_token, false, "Right: exited hold", full_cache)
                    }
                    KeyAction::SelectCandidate { index } => {
                        if let Some((pick, aux_len, _)) = checked_page_slot(self.page_index, ps, index, hold_list.len())
                            .and_then(|gi| hold_list.get(gi))
                            .cloned()
                        {
                            let ch = pick.target_char;
                            let aux_str = if aux_len >= 2 { format!("{aux1}{aux2_char}") } else { aux1.clone() };
                            return self.pin_and_return_normal(
                                engine, &base_decode, pick.raw_range, ch, aux_len, &aux_str, base_used_two_code,
                                live_entities, cancel_token, defer_neural_on_preedit,
                                format!("Amend CapsuleAux2Hold: pinned #{index} '{ch}'"),
                                full_cache,
                            );
                        }
                        self.amend_warning = Some("候选超界".to_string());
                        self.amend_state = AmendState::CapsuleAux2Hold {
                            aux1, aux2_char, plan_a, aux1_out, aux1_refined, aux2_out, base_decode, base_used_two_code,
                        };
                        self.last_event_note = format!("Amend CapsuleAux2Hold: candidate #{index} out of range");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::Space => {
                        let first = hold_list.first();
                        let pin = first.map(|(c, al, _)| {
                            let aux_str = if *al >= 2 { format!("{aux1}{aux2_char}") } else { aux1.clone() };
                            (c.raw_range.clone(), c.target_char, *al, aux_str, base_used_two_code)
                        });
                        let expected_preview = first.map(|(c, _, _)| (c.text.as_str(), c.cascade_neighbor));
                        self.commit_from_amend_with_optional_pin(
                            engine, &base_decode, pin, expected_preview, None, live_entities, full_cache,
                        )
                    }
                    KeyAction::Char { ch } if ch.is_ascii_lowercase() => {
                        self.amend_warning = Some("最多补 2 码，请按 1/2 确认或 Backspace 退回".to_string());
                        self.amend_state = AmendState::CapsuleAux2Hold {
                            aux1, aux2_char, plan_a, aux1_out, aux1_refined, aux2_out, base_decode, base_used_two_code,
                        };
                        self.last_event_note = format!("Amend CapsuleAux2Hold: rejected 3rd aux '{ch}'");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::Char { ch } => {
                        let first = hold_list.first();
                        let pin = first.map(|(c, al, _)| {
                            let aux_str = if *al >= 2 { format!("{aux1}{aux2_char}") } else { aux1.clone() };
                            (c.raw_range.clone(), c.target_char, *al, aux_str, base_used_two_code)
                        });
                        let expected_preview = first.map(|(c, _, _)| (c.text.as_str(), c.cascade_neighbor));
                        self.commit_from_amend_with_optional_pin(
                            engine, &base_decode, pin, expected_preview, Some(ch), live_entities, full_cache,
                        )
                    }
                    KeyAction::Enter => unreachable!(),
                }
            }

            // ─── LockedFocus ────────────────────────────────────────────
            AmendState::LockedFocus {
                focus_span_index, locked_aux, plan_a, char_cands, base_decode, base_used_two_code,
            } => {
                let top_spans_len = base_decode.candidates.first().map_or(0, |c| c.spans.len());
                match norm_action {
                    KeyAction::Escape => {
                        self.amend_state = AmendState::Normal;
                        self.page_index = 0;
                        self.finish_recompute_str(
                            engine, live_entities, cancel_token, false, "Escape: exited locked focus -> Normal", full_cache,
                        )
                    }
                    KeyAction::PageNext | KeyAction::PagePrev => {
                        let total_pages = char_cands.len().div_ceil(ps).max(1);
                        self.page_index = if matches!(norm_action, KeyAction::PageNext) {
                            (self.page_index + 1).min(total_pages - 1)
                        } else {
                            self.page_index.saturating_sub(1)
                        };
                        self.amend_state = AmendState::LockedFocus {
                            focus_span_index, locked_aux, plan_a, char_cands, base_decode, base_used_two_code,
                        };
                        self.last_event_note = "Amend LockedFocus: paged candidates".to_string();
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::Tab => {
                        if locked_aux.len() == 1 {
                            if let (Some(chosen_ch), Some(top1)) = (char_cands.first(), base_decode.candidates.first()) {
                                let ivs = compute_span_key_intervals(&top1.spans);
                                if let Some(tr) = ivs.get(focus_span_index).cloned() {
                                    return self.pin_and_open_next_slot(
                                        engine, &base_decode, tr, chosen_ch.ch, 1, &locked_aux, base_used_two_code,
                                        live_entities, cancel_token, defer_neural_on_preedit, full_cache,
                                    );
                                }
                            }
                        }
                        if plan_a.ranked_suspects.is_empty() {
                            self.amend_warning = Some("无可补码字位".to_string());
                            self.amend_state = AmendState::LockedFocus {
                                focus_span_index, locked_aux: String::new(), plan_a, char_cands, base_decode, base_used_two_code,
                            };
                            self.last_event_note = "Tab (LockedFocus): no editable CJK suspects".to_string();
                            return self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine);
                        }
                        let next_idx = match plan_a.ranked_suspects.iter().position(|&i| i == focus_span_index) {
                            Some(pos) => plan_a.ranked_suspects[(pos + 1) % plan_a.ranked_suspects.len()],
                            None => plan_a.ranked_suspects[0],
                        };
                        let new_cands = base_decode.candidates.first().map(|top1| {
                            build_focused_span_candidates(
                                top1, next_idx, "", true, &plan_a, &self.config, scheme, dict,
                                &engine.lm, &engine.store, &model_hist, &pack_overlay,
                            )
                        }).unwrap_or_default();
                        self.page_index = 0;
                        self.amend_state = AmendState::LockedFocus {
                            focus_span_index: next_idx,
                            locked_aux: String::new(),
                            plan_a,
                            char_cands: new_cands,
                            base_decode,
                            base_used_two_code,
                        };
                        self.last_event_note = format!("Tab (LockedFocus): jumped to suspect span {next_idx}");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::Right => {
                        if locked_aux.len() == 1 {
                            if let (Some(chosen_ch), Some(top1)) = (char_cands.first(), base_decode.candidates.first()) {
                                let ivs = compute_span_key_intervals(&top1.spans);
                                if let Some(tr) = ivs.get(focus_span_index).cloned() {
                                    let ch = chosen_ch.ch;
                                    return self.pin_and_return_normal(
                                        engine, &base_decode, tr, ch, 1, &locked_aux, base_used_two_code,
                                        live_entities, cancel_token, defer_neural_on_preedit,
                                        format!("Right (LockedFocus): pinned +{locked_aux} '{ch}' -> Normal"),
                                        full_cache,
                                    );
                                }
                            }
                            self.amend_state = AmendState::Normal;
                            self.page_index = 0;
                            return self.finish_recompute_str(
                                engine, live_entities, cancel_token, false, "Right (LockedFocus): exited -> Normal", full_cache,
                            );
                        }
                        if focus_span_index + 1 >= top_spans_len {
                            self.amend_state = AmendState::Normal;
                            self.page_index = 0;
                            return self.finish_recompute_str(
                                engine, live_entities, cancel_token, false, "Right (LockedFocus): exited at end -> Normal", full_cache,
                            );
                        }
                        let next_idx = focus_span_index + 1;
                        let new_cands = base_decode.candidates.first().map(|top1| {
                            build_focused_span_candidates(
                                top1, next_idx, "", true, &plan_a, &self.config, scheme, dict,
                                &engine.lm, &engine.store, &model_hist, &pack_overlay,
                            )
                        }).unwrap_or_default();
                        self.page_index = 0;
                        self.amend_state = AmendState::LockedFocus {
                            focus_span_index: next_idx,
                            locked_aux: String::new(),
                            plan_a,
                            char_cands: new_cands,
                            base_decode,
                            base_used_two_code,
                        };
                        self.last_event_note = format!("Right (LockedFocus): moved to span {next_idx}");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::Left => {
                        let next_idx = focus_span_index.saturating_sub(1);
                        let new_cands = base_decode.candidates.first().map(|top1| {
                            build_focused_span_candidates(
                                top1, next_idx, "", true, &plan_a, &self.config, scheme, dict,
                                &engine.lm, &engine.store, &model_hist, &pack_overlay,
                            )
                        }).unwrap_or_default();
                        self.page_index = 0;
                        self.amend_state = AmendState::LockedFocus {
                            focus_span_index: next_idx,
                            locked_aux: String::new(),
                            plan_a,
                            char_cands: new_cands,
                            base_decode,
                            base_used_two_code,
                        };
                        self.last_event_note = format!("Left (LockedFocus): moved to span {next_idx}");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::Backspace => {
                        if !locked_aux.is_empty() {
                            let mut next_aux = locked_aux;
                            next_aux.pop();
                            let new_cands = base_decode.candidates.first().map(|top1| {
                                build_focused_span_candidates(
                                    top1, focus_span_index, &next_aux, true, &plan_a, &self.config, scheme, dict,
                                    &engine.lm, &engine.store, &model_hist, &pack_overlay,
                                )
                            }).unwrap_or_default();
                            self.page_index = 0;
                            self.amend_state = AmendState::LockedFocus {
                                focus_span_index,
                                locked_aux: next_aux,
                                plan_a,
                                char_cands: new_cands,
                                base_decode,
                                base_used_two_code,
                            };
                            self.last_event_note = "Backspace (LockedFocus): popped locked aux key".to_string();
                            return self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine);
                        }
                        // Atom-level deletion of focused span raw-key interval (§2.4.3).
                        let del_range = base_decode
                            .candidates
                            .first()
                            .and_then(|top1| compute_span_key_intervals(&top1.spans).get(focus_span_index).cloned());
                        let Some(del_range) = del_range.filter(|r| !r.is_empty()) else {
                            self.amend_state = AmendState::Normal;
                            self.page_index = 0;
                            return self.finish_recompute_str(
                                engine, live_entities, cancel_token, false, "Backspace (LockedFocus): nothing to delete", full_cache,
                            );
                        };
                        let del_len = del_range.end - del_range.start;
                        delete_atom_key_interval(&mut self.atoms, del_range.start, del_range.end);
                        self.pending_aux2_resolve = None;
                        self.last_closed_by_aux2 = None;
                        self.fast_cache.trim_idle(false);
                        self.decode_cache.trim_idle(false);
                        if let Some(ext) = full_cache.as_deref_mut() {
                            ext.trim_idle(false);
                        }
                        self.refined_exact_cache = None;

                        if self.atoms.is_empty() {
                            self.clear_amend_state_and_patches();
                            self.clear_pending_amends_and_bump_comp();
                            self.page_index = 0;
                            return self.finish_recompute_str(
                                engine, live_entities, cancel_token, false,
                                "Backspace (LockedFocus): deleted last span -> Idle", full_cache,
                            );
                        }

                        // Drop overlapping patches & shift right-side patches by -del_len.
                        let new_parsed = parse_atoms(&self.atoms);
                        let seg_bounds = segment_key_bounds(&new_parsed.segments);
                        let new_total_keys = seg_bounds.last().map_or(0, |b| b.end);
                        let mut shifted_patches = Vec::with_capacity(self.pinned_patches.len());
                        for mut p in std::mem::take(&mut self.pinned_patches) {
                            if p.raw_key_range.start < del_range.end && p.raw_key_range.end > del_range.start {
                                continue;
                            }
                            if p.raw_key_range.start >= del_range.end {
                                p.raw_key_range = (p.raw_key_range.start - del_len)..(p.raw_key_range.end - del_len);
                                p.constraint.raw_start -= del_len;
                                p.constraint.raw_end -= del_len;
                            }
                            if let Some(ref mut cm) = p.cascade_merge {
                                if cm.merged_raw_range.start < del_range.end && cm.merged_raw_range.end > del_range.start {
                                    p.cascade_merge = None;
                                } else if cm.merged_raw_range.start >= del_range.end {
                                    cm.merged_raw_range =
                                        (cm.merged_raw_range.start - del_len)..(cm.merged_raw_range.end - del_len);
                                }
                            }
                            let inside_valid_seg = p.raw_key_range.end <= new_total_keys
                                && seg_bounds.iter().any(|sb| {
                                    p.raw_key_range.start >= sb.start && p.raw_key_range.end <= sb.end
                                });
                            if inside_valid_seg {
                                shifted_patches.push(p);
                            }
                        }
                        self.pinned_patches = shifted_patches;

                        // P1-12 & R2-P1-2: Defer Stage-2 neural work on Path B AND suppress
                        // FastPhrase injection when redecoding after span deletion in LockedFocus
                        // so the remaining composition (e.g. `zjwo<LEFT><BS>q`) keeps an editable
                        // lattice baseline instead of collapsing to a non-editable FastPhrase.
                        let eff_cancel = if defer_neural_on_preedit && engine.has_neural() {
                            Some(skip_neural_token())
                        } else {
                            cancel_token
                        };
                        let decode_locked_no_fp = |sess: &mut Self, fc: &mut Option<&mut IncrementalDecodeCache>| -> DecodeOutput {
                            let constraints = sess.active_constraints();
                            let target_cache: &mut IncrementalDecodeCache = match fc.as_deref_mut() {
                                Some(ext) => ext,
                                None => &mut sess.decode_cache,
                            };
                            let out = run_lattice_decode_with_fp_opt(
                                engine,
                                &sess.config,
                                &sess.committed_history,
                                &new_parsed.segments,
                                live_entities,
                                eff_cancel,
                                false,
                                sess.suppress_drafts_for_audit,
                                false,
                                &constraints,
                                Some(target_cache),
                            );
                            sess.reconcile_surviving_patches(&out);
                            out
                        };
                        let mut new_decoded = decode_locked_no_fp(self, &mut full_cache);
                        // Drop any shifted patch that no longer aligns cleanly to span boundaries after re-decode.
                        if !self.pinned_patches.is_empty() {
                            let new_ivs = new_decoded
                                .candidates
                                .first()
                                .map(|c| compute_span_key_intervals(&c.spans))
                                .unwrap_or_default();
                            let before_len = self.pinned_patches.len();
                            self.pinned_patches.retain(|p| new_ivs.iter().any(|iv| iv == &p.raw_key_range));
                            if self.pinned_patches.len() != before_len {
                                new_decoded = decode_locked_no_fp(self, &mut full_cache);
                            }
                        }

                        let new_mode = resolve_effective_mode(&new_parsed, &new_decoded);
                        let new_span_len = new_decoded.candidates.first().map_or(0, |c| c.spans.len());
                        if new_mode != InputMode::DualTrack || new_span_len == 0 {
                            self.amend_state = AmendState::Normal;
                            self.page_index = 0;
                            let elapsed_us = t0.elapsed_us();
                            self.last_decode_us = elapsed_us;
                            self.last_event_note = "Backspace (LockedFocus): deleted span -> Normal".to_string();
                            let should_defer = defer_neural_on_preedit
                                && engine.has_neural()
                                && is_composing_mode(new_parsed.structural_mode);
                            let policy = if should_defer { Stage1CachePolicy::StoreDeferred } else { Stage1CachePolicy::Clear };
                            return self.build_paged_snapshot(
                                new_parsed, new_decoded, elapsed_us, None, policy, should_defer, scheme,
                                engine.store.override_revision(),
                            );
                        }

                        let new_focus = focus_span_index.saturating_sub(1).min(new_span_len - 1);
                        let new_used_two = self.detect_base_used_two_code(&new_decoded, full_cache.as_deref());
                        let new_pinned_ranges = self.pinned_ranges();
                        let new_plan_a = compute_plan_a_suspects(
                            &new_decoded.candidates,
                            new_decoded.active_key_count,
                            &new_pinned_ranges,
                            scheme,
                            dict,
                            &engine.lm,
                            &model_hist,
                            &pack_overlay,
                        );
                        let new_cands = build_focused_span_candidates(
                            &new_decoded.candidates[0], new_focus, "", true, &new_plan_a, &self.config,
                            scheme, dict, &engine.lm, &engine.store, &model_hist, &pack_overlay,
                        );
                        self.page_index = 0;
                        self.amend_state = AmendState::LockedFocus {
                            focus_span_index: new_focus,
                            locked_aux: String::new(),
                            plan_a: new_plan_a,
                            char_cands: new_cands,
                            base_decode: new_decoded,
                            base_used_two_code: new_used_two,
                        };
                        self.last_event_note = format!("Backspace (LockedFocus): deleted span {focus_span_index}, focus -> {new_focus}");
                        self.finalize_amend_snapshot(&new_parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::SelectCandidate { index } => {
                        let is_editable = base_decode
                            .candidates
                            .first()
                            .and_then(|c| c.spans.get(focus_span_index))
                            .is_some_and(is_editable_cjk_span);
                        if !is_editable {
                            self.amend_warning = Some("当前字位不支持选字".to_string());
                            self.amend_state = AmendState::LockedFocus {
                                focus_span_index, locked_aux, plan_a, char_cands, base_decode, base_used_two_code,
                            };
                            self.last_event_note = "LockedFocus: ignored digit on non-CJK span".to_string();
                            return self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine);
                        }
                        if let (Some(chosen_ch), Some(top1)) = (
                            checked_page_slot(self.page_index, ps, index, char_cands.len())
                                .and_then(|gi| char_cands.get(gi)),
                            base_decode.candidates.first(),
                        ) {
                            let ivs = compute_span_key_intervals(&top1.spans);
                            if let Some(tr) = ivs.get(focus_span_index).cloned() {
                                let ch = chosen_ch.ch;
                                let aux_len = locked_aux.len().min(2) as u8;
                                return self.pin_and_return_normal(
                                    engine, &base_decode, tr, ch, aux_len, &locked_aux, base_used_two_code,
                                    live_entities, cancel_token, defer_neural_on_preedit,
                                    format!("LockedFocus: pinned #{index} '{ch}' at span {focus_span_index}"),
                                    full_cache,
                                );
                            }
                        }
                        self.amend_warning = Some("候选超界".to_string());
                        self.amend_state = AmendState::LockedFocus {
                            focus_span_index, locked_aux, plan_a, char_cands, base_decode, base_used_two_code,
                        };
                        self.last_event_note = format!("LockedFocus: candidate #{index} out of range");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::Space => {
                        let pin = (!locked_aux.is_empty())
                            .then(|| {
                                let chosen_ch = char_cands.first()?;
                                let top1 = base_decode.candidates.first()?;
                                let tr = compute_span_key_intervals(&top1.spans).get(focus_span_index).cloned()?;
                                Some((tr, chosen_ch.ch, locked_aux.len().min(2) as u8, locked_aux.clone(), base_used_two_code))
                            })
                            .flatten();
                        self.commit_from_amend_with_optional_pin(engine, &base_decode, pin, None, None, live_entities, full_cache)
                    }
                    KeyAction::Char { ch } if ch.is_ascii_lowercase() => {
                        let Some(sp) = base_decode.candidates.first().and_then(|c| c.spans.get(focus_span_index)) else {
                            self.amend_state = AmendState::Normal;
                            self.page_index = 0;
                            return self.finish_recompute_str(engine, live_entities, cancel_token, false, "LockedFocus: exited", full_cache);
                        };
                        if !is_editable_cjk_span(sp) {
                            self.amend_warning = Some("当前字位不支持补码".to_string());
                            self.amend_state = AmendState::LockedFocus {
                                focus_span_index, locked_aux, plan_a, char_cands, base_decode, base_used_two_code,
                            };
                            self.last_event_note = "LockedFocus: ignored aux key on non-CJK span".to_string();
                            return self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine);
                        }
                        if sp.raw_code.len() >= 4 {
                            self.amend_warning = Some("已满 4 码".to_string());
                            self.amend_state = AmendState::LockedFocus {
                                focus_span_index, locked_aux, plan_a, char_cands, base_decode, base_used_two_code,
                            };
                            self.last_event_note = "LockedFocus: rejected aux key on full 4-code span".to_string();
                            return self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine);
                        }
                        let max_aux = 4 - sp.raw_code.len();
                        let new_aux = format!("{locked_aux}{ch}");
                        let new_cands = build_focused_span_candidates(
                            &base_decode.candidates[0], focus_span_index, &new_aux, true, &plan_a,
                            &self.config, scheme, dict, &engine.lm, &engine.store, &model_hist, &pack_overlay,
                        );
                        if new_cands.is_empty() {
                            self.amend_warning = Some(format!("+{new_aux} 无匹配"));
                            self.amend_state = AmendState::LockedFocus {
                                focus_span_index, locked_aux, plan_a, char_cands, base_decode, base_used_two_code,
                            };
                            self.last_event_note = format!("LockedFocus: rejected +{new_aux} (0 matches)");
                            return self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine);
                        }
                        if new_aux.len() >= max_aux {
                            let ivs = compute_span_key_intervals(&base_decode.candidates[0].spans);
                            let tr = ivs[focus_span_index].clone();
                            let picked = new_cands[0].ch;
                            let prev_pinned = self.pinned_patches.clone();
                            self.last_closed_by_aux2 = Some(ClosedAux2Undo::Locked {
                                prev_pinned_patches: prev_pinned,
                                focus_span_index,
                                prev_locked_aux: locked_aux,
                                prev_plan_a: plan_a,
                                prev_base_decode: base_decode.clone(),
                                prev_base_used_two_code: base_used_two_code,
                            });
                            return self.pin_and_return_normal(
                                engine, &base_decode, tr, picked, new_aux.len().min(2) as u8, &new_aux, base_used_two_code,
                                live_entities, cancel_token, defer_neural_on_preedit,
                                format!("LockedFocus (+{new_aux}): auto-pinned '{picked}' -> Normal"),
                                full_cache,
                            );
                        }
                        self.page_index = 0;
                        self.amend_state = AmendState::LockedFocus {
                            focus_span_index,
                            locked_aux: new_aux.clone(),
                            plan_a,
                            char_cands: new_cands,
                            base_decode,
                            base_used_two_code,
                        };
                        self.last_event_note = format!("LockedFocus: filtered span {focus_span_index} with +{new_aux}");
                        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
                    }
                    KeyAction::Char { ch } => {
                        let pin = (!locked_aux.is_empty())
                            .then(|| {
                                let chosen_ch = char_cands.first()?;
                                let top1 = base_decode.candidates.first()?;
                                let tr = compute_span_key_intervals(&top1.spans).get(focus_span_index).cloned()?;
                                Some((tr, chosen_ch.ch, locked_aux.len().min(2) as u8, locked_aux.clone(), base_used_two_code))
                            })
                            .flatten();
                        self.commit_from_amend_with_optional_pin(engine, &base_decode, pin, None, Some(ch), live_entities, full_cache)
                    }
                    KeyAction::Enter => unreachable!(),
                }
            }
        }
    }

    fn finalize_amend_snapshot(
        &mut self,
        parsed: &ParsedBuffer,
        decode_us: u64,
        committed: Option<String>,
        neural_pending: bool,
        engine: &Engine,
    ) -> SessionSnapshot {
        self.last_decode_us = decode_us;
        let (snap, clamped_page) = self.build_amend_mode_snapshot(parsed, decode_us, committed, neural_pending, engine);
        self.page_index = clamped_page;
        self.cached_mode = snap.mode;
        self.cached_cand_count = snap.candidates.len();
        self.clear_stage1_display_cache();
        snap
    }

    /// Build a `CapsuleAux2Hold` preview snapshot directly from an unacknowledged `Aux2HoldOutcome`
    /// without mutating `self.amend_state`, `self.pinned_patches`, or `self.last_stage1_candidates`
    /// (R2-P0-2: state transitions wait until `acknowledge_refined_display`).
    fn build_aux2_hold_preview_snapshot(
        &self,
        hold: &Aux2HoldOutcome,
        parsed: &ParsedBuffer,
        decode_us: u64,
        engine: &Engine,
    ) -> SessionSnapshot {
        let eff_scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        let convert_trad = self.config.enable_post_filters && self.config.traditional_output;
        let pinned_ranges: Vec<Range<usize>> = hold
            .prev_pinned_patches
            .iter()
            .map(|p| p.raw_key_range.clone())
            .collect();
        let mut segs = hold.base_decode.preedit_segments.clone();
        let top1_ivs = hold
            .base_decode
            .candidates
            .first()
            .map(|c| compute_span_key_intervals(&c.spans))
            .unwrap_or_default();
        let suspect_mask = self.compute_normal_suspect_mask(
            InputMode::DualTrack,
            &hold.base_decode.candidates,
            hold.base_decode.active_key_count,
            eff_scheme,
        );
        for seg in &mut segs {
            let Some(sp_idx) = seg.span_index else { continue };
            if let Some(iv) = top1_ivs.get(sp_idx) {
                if pinned_ranges.iter().any(|p| p.start < iv.end && p.end > iv.start) {
                    seg.focus_kind = PreeditFocusKind::Pinned;
                    seg.suspect_level = 0;
                    continue;
                }
            }
            if suspect_mask.get(sp_idx).copied().unwrap_or(0) > 0 {
                seg.suspect_level = 1;
            }
        }
        let hold_list = build_aux2_hold_entries(&hold.aux1, hold.aux2_char, &hold.aux1_out, &hold.aux2_out);
        if let Some((safe_pick, _, _)) = hold_list.first() {
            for seg in &mut segs {
                if seg.span_index == Some(safe_pick.span_index) {
                    seg.focus_kind = PreeditFocusKind::AmendPreview;
                }
            }
        }
        let mut all_cands = if let Some(base_top1) = hold.base_decode.candidates.first() {
            let mut v: Vec<CandidateView> = hold_list
                .iter()
                .map(|(c, _, tag)| {
                    let mut spans = base_top1.spans.clone();
                    if let Some(sp) = spans.get_mut(c.span_index) {
                        sp.surface = c.target_char.to_string();
                    }
                    if let Some((nb_idx, nb_ch)) = c.cascade_neighbor {
                        if let Some(sp) = spans.get_mut(nb_idx) {
                            sp.surface = nb_ch.to_string();
                        }
                    }
                    let text = if convert_trad {
                        crate::filter::simplified_to_traditional(&c.text)
                    } else {
                        c.text.clone()
                    };
                    CandidateView {
                        text,
                        score: c.final_score,
                        confidence: 0.0,
                        comment: Some(tag.clone()),
                        spans,
                        consumed_keys: hold.base_decode.active_key_count,
                        diff_ranges: Vec::new(),
                        amend_span_index: Some(c.span_index),
                        is_regime_fallback: false,
                    }
                })
                .collect();
            if let Some(first) = v.first() {
                let max_s = first.score;
                let sum: f64 = v.iter().map(|c| (c.score - max_s).exp()).sum::<f64>().max(1e-12);
                for c in v.iter_mut() {
                    c.confidence = ((c.score - max_s).exp() / sum).clamp(0.0, 1.0);
                }
            }
            populate_candidate_diff_ranges(&mut v, hold.base_decode.active_key_count);
            v
        } else {
            Vec::new()
        };
        let warning = format!("+{} · {}? 低置信跨位，默认保 1 码", hold.aux1, hold.aux2_char);
        let ui = AmendUiState {
            phase: AmendPhase::CapsuleAux2Hold,
            aux_keys: format!("{}{}", hold.aux1, hold.aux2_char),
            focus_span_index: hold_list.first().map(|(c, _, _)| c.span_index),
            pinned_count: hold.prev_pinned_patches.len(),
            warning: Some(warning),
            digit_pins_only: true,
        };
        let (page_index, total_pages, page_candidates) = take_page(&mut all_cands, self.config.page_size, 0);
        SessionSnapshot {
            committed: None,
            committed_history: self.committed_history.clone(),
            raw_display: parsed.raw_display.clone(),
            active_key_count: hold.base_decode.active_key_count,
            mode: InputMode::DualTrack,
            preedit_segments: segs,
            candidates: page_candidates,
            decode_us,
            last_event_note: "Amend Layer-2 guard (MohuZrm post-Stage-2): holding aux2 for confirmation".to_string(),
            config: self.config.clone(),
            page_index,
            total_pages,
            revision: self.revision,
            neural_pending: false,
            amend_ui: Some(ui),
        }
    }

    fn build_amend_mode_snapshot(
        &self,
        parsed: &ParsedBuffer,
        decode_us: u64,
        committed: Option<String>,
        neural_pending: bool,
        engine: &Engine,
    ) -> (SessionSnapshot, usize) {
        let eff_scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        let convert_trad = self.config.enable_post_filters && self.config.traditional_output;
        let pinned_ranges = self.pinned_ranges();

        let decorate_base_preedit = |base_decode: &DecodeOutput| -> Vec<tiger_types::PreeditSegment> {
            let mut segs = base_decode.preedit_segments.clone();
            let top1_ivs = base_decode
                .candidates
                .first()
                .map(|c| compute_span_key_intervals(&c.spans))
                .unwrap_or_default();
            let suspect_mask = self.compute_normal_suspect_mask(
                InputMode::DualTrack, &base_decode.candidates, base_decode.active_key_count, eff_scheme,
            );
            for seg in &mut segs {
                let Some(sp_idx) = seg.span_index else { continue };
                if let Some(iv) = top1_ivs.get(sp_idx) {
                    if pinned_ranges.iter().any(|p| p.start < iv.end && p.end > iv.start) {
                        seg.focus_kind = PreeditFocusKind::Pinned;
                        seg.suspect_level = 0;
                        continue;
                    }
                }
                if suspect_mask.get(sp_idx).copied().unwrap_or(0) > 0 {
                    seg.suspect_level = 1;
                }
            }
            segs
        };

        let make_plan_b_cand_view = |base_top1: &CandidateView, c: &PlanBCandidate, score: f64, comment: String, active_keys: usize| -> CandidateView {
            let mut spans = base_top1.spans.clone();
            if let Some(sp) = spans.get_mut(c.span_index) {
                sp.surface = c.target_char.to_string();
            }
            if let Some((nb_idx, nb_ch)) = c.cascade_neighbor {
                if let Some(sp) = spans.get_mut(nb_idx) {
                    sp.surface = nb_ch.to_string();
                }
            }
            let text = if convert_trad {
                crate::filter::simplified_to_traditional(&c.text)
            } else {
                c.text.clone()
            };
            CandidateView {
                text,
                score,
                confidence: 0.0,
                comment: Some(comment),
                spans,
                consumed_keys: active_keys,
                diff_ranges: Vec::new(),
                amend_span_index: Some(c.span_index),
                is_regime_fallback: false,
            }
        };

        let assign_softmax_conf = |cands: &mut [CandidateView]| {
            if let Some(first) = cands.first() {
                let max_s = first.score;
                let sum: f64 = cands.iter().map(|c| (c.score - max_s).exp()).sum::<f64>().max(1e-12);
                for c in cands.iter_mut() {
                    c.confidence = ((c.score - max_s).exp() / sum).clamp(0.0, 1.0);
                }
            }
        };

        let (preedit_segments, mut all_cands, active_key_count, amend_ui) = match &self.amend_state {
            AmendState::SlotEmpty { focus_span_index, char_cands, base_decode, .. }
            | AmendState::LockedFocus { focus_span_index, char_cands, base_decode, .. } => {
                let (phase, focus_kind, aux_keys) = match &self.amend_state {
                    AmendState::SlotEmpty { .. } => (AmendPhase::SlotEmpty, PreeditFocusKind::SoftSuspect, String::new()),
                    AmendState::LockedFocus { locked_aux, .. } => {
                        (AmendPhase::LockedFocus, PreeditFocusKind::LockedSolid, locked_aux.clone())
                    }
                    _ => unreachable!(),
                };
                let mut segs = decorate_base_preedit(base_decode);
                for seg in &mut segs {
                    if seg.span_index == Some(*focus_span_index) {
                        seg.focus_kind = focus_kind;
                    }
                }
                let focus_sp = base_decode.candidates.first().and_then(|c| c.spans.get(*focus_span_index));
                let span_key_len = focus_sp.map_or(0, |s| s.raw_code.chars().count());
                let mut cands: Vec<CandidateView> = char_cands
                    .iter()
                    .map(|cc| {
                        let simp = cc.ch.to_string();
                        let text = if convert_trad {
                            crate::filter::simplified_to_traditional(&simp)
                        } else {
                            simp.clone()
                        };
                        let spans = focus_sp.map(|sp| {
                            let mut s = sp.clone();
                            s.surface = simp;
                            vec![s]
                        }).unwrap_or_default();
                        CandidateView {
                            text,
                            score: cc.score,
                            confidence: 0.0,
                            comment: cc.comment.clone(),
                            spans,
                            consumed_keys: span_key_len,
                            diff_ranges: Vec::new(),
                            amend_span_index: Some(*focus_span_index),
                            is_regime_fallback: false,
                        }
                    })
                    .collect();
                assign_softmax_conf(&mut cands);
                let ui = AmendUiState {
                    phase,
                    aux_keys,
                    focus_span_index: Some(*focus_span_index),
                    pinned_count: self.pinned_patches.len(),
                    warning: self.amend_warning.clone(),
                    digit_pins_only: true,
                };
                (segs, cands, base_decode.active_key_count, ui)
            }
            AmendState::CapsuleAux1 { aux1, search_out, refined, base_decode, .. } => {
                let mut segs = decorate_base_preedit(base_decode);
                if let Some(top_pick) = search_out.shortlist.first() {
                    for seg in &mut segs {
                        if seg.span_index == Some(top_pick.span_index)
                            || top_pick.cascade_neighbor.is_some_and(|(nb, _)| seg.span_index == Some(nb))
                        {
                            seg.focus_kind = PreeditFocusKind::AmendPreview;
                        }
                    }
                }
                let mut cands = if search_out.shortlist.is_empty() {
                    base_decode.candidates.clone()
                } else if let Some(base_top1) = base_decode.candidates.first() {
                    let mut v: Vec<CandidateView> = search_out
                        .shortlist
                        .iter()
                        .map(|c| {
                            let sc = if *refined { c.final_score } else { c.prefilter_score };
                            let tag = if c.is_cascade {
                                format!("+{aux1}·级联")
                            } else {
                                format!("+{aux1}·钉死")
                            };
                            make_plan_b_cand_view(base_top1, c, sc, tag, base_decode.active_key_count)
                        })
                        .collect();
                    assign_softmax_conf(&mut v);
                    populate_candidate_diff_ranges(&mut v, base_decode.active_key_count);
                    v
                } else {
                    Vec::new()
                };
                let ui = AmendUiState {
                    phase: AmendPhase::CapsuleAux1,
                    aux_keys: aux1.clone(),
                    focus_span_index: search_out.shortlist.first().map(|c| c.span_index),
                    pinned_count: self.pinned_patches.len(),
                    warning: self.amend_warning.clone(),
                    digit_pins_only: true,
                };
                // Keep `cands` mutable for take_page below.
                let _ = &mut cands;
                (segs, cands, base_decode.active_key_count, ui)
            }
            AmendState::CapsuleAux2Hold { aux1, aux2_char, aux1_out, aux2_out, base_decode, .. } => {
                let mut segs = decorate_base_preedit(base_decode);
                let hold_list = build_aux2_hold_entries(aux1, *aux2_char, aux1_out, aux2_out);
                if let Some((safe_pick, _, _)) = hold_list.first() {
                    for seg in &mut segs {
                        if seg.span_index == Some(safe_pick.span_index) {
                            seg.focus_kind = PreeditFocusKind::AmendPreview;
                        }
                    }
                }
                let cands = if let Some(base_top1) = base_decode.candidates.first() {
                    let mut v: Vec<CandidateView> = hold_list
                        .iter()
                        .map(|(c, _, tag)| {
                            make_plan_b_cand_view(base_top1, c, c.final_score, tag.clone(), base_decode.active_key_count)
                        })
                        .collect();
                    assign_softmax_conf(&mut v);
                    populate_candidate_diff_ranges(&mut v, base_decode.active_key_count);
                    v
                } else {
                    Vec::new()
                };
                let ui = AmendUiState {
                    phase: AmendPhase::CapsuleAux2Hold,
                    aux_keys: format!("{aux1}{aux2_char}"),
                    focus_span_index: hold_list.first().map(|(c, _, _)| c.span_index),
                    pinned_count: self.pinned_patches.len(),
                    warning: self
                        .amend_warning
                        .clone()
                        .or_else(|| Some(format!("+{aux1} · {aux2_char}? 低置信跨位，默认保 1 码"))),
                    digit_pins_only: true,
                };
                (segs, cands, base_decode.active_key_count, ui)
            }
            AmendState::Normal => unreachable!(),
        };

        let (page_index, total_pages, page_candidates) = take_page(&mut all_cands, self.config.page_size, self.page_index);
        let snap = SessionSnapshot {
            committed,
            committed_history: self.committed_history.clone(),
            raw_display: parsed.raw_display.clone(),
            active_key_count,
            mode: InputMode::DualTrack,
            preedit_segments,
            candidates: page_candidates,
            decode_us,
            last_event_note: self.last_event_note.clone(),
            config: self.config.clone(),
            page_index,
            total_pages,
            revision: self.revision,
            neural_pending,
            amend_ui: Some(amend_ui),
        };
        (snap, page_index)
    }
}

fn build_aux2_hold_entries(
    aux1: &str,
    aux2_char: char,
    aux1_out: &PlanBSearchOutput,
    aux2_out: &PlanBSearchOutput,
) -> Vec<(PlanBCandidate, u8, String)> {
    let mut out = Vec::new();
    let safe_text = aux1_out.shortlist.first().map(|c| c.text.as_str());
    if let Some(a1) = aux1_out.shortlist.first() {
        out.push((a1.clone(), 1, format!("+{aux1}·保持安全")));
    }
    for (idx, a2) in aux2_out.shortlist.iter().enumerate() {
        if safe_text.is_some_and(|st| st == a2.text) {
            continue;
        }
        let tag = if idx == 0 {
            format!("+{aux1}{aux2_char}?·低置信")
        } else {
            format!("+{aux1}{aux2_char}·候选")
        };
        out.push((a2.clone(), 2, tag));
    }
    out
}

fn segment_key_bounds(segments: &[LatticeSegment]) -> Vec<Range<usize>> {
    let mut out = Vec::with_capacity(segments.len());
    let mut cursor = 0usize;
    for seg in segments {
        let len = match seg {
            LatticeSegment::Verbatim { raw, .. }
            | LatticeSegment::Ident { raw }
            | LatticeSegment::Cap { raw, .. }
            | LatticeSegment::Pinyin { raw, .. } => raw.chars().count(),
            LatticeSegment::Dual { keys } => keys.len(),
            LatticeSegment::Symbol { trigger } => trigger.chars().count(),
        };
        out.push(cursor..cursor + len);
        cursor += len;
    }
    out
}

/// Project committed `PinnedPatch`es onto finalized `chosen_spans` into Wave 1 `AmendCorrection`s
/// (`docs/AMEND.md` §4.2 & §4.3): reconciles against final surfaces, coalesces adjacent pure-CJK
/// patches up to 6 chars, extracts unprefixed `bare_code`, and enforces the Tiger `jx: 你 > 您` guard.
fn project_pinned_patches_to_amends(
    patches: &[PinnedPatch],
    chosen_spans: &[SpanDebug],
    effective_scheme: InputScheme,
    regime_tag: u8,
) -> Vec<AmendCorrection> {
    if patches.is_empty() || chosen_spans.is_empty() {
        return Vec::new();
    }
    let chosen_ivs = compute_span_key_intervals(chosen_spans);
    let align_key_range = |rk: &Range<usize>| -> Option<Range<usize>> {
        let lo = chosen_ivs.iter().position(|iv| iv.start == rk.start)?;
        let hi = chosen_ivs.iter().position(|iv| iv.end == rk.end)? + 1;
        (lo < hi).then_some(lo..hi)
    };

    let mut sorted_patches: Vec<&PinnedPatch> = patches.iter().collect();
    sorted_patches.sort_by_key(|p| p.raw_key_range.start);

    struct ProjectedItem {
        span_range: Range<usize>,
        rejected: String,
        preferred: String,
        score_gap: Option<f64>,
        aux_len: u8,
    }

    let mut items: Vec<ProjectedItem> = Vec::with_capacity(sorted_patches.len());
    for p in sorted_patches {
        // P1-4: Revalidate that the final committed spans at `p.raw_key_range` still match the
        // exact pinned surface before attributing this patch to learning.
        let Some(pin_sr) = align_key_range(&p.raw_key_range) else {
            continue;
        };
        if let ConstraintKind::ExactSurface { ref surface } = p.constraint.kind {
            let actual_pin: String = chosen_spans[pin_sr]
                .iter()
                .map(|sp| sp.surface.as_str())
                .collect();
            if actual_pin != *surface {
                continue;
            }
        }
        let resolved = p.cascade_merge.as_ref().and_then(|cm| {
            let sr = align_key_range(&cm.merged_raw_range)?;
            let all_cjk = chosen_spans[sr.clone()]
                .iter()
                .all(|sp| is_cjk_tiger_span_kind(sp.kind) && single_cjk_char(&sp.surface).is_some());
            all_cjk.then(|| (sr, cm.original_merged_rejected.clone()))
        }).or_else(|| {
            let sr = align_key_range(&p.raw_key_range)?;
            Some((sr, p.original_rejected_surface.clone()))
        });
        let Some((span_range, rejected)) = resolved else {
            continue;
        };
        let preferred: String = chosen_spans[span_range.clone()]
            .iter()
            .map(|sp| sp.surface.as_str())
            .collect();
        if preferred.is_empty() || rejected.is_empty() || preferred == rejected {
            continue;
        }
        items.push(ProjectedItem {
            span_range,
            rejected,
            preferred,
            score_gap: p.score_gap,
            aux_len: p.aux_len,
        });
    }

    // Coalesce immediately adjacent pure-CJK patches into `2..=6`-char compound amends (§4.2.3).
    items.sort_by_key(|it| (it.span_range.start, it.span_range.end));
    let mut coalesced: Vec<ProjectedItem> = Vec::with_capacity(items.len());
    for it in items {
        let can_merge = coalesced.last().is_some_and(|prev| {
            prev.span_range.end == it.span_range.start
                && (it.span_range.end - prev.span_range.start) <= 6
                && chosen_spans[prev.span_range.start..it.span_range.end]
                    .iter()
                    .all(|sp| is_cjk_tiger_span_kind(sp.kind) && single_cjk_char(&sp.surface).is_some())
        });
        if can_merge {
            if let Some(prev) = coalesced.last_mut() {
                prev.span_range.end = it.span_range.end;
                prev.rejected.push_str(&it.rejected);
                prev.preferred.push_str(&it.preferred);
                prev.score_gap = match (prev.score_gap, it.score_gap) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                };
                prev.aux_len = prev.aux_len.max(it.aux_len);
                continue;
            }
        }
        coalesced.push(it);
    }

    let mut out = Vec::with_capacity(coalesced.len());
    for it in coalesced {
        let bare_code = if it.span_range.len() == 1 {
            normalize_bare_code(&chosen_spans[it.span_range.start].raw_code)
        } else {
            extract_canonical_2code(&chosen_spans[it.span_range.clone()], effective_scheme)
                .map(|(c, _, _)| c)
                .unwrap_or_else(|| {
                    chosen_spans[it.span_range.clone()]
                        .iter()
                        .map(|sp| normalize_bare_code(&sp.raw_code))
                        .collect()
                })
        };
        if bare_code.is_empty() {
            continue;
        }
        // Hard Tiger `jx: 你 > 您` guard (§4.3.2): explicit amend allows this commit to output `您`
        // without ever writing `jx -> 您` into 2-code user habits.
        if effective_scheme == InputScheme::Tiger && bare_code == "jx" && it.preferred == "您" {
            continue;
        }
        out.push(AmendCorrection {
            scheme: effective_scheme,
            bare_code,
            rejected_surface: it.rejected,
            preferred_surface: it.preferred,
            span_range: it.span_range,
            score_gap: it.score_gap,
            regime_tag,
            aux_len: it.aux_len,
            left_cjk: None,
        });
    }
    out
}

fn compute_trailing_cap_summary(parsed: &ParsedBuffer, decoded: &DecodeOutput) -> Option<TrailingCapSummary> {
    let Some(LatticeSegment::Cap { raw, explicit_close: false }) = parsed.segments.last() else { return None };
    let seg_start = decoded.active_key_count.saturating_sub(raw.chars().count());
    let top = decoded.candidates.first()?;
    let (mut cursor, mut cap_len, mut zh_span_count, mut all_tail_complete_zh, mut has_tail) = (0usize, None, 0usize, true, false);
    for sp in &top.spans {
        let slen = sp.raw_code.chars().count();
        let (sp_start, sp_end) = (cursor, cursor + slen);
        cursor = sp_end;
        if sp_end <= seg_start { continue; }
        if cap_len.is_none() {
            if sp_start == seg_start && sp.kind == SpanKind::EngCap { cap_len = Some(slen); continue; }
            return None;
        }
        has_tail = true;
        if is_cjk_tiger_span_kind(sp.kind) || matches!(sp.kind, SpanKind::EngAuto | SpanKind::CustomPhrase | SpanKind::FastPhrase) {
            zh_span_count += 1;
        } else {
            all_tail_complete_zh = false;
        }
    }
    Some(TrailingCapSummary { cap_len: cap_len?, zh_span_count, all_tail_complete_zh: has_tail && all_tail_complete_zh })
}

pub(crate) fn replay_keystrokes_readonly(engine: &Engine, keystrokes: &str, config: &DecodeConfig) -> Session {
    let mut session = Session::new(DecodeConfig { enable_user_learning: false, ..config.clone() });
    for ch in keystrokes.chars() {
        let action = match ch {
            ' ' => KeyAction::Space, '\n' => KeyAction::Enter, '\u{0008}' | '⌫' => KeyAction::Backspace,
            c => KeyAction::Char { ch: c },
        };
        let _ = session.handle_key(engine, action);
    }
    session
}

fn parse_atoms(atoms: &[InputAtom]) -> ParsedBuffer {
    if atoms.is_empty() {
        return ParsedBuffer {
            segments: Vec::new(),
            raw_display: String::new(),
            literal_ascii: String::new(),
            structural_mode: InputMode::Idle,
        };
    }

    if atoms.iter().all(|a| matches!(a, InputAtom::DualChar(_))) {
        let mut keys = String::with_capacity(atoms.len());
        for &atom in atoms {
            if let InputAtom::DualChar(c) = atom {
                keys.push(c);
            }
        }
        let raw_display = keys.clone();
        let literal_ascii = keys.clone();
        return ParsedBuffer {
            segments: vec![LatticeSegment::Dual { keys }],
            raw_display,
            literal_ascii,
            structural_mode: InputMode::DualTrack,
        };
    }

    let (mut segments, mut mode) = (Vec::<LatticeSegment>::with_capacity(4), InputMode::Idle);

    for &atom in atoms {
        match atom {
            InputAtom::CapStart(c) => {
                let mut raw = String::with_capacity(16);
                raw.push(c);
                segments.push(LatticeSegment::Cap { raw, explicit_close: false });
                mode = InputMode::CapSpan;
            }
            InputAtom::CapAppend(c) => {
                if let Some(LatticeSegment::Cap { raw, .. }) = segments.last_mut() { raw.push(c); }
                else {
                    let mut raw = String::with_capacity(16);
                    raw.push(c);
                    segments.push(LatticeSegment::Cap { raw, explicit_close: false });
                }
                mode = InputMode::CapSpan;
            }
            InputAtom::CloseCapQuote => {
                if let Some(LatticeSegment::Cap { explicit_close, .. }) = segments.last_mut() { *explicit_close = true; }
                mode = InputMode::DualTrack;
            }
            InputAtom::OpenVerbatimQuote => {
                segments.push(LatticeSegment::Verbatim { raw: String::new(), is_open: true });
                mode = InputMode::VerbatimSpan;
            }
            InputAtom::CloseVerbatimQuote => {
                if let Some(LatticeSegment::Verbatim { is_open, .. }) = segments.last_mut() { *is_open = false; }
                mode = InputMode::DualTrack;
            }
            InputAtom::VerbatimChar(c) => {
                if let Some(LatticeSegment::Verbatim { raw, .. }) = segments.last_mut() { raw.push(c); }
                mode = InputMode::VerbatimSpan;
            }
            InputAtom::DualChar(c) => {
                if let Some(LatticeSegment::Dual { keys }) = segments.last_mut() { keys.push(c); }
                else {
                    let mut keys = String::with_capacity(atoms.len().min(32));
                    keys.push(c);
                    segments.push(LatticeSegment::Dual { keys });
                }
                mode = InputMode::DualTrack;
            }
            InputAtom::TailIdent { tail_len, ch } => {
                match segments.last_mut() {
                    Some(LatticeSegment::Dual { keys }) if tail_len > 0 => {
                        let split_at = keys.len() - tail_len.min(keys.len());
                        let mut ident = keys[split_at..].to_string();
                        keys.truncate(split_at);
                        if keys.is_empty() { segments.pop(); }
                        ident.push(ch);
                        segments.push(LatticeSegment::Ident { raw: ident });
                    }
                    Some(LatticeSegment::Cap { raw, explicit_close }) if !*explicit_close && tail_len > 0 => {
                        let chars: Vec<char> = raw.chars().collect();
                        let split_at = chars.len() - tail_len.min(chars.len().saturating_sub(1));
                        *raw = chars[..split_at].iter().collect();
                        *explicit_close = true;
                        let mut ident: String = chars[split_at..].iter().collect();
                        ident.push(ch);
                        segments.push(LatticeSegment::Ident { raw: ident });
                    }
                    Some(LatticeSegment::Ident { raw }) => raw.push(ch),
                    _ => segments.push(LatticeSegment::Ident { raw: ch.to_string() }),
                }
                mode = InputMode::DualTrack;
            }
            InputAtom::IdentChar(c) => {
                if let Some(LatticeSegment::Ident { raw }) = segments.last_mut() { raw.push(c); }
                else { segments.push(LatticeSegment::Ident { raw: c.to_string() }); }
                mode = InputMode::DualTrack;
            }
            InputAtom::OpenPinyinBacktick => {
                segments.push(LatticeSegment::Pinyin { raw: String::new(), is_open: true });
                mode = InputMode::ReverseLookup;
            }
            InputAtom::PinyinChar(c) => {
                if let Some(LatticeSegment::Pinyin { raw, .. }) = segments.last_mut() { raw.push(c); }
                else { segments.push(LatticeSegment::Pinyin { raw: c.to_string(), is_open: true }); }
                mode = InputMode::ReverseLookup;
            }
            InputAtom::QuickSymStart(c) => {
                segments.push(LatticeSegment::Symbol { trigger: c.to_string() });
                mode = InputMode::QuickSymbol;
            }
            InputAtom::QuickSymChar(c) => {
                if let Some(LatticeSegment::Symbol { trigger }) = segments.last_mut() { trigger.push(c); }
                else { segments.push(LatticeSegment::Symbol { trigger: c.to_string() }); }
                mode = InputMode::QuickSymbol;
            }
        }
    }

    let (mut raw_display, mut literal_ascii) = (String::with_capacity(atoms.len()), String::with_capacity(atoms.len()));
    for seg in &segments {
        match seg {
            LatticeSegment::Verbatim { raw, is_open } => {
                raw_display.push('\'');
                raw_display.push_str(raw);
                if !*is_open { raw_display.push('\''); }
                literal_ascii.push_str(raw);
            }
            LatticeSegment::Ident { raw } => {
                raw_display.push_str(raw);
                literal_ascii.push_str(raw);
            }
            LatticeSegment::Cap { raw, explicit_close } => {
                raw_display.push_str(raw);
                if *explicit_close { raw_display.push('\''); }
                literal_ascii.push_str(raw);
            }
            LatticeSegment::Dual { keys } => {
                raw_display.push_str(keys);
                literal_ascii.push_str(keys);
            }
            LatticeSegment::Pinyin { raw, .. } => {
                raw_display.push('`');
                raw_display.push_str(raw);
                literal_ascii.push_str(raw);
            }
            LatticeSegment::Symbol { trigger } => {
                raw_display.push_str(trigger);
                literal_ascii.push_str(trigger);
            }
        }
    }

    ParsedBuffer { segments, raw_display, literal_ascii, structural_mode: mode }
}

#[inline]
fn resolve_effective_mode(parsed: &ParsedBuffer, decoded: &DecodeOutput) -> InputMode {
    if parsed.structural_mode == InputMode::CapSpan && !decoded.trailing_cap_active { InputMode::DualTrack } else { parsed.structural_mode }
}

#[inline]
fn atom_key_count(atom: InputAtom) -> usize {
    usize::from(matches!(
        atom,
        InputAtom::CapStart(_) | InputAtom::CapAppend(_) | InputAtom::VerbatimChar(_) | InputAtom::DualChar(_)
        | InputAtom::TailIdent { .. } | InputAtom::IdentChar(_) | InputAtom::PinyinChar(_)
        | InputAtom::QuickSymStart(_) | InputAtom::QuickSymChar(_)
    ))
}

#[inline]
fn is_closing_atom(atom: InputAtom) -> bool {
    matches!(atom, InputAtom::CloseCapQuote | InputAtom::CloseVerbatimQuote)
}

fn drop_leading_key_atoms(atoms: &mut Vec<InputAtom>, keys_to_drop: usize) {
    if keys_to_drop == 0 { return; }
    let (mut dropped_keys, mut cut) = (0usize, 0usize);
    while cut < atoms.len() && dropped_keys < keys_to_drop {
        dropped_keys += atom_key_count(atoms[cut]);
        cut += 1;
    }
    while cut < atoms.len() && is_closing_atom(atoms[cut]) { cut += 1; }
    atoms.drain(0..cut);

    for atom in atoms.iter_mut() {
        match *atom {
            InputAtom::CapAppend(c) if c.is_ascii_lowercase() => { *atom = InputAtom::DualChar(c); }
            InputAtom::CapAppend(c) if c.is_ascii_uppercase() => { *atom = InputAtom::CapStart(c); break; }
            _ => break,
        }
    }
}

/// Atom-level raw-key interval deletion for `LockedFocus + Backspace` (`docs/AMEND.md` §2.4.3):
/// deletes key positions `[del_start..del_end)`, strips emptied paired quotes/backticks/close-caps,
/// downgrades orphaned `CapAppend`s, and recalculates surviving `TailIdent.tail_len`.
fn delete_atom_key_interval(atoms: &mut Vec<InputAtom>, del_start: usize, del_end: usize) {
    if del_start >= del_end || atoms.is_empty() {
        return;
    }

    // 1. Filter out key-bearing atoms inside `[del_start..del_end)` and adjust `TailIdent.tail_len`.
    let mut kept: Vec<InputAtom> = Vec::with_capacity(atoms.len());
    let mut key_pos = 0usize;
    for &atom in atoms.iter() {
        let kc = atom_key_count(atom);
        if kc == 0 {
            kept.push(atom);
            continue;
        }
        let pos = key_pos;
        key_pos += kc;
        if pos >= del_start && pos < del_end {
            continue;
        }
        match atom {
            InputAtom::TailIdent { tail_len, ch } => {
                let pull_start = pos.saturating_sub(tail_len);
                let new_tail_len = (pull_start..pos)
                    .filter(|&k| k < del_start || k >= del_end)
                    .count();
                kept.push(InputAtom::TailIdent { tail_len: new_tail_len, ch });
            }
            other => kept.push(other),
        }
    }

    // 2. Clean up emptied control pairs (Verbatim quotes, Pinyin backtick) and normalize Cap groups.
    let mut cleaned: Vec<InputAtom> = Vec::with_capacity(kept.len());
    let mut i = 0usize;
    while i < kept.len() {
        match kept[i] {
            InputAtom::OpenVerbatimQuote => {
                let mut j = i + 1;
                let mut has_body = false;
                while j < kept.len() && !matches!(kept[j], InputAtom::CloseVerbatimQuote) {
                    if matches!(kept[j], InputAtom::VerbatimChar(_)) {
                        has_body = true;
                    }
                    j += 1;
                }
                if has_body {
                    let end = if j < kept.len() { j + 1 } else { j };
                    cleaned.extend_from_slice(&kept[i..end]);
                    i = end;
                } else {
                    i = if j < kept.len() { j + 1 } else { j };
                }
            }
            InputAtom::CloseVerbatimQuote => {
                i += 1;
            }
            InputAtom::OpenPinyinBacktick => {
                let mut j = i + 1;
                let mut has_body = false;
                while j < kept.len() && matches!(kept[j], InputAtom::PinyinChar(_)) {
                    has_body = true;
                    j += 1;
                }
                if has_body {
                    cleaned.extend_from_slice(&kept[i..j]);
                }
                i = j;
            }
            InputAtom::CloseCapQuote => {
                // Keep CloseCapQuote ONLY if immediately preceded by an open CapStart/CapAppend group.
                if matches!(cleaned.last(), Some(InputAtom::CapStart(_) | InputAtom::CapAppend(_))) {
                    cleaned.push(InputAtom::CloseCapQuote);
                }
                i += 1;
            }
            InputAtom::CapAppend(c) => {
                if matches!(cleaned.last(), Some(InputAtom::CapStart(_) | InputAtom::CapAppend(_))) {
                    cleaned.push(InputAtom::CapAppend(c));
                } else if c.is_ascii_uppercase() {
                    cleaned.push(InputAtom::CapStart(c));
                } else if c.is_ascii_lowercase() {
                    cleaned.push(InputAtom::DualChar(c));
                } else {
                    cleaned.push(InputAtom::IdentChar(c));
                }
                i += 1;
            }
            other => {
                cleaned.push(other);
                i += 1;
            }
        }
    }

    *atoms = cleaned;
}

pub fn encode_sentence_hint_impl(
    sentence: &str, enable_stem2: bool, dict: &TigerDict, lexicon: &EnglishLexicon, pack_overlay: &PackOverlay,
) -> String {
    #[derive(Clone)]
    enum HintPiece { Zh(char), Ascii(String), Space, Other(char) }

    let is_tok = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | ':');
    let (mut pieces, mut chars) = (Vec::new(), sentence.chars().peekable());
    while let Some(ch) = chars.next() {
        if is_cjk_char(ch) || dict.contains_char(ch) {
            pieces.push(HintPiece::Zh(ch));
        } else if is_tok(ch) {
            let mut tok = String::from(ch);
            while let Some(&nc) = chars.peek().filter(|&&nc| is_tok(nc)) { tok.push(nc); chars.next(); }
            pieces.push(HintPiece::Ascii(tok));
        } else if ch == ' ' {
            pieces.push(HintPiece::Space);
        } else {
            pieces.push(HintPiece::Other(ch));
        }
    }

    let mut filtered: Vec<HintPiece> = Vec::with_capacity(pieces.len());
    for (i, piece) in pieces.iter().enumerate() {
        if matches!(piece, HintPiece::Space) && i > 0 {
            let (left_zh, left_en) = (matches!(filtered.last(), Some(HintPiece::Zh(_))), matches!(filtered.last(), Some(HintPiece::Ascii(_))));
            let (right_zh, right_en) = (matches!(pieces.get(i + 1), Some(HintPiece::Zh(_))), matches!(pieces.get(i + 1), Some(HintPiece::Ascii(_))));
            if (left_zh && right_en) || (left_en && right_zh) { continue; }
        }
        filtered.push(piece.clone());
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
                    if let Some(c1) = dict.char_meta(*ch).and_then(|m| m.one_jian_code.as_deref()) { out.push_str(c1); continue; }
                }
                match dict.optimal_sentence_code(*ch, enable_stem2) { Some(code) => out.push_str(&code), None => out.push(*ch) }
            }
            HintPiece::Ascii(tok) => {
                let first = tok.chars().next().unwrap_or(' ');
                if first.is_ascii_uppercase() && tok.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')) {
                    out.push_str(tok);
                    if next_is_zh_or_lower { out.push('\''); }
                } else {
                    let bare_lower = tok.bytes().all(|b| b.is_ascii_lowercase()) && tok.len() >= 3 && {
                        pack_overlay.lookup_en(tok).or_else(|| lexicon.exact(tok)).is_some_and(|e| {
                            tok.len() >= 5 || (e.surface == *tok && (e.is_tech || tok.len() == 4)) || (e.surface.eq_ignore_ascii_case(tok) && e.surface != *tok)
                        })
                    };
                    if bare_lower { out.push_str(tok); } else { out.push('\''); out.push_str(tok); out.push('\''); }
                }
            }
            HintPiece::Space => out.push(' '),
            HintPiece::Other(c) => out.push(*c),
        }
    }
    out
}

#[inline] fn normalize_raw_keys(s: &str) -> String { s.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_lowercase()).collect() }
#[inline] fn is_en_span_kind(kind: SpanKind) -> bool { matches!(kind, SpanKind::EngAuto | SpanKind::EngCap | SpanKind::EngVerbatim) }

fn expand_partial_tail_retype(
    kept_prefix_spans: &[(String, String, SpanKind)],
    new_tail_span: &SpanDebug,
    rejected_char: char,
    scheme: InputScheme,
    lm: &crate::lm::ZhLm,
    pack_overlay: Option<&PackOverlay>,
) -> Option<(String, String, String)> {
    let mut combined: Vec<SpanDebug> = Vec::with_capacity(kept_prefix_spans.len() + 1);
    for (rc, surf, kind) in kept_prefix_spans {
        combined.push(SpanDebug {
            raw_code: rc.clone(),
            surface: surf.clone(),
            kind: *kind,
            dict_rank: 1,
            lm_score: 0.0,
            tier_delta: 0.0,
            rank_penalty: 0.0,
            cs_delta: 0.0,
            user_delta: 0.0,
            annotation: None,
            total_span_score: 0.0,
        });
    }
    let target_idx = combined.len();
    combined.push(new_tail_span.clone());
    let exp = expand_single_char_diverging_window(&combined, target_idx, Some(rejected_char), lm, pack_overlay)?;
    let (canon_2code, exp_pref, _) = extract_canonical_2code(&combined[exp.clone()], scheme)?;
    let mut exp_rej = String::with_capacity(exp_pref.len());
    for (ri, sp) in combined[exp.clone()].iter().enumerate() {
        if exp.start + ri == target_idx {
            exp_rej.push(rejected_char);
        } else {
            exp_rej.push_str(&sp.surface);
        }
    }
    (!canon_2code.is_empty() && exp_rej != exp_pref).then_some((canon_2code, exp_rej, exp_pref))
}

#[inline]
fn crosses_modality_or_case(cur_kind: SpanKind, cur_surface: &str, other_kind: SpanKind, other_surface: &str) -> bool {
    let crosses_zh_en = (is_en_span_kind(cur_kind) && is_cjk_tiger_span_kind(other_kind))
        || (is_cjk_tiger_span_kind(cur_kind) && is_en_span_kind(other_kind));
    let changes_case = cur_surface.chars().any(|c| c.is_ascii_alphabetic())
        && other_surface.eq_ignore_ascii_case(cur_surface) && other_surface != cur_surface;
    crosses_zh_en || changes_case
}

fn minimal_diverging_slice<'a, T>(
    chosen_spans: &[SpanDebug], other_items: &'a [T], chosen_key_len: impl Fn(&SpanDebug) -> usize,
    other_extract: impl Fn(&'a T) -> (usize, &'a str), require_full_other: bool, pangu_spacing: bool,
) -> Option<(String, String, String, usize, usize)> {
    let (mut chosen_iv, mut c_end) = (Vec::with_capacity(chosen_spans.len()), 0usize);
    for sp in chosen_spans {
        let len = chosen_key_len(sp);
        chosen_iv.push((c_end, c_end + len, sp));
        c_end += len;
    }
    if c_end == 0 { return None; }

    let (mut other_iv, mut o_end, mut o_hi_opt) = (Vec::with_capacity(other_items.len()), 0usize, None);
    for item in other_items {
        let (len, surf) = other_extract(item);
        other_iv.push((o_end, o_end + len, surf));
        o_end += len;
        if !require_full_other {
            if o_end == c_end { o_hi_opt = Some(other_iv.len()); break; }
            if o_end > c_end { break; }
        }
    }
    let mut o_hi = if require_full_other {
        if o_end != c_end { return None; }
        other_iv.len()
    } else {
        o_hi_opt?
    };

    let (mut c_lo, mut o_lo, mut c_hi) = (0usize, 0usize, chosen_iv.len());
    while c_lo < c_hi && o_lo < o_hi {
        let ((cs, ce, csp), (os, oe, osurf)) = (chosen_iv[c_lo], other_iv[o_lo]);
        if cs == os && ce == oe && csp.surface == osurf { c_lo += 1; o_lo += 1; } else { break; }
    }
    if c_lo == c_hi && o_lo == o_hi { return None; }
    while c_hi > c_lo && o_hi > o_lo {
        let ((cs, ce, csp), (os, oe, osurf)) = (chosen_iv[c_hi - 1], other_iv[o_hi - 1]);
        if cs == os && ce == oe && csp.surface == osurf { c_hi -= 1; o_hi -= 1; } else { break; }
    }

    let (mut div_raw, mut pref_text, mut rej_text) = (String::new(), String::new(), String::new());
    for &(_, _, csp) in &chosen_iv[c_lo..c_hi] {
        div_raw.push_str(&normalize_raw_keys(&csp.raw_code));
        append_with_pangu(&mut pref_text, &csp.surface, pangu_spacing);
    }
    for &(_, _, osurf) in &other_iv[o_lo..o_hi] {
        append_with_pangu(&mut rej_text, osurf, pangu_spacing);
    }
    (!div_raw.is_empty() && !rej_text.is_empty() && !pref_text.is_empty() && rej_text != pref_text)
        .then_some((div_raw, rej_text, pref_text, c_lo, c_hi))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINI_YAML: &str = "...\n人\t2289348\tjr\n仅\t92355\tjr\n写\t109315\twf\n个\t1485568\tjg\n服\t127960\tvz\n务\t178334\ths\n调\t121390\tsmg\n用\t607554\tty\n";
    const MINI_EN: &str = "rust\trust\t-7.6\t1\ncode\tcode\t-6.6\t1\n";
    const MINI_LM: &str = "U\t人\t-4.7\nU\t仅\t-6.0\nU\t写\t-7.3\nU\t个\t-5.1\nU\t服\t-7.1\nU\t务\t-6.9\nU\t调\t-7.2\nU\t用\t-5.9\nB\t写个\t-2.2\nB\t服务\t-1.0\nB\t调用\t-1.1\nW\t服务\t2.0\nW\t调用\t2.0\n";

    fn mini_engine() -> Engine { Engine::from_parts(MINI_YAML, MINI_EN, MINI_LM).unwrap() }

    fn feed_chars(session: &mut Session, engine: &Engine, seq: &str) -> SessionSnapshot {
        let mut last = session.snapshot(engine);
        for ch in seq.chars() { last = session.handle_key(engine, KeyAction::Char { ch }); }
        last
    }

    #[test]
    fn test_sync_context_preserves_preedit() {
        let engine = mini_engine();
        let mut session = Session::new(DecodeConfig::default());
        feed_chars(&mut session, &engine, "wf");
        session.sync_context(&"测".repeat(80));
        let snap = session.snapshot(&engine);
        assert_eq!((snap.committed_history.chars().count(), snap.raw_display.as_str(), snap.candidates[0].text.as_str()), (64, "wf", "写"));
    }

    #[test]
    fn test_secure_input_passthrough_no_mutation() {
        let engine = mini_engine();
        let mut session = Session::new(DecodeConfig::default());
        feed_chars(&mut session, &engine, "wf");
        let sec = session.process_key_with_live_context(&engine, KeyAction::Char { ch: 'j' }, true, None);
        assert!(sec.mode == InputMode::Idle && sec.candidates.is_empty() && sec.committed.is_none());
        let after = session.snapshot(&engine);
        assert!(after.raw_display == "wf" && after.committed_history.is_empty() && engine.user_store_summary().habit_count == 0);
    }

    #[test]
    fn test_live_context_entity_boost() {
        let engine = mini_engine();
        let mut session = Session::new(DecodeConfig::default());
        assert_eq!(feed_chars(&mut session, &engine, "jr").candidates[0].text, "人");
        session.reset(true, &engine);
        let live = HashMap::from([("仅".to_string(), 4.5)]);
        session.process_key_with_live_context(&engine, KeyAction::Char { ch: 'j' }, false, Some(&live));
        assert_eq!(session.process_key_with_live_context(&engine, KeyAction::Char { ch: 'r' }, false, Some(&live)).candidates[0].text, "仅");
    }

    #[test]
    fn test_incremental_cache_parity() {
        let engine = mini_engine();
        let cfg = DecodeConfig::default();
        let snap = feed_chars(&mut Session::new(cfg.clone()), &engine, "wfjgvzhssmgty");
        assert_eq!(snap.candidates[0].text, "写个服务调用");
        let fresh = Session::new(cfg).handle_sequence_fast(&engine, "wfjgvzhssmgty");
        assert!(snap.candidates[0].text == fresh.candidates[0].text && (snap.candidates[0].score - fresh.candidates[0].score).abs() < 1e-9);
    }

    #[test]
    fn test_candidate_paging_next_prev_bounds_and_selection() {
        let engine = mini_engine();
        let mut session = Session::new(DecodeConfig { page_size: 1, ..DecodeConfig::default() });
        let p0 = feed_chars(&mut session, &engine, "jr");
        assert!(p0.page_index == 0 && p0.total_pages >= 2 && p0.candidates[0].text == "人");
        let total_pages = p0.total_pages;

        let still_p0 = session.process_key(&engine, KeyAction::PagePrev);
        assert!(still_p0.page_index == 0 && still_p0.candidates[0].text == "人");
        let p1 = session.process_key(&engine, KeyAction::PageNext);
        assert_eq!((p1.page_index, p1.total_pages, p1.candidates[0].text.as_str()), (1, total_pages, "仅"));

        let mut last = p1;
        while last.page_index + 1 < total_pages { last = session.process_key(&engine, KeyAction::PageNext); }
        assert_eq!(session.process_key(&engine, KeyAction::PageNext).page_index, total_pages - 1);
        while session.page_index > 1 { session.process_key(&engine, KeyAction::PagePrev); }
        let committed = session.process_key(&engine, KeyAction::SelectCandidate { index: 1 });
        assert_eq!((committed.committed.as_deref(), committed.page_index, committed.total_pages, committed.raw_display.as_str()), (Some("仅"), 0, 1, ""));
    }

    #[test]
    fn test_partial_prefix_commit_preserves_trailing_raw_keys() {
        let engine = mini_engine();
        let mut session = Session::new(DecodeConfig { page_size: 16, ..DecodeConfig::default() });
        let before = feed_chars(&mut session, &engine, "wfjg");
        assert_eq!((before.raw_display.as_str(), before.active_key_count), ("wfjg", 4));
        let partial_idx = before.candidates.iter().position(|c| c.consumed_keys == 2 && c.text == "写").unwrap() + 1;
        let after = session.process_key(&engine, KeyAction::SelectCandidate { index: partial_idx });
        assert_eq!((after.committed.as_deref(), after.committed_history.as_str(), after.raw_display.as_str(), after.active_key_count, after.page_index, after.candidates[0].text.as_str()), (Some("写"), "写", "jg", 2, 0, "个"));
    }

    #[test]
    fn test_session_revision_two_phase_defer_refine_and_space_commit() {
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::TinyTransformerLm;

        let mut engine = mini_engine();
        let nn_cfg = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: 20.0, ..SyntheticConfig::default() };
        engine.set_neural(TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&nn_cfg, &['人', '仅'], &[(6, 0.0), (7, 8.0)], true)).unwrap());

        let mut session = Session::new(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
        assert_eq!(session.revision(), 0);
        let s1 = session.process_key_with_options(&engine, KeyAction::Char { ch: 'j' }, false, None, None, true);
        assert!(s1.revision == 1 && s1.neural_pending);
        let s2 = session.process_key_with_options(&engine, KeyAction::Char { ch: 'r' }, false, None, None, true);
        assert!(s2.revision == 2 && s2.neural_pending && s2.candidates[0].text == "人" && !session.last_step_telemetry().0);

        let sec = session.process_key_with_options(&engine, KeyAction::Char { ch: 'x' }, true, None, None, true);
        assert!(sec.revision == 2 && !sec.neural_pending);

        let seq = AtomicU64::new(10);
        assert!(session.refine_pending_neural(&engine, None, Some(NeuralCancelToken::new(&seq, 9))).is_none());
        assert!(!session.last_step_telemetry().0);

        let refined = session.refine_pending_neural(&engine, None, Some(NeuralCancelToken::new(&seq, 10))).unwrap();
        assert!(refined.revision == 2 && !refined.neural_pending && refined.committed.is_none() && refined.candidates[0].text == "仅" && session.last_step_telemetry().0);

        let rst = session.reset(true, &engine);
        assert!(rst.revision == 3 && !rst.neural_pending);
        session.process_key_with_options(&engine, KeyAction::Char { ch: 'j' }, false, None, None, true);
        let fast_jr = session.process_key_with_options(&engine, KeyAction::Char { ch: 'r' }, false, None, None, true);
        assert!(fast_jr.neural_pending && fast_jr.candidates[0].text == "人");

        let commit = session.process_key_with_options(&engine, KeyAction::Space, false, None, None, true);
        assert!(!commit.neural_pending && commit.committed.as_deref() == Some("仅") && commit.revision > fast_jr.revision);
    }

    #[test]
    fn test_detached_refinement_rejects_stale_revision_and_cancelled_output() {
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::TinyTransformerLm;
        let mut engine = mini_engine();
        let cfg = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: 20.0, ..SyntheticConfig::default() };
        engine.set_neural(TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&cfg, &['人', '仅'], &[(6, 0.0), (7, 8.0)], true)).unwrap());
        let mut session = Session::new(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
        let generation = AtomicU64::new(1);
        let token = NeuralCancelToken::new(&generation, 1);
        let mut cache = IncrementalDecodeCache::new();
        for ch in "jr".chars() { session.process_key_with_options(&engine, KeyAction::Char { ch }, false, None, None, true); }
        let input = session.capture_pending_neural_input(&engine).unwrap();
        // A key can be processed while a detached input is owned by the worker.
        session.process_key_with_options(&engine, KeyAction::Char { ch: 'j' }, false, None, None, true);
        let output = input.decode(&engine, None, token, &mut cache).unwrap();
        assert!(session.commit_refined_neural_output(&engine, &mut Some(output), token).is_none());
        let input = session.capture_pending_neural_input(&engine).unwrap();
        let output = input.decode(&engine, None, token, &mut cache).unwrap();
        generation.store(2, std::sync::atomic::Ordering::Relaxed);
        assert!(session.commit_refined_neural_output(&engine, &mut Some(output), token).is_none());
        let token = NeuralCancelToken::new(&generation, 2);
        let output = session.capture_pending_neural_input(&engine).unwrap().decode(&engine, None, token, &mut cache).unwrap();
        let refined = session.commit_refined_neural_output(&engine, &mut Some(output), token).unwrap();
        assert_eq!(refined.revision, session.revision());
        assert!(!refined.neural_pending);
    }

    #[test]
    fn test_p1_3_detached_refinement_rejects_out_of_band_store_pack_and_engine_revisions() {
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::TinyTransformerLm;
        use tiger_types::UpsertPhraseRequest;

        let mut engine = mini_engine();
        let nn_cfg = SyntheticConfig { alpha_3g: 0.05, eos_w_3g: 0.0, gate_tau_3g: 20.0, ..SyntheticConfig::default() };
        engine.set_neural(TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&nn_cfg, &['写', '人', '仅'], &[], true)).unwrap());

        let cfg = DecodeConfig {
            enable_user_learning: true,
            ..DecodeConfig::default()
        };
        let mut session = Session::new(cfg);
        // Explicitly reinforce "写仅" on "wfjr" so "仅" dominates "jr" via user habit.
        for _ in 0..4 {
            let snap = feed_chars(&mut session, &engine, "wfjr");
            let idx = snap.candidates.iter().position(|c| c.text == "写仅").unwrap() + 1;
            session.handle_key(&engine, KeyAction::SelectCandidate { index: idx });
            session.reset(true, &engine);
        }

        let generation = AtomicU64::new(1);
        let token = NeuralCancelToken::new(&generation, 1);
        let mut cache = IncrementalDecodeCache::new();
        for ch in "wfjrwf".chars() {
            session.process_key_with_options(&engine, KeyAction::Char { ch }, false, None, None, true);
        }

        // 1. Capture PendingNeuralInput BEFORE forget_user_habit / custom phrase mutation, decode pre-forget, then mutate store_revision.
        let pending_store = session.capture_pending_neural_input(&engine).unwrap();
        let output_store = pending_store.decode(&engine, None, token, &mut cache).unwrap();
        assert_eq!(output_store.normal_decoded().unwrap().candidates[0].text, "写仅写", "habit-reinforced pre-forget decode should pick 写仅写");
        assert!(engine.forget_user_habit("仅").unwrap() > 0, "expected habit rows for 仅 to be forgotten");
        engine.upsert_custom_phrase(UpsertPhraseRequest {
            id: None, code: "zz".into(), content: "测试".into(), comment: String::new(), sort_order: 1, enabled: true, input_scheme: None,
        }).unwrap();
        assert!(session.commit_refined_neural_output(&engine, &mut Some(output_store), token).is_none());

        // 2. Capture PendingNeuralInput, register & enable a pack advancing pack_revision, verify commit rejects.
        let pending_pack = session.capture_pending_neural_input(&engine).unwrap();
        let output_pack = pending_pack.decode(&engine, None, token, &mut cache).unwrap();
        engine.register_pack_from_tsv(r#"{"id":"dev","name":"Dev"}"#, Some("tokio\ttokio\t-5.0\t1\n"), None).unwrap();
        engine.set_enabled_packs(&["dev".to_string()]);
        assert!(session.commit_refined_neural_output(&engine, &mut Some(output_pack), token).is_none());

        // 3. Capture PendingNeuralInput, override neural params advancing engine_revision, verify commit rejects.
        let pending_eng = session.capture_pending_neural_input(&engine).unwrap();
        let output_eng = pending_eng.decode(&engine, None, token, &mut cache).unwrap();
        engine.override_neural_params(Some(0.10), None, None);
        assert!(session.commit_refined_neural_output(&engine, &mut Some(output_eng), token).is_none());

        // Subsequent Space commit must decode against current post-forget store state ("写人写"), not forgotten "仅".
        let committed = session.handle_key(&engine, KeyAction::Space);
        assert_eq!(committed.committed.as_deref(), Some("写人写"));
    }

    #[test]
    fn test_p0_6_commit_stage2_never_preempted_by_cancelled_token() {
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::TinyTransformerLm;

        let mut engine = mini_engine();
        let nn_cfg = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: 20.0, ..SyntheticConfig::default() };
        engine.set_neural(TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&nn_cfg, &['人', '仅'], &[(6, 0.0), (7, 8.0)], true)).unwrap());

        let cfg = DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() };
        let seq = AtomicU64::new(99);
        for (act, expected) in [
            (KeyAction::Space, "仅"),
            (KeyAction::Char { ch: '.' }, "仅。"),
            (KeyAction::Char { ch: ';' }, "仅；"),
            (KeyAction::SelectCandidate { index: 1 }, "仅"),
        ] {
            let mut s = Session::new(cfg.clone());
            s.process_key_with_options(&engine, KeyAction::Char { ch: 'j' }, false, None, None, true);
            s.process_key_with_options(&engine, KeyAction::Char { ch: 'r' }, false, None, None, true);
            assert_eq!(s.process_key_with_options(&engine, act, false, None, Some(NeuralCancelToken::new(&seq, 1)), true).committed.as_deref(), Some(expected));
        }
    }

    #[test]
    fn test_p1_5_capspan_partial_prefix_drain_githubwfjg() {
        let engine = Engine::from_parts(MINI_YAML, "github\tGitHub\t-5.0\t1\n", MINI_LM).unwrap();
        let mut session = Session::new(DecodeConfig { page_size: 16, ..DecodeConfig::default() });
        let snap = feed_chars(&mut session, &engine, "GitHubwfjg");
        assert_eq!(snap.candidates[0].text, "GitHub 写个");
        let gh_idx = snap.candidates.iter().position(|c| c.text == "GitHub" && c.consumed_keys == 6).unwrap() + 1;
        let after = session.process_key(&engine, KeyAction::SelectCandidate { index: gh_idx });
        assert_eq!((after.committed.as_deref(), after.raw_display.as_str(), after.candidates[0].text.as_str(), after.mode), (Some("GitHub"), "wfjg", "写个", InputMode::DualTrack));
    }

    #[test]
    fn test_r2_p0_2_capspan_explicit_quote_and_camelcase_identifiers() {
        let yaml = "...\n写\t500000\twf\n个\t500000\tjg\n用\t500000\tty\n在\t500000\tng\n记\t500000\tsv\n录\t500000\tjb\n做\t500000\tjf\n模\t500000\tlm\n型\t500000\tmq\n上\t500000\tyf\n的\t500000\tuni\n人\t500000\tjj\n甲\t500000\tgr\n乙\t500000\tbr\n丙\t500000\tew\n丁\t500000\tug\n戊\t500000\tgi\n";
        let en = "github\tGitHub\t-5.05\t1\npost\tpost\t-7.90\t0\nsafe\tsafe\t-9.43\t0\nghost\tghost\t-10.66\t0\nhome\thome\t-6.92\t0\ntail\ttail\t-10.92\t0\nbyte\tbyte\t-10.93\t0\nwind\twind\t-9.75\t0\nbase\tbase\t-9.21\t0\nface\tface\t-9.20\t0\nsql\tSQL\t-5.35\t1\nhuge\thuge\t-9.34\t0\nobserved\tobserved\t-10.25\t0\n";
        let engine = Engine::from_parts(yaml, en, "").unwrap();
        let type_seq = |seq: &str| { let mut s = Session::new(DecodeConfig::default()); let last = feed_chars(&mut s, &engine, seq); (s, last) };

        let (s_obs, snap_obs) = type_seq("jftyObsidian'svjb");
        assert_eq!((snap_obs.mode, snap_obs.candidates[0].text.as_str()), (InputMode::DualTrack, "做用 Obsidian 记录"));
        assert!(matches!(s_obs.parsed_segments().as_slice(), [LatticeSegment::Dual { .. }, LatticeSegment::Cap { raw, explicit_close: true }, LatticeSegment::Dual { .. }] if raw == "Obsidian"));

        let (s_hf, snap_hf) = type_seq("jjHuggingFace'lmmq");
        assert_eq!((snap_hf.mode, snap_hf.candidates[0].text.as_str()), (InputMode::DualTrack, "人 HuggingFace 模型"));
        assert!(matches!(s_hf.parsed_segments().as_slice(), [LatticeSegment::Dual { .. }, LatticeSegment::Cap { raw, explicit_close: true }, LatticeSegment::Dual { .. }] if raw == "HuggingFace"));

        let (s_pg, snap_pg) = type_seq("PostgreSQL'");
        assert_eq!((snap_pg.mode, snap_pg.candidates[0].text.as_str()), (InputMode::DualTrack, "PostgreSQL"));
        assert!(matches!(s_pg.parsed_segments().as_slice(), [LatticeSegment::Cap { raw, explicit_close: true }] if raw == "PostgreSQL"));

        for word in ["Safetensors", "Ghostty", "Homebrew", "Tailwind", "Bytebase"] {
            let (s_w, snap_w) = type_seq(&format!("{word}'wfjg"));
            assert_eq!(snap_w.candidates[0].text, format!("{word} 写个"));
            assert!(matches!(s_w.parsed_segments().as_slice(), [LatticeSegment::Cap { raw, explicit_close: true }, LatticeSegment::Dual { .. }] if raw == word));
        }
        assert_eq!(type_seq("GitHubyf'go'wfjg").1.candidates[0].text, "GitHub 上 go 写个");
        assert_eq!(type_seq("GitHubyfuniPR").1.candidates[0].text, "GitHub 上的 PR");
    }

    #[test]
    fn test_r2_p1_2_closed_cap_verbatim_digit_select_and_githubwf_partial_commit() {
        let engine = Engine::from_parts("...\n写\t500000\twf\n些\t100000\twf\n个\t500000\tjg\n", "github\tGitHub\t-5.0\t1\n", "").unwrap();
        let after_digit = feed_chars(&mut Session::new(DecodeConfig::default()), &engine, "wfjgGitHub'1");
        assert!(after_digit.committed.as_deref() == Some("写个 GitHub") && after_digit.raw_display.is_empty());
        let after_verb = feed_chars(&mut Session::new(DecodeConfig::default()), &engine, "wfjg'go'1");
        assert!(after_verb.committed.as_deref() == Some("写个 go") && after_verb.raw_display.is_empty());

        let mut s3 = Session::new(DecodeConfig { page_size: 16, ..DecodeConfig::default() });
        let snap = feed_chars(&mut s3, &engine, "GitHubwfjg");
        assert_eq!(snap.candidates[0].text, "GitHub 写个");
        let gh_idx = snap.candidates.iter().position(|c| c.text == "GitHub" && c.consumed_keys == 6).unwrap() + 1;
        let after_partial = s3.handle_key(&engine, KeyAction::SelectCandidate { index: gh_idx });
        assert_eq!((after_partial.committed.as_deref(), after_partial.candidates[0].text.as_str()), (Some("GitHub"), "写个"));

        // Mid-sentence `;` after CapSpan+Dual commits `#1` + `；`, then continues into fresh preedit.
        let mut s4 = Session::new(DecodeConfig::default());
        let after_semi = feed_chars(&mut s4, &engine, "GitHubwf;jg");
        assert_eq!((after_semi.committed_history.as_str(), after_semi.candidates[0].text.as_str()), ("GitHub 写；", "个"));
    }

    #[test]
    fn test_r2_p1_1_traditional_output_cross_commit_context_and_symbols() {
        let engine = Engine::from_parts("...\n问\t500000\tadk\n题\t500000\tot\n提\t500000\tot\n", "", "U\t问\t-4.0\nU\t题\t-5.0\nU\t提\t-3.0\nB\t问\t题\t-0.5\nW\t问题\t1.9\n").unwrap();
        let cfg = DecodeConfig { traditional_output: true, enable_post_filters: true, enable_user_learning: true, ..DecodeConfig::default() };
        let mut sess = Session::new(cfg.clone());
        feed_chars(&mut sess, &engine, "adk");
        let c1 = sess.handle_key(&engine, KeyAction::Space);
        assert_eq!((c1.committed.as_deref(), c1.committed_history.as_str()), (Some("問"), "問"));
        let snap2 = feed_chars(&mut sess, &engine, "ot");
        assert_eq!((snap2.candidates[0].text.as_str(), snap2.preedit_segments[0].display.as_str()), ("題", "ot"));

        engine.upsert_custom_phrase(tiger_types::UpsertPhraseRequest { id: None, code: "/wt".into(), content: "问题测试".into(), comment: "test".into(), sort_order: 1, enabled: true, input_scheme: None }).unwrap();
        let sym_snap = feed_chars(&mut Session::new(cfg.clone()), &engine, "/wt");
        assert_eq!((sym_snap.candidates[0].text.as_str(), sym_snap.preedit_segments[0].display.as_str()), ("問題測試", "/wt"));

        engine.upsert_custom_phrase(tiger_types::UpsertPhraseRequest { id: None, code: ";w".into(), content: "问题".into(), comment: "quick".into(), sort_order: 1, enabled: true, input_scheme: None }).unwrap();
        let q_snap = feed_chars(&mut Session::new(cfg), &engine, ";w");
        assert_eq!((q_snap.committed.as_deref(), q_snap.committed_history.as_str()), (Some("問題"), "問題"));
    }

    #[test]
    fn test_r2_p2_4_no_double_paired_correction_and_mid_span_backspace_undo() {
        let yaml = "...\n写\t500000\twf\n些\t100000\twf\n";
        let engine = Engine::from_parts(yaml, "github\tGitHub\t-5.0\t1\n", "").unwrap();
        let cfg = DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() };
        for (ord, content) in [(1, "工具箱"), (2, "代码库")] {
            engine.upsert_custom_phrase(tiger_types::UpsertPhraseRequest { id: None, code: "wf".into(), content: content.into(), comment: String::new(), sort_order: ord, enabled: true, input_scheme: None }).unwrap();
        }
        let mut s_multi = Session::new(cfg.clone());
        let snap_m = feed_chars(&mut s_multi, &engine, "wf");
        let idx_custom = snap_m.candidates.iter().position(|c| c.text == "代码库").unwrap() + 1;
        assert!(idx_custom >= 2);
        s_multi.handle_key(&engine, KeyAction::SelectCandidate { index: idx_custom });
        assert!(engine.store.query_span_delta_with_half_life_ticks(None, "wf", "代码库", cfg.habit_half_life_ticks) > 0.0);

        let bs1 = s_multi.handle_key(&engine, KeyAction::Backspace);
        assert!(bs1.committed_history == "代码" && engine.store.query_span_delta_with_half_life_ticks(None, "wf", "代码库", cfg.habit_half_life_ticks).abs() < 1e-6 && s_multi.pending_retype.is_none());

        let (engine_single, engine_retype) = (Engine::from_parts(yaml, "", "").unwrap(), Engine::from_parts(yaml, "", "").unwrap());
        let mut s_once = Session::new(cfg.clone());
        feed_chars(&mut s_once, &engine_single, "wf");
        s_once.handle_key(&engine_single, KeyAction::SelectCandidate { index: 2 });
        let expected_pen = engine_single.store.paired_correction_delta_with_half_life_ticks("wf", "写", cfg.habit_half_life_ticks);

        let mut s_ret = Session::new(cfg.clone());
        feed_chars(&mut s_ret, &engine_retype, "wf");
        s_ret.handle_key(&engine_retype, KeyAction::Space);
        s_ret.handle_key(&engine_retype, KeyAction::Backspace);
        feed_chars(&mut s_ret, &engine_retype, "wf");
        s_ret.handle_key(&engine_retype, KeyAction::SelectCandidate { index: 2 });
        let actual_pen = engine_retype.store.paired_correction_delta_with_half_life_ticks("wf", "写", cfg.habit_half_life_ticks);
        assert!((actual_pen - expected_pen).abs() < 1e-6);
    }

    #[test]
    fn test_r3_p1_1_capspan_non_tech_resolution_eng_tail_and_fast_seq_parity() {
        let engine = Engine::from_parts(
            "...\n写\t500000\twf\n些\t100000\twf\n个\t500000\tjg\n用\t500000\tty\n上\t500000\tyf\n里\t500000\twb\n面\t500000\tsg\n",
            "github\tGitHub\t-5.05\t1\nrust\tRust\t-5.10\t1\nobsidian\tObsidian\t-8.50\t0\ngoogle\tgoogle\t-6.20\t0\n", "",
        ).unwrap();
        let type_seq = |seq: &str| { let mut s = Session::new(DecodeConfig::default()); let last = feed_chars(&mut s, &engine, seq); (s, last) };

        let (s_obs_verb, snap_obs_verb) = type_seq("Obsidianwbsg'foo'");
        assert_eq!(snap_obs_verb.candidates[0].text, "Obsidian 里面 foo");
        assert!(matches!(s_obs_verb.parsed_segments().as_slice(), [LatticeSegment::Cap { explicit_close: false, .. }, LatticeSegment::Verbatim { raw, is_open: false }] if raw == "foo"));

        let (s_google_verb, snap_google_verb) = type_seq("Googlewfjgtyyf'foo'");
        assert_eq!(snap_google_verb.candidates[0].text, "Google 写个用上 foo");
        assert!(matches!(s_google_verb.parsed_segments().as_slice(), [LatticeSegment::Cap { explicit_close: false, .. }, LatticeSegment::Verbatim { raw, is_open: false }] if raw == "foo"));

        let (s_obs_cls, snap_obs_cls) = type_seq("ObsidianwbsgMyClass");
        assert_eq!(snap_obs_cls.candidates[0].text, "Obsidian 里面 MyClass");
        assert!(matches!(s_obs_cls.parsed_segments().as_slice(), [LatticeSegment::Cap { raw: c1, explicit_close: false }, LatticeSegment::Cap { raw: c2, explicit_close: false }] if c1 == "Obsidianwbsg" && c2 == "MyClass"));

        let (s_gh_rust_verb, snap_gh_rust_verb) = type_seq("GitHubyfrust'foo'");
        assert_eq!(snap_gh_rust_verb.candidates[0].text, "GitHub 上 Rustfoo");
        assert!(matches!(s_gh_rust_verb.parsed_segments().as_slice(), [LatticeSegment::Cap { raw: c1, explicit_close: false }, LatticeSegment::Verbatim { raw: v, is_open: false }] if c1 == "GitHubyfrust" && v == "foo"));

        let (s_gh_rust_pr, snap_gh_rust_pr) = type_seq("GitHubyfrustPR");
        assert_eq!(snap_gh_rust_pr.candidates[0].text, "GitHub 上 RustPR");
        assert!(matches!(s_gh_rust_pr.parsed_segments().as_slice(), [LatticeSegment::Cap { raw: c1, explicit_close: false }, LatticeSegment::Cap { raw: c2, explicit_close: false }] if c1 == "GitHubyfrust" && c2 == "PR"));

        for seq in ["GitHubwbsg'foo'", "GitHubwfMyClass", "GitHubwf;jg"] {
            let (_, snap_key) = type_seq(seq);
            let snap_fast = Session::new(DecodeConfig::default()).handle_sequence_fast(&engine, seq);
            assert_eq!(
                (&snap_fast.candidates[0].text, &snap_fast.raw_display, snap_fast.mode, &snap_fast.committed_history),
                (&snap_key.candidates[0].text, &snap_key.raw_display, snap_key.mode, &snap_key.committed_history),
            );
        }
    }

    #[test]
    fn test_r3_p1_2_tail_ident_zero_and_out_of_range_digit_guard() {
        let engine = Engine::from_parts("...\n第\t500000\tux\n", "github\tGitHub\t-5.05\t1\n", "").unwrap();
        let mut s1 = Session::new(DecodeConfig::default());
        let snap1 = feed_chars(&mut s1, &engine, "GitHub'2");
        assert_eq!((snap1.raw_display.as_str(), snap1.candidates[0].text.as_str()), ("GitHub'2", "GitHub2"));
        assert!(matches!(s1.parsed_segments().as_slice(), [LatticeSegment::Cap { raw, explicit_close: true }, LatticeSegment::Ident { raw: d }] if raw == "GitHub" && d == "2"));
        assert_eq!(s1.handle_key(&engine, KeyAction::Space).committed.as_deref(), Some("GitHub2"));

        let mut s2 = Session::new(DecodeConfig::default());
        let snap2 = feed_chars(&mut s2, &engine, "ux0");
        assert_eq!(snap2.candidates[0].text, "第 0");
        assert!(matches!(s2.parsed_segments().as_slice(), [LatticeSegment::Dual { keys, .. }, LatticeSegment::Ident { raw: d }] if keys == "ux" && d == "0"));
    }

    #[test]
    fn test_backspace_trailing_punct_preserves_habit_until_span_deleted() {
        let engine = mini_engine();
        let cfg = DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() };
        let mut session = Session::new(cfg.clone());
        feed_chars(&mut session, &engine, "wfrust");
        let c0 = session.handle_key(&engine, KeyAction::Space);
        assert_eq!(c0.committed_history, "写 rust");
        for _ in 0..5 { session.handle_key(&engine, KeyAction::Backspace); }
        assert_eq!(session.snapshot(&engine).committed_history, "写");

        let committed = feed_chars(&mut session, &engine, "Rust;");
        assert_eq!((committed.committed.as_deref(), committed.committed_history.as_str()), (Some(" Rust；"), "写 Rust；"));
        let habit_after_commit = engine.store.query_span_delta_with_half_life_ticks(Some('写'), "Rust", "Rust", cfg.habit_half_life_ticks);
        let pair_after_commit = engine.store.paired_correction_delta_with_half_life_ticks("rust", "Rust", cfg.habit_half_life_ticks);
        assert!(habit_after_commit > 0.0 && pair_after_commit > 0.0);

        let bs_punct = session.handle_key(&engine, KeyAction::Backspace);
        assert_eq!(bs_punct.committed_history, "写 Rust");
        let habit_after_punct_bs = engine.store.query_span_delta_with_half_life_ticks(Some('写'), "Rust", "Rust", cfg.habit_half_life_ticks);
        let pair_after_punct_bs = engine.store.paired_correction_delta_with_half_life_ticks("rust", "Rust", cfg.habit_half_life_ticks);
        assert!((habit_after_punct_bs - habit_after_commit).abs() < 1e-9 && (pair_after_punct_bs - pair_after_commit).abs() < 1e-9);

        let bs_span = session.handle_key(&engine, KeyAction::Backspace);
        assert_eq!(bs_span.committed_history, "写 Rus");
        assert!(engine.store.query_span_delta_with_half_life_ticks(Some('写'), "Rust", "Rust", cfg.habit_half_life_ticks).abs() < 1e-9);
        assert!(engine.store.paired_correction_delta_with_half_life_ticks("rust", "Rust", cfg.habit_half_life_ticks).abs() < 1e-9);
    }

    #[test]
    fn test_passthrough_and_host_prev_char_preserve_history_quotes_and_retype() {
        let engine = mini_engine();
        let cfg = DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() };
        let mut session = Session::new(cfg.clone());

        // 1. Open Chinese double quote, commit CJK, type passthrough " 3.14", then close quote:
        //    rolling history (>1 char) AND open-quote parity must survive passthrough ASCII
        //    and redundant 1-char host prev_char reports.
        let q1 = session.handle_key(&engine, KeyAction::Char { ch: '"' });
        assert_eq!(q1.committed.as_deref(), Some("“"));
        feed_chars(&mut session, &engine, "wfjg");
        let c1 = session.handle_key(&engine, KeyAction::Space);
        assert_eq!(c1.committed.as_deref(), Some("写个"));

        for ch in " 3.14".chars() {
            session.note_passthrough_char(ch);
        }
        // Host reports last char '4' before next key — redundant tail match is a no-op.
        session.note_host_prev_char('4');
        assert_eq!(session.snapshot(&engine).committed_history, "“写个 3.14");

        // Next '.' immediately after '4' sees digit tail -> half-width '.' exemption,
        // and subsequent '"' closes with '”' instead of reopening '“'!
        let dot = session.handle_key(&engine, KeyAction::Char { ch: '.' });
        assert_eq!(dot.committed.as_deref(), Some("."));
        let q2 = session.handle_key(&engine, KeyAction::Char { ch: '"' });
        assert_eq!(q2.committed.as_deref(), Some("”"));
        assert_eq!(session.snapshot(&engine).committed_history, "“写个 3.14.”");

        // 2. Host cursor jump (mismatched prev_char) appends tail context for punctuation
        //    exemptions without wiping the 96-char rolling Cache-LM history.
        session.note_host_prev_char('9');
        assert!(session.snapshot(&engine).committed_history.starts_with("“写个"));
        let colon = session.handle_key(&engine, KeyAction::Char { ch: ':' });
        assert_eq!(colon.committed.as_deref(), Some(":"));

        // 3. note_host_prev_char must not destroy pending_retype after Backspace undo.
        let mut s_ret = Session::new(cfg.clone());
        feed_chars(&mut s_ret, &engine, "jr");
        s_ret.handle_key(&engine, KeyAction::Space); // commits "人"
        s_ret.handle_key(&engine, KeyAction::Backspace); // sets pending_retype for ("jr", "人")
        assert!(s_ret.pending_retype.is_some());
        s_ret.note_host_prev_char('：');
        assert!(s_ret.pending_retype.is_some());
    }

    #[test]
    fn test_phase2a_dual_track_cache_separation_and_inject_joined_exact_cache() {
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::TinyTransformerLm;

        let mut engine = mini_engine();
        let nn_cfg = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: 20.0, ..SyntheticConfig::default() };
        engine.set_neural(TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&nn_cfg, &['写', '人', '仅'], &[(6, 0.0), (7, 0.0), (8, 8.0)], true)).unwrap());

        let mut session = Session::new(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
        let mut external_full = IncrementalDecodeCache::new();

        // Fast preedit typing uses `fast_cache` only and never allocates `NeuralScratch` or touches `decode_cache`/`external_full`.
        for ch in "wfj".chars() {
            let snap = session.process_key_with_external_full_cache(
                &engine, KeyAction::Char { ch }, false, None, None, true, true, None,
            );
            assert!(snap.neural_pending);
        }
        assert!(session.last_span_is_single_incomplete_tail());
        assert!(session.fast_cache.has_cached_prefix());
        assert!(!session.fast_cache.has_neural_scratch());
        assert!(!session.decode_cache.has_cached_prefix());
        assert!(!external_full.has_cached_prefix());

        let snap_r = session.process_key_with_external_full_cache(
            &engine, KeyAction::Char { ch: 'r' }, false, None, None, true, true, None,
        );
        assert!(!session.last_span_is_single_incomplete_tail());
        assert_eq!(snap_r.candidates[0].text, "写人");
        assert!(!session.fast_cache.has_neural_scratch());
        let s1_snapshot_before = session.last_stage1_candidates.clone();
        assert!(!s1_snapshot_before.is_empty());

        // Background decode populates `external_full` (including `NeuralScratch`).
        let seq = AtomicU64::new(1);
        let token = NeuralCancelToken::new(&seq, 1);
        let pending = session.capture_pending_neural_input(&engine).unwrap();
        let out = pending.decode(&engine, None, token, &mut external_full).unwrap();
        assert!(external_full.has_neural_scratch());

        // Stale revision must be rejected.
        let wrong_rev_out = session.capture_pending_neural_input(&engine).unwrap().decode(&engine, None, token, &mut external_full).unwrap();
        assert!(!session.inject_joined_exact_cache(wrong_rev_out, snap_r.revision + 99, &engine));

        // Exact revision is accepted and preserves `last_stage1_candidates` for WYSIWYG pinning.
        assert!(session.inject_joined_exact_cache(out, snap_r.revision, &engine));
        assert_eq!(session.last_stage1_candidates.len(), s1_snapshot_before.len());
        assert_eq!(session.last_stage1_candidates[0].text, "写人");

        // Space commit uses external_full and calls `trim_idle(false)` — preserving `NeuralScratch` (KV trie) across sentences!
        let committed = session.process_key_with_external_full_cache(
            &engine, KeyAction::Space, false, None, None, false, true, Some(&mut external_full),
        );
        assert_eq!(committed.committed.as_deref(), Some("写仅"));
        assert!(!session.fast_cache.has_cached_prefix());
        assert!(!external_full.has_cached_prefix());
        assert!(external_full.has_neural_scratch(), "commit trim_idle(false) must keep kv_trie warm");

        // Hard reset drops both session caches.
        let _ = session.reset(true, &engine);
        assert!(!session.fast_cache.has_neural_scratch());
        assert!(!session.decode_cache.has_neural_scratch());
    }

    #[test]
    fn test_phase2a_action_needs_unchanged_full_decode_boundaries() {
        let engine = mini_engine();
        let mut session = Session::new(DecodeConfig::default());

        // 1. Idle: Space / PageNext / SelectCandidate / punct all return false (never touch full_slot).
        for act in [
            KeyAction::Space,
            KeyAction::Char { ch: ' ' },
            KeyAction::PageNext,
            KeyAction::PagePrev,
            KeyAction::SelectCandidate { index: 1 },
            KeyAction::Char { ch: '.' },
            KeyAction::Char { ch: '1' },
        ] {
            assert!(!session.action_needs_unchanged_full_decode(&act, false), "idle should be false for {act:?}");
        }

        // 2. QuickSymbol mode: always false.
        session.handle_key(&engine, KeyAction::Char { ch: ';' });
        assert_eq!(session.cached_mode, InputMode::QuickSymbol);
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Space, false));
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '1' }, false));
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '.' }, false));
        session.reset(true, &engine);

        // 3. DualTrack Chinese ("wfjr"): Space, paging, SelectCandidate(1..), valid digit, '.', ',', and ';' -> true;
        //    letters, '\'', Backspace, Escape, Enter, SelectCandidate(0), out-of-range digit -> false.
        let snap_zh = feed_chars(&mut session, &engine, "wfjr");
        assert!(snap_zh.candidates.len() >= 2);
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Space, false));
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: ' ' }, false));
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::PageNext, false));
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::PagePrev, false));
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::SelectCandidate { index: 1 }, false));
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::SelectCandidate { index: 2 }, false));
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::SelectCandidate { index: 0 }, false));
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '1' }, false));
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '2' }, false));
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '0' }, false));
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '9' }, false));
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '.' }, false));
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: ',' }, false));
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: ';' }, false));
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: 'a' }, false));
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: 'A' }, false));
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '\'' }, false));
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Backspace, false));
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Escape, false));
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Enter, false));

        // 4. `rust2` (trailing EngAuto): digit '2' and '.'/'_'/'-'/'/'/':' must NOT trigger full decode.
        session.reset(true, &engine);
        let snap_rust = feed_chars(&mut session, &engine, "rust");
        assert_eq!(snap_rust.candidates[0].text, "rust");
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '2' }, false));
        for ext in ['.', '-', '_', '/', ':'] {
            assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: ext }, false), "rust+{ext}");
        }
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: ',' }, false));
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Space, false));

        // After appending '2' -> Ident("rust2"), further digits and '.' stay false, Space stays true.
        let snap_rust2 = session.handle_key(&engine, KeyAction::Char { ch: '2' });
        assert_eq!(snap_rust2.candidates[0].text, "rust2");
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '.' }, false));
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '3' }, false));
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Space, false));

        // 5. `v1.2`: once in Ident segment ("v1"), '.' and '2' return false, Space returns true.
        session.reset(true, &engine);
        let snap_v1 = feed_chars(&mut session, &engine, "v0");
        assert_eq!(snap_v1.raw_display, "v0");
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '.' }, false));
        session.handle_key(&engine, KeyAction::Char { ch: '.' });
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '2' }, false));
        session.handle_key(&engine, KeyAction::Char { ch: '2' });
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Space, false));
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: ',' }, false));

        // 6. CapSpan ("Rust"): alphanumeric / '_' / '-' / '.' / '\'' -> false; ',' / ';' / Space -> true.
        session.reset(true, &engine);
        feed_chars(&mut session, &engine, "Rust");
        assert_eq!(session.cached_mode, InputMode::CapSpan);
        for c in ['2', 'a', '_', '-', '.', '\''] {
            assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: c }, false), "CapSpan+{c}");
        }
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: ',' }, false));
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: ';' }, false));
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Space, false));

        // 7. VerbatimSpan: inside `'go` -> false (including ';'); empty `wf''` with smart_punctuation -> true; bare `''` -> false.
        session.reset(true, &engine);
        feed_chars(&mut session, &engine, "'");
        assert_eq!(session.cached_mode, InputMode::VerbatimSpan);
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '\'' }, false));
        feed_chars(&mut session, &engine, "go");
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '.' }, false));
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: ';' }, false));
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '\'' }, false));
        session.reset(true, &engine);
        feed_chars(&mut session, &engine, "wf'");
        assert_eq!(session.cached_mode, InputMode::VerbatimSpan);
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: '\'' }, false));

        // 8. ReverseLookup: bare '`' + ';' -> false; non-empty '`a' + ';' -> true.
        session.reset(true, &engine);
        feed_chars(&mut session, &engine, "`");
        assert_eq!(session.cached_mode, InputMode::ReverseLookup);
        assert!(!session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: ';' }, false));
        feed_chars(&mut session, &engine, "a");
        assert!(session.action_needs_unchanged_full_decode(&KeyAction::Char { ch: ';' }, false));
    }

    #[test]
    fn test_p1_2_select_candidate_out_of_range_preserves_exact_cache() {
        let engine = mini_engine();
        let mut session = Session::new(DecodeConfig::default());
        let snap = feed_chars(&mut session, &engine, "wfjr");
        assert!(!snap.candidates.is_empty());

        let parsed = parse_atoms(&session.atoms);
        let (_, pack_rev) = engine.packs.resolve_overlay(&session.config.enabled_packs, &engine.dict);
        let extras = ExtraScoringContext { live_entities: None, cancel_token: None, fast_preedit: false, fast_phrases: Some(&engine.fast_phrases), compound2_override: None, suppress_drafts: false, amend_constraints: &[] };

        // 1. Verify decode_cache exact entry is preserved on out-of-range SelectCandidate.
        let oob_idx = session.config.page_size.max(1) + 4;
        let oob = session.handle_key(&engine, KeyAction::SelectCandidate { index: oob_idx });
        assert!(oob.committed.is_none());
        assert!(oob.last_event_note.contains("out of range"), "note={}", oob.last_event_note);
        assert!(
            session.decode_cache.lookup_exact_full(
                &parsed.segments, &session.committed_history,
                &session.config, &engine.store, pack_rev, engine.engine_revision(), &extras,
            ).is_some(),
            "decode_cache exact entry must be preserved after out-of-range SelectCandidate"
        );

        // 2. Verify refined_exact_cache is preserved (not consumed by take_exact_full) AND
        //    recompute is served directly from it without triggering a fallback re-decode.
        let refined = session.decode_cache.snapshot_exact();
        session.decode_cache.clear();
        session.refined_exact_cache = Some(refined);
        assert!(!session.decode_cache.has_cached_prefix());

        let oob2 = session.handle_key(&engine, KeyAction::SelectCandidate { index: oob_idx });
        assert!(oob2.committed.is_none());
        assert!(oob2.last_event_note.contains("out of range"), "note={}", oob2.last_event_note);
        assert!(
            session.refined_exact_cache.as_ref().and_then(|c| c.lookup_exact_full(
                &parsed.segments, &session.committed_history,
                &session.config, &engine.store, pack_rev, engine.engine_revision(), &extras,
            )).is_some(),
            "refined_exact_cache must not be consumed on out-of-range SelectCandidate"
        );
        assert!(
            !session.decode_cache.has_cached_prefix(),
            "out-of-range SelectCandidate must not trigger a redundant re-decode into decode_cache"
        );
    }
}
