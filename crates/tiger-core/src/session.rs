use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::AtomicU64;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use tiger_store::{
    CommitSpanRecord, CommitUndoOps, DraftWriteMode, LearningBatchAction, LearningCommitBatch,
    SmartPunctuator,
};
use tiger_types::{
    AmendPhase, AmendUiState, CandidateView, DecodeConfig, InputMode, InputScheme, KeyAction,
    LearningPrivacyMode, PreeditFocusKind, PreeditSegment, SessionSnapshot, SpanDebug, SpanKind,
};

use crate::amend::{
    build_focused_span_candidates, compute_plan_a_suspects, compute_span_key_intervals,
    compute_steady_zone_suspect_mask, is_editable_cjk_span, plan_b_stage1_search,
    plan_b_stage2_rerank, populate_candidate_diff_ranges, ConstraintKind, PlanAResult,
    PlanBCandidate, PlanBSearchOutput, SpanAuxConstraint, SpanCharCandidate,
};
use crate::decoder::{
    append_with_pangu, decode_lattice_with_extras, decode_lattice_with_extras_paged,
    effective_store_scoring_revision, needs_pangu_space, recompute_softmax_confidences,
    scheme_code_key, trailing_clause_cjk, DecodeOutput, DecodeStepTelemetry, ExactDecodeCache,
    ExtraScoringContext, IncrementalDecodeCache, LatticeSegment,
};
use crate::dict::TigerDict;
use crate::learning::{
    engine_regime_tag, expand_single_char_diverging_window, extract_canonical_2code,
    extract_canonical_2code_sequence, fill_canonical_2code, is_cjk_tiger_span_kind,
    is_symmetry_only_diff, normalize_bare_code, resolve_entity_boundary, same_symmetry_group,
    single_cjk_char, strip_scheme_prefix, AcceptedAmendSummary, AmendCorrection, LearningWriteGate,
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

#[inline]
fn skip_neural_token() -> NeuralCancelToken<'static> { NeuralCancelToken::new(&SKIP_NEURAL_SEQ, 0) }
#[inline]
fn is_composing_mode(mode: InputMode) -> bool { !matches!(mode, InputMode::Idle | InputMode::QuickSymbol) }
#[inline]
fn maybe_trad(s: &str, convert: bool) -> String {
    if convert { crate::filter::simplified_to_traditional(s) } else { s.to_string() }
}
#[inline]
fn join_span_surfaces(spans: &[SpanDebug], pangu: bool) -> String {
    let mut s = String::new();
    for sp in spans.iter().filter(|sp| !sp.surface.is_empty()) {
        append_with_pangu(&mut s, &sp.surface, pangu);
    }
    s
}
#[inline]
fn top_last_span_of(candidates: &[CandidateView]) -> Option<(SpanKind, usize)> {
    candidates.first().and_then(|c| c.spans.last()).map(|sp| (sp.kind, sp.raw_code.chars().count()))
}
#[inline]
fn decorate_preedit_segments(
    segs: &mut [PreeditSegment],
    suspect_mask: &[u8],
    top1_intervals: &[Range<usize>],
    pinned_ranges: &[Range<usize>],
) {
    for seg in segs {
        let Some(sp_idx) = seg.span_index else { continue };
        if top1_intervals.get(sp_idx).is_some_and(|iv| pinned_ranges.iter().any(|p| p.start < iv.end && p.end > iv.start)) {
            seg.focus_kind = PreeditFocusKind::Pinned;
            seg.suspect_level = 0;
        } else if suspect_mask.get(sp_idx).copied().unwrap_or(0) > 0 {
            seg.suspect_level = 1;
        }
    }
}
#[inline]
fn align_patch_span_range<'a>(
    p: &'a PinnedPatch,
    spans: &[SpanDebug],
    align: &impl Fn(&Range<usize>) -> Option<Range<usize>>,
) -> Option<(Range<usize>, &'a str)> {
    let pin_sr = align(&p.raw_key_range)?;
    if let ConstraintKind::ExactSurface { ref surface } = p.constraint.kind {
        let actual_pin: String = spans[pin_sr.clone()].iter().map(|sp| sp.surface.as_str()).collect();
        if actual_pin != *surface {
            return None;
        }
    }
    p.cascade_merge
        .as_ref()
        .and_then(|cm| {
            let sr = align(&cm.merged_raw_range)?;
            spans[sr.clone()]
                .iter()
                .all(|sp| is_cjk_tiger_span_kind(sp.kind) && single_cjk_char(&sp.surface).is_some())
                .then(|| (sr, cm.original_merged_rejected.as_str()))
        })
        .or_else(|| Some((pin_sr, p.original_rejected_surface.as_str())))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputAtom {
    CapStart(char),
    CapAppend(char),
    CloseCapQuote,
    OpenVerbatimQuote,
    CloseVerbatimQuote,
    VerbatimChar(char),
    DualChar(char),
    TailIdent { tail_len: usize, ch: char },
    IdentChar(char),
    OpenPinyinBacktick,
    PinyinChar(char),
    QuickSymStart(char),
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
    hist_byte_end: usize,
    raw_code: String,
    surface: String,
    kind: SpanKind,
}

#[derive(Debug, Clone)]
struct CommitUndoRecord {
    history_len_before: usize,
    spans: Vec<CommittedSpanSlice>,
    /// Unified per-slice undo buckets sorted in exact forward-execution order.
    slice_undo: Vec<CommitUndoOps>,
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
    aux1_top_span_index: Option<usize>,
    aux1_safe_pick: Option<(Range<usize>, char)>,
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

/// Checked 1-based candidate selection index within the currently displayed page.
#[inline]
fn checked_page_slot(
    page_index: usize,
    page_size: usize,
    index: usize,
    total: usize,
) -> Option<usize> {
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

#[derive(Debug, Clone)]
struct AmendSession {
    base_decode: DecodeOutput,
    plan_a: PlanAResult,
    base_used_two_code: bool,
    phase: AmendPhaseData,
}

#[derive(Debug, Clone)]
enum AmendPhaseData {
    Focus {
        span_index: usize,
        locked: bool,
        aux: String,
        char_cands: Vec<SpanCharCandidate>,
    },
    CapsuleAux1 {
        aux1: String,
        search_out: PlanBSearchOutput,
        refined: bool,
    },
    CapsuleAux2Hold {
        aux1: String,
        aux2_char: char,
        aux1_out: PlanBSearchOutput,
        aux1_refined: bool,
        aux2_out: PlanBSearchOutput,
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
            let end = cursor + sp.raw_code.chars().count();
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
        kind: ConstraintKind::ExactSurface { surface: preferred_surface },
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
    (out, Some(target_raw_range))
}

/// Apply either the Stage-2 winner or the MohuZrm safe `aux1` fallback patch for `PendingAux2Resolve`.
fn resolve_aux2_patches(p_aux2: &PendingAux2Resolve) -> (Vec<PinnedPatch>, Option<Aux2CascadeMeta>) {
    let Some(winner) = p_aux2.shortlist.first() else {
        return (p_aux2.prev_pinned_patches.clone(), None);
    };
    let Some(base_top1) = p_aux2.base_decode.candidates.first() else {
        return (p_aux2.prev_pinned_patches.clone(), None);
    };
    let (target_range, target_char, aux_len) =
        if should_trigger_mohu_layer2_hold(p_aux2.scheme, p_aux2.aux1_top_span_index, winner) {
            match &p_aux2.aux1_safe_pick {
                Some((r, ch)) => (r.clone(), *ch, 1u8),
                None => return (p_aux2.prev_pinned_patches.clone(), None),
            }
        } else {
            (winner.raw_range.clone(), winner.target_char, 2u8)
        };
    let (patches, added_range) = build_pinned_patches_with_addition(
        &p_aux2.prev_pinned_patches,
        base_top1,
        &p_aux2.base_decode.candidates,
        p_aux2.base_decode.active_key_count,
        target_range,
        target_char,
        aux_len,
        p_aux2.preserve_two_code_regime,
    );
    let meta = added_range.map(|tr| Aux2CascadeMeta {
        target_range: tr,
        base_spans: base_top1.spans.clone(),
        base_score: base_top1.score,
        base_neural: p_aux2.base_decode.telemetry.neural_escalated,
    });
    (patches, meta)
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

    let (mut lo, mut hi) = (target_new_idx, target_new_idx + 1);
    while lo > 0 && (hi - lo) < 6 && aligned_base_diff(lo - 1).is_some() {
        lo -= 1;
    }
    while hi < new_spans.len() && (hi - lo) < 6 && aligned_base_diff(hi).is_some() {
        hi += 1;
    }
    if hi - lo < 2 {
        return;
    }

    let (mut orig_merged, mut pref_merged) = (String::new(), String::new());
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
    if !orig_merged.is_empty() && !pref_merged.is_empty() && orig_merged != pref_merged {
        patches[patch_idx].cascade_merge = Some(CascadeMergeInfo {
            merged_raw_range: new_ivs[lo].start..new_ivs[hi - 1].end,
            original_merged_rejected: orig_merged,
        });
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct TrailingCapSummary {
    cap_len: usize,
    zh_span_count: usize,
    all_tail_complete_zh: bool,
}

fn take_page(
    candidates: &mut Vec<CandidateView>,
    page_size: usize,
    page_index: usize,
) -> (usize, usize, Vec<CandidateView>) {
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
    engine: &Engine, config: &DecodeConfig, committed_history: &str, segments: &[LatticeSegment],
    live_entities: Option<&HashMap<String, f64>>, cancel_token: Option<NeuralCancelToken<'_>>,
    fast_preedit: bool, include_fast_phrases: bool, amend_constraints: &[SpanAuxConstraint],
    cache: Option<&mut IncrementalDecodeCache>,
) -> DecodeOutput {
    let (dict, compound2_override) = engine.dict_and_compound2_for_scheme(config.input_scheme);
    let (pack_overlay, pack_revision) = engine.packs.resolve_overlay(&config.enabled_packs, dict);
    let extras = ExtraScoringContext {
        live_entities, cancel_token, fast_preedit,
        fast_phrases: include_fast_phrases.then(|| engine.fast_phrases_for_scheme(dict.scheme())),
        compound2_override, amend_constraints,
    };
    decode_lattice_with_extras(
        segments, committed_history, config, dict, &engine.lexicon, &engine.lm, &engine.companion,
        &engine.store, &pack_overlay, pack_revision, engine.engine_revision(), &extras, cache,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_lattice_decode(
    engine: &Engine, config: &DecodeConfig, committed_history: &str, segments: &[LatticeSegment],
    live_entities: Option<&HashMap<String, f64>>, cancel_token: Option<NeuralCancelToken<'_>>,
    fast_preedit: bool, amend_constraints: &[SpanAuxConstraint], cache: Option<&mut IncrementalDecodeCache>,
) -> DecodeOutput {
    run_lattice_decode_with_fp_opt(
        engine, config, committed_history, segments, live_entities, cancel_token,
        fast_preedit, true, amend_constraints, cache,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_lattice_decode_paged(
    engine: &Engine, config: &DecodeConfig, committed_history: &str, segments: &[LatticeSegment],
    live_entities: Option<&HashMap<String, f64>>, cancel_token: Option<NeuralCancelToken<'_>>,
    fast_preedit: bool, amend_constraints: &[SpanAuxConstraint], cache: Option<&mut IncrementalDecodeCache>,
    page_index: usize,
) -> (usize, usize, DecodeOutput) {
    let (dict, compound2_override) = engine.dict_and_compound2_for_scheme(config.input_scheme);
    let (pack_overlay, pack_revision) = engine.packs.resolve_overlay(&config.enabled_packs, dict);
    let extras = ExtraScoringContext {
        live_entities, cancel_token, fast_preedit,
        fast_phrases: Some(engine.fast_phrases_for_scheme(dict.scheme())),
        compound2_override, amend_constraints,
    };
    decode_lattice_with_extras_paged(
        segments, committed_history, config, dict, &engine.lexicon, &engine.lm, &engine.companion,
        &engine.store, &pack_overlay, pack_revision, engine.engine_revision(), &extras, cache, page_index,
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
            RefinedNeuralPayload::AmendAuxSearch { .. } => None,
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
        self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        cancel: NeuralCancelToken<'_>,
        cache: &mut IncrementalDecodeCache,
    ) -> Option<RefinedNeuralOutput> {
        if cancel.is_cancelled() {
            return None;
        }
        let timer = StepTimer::start();
        let store_ok = || {
            !cancel.is_cancelled()
                && effective_store_scoring_revision(&engine.store, self.config.enable_user_learning)
                    == self.store_revision
        };
        let payload = match self.payload {
            PendingNeuralPayload::AmendAuxSearch { aux1, base_text, mut shortlist } => {
                let model_hist = model_history_cow(&self.committed_history, &self.config);
                plan_b_stage2_rerank(
                    &mut shortlist, &base_text, &model_hist, &engine.lm,
                    cache.neural_scratch_mut(), Some(cancel),
                )?;
                if !store_ok() {
                    cache.trim_transient_buffers();
                    return None;
                }
                cache.trim_transient_buffers();
                RefinedNeuralPayload::AmendAuxSearch { aux1, shortlist }
            }
            PendingNeuralPayload::NormalLattice { atoms, mut amend_constraints, pending_aux2_resolve } => {
                let parsed = parse_atoms(&atoms);
                if !is_composing_mode(parsed.structural_mode) {
                    return None;
                }
                let mut resolved_aux2_info = None;
                if let Some(mut p_aux2) = pending_aux2_resolve {
                    let model_hist = model_history_cow(&self.committed_history, &self.config);
                    plan_b_stage2_rerank(
                        &mut p_aux2.shortlist, &p_aux2.base_text, &model_hist, &engine.lm,
                        cache.neural_scratch_mut(), Some(cancel),
                    )?;
                    if cancel.is_cancelled() {
                        cache.trim_transient_buffers();
                        return None;
                    }
                    let (patches, cascade_meta) = resolve_aux2_patches(&p_aux2);
                    amend_constraints = patches.iter().map(|p| p.constraint.clone()).collect();
                    resolved_aux2_info = Some((p_aux2.optimistic_range, p_aux2.aux_keys, patches, cascade_meta));
                }
                let decoded = run_lattice_decode(
                    engine, &self.config, &self.committed_history, &parsed.segments,
                    live_entities, Some(cancel), false, &amend_constraints, Some(cache),
                );
                if !store_ok() {
                    cache.trim_transient_buffers();
                    return None;
                }
                let resolved_aux2 = resolved_aux2_info.map(|(optimistic_range, aux_keys, mut patches, meta)| {
                    if let (Some(m), Some(new_top1)) = (meta, decoded.candidates.first()) {
                        let base_keys: usize = m.base_spans.iter().map(|s| s.raw_code.chars().count()).sum();
                        let fallback_gap = (m.base_neural == decoded.telemetry.neural_escalated
                            && base_keys == decoded.active_key_count)
                            .then(|| (m.base_score - new_top1.score).max(0.0));
                        attach_cascade_merge(&mut patches, &m.target_range, &m.base_spans, &new_top1.spans, fallback_gap);
                    }
                    if decoded.surviving_amend_constraints < patches.len() {
                        patches.truncate(decoded.surviving_amend_constraints);
                    }
                    ResolvedAux2Outcome { optimistic_range, aux_keys, resolved_patches: patches }
                });
                let exact_cache = cache.snapshot_exact();
                cache.trim_transient_buffers();
                RefinedNeuralPayload::NormalLattice { exact_cache, parsed, decoded, resolved_aux2 }
            }
        };
        Some(RefinedNeuralOutput {
            revision: self.revision,
            store_revision: self.store_revision,
            pack_revision: self.pack_revision,
            pack_overlay_revision: self.pack_overlay_revision,
            engine_revision: self.engine_revision,
            payload,
            elapsed_us: timer.elapsed_us(),
        })
    }
}

struct PendingRefinedDisplay {
    revision: u64,
    override_rev: u64,
    candidates: Vec<CandidateView>,
    mode: InputMode,
    top_last_span: Option<(SpanKind, usize)>,
    trailing_cap: Option<TrailingCapSummary>,
    resolved_patches: Option<Vec<PinnedPatch>>,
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
    page_index: usize,
    punct: SmartPunctuator,
    last_commit: Option<CommitUndoRecord>,
    pending_retype: Option<PendingRetype>,
    pending_amends: Vec<AmendCorrection>,
    composition_gen: u64,
    pending_amends_gen: u64,
    /// True iff the most recent displayed snapshot is an unacknowledged deferred Stage-1 preview.
    stage1_unacked: bool,
    /// Most recent Normal-mode full candidate list actually delivered to the client (Stage-1,
    /// synchronous 3g/5g, acknowledged Stage-2, or explicit `refresh_snapshot`).
    displayed_candidates: Vec<CandidateView>,
    displayed_override_rev: u64,
    displayed_context_stale: bool,
    pending_refined: Option<PendingRefinedDisplay>,
    /// Stage-2 reranked `CapsuleAux1` shortlist held until `acknowledge_refined_display`.
    pending_refined_aux1: Option<(u64, String, Vec<PlanBCandidate>)>,
    last_step_telemetry: DecodeStepTelemetry,
    revision: u64,
    readonly_store: bool,
    amend_session: Option<AmendSession>,
    pinned_patches: Vec<PinnedPatch>,
    /// Initial un-pinned `#1` spans captured before the first Smart Amend patch in this composition,
    /// used to reconstruct true pre-amend rejected text when multiple patches overlap or chain.
    amend_initial_base_spans: Option<Vec<SpanDebug>>,
    pending_aux2_resolve: Option<PendingAux2Resolve>,
    last_closed_by_aux2: Option<ClosedAux2Undo>,
    amend_warning: Option<String>,
}

impl Session {
    pub fn new(config: DecodeConfig) -> Self {
        Self {
            config,
            atoms: Vec::new(),
            committed_history: String::new(),
            fast_cache: IncrementalDecodeCache::new(),
            decode_cache: IncrementalDecodeCache::new(),
            refined_exact_cache: None,
            last_committed: None,
            last_event_note: "Session initialized (Idle)".to_string(),
            last_decode_us: 0,
            cached_mode: InputMode::Idle,
            cached_cand_count: 0,
            cached_top_last_span: None,
            cached_trailing_cap: None,
            page_index: 0,
            punct: SmartPunctuator::new(),
            last_commit: None,
            pending_retype: None,
            pending_amends: Vec::new(),
            composition_gen: 0,
            pending_amends_gen: 0,
            stage1_unacked: false,
            displayed_candidates: Vec::new(),
            displayed_override_rev: 0,
            displayed_context_stale: false,
            pending_refined: None,
            pending_refined_aux1: None,
            last_step_telemetry: DecodeStepTelemetry::default(),
            revision: 0,
            readonly_store: false,
            amend_session: None,
            pinned_patches: Vec::new(),
            amend_initial_base_spans: None,
            pending_aux2_resolve: None,
            last_closed_by_aux2: None,
            amend_warning: None,
        }
    }

    pub fn new_readonly(config: DecodeConfig) -> Self {
        let mut s = Self::new(config);
        s.readonly_store = true;
        s
    }

    #[inline]
    pub fn set_readonly_store(&mut self, readonly: bool) {
        self.readonly_store = readonly;
    }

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
        self.amend_session.is_some()
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn has_pending_aux2_resolve(&self) -> bool {
        self.pending_aux2_resolve.is_some()
    }

    #[inline]
    fn clear_amend_state_and_patches(&mut self) {
        self.amend_session = None;
        self.pending_refined_aux1 = None;
        self.pinned_patches.clear();
        self.amend_initial_base_spans = None;
        self.pending_aux2_resolve = None;
        self.last_closed_by_aux2 = None;
        self.amend_warning = None;
    }

    #[inline]
    fn set_displayed_candidates(&mut self, candidates: Vec<CandidateView>, override_rev: u64, unacked: bool) {
        self.displayed_candidates = candidates;
        self.displayed_override_rev = override_rev;
        self.displayed_context_stale = false;
        self.pending_refined = None;
        self.stage1_unacked = unacked;
    }

    #[inline]
    fn clear_displayed_candidates(&mut self) {
        self.displayed_candidates.clear();
        self.displayed_context_stale = false;
        self.pending_refined = None;
        self.pending_refined_aux1 = None;
        self.stage1_unacked = false;
    }

    #[inline]
    fn mark_displayed_context_stale(&mut self) {
        if !self.displayed_candidates.is_empty() {
            self.displayed_context_stale = true;
        }
        self.pending_refined = None;
        self.pending_refined_aux1 = None;
    }

    #[inline]
    fn apply_pending_refined_aux1(&mut self, expected_rev: u64) {
        if let Some((rev, aux1_key, shortlist)) = self.pending_refined_aux1.take() {
            if rev == expected_rev {
                if let Some(AmendSession { phase: AmendPhaseData::CapsuleAux1 { aux1, search_out, refined }, .. }) =
                    self.amend_session.as_mut()
                {
                    if *aux1 == aux1_key {
                        search_out.shortlist = shortlist;
                        *refined = true;
                    }
                }
            }
        }
    }

    /// Acknowledge that the UI has rendered the refined Stage-2 snapshot at `acked_revision`.
    pub fn acknowledge_refined_display(&mut self, acked_revision: u64) {
        if self.revision != acked_revision {
            return;
        }
        self.stage1_unacked = false;
        if let Some(prd) = self.pending_refined.take().filter(|p| p.revision == acked_revision) {
            let (ps, total) = (self.config.page_size.max(1), prd.candidates.len());
            let clamped_page = self.page_index.min(total.div_ceil(ps).max(1) - 1);
            self.page_index = clamped_page;
            self.cached_mode = prd.mode;
            self.cached_cand_count = total.saturating_sub(clamped_page * ps).min(ps);
            self.cached_top_last_span = prd.top_last_span;
            self.cached_trailing_cap = prd.trailing_cap;
            self.displayed_candidates = prd.candidates;
            self.displayed_override_rev = prd.override_rev;
            self.displayed_context_stale = false;
            if let Some(patches) = prd.resolved_patches {
                self.pinned_patches = patches;
                if self.pinned_patches.is_empty() {
                    self.amend_initial_base_spans = None;
                }
                self.pending_aux2_resolve = None;
            }
        }
        self.apply_pending_refined_aux1(acked_revision);
    }

    #[inline]
    fn apply_pending_refined_patches_if_valid(&mut self) {
        if self.pending_refined.as_ref().is_some_and(|p| p.revision == self.revision && p.resolved_patches.is_some()) {
            if let Some(patches) = self.pending_refined.as_mut().and_then(|p| p.resolved_patches.take()) {
                self.pinned_patches = patches;
                if self.pinned_patches.is_empty() {
                    self.amend_initial_base_spans = None;
                }
                self.pending_aux2_resolve = None;
            }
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
        let (mut for_this, mut kept) = (Vec::new(), Vec::new());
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

    pub fn revision(&self) -> u64 {
        self.revision
    }
    #[inline]
    fn bump_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    pub fn last_step_telemetry(&self) -> (bool, Option<&str>, Option<f64>) {
        (
            self.last_step_telemetry.neural_escalated,
            self.last_step_telemetry.stage1_top1_text.as_deref(),
            self.last_step_telemetry.stage1_top2_gap,
        )
    }

    pub fn last_candidate_orthogonal_scores(&self) -> &[(f64, f64)] {
        &self.last_step_telemetry.candidate_orthogonal_scores
    }
    pub fn last_prefix_reused_keys(&self) -> usize {
        self.decode_cache.last_prefix_reused_keys()
    }
    pub(crate) fn parsed_segments(&self) -> Vec<LatticeSegment> {
        parse_atoms(&self.atoms).segments
    }
    pub fn committed_history(&self) -> &str {
        &self.committed_history
    }
    pub(crate) fn committed_history_str(&self) -> &str {
        &self.committed_history
    }
    pub(crate) fn step_telemetry_ref(&self) -> &DecodeStepTelemetry {
        &self.last_step_telemetry
    }
    pub fn config(&self) -> &DecodeConfig {
        &self.config
    }
    pub fn invalidate_decode_cache(&mut self) {
        self.fast_cache.clear();
        self.decode_cache.clear();
        self.refined_exact_cache = None;
        self.stage1_unacked = false;
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn has_preedit(&self) -> bool {
        !self.atoms.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn has_private_decode_neural_scratch(&self) -> bool {
        self.decode_cache.has_neural_scratch()
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn has_refined_exact_cache(&self) -> bool {
        self.refined_exact_cache.is_some()
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn last_span_is_single_incomplete_tail(&self) -> bool {
        self.cached_top_last_span == Some((SpanKind::IncompleteTail, 1))
    }

    /// O(1) read-only probe deciding whether `action` requires a full decode of the unchanged
    /// current preedit buffer (`Space`, paging, candidate selection, or committing punctuation).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn action_needs_unchanged_full_decode(&self, action: &KeyAction) -> bool {
        if self.atoms.is_empty() || self.cached_mode == InputMode::QuickSymbol {
            return false;
        }
        if self.in_amend_mode() {
            return match *action {
                KeyAction::Space | KeyAction::Char { ch: ' ' } => true,
                KeyAction::Tab
                | KeyAction::Left
                | KeyAction::Right
                | KeyAction::FocusAmendSpan { .. }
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
            KeyAction::Tab | KeyAction::Left | KeyAction::FocusAmendSpan { .. } => {
                self.config.enable_smart_amend && self.cached_mode == InputMode::DualTrack
            }
            KeyAction::Space | KeyAction::Char { ch: ' ' } | KeyAction::PageNext | KeyAction::PagePrev => true,
            KeyAction::SelectCandidate { index } => index >= 1,
            KeyAction::Char { ch } => match self.cached_mode {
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
                        (!py_empty && (1..=9).contains(&d)) || !py_empty || self.atoms.len() > 1
                    } else {
                        !py_empty || self.atoms.len() > 1
                    }
                }
                InputMode::CapSpan => {
                    ch != '\'' && !(ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.'))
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
                        let (top_last, cand_count) = self.displayed_tail_state(false);
                        let top_ends_with_en = top_last.is_some_and(|(k, _)| k == SpanKind::EngAuto);
                        let d = (ch as u8 - b'0') as usize;
                        !top_ends_with_en && (1..=9).contains(&d) && d <= cand_count
                    } else if matches!(ch, '.' | '-' | '_' | '/' | ':') {
                        if ends_with_ident {
                            return false;
                        }
                        !matches!(self.displayed_tail_state(false).0, Some((SpanKind::EngAuto, _)))
                    } else {
                        true
                    }
                }
                InputMode::QuickSymbol => false,
            },
        }
    }

    #[inline]
    fn refined_output_revisions_match(&self, engine: &Engine, out: &RefinedNeuralOutput) -> bool {
        let (s_rev, s_tick, p_rev, o_rev, e_rev) = self.engine_revisions(engine);
        self.revision == out.revision
            && (s_rev, s_tick) == out.store_revision
            && p_rev == out.pack_revision
            && o_rev == out.pack_overlay_revision
            && e_rev == out.engine_revision
    }

    #[inline]
    fn trim_caches_idle(&mut self, full_cache: Option<&mut IncrementalDecodeCache>) {
        self.fast_cache.trim_idle(false);
        if let Some(ext) = full_cache {
            ext.trim_idle(false);
        }
        self.decode_cache.trim_idle(false);
        self.refined_exact_cache = None;
    }

    /// Inject a same-generation background `RefinedNeuralOutput` obtained via Join directly into
    /// `refined_exact_cache` (or `pending_refined_aux1`) without overwriting `displayed_candidates`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn inject_joined_exact_cache(
        &mut self,
        output: RefinedNeuralOutput,
        expected_rev: u64,
        engine: &Engine,
    ) -> bool {
        if self.revision != expected_rev || !self.refined_output_revisions_match(engine, &output) {
            return false;
        }
        match (&mut self.amend_session, output.payload) {
            (None, RefinedNeuralPayload::NormalLattice { exact_cache, resolved_aux2, .. }) => {
                if let Some(resolved) = resolved_aux2 {
                    if !self.pending_aux2_resolve.as_ref().is_some_and(|p| {
                        p.optimistic_range == resolved.optimistic_range && p.aux_keys == resolved.aux_keys
                    }) {
                        return false;
                    }
                    self.pinned_patches = resolved.resolved_patches;
                    if self.pinned_patches.is_empty() {
                        self.amend_initial_base_spans = None;
                    }
                    self.pending_aux2_resolve = None;
                }
                self.refined_exact_cache = Some(exact_cache);
                self.last_decode_us = output.elapsed_us;
                true
            }
            (
                Some(AmendSession { phase: AmendPhaseData::CapsuleAux1 { aux1: cur_aux1, .. }, .. }),
                RefinedNeuralPayload::AmendAuxSearch { aux1, shortlist },
            ) if *cur_aux1 == aux1 => {
                self.pending_refined_aux1 = Some((output.revision, aux1, shortlist));
                self.last_decode_us = output.elapsed_us;
                true
            }
            _ => false,
        }
    }

    #[inline]
    fn clear_preedit_buffers(&mut self) {
        self.clear_preedit_buffers_with_cache(None);
    }

    #[inline]
    fn clear_preedit_buffers_with_cache(&mut self, full_cache: Option<&mut IncrementalDecodeCache>) {
        self.atoms.clear();
        self.trim_caches_idle(full_cache);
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

    pub(crate) fn sync_context_inner(&mut self, surrounding_left: &str) -> bool {
        self.replace_history_tail(surrounding_left, 64)
    }

    pub fn seed_history_exact(&mut self, history: &str) {
        let _ = self.replace_history_tail(history, 128);
    }

    fn replace_history_tail(&mut self, text: &str, max_chars: usize) -> bool {
        self.pending_retype = None;
        let chars: Vec<char> = text.chars().collect();
        let tail: String = chars[chars.len().saturating_sub(max_chars)..].iter().collect();
        if self.committed_history == tail {
            return false;
        }
        self.committed_history = tail;
        self.punct.sync_from_history(&self.committed_history);
        self.last_commit = None;
        self.trim_caches_idle(None);
        if self.atoms.is_empty() {
            self.amend_session = None;
            self.clear_displayed_candidates();
        } else {
            self.mark_displayed_context_stale();
        }
        self.bump_revision();
        true
    }

    pub fn note_passthrough_char(&mut self, ch: char) { let _ = self.note_passthrough_char_inner(ch); }

    pub(crate) fn note_passthrough_char_inner(&mut self, ch: char) -> bool {
        if ch.is_control() && ch != '\n' && ch != '\t' {
            return false;
        }
        self.committed_history.push(ch);
        self.trim_committed_history();
        self.last_commit = None;
        self.pending_retype = None;
        self.trim_caches_idle(None);
        if self.atoms.is_empty() {
            self.clear_displayed_candidates();
        } else {
            self.mark_displayed_context_stale();
        }
        self.bump_revision();
        true
    }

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
        self.last_closed_by_aux2 = None;
        if scheme_changed || amend_disabled {
            self.clear_amend_state_and_patches();
        } else if self.in_amend_mode() {
            self.amend_session = None;
            self.pending_refined_aux1 = None;
            self.amend_warning = None;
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
        self.clear_displayed_candidates();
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
        let amend_active = self.in_amend_mode() || !self.pinned_patches.is_empty();
        let mode_blocking = !self.atoms.is_empty()
            && matches!(self.cached_mode, InputMode::QuickSymbol | InputMode::ReverseLookup);
        let (mut saw_upper, mut saw_lower_after_upper, mut second_upper, mut has_quote) =
            (false, false, false, false);
        for ch in seq.chars() {
            if ch == '\'' {
                has_quote = true;
            } else if ch.is_ascii_uppercase() {
                second_upper |= saw_lower_after_upper;
                saw_upper = true;
            } else if ch.is_ascii_lowercase() && saw_upper {
                saw_lower_after_upper = true;
            }
        }
        let simple = !seq.is_empty()
            && !mode_blocking
            && !amend_active
            && !(saw_upper && (has_quote || second_upper))
            && !seq.contains("''")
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
                    if matches!(self.atoms.last(), Some(InputAtom::OpenVerbatimQuote)) {
                        self.atoms.pop();
                    } else {
                        self.atoms.push(InputAtom::CloseVerbatimQuote);
                    }
                    in_verbatim = false;
                } else {
                    self.atoms.push(InputAtom::VerbatimChar(ch));
                }
            } else if ch == '\'' {
                if in_cap {
                    self.atoms.push(InputAtom::CloseCapQuote);
                    in_cap = false;
                } else {
                    self.atoms.push(InputAtom::OpenVerbatimQuote);
                    in_verbatim = true;
                }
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
        &mut self,
        engine: &Engine,
        action: KeyAction,
        secure_input: bool,
        live_entities: Option<&HashMap<String, f64>>,
    ) -> SessionSnapshot {
        self.process_key_with_options(engine, action, secure_input, live_entities, None, false)
    }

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
            engine, action, secure_input, live_entities, cancel_token, defer_neural_on_preedit, false,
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
        self.process_key_with_external_full_cache(
            engine,
            action,
            secure_input,
            live_entities,
            cancel_token,
            defer_neural_on_preedit,
            client_saw_stage1_only,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn process_key_with_external_full_cache(
        &mut self,
        engine: &Engine,
        action: KeyAction,
        secure_input: bool,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
        client_saw_stage1_only: bool,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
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
                last_event_note: "Secure input active: passthrough (no state mutated or recorded)".to_string(),
                config: self.config.clone(),
                page_index: 0,
                total_pages: 1,
                revision: self.revision,
                neural_pending: false,
                amend_ui: None,
            };
        }

        let saw_stage1 = client_saw_stage1_only || self.stage1_unacked;
        self.bump_revision();
        self.last_committed = None;
        self.amend_warning = None;

        if matches!(action, KeyAction::Enter | KeyAction::Char { ch: '\n' }) {
            self.clear_amend_state_and_patches();
            return self.handle_enter(engine, live_entities, full_cache);
        }
        if self.in_amend_mode() {
            let snap = self.handle_amend_mode_key(
                engine, action, live_entities, cancel_token, defer_neural_on_preedit, saw_stage1, full_cache,
            );
            self.stage1_unacked = snap.neural_pending;
            return snap;
        }
        if !matches!(
            action,
            KeyAction::Backspace | KeyAction::Char { ch: '\u{0008}' | '⌫' }
            | KeyAction::Escape | KeyAction::Char { ch: '\u{001b}' }
        ) {
            self.last_closed_by_aux2 = None;
        }

        let snap = match action {
            KeyAction::Tab => self.enter_amend_from_normal(engine, None, false, live_entities, full_cache),
            KeyAction::Left => self.enter_amend_from_normal(engine, None, true, live_entities, full_cache),
            KeyAction::FocusAmendSpan { span_index } => {
                self.enter_amend_from_normal(engine, Some(span_index), true, live_entities, full_cache)
            }
            KeyAction::Right => {
                let note = if self.atoms.is_empty() { "Right (Idle): passthrough" } else { "Right: already at end of preedit" };
                self.finish_recompute(engine, live_entities, cancel_token, false, note, full_cache)
            }
            KeyAction::Escape | KeyAction::Char { ch: '\u{001b}' } => {
                if let Some(undo) = self.last_closed_by_aux2.take() {
                    let (ClosedAux2Undo::Global { prev_pinned_patches, .. }
                        | ClosedAux2Undo::Locked { prev_pinned_patches, .. }) = undo;
                    self.pinned_patches = prev_pinned_patches;
                    if self.pinned_patches.is_empty() {
                        self.amend_initial_base_spans = None;
                    }
                    self.pending_aux2_resolve = None;
                    self.pending_refined = None;
                    self.page_index = 0;
                    self.finish_recompute(
                        engine, live_entities, cancel_token, defer_neural_on_preedit,
                        "Escape: reverted last aux2 amend patch", full_cache,
                    )
                } else {
                    self.clear_preedit_buffers_with_cache(full_cache.as_deref_mut());
                    self.pending_retype = None;
                    self.clear_amend_state_and_patches();
                    self.clear_pending_amends_and_bump_comp();
                    self.page_index = 0;
                    self.finish_recompute(engine, live_entities, cancel_token, false, "Escape: cleared preedit buffer", full_cache)
                }
            }
            KeyAction::Backspace | KeyAction::Char { ch: '\u{0008}' | '⌫' } => {
                self.handle_backspace(engine, live_entities, cancel_token, defer_neural_on_preedit, full_cache)
            }
            KeyAction::Space | KeyAction::Char { ch: ' ' } => self.handle_space(engine, live_entities, full_cache),
            KeyAction::Enter | KeyAction::Char { ch: '\n' } => unreachable!(),
            KeyAction::SelectCandidate { index } => {
                self.handle_select_candidate(engine, index, live_entities, saw_stage1, full_cache)
            }
            KeyAction::PageNext => self.step_page(engine, 1, live_entities, cancel_token, defer_neural_on_preedit, full_cache),
            KeyAction::PagePrev => self.step_page(engine, -1, live_entities, cancel_token, defer_neural_on_preedit, full_cache),
            KeyAction::Char { ch } => self.handle_printable_char(
                engine, ch, live_entities, cancel_token, defer_neural_on_preedit, saw_stage1, full_cache,
            ),
        };
        self.stage1_unacked = snap.neural_pending;
        snap
    }

    pub fn refine_pending_neural(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
    ) -> Option<SessionSnapshot> {
        if !engine.has_neural() || self.atoms.is_empty() || cancel_token.is_some_and(|c| c.is_cancelled()) {
            return None;
        }
        let parsed = parse_atoms(&self.atoms);
        if !is_composing_mode(parsed.structural_mode) {
            return None;
        }

        let t0 = StepTimer::start();
        if let Some(sess) = &self.amend_session {
            let AmendPhaseData::CapsuleAux1 { aux1, search_out, refined: false } = &sess.phase else { return None };
            if search_out.shortlist.len() <= 1 {
                return None;
            }
            let model_hist = model_history_cow(&self.committed_history, &self.config);
            let (mut shortlist, base_text, aux1_key) = (search_out.shortlist.clone(), search_out.base_text.clone(), aux1.clone());
            plan_b_stage2_rerank(&mut shortlist, &base_text, &model_hist, &engine.lm, self.decode_cache.neural_scratch_mut(), cancel_token)?;
            if cancel_token.is_some_and(|c| c.is_cancelled()) {
                return None;
            }
            let elapsed_us = t0.elapsed_us();
            self.last_decode_us = elapsed_us;
            let snap = self.build_amend_mode_snapshot_with_override(&parsed, elapsed_us, None, false, engine, Some(&shortlist), Some(true)).0;
            self.pending_refined_aux1 = Some((self.revision, aux1_key, shortlist));
            return Some(snap);
        }

        let mut resolved_patches_out = None;
        let constraints_override = if self.pending_aux2_resolve.is_some() {
            let (patches, _) = self.resolve_pending_aux2_for_preview(engine, cancel_token, None)?;
            let cs: Vec<_> = patches.iter().map(|p| p.constraint.clone()).collect();
            resolved_patches_out = Some(patches);
            Some(cs)
        } else {
            None
        };

        let ov_rev = engine.store.override_revision();
        let decoded = if let Some(ref cs) = constraints_override {
            let d = run_lattice_decode(
                engine, &self.config, &self.committed_history, &parsed.segments,
                live_entities, cancel_token, false, cs, Some(&mut self.decode_cache),
            );
            if let Some(ref mut patches) = resolved_patches_out {
                if d.surviving_amend_constraints < patches.len() {
                    patches.truncate(d.surviving_amend_constraints);
                }
            }
            d
        } else {
            self.decode_segments(engine, &parsed.segments, live_entities, cancel_token, None)
        };
        if cancel_token.is_some_and(|c| c.is_cancelled()) {
            return None;
        }
        let elapsed_us = t0.elapsed_us();
        self.last_decode_us = elapsed_us;
        let eff_scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        Some(self.build_deferred_refined_preview(
            parsed, decoded, elapsed_us, eff_scheme, ov_rev, self.revision, resolved_patches_out,
        ))
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn capture_pending_neural_input(&mut self, engine: &Engine) -> Option<PendingNeuralInput> {
        if !engine.has_neural() || self.atoms.is_empty() {
            return None;
        }
        let (store_rev, store_tick, pack_revision, pack_overlay_revision, engine_revision) = self.engine_revisions(engine);
        let payload = match &self.amend_session {
            None => PendingNeuralPayload::NormalLattice {
                atoms: self.atoms.clone(),
                amend_constraints: self.active_constraints(),
                pending_aux2_resolve: self.pending_aux2_resolve.clone(),
            },
            Some(AmendSession { phase: AmendPhaseData::CapsuleAux1 { aux1, search_out, refined: false }, .. })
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
        &mut self,
        engine: &Engine,
        pending: &mut Option<RefinedNeuralOutput>,
        cancel: NeuralCancelToken<'_>,
    ) -> Option<SessionSnapshot> {
        let out = pending.as_ref()?;
        if cancel.is_cancelled() || !self.refined_output_revisions_match(engine, out) {
            return None;
        }
        let payload_matches = match (&self.amend_session, &out.payload) {
            (None, RefinedNeuralPayload::NormalLattice { resolved_aux2, .. }) => resolved_aux2.as_ref().is_none_or(|r| {
                self.pending_aux2_resolve.as_ref().is_some_and(|p| {
                    p.optimistic_range == r.optimistic_range && p.aux_keys == r.aux_keys
                })
            }),
            (
                Some(AmendSession { phase: AmendPhaseData::CapsuleAux1 { aux1: cur_aux1, .. }, .. }),
                RefinedNeuralPayload::AmendAuxSearch { aux1, .. },
            ) => cur_aux1 == aux1,
            _ => false,
        };
        if !payload_matches {
            return None;
        }

        let output = pending.take()?;
        self.last_decode_us = output.elapsed_us;
        match output.payload {
            RefinedNeuralPayload::NormalLattice { exact_cache, parsed, decoded, resolved_aux2 } => {
                self.refined_exact_cache = Some(exact_cache);
                let eff_scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
                let ov_rev = engine.store.override_revision();
                Some(self.build_deferred_refined_preview(
                    parsed, decoded, output.elapsed_us, eff_scheme, ov_rev, output.revision,
                    resolved_aux2.map(|r| r.resolved_patches),
                ))
            }
            RefinedNeuralPayload::AmendAuxSearch { aux1, shortlist } => {
                let parsed = parse_atoms(&self.atoms);
                let snap = self.build_amend_mode_snapshot_with_override(
                    &parsed, output.elapsed_us, None, false, engine, Some(&shortlist), Some(true),
                ).0;
                self.pending_refined_aux1 = Some((output.revision, aux1, shortlist));
                Some(snap)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_snapshot(
        &self,
        raw_display: String,
        active_key_count: usize,
        mode: InputMode,
        preedit_segments: Vec<PreeditSegment>,
        candidates: Vec<CandidateView>,
        decode_us: u64,
        committed: Option<String>,
        page_index: usize,
        total_pages: usize,
        neural_pending: bool,
        amend_ui: Option<AmendUiState>,
    ) -> SessionSnapshot {
        SessionSnapshot {
            committed,
            committed_history: self.committed_history.clone(),
            raw_display,
            active_key_count,
            mode,
            preedit_segments,
            candidates,
            decode_us,
            last_event_note: self.last_event_note.clone(),
            config: self.config.clone(),
            page_index,
            total_pages,
            revision: self.revision,
            neural_pending,
            amend_ui,
        }
    }

    fn build_deferred_refined_preview(
        &mut self,
        parsed: ParsedBuffer,
        mut decoded: DecodeOutput,
        elapsed_us: u64,
        eff_scheme: InputScheme,
        ov_rev: u64,
        rev: u64,
        resolved_patches: Option<Vec<PinnedPatch>>,
    ) -> SessionSnapshot {
        self.last_step_telemetry = std::mem::take(&mut decoded.telemetry);
        let mode = resolve_effective_mode(&parsed, &decoded);
        let top_last_span = top_last_span_of(&decoded.candidates);
        let trailing_cap = compute_trailing_cap_summary(&parsed, &decoded);
        let can_amend_top1 = Self::top1_can_amend(decoded.candidates.first(), decoded.active_key_count, &parsed.raw_display);
        let patches_ref = resolved_patches.as_deref().unwrap_or(&self.pinned_patches);
        let pinned_ranges: Vec<Range<usize>> = patches_ref.iter().map(|p| p.raw_key_range.clone()).collect();
        let suspect_mask = self.compute_normal_suspect_mask_with_pinned(
            mode, &decoded.candidates, decoded.active_key_count, eff_scheme, &pinned_ranges,
        );
        let top1_intervals = (!pinned_ranges.is_empty())
            .then(|| decoded.candidates.first().map(|c| compute_span_key_intervals(&c.spans)))
            .flatten()
            .unwrap_or_default();
        let full_cands = decoded.candidates.clone();
        let (page_index, total_pages, page_candidates) =
            take_page(&mut decoded.candidates, self.config.page_size, self.page_index);
        self.pending_refined = Some(PendingRefinedDisplay {
            revision: rev, override_rev: ov_rev, candidates: full_cands, mode,
            top_last_span, trailing_cap, resolved_patches,
        });
        let mut snap = self.assemble_snapshot(
            parsed.raw_display, decoded.active_key_count, mode, decoded.preedit_segments,
            page_candidates, elapsed_us, None, page_index, total_pages, false, None,
        );
        self.decorate_normal_snapshot_with_pinned(&mut snap, can_amend_top1, &suspect_mask, &top1_intervals, &pinned_ranges);
        snap
    }

    fn decode_readonly_normal_parts(&self, engine: &Engine) -> (ParsedBuffer, DecodeOutput, u64, InputMode, Vec<u8>, Vec<Range<usize>>) {
        let t0 = StepTimer::start();
        let parsed = parse_atoms(&self.atoms);
        let constraints = self.active_constraints();
        let decoded = run_lattice_decode(
            engine, &self.config, &self.committed_history, &parsed.segments, None, None, false, &constraints, None,
        );
        let decode_us = if self.last_decode_us > 0 { self.last_decode_us } else { t0.elapsed_us() };
        let mode = resolve_effective_mode(&parsed, &decoded);
        let eff_scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        let suspect_mask = self.compute_normal_suspect_mask(mode, &decoded.candidates, decoded.active_key_count, eff_scheme);
        let top1_intervals = decoded.candidates.first().map(|c| compute_span_key_intervals(&c.spans)).unwrap_or_default();
        (parsed, decoded, decode_us, mode, suspect_mask, top1_intervals)
    }

    /// Pure read-only snapshot of current session state.
    pub fn snapshot(&self, engine: &Engine) -> SessionSnapshot {
        if self.in_amend_mode() {
            let t0 = StepTimer::start();
            let parsed = parse_atoms(&self.atoms);
            let decode_us = if self.last_decode_us > 0 { self.last_decode_us } else { t0.elapsed_us() };
            return self.build_amend_mode_snapshot(&parsed, decode_us, self.last_committed.clone(), false, engine).0;
        }
        let (parsed, mut decoded, decode_us, mode, suspect_mask, top1_intervals) = self.decode_readonly_normal_parts(engine);
        let can_amend_top1 = Self::top1_can_amend(decoded.candidates.first(), decoded.active_key_count, &parsed.raw_display);
        let (page_index, total_pages, candidates) = take_page(&mut decoded.candidates, self.config.page_size, self.page_index);
        let mut snap = self.assemble_snapshot(
            parsed.raw_display, decoded.active_key_count, mode, decoded.preedit_segments,
            candidates, decode_us, self.last_committed.clone(), page_index, total_pages, false, None,
        );
        self.decorate_normal_snapshot(&mut snap, can_amend_top1, &suspect_mask, &top1_intervals);
        snap
    }

    /// Refresh and acknowledge displayed candidates and routing metadata in-place (used by
    /// `AsyncEngineHost::snapshot` after out-of-band overrides or config refreshes).
    pub fn refresh_snapshot(&mut self, engine: &Engine) -> SessionSnapshot {
        if self.in_amend_mode() {
            return self.snapshot(engine);
        }
        let ov_rev = engine.store.override_revision();
        let (parsed, mut decoded, decode_us, mode, suspect_mask, top1_intervals) = self.decode_readonly_normal_parts(engine);
        self.cached_top_last_span = top_last_span_of(&decoded.candidates);
        self.cached_trailing_cap = compute_trailing_cap_summary(&parsed, &decoded);
        let can_amend_top1 = Self::top1_can_amend(decoded.candidates.first(), decoded.active_key_count, &parsed.raw_display);
        let full_displayed = if self.atoms.is_empty() { Vec::new() } else { decoded.candidates.clone() };
        let (page_index, total_pages, candidates) = take_page(&mut decoded.candidates, self.config.page_size, self.page_index);
        self.page_index = page_index;
        self.cached_mode = mode;
        self.cached_cand_count = candidates.len();
        self.set_displayed_candidates(full_displayed, ov_rev, false);
        let mut snap = self.assemble_snapshot(
            parsed.raw_display, decoded.active_key_count, mode, decoded.preedit_segments,
            candidates, decode_us, self.last_committed.clone(), page_index, total_pages, false, None,
        );
        self.decorate_normal_snapshot(&mut snap, can_amend_top1, &suspect_mask, &top1_intervals);
        snap
    }

    /// Return the full unpaged list of currently displayed candidates (Normal or Amend) in O(1)
    /// without mutating `page_index` or preempting any background Stage-2 worker.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn all_displayed_candidates(&self, engine: &Engine) -> Vec<CandidateView> {
        if self.atoms.is_empty() {
            return Vec::new();
        }
        if let Some(sess) = &self.amend_session {
            return self.build_amend_candidates_and_ui(sess, engine, None, None).1;
        }
        if !self.displayed_candidates.is_empty()
            && !self.displayed_context_stale
            && self.displayed_override_rev == engine.store.override_revision()
        {
            return self.displayed_candidates.clone();
        }
        let parsed = parse_atoms(&self.atoms);
        let constraints = self.active_constraints();
        run_lattice_decode(
            engine, &self.config, &self.committed_history, &parsed.segments, None, None, false, &constraints, None,
        ).candidates
    }

    fn finish_candidate_commit(
        &mut self,
        chunk: String,
        consumed_keys: usize,
        active_key_count: usize,
        note: String,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) {
        if consumed_keys > 0 && consumed_keys < active_key_count {
            drop_leading_key_atoms(&mut self.atoms, consumed_keys);
        } else {
            self.atoms.clear();
        }
        self.trim_caches_idle(full_cache);
        self.page_index = 0;
        self.last_committed = Some(chunk);
        self.last_event_note = note;
    }

    /// Select a candidate matching `text` (or 0-based `slot_hint` when `text` is empty) across ALL
    /// pages without requiring the caller to step `PageNext`/`PagePrev` loops.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn select_candidate_matching_with_cache(
        &mut self,
        engine: &Engine,
        text: &str,
        slot_hint: Option<usize>,
        live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let prev_rev = self.revision;
        self.bump_revision();
        self.last_committed = None;
        self.amend_warning = None;
        self.last_closed_by_aux2 = None;

        if self.atoms.is_empty() {
            return self.finish_recompute(
                engine, live_entities, None, false, "select_candidate_matching: buffer idle", full_cache,
            );
        }
        let match_slot = |cands: &[CandidateView]| -> Option<usize> {
            if !text.is_empty() {
                slot_hint.filter(|&i| cands.get(i).is_some_and(|c| c.text == text))
                    .or_else(|| cands.iter().position(|c| c.text == text))
            } else {
                slot_hint.or(Some(0)).filter(|&i| i < cands.len())
            }
        };

        if self.in_amend_mode() {
            self.apply_pending_refined_aux1(prev_rev);
            let all_cands = self.build_amend_candidates_and_ui(self.amend_session.as_ref().unwrap(), engine, None, None).1;
            let Some(abs_idx) = match_slot(&all_cands) else {
                let parsed = parse_atoms(&self.atoms);
                self.last_event_note = "select_candidate_matching: amend candidate not found".to_string();
                let snap = self.finalize_amend_snapshot(&parsed, 0, None, false, engine);
                self.stage1_unacked = false;
                return snap;
            };
            let sess = self.amend_session.take().unwrap();
            let snap = self.pin_amend_abs_index(sess, abs_idx, engine, live_entities, None, false, full_cache);
            self.stage1_unacked = snap.neural_pending;
            return snap;
        }

        let parsed = parse_atoms(&self.atoms);
        let aux2_meta = self.settle_pending_aux2_for_commit(engine, full_cache.as_deref_mut());
        let decoded = self.decode_segments(engine, &parsed.segments, live_entities, None, full_cache.as_deref_mut());
        self.apply_aux2_cascade_after_decode(aux2_meta, &decoded);

        let scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        let full_dual_code = match parsed.segments.as_slice() {
            [LatticeSegment::Dual { keys }] if keys.len() == decoded.active_key_count => Some(keys.as_str()),
            _ => None,
        };
        let Some(abs_idx) = match_slot(&decoded.candidates).filter(|&i| {
            !crate::decoder::is_candidate_view_hidden_for_store(
                &engine.store, scheme, full_dual_code, decoded.active_key_count,
                self.config.pangu_spacing, &decoded.candidates[i],
            )
        }) else {
            let ov_rev = engine.store.override_revision();
            self.last_event_note = "select_candidate_matching: candidate not found".to_string();
            return self.build_paged_snapshot(parsed, decoded, 0, None, false, false, scheme, ov_rev);
        };

        let ck = decoded.candidates[abs_idx].consumed_keys;
        let is_partial = ck > 0 && ck < decoded.active_key_count;
        let chunk = self.record_and_commit_candidate(engine, &decoded.candidates, abs_idx, is_partial);
        let note = format!("select_candidate_matching(#{}): committed \"{chunk}\"", abs_idx + 1);
        self.finish_candidate_commit(chunk, ck, decoded.active_key_count, note, full_cache.as_deref_mut());
        let snap = self.recompute_and_snapshot_with_options(engine, live_entities, None, false, full_cache);
        self.stage1_unacked = snap.neural_pending;
        snap
    }

    fn compute_normal_suspect_mask(
        &self,
        mode: InputMode,
        full_candidates: &[CandidateView],
        active_key_count: usize,
        scheme: InputScheme,
    ) -> Vec<u8> {
        self.compute_normal_suspect_mask_with_pinned(mode, full_candidates, active_key_count, scheme, &self.pinned_ranges())
    }

    fn compute_normal_suspect_mask_with_pinned(
        &self,
        mode: InputMode,
        full_candidates: &[CandidateView],
        active_key_count: usize,
        scheme: InputScheme,
        pinned: &[Range<usize>],
    ) -> Vec<u8> {
        if !self.config.enable_suspect_underline
            || mode != InputMode::DualTrack
            || active_key_count <= self.config.suspect_tail_guard_keys.max(4)
        {
            return Vec::new();
        }
        compute_steady_zone_suspect_mask(
            full_candidates, active_key_count, pinned, scheme,
            self.config.suspect_warn_threshold, self.config.suspect_tail_guard_keys,
        )
    }

    fn top1_can_amend(top1: Option<&CandidateView>, active_key_count: usize, raw_display: &str) -> bool {
        top1.is_some_and(|top1| {
            top1.spans.iter().any(is_editable_cjk_span)
                || (top1.spans.iter().any(|sp| sp.kind == SpanKind::FastPhrase)
                    && active_key_count >= 2
                    && raw_display.bytes().all(|b| b.is_ascii_lowercase()))
        })
    }

    fn decorate_normal_snapshot(
        &self,
        snap: &mut SessionSnapshot,
        can_amend_top1: bool,
        suspect_mask: &[u8],
        top1_intervals: &[Range<usize>],
    ) {
        self.decorate_normal_snapshot_with_pinned(snap, can_amend_top1, suspect_mask, top1_intervals, &self.pinned_ranges());
    }

    fn decorate_normal_snapshot_with_pinned(
        &self,
        snap: &mut SessionSnapshot,
        can_amend_top1: bool,
        suspect_mask: &[u8],
        top1_intervals: &[Range<usize>],
        pinned_ranges: &[Range<usize>],
    ) {
        if !self.config.enable_smart_amend {
            snap.amend_ui = None;
            return;
        }
        if snap.mode == InputMode::DualTrack && !self.atoms.is_empty() {
            decorate_preedit_segments(&mut snap.preedit_segments, suspect_mask, top1_intervals, pinned_ranges);
            if can_amend_top1 || !pinned_ranges.is_empty() || self.amend_warning.is_some() {
                snap.amend_ui = Some(AmendUiState {
                    phase: AmendPhase::Normal,
                    aux_keys: String::new(),
                    focus_span_index: None,
                    pinned_count: pinned_ranges.len(),
                    warning: self.amend_warning.clone(),
                    digit_pins_only: false,
                    can_amend: can_amend_top1,
                });
            }
        }
    }

    #[inline]
    fn reconcile_surviving_patches(&mut self, decoded: &DecodeOutput) {
        if !self.pinned_patches.is_empty() && decoded.surviving_amend_constraints < self.pinned_patches.len() {
            self.pinned_patches.truncate(decoded.surviving_amend_constraints);
            if self.pinned_patches.is_empty() {
                self.amend_initial_base_spans = None;
                self.pending_aux2_resolve = None;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_paged_snapshot(
        &mut self,
        parsed: ParsedBuffer,
        mut decoded: DecodeOutput,
        decode_us: u64,
        committed: Option<String>,
        store_deferred: bool,
        neural_pending: bool,
        eff_scheme: InputScheme,
        override_rev: u64,
    ) -> SessionSnapshot {
        self.reconcile_surviving_patches(&decoded);
        let mode = resolve_effective_mode(&parsed, &decoded);
        let top_last_span = top_last_span_of(&decoded.candidates);
        let trailing_cap = compute_trailing_cap_summary(&parsed, &decoded);
        let can_amend_top1 = Self::top1_can_amend(decoded.candidates.first(), decoded.active_key_count, &parsed.raw_display);
        let suspect_mask = self.compute_normal_suspect_mask(mode, &decoded.candidates, decoded.active_key_count, eff_scheme);
        let top1_intervals = (!self.pinned_patches.is_empty())
            .then(|| decoded.candidates.first().map(|c| compute_span_key_intervals(&c.spans)))
            .flatten()
            .unwrap_or_default();
        let (page_index, total_pages, page_candidates) = if store_deferred {
            let (ps, total) = (self.config.page_size.max(1), decoded.candidates.len());
            let total_pages = total.div_ceil(ps).max(1);
            let clamped_idx = self.page_index.min(total_pages - 1);
            let start = clamped_idx * ps;
            let page = if start < total { decoded.candidates[start..(start + ps).min(total)].to_vec() } else { Vec::new() };
            self.set_displayed_candidates(decoded.candidates, override_rev, true);
            (clamped_idx, total_pages, page)
        } else {
            let full = if self.atoms.is_empty() { Vec::new() } else { decoded.candidates.clone() };
            self.set_displayed_candidates(full, override_rev, false);
            take_page(&mut decoded.candidates, self.config.page_size, self.page_index)
        };
        decoded.candidates = page_candidates;
        self.build_snapshot_from_page(
            parsed, decoded, page_index, total_pages, decode_us, committed, neural_pending,
            top_last_span, trailing_cap, can_amend_top1, &suspect_mask, &top1_intervals,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_snapshot_from_page(
        &mut self,
        parsed: ParsedBuffer,
        mut decoded: DecodeOutput,
        page_index: usize,
        total_pages: usize,
        decode_us: u64,
        committed: Option<String>,
        neural_pending: bool,
        top_last_span: Option<(SpanKind, usize)>,
        trailing_cap: Option<TrailingCapSummary>,
        can_amend_top1: bool,
        suspect_mask: &[u8],
        top1_intervals: &[Range<usize>],
    ) -> SessionSnapshot {
        self.reconcile_surviving_patches(&decoded);
        self.last_step_telemetry = std::mem::take(&mut decoded.telemetry);
        let mode = resolve_effective_mode(&parsed, &decoded);
        self.cached_top_last_span = top_last_span;
        self.cached_trailing_cap = trailing_cap;
        self.page_index = page_index;
        self.cached_mode = mode;
        self.cached_cand_count = decoded.candidates.len();
        let mut snap = self.assemble_snapshot(
            parsed.raw_display, decoded.active_key_count, mode, decoded.preedit_segments,
            decoded.candidates, decode_us, committed, self.page_index, total_pages, neural_pending, None,
        );
        self.decorate_normal_snapshot(&mut snap, can_amend_top1, suspect_mask, top1_intervals);
        snap
    }

    fn decode_segments(
        &mut self,
        engine: &Engine,
        segments: &[LatticeSegment],
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> DecodeOutput {
        self.decode_segments_with_mode(engine, segments, live_entities, cancel_token, false, full_cache)
    }

    fn decode_segments_for_commit(
        &mut self,
        engine: &Engine,
        segments: &[LatticeSegment],
        live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> DecodeOutput {
        let constraints = self.active_constraints();
        let (dict, compound2_override) = engine.dict_and_compound2_for_scheme(self.config.input_scheme);
        let (_, pack_rev) = engine.packs.resolve_overlay(&self.config.enabled_packs, dict);
        let extras = ExtraScoringContext {
            live_entities, cancel_token: None, fast_preedit: false,
            fast_phrases: Some(engine.fast_phrases_for_scheme(dict.scheme())),
            compound2_override, amend_constraints: &constraints,
        };
        if let Some(d) = self.refined_exact_cache.as_mut().and_then(|c| {
            c.take_exact_full(segments, &self.committed_history, &self.config, &engine.store, pack_rev, engine.engine_revision(), &extras)
        }) {
            return d;
        }
        self.refined_exact_cache = None;
        let target_cache = full_cache.as_deref_mut().unwrap_or(&mut self.decode_cache);
        if let Some(d) = target_cache.take_exact_full(
            segments, &self.committed_history, &self.config, &engine.store, pack_rev, engine.engine_revision(), &extras,
        ) {
            return d;
        }
        let out = run_lattice_decode(
            engine, &self.config, &self.committed_history, segments, live_entities, None, false, &constraints, Some(target_cache),
        );
        self.reconcile_surviving_patches(&out);
        out
    }

    fn decode_segments_paged(
        &mut self,
        engine: &Engine,
        segments: &[LatticeSegment],
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        page_index: usize,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> (usize, usize, DecodeOutput, bool) {
        if self.refined_exact_cache.is_some() && !cancel_token.is_some_and(|c| c.is_cancelled()) {
            if let Some((p, tp, out, from_refined)) =
                self.lookup_exact_cached_decode_paged(engine, segments, live_entities, page_index, full_cache.as_deref())
            {
                if !from_refined {
                    self.refined_exact_cache = None;
                }
                return (p, tp, out, from_refined);
            }
            self.refined_exact_cache = None;
        }
        let constraints = self.active_constraints();
        let target_cache = full_cache.as_deref_mut().unwrap_or(&mut self.decode_cache);
        let (p, tp, out) = run_lattice_decode_paged(
            engine, &self.config, &self.committed_history, segments, live_entities,
            cancel_token, false, &constraints, Some(target_cache), page_index,
        );
        (p, tp, out, false)
    }

    fn decode_segments_with_mode(
        &mut self,
        engine: &Engine,
        segments: &[LatticeSegment],
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        fast_preedit: bool,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> DecodeOutput {
        if !fast_preedit && self.refined_exact_cache.is_some() && !cancel_token.is_some_and(|c| c.is_cancelled()) {
            if let Some((decoded, from_refined)) =
                self.lookup_exact_cached_decode(engine, segments, live_entities, full_cache.as_deref())
            {
                if !from_refined {
                    self.refined_exact_cache = None;
                }
                return decoded;
            }
            self.refined_exact_cache = None;
        }
        let constraints = self.active_constraints();
        let target_cache = if fast_preedit {
            &mut self.fast_cache
        } else {
            full_cache.as_deref_mut().unwrap_or(&mut self.decode_cache)
        };
        let out = run_lattice_decode(
            engine, &self.config, &self.committed_history, segments, live_entities,
            cancel_token, fast_preedit, &constraints, Some(target_cache),
        );
        self.reconcile_surviving_patches(&out);
        out
    }

    fn lookup_exact_cached_with<T>(
        &self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        full_cache: Option<&IncrementalDecodeCache>,
        probe_exact: impl Fn(&ExactDecodeCache, u64, &ExtraScoringContext<'_>) -> Option<T>,
        probe_inc: impl Fn(&IncrementalDecodeCache, u64, &ExtraScoringContext<'_>) -> Option<T>,
    ) -> Option<(T, bool)> {
        let constraints = self.active_constraints();
        let (dict, compound2_override) = engine.dict_and_compound2_for_scheme(self.config.input_scheme);
        let (_, pack_rev) = engine.packs.resolve_overlay(&self.config.enabled_packs, dict);
        let extras = ExtraScoringContext {
            live_entities, cancel_token: None, fast_preedit: false,
            fast_phrases: Some(engine.fast_phrases_for_scheme(dict.scheme())),
            compound2_override, amend_constraints: &constraints,
        };
        if let Some(hit) = self.refined_exact_cache.as_ref().and_then(|c| probe_exact(c, pack_rev, &extras)) {
            return Some((hit, true));
        }
        probe_inc(full_cache.unwrap_or(&self.decode_cache), pack_rev, &extras).map(|hit| (hit, false))
    }

    fn lookup_exact_cached_decode(
        &self,
        engine: &Engine,
        segments: &[LatticeSegment],
        live_entities: Option<&HashMap<String, f64>>,
        full_cache: Option<&IncrementalDecodeCache>,
    ) -> Option<(DecodeOutput, bool)> {
        self.lookup_exact_cached_with(
            engine, live_entities, full_cache,
            |c, pr, ex| c.lookup_exact_full(segments, &self.committed_history, &self.config, &engine.store, pr, engine.engine_revision(), ex),
            |c, pr, ex| c.lookup_exact_full(segments, &self.committed_history, &self.config, &engine.store, pr, engine.engine_revision(), ex),
        )
    }

    fn lookup_exact_cached_decode_paged(
        &self,
        engine: &Engine,
        segments: &[LatticeSegment],
        live_entities: Option<&HashMap<String, f64>>,
        page_index: usize,
        full_cache: Option<&IncrementalDecodeCache>,
    ) -> Option<(usize, usize, DecodeOutput, bool)> {
        self.lookup_exact_cached_with(
            engine, live_entities, full_cache,
            |c, pr, ex| c.lookup_exact_full_paged(segments, &self.committed_history, &self.config, &engine.store, pr, engine.engine_revision(), ex, page_index),
            |c, pr, ex| c.lookup_exact_full_paged(segments, &self.committed_history, &self.config, &engine.store, pr, engine.engine_revision(), ex, page_index),
        )
        .map(|((p, tp, hit), from_ref)| (p, tp, hit, from_ref))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_recompute(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
        note: impl AsRef<str>,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        self.last_event_note.clear();
        self.last_event_note.push_str(note.as_ref());
        self.recompute_and_snapshot_with_options(engine, live_entities, cancel_token, defer_neural_on_preedit, full_cache)
    }

    #[allow(clippy::too_many_arguments)]
    fn push_and_recompute(
        &mut self,
        atom: InputAtom,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
        note: impl AsRef<str>,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        self.atoms.push(atom);
        self.finish_recompute(engine, live_entities, cancel_token, defer_neural_on_preedit, note, full_cache)
    }

    fn recompute_and_snapshot(&mut self, engine: &Engine) -> SessionSnapshot {
        self.recompute_and_snapshot_with_options(engine, None, None, false, None)
    }

    fn recompute_and_snapshot_with_options(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let t0 = StepTimer::start();
        let parsed = parse_atoms(&self.atoms);
        let eff_scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        let should_defer = defer_neural_on_preedit
            && engine.has_neural()
            && self.last_committed.is_none()
            && !self.atoms.is_empty()
            && is_composing_mode(parsed.structural_mode);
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
                self.refined_exact_cache.as_ref().and_then(|c| c.last_output_ref())
                    .map_or(decoded.candidates.as_slice(), |o| o.candidates.as_slice())
            } else {
                full_cache.as_deref().unwrap_or(&self.decode_cache).last_output_ref()
                    .map_or(decoded.candidates.as_slice(), |o| o.candidates.as_slice())
            };
            let top_last_span = top_last_span_of(full_cands_ref);
            let trailing_cap = compute_trailing_cap_summary(&parsed, &decoded);
            let can_amend_top1 = Self::top1_can_amend(full_cands_ref.first(), decoded.active_key_count, &parsed.raw_display);
            let suspect_mask = self.compute_normal_suspect_mask(mode, full_cands_ref, decoded.active_key_count, eff_scheme);
            let top1_intervals = (!self.pinned_patches.is_empty())
                .then(|| decoded.candidates.first().map(|c| compute_span_key_intervals(&c.spans)))
                .flatten()
                .unwrap_or_default();
            self.set_displayed_candidates(full_cands_ref.to_vec(), ov_rev, false);
            return self.build_snapshot_from_page(
                parsed, decoded, page_index, total_pages, elapsed_us, committed, false,
                top_last_span, trailing_cap, can_amend_top1, &suspect_mask, &top1_intervals,
            );
        }
        let decoded = self.decode_segments_with_mode(
            engine, &parsed.segments, live_entities, effective_cancel, should_defer, full_cache,
        );
        let elapsed_us = t0.elapsed_us();
        self.last_decode_us = elapsed_us;
        let committed = self.last_committed.clone();
        self.build_paged_snapshot(parsed, decoded, elapsed_us, committed, should_defer, should_defer, eff_scheme, ov_rev)
    }

    fn step_page(
        &mut self,
        engine: &Engine,
        delta: isize,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let (label, note) = if delta > 0 {
            ("PageNext", "PageNext: advanced candidate page")
        } else {
            ("PagePrev", "PagePrev: moved to previous candidate page")
        };
        if self.atoms.is_empty() {
            self.page_index = 0;
            return self.finish_recompute(engine, live_entities, cancel_token, false, format!("{label}: buffer idle"), full_cache);
        }
        self.page_index = if delta > 0 {
            self.page_index.saturating_add(delta as usize)
        } else {
            self.page_index.saturating_sub((-delta) as usize)
        };
        self.last_event_note = note.to_string();
        let parsed = parse_atoms(&self.atoms);
        let eff_scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        let ov_rev = engine.store.override_revision();
        if let Some((decoded, from_refined)) =
            self.lookup_exact_cached_decode(engine, &parsed.segments, live_entities, full_cache.as_deref())
        {
            if !from_refined {
                self.refined_exact_cache = None;
            }
            let committed = self.last_committed.clone();
            return self.build_paged_snapshot(parsed, decoded, 0, committed, false, false, eff_scheme, ov_rev);
        }
        self.recompute_and_snapshot_with_options(engine, live_entities, cancel_token, defer_neural_on_preedit, full_cache)
    }

    fn handle_backspace(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        self.page_index = 0;
        if let Some(undo) = self.last_closed_by_aux2.take() {
            self.pending_aux2_resolve = None;
            self.pending_refined = None;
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
                    if self.pinned_patches.is_empty() {
                        self.amend_initial_base_spans = None;
                    }
                    let needs_refine = defer_neural_on_preedit
                        && engine.has_neural()
                        && !prev_aux1_refined
                        && prev_aux1_output.shortlist.len() > 1;
                    self.amend_session = Some(AmendSession {
                        base_decode: prev_base_decode,
                        plan_a: prev_plan_a,
                        base_used_two_code: prev_base_used_two_code,
                        phase: AmendPhaseData::CapsuleAux1 {
                            aux1: prev_aux1,
                            search_out: prev_aux1_output,
                            refined: prev_aux1_refined,
                        },
                    });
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
                    if self.pinned_patches.is_empty() {
                        self.amend_initial_base_spans = None;
                    }
                    let char_cands = self.build_focus_cands(
                        engine, &prev_base_decode, &prev_plan_a, focus_span_index, &prev_locked_aux, true,
                    );
                    self.amend_session = Some(AmendSession {
                        base_decode: prev_base_decode,
                        plan_a: prev_plan_a,
                        base_used_two_code: prev_base_used_two_code,
                        phase: AmendPhaseData::Focus {
                            span_index: focus_span_index,
                            locked: true,
                            aux: prev_locked_aux,
                            char_cands,
                        },
                    });
                    self.last_event_note = "Backspace: reverted final aux key in locked focus".to_string();
                    return self.finalize_amend_snapshot(&parsed, 0, None, false, engine);
                }
            }
        }
        if self.atoms.pop().is_some() {
            if self.atoms.is_empty() {
                self.clear_amend_state_and_patches();
                self.clear_pending_amends_and_bump_comp();
            } else if !self.pinned_patches.is_empty() || self.pending_aux2_resolve.is_some() {
                let new_total_keys: usize = self.atoms.iter().map(|&a| atom_key_count(a)).sum();
                self.pinned_patches.retain(|p| p.raw_key_range.end <= new_total_keys);
                if self.pinned_patches.is_empty() {
                    self.amend_initial_base_spans = None;
                } else if let Some(base) = self.amend_initial_base_spans.as_mut() {
                    let b_ivs = compute_span_key_intervals(base);
                    let keep_len = b_ivs.iter().take_while(|iv| iv.end <= new_total_keys).count();
                    base.truncate(keep_len);
                    if base.is_empty() {
                        self.amend_initial_base_spans = None;
                    }
                }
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
            self.trim_caches_idle(full_cache.as_deref_mut());
            self.punct.sync_from_history(&self.committed_history);
            let cur_len = self.committed_history.len();
            let mut reverted_now = false;
            let left_cjk = self.trailing_simp_cjk();
            if let Some(ref mut last_commit) = self.last_commit {
                if cur_len < last_commit.history_len_before {
                    self.last_commit = None;
                    self.pending_retype = None;
                } else {
                    let exact_idx = last_commit
                        .spans
                        .iter()
                        .position(|s| cur_len == s.hist_byte_start || cur_len == s.pre_pangu_start);
                    let target_idx = exact_idx.or_else(|| {
                        last_commit
                            .spans
                            .iter()
                            .rposition(|s| cur_len >= s.pre_pangu_start && cur_len < s.hist_byte_end)
                    });
                    if !self.readonly_store {
                        if let Some(idx) = target_idx.filter(|&i| i < last_commit.reverted_from_idx) {
                            let mut to_revert = CommitUndoOps::default();
                            for ops in &mut last_commit.slice_undo[idx..last_commit.reverted_from_idx] {
                                to_revert.extend_from(ops);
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
                        let (mut tail_raw_keys, mut tail_text, mut tail_spans) =
                            (String::new(), String::new(), Vec::with_capacity(tail_slice.len()));
                        for s in tail_slice {
                            tail_raw_keys.push_str(&normalize_raw_keys(&s.raw_code));
                            append_with_pangu(&mut tail_text, &s.surface, self.config.pangu_spacing);
                            tail_spans.push((s.raw_code.clone(), s.surface.clone(), s.kind));
                        }
                        let kept_prefix_spans = last_commit.spans[idx.saturating_sub(5)..idx]
                            .iter()
                            .map(|s| (s.raw_code.clone(), s.surface.clone(), s.kind))
                            .collect();
                        (!tail_raw_keys.is_empty()).then_some(PendingRetype {
                            tail_raw_keys, tail_text, tail_spans, kept_prefix_spans, left_cjk,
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
        if sync_punct {
            self.punct.sync_from_history(&self.committed_history);
        }
        self.last_committed = Some(chunk.clone());
        self.last_commit = None;
        self.pending_retype = None;
        chunk
    }

    fn handle_space(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        self.page_index = 0;
        if self.atoms.is_empty() {
            self.committed_history.push(' ');
            self.trim_caches_idle(full_cache.as_deref_mut());
            self.last_committed = Some(" ".to_string());
            self.last_commit = None;
            self.pending_retype = None;
            self.clear_displayed_candidates();
            return self.finish_recompute(engine, live_entities, None, false, "Space (Idle): committed literal space", full_cache);
        }

        let parsed = parse_atoms(&self.atoms);
        if matches!(parsed.segments.as_slice(), [LatticeSegment::Symbol { trigger }] if trigger == ";") {
            let custom = engine.store.list_custom_phrases();
            let syms = engine.companion.lookup_symbols(";", &custom, 9);
            self.clear_preedit_buffers_with_cache(full_cache.as_deref_mut());
            self.clear_amend_state_and_patches();
            self.clear_pending_amends_and_bump_comp();
            let raw_out = syms.first().map_or_else(|| self.map_semicolon_punct(), |s| s.surface.clone());
            let out = maybe_trad(&raw_out, self.config.enable_post_filters && self.config.traditional_output);
            let chunk = self.commit_untracked_literal(&out, true);
            return self.finish_recompute(engine, live_entities, None, false, format!("Space: committed symbol \"{chunk}\""), full_cache);
        }

        let decoded = self.resolve_pending_aux2_and_decode_for_commit(
            engine, &parsed.segments, live_entities, full_cache.as_deref_mut(),
        );
        self.clear_preedit_buffers_with_cache(full_cache.as_deref_mut());

        if !decoded.candidates.is_empty() {
            let chunk = self.record_and_commit_candidate(engine, &decoded.candidates, 0, false);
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
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        self.page_index = 0;
        self.pending_retype = None;
        self.clear_pending_amends_and_bump_comp();
        self.clear_displayed_candidates();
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
        &mut self,
        engine: &Engine,
        index: usize,
        live_entities: Option<&HashMap<String, f64>>,
        client_saw_stage1_only: bool,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        if index == 0 || self.atoms.is_empty() {
            return self.finish_recompute(engine, live_entities, None, false, format!("SelectCandidate({index}): ignored"), full_cache);
        }

        let ps = self.config.page_size.max(1);
        let is_unacked_stage1_top1 = client_saw_stage1_only && self.page_index == 0 && index == 1;
        let pin_wysiwyg = client_saw_stage1_only && (self.page_index > 0 || index > 1) && !self.displayed_candidates.is_empty();
        let override_stale = !is_unacked_stage1_top1
            && (self.displayed_override_rev != engine.store.override_revision() || self.displayed_context_stale)
            && !self.displayed_candidates.is_empty();
        let pinned_s1 = (pin_wysiwyg || override_stale).then(|| {
            let total = self.displayed_candidates.len();
            let cand = checked_page_slot(self.page_index, ps, index, total)
                .and_then(|gi| self.displayed_candidates.get(gi))
                .cloned();
            (total, cand, pin_wysiwyg)
        });

        let parsed = parse_atoms(&self.atoms);
        let aux2_cascade_meta = if pinned_s1.as_ref().is_some_and(|(_, opt, from_s1)| *from_s1 && opt.is_some()) {
            self.pending_aux2_resolve = None;
            self.pending_refined = None;
            self.refined_exact_cache = None;
            None
        } else {
            self.settle_pending_aux2_for_commit(engine, full_cache.as_deref_mut())
        };
        let decoded = if !pin_wysiwyg && !override_stale && self.page_index == 0 && index == 1 {
            self.decode_segments_for_commit(engine, &parsed.segments, live_entities, full_cache.as_deref_mut())
        } else {
            self.decode_segments(engine, &parsed.segments, live_entities, None, full_cache.as_deref_mut())
        };
        self.apply_aux2_cascade_after_decode(aux2_cascade_meta, &decoded);

        let scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        let full_dual_code = match parsed.segments.as_slice() {
            [LatticeSegment::Dual { keys }] if keys.len() == decoded.active_key_count => Some(keys.as_str()),
            _ => None,
        };
        let commit_res: Result<(String, usize), usize> = if let Some((s1_total, s1_opt, _)) = pinned_s1 {
            if let Some(s1_cand) = s1_opt {
                if crate::decoder::is_candidate_view_hidden_for_store(
                    &engine.store, scheme, full_dual_code, decoded.active_key_count, self.config.pangu_spacing, &s1_cand,
                ) {
                    return self.finish_recompute(
                        engine, live_entities, None, false, format!("SelectCandidate({index}): hidden candidate blocked"), full_cache,
                    );
                }
                let matched_s2 = decoded.candidates.iter().position(|c| c.text == s1_cand.text && c.consumed_keys == s1_cand.consumed_keys);
                let top_matches = |txt: &str| decoded.candidates.first().is_none_or(|top| top.text == txt);
                let (ck, chunk) = if let Some(s2_idx) = matched_s2 {
                    let ck = decoded.candidates[s2_idx].consumed_keys;
                    let is_partial = ck > 0 && ck < decoded.active_key_count;
                    let ch = if top_matches(&decoded.candidates[s2_idx].text) {
                        self.record_and_commit_candidate(engine, std::slice::from_ref(&decoded.candidates[s2_idx]), 0, is_partial)
                    } else {
                        self.record_and_commit_candidate(engine, &decoded.candidates, s2_idx, is_partial)
                    };
                    (ck, ch)
                } else {
                    let ck = s1_cand.consumed_keys;
                    let is_partial = ck > 0 && ck < decoded.active_key_count;
                    let ch = if top_matches(&s1_cand.text) {
                        self.record_and_commit_candidate(engine, std::slice::from_ref(&s1_cand), 0, is_partial)
                    } else {
                        self.record_and_commit_candidate(engine, &[decoded.candidates[0].clone(), s1_cand], 1, is_partial)
                    };
                    (ck, ch)
                };
                Ok((chunk, ck))
            } else {
                Err(s1_total)
            }
        } else {
            let total = decoded.candidates.len();
            if let Some(gi) = checked_page_slot(self.page_index, ps, index, total) {
                let ck = decoded.candidates[gi].consumed_keys;
                let is_partial = ck > 0 && ck < decoded.active_key_count;
                Ok((self.record_and_commit_candidate(engine, &decoded.candidates, gi, is_partial), ck))
            } else {
                Err(total)
            }
        };

        match commit_res {
            Ok((chunk, consumed_keys)) => {
                let is_partial = consumed_keys > 0 && consumed_keys < decoded.active_key_count;
                let note = if is_partial {
                    format!("Selected partial candidate #{index} (consumed {consumed_keys} keys): committed \"{chunk}\"")
                } else {
                    format!("Selected candidate #{index}: committed \"{chunk}\"")
                };
                self.finish_candidate_commit(chunk, consumed_keys, decoded.active_key_count, note, full_cache.as_deref_mut());
            }
            Err(have) => self.last_event_note = format!("Candidate #{index} out of range (have {have})"),
        }
        self.recompute_and_snapshot_with_options(engine, live_entities, None, false, full_cache)
    }

    fn flush_and_append_literal(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        literal: &str,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> String {
        let mut combined = if !self.atoms.is_empty() {
            let rem_parsed = parse_atoms(&self.atoms);
            let rem_decoded = self.resolve_pending_aux2_and_decode_for_commit(
                engine, &rem_parsed.segments, live_entities, full_cache.as_deref_mut(),
            );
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
        &mut self,
        engine: &Engine,
        ch: char,
        live_entities: Option<&HashMap<String, f64>>,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let parsed = parse_atoms(&self.atoms);
        self.commit_parsed_and_punct(engine, parsed, ch, live_entities, full_cache)
    }

    fn commit_parsed_and_punct(
        &mut self,
        engine: &Engine,
        parsed: ParsedBuffer,
        ch: char,
        live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let decoded = self.resolve_pending_aux2_and_decode_for_commit(
            engine, &parsed.segments, live_entities, full_cache.as_deref_mut(),
        );
        self.commit_current_and_punct(engine, &decoded, &parsed, ch, live_entities, full_cache)
    }

    #[inline]
    fn displayed_tail_state(&self, client_saw_stage1_only: bool) -> (Option<(SpanKind, usize)>, usize) {
        if (client_saw_stage1_only || self.stage1_unacked) && !self.displayed_candidates.is_empty() {
            let (ps, total) = (self.config.page_size.max(1), self.displayed_candidates.len());
            let clamped = self.page_index.min(total.div_ceil(ps).max(1) - 1);
            (top_last_span_of(&self.displayed_candidates), total.saturating_sub(clamped * ps).min(ps))
        } else {
            (self.cached_top_last_span, self.cached_cand_count)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_printable_char(
        &mut self,
        engine: &Engine,
        ch: char,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
        client_saw_stage1_only: bool,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        if !ch.is_ascii_digit() {
            self.page_index = 0;
        }
        let cur_mode = if self.atoms.is_empty() { InputMode::Idle } else { self.cached_mode };

        if ch.is_ascii_lowercase() && matches!(cur_mode, InputMode::Idle | InputMode::DualTrack) {
            let atom = if matches!(self.atoms.last(), Some(InputAtom::CapStart(_) | InputAtom::CapAppend(_))) {
                InputAtom::CapAppend(ch)
            } else {
                InputAtom::DualChar(ch)
            };
            let note = DUAL_APPEND_NOTES[(ch as u8 - b'a') as usize];
            return self.push_and_recompute(atom, engine, live_entities, cancel_token, defer_neural_on_preedit, note, full_cache);
        }

        if cur_mode == InputMode::VerbatimSpan {
            self.page_index = 0;
            if ch != '\'' {
                return self.push_and_recompute(
                    InputAtom::VerbatimChar(ch), engine, live_entities, cancel_token, defer_neural_on_preedit,
                    format!("VerbatimSpan: appended literal '{ch}'"), full_cache,
                );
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
            return self.push_and_recompute(
                InputAtom::CloseVerbatimQuote, engine, live_entities, cancel_token, defer_neural_on_preedit,
                "Closed '...' verbatim English capsule -> DualTrack", full_cache,
            );
        }

        let parsed = parse_atoms(&self.atoms);

        if cur_mode == InputMode::ReverseLookup {
            let py_empty = !matches!(parsed.segments.last(), Some(LatticeSegment::Pinyin { raw, .. }) if !raw.is_empty());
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
                return self.push_and_recompute(
                    InputAtom::PinyinChar(ch), engine, live_entities, cancel_token, false,
                    format!("ReverseLookup: appended '{ch}'"), full_cache,
                );
            }
            if ch.is_ascii_digit() {
                let d = (ch as u8 - b'0') as usize;
                if !py_empty && (1..=9).contains(&d) {
                    return self.handle_select_candidate(engine, d, live_entities, client_saw_stage1_only, full_cache);
                }
            }
            if py_empty {
                self.atoms.pop();
            }
            return self.decode_current_and_commit_punct(engine, ch, live_entities, full_cache);
        }

        if cur_mode == InputMode::QuickSymbol {
            let trigger = match parsed.segments.last() {
                Some(LatticeSegment::Symbol { trigger }) => trigger.as_str(),
                _ => "",
            };
            if trigger.starts_with(';') {
                if trigger == ";" && (ch.is_ascii_lowercase() || ch == ';') {
                    self.atoms.push(InputAtom::QuickSymChar(ch));
                    let new_trigger = format!(";{ch}");
                    let custom = engine.store.list_custom_phrases();
                    let syms = engine.companion.lookup_symbols(&new_trigger, &custom, 9);
                    let note = if self.config.quick_symbol_auto_commit && syms.first().is_some_and(|s| s.trigger == new_trigger) {
                        self.clear_preedit_buffers_with_cache(full_cache.as_deref_mut());
                        self.clear_pending_amends_and_bump_comp();
                        let sym_out = maybe_trad(&syms[0].surface, self.config.enable_post_filters && self.config.traditional_output);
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

        if self.atoms.is_empty() && matches!(ch, '`' | ';' | '/') {
            let (atom, note) = match ch {
                '`' => (
                    InputAtom::OpenPinyinBacktick,
                    if engine.dict_for_scheme(self.config.input_scheme).scheme() == InputScheme::MohuZrm {
                        "Opened ` Pinyin reverse lookup (shows Mohu ZRM code + root split)"
                    } else {
                        "Opened ` Pinyin reverse lookup (shows Tiger code + root split)"
                    },
                ),
                ';' => (InputAtom::QuickSymStart(';'), "Entered ';' QuickSymbol mode"),
                _ => (InputAtom::QuickSymStart('/'), "Entered '/' slash symbol/phrase mode"),
            };
            return self.push_and_recompute(atom, engine, live_entities, cancel_token, false, note, full_cache);
        }

        if ch == '\'' {
            let close_cap = cur_mode == InputMode::CapSpan
                || matches!(
                    parsed.segments.last(),
                    Some(LatticeSegment::Cap { raw, explicit_close: false })
                        if !self.trailing_cap_resolved_as_known_word_plus_zh(engine, raw, true)
                );
            let (atom, note) = if close_cap {
                (InputAtom::CloseCapQuote, "Quote in CapSpan: explicitly locked EngCap token -> DualTrack")
            } else {
                (InputAtom::OpenVerbatimQuote, "Opened '...' VerbatimSpan capsule (shielded from Tiger Code)")
            };
            return self.push_and_recompute(atom, engine, live_entities, cancel_token, defer_neural_on_preedit, note, full_cache);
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
                Some(LatticeSegment::Cap { raw, explicit_close: false })
                    if !self.trailing_cap_resolved_as_known_word_plus_zh(engine, raw, false)
            );
            let (atom, note) = if continue_cap {
                (InputAtom::CapAppend(ch), format!("CapSpan: appended '{ch}'"))
            } else {
                (InputAtom::CapStart(ch), format!("Uppercase '{ch}': entered CapSpan"))
            };
            return self.push_and_recompute(atom, engine, live_entities, cancel_token, defer_neural_on_preedit, note, full_cache);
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
        &mut self,
        engine: &Engine,
        decoded: &DecodeOutput,
        parsed: &ParsedBuffer,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> String {
        if self.atoms.is_empty() {
            return String::new();
        }
        let chunk = if !decoded.candidates.is_empty() {
            self.record_and_commit_candidate(engine, &decoded.candidates, 0, false)
        } else {
            self.pending_retype = None;
            self.clear_amend_state_and_patches();
            self.clear_pending_amends_and_bump_comp();
            if !parsed.literal_ascii.is_empty() {
                self.last_commit = None;
                self.append_to_history(&parsed.literal_ascii)
            } else {
                String::new()
            }
        };
        self.clear_preedit_buffers_with_cache(full_cache);
        chunk
    }

    fn commit_current_and_punct(
        &mut self,
        engine: &Engine,
        decoded: &DecodeOutput,
        parsed: &ParsedBuffer,
        punct: char,
        live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        self.page_index = 0;
        let had_preedit = !self.atoms.is_empty();
        let mut combined = self.flush_preedit_for_punct(engine, decoded, parsed, full_cache.as_deref_mut());
        if !had_preedit {
            self.last_commit = None;
        }
        self.pending_retype = None;
        self.clear_displayed_candidates();
        let mapped = self.map_smart_punct(punct);
        combined.push_str(&self.append_to_history(&mapped));
        self.trim_caches_idle(full_cache.as_deref_mut());
        self.last_committed = Some(combined.clone());
        self.finish_recompute(engine, live_entities, None, false, format!("Committed \"{combined}\""), full_cache)
    }

    fn map_smart_punct(&mut self, punct: char) -> String {
        if !self.config.smart_punctuation {
            return punct.to_string();
        }
        self.punct.map_punct(punct, &self.committed_history, true).unwrap_or_else(|| punct.to_string())
    }

    fn map_semicolon_punct(&mut self) -> String {
        if !self.config.smart_punctuation {
            return ";".to_string();
        }
        self.punct.map_punct(';', &self.committed_history, true).unwrap_or_else(|| "；".to_string())
    }

    fn record_and_commit_candidate(
        &mut self,
        engine: &Engine,
        candidates: &[CandidateView],
        cand_idx: usize,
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
        let (patches_for_this, initial_base_spans) =
            self.take_or_rebase_pinned_patches(chosen.consumed_keys, is_partial_commit);
        let mut pending_amends = self.take_or_rebase_pending_amends(chosen.spans.len(), is_partial_commit);

        let chosen_is_fast = chosen.spans.iter().any(|sp| sp.kind == SpanKind::FastPhrase);
        let top1_is_fast = candidates
            .first()
            .is_some_and(|c| c.spans.iter().any(|sp| sp.kind == SpanKind::FastPhrase));
        let (baseline_idx, baseline_cand) = if top1_is_fast {
            candidates
                .iter()
                .enumerate()
                .find(|(_, c)| !c.spans.iter().any(|sp| sp.kind == SpanKind::FastPhrase))
                .map_or((0, None), |(idx, c)| (idx, Some(c)))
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

        let assemble_simplified = |spans: &[SpanDebug], fallback_text: &str| {
            if spans.is_empty() { fallback_text.to_string() } else { join_span_surfaces(spans, self.config.pangu_spacing) }
        };
        let chosen_simplified_text = assemble_simplified(&chosen.spans, &chosen.text);
        let baseline_simplified_text = baseline_cand.map(|c| assemble_simplified(&c.spans, &c.text)).unwrap_or_default();

        let (mut span_to_slice_idx, mut total_slices) = (Vec::with_capacity(chosen.spans.len()), 0usize);
        for sp in &chosen.spans {
            span_to_slice_idx.push((!sp.surface.is_empty()).then(|| { let idx = total_slices; total_slices += 1; idx }));
        }

        let initial_prev_cjk = self.trailing_simp_cjk();
        let chosen_canon_seq = extract_canonical_2code_sequence(
            chosen.spans.iter().map(|sp| (sp.raw_code.as_str(), sp.surface.as_str(), sp.kind)),
        );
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
            let old_seq = extract_canonical_2code_sequence(p.tail_spans.iter().map(|(rc, surf, k)| (rc.as_str(), surf.as_str(), *k)))?;
            let new_seq = chosen_canon_seq.as_ref()?;
            (old_seq.len() == new_seq.len() && old_seq.iter().zip(new_seq.iter()).all(|(a, b)| a.0 == b.0))
                .then_some((p, false))
        });
        let matched_pending = matched_pending_info.map(|(p, _)| p);
        let pending_exact_raw = matched_pending_info.is_some_and(|(_, exact)| exact);
        let pending_canon_seq = matched_pending.filter(|_| !pending_exact_raw).and_then(|p| {
            extract_canonical_2code_sequence(p.tail_spans.iter().map(|(rc, surf, k)| (rc.as_str(), surf.as_str(), *k)))
        });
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

        let top1_score_gap = if effective_is_override {
            baseline_cand.map_or(0.0, |top1| {
                (top1.genuine_score.unwrap_or(top1.score) - chosen.genuine_score.unwrap_or(chosen.score)).max(0.0)
            })
        } else {
            0.0
        };
        let override_total_jump = if effective_is_override {
            if chosen.genuine_score.is_none()
                && (chosen.is_regime_fallback
                    || chosen.is_synthetic_draft
                    || baseline_cand.is_some_and(|b| b.is_regime_fallback))
            {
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
            pending_amends.extend(project_pinned_patches_to_amends(
                &patches_for_this,
                &chosen.spans,
                initial_base_spans.as_deref(),
                effective_scheme,
                regime_tag,
            ));
        }

        let mut span_differs_from_top1 = vec![false; chosen.spans.len()];
        let (mut records, mut diff_span_count, mut running_prev_cjk) =
            (Vec::with_capacity(chosen.spans.len()), 0usize, initial_prev_cjk);
        for (span_idx, &(raw_start, raw_end, norm_start, norm_end, sp)) in chosen_intervals.iter().enumerate() {
            if !self.readonly_store && sp.kind == SpanKind::PinyinLookup && !sp.surface.is_empty() {
                if effective_scheme == InputScheme::MohuZrm {
                    engine.store.record_reverse_lookup_with_codes(&sp.surface, &engine.companion, |ch| {
                        let info = effective_dict.lookup_char_info(ch, true)?;
                        let short_code = info.codes.iter().find(|b| b.tier == SpanKind::Primary2)
                            .or_else(|| info.codes.first()).map(|b| b.code.clone()).unwrap_or_default();
                        let full_code = info.codes.iter().find(|b| b.tier == SpanKind::Primary4)
                            .or_else(|| info.codes.iter().find(|b| b.tier == SpanKind::Primary3))
                            .or_else(|| info.codes.last()).map(|b| b.code.clone()).unwrap_or_default();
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
                    && top1_intervals.iter().filter(|&&(ts, te, _)| ts < raw_end && te > raw_start)
                        .any(|&(_, _, tsp)| crosses_modality_or_case(sp.kind, &sp.surface, tsp.kind, &tsp.surface)))
                    || (differs_from_retype
                        && pending_intervals.iter().filter(|&&(ps, pe, _, _, _)| ps < norm_end && pe > norm_start)
                            .any(|&(_, _, _, psurf, pk)| crosses_modality_or_case(sp.kind, &sp.surface, pk, psurf)));
                let is_standalone_single_cjk = chosen.spans.len() == 1
                    && running_prev_cjk.is_none()
                    && single_cjk_char(&sp.surface).is_some();
                let jump_tag = if is_standalone_single_cjk && !is_modality_or_case_override {
                    0
                } else if differs_from_top1 {
                    diff_span_count += 1;
                    1
                } else if differs_from_retype {
                    diff_span_count += 1;
                    2
                } else {
                    0
                };
                records.push((
                    span_idx,
                    span_to_slice_idx[span_idx],
                    CommitSpanRecord {
                        prev_char: running_prev_cjk,
                        raw_code: sp.raw_code.clone(),
                        surface: sp.surface.clone(),
                        beaten_top1_surface,
                        is_active_override,
                        is_modality_or_case_override,
                        is_standalone_single_cjk,
                        margin_jump_nats: None,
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

        let slice_undo = if self.config.enable_user_learning && !self.readonly_store {
            let gate = LearningWriteGate::new(
                &engine.store, effective_dict, &engine.lm, Some(&pack_overlay),
                effective_scheme, LearningPrivacyMode::ReadWrite, self.config.habit_half_life_ticks,
            );
            let n = chosen.spans.len();
            let full_override_sym_only = effective_is_override
                && !baseline_simplified_text.is_empty()
                && baseline_simplified_text != chosen_simplified_text
                && is_symmetry_only_diff(&baseline_simplified_text, &chosen_simplified_text);
            let full_pending_sym_only = matched_pending.is_some_and(|p| {
                !p.tail_text.is_empty()
                    && p.tail_text != chosen_simplified_text
                    && is_symmetry_only_diff(&p.tail_text, &chosen_simplified_text)
            });
            let mut planner = CommitLearningPlanner {
                gate, engine, effective_dict, effective_scheme, pack_overlay: &pack_overlay,
                pangu_spacing: self.config.pangu_spacing, chosen, chosen_is_fast,
                chosen_intervals: &chosen_intervals, top1_spans, top1_intervals: &top1_intervals,
                pending_intervals: &pending_intervals, span_to_slice_idx: &span_to_slice_idx,
                total_slices, initial_prev_cjk, baseline_simplified_text: &baseline_simplified_text,
                chosen_simplified_text: &chosen_simplified_text, effective_is_override,
                top1_score_gap, override_total_jump, regime_tag, matched_pending, pending_exact_raw,
                pending_canon_seq: pending_canon_seq.as_deref(), chosen_canon_seq: chosen_canon_seq.as_deref(),
                patches_for_this: &patches_for_this,
                amend_initial_base_spans: initial_base_spans.as_deref(),
                span_differs_from_top1: &span_differs_from_top1,
                full_override_sym_only, full_pending_sym_only,
                planned: Vec::new(), next_slot_order: 0,
                amended_span_mask: vec![false; n], promoted_draft_mask: vec![false; n],
                collateral_drift_mask: vec![false; n], entity_internal_skip_mask: vec![false; n],
                applied_amends: Vec::new(), recorded_positive_entities: Vec::new(),
                recorded_reject_pairs: Vec::new(), handled_drafts: Vec::new(),
                symmetry_vetoed_drafts: Vec::new(),
            };
            planner.plan_amends(pending_amends);
            planner.compute_collateral_drift_mask();
            planner.plan_active_draft_promotions();
            if !records.is_empty() {
                planner.plan_override_slices();
                planner.plan_retype_slices();
                planner.plan_per_span_overrides(&records);
                planner.plan_stage_new_draft();
            }
            planner.execute_batch(self.config.habit_half_life_ticks)
        } else {
            vec![CommitUndoOps::default(); total_slices]
        };

        let convert_trad = self.config.enable_post_filters && self.config.traditional_output;
        let history_len_before = self.committed_history.len();
        let mut committed_slices = Vec::with_capacity(chosen.spans.len());
        if chosen.spans.is_empty() {
            append_with_pangu(&mut self.committed_history, &chosen.text, self.config.pangu_spacing);
        } else {
            for sp in chosen.spans.iter().filter(|sp| !sp.surface.is_empty()) {
                let display = maybe_trad(&sp.surface, convert_trad);
                let pre_pangu_start = self.committed_history.len();
                if self.config.pangu_spacing {
                    if let (Some(l), Some(r)) = (self.committed_history.chars().last(), display.chars().next()) {
                        if needs_pangu_space(l, r) {
                            self.committed_history.push(' ');
                        }
                    }
                }
                let hist_byte_start = self.committed_history.len();
                self.committed_history.push_str(&display);
                committed_slices.push(CommittedSpanSlice {
                    pre_pangu_start, hist_byte_start, hist_byte_end: self.committed_history.len(),
                    raw_code: sp.raw_code.clone(), surface: sp.surface.clone(), kind: sp.kind,
                });
            }
        }
        let committed_chunk = self.committed_history[history_len_before..].to_string();
        if chosen.text.chars().any(|c| matches!(c, '“' | '”' | '‘' | '’')) {
            self.punct.sync_from_history(&self.committed_history);
        }
        self.last_commit = (!committed_slices.is_empty()).then(|| CommitUndoRecord {
            history_len_before,
            reverted_from_idx: committed_slices.len(),
            spans: committed_slices,
            slice_undo,
        });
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
        let Some(summary) = self.cached_trailing_cap else { return false };
        if summary.cap_len <= 1
            || summary.cap_len >= raw.chars().count()
            || !summary.all_tail_complete_zh
            || summary.zh_span_count == 0
        {
            return false;
        }
        let cap_lower: String = raw.chars().take(summary.cap_len).map(|c| c.to_ascii_lowercase()).collect();
        let (pack_overlay, _) = engine
            .packs
            .resolve_overlay(&self.config.enabled_packs, engine.dict_for_scheme(self.config.input_scheme));
        let Some(entry) = pack_overlay.lookup_en(&cap_lower).or_else(|| engine.lexicon.exact(&cap_lower)) else {
            return false;
        };
        if entry.is_tech || entry.surface != cap_lower {
            return true;
        }
        let min_zh = if !require_tech_for_single_zh { 1 } else if summary.cap_len >= 5 { 2 } else { 3 };
        summary.zh_span_count >= min_zh
    }

    fn take_or_rebase_pinned_patches(
        &mut self,
        consumed_keys: usize,
        is_partial: bool,
    ) -> (Vec<PinnedPatch>, Option<Vec<SpanDebug>>) {
        let all = std::mem::take(&mut self.pinned_patches);
        let initial_base = self.amend_initial_base_spans.take();
        self.amend_session = None;
        self.pending_refined_aux1 = None;
        self.pending_aux2_resolve = None;
        self.last_closed_by_aux2 = None;
        self.amend_warning = None;
        if !is_partial {
            return (all, initial_base);
        }
        let (mut for_this, mut kept) = (Vec::new(), Vec::new());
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
        let base_for_this = if let Some(base) = initial_base {
            let ivs = compute_span_key_intervals(&base);
            if let Some(split_idx) = ivs.iter().position(|iv| iv.end == consumed_keys).map(|i| i + 1) {
                if !kept.is_empty() && split_idx < base.len() {
                    self.amend_initial_base_spans = Some(base[split_idx..].to_vec());
                }
                Some(base[..split_idx].to_vec())
            } else {
                Some(base)
            }
        } else {
            None
        };
        self.pinned_patches = kept;
        (for_this, base_for_this)
    }

    fn detect_base_used_two_code(
        &self,
        decoded: &DecodeOutput,
        full_cache: Option<&IncrementalDecodeCache>,
    ) -> bool {
        if full_cache.unwrap_or(&self.decode_cache).used_two_code_pass() {
            return true;
        }
        decoded.candidates.first().is_some_and(|c| {
            let (mut zh_count, mut all_two) = (0usize, true);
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

    fn resolve_pending_aux2_for_preview(
        &mut self,
        engine: &Engine,
        cancel_token: Option<NeuralCancelToken<'_>>,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> Option<(Vec<PinnedPatch>, Option<Aux2CascadeMeta>)> {
        let mut p_aux2 = self.pending_aux2_resolve.clone()?;
        let model_hist = model_history_cow(&self.committed_history, &self.config);
        let scratch = match full_cache {
            Some(ext) => ext.neural_scratch_mut(),
            None => self.decode_cache.neural_scratch_mut(),
        };
        plan_b_stage2_rerank(
            &mut p_aux2.shortlist,
            &p_aux2.base_text,
            &model_hist,
            &engine.lm,
            scratch,
            cancel_token,
        )?;
        Some(resolve_aux2_patches(&p_aux2))
    }

    fn settle_pending_aux2_for_commit(
        &mut self,
        engine: &Engine,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> Option<Aux2CascadeMeta> {
        self.apply_pending_refined_patches_if_valid();
        if self.pending_aux2_resolve.is_none() {
            return None;
        }
        let Some((patches, meta)) = self.resolve_pending_aux2_for_preview(engine, None, full_cache) else {
            return None;
        };
        self.pinned_patches = patches;
        if self.pinned_patches.is_empty() {
            self.amend_initial_base_spans = None;
        }
        self.pending_aux2_resolve = None;
        self.refined_exact_cache = None;
        meta
    }

    fn apply_aux2_cascade_after_decode(&mut self, meta: Option<Aux2CascadeMeta>, decoded: &DecodeOutput) {
        if let (Some(m), Some(new_top1)) = (meta, decoded.candidates.first()) {
            let fallback_gap = (m.base_neural == decoded.telemetry.neural_escalated)
                .then(|| (m.base_score - new_top1.score).max(0.0));
            attach_cascade_merge(&mut self.pinned_patches, &m.target_range, &m.base_spans, &new_top1.spans, fallback_gap);
        }
    }

    fn resolve_pending_aux2_and_decode_for_commit(
        &mut self,
        engine: &Engine,
        segments: &[LatticeSegment],
        live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> DecodeOutput {
        let meta = self.settle_pending_aux2_for_commit(engine, full_cache.as_deref_mut());
        let decoded = self.decode_segments_for_commit(engine, segments, live_entities, full_cache);
        self.apply_aux2_cascade_after_decode(meta, &decoded);
        decoded
    }

    fn strip_fast_phrases_for_amend_baseline(
        &self,
        engine: &Engine,
        segments: &[LatticeSegment],
        normal_decoded: &DecodeOutput,
        live_entities: Option<&HashMap<String, f64>>,
    ) -> DecodeOutput {
        if !normal_decoded
            .candidates
            .iter()
            .any(|c| c.spans.iter().any(|sp| sp.kind == SpanKind::FastPhrase))
        {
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
            false,
            &constraints,
            None,
        )
    }

    fn build_focus_cands(
        &self,
        engine: &Engine,
        base_decode: &DecodeOutput,
        plan_a: &PlanAResult,
        span_index: usize,
        aux: &str,
        locked: bool,
    ) -> Vec<SpanCharCandidate> {
        let Some(top1) = base_decode.candidates.first() else { return Vec::new() };
        let dict = engine.dict_for_scheme(self.config.input_scheme);
        let scheme = dict.scheme();
        let (pack_overlay, _) = engine.packs.resolve_overlay(&self.config.enabled_packs, dict);
        let model_hist = model_history_cow(&self.committed_history, &self.config);
        build_focused_span_candidates(
            top1, span_index, aux, locked, plan_a, &self.config, scheme, dict,
            &engine.lm, &engine.store, &model_hist, &pack_overlay,
        )
    }

    fn is_amend_pin_hidden(
        &self,
        engine: &Engine,
        base_decode: &DecodeOutput,
        target_range: &Range<usize>,
        ch: char,
        aux_keys: &str,
        cascade_nb: Option<(usize, char)>,
    ) -> bool {
        if !engine.store.has_candidate_overrides() {
            return false;
        }
        let Some(base_top1) = base_decode.candidates.first() else { return false };
        let ivs = compute_span_key_intervals(&base_top1.spans);
        let Some(sp_idx) = ivs.iter().position(|iv| iv == target_range) else { return false };
        let full_code_owned = (!aux_keys.is_empty())
            .then(|| format!("{}{}", base_top1.spans[sp_idx].raw_code, aux_keys));
        let aux_ov = full_code_owned.as_deref().map(|fc| (sp_idx, fc));
        let mut edits = Vec::with_capacity(2);
        edits.push((sp_idx, ch));
        if let Some((nb_idx, nb_ch)) = cascade_nb {
            if nb_idx != sp_idx {
                edits.push((nb_idx, nb_ch));
            }
        }
        let scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        crate::amend::is_amend_replacement_hidden(
            &engine.store, scheme, &base_top1.spans, &edits, aux_ov, self.config.pangu_spacing,
        )
    }

    /// Unified Normal -> Amend entry for `Tab` (soft suspect), `Left` (last span locked),
    /// and `FocusAmendSpan { span_index }` (direct O(1) span lock).
    fn enter_amend_from_normal(
        &mut self,
        engine: &Engine,
        direct_span: Option<usize>,
        locked: bool,
        live_entities: Option<&HashMap<String, f64>>,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let label = match (direct_span, locked) {
            (Some(_), _) => "FocusAmendSpan",
            (None, true) => "Left",
            (None, false) => "Tab",
        };
        if self.atoms.is_empty() || !self.config.enable_smart_amend {
            return self.finish_recompute(
                engine, live_entities, None, false,
                format!("{label}: passthrough (idle or smart amend disabled)"), full_cache,
            );
        }
        let t0 = StepTimer::start();
        let aux2_meta = self.settle_pending_aux2_for_commit(engine, full_cache.as_deref_mut());
        let parsed = parse_atoms(&self.atoms);
        let normal_decoded = self.decode_segments(engine, &parsed.segments, live_entities, None, full_cache.as_deref_mut());
        self.apply_aux2_cascade_after_decode(aux2_meta, &normal_decoded);
        let eff_mode = resolve_effective_mode(&parsed, &normal_decoded);
        let scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        if eff_mode != InputMode::DualTrack {
            let elapsed_us = t0.elapsed_us();
            self.last_decode_us = elapsed_us;
            self.last_event_note = format!("{label}: ignored in current input mode");
            return self.build_paged_snapshot(
                parsed, normal_decoded, elapsed_us, None, false, false, scheme,
                engine.store.override_revision(),
            );
        }
        let amend_base = self.strip_fast_phrases_for_amend_baseline(engine, &parsed.segments, &normal_decoded, live_entities);
        let top_span_len = amend_base.candidates.first().map_or(0, |c| c.spans.len());
        let base_used_two_code = self.detect_base_used_two_code(&amend_base, full_cache.as_deref());
        let pinned_ranges = self.pinned_ranges();
        let plan_a = compute_plan_a_suspects(&amend_base.candidates, amend_base.active_key_count, &pinned_ranges, scheme);

        let focus_idx = if locked {
            if top_span_len == 0 {
                let elapsed_us = t0.elapsed_us();
                self.last_decode_us = elapsed_us;
                self.last_event_note = format!("{label}: ignored in current input mode");
                return self.build_paged_snapshot(
                    parsed, normal_decoded, elapsed_us, None, false, false, scheme,
                    engine.store.override_revision(),
                );
            }
            direct_span.map_or(top_span_len - 1, |idx| idx.min(top_span_len - 1))
        } else {
            let Some(&idx) = plan_a.ranked_suspects.first() else {
                let elapsed_us = t0.elapsed_us();
                self.last_decode_us = elapsed_us;
                self.amend_warning = Some("无可补码字位".to_string());
                self.last_event_note = "Tab: 无可补码字位".to_string();
                return self.build_paged_snapshot(
                    parsed, normal_decoded, elapsed_us, None, false, false, scheme,
                    engine.store.override_revision(),
                );
            };
            idx
        };

        let char_cands = self.build_focus_cands(engine, &amend_base, &plan_a, focus_idx, "", locked);
        self.page_index = 0;
        self.amend_session = Some(AmendSession {
            base_decode: amend_base,
            plan_a,
            base_used_two_code,
            phase: AmendPhaseData::Focus { span_index: focus_idx, locked, aux: String::new(), char_cands },
        });
        self.last_event_note = if locked {
            format!("{label}: locked focus on span {focus_idx}")
        } else {
            format!("Tab: opened amend slot (suspect span {focus_idx})")
        };
        self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine)
    }

    #[allow(clippy::too_many_arguments)]
    fn exit_amend_to_normal(
        &mut self,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
        note: &str,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        self.amend_session = None;
        self.pending_refined_aux1 = None;
        self.page_index = 0;
        self.finish_recompute(engine, live_entities, cancel_token, defer_neural_on_preedit, note, full_cache)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_amend_pin_patch(
        &mut self,
        engine: &Engine,
        base_decode: &DecodeOutput,
        target_raw_range: Range<usize>,
        preferred_char: char,
        aux_len: u8,
        aux_keys: &str,
        preserve_two_code_regime: bool,
        clear_aux2_undo: bool,
        cascade_nb: Option<(usize, char)>,
    ) -> Result<Option<Range<usize>>, &'static str> {
        let Some(base_top1) = base_decode.candidates.first() else {
            return Err("Amend: exited");
        };
        if self.is_amend_pin_hidden(engine, base_decode, &target_raw_range, preferred_char, aux_keys, cascade_nb) {
            self.amend_warning = Some("该候选已被隐藏".to_string());
            if clear_aux2_undo {
                self.pending_aux2_resolve = None;
                self.last_closed_by_aux2 = None;
            }
            return Err("Amend: hidden replacement blocked");
        }
        let (patches, added_range) = build_pinned_patches_with_addition(
            &self.pinned_patches, base_top1, &base_decode.candidates, base_decode.active_key_count,
            target_raw_range, preferred_char, aux_len, preserve_two_code_regime,
        );
        if self.amend_initial_base_spans.is_none() && self.pinned_patches.is_empty() && !patches.is_empty() {
            self.amend_initial_base_spans = Some(base_top1.spans.clone());
        } else if patches.is_empty() {
            self.amend_initial_base_spans = None;
        }
        self.pinned_patches = patches;
        self.pending_aux2_resolve = None;
        if clear_aux2_undo {
            self.last_closed_by_aux2 = None;
        }
        self.amend_session = None;
        self.pending_refined_aux1 = None;
        self.page_index = 0;
        Ok(added_range)
    }

    fn attach_amend_cascade_if_added(
        &mut self,
        added_range: Option<Range<usize>>,
        base_decode: &DecodeOutput,
        new_top1: Option<&CandidateView>,
        new_neural_escalated: bool,
    ) {
        if let (Some(ref tr), Some(base_top1), Some(new_top1)) =
            (added_range, base_decode.candidates.first(), new_top1)
        {
            let fallback_gap = (base_decode.telemetry.neural_escalated == new_neural_escalated)
                .then(|| (base_top1.score - new_top1.score).max(0.0));
            attach_cascade_merge(&mut self.pinned_patches, tr, &base_top1.spans, &new_top1.spans, fallback_gap);
        }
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
        let added = match self.apply_amend_pin_patch(
            engine, base_decode, target_raw_range, preferred_char, aux_len, aux_keys, preserve_two_code_regime, false, None,
        ) {
            Ok(a) => a,
            Err(err_note) => {
                let n = if self.amend_warning.is_some() { err_note } else { &note };
                return self.exit_amend_to_normal(engine, live_entities, cancel_token, defer_neural_on_preedit, n, full_cache);
            }
        };
        let snap = self.finish_recompute(engine, live_entities, cancel_token, defer_neural_on_preedit, note, full_cache);
        self.attach_amend_cascade_if_added(added, base_decode, snap.candidates.first(), self.last_step_telemetry.neural_escalated);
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
        let added = match self.apply_amend_pin_patch(
            engine, base_decode, target_raw_range, preferred_char, aux_len, aux_keys, preserve_two_code_regime, true, None,
        ) {
            Ok(a) => a,
            Err(err_note) => {
                let n = if self.amend_warning.is_some() { err_note } else { "Tab: returned to Normal" };
                return self.exit_amend_to_normal(engine, live_entities, cancel_token, defer_neural_on_preedit, n, full_cache);
            }
        };

        let parsed = parse_atoms(&self.atoms);
        let eff_cancel = if defer_neural_on_preedit && engine.has_neural() { Some(skip_neural_token()) } else { cancel_token };
        let new_decoded = self.decode_segments_with_mode(
            engine, &parsed.segments, live_entities, eff_cancel, false, full_cache.as_deref_mut(),
        );
        self.attach_amend_cascade_if_added(added, base_decode, new_decoded.candidates.first(), new_decoded.telemetry.neural_escalated);
        let scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        let pinned_ranges = self.pinned_ranges();
        let plan_a = compute_plan_a_suspects(&new_decoded.candidates, new_decoded.active_key_count, &pinned_ranges, scheme);
        let new_used_two = self.detect_base_used_two_code(&new_decoded, full_cache.as_deref());
        if let Some(&next_idx) = plan_a.ranked_suspects.first() {
            let char_cands = self.build_focus_cands(engine, &new_decoded, &plan_a, next_idx, "", false);
            self.amend_session = Some(AmendSession {
                base_decode: new_decoded,
                plan_a,
                base_used_two_code: new_used_two,
                phase: AmendPhaseData::Focus { span_index: next_idx, locked: false, aux: String::new(), char_cands },
            });
            self.last_event_note = format!("Tab: pinned '{preferred_char}' & opened next amend slot (span {next_idx})");
            return self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine);
        }
        let elapsed_us = t0.elapsed_us();
        self.last_decode_us = elapsed_us;
        self.amend_warning = Some("无可补码字位".to_string());
        self.last_event_note = format!("Tab: pinned '{preferred_char}'; no remaining editable spans");
        let should_defer = defer_neural_on_preedit && engine.has_neural();
        self.build_paged_snapshot(
            parsed, new_decoded, elapsed_us, None, should_defer, should_defer, scheme, engine.store.override_revision(),
        )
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
        let added = if let Some((tr, ch, aux_len, aux_keys, preserve_2c)) = optional_pin {
            match self.apply_amend_pin_patch(
                engine, base_decode, tr, ch, aux_len, &aux_keys, preserve_2c, true, expected_preview.and_then(|(_, nb)| nb),
            ) {
                Ok(a) => a,
                Err(_) => return self.exit_amend_to_normal(engine, live_entities, None, false, "Amend: hidden commit blocked", full_cache),
            }
        } else {
            self.amend_session = None;
            self.pending_refined_aux1 = None;
            self.pending_aux2_resolve = None;
            self.last_closed_by_aux2 = None;
            self.page_index = 0;
            None
        };

        let parsed = parse_atoms(&self.atoms);
        let constraints = self.active_constraints();
        let target_cache = full_cache.as_deref_mut().unwrap_or(&mut self.decode_cache);
        let mut decoded = run_lattice_decode_with_fp_opt(
            engine, &self.config, &self.committed_history, &parsed.segments,
            live_entities, None, false, false, &constraints, Some(target_cache),
        );
        self.reconcile_surviving_patches(&decoded);
        if let Some((want_text, _)) = expected_preview {
            let full_matches = |c: &CandidateView| {
                c.consumed_keys == decoded.active_key_count && join_span_surfaces(&c.spans, self.config.pangu_spacing) == want_text
            };
            if !decoded.candidates.first().is_some_and(full_matches) {
                if let Some(hit_idx) = decoded.candidates.iter().position(full_matches) {
                    let chosen = decoded.candidates.remove(hit_idx);
                    decoded.candidates.insert(0, chosen);
                }
            }
        }
        self.attach_amend_cascade_if_added(added, base_decode, decoded.candidates.first(), decoded.telemetry.neural_escalated);
        if let Some(pch) = punct_char {
            return self.commit_current_and_punct(engine, &decoded, &parsed, pch, live_entities, full_cache);
        }
        self.clear_preedit_buffers_with_cache(full_cache.as_deref_mut());
        if !decoded.candidates.is_empty() {
            let chunk = self.record_and_commit_candidate(engine, &decoded.candidates, 0, false);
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

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    fn pin_amend_abs_index(
        &mut self,
        sess: AmendSession,
        abs_idx: usize,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let pick_info: Option<(Range<usize>, char, u8, String, String)> = match sess.phase {
            AmendPhaseData::Focus { span_index, aux, char_cands, .. } => {
                char_cands.get(abs_idx).zip(sess.base_decode.candidates.first()).and_then(|(c, top1)| {
                    let tr = compute_span_key_intervals(&top1.spans).get(span_index)?.clone();
                    let note = format!("Amend: pinned '{}' at span {span_index}", c.ch);
                    Some((tr, c.ch, aux.len().min(2) as u8, aux, note))
                })
            }
            AmendPhaseData::CapsuleAux1 { aux1, search_out, .. } => search_out.shortlist.get(abs_idx).map(|p| {
                (p.raw_range.clone(), p.target_char, 1, aux1, format!("Amend CapsuleAux1: pinned '{}'", p.target_char))
            }),
            AmendPhaseData::CapsuleAux2Hold { aux1, aux2_char, aux1_out, aux2_out, .. } => {
                build_aux2_hold_entries(&aux1, aux2_char, &aux1_out, &aux2_out).get(abs_idx).map(|(p, al, _)| {
                    let aux = if *al >= 2 { format!("{aux1}{aux2_char}") } else { aux1 };
                    (p.raw_range.clone(), p.target_char, *al, aux, format!("Amend CapsuleAux2Hold: pinned '{}'", p.target_char))
                })
            }
        };
        if let Some((tr, ch, aux_len, aux_str, note)) = pick_info {
            return self.pin_and_return_normal(
                engine, &sess.base_decode, tr, ch, aux_len, &aux_str, sess.base_used_two_code,
                live_entities, cancel_token, defer_neural_on_preedit, note, full_cache,
            );
        }
        self.exit_amend_to_normal(engine, live_entities, cancel_token, false, "Amend: exited", full_cache)
    }

    #[allow(clippy::too_many_arguments)]
    fn keep_amend_phase(
        &mut self,
        mut sess: AmendSession,
        phase: AmendPhaseData,
        warning: Option<String>,
        note: impl Into<String>,
        neural_pending: bool,
        parsed: &ParsedBuffer,
        t0: &StepTimer,
        engine: &Engine,
    ) -> SessionSnapshot {
        if let Some(w) = warning {
            self.amend_warning = Some(w);
        }
        sess.phase = phase;
        self.amend_session = Some(sess);
        self.last_event_note = note.into();
        self.finalize_amend_snapshot(parsed, t0.elapsed_us(), None, neural_pending, engine)
    }

    #[allow(clippy::too_many_arguments)]
    fn page_amend_phase(
        &mut self,
        sess: AmendSession,
        phase: AmendPhaseData,
        total_items: usize,
        is_next: bool,
        note: &str,
        neural_pending: bool,
        parsed: &ParsedBuffer,
        t0: &StepTimer,
        engine: &Engine,
    ) -> SessionSnapshot {
        let total_pages = total_items.div_ceil(self.config.page_size.max(1)).max(1);
        self.page_index = if is_next { (self.page_index + 1).min(total_pages - 1) } else { self.page_index.saturating_sub(1) };
        self.keep_amend_phase(sess, phase, None, note, neural_pending, parsed, t0, engine)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_plan_b_search(
        &self,
        sess: &AmendSession,
        aux: &str,
        scheme: InputScheme,
        dict: &TigerDict,
        engine: &Engine,
        model_hist: &str,
        pack_overlay: &PackOverlay,
    ) -> PlanBSearchOutput {
        let pinned_ranges = self.pinned_ranges();
        sess.base_decode
            .candidates
            .first()
            .map(|top1| {
                plan_b_stage1_search(
                    top1, aux, &pinned_ranges, &sess.plan_a, &self.config, scheme,
                    dict, &engine.lm, &engine.store, model_hist, pack_overlay, sess.base_used_two_code,
                )
            })
            .unwrap_or_else(|| PlanBSearchOutput { total_active_matches: 0, shortlist: Vec::new(), base_text: String::new() })
    }

    fn rerank_plan_b_shortlist(
        &mut self,
        shortlist: &mut [PlanBCandidate],
        base_text: &str,
        model_hist: &str,
        engine: &Engine,
        cancel_token: Option<NeuralCancelToken<'_>>,
        full_cache: Option<&mut IncrementalDecodeCache>,
    ) {
        let scratch = full_cache.unwrap_or(&mut self.decode_cache).neural_scratch_mut();
        let _ = plan_b_stage2_rerank(shortlist, base_text, model_hist, &engine.lm, scratch, cancel_token);
    }

    #[allow(clippy::too_many_arguments)]
    fn transition_amend_focus(
        &mut self,
        sess: AmendSession,
        span_index: usize,
        locked: bool,
        aux: String,
        note: String,
        parsed: &ParsedBuffer,
        t0: &StepTimer,
        engine: &Engine,
    ) -> SessionSnapshot {
        let char_cands = self.build_focus_cands(engine, &sess.base_decode, &sess.plan_a, span_index, &aux, locked);
        self.page_index = 0;
        self.pending_refined_aux1 = None;
        self.keep_amend_phase(sess, AmendPhaseData::Focus { span_index, locked, aux, char_cands }, None, note, false, parsed, t0, engine)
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

        if let KeyAction::Char { ch } = norm_action {
            if ch.is_ascii_uppercase() || matches!(ch, '0' | '\'' | '`' | '/') {
                self.amend_warning = Some("补码态仅支持小写辅码、1-9 选字或 Space 上屏".to_string());
                self.last_event_note = format!("Amend: ignored '{ch}'");
                return self.finalize_amend_snapshot(&parsed, t0.elapsed_us(), None, false, engine);
            }
        }

        let mut sess = self.amend_session.take().expect("checked in_amend_mode");
        let top_spans_len = sess.base_decode.candidates.first().map_or(0, |c| c.spans.len());

        if let KeyAction::FocusAmendSpan { span_index } = norm_action {
            if top_spans_len == 0 {
                return self.exit_amend_to_normal(engine, live_entities, cancel_token, false, "FocusAmendSpan: exited", full_cache);
            }
            let idx = span_index.min(top_spans_len - 1);
            return self.transition_amend_focus(sess, idx, true, String::new(), format!("FocusAmendSpan: locked span {idx}"), &parsed, &t0, engine);
        }
        if matches!(norm_action, KeyAction::Escape) {
            return self.exit_amend_to_normal(engine, live_entities, cancel_token, false, "Escape: exited amend mode -> Normal", full_cache);
        }

        let phase = std::mem::replace(
            &mut sess.phase,
            AmendPhaseData::Focus { span_index: 0, locked: false, aux: String::new(), char_cands: Vec::new() },
        );
        match phase {
            AmendPhaseData::Focus { span_index, locked, aux, char_cands } => {
                let focus_top_pin = |s: &AmendSession| -> Option<(Range<usize>, char)> {
                    let ch = char_cands.first()?.ch;
                    let tr = compute_span_key_intervals(&s.base_decode.candidates.first()?.spans).get(span_index)?.clone();
                    Some((tr, ch))
                };
                match norm_action {
                    KeyAction::PageNext | KeyAction::PagePrev => {
                        let len = char_cands.len();
                        self.page_amend_phase(
                            sess, AmendPhaseData::Focus { span_index, locked, aux, char_cands },
                            len, matches!(norm_action, KeyAction::PageNext), "Amend Focus: paged candidates", false, &parsed, &t0, engine,
                        )
                    }
                    KeyAction::Tab => {
                        if locked && aux.len() == 1 {
                            if let Some((tr, ch)) = focus_top_pin(&sess) {
                                return self.pin_and_open_next_slot(
                                    engine, &sess.base_decode, tr, ch, 1, &aux, sess.base_used_two_code,
                                    live_entities, cancel_token, defer_neural_on_preedit, full_cache,
                                );
                            }
                        }
                        if sess.plan_a.ranked_suspects.is_empty() {
                            return self.keep_amend_phase(
                                sess, AmendPhaseData::Focus { span_index, locked, aux: String::new(), char_cands },
                                Some("无可补码字位".into()), "Tab (Amend): no editable CJK suspects", false, &parsed, &t0, engine,
                            );
                        }
                        let next_idx = match sess.plan_a.ranked_suspects.iter().position(|&i| i == span_index) {
                            Some(pos) => sess.plan_a.ranked_suspects[(pos + 1) % sess.plan_a.ranked_suspects.len()],
                            None => sess.plan_a.ranked_suspects[0],
                        };
                        self.transition_amend_focus(sess, next_idx, true, String::new(), format!("Tab: locked focus on suspect span {next_idx}"), &parsed, &t0, engine)
                    }
                    KeyAction::Left => {
                        let next_idx = span_index.saturating_sub(1);
                        self.transition_amend_focus(sess, next_idx, true, String::new(), format!("Left: locked focus on span {next_idx}"), &parsed, &t0, engine)
                    }
                    KeyAction::Right => {
                        if locked && aux.len() == 1 {
                            return match focus_top_pin(&sess) {
                                Some((tr, ch)) => self.pin_and_return_normal(
                                    engine, &sess.base_decode, tr, ch, 1, &aux, sess.base_used_two_code,
                                    live_entities, cancel_token, defer_neural_on_preedit,
                                    format!("Right (LockedFocus): pinned +{aux} '{ch}' -> Normal"), full_cache,
                                ),
                                None => self.exit_amend_to_normal(engine, live_entities, cancel_token, false, "Right (LockedFocus): exited -> Normal", full_cache),
                            };
                        }
                        if span_index + 1 >= top_spans_len {
                            return self.exit_amend_to_normal(engine, live_entities, cancel_token, false, "Right: exited amend -> Normal", full_cache);
                        }
                        let next_idx = span_index + 1;
                        self.transition_amend_focus(sess, next_idx, true, String::new(), format!("Right: locked focus on span {next_idx}"), &parsed, &t0, engine)
                    }
                    KeyAction::Backspace => {
                        if !locked {
                            return self.exit_amend_to_normal(engine, live_entities, cancel_token, false, "Amend SlotEmpty: closed slot", full_cache);
                        }
                        if !aux.is_empty() {
                            let mut next_aux = aux;
                            next_aux.pop();
                            return self.transition_amend_focus(sess, span_index, true, next_aux, "Backspace (LockedFocus): popped locked aux key".into(), &parsed, &t0, engine);
                        }
                        self.handle_locked_span_delete(sess, span_index, engine, live_entities, cancel_token, defer_neural_on_preedit, &t0, full_cache)
                    }
                    KeyAction::SelectCandidate { index } => {
                        let is_editable = !locked || sess.base_decode.candidates.first().and_then(|c| c.spans.get(span_index)).is_some_and(is_editable_cjk_span);
                        if !is_editable {
                            return self.keep_amend_phase(
                                sess, AmendPhaseData::Focus { span_index, locked, aux, char_cands },
                                Some("当前字位不支持选字".into()), "LockedFocus: ignored digit on non-CJK span", false, &parsed, &t0, engine,
                            );
                        }
                        if let (Some(chosen_ch), Some(top1)) = (
                            checked_page_slot(self.page_index, ps, index, char_cands.len()).and_then(|gi| char_cands.get(gi)),
                            sess.base_decode.candidates.first(),
                        ) {
                            if let Some(tr) = compute_span_key_intervals(&top1.spans).get(span_index).cloned() {
                                let ch = chosen_ch.ch;
                                return self.pin_and_return_normal(
                                    engine, &sess.base_decode, tr, ch, aux.len().min(2) as u8, &aux, sess.base_used_two_code,
                                    live_entities, cancel_token, defer_neural_on_preedit,
                                    format!("Amend Focus: pinned #{index} '{ch}' at span {span_index}"), full_cache,
                                );
                            }
                        }
                        self.keep_amend_phase(
                            sess, AmendPhaseData::Focus { span_index, locked, aux, char_cands },
                            Some("候选超界".into()), format!("Amend Focus: candidate #{index} out of range"), false, &parsed, &t0, engine,
                        )
                    }
                    KeyAction::Char { ch } if !locked && ch.is_ascii_lowercase() => {
                        let aux1 = ch.to_string();
                        let mut search_out = self.run_plan_b_search(&sess, &aux1, scheme, dict, engine, &model_hist, &pack_overlay);
                        let (mut refined, mut neural_pending) = (true, false);
                        if engine.has_neural() && search_out.shortlist.len() > 1 {
                            if defer_neural_on_preedit {
                                (refined, neural_pending) = (false, true);
                            } else {
                                self.rerank_plan_b_shortlist(&mut search_out.shortlist, &search_out.base_text, &model_hist, engine, cancel_token, full_cache.as_deref_mut());
                            }
                        }
                        let warn = search_out.shortlist.is_empty().then(|| format!("+{aux1} 无匹配"));
                        self.page_index = 0;
                        let note = format!("Amend CapsuleAux1: global search +{aux1}");
                        self.keep_amend_phase(sess, AmendPhaseData::CapsuleAux1 { aux1, search_out, refined }, warn, note, neural_pending, &parsed, &t0, engine)
                    }
                    KeyAction::Char { ch } if ch.is_ascii_lowercase() => {
                        let Some(sp) = sess.base_decode.candidates.first().and_then(|c| c.spans.get(span_index)) else {
                            return self.exit_amend_to_normal(engine, live_entities, cancel_token, false, "LockedFocus: exited", full_cache);
                        };
                        if !is_editable_cjk_span(sp) || sp.raw_code.len() >= 4 {
                            let w = if !is_editable_cjk_span(sp) { "当前字位不支持补码" } else { "已满 4 码" };
                            return self.keep_amend_phase(
                                sess, AmendPhaseData::Focus { span_index, locked, aux, char_cands },
                                Some(w.into()), "LockedFocus: rejected aux key", false, &parsed, &t0, engine,
                            );
                        }
                        let (max_aux, new_aux) = (4 - sp.raw_code.len(), format!("{aux}{ch}"));
                        let new_cands = self.build_focus_cands(engine, &sess.base_decode, &sess.plan_a, span_index, &new_aux, true);
                        if new_cands.is_empty() {
                            return self.keep_amend_phase(
                                sess, AmendPhaseData::Focus { span_index, locked, aux, char_cands },
                                Some(format!("+{new_aux} 无匹配")), format!("LockedFocus: rejected +{new_aux} (0 matches)"), false, &parsed, &t0, engine,
                            );
                        }
                        if new_aux.len() >= max_aux {
                            let tr = compute_span_key_intervals(&sess.base_decode.candidates[0].spans)[span_index].clone();
                            let picked = new_cands[0].ch;
                            self.last_closed_by_aux2 = Some(ClosedAux2Undo::Locked {
                                prev_pinned_patches: self.pinned_patches.clone(),
                                focus_span_index: span_index,
                                prev_locked_aux: aux,
                                prev_plan_a: sess.plan_a,
                                prev_base_decode: sess.base_decode.clone(),
                                prev_base_used_two_code: sess.base_used_two_code,
                            });
                            return self.pin_and_return_normal(
                                engine, &sess.base_decode, tr, picked, new_aux.len().min(2) as u8, &new_aux, sess.base_used_two_code,
                                live_entities, cancel_token, defer_neural_on_preedit,
                                format!("LockedFocus (+{new_aux}): auto-pinned '{picked}' -> Normal"), full_cache,
                            );
                        }
                        self.page_index = 0;
                        let note = format!("LockedFocus: filtered span {span_index} with +{new_aux}");
                        self.keep_amend_phase(sess, AmendPhaseData::Focus { span_index, locked: true, aux: new_aux, char_cands: new_cands }, None, note, false, &parsed, &t0, engine)
                    }
                    KeyAction::Space | KeyAction::Char { .. } => {
                        let punct = match norm_action { KeyAction::Char { ch } => Some(ch), _ => None };
                        let pin = (locked && !aux.is_empty())
                            .then(|| focus_top_pin(&sess).map(|(tr, ch)| (tr, ch, aux.len().min(2) as u8, aux.clone(), sess.base_used_two_code)))
                            .flatten();
                        self.commit_from_amend_with_optional_pin(engine, &sess.base_decode, pin, None, punct, live_entities, full_cache)
                    }
                    KeyAction::Escape | KeyAction::Enter | KeyAction::FocusAmendSpan { .. } => unreachable!(),
                }
            }

            AmendPhaseData::CapsuleAux1 { aux1, mut search_out, mut refined } => {
                let aux1_top_span = search_out.shortlist.first().map(|c| c.span_index);
                let pending_now = !refined && engine.has_neural() && search_out.shortlist.len() > 1;
                match norm_action {
                    KeyAction::Backspace => {
                        let focus_idx = sess.plan_a.ranked_suspects.first().copied().unwrap_or(0);
                        self.transition_amend_focus(sess, focus_idx, false, String::new(), "Backspace: popped aux1 -> SlotEmpty".into(), &parsed, &t0, engine)
                    }
                    KeyAction::PageNext | KeyAction::PagePrev => {
                        let len = if search_out.shortlist.is_empty() { sess.base_decode.candidates.len() } else { search_out.shortlist.len() };
                        self.page_amend_phase(
                            sess, AmendPhaseData::CapsuleAux1 { aux1, search_out, refined },
                            len, matches!(norm_action, KeyAction::PageNext), "Amend CapsuleAux1: paged candidates", pending_now, &parsed, &t0, engine,
                        )
                    }
                    KeyAction::Tab => {
                        if let Some(top_pick) = search_out.shortlist.first().cloned() {
                            return self.pin_and_open_next_slot(
                                engine, &sess.base_decode, top_pick.raw_range, top_pick.target_char, 1, &aux1,
                                sess.base_used_two_code, live_entities, cancel_token, defer_neural_on_preedit, full_cache,
                            );
                        }
                        let next_idx = sess.plan_a.ranked_suspects.first().copied().unwrap_or_else(|| top_spans_len.saturating_sub(1));
                        self.transition_amend_focus(sess, next_idx, true, String::new(), format!("Tab (0-match aux1): dropped aux1 -> LockedFocus span {next_idx}"), &parsed, &t0, engine)
                    }
                    KeyAction::Right => match search_out.shortlist.first().cloned() {
                        Some(p) => {
                            let ch = p.target_char;
                            self.pin_and_return_normal(
                                engine, &sess.base_decode, p.raw_range, ch, 1, &aux1, sess.base_used_two_code,
                                live_entities, cancel_token, defer_neural_on_preedit,
                                format!("Right: pinned +{aux1} '{ch}' & exited capsule"), full_cache,
                            )
                        }
                        None => self.exit_amend_to_normal(engine, live_entities, cancel_token, false, "Right (0-match aux1): exited capsule -> Normal", full_cache),
                    },
                    KeyAction::Left => {
                        let next_idx = aux1_top_span.unwrap_or_else(|| top_spans_len.saturating_sub(1)).saturating_sub(1);
                        self.transition_amend_focus(sess, next_idx, true, String::new(), format!("Left: dropped aux1 -> LockedFocus span {next_idx}"), &parsed, &t0, engine)
                    }
                    KeyAction::SelectCandidate { index } => {
                        if search_out.shortlist.is_empty() {
                            let w = format!("+{aux1} 无匹配");
                            return self.keep_amend_phase(
                                sess, AmendPhaseData::CapsuleAux1 { aux1, search_out, refined },
                                Some(w), "Amend CapsuleAux1: ignored digit on 0-match", false, &parsed, &t0, engine,
                            );
                        }
                        if let Some(pick) = checked_page_slot(self.page_index, ps, index, search_out.shortlist.len())
                            .and_then(|gi| search_out.shortlist.get(gi))
                            .cloned()
                        {
                            let ch = pick.target_char;
                            return self.pin_and_return_normal(
                                engine, &sess.base_decode, pick.raw_range, ch, 1, &aux1, sess.base_used_two_code,
                                live_entities, cancel_token, defer_neural_on_preedit,
                                format!("Amend CapsuleAux1: pinned #{index} '{ch}'"), full_cache,
                            );
                        }
                        self.keep_amend_phase(
                            sess, AmendPhaseData::CapsuleAux1 { aux1, search_out, refined },
                            Some("候选超界".into()), format!("Amend CapsuleAux1: candidate #{index} out of range"), pending_now, &parsed, &t0, engine,
                        )
                    }
                    KeyAction::Char { ch } if ch.is_ascii_lowercase() => {
                        let aux2 = format!("{aux1}{ch}");
                        let mut aux2_out = self.run_plan_b_search(&sess, &aux2, scheme, dict, engine, &model_hist, &pack_overlay);
                        if aux2_out.total_active_matches == 0 || aux2_out.shortlist.is_empty() {
                            let w = format!("+{aux1}! 无二码");
                            return self.keep_amend_phase(
                                sess, AmendPhaseData::CapsuleAux1 { aux1, search_out, refined },
                                Some(w), format!("Amend Layer-1 guard: rejected +{aux2} (0 active matches)"), pending_now, &parsed, &t0, engine,
                            );
                        }
                        let is_multi_collision = aux2_out.shortlist.len() >= 2 && engine.has_neural();
                        if is_multi_collision && !defer_neural_on_preedit {
                            self.rerank_plan_b_shortlist(&mut aux2_out.shortlist, &aux2_out.base_text, &model_hist, engine, cancel_token, full_cache.as_deref_mut());
                        }
                        if should_trigger_mohu_layer2_hold(scheme, aux1_top_span, &aux2_out.shortlist[0]) {
                            self.page_index = 0;
                            self.pending_refined_aux1 = None;
                            let w = format!("+{aux1} · {ch}? 低置信跨位，默认保 1 码");
                            return self.keep_amend_phase(
                                sess,
                                AmendPhaseData::CapsuleAux2Hold {
                                    aux1, aux2_char: ch, aux1_out: search_out,
                                    aux1_refined: refined && !client_saw_stage1_only, aux2_out,
                                },
                                Some(w), format!("Amend Layer-2 guard (MohuZrm): holding +{aux2} for confirmation"),
                                false, &parsed, &t0, engine,
                            );
                        }
                        let prev_pinned = self.pinned_patches.clone();
                        let aux1_safe_pick = search_out.shortlist.first().map(|c| (c.raw_range.clone(), c.target_char));
                        self.last_closed_by_aux2 = Some(ClosedAux2Undo::Global {
                            prev_pinned_patches: prev_pinned.clone(),
                            prev_aux1: aux1,
                            prev_aux1_output: search_out,
                            prev_aux1_refined: refined && !client_saw_stage1_only,
                            prev_plan_a: sess.plan_a,
                            prev_base_decode: sess.base_decode.clone(),
                            prev_base_used_two_code: sess.base_used_two_code,
                        });
                        let winner = aux2_out.shortlist[0].clone();
                        let ch_out = winner.target_char;
                        let snap = self.pin_and_return_normal(
                            engine, &sess.base_decode, winner.raw_range.clone(), ch_out, 2, &aux2, sess.base_used_two_code,
                            live_entities, cancel_token, defer_neural_on_preedit,
                            format!("Amend aux2 (+{aux2}): auto-pinned '{ch_out}' -> Normal"), full_cache,
                        );
                        if is_multi_collision && defer_neural_on_preedit {
                            self.pending_aux2_resolve = Some(PendingAux2Resolve {
                                optimistic_range: winner.raw_range, scheme, aux1_top_span_index: aux1_top_span,
                                aux1_safe_pick, base_text: aux2_out.base_text, base_decode: sess.base_decode,
                                preserve_two_code_regime: sess.base_used_two_code, shortlist: aux2_out.shortlist,
                                aux_keys: aux2, prev_pinned_patches: prev_pinned,
                            });
                        }
                        snap
                    }
                    KeyAction::Space | KeyAction::Char { .. } => {
                        let punct = match norm_action { KeyAction::Char { ch } => Some(ch), _ => None };
                        if let Some((_, key, refined_list)) = self.pending_refined_aux1.take() {
                            if key == aux1 {
                                search_out.shortlist = refined_list;
                                refined = true;
                            }
                        }
                        if !refined && engine.has_neural() && search_out.shortlist.len() > 1 {
                            self.rerank_plan_b_shortlist(&mut search_out.shortlist, &search_out.base_text, &model_hist, engine, None, full_cache.as_deref_mut());
                        }
                        let top = search_out.shortlist.first();
                        let pin = top.map(|c| (c.raw_range.clone(), c.target_char, 1u8, aux1.clone(), sess.base_used_two_code));
                        let expected_preview = top.map(|c| (c.text.as_str(), c.cascade_neighbor));
                        self.commit_from_amend_with_optional_pin(engine, &sess.base_decode, pin, expected_preview, punct, live_entities, full_cache)
                    }
                    KeyAction::Escape | KeyAction::Enter | KeyAction::FocusAmendSpan { .. } => unreachable!(),
                }
            }

            AmendPhaseData::CapsuleAux2Hold { aux1, aux2_char, aux1_out, aux1_refined, aux2_out } => {
                let hold_list = build_aux2_hold_entries(&aux1, aux2_char, &aux1_out, &aux2_out);
                let aux_for = |al: u8| if al >= 2 { format!("{aux1}{aux2_char}") } else { aux1.clone() };
                match norm_action {
                    KeyAction::Backspace | KeyAction::Left => {
                        let pending = !aux1_refined && engine.has_neural() && aux1_out.shortlist.len() > 1;
                        self.page_index = 0;
                        let note = format!("Dropped suspicious aux2 '{aux2_char}' -> CapsuleAux1 +{aux1}");
                        self.keep_amend_phase(sess, AmendPhaseData::CapsuleAux1 { aux1, search_out: aux1_out, refined: aux1_refined }, None, note, pending, &parsed, &t0, engine)
                    }
                    KeyAction::PageNext | KeyAction::PagePrev => {
                        self.page_amend_phase(
                            sess, AmendPhaseData::CapsuleAux2Hold { aux1, aux2_char, aux1_out, aux1_refined, aux2_out },
                            hold_list.len(), matches!(norm_action, KeyAction::PageNext), "Amend CapsuleAux2Hold: paged candidates", false, &parsed, &t0, engine,
                        )
                    }
                    KeyAction::Tab => match hold_list.first().cloned() {
                        Some((p, al, _)) => self.pin_and_open_next_slot(
                            engine, &sess.base_decode, p.raw_range, p.target_char, al, &aux_for(al),
                            sess.base_used_two_code, live_entities, cancel_token, defer_neural_on_preedit, full_cache,
                        ),
                        None => self.exit_amend_to_normal(engine, live_entities, cancel_token, false, "Tab: exited hold", full_cache),
                    },
                    KeyAction::Right => match hold_list.first().cloned() {
                        Some((p, al, _)) => {
                            let ch = p.target_char;
                            self.pin_and_return_normal(
                                engine, &sess.base_decode, p.raw_range, ch, al, &aux_for(al),
                                sess.base_used_two_code, live_entities, cancel_token, defer_neural_on_preedit,
                                format!("Right: accepted safe #1 '{ch}' & exited capsule"), full_cache,
                            )
                        }
                        None => self.exit_amend_to_normal(engine, live_entities, cancel_token, false, "Right: exited hold", full_cache),
                    },
                    KeyAction::SelectCandidate { index } => {
                        if let Some((p, al, _)) = checked_page_slot(self.page_index, ps, index, hold_list.len())
                            .and_then(|gi| hold_list.get(gi))
                            .cloned()
                        {
                            let ch = p.target_char;
                            return self.pin_and_return_normal(
                                engine, &sess.base_decode, p.raw_range, ch, al, &aux_for(al),
                                sess.base_used_two_code, live_entities, cancel_token, defer_neural_on_preedit,
                                format!("Amend CapsuleAux2Hold: pinned #{index} '{ch}'"), full_cache,
                            );
                        }
                        self.keep_amend_phase(
                            sess, AmendPhaseData::CapsuleAux2Hold { aux1, aux2_char, aux1_out, aux1_refined, aux2_out },
                            Some("候选超界".into()), format!("Amend CapsuleAux2Hold: candidate #{index} out of range"), false, &parsed, &t0, engine,
                        )
                    }
                    KeyAction::Char { ch } if ch.is_ascii_lowercase() => self.keep_amend_phase(
                        sess, AmendPhaseData::CapsuleAux2Hold { aux1, aux2_char, aux1_out, aux1_refined, aux2_out },
                        Some("最多补 2 码，请按 1/2 确认或 Backspace 退回".into()),
                        format!("Amend CapsuleAux2Hold: rejected 3rd aux '{ch}'"), false, &parsed, &t0, engine,
                    ),
                    KeyAction::Space | KeyAction::Char { .. } => {
                        let punct = match norm_action { KeyAction::Char { ch } => Some(ch), _ => None };
                        let first = hold_list.first();
                        let pin = first.map(|(c, al, _)| (c.raw_range.clone(), c.target_char, *al, aux_for(*al), sess.base_used_two_code));
                        let expected_preview = first.map(|(c, _, _)| (c.text.as_str(), c.cascade_neighbor));
                        self.commit_from_amend_with_optional_pin(engine, &sess.base_decode, pin, expected_preview, punct, live_entities, full_cache)
                    }
                    KeyAction::Escape | KeyAction::Enter | KeyAction::FocusAmendSpan { .. } => unreachable!(),
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_locked_span_delete(
        &mut self,
        sess: AmendSession,
        focus_span_index: usize,
        engine: &Engine,
        live_entities: Option<&HashMap<String, f64>>,
        cancel_token: Option<NeuralCancelToken<'_>>,
        defer_neural_on_preedit: bool,
        t0: &StepTimer,
        mut full_cache: Option<&mut IncrementalDecodeCache>,
    ) -> SessionSnapshot {
        let del_range = sess
            .base_decode
            .candidates
            .first()
            .and_then(|top1| compute_span_key_intervals(&top1.spans).get(focus_span_index).cloned());
        let Some(del_range) = del_range.filter(|r| !r.is_empty()) else {
            return self.exit_amend_to_normal(
                engine, live_entities, cancel_token, false, "Backspace (LockedFocus): nothing to delete", full_cache,
            );
        };
        let del_len = del_range.end - del_range.start;
        delete_atom_key_interval(&mut self.atoms, del_range.start, del_range.end);
        self.pending_aux2_resolve = None;
        self.last_closed_by_aux2 = None;
        self.trim_caches_idle(full_cache.as_deref_mut());

        if self.atoms.is_empty() {
            self.clear_amend_state_and_patches();
            self.clear_pending_amends_and_bump_comp();
            self.page_index = 0;
            return self.finish_recompute(
                engine, live_entities, cancel_token, false, "Backspace (LockedFocus): deleted last span -> Idle", full_cache,
            );
        }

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
                    cm.merged_raw_range = (cm.merged_raw_range.start - del_len)..(cm.merged_raw_range.end - del_len);
                }
            }
            if p.raw_key_range.end <= new_total_keys
                && seg_bounds.iter().any(|sb| p.raw_key_range.start >= sb.start && p.raw_key_range.end <= sb.end)
            {
                shifted_patches.push(p);
            }
        }
        self.pinned_patches = shifted_patches;
        if self.pinned_patches.is_empty() {
            self.amend_initial_base_spans = None;
        } else if let Some(base) = self.amend_initial_base_spans.take() {
            let b_ivs = compute_span_key_intervals(&base);
            let lo = b_ivs.iter().position(|iv| iv.start == del_range.start);
            let hi = b_ivs.iter().position(|iv| iv.end == del_range.end).map(|i| i + 1);
            if let (Some(lo), Some(hi)) = (lo, hi) {
                if lo < hi {
                    let mut rebuilt = Vec::with_capacity(base.len() - (hi - lo));
                    rebuilt.extend_from_slice(&base[..lo]);
                    rebuilt.extend_from_slice(&base[hi..]);
                    self.amend_initial_base_spans = Some(rebuilt);
                }
            }
        }

        let eff_cancel = if defer_neural_on_preedit && engine.has_neural() {
            Some(skip_neural_token())
        } else {
            cancel_token
        };
        let decode_locked_no_fp = |s: &mut Self, fc: &mut Option<&mut IncrementalDecodeCache>| -> DecodeOutput {
            let constraints = s.active_constraints();
            let target_cache: &mut IncrementalDecodeCache = match fc.as_deref_mut() {
                Some(ext) => ext,
                None => &mut s.decode_cache,
            };
            let out = run_lattice_decode_with_fp_opt(
                engine, &s.config, &s.committed_history, &new_parsed.segments, live_entities,
                eff_cancel, false, false, &constraints, Some(target_cache),
            );
            s.reconcile_surviving_patches(&out);
            out
        };
        let mut new_decoded = decode_locked_no_fp(self, &mut full_cache);
        if !self.pinned_patches.is_empty() {
            let new_ivs = new_decoded
                .candidates
                .first()
                .map(|c| compute_span_key_intervals(&c.spans))
                .unwrap_or_default();
            let before_len = self.pinned_patches.len();
            self.pinned_patches.retain(|p| new_ivs.iter().any(|iv| iv == &p.raw_key_range));
            if self.pinned_patches.is_empty() {
                self.amend_initial_base_spans = None;
            }
            if self.pinned_patches.len() != before_len {
                new_decoded = decode_locked_no_fp(self, &mut full_cache);
            }
        }

        let scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        let new_mode = resolve_effective_mode(&new_parsed, &new_decoded);
        let new_span_len = new_decoded.candidates.first().map_or(0, |c| c.spans.len());
        if new_mode != InputMode::DualTrack || new_span_len == 0 {
            self.amend_session = None;
            self.page_index = 0;
            let elapsed_us = t0.elapsed_us();
            self.last_decode_us = elapsed_us;
            self.last_event_note = "Backspace (LockedFocus): deleted span -> Normal".to_string();
            let should_defer =
                defer_neural_on_preedit && engine.has_neural() && is_composing_mode(new_parsed.structural_mode);
            let policy = should_defer;
            return self.build_paged_snapshot(
                new_parsed, new_decoded, elapsed_us, None, policy, should_defer, scheme,
                engine.store.override_revision(),
            );
        }

        let new_focus = focus_span_index.saturating_sub(1).min(new_span_len - 1);
        let new_used_two = self.detect_base_used_two_code(&new_decoded, full_cache.as_deref());
        let new_pinned_ranges = self.pinned_ranges();
        let new_plan_a = compute_plan_a_suspects(&new_decoded.candidates, new_decoded.active_key_count, &new_pinned_ranges, scheme);
        let new_cands = self.build_focus_cands(engine, &new_decoded, &new_plan_a, new_focus, "", true);
        self.page_index = 0;
        self.amend_session = Some(AmendSession {
            base_decode: new_decoded,
            plan_a: new_plan_a,
            base_used_two_code: new_used_two,
            phase: AmendPhaseData::Focus {
                span_index: new_focus,
                locked: true,
                aux: String::new(),
                char_cands: new_cands,
            },
        });
        self.last_event_note = format!("Backspace (LockedFocus): deleted span {focus_span_index}, focus -> {new_focus}");
        self.finalize_amend_snapshot(&new_parsed, t0.elapsed_us(), None, false, engine)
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
        self.displayed_candidates.clear();
        self.displayed_context_stale = false;
        self.pending_refined = None;
        snap
    }

    fn build_amend_candidates_and_ui(
        &self,
        sess: &AmendSession,
        engine: &Engine,
        override_aux1_shortlist: Option<&[PlanBCandidate]>,
        override_refined: Option<bool>,
    ) -> (Vec<PreeditSegment>, Vec<CandidateView>, AmendUiState) {
        let eff_scheme = engine.dict_for_scheme(self.config.input_scheme).scheme();
        let convert_trad = self.config.enable_post_filters && self.config.traditional_output;
        let pinned_ranges = self.pinned_ranges();

        let mut segs = sess.base_decode.preedit_segments.clone();
        let top1_ivs = sess.base_decode.candidates.first().map(|c| compute_span_key_intervals(&c.spans)).unwrap_or_default();
        let suspect_mask = self.compute_normal_suspect_mask(
            InputMode::DualTrack, &sess.base_decode.candidates, sess.base_decode.active_key_count, eff_scheme,
        );
        decorate_preedit_segments(&mut segs, &suspect_mask, &top1_ivs, &pinned_ranges);

        let conv_char = |ch: char| maybe_trad(&ch.to_string(), convert_trad);
        let apply_preview = |segs: &mut [PreeditSegment], pick: &PlanBCandidate| {
            for seg in segs {
                if seg.span_index == Some(pick.span_index) {
                    seg.focus_kind = PreeditFocusKind::AmendPreview;
                    seg.surface = conv_char(pick.target_char);
                } else if let Some((nb, nb_ch)) = pick.cascade_neighbor.filter(|&(nb, _)| seg.span_index == Some(nb)) {
                    let _ = nb;
                    seg.focus_kind = PreeditFocusKind::AmendPreview;
                    seg.surface = conv_char(nb_ch);
                }
            }
        };
        let build_plan_b_views = |items: Vec<(&PlanBCandidate, f64, String)>| -> Vec<CandidateView> {
            let Some(base_top1) = sess.base_decode.candidates.first() else { return Vec::new() };
            let mut v: Vec<CandidateView> = items
                .into_iter()
                .map(|(c, score, comment)| {
                    let mut spans = base_top1.spans.clone();
                    if let Some(sp) = spans.get_mut(c.span_index) { sp.surface = c.target_char.to_string(); }
                    if let Some((nb_idx, nb_ch)) = c.cascade_neighbor {
                        if let Some(sp) = spans.get_mut(nb_idx) { sp.surface = nb_ch.to_string(); }
                    }
                    CandidateView {
                        text: maybe_trad(&c.text, convert_trad),
                        score,
                        confidence: 0.0,
                        comment: Some(comment),
                        spans,
                        consumed_keys: sess.base_decode.active_key_count,
                        diff_ranges: Vec::new(),
                        amend_span_index: Some(c.span_index),
                        is_regime_fallback: false,
                        genuine_score: None,
                        is_synthetic_draft: false,
                    }
                })
                .collect();
            recompute_softmax_confidences(&mut v);
            populate_candidate_diff_ranges(&mut v, sess.base_decode.active_key_count);
            v
        };
        let mk_ui = |phase, aux_keys, focus_span_index, warning| AmendUiState {
            phase, aux_keys, focus_span_index, pinned_count: self.pinned_patches.len(),
            warning, digit_pins_only: true, can_amend: true,
        };

        match &sess.phase {
            AmendPhaseData::Focus { span_index, locked, aux, char_cands } => {
                let (phase, fk) = if *locked {
                    (AmendPhase::LockedFocus, PreeditFocusKind::LockedSolid)
                } else {
                    (AmendPhase::SlotEmpty, PreeditFocusKind::SoftSuspect)
                };
                for seg in segs.iter_mut().filter(|s| s.span_index == Some(*span_index)) {
                    seg.focus_kind = fk;
                    if !aux.is_empty() {
                        if let Some(top_ch) = char_cands.first() {
                            seg.surface = conv_char(top_ch.ch);
                        }
                    }
                }
                let focus_sp = sess.base_decode.candidates.first().and_then(|c| c.spans.get(*span_index));
                let span_key_len = focus_sp.map_or(0, |s| s.raw_code.chars().count());
                let mut cands: Vec<CandidateView> = char_cands
                    .iter()
                    .map(|cc| {
                        let simp = cc.ch.to_string();
                        let spans = focus_sp.map(|sp| { let mut s = sp.clone(); s.surface = simp.clone(); vec![s] }).unwrap_or_default();
                        CandidateView {
                            text: maybe_trad(&simp, convert_trad),
                            score: cc.score,
                            confidence: 0.0,
                            comment: cc.comment.clone(),
                            spans,
                            consumed_keys: span_key_len,
                            diff_ranges: Vec::new(),
                            amend_span_index: Some(*span_index),
                            is_regime_fallback: false,
                            genuine_score: None,
                            is_synthetic_draft: false,
                        }
                    })
                    .collect();
                recompute_softmax_confidences(&mut cands);
                (segs, cands, mk_ui(phase, aux.clone(), Some(*span_index), self.amend_warning.clone()))
            }
            AmendPhaseData::CapsuleAux1 { aux1, search_out, refined } => {
                let shortlist = override_aux1_shortlist.unwrap_or(&search_out.shortlist);
                let eff_refined = override_refined.unwrap_or(*refined);
                if let Some(top_pick) = shortlist.first() {
                    apply_preview(&mut segs, top_pick);
                }
                let cands = if shortlist.is_empty() {
                    sess.base_decode.candidates.clone()
                } else {
                    build_plan_b_views(shortlist.iter().map(|c| {
                        let sc = if eff_refined { c.final_score } else { c.prefilter_score };
                        let tag = if c.is_cascade { format!("+{aux1}·级联") } else { format!("+{aux1}·钉死") };
                        (c, sc, tag)
                    }).collect())
                };
                (segs, cands, mk_ui(AmendPhase::CapsuleAux1, aux1.clone(), shortlist.first().map(|c| c.span_index), self.amend_warning.clone()))
            }
            AmendPhaseData::CapsuleAux2Hold { aux1, aux2_char, aux1_out, aux2_out, .. } => {
                let hold_list = build_aux2_hold_entries(aux1, *aux2_char, aux1_out, aux2_out);
                if let Some((safe_pick, _, _)) = hold_list.first() {
                    apply_preview(&mut segs, safe_pick);
                }
                let cands = build_plan_b_views(hold_list.iter().map(|(c, _, tag)| (c, c.final_score, tag.clone())).collect());
                let warn = self.amend_warning.clone().or_else(|| Some(format!("+{aux1} · {aux2_char}? 低置信跨位，默认保 1 码")));
                (segs, cands, mk_ui(AmendPhase::CapsuleAux2Hold, format!("{aux1}{aux2_char}"), hold_list.first().map(|(c, _, _)| c.span_index), warn))
            }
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
        self.build_amend_mode_snapshot_with_override(parsed, decode_us, committed, neural_pending, engine, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_amend_mode_snapshot_with_override(
        &self,
        parsed: &ParsedBuffer,
        decode_us: u64,
        committed: Option<String>,
        neural_pending: bool,
        engine: &Engine,
        override_aux1_shortlist: Option<&[PlanBCandidate]>,
        override_refined: Option<bool>,
    ) -> (SessionSnapshot, usize) {
        let sess = self.amend_session.as_ref().expect("checked in_amend_mode");
        let (preedit_segments, mut all_cands, amend_ui) =
            self.build_amend_candidates_and_ui(sess, engine, override_aux1_shortlist, override_refined);
        let (page_index, total_pages, page_candidates) = take_page(&mut all_cands, self.config.page_size, self.page_index);
        let snap = self.assemble_snapshot(
            parsed.raw_display.clone(), sess.base_decode.active_key_count, InputMode::DualTrack,
            preedit_segments, page_candidates, decode_us, committed, page_index, total_pages,
            neural_pending, Some(amend_ui),
        );
        (snap, page_index)
    }
}

// ─── Structured Commit Learning Planner ──────────────────────────────────────

#[derive(Clone, Copy)]
enum InternalMaskPolicy {
    EntityInternal,
    AllChosenSpans,
}

struct PlannedBatchItem {
    bucket_idx: usize,
    is_scoped: u8,
    slot_order: usize,
    orig_idx: usize,
    action: LearningBatchAction,
}

struct CommitLearningPlanner<'a> {
    gate: LearningWriteGate<'a>,
    engine: &'a Engine,
    effective_dict: &'a TigerDict,
    effective_scheme: InputScheme,
    pack_overlay: &'a PackOverlay,
    pangu_spacing: bool,
    chosen: &'a CandidateView,
    chosen_is_fast: bool,
    chosen_intervals: &'a [(usize, usize, usize, usize, &'a SpanDebug)],
    top1_spans: &'a [SpanDebug],
    top1_intervals: &'a [(usize, usize, &'a SpanDebug)],
    pending_intervals: &'a [(usize, usize, &'a str, &'a str, SpanKind)],
    span_to_slice_idx: &'a [Option<usize>],
    total_slices: usize,
    initial_prev_cjk: Option<char>,
    baseline_simplified_text: &'a str,
    chosen_simplified_text: &'a str,
    effective_is_override: bool,
    top1_score_gap: f64,
    override_total_jump: f64,
    regime_tag: u8,
    matched_pending: Option<&'a PendingRetype>,
    pending_exact_raw: bool,
    pending_canon_seq: Option<&'a [([u8; 2], char)]>,
    chosen_canon_seq: Option<&'a [([u8; 2], char)]>,
    patches_for_this: &'a [PinnedPatch],
    amend_initial_base_spans: Option<&'a [SpanDebug]>,
    span_differs_from_top1: &'a [bool],
    full_override_sym_only: bool,
    full_pending_sym_only: bool,
    // Mutable planning accumulators
    planned: Vec<PlannedBatchItem>,
    next_slot_order: usize,
    amended_span_mask: Vec<bool>,
    promoted_draft_mask: Vec<bool>,
    collateral_drift_mask: Vec<bool>,
    entity_internal_skip_mask: Vec<bool>,
    applied_amends: Vec<(AcceptedAmendSummary, usize, usize)>,
    recorded_positive_entities: Vec<(String, String, Range<usize>)>,
    recorded_reject_pairs: Vec<(String, String, String)>,
    handled_drafts: Vec<(String, String)>,
    symmetry_vetoed_drafts: Vec<(String, String)>,
}

impl<'a> CommitLearningPlanner<'a> {
    #[inline]
    fn has_reject_pair(&self, code: &str, rej: &str, pref: &str) -> bool {
        self.recorded_reject_pairs.iter().any(|(c, r, p)| c == code && r == rej && p == pref)
    }
    #[inline]
    fn has_positive_entity(&self, code: &str, surf: &str, range: &Range<usize>) -> bool {
        self.recorded_positive_entities.iter().any(|(c, s, r)| c == code && s == surf && r == range)
    }
    #[inline]
    fn is_owned(&self, i: usize) -> bool {
        self.amended_span_mask[i] || self.promoted_draft_mask[i]
    }
    #[inline]
    fn is_blocked(&self, i: usize) -> bool {
        self.is_owned(i) || self.collateral_drift_mask[i]
    }
    #[inline]
    fn bucket_for_span_end(&self, c_hi: usize) -> usize {
        self.span_to_slice_idx[..c_hi.min(self.span_to_slice_idx.len())]
            .iter()
            .rev()
            .find_map(|&opt| opt)
            .unwrap_or_else(|| self.total_slices.saturating_sub(1))
    }
    #[inline]
    fn push_scoped_actions(&mut self, bucket_idx: usize, actions: impl IntoIterator<Item = LearningBatchAction>) -> usize {
        let slot_order = self.next_slot_order;
        self.next_slot_order += 1;
        self.push_scoped_to_existing_slot(bucket_idx, slot_order, actions);
        slot_order
    }
    #[inline]
    fn push_scoped_to_existing_slot(&mut self, bucket_idx: usize, slot_order: usize, actions: impl IntoIterator<Item = LearningBatchAction>) {
        for action in actions {
            let orig_idx = self.planned.len();
            self.planned.push(PlannedBatchItem { bucket_idx, is_scoped: 1, slot_order, orig_idx, action });
        }
    }

    fn pending_canon_span_raw_changed(&self, i: usize) -> bool {
        self.matched_pending.is_some_and(|p| {
            !self.pending_exact_raw
                && i < self.chosen.spans.len()
                && i < p.tail_spans.len()
                && normalize_bare_code(&self.chosen.spans[i].raw_code) != normalize_bare_code(&p.tail_spans[i].0)
        })
    }

    fn aligned_old_surface_for_range(&self, range: &Range<usize>) -> Option<String> {
        if range.is_empty() || range.end > self.chosen_intervals.len() { return None; }
        if let Some(old_seq) = self.pending_canon_seq {
            return (range.end <= old_seq.len()).then(|| old_seq[range.clone()].iter().map(|(_, c)| *c).collect());
        }
        if self.pending_exact_raw && !self.pending_intervals.is_empty() {
            let (norm_lo, norm_hi) = (self.chosen_intervals[range.start].2, self.chosen_intervals[range.end - 1].3);
            let p_lo = self.pending_intervals.iter().position(|&(ps, _, _, _, _)| ps == norm_lo)?;
            let p_hi = self.pending_intervals.iter().position(|&(_, pe, _, _, _)| pe == norm_hi)? + 1;
            if p_lo < p_hi {
                let mut s = String::new();
                for &(_, _, _, psurf, _) in &self.pending_intervals[p_lo..p_hi] {
                    append_with_pangu(&mut s, psurf, self.pangu_spacing);
                }
                return Some(s);
            }
        }
        None
    }

    fn aligned_baseline_surface_for_range(&self, range: &Range<usize>) -> Option<String> {
        if range.is_empty() || range.end > self.chosen_intervals.len() || self.top1_intervals.is_empty() { return None; }
        if range.start == 0 && range.end == self.chosen_intervals.len() {
            return (!self.baseline_simplified_text.is_empty()).then(|| self.baseline_simplified_text.to_string());
        }
        let (raw_lo, raw_hi) = (self.chosen_intervals[range.start].0, self.chosen_intervals[range.end - 1].1);
        let t_lo = self.top1_intervals.iter().position(|&(ts, _, _)| ts == raw_lo)?;
        let t_hi = self.top1_intervals.iter().position(|&(_, te, _)| te == raw_hi)? + 1;
        (t_lo < t_hi).then(|| {
            let mut s = String::new();
            for &(_, _, tsp) in &self.top1_intervals[t_lo..t_hi] {
                append_with_pangu(&mut s, &tsp.surface, self.pangu_spacing);
            }
            s
        })
    }

    fn aligned_amend_initial_surface_for_range(&self, range: &Range<usize>) -> Option<String> {
        let base_spans = self.amend_initial_base_spans?;
        if range.is_empty() || range.end > self.chosen_intervals.len() || base_spans.is_empty() {
            return None;
        }
        let base_ivs = compute_span_key_intervals(base_spans);
        let (raw_lo, raw_hi) = (self.chosen_intervals[range.start].0, self.chosen_intervals[range.end - 1].1);
        align_initial_base_surface_checked(base_spans, &base_ivs, &self.chosen.spans[range.clone()], raw_lo, raw_hi)
    }

    fn amend_pre_surface_for_range(&self, range: Range<usize>) -> Option<(String, Option<f64>)> {
        if self.patches_for_this.is_empty() || range.is_empty() || range.end > self.chosen_intervals.len() {
            return None;
        }
        let align_key_range = |rk: &Range<usize>| -> Option<Range<usize>> {
            let lo = self.chosen_intervals.iter().position(|&(s, _, _, _, _)| s == rk.start)?;
            let hi = self.chosen_intervals.iter().position(|&(_, e, _, _, _)| e == rk.end)? + 1;
            (lo < hi).then_some(lo..hi)
        };
        let mut inside: Vec<(Range<usize>, &str, Option<f64>)> = Vec::new();
        for p in self.patches_for_this {
            let Some((sr, rej)) = align_patch_span_range(p, &self.chosen.spans, &align_key_range) else { continue };
            if sr.start >= range.end || sr.end <= range.start { continue; }
            if sr.start < range.start || sr.end > range.end { return None; }
            inside.push((sr, rej, p.score_gap));
        }
        if inside.is_empty() { return None; }
        inside.sort_by_key(|(sr, _, _)| (sr.start, sr.end));
        let max_gap = inside
            .iter()
            .filter_map(|(_, _, gap)| gap.filter(|g| g.is_finite() && *g >= 0.0))
            .fold(None::<f64>, |acc, g| Some(acc.map_or(g, |m| m.max(g))));
        let cur_surf: String = self.chosen.spans[range.clone()].iter().map(|sp| sp.surface.as_str()).collect();
        if let Some(pre) = self.aligned_amend_initial_surface_for_range(&range) {
            if !pre.is_empty() && pre != cur_surf {
                return Some((pre, max_gap));
            }
        }
        let (mut pre, mut cursor) = (String::new(), range.start);
        for (sr, rej, _) in inside {
            if sr.start < cursor { return None; }
            while cursor < sr.start {
                pre.push_str(&self.chosen.spans[cursor].surface);
                cursor += 1;
            }
            pre.push_str(rej);
            cursor = sr.end;
        }
        while cursor < range.end {
            pre.push_str(&self.chosen.spans[cursor].surface);
            cursor += 1;
        }
        (!pre.is_empty() && pre != cur_surf).then_some((pre, max_gap))
    }

    fn plan_amends(&mut self, mut pending_amends: Vec<AmendCorrection>) {
        if self.chosen_is_fast || pending_amends.is_empty() { return; }

        // Rule 1 multi-amend coalescing: when a standalone 2..=4 content-CJK utterance has
        // multiple non-adjacent amends whose envelope starts at span 0 (e.g. Tiger `ljhhhxhh`
        // Smart Amend pinning `茶` at 0 and `卷` at 3), coalesce into a single `0..n` amend
        // so both diffs share one 4-char entity without transient rejected text.
        let n = self.chosen.spans.len();
        if pending_amends.len() >= 2
            && (2..=4).contains(&n)
            && !self.span_differs_from_top1.iter().any(|&b| b)
            && pending_amends.iter().all(|a| {
                a.scheme == self.effective_scheme && !a.span_range.is_empty() && a.span_range.end <= n
            })
        {
            pending_amends.sort_by_key(|a| (a.span_range.start, a.span_range.end));
            let env_lo = pending_amends[0].span_range.start;
            let env_hi = pending_amends.iter().map(|a| a.span_range.end).max().unwrap_or(0);
            if env_lo == 0 && env_hi > env_lo {
                if let Some(res) = resolve_entity_boundary(
                    &self.chosen.spans,
                    env_lo..env_hi,
                    None,
                    false,
                    self.effective_scheme,
                    self.effective_dict,
                    &self.engine.lm,
                    Some(self.pack_overlay),
                    self.span_differs_from_top1,
                ) {
                    if res.entity_range == (0..n) {
                        if let Some((canon_2code, full_pref, _)) =
                            extract_canonical_2code(&self.chosen.spans, self.effective_scheme)
                        {
                            let full_rej = self
                                .aligned_amend_initial_surface_for_range(&(0..n))
                                .filter(|s| !s.is_empty() && s != &full_pref)
                                .or_else(|| {
                                    let (mut s, mut cursor) = (String::new(), 0usize);
                                    for a in &pending_amends {
                                        if a.span_range.start < cursor {
                                            return None;
                                        }
                                        for sp in &self.chosen.spans[cursor..a.span_range.start] {
                                            s.push_str(&sp.surface);
                                        }
                                        s.push_str(&a.rejected_surface);
                                        cursor = a.span_range.end;
                                    }
                                    for sp in &self.chosen.spans[cursor..n] {
                                        s.push_str(&sp.surface);
                                    }
                                    (!s.is_empty() && s != full_pref).then_some(s)
                                });
                            if let Some(rejected_surface) = full_rej {
                                let score_gap = pending_amends
                                    .iter()
                                    .filter_map(|a| a.score_gap.filter(|g| g.is_finite() && *g >= 0.0))
                                    .fold(None::<f64>, |acc, g| Some(acc.map_or(g, |m| m.max(g))));
                                let aux_len = pending_amends.iter().map(|a| a.aux_len).max().unwrap_or(0);
                                pending_amends = vec![AmendCorrection {
                                    scheme: self.effective_scheme,
                                    bare_code: canon_2code,
                                    rejected_surface,
                                    preferred_surface: full_pref,
                                    span_range: 0..n,
                                    score_gap,
                                    regime_tag: self.regime_tag,
                                    aux_len,
                                    left_cjk: None,
                                }];
                            }
                        }
                    }
                }
            }
        }

        let mut planned_amends: Vec<(Vec<LearningBatchAction>, AcceptedAmendSummary)> = Vec::with_capacity(pending_amends.len());
        for mut amend in pending_amends {
            if amend.span_range.is_empty() || amend.span_range.end > self.chosen.spans.len() { continue; }
            amend.left_cjk = if amend.span_range.start == 0 {
                self.initial_prev_cjk
            } else {
                self.chosen.spans[amend.span_range.start - 1].surface.chars().last().filter(|&c| is_cjk_char(c))
            };
            if let Some(planned) = self.gate.plan_amend_correction_with_blocked_neighbors(
                &amend, &self.chosen.spans, self.span_differs_from_top1,
            ) {
                planned_amends.push(planned);
            }
        }
        planned_amends.sort_by_key(|(_, summary)| (summary.covered_range.end, summary.covered_range.start));
        let mut recorded_amend_span_overrides: Vec<(Range<usize>, String, String)> = Vec::new();
        for (raw_actions, summary) in planned_amends {
            let entity_already = self.recorded_positive_entities.iter().any(|(c, s, r)| {
                c == &summary.canonical_bare_code && s == &summary.effective_preferred
                    && r.start < summary.covered_range.end && summary.covered_range.start < r.end
            });
            let span_ov_already = recorded_amend_span_overrides.iter().any(|(r, c, s)| {
                *r == summary.covered_range && c == &summary.canonical_bare_code && s == &summary.effective_preferred
            });
            let (mut deduped, mut probe_drafts, mut added_entity, mut added_span_ov) =
                (Vec::with_capacity(raw_actions.len()), Vec::new(), false, false);
            for act in raw_actions {
                match &act {
                    LearningBatchAction::PersonalEntity { .. } => {
                        if !entity_already && !added_entity { added_entity = true; deduped.push(act); }
                    }
                    LearningBatchAction::DraftOrPromote { raw_code, surface, .. } => {
                        let bare = strip_scheme_prefix(raw_code).to_string();
                        let dup = self.full_override_sym_only
                            || self.full_pending_sym_only
                            || self.symmetry_vetoed_drafts.iter().any(|(c, s)| c == &bare && s == surface)
                            || self.handled_drafts.iter().any(|(c, s)| c == &bare && s == surface)
                            || self.recorded_positive_entities.iter().any(|(c, s, _)| c == &bare && s == surface);
                        if !dup {
                            probe_drafts.push((bare, surface.clone(), act));
                        }
                    }
                    LearningBatchAction::PairedCorrection { rejected, preferred, .. } => {
                        if !self.has_reject_pair(&summary.canonical_bare_code, rejected, preferred) {
                            self.recorded_reject_pairs.push((summary.canonical_bare_code.clone(), rejected.clone(), preferred.clone()));
                            deduped.push(act);
                        }
                    }
                    LearningBatchAction::SpanOverride(_) => {
                        if !span_ov_already && !added_span_ov { added_span_ov = true; deduped.push(act); }
                    }
                    LearningBatchAction::NegativeFeedback { .. } => deduped.push(act),
                }
            }
            if deduped.is_empty() && probe_drafts.is_empty() { continue; }
            let bucket = self.bucket_for_span_end(summary.covered_range.end);
            let slot_order = if !deduped.is_empty() {
                self.amended_span_mask[summary.covered_range.clone()].fill(true);
                if added_entity {
                    self.recorded_positive_entities.push((
                        summary.canonical_bare_code.clone(), summary.effective_preferred.clone(), summary.covered_range.clone(),
                    ));
                }
                if added_span_ov {
                    recorded_amend_span_overrides.push((
                        summary.covered_range.clone(), summary.canonical_bare_code.clone(), summary.effective_preferred.clone(),
                    ));
                }
                let so = self.push_scoped_actions(bucket, deduped);
                Some(so)
            } else {
                None
            };
            if !probe_drafts.is_empty() {
                let probe_bucket = summary
                    .probe_draft_range
                    .as_ref()
                    .map_or(bucket, |r| self.bucket_for_span_end(r.end));
                for (bare, surf, act) in probe_drafts {
                    self.handled_drafts.push((bare, surf));
                    self.push_scoped_actions(probe_bucket, std::iter::once(act));
                }
            }
            if let Some(so) = slot_order {
                self.applied_amends.push((summary, bucket, so));
            }
        }
    }

    fn compute_collateral_drift_mask(&mut self) {
        let (Some(old_seq), Some(new_seq)) = (self.pending_canon_seq, self.chosen_canon_seq) else { return };
        let mut d_idx = 0usize;
        while d_idx < new_seq.len() {
            if old_seq[d_idx].1 == new_seq[d_idx].1 { d_idx += 1; continue; }
            let d_lo = d_idx;
            while d_idx < new_seq.len() && old_seq[d_idx].1 != new_seq[d_idx].1 { d_idx += 1; }
            if !(d_lo..d_idx).any(|i| self.amended_span_mask[i] || self.span_differs_from_top1[i] || self.pending_canon_span_raw_changed(i)) {
                self.collateral_drift_mask[d_lo..d_idx].fill(true);
            }
        }
    }

    fn plan_active_draft_promotions(&mut self) {
        if self.chosen_is_fast || !self.engine.store.has_any_draft_phrases() || self.chosen.spans.len() < 2 { return; }
        let max_w = self.chosen.spans.len().min(6);
        let (mut canon_buf, mut surf_buf) = (String::with_capacity(12), String::with_capacity(18));
        for wlen in (2..=max_w).rev() {
            for start in 0..=(self.chosen.spans.len() - wlen) {
                let end = start + wlen;
                let amend_info = self.amend_pre_surface_for_range(start..end);
                let blocked_by_amend = if amend_info.is_some() {
                    self.applied_amends.iter().any(|(acc, _, _)| {
                        let covered_all = acc.covered_range.start <= start && end <= acc.covered_range.end;
                        let overlaps = acc.covered_range.start < end && start < acc.covered_range.end;
                        let strictly_inside = acc.covered_range.start >= start && acc.covered_range.end <= end;
                        covered_all || (overlaps && !strictly_inside)
                    })
                } else {
                    (start..end).any(|i| self.amended_span_mask[i])
                };
                if blocked_by_amend || (start..end).any(|i| self.promoted_draft_mask[i] || self.collateral_drift_mask[i]) {
                    continue;
                }
                let Some(had_long_code) = fill_canonical_2code(
                    &self.chosen.spans[start..end], self.effective_scheme, &mut canon_buf, &mut surf_buf,
                ) else {
                    continue;
                };
                if self.handled_drafts.iter().any(|(c, s)| c == &canon_buf && s == &surf_buf)
                    || self.has_positive_entity(&canon_buf, &surf_buf, &(start..end))
                {
                    continue;
                }
                let canon_key = scheme_code_key(self.effective_scheme, &canon_buf);
                if !self.engine.store.has_active_draft_phrase_at_offset(&canon_key, &surf_buf, 1) { continue; }
                let baseline_diff = (self.effective_is_override && (start..end).any(|i| self.span_differs_from_top1[i]))
                    .then(|| self.aligned_baseline_surface_for_range(&(start..end)))
                    .flatten()
                    .filter(|t| !t.is_empty() && t != &surf_buf);
                let pending_aligned_old = self.matched_pending
                    .and_then(|_| self.aligned_old_surface_for_range(&(start..end)))
                    .filter(|t| !t.is_empty() && t != &surf_buf);
                let amend_diff = amend_info.as_ref().map(|(pre, _)| pre.as_str()).filter(|t| !t.is_empty() && *t != surf_buf.as_str());
                let pending_diff = (self.pending_exact_raw
                    || (start..end).any(|i| self.span_differs_from_top1[i] || self.pending_canon_span_raw_changed(i)))
                    .then(|| pending_aligned_old.clone())
                    .flatten();

                let competing: Vec<&str> = [baseline_diff.as_deref(), pending_aligned_old.as_deref(), amend_diff]
                    .into_iter().flatten().collect();
                let comp_sym_veto = competing.iter().any(|comp| !comp.is_empty() && *comp != surf_buf && is_symmetry_only_diff(comp, &surf_buf));
                if self.full_override_sym_only || self.full_pending_sym_only || comp_sym_veto {
                    self.symmetry_vetoed_drafts.push((canon_buf.clone(), surf_buf.clone()));
                    continue;
                }
                if !(baseline_diff.is_some() || pending_diff.is_some() || had_long_code || amend_diff.is_some()) { continue; }
                let incoming_jump = if baseline_diff.is_some() {
                    if self.chosen.genuine_score.is_none() && self.chosen.is_synthetic_draft {
                        match self.engine.store.active_draft_pending_jump_at_offset(
                            &canon_key,
                            &surf_buf,
                            1,
                        ) {
                            Some((staged_jump, draft_regime_tag))
                                if draft_regime_tag == 0 || draft_regime_tag == self.regime_tag =>
                            {
                                Some(staged_jump.max(2.2))
                            }
                            // Cross-regime synthesized draft has no genuine score measurement:
                            // pass `None` so `apply_draft_or_promote_opts` enforces `CROSS_REGIME_JUMP_CAP_NATS`.
                            Some(_) => None,
                            None => Some(self.override_total_jump),
                        }
                    } else {
                        Some(self.override_total_jump)
                    }
                } else if amend_diff.is_some() {
                    Some(amend_info.as_ref().and_then(|(_, g)| *g).map_or(2.2, |g| (g + 0.65).clamp(1.0, 5.5)))
                } else if pending_diff.is_some() {
                    Some(2.2)
                } else {
                    None
                };
                let cand_rejs: Vec<&str> = [baseline_diff.as_deref(), pending_diff.as_deref(), amend_diff]
                    .into_iter().flatten()
                    .filter(|&rej_s| !self.has_reject_pair(&canon_buf, rej_s, &surf_buf))
                    .collect();
                let d_actions = self.gate.plan_draft_or_promote_with_rejections(
                    &canon_buf, &surf_buf, &competing, &cand_rejs, incoming_jump, self.regime_tag, DraftWriteMode::PromoteActiveOnly,
                );
                if d_actions.is_empty() { continue; }
                for act in &d_actions {
                    if let LearningBatchAction::DraftOrPromote { dependent_rejections, .. } = act {
                        for (rej, pref) in dependent_rejections {
                            if !self.has_reject_pair(&canon_buf, rej, pref) {
                                self.recorded_reject_pairs.push((canon_buf.clone(), rej.clone(), pref.clone()));
                            }
                        }
                    }
                }
                self.promoted_draft_mask[start..end].fill(true);
                self.entity_internal_skip_mask[start..end].fill(true);
                let bucket = self.bucket_for_span_end(end);
                self.push_scoped_actions(bucket, d_actions);
                self.handled_drafts.push((canon_buf.clone(), surf_buf.clone()));
                self.recorded_positive_entities.push((canon_buf.clone(), surf_buf.clone(), start..end));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn schedule_diverging_slice(
        &mut self,
        div_raw: String,
        rej_text: String,
        pref_text: String,
        c_lo: usize,
        c_hi: usize,
        jump: f64,
        record_draft: bool,
        mask_policy: InternalMaskPolicy,
    ) -> bool {
        let norm_raw = normalize_bare_code(&div_raw);
        if norm_raw.is_empty() || rej_text.is_empty() || pref_text.is_empty() || rej_text == pref_text {
            return false;
        }
        let range = c_lo..c_hi;
        let include_paired_reject = !self.has_reject_pair(&norm_raw, &rej_text, &pref_text);
        let spans_opt = (c_lo < c_hi && c_hi <= self.chosen.spans.len()).then(|| &self.chosen.spans[c_lo..c_hi]);
        let canon_dest = spans_opt.and_then(|sp| extract_canonical_2code(sp, self.effective_scheme));
        let canon_info = record_draft.then(|| canon_dest.clone()).flatten();
        let sym_diff = |opt: Option<String>| opt.is_some_and(|s| !s.is_empty() && s != pref_text && is_symmetry_only_diff(&s, &pref_text));
        let canon_comp_sym_veto = sym_diff(self.aligned_old_surface_for_range(&range))
            || (self.effective_is_override && sym_diff(self.aligned_baseline_surface_for_range(&range)));
        let is_canon_2code_dest = canon_dest.as_ref().is_some_and(|(c2, s, _)| *c2 == norm_raw && s == &pref_text)
            || (matches!(mask_policy, InternalMaskPolicy::AllChosenSpans)
                && norm_raw.len() == pref_text.chars().count() * 2
                && norm_raw.bytes().all(|b| b.is_ascii_alphabetic()));
        let positive_sym_veto = is_canon_2code_dest
            && (self.full_override_sym_only
                || self.full_pending_sym_only
                || canon_comp_sym_veto
                || self.symmetry_vetoed_drafts.iter().any(|(c, s)| c == &norm_raw && s == &pref_text));
        let include_positive_entity = !positive_sym_veto && !self.has_positive_entity(&norm_raw, &pref_text, &range);
        let include_canon_draft = !self.full_override_sym_only
            && !self.full_pending_sym_only
            && !canon_comp_sym_veto
            && canon_info.as_ref().is_some_and(|(c2, surf, _)| {
                *c2 != norm_raw
                    && surf == &pref_text
                    && !self.symmetry_vetoed_drafts.iter().any(|(c, s)| c == c2 && s == surf)
                    && !self.handled_drafts.iter().any(|(c, s)| c == c2 && s == surf)
                    && !self.has_positive_entity(c2, surf, &range)
            });
        if positive_sym_veto {
            let hi = c_hi.min(self.entity_internal_skip_mask.len());
            let lo = if matches!(mask_policy, InternalMaskPolicy::AllChosenSpans) { 0 } else { c_lo.min(hi) };
            self.entity_internal_skip_mask[lo..hi].fill(true);
        }
        if !include_paired_reject && !include_positive_entity && !include_canon_draft {
            return false;
        }
        let actions = self.gate.plan_diverging_slice(
            &norm_raw, &rej_text, &pref_text, spans_opt, Some(jump), self.regime_tag,
            include_paired_reject, include_positive_entity, include_canon_draft,
        );
        if actions.is_empty() {
            return false;
        }
        let planned_entity = actions.iter().any(|a| matches!(a, LearningBatchAction::PersonalEntity { .. }));
        let planned_reject = actions.iter().any(|a| matches!(a, LearningBatchAction::PairedCorrection { .. }));
        let planned_draft = actions.iter().any(|a| matches!(a, LearningBatchAction::DraftOrPromote { .. }));
        if planned_entity {
            self.recorded_positive_entities.push((norm_raw.clone(), pref_text.clone(), range.clone()));
            match mask_policy {
                InternalMaskPolicy::EntityInternal => {
                    if c_lo + 1 < c_hi && c_hi <= self.entity_internal_skip_mask.len() {
                        let skip_start = if c_lo > 0 || self.initial_prev_cjk.is_some() { c_lo + 1 } else { c_lo };
                        self.entity_internal_skip_mask[skip_start..c_hi].fill(true);
                    }
                }
                InternalMaskPolicy::AllChosenSpans => {
                    let hi = c_hi.min(self.entity_internal_skip_mask.len());
                    self.entity_internal_skip_mask[0..hi].fill(true);
                }
            }
        }
        if planned_reject { self.recorded_reject_pairs.push((norm_raw, rej_text, pref_text)); }
        if planned_draft {
            if let Some((c2, surf, _)) = canon_info {
                self.handled_drafts.push((c2.clone(), surf.clone()));
                self.recorded_positive_entities.push((c2, surf, range));
            }
        }
        let bucket = self.bucket_for_span_end(c_hi);
        self.push_scoped_actions(bucket, actions);
        planned_entity
    }

    fn build_expanded_rejected(
        &self,
        exp: &Range<usize>,
        c_lo: usize,
        c_hi: usize,
        rej_text: &str,
        is_override: bool,
    ) -> String {
        let aligned = if is_override {
            self.aligned_baseline_surface_for_range(exp)
        } else {
            self.aligned_old_surface_for_range(exp)
        };
        aligned.unwrap_or_else(|| {
            let mut s = String::new();
            for sp in &self.chosen.spans[exp.start..c_lo] {
                s.push_str(&sp.surface);
            }
            s.push_str(rej_text);
            for sp in &self.chosen.spans[c_hi..exp.end] {
                s.push_str(&sp.surface);
            }
            s
        })
    }

    fn schedule_probe_draft(
        &mut self,
        probe_range: Range<usize>,
        competing_rej: Option<String>,
        jump: f64,
    ) {
        if self.full_override_sym_only || self.full_pending_sym_only || probe_range.end > self.chosen.spans.len() {
            return;
        }
        let Some((probe_code, probe_surf, _)) =
            extract_canonical_2code(&self.chosen.spans[probe_range.clone()], self.effective_scheme)
        else {
            return;
        };
        if self.symmetry_vetoed_drafts.iter().any(|(c, s)| c == &probe_code && s == &probe_surf)
            || self.handled_drafts.iter().any(|(c, s)| c == &probe_code && s == &probe_surf)
            || self.recorded_positive_entities.iter().any(|(c, s, _)| c == &probe_code && s == &probe_surf)
        {
            return;
        }
        let comp_list: Vec<&str> = competing_rej.as_deref().into_iter().filter(|s| !s.is_empty()).collect();
        let d_actions = self.gate.plan_draft_or_promote_with_rejections(
            &probe_code,
            &probe_surf,
            &comp_list,
            &[],
            Some(jump),
            self.regime_tag,
            DraftWriteMode::StageOnly,
        );
        if !d_actions.is_empty() {
            self.handled_drafts.push((probe_code, probe_surf));
            let bucket = self.bucket_for_span_end(probe_range.end);
            self.push_scoped_actions(bucket, d_actions);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_single_or_multi_slice(
        &mut self,
        div_raw: String,
        rej_text: String,
        pref_text: String,
        c_lo: usize,
        c_hi: usize,
        jump: f64,
        is_override: bool,
        allow_partial_tail_prefix: bool,
        kept_prefix_spans: Option<&[(String, String, SpanKind)]>,
    ) {
        let has_kept_prefix = kept_prefix_spans.is_some_and(|k| !k.is_empty());
        let blocked: Vec<bool> = (0..self.chosen.spans.len()).map(|i| self.is_blocked(i)).collect();

        if c_hi - c_lo != 1 {
            let pure_cjk_slice = c_lo < c_hi
                && c_hi <= self.chosen.spans.len()
                && self.chosen.spans[c_lo..c_hi]
                    .iter()
                    .all(|sp| is_cjk_tiger_span_kind(sp.kind) && single_cjk_char(&sp.surface).is_some());
            if pure_cjk_slice {
                if let Some(resolved) = resolve_entity_boundary(
                    &self.chosen.spans,
                    c_lo..c_hi,
                    None,
                    has_kept_prefix,
                    self.effective_scheme,
                    self.effective_dict,
                    &self.engine.lm,
                    Some(self.pack_overlay),
                    &blocked,
                ) {
                    let exp = resolved.entity_range;
                    if !(exp.start..exp.end).any(|i| self.is_owned(i)) {
                        if let Some((canon_2code, exp_pref, _)) =
                            extract_canonical_2code(&self.chosen.spans[exp.clone()], self.effective_scheme)
                        {
                            let exp_rej = self.build_expanded_rejected(&exp, c_lo, c_hi, &rej_text, is_override);
                            let wrote_entity = self.schedule_diverging_slice(
                                canon_2code,
                                exp_rej,
                                exp_pref,
                                exp.start,
                                exp.end,
                                jump,
                                false,
                                InternalMaskPolicy::EntityInternal,
                            );
                            if wrote_entity {
                                if let Some(probe_range) = resolved.probe_draft_range {
                                    let probe_rej =
                                        self.build_expanded_rejected(&probe_range, c_lo, c_hi, &rej_text, is_override);
                                    self.schedule_probe_draft(probe_range, Some(probe_rej), jump);
                                }
                            }
                            return;
                        }
                    }
                }
            }
            let _ = self.schedule_diverging_slice(
                div_raw, rej_text, pref_text, c_lo, c_hi, jump, true, InternalMaskPolicy::EntityInternal,
            );
            return;
        }
        let Some((rej_ch, pref_ch)) = single_cjk_char(&rej_text).zip(single_cjk_char(&pref_text)) else {
            if is_override {
                let norm_raw = normalize_bare_code(&div_raw);
                if !norm_raw.is_empty() && !self.has_reject_pair(&norm_raw, &rej_text, &pref_text) {
                    let nf_actions = self.gate.plan_paired_correction_only(&norm_raw, &rej_text, &pref_text);
                    if !nf_actions.is_empty() {
                        self.recorded_reject_pairs.push((norm_raw, rej_text, pref_text));
                        let bucket = self.bucket_for_span_end(c_hi);
                        self.push_scoped_actions(bucket, nf_actions);
                    }
                }
            } else {
                let _ = self.schedule_diverging_slice(
                    div_raw, rej_text, pref_text, c_lo, c_hi, jump, true, InternalMaskPolicy::EntityInternal,
                );
            }
            return;
        };

        let norm_div = normalize_bare_code(&div_raw);
        let canon_slot_2 = norm_div.get(..2).unwrap_or("");
        if (!is_override && same_symmetry_group(rej_ch, pref_ch))
            || norm_div.len() == 1
            || self.gate.adapter().is_forbidden_tiger_jx_nin(&norm_div, &pref_text)
            || (!canon_slot_2.is_empty()
                && self.gate.adapter().is_forbidden_tiger_jx_nin(canon_slot_2, &pref_text))
        {
            return;
        }
        if is_override {
            let has_prev = c_lo > 0 || self.initial_prev_cjk.is_some();
            let involves_known_2char = self.chosen.spans.len() == 2 && {
                let pref_pair: Vec<char> = self.chosen.spans.iter().filter_map(|sp| single_cjk_char(&sp.surface)).collect();
                pref_pair.len() == 2 && {
                    let mut rej_pair = pref_pair.clone();
                    rej_pair[c_lo] = rej_ch;
                    self.engine.lm.is_partitionable_known_phrase(&pref_pair, Some(self.pack_overlay))
                        || self.engine.lm.is_partitionable_known_phrase(&rej_pair, Some(self.pack_overlay))
                }
            };
            if !(!has_prev || self.chosen.spans.len() >= 3 || self.top1_score_gap >= 2.0 || involves_known_2char) {
                return;
            }
        }

        if let Some(resolved) = resolve_entity_boundary(
            &self.chosen.spans,
            c_lo..c_hi,
            Some(rej_ch),
            has_kept_prefix,
            self.effective_scheme,
            self.effective_dict,
            &self.engine.lm,
            Some(self.pack_overlay),
            &blocked,
        ) {
            let exp = resolved.entity_range;
            if !(exp.start..exp.end).any(|i| self.is_owned(i)) {
                if let Some((canon_2code, exp_pref, _)) =
                    extract_canonical_2code(&self.chosen.spans[exp.clone()], self.effective_scheme)
                {
                    let exp_rej = self.build_expanded_rejected(&exp, c_lo, c_hi, &rej_text, is_override);
                    let wrote_entity = self.schedule_diverging_slice(
                        canon_2code,
                        exp_rej,
                        exp_pref,
                        exp.start,
                        exp.end,
                        jump,
                        false,
                        InternalMaskPolicy::EntityInternal,
                    );
                    if wrote_entity {
                        if let Some(probe_range) = resolved.probe_draft_range {
                            let probe_rej =
                                self.build_expanded_rejected(&probe_range, c_lo, c_hi, &rej_text, is_override);
                            self.schedule_probe_draft(probe_range, Some(probe_rej), jump);
                        }
                    }
                }
            }
        } else if allow_partial_tail_prefix && self.chosen.spans.len() == 1 {
            if let Some(kept) = kept_prefix_spans.filter(|k| !k.is_empty()) {
                if let Some((canon, exp_rej, exp_pref)) = expand_partial_tail_retype(
                    kept, &self.chosen.spans[0], rej_ch, self.effective_scheme, &self.engine.lm, Some(self.pack_overlay),
                ) {
                    let _ = self.schedule_diverging_slice(
                        canon, exp_rej, exp_pref, 0, self.chosen.spans.len(), jump, false, InternalMaskPolicy::AllChosenSpans,
                    );
                }
            }
        }
    }

    fn collect_uncovered_runs(&self) -> Vec<Range<usize>> {
        let (mut runs, mut idx) = (Vec::new(), 0usize);
        while idx < self.chosen.spans.len() {
            if self.is_owned(idx) { idx += 1; continue; }
            let lo = idx;
            while idx < self.chosen.spans.len() && !self.is_owned(idx) { idx += 1; }
            runs.push(lo..idx);
        }
        runs
    }

    fn plan_override_slices(&mut self) {
        if !self.effective_is_override { return; }
        let kept_prefix = self.matched_pending.map(|p| p.kept_prefix_spans.as_slice());
        let Some((div_raw, rej_text, pref_text, c_lo, c_hi)) = minimal_diverging_slice(
            &self.chosen.spans, self.top1_spans,
            |sp| sp.raw_code.chars().count(),
            |tsp| (tsp.raw_code.chars().count(), tsp.surface.as_str()),
            false, self.pangu_spacing,
        ) else {
            return;
        };
        if !(c_lo..c_hi.min(self.amended_span_mask.len())).any(|i| self.is_owned(i)) {
            self.plan_single_or_multi_slice(div_raw, rej_text, pref_text, c_lo, c_hi, self.override_total_jump, true, false, kept_prefix);
            return;
        }
        for run in self.collect_uncovered_runs() {
            let (raw_lo, raw_hi) = (self.chosen_intervals[run.start].0, self.chosen_intervals[run.end - 1].1);
            let Some(t_lo) = self.top1_intervals.iter().position(|&(ts, _, _)| ts == raw_lo) else { continue };
            let Some(t_hi) = self.top1_intervals.iter().position(|&(_, te, _)| te == raw_hi).map(|i| i + 1) else { continue };
            if t_lo >= t_hi { continue; }
            if let Some((s_raw, s_rej, s_pref, rel_lo, rel_hi)) = minimal_diverging_slice(
                &self.chosen.spans[run.clone()], &self.top1_spans[t_lo..t_hi],
                |sp| sp.raw_code.chars().count(),
                |tsp| (tsp.raw_code.chars().count(), tsp.surface.as_str()),
                true, self.pangu_spacing,
            ) {
                self.plan_single_or_multi_slice(s_raw, s_rej, s_pref, run.start + rel_lo, run.start + rel_hi, self.override_total_jump, true, false, kept_prefix);
            }
        }
    }

    fn plan_retype_slices(&mut self) {
        let Some(pending) = self.matched_pending else { return };
        let amend_checks: Vec<_> = self.applied_amends.iter().map(|(acc, b, slot)| {
            (acc.covered_range.clone(), acc.canonical_bare_code.clone(), acc.effective_rejected.clone(), acc.effective_preferred.clone(), *b, *slot)
        }).collect();
        for (cov_range, canon_code, eff_rej, eff_pref, bucket, slot_order) in amend_checks {
            if let Some(old_surf) = self.aligned_old_surface_for_range(&cov_range) {
                if !old_surf.is_empty() && old_surf != eff_rej && old_surf != eff_pref && !self.has_reject_pair(&canon_code, &old_surf, &eff_pref) {
                    let nf_actions = self.gate.plan_paired_correction_only(&canon_code, &old_surf, &eff_pref);
                    if !nf_actions.is_empty() {
                        self.recorded_reject_pairs.push((canon_code, old_surf, eff_pref));
                        self.push_scoped_to_existing_slot(bucket, slot_order, nf_actions);
                    }
                }
            }
        }

        let has_any_owned = (0..self.chosen.spans.len()).any(|i| self.is_owned(i));
        if self.pending_exact_raw {
            if !has_any_owned {
                let (div_raw, rej_text, pref_text, c_lo, c_hi) = minimal_diverging_slice(
                    &self.chosen.spans, &pending.tail_spans,
                    |sp| normalize_raw_keys(&sp.raw_code).chars().count(),
                    |(rc, surf, _)| (normalize_raw_keys(rc).chars().count(), surf.as_str()),
                    true, self.pangu_spacing,
                )
                .unwrap_or_else(|| (pending.tail_raw_keys.clone(), pending.tail_text.clone(), self.chosen_simplified_text.to_string(), 0, self.chosen.spans.len()));
                self.plan_single_or_multi_slice(div_raw, rej_text, pref_text, c_lo, c_hi, 2.2, false, true, Some(&pending.kept_prefix_spans));
            } else {
                for run in self.collect_uncovered_runs() {
                    let (norm_lo, norm_hi) = (self.chosen_intervals[run.start].2, self.chosen_intervals[run.end - 1].3);
                    let Some(p_lo) = self.pending_intervals.iter().position(|&(ps, _, _, _, _)| ps == norm_lo) else { continue };
                    let Some(p_hi) = self.pending_intervals.iter().position(|&(_, pe, _, _, _)| pe == norm_hi).map(|i| i + 1) else { continue };
                    if p_lo >= p_hi { continue; }
                    if let Some((div_raw, rej_text, pref_text, rel_lo, rel_hi)) = minimal_diverging_slice(
                        &self.chosen.spans[run.clone()], &pending.tail_spans[p_lo..p_hi],
                        |sp| normalize_raw_keys(&sp.raw_code).chars().count(),
                        |(rc, surf, _)| (normalize_raw_keys(rc).chars().count(), surf.as_str()),
                        true, self.pangu_spacing,
                    ) {
                        self.plan_single_or_multi_slice(div_raw, rej_text, pref_text, run.start + rel_lo, run.start + rel_hi, 2.2, false, false, Some(&pending.kept_prefix_spans));
                    }
                }
            }
        } else if let (Some(old_seq), Some(new_seq)) = (self.pending_canon_seq, self.chosen_canon_seq) {
            let n = new_seq.len();
            let has_kept_prefix = !pending.kept_prefix_spans.is_empty();
            let blocked: Vec<bool> = (0..n).map(|i| self.is_blocked(i)).collect();
            let (mut active_runs, mut idx) = (Vec::<Range<usize>>::new(), 0usize);
            while idx < n {
                if blocked[idx] || old_seq[idx].1 == new_seq[idx].1 { idx += 1; continue; }
                let c_lo = idx;
                while idx < n && !blocked[idx] && old_seq[idx].1 != new_seq[idx].1 { idx += 1; }
                let c_hi = idx;
                if (c_lo..c_hi).any(|i| self.span_differs_from_top1[i] || self.pending_canon_span_raw_changed(i)) {
                    active_runs.push(c_lo..c_hi);
                }
            }
            if active_runs.is_empty() {
                return;
            }

            // Rule 1 whole-utterance preservation for standalone 2..=4-char canonical retypes
            // (e.g. `ljhhhxhh -> ljehhbhxhhz` `花夹心悦 -> 茶夹心卷`, `iajwxnjr` `差价新卷 -> 茶夹心卷`).
            if (2..=4).contains(&n) && !has_kept_prefix {
                let env_lo = active_runs.first().unwrap().start;
                let env_hi = active_runs.last().unwrap().end;
                let rej_single = (env_hi - env_lo == 1).then_some(old_seq[env_lo].1);
                if let Some(res) = resolve_entity_boundary(
                    &self.chosen.spans,
                    env_lo..env_hi,
                    rej_single,
                    false,
                    self.effective_scheme,
                    self.effective_dict,
                    &self.engine.lm,
                    Some(self.pack_overlay),
                    &blocked,
                ) {
                    if res.entity_range == (0..n) {
                        if let Some((canon_2code, pref_text, _)) =
                            extract_canonical_2code(&self.chosen.spans, self.effective_scheme)
                        {
                            let rej_text: String = old_seq.iter().map(|(_, ch)| *ch).collect();
                            let _ = self.schedule_diverging_slice(
                                canon_2code,
                                rej_text,
                                pref_text,
                                0,
                                n,
                                2.2,
                                false,
                                InternalMaskPolicy::EntityInternal,
                            );
                            return;
                        }
                    }
                }
            }

            let mut raw_windows: Vec<(Range<usize>, Option<Range<usize>>)> = Vec::with_capacity(active_runs.len());
            for run in active_runs {
                let (c_lo, c_hi) = (run.start, run.end);
                let rej_single = (c_hi - c_lo == 1).then_some(old_seq[c_lo].1);
                if c_hi - c_lo == 1 && same_symmetry_group(old_seq[c_lo].1, new_seq[c_lo].1) {
                    continue;
                }
                if let Some(res) = resolve_entity_boundary(
                    &self.chosen.spans,
                    c_lo..c_hi,
                    rej_single,
                    has_kept_prefix,
                    self.effective_scheme,
                    self.effective_dict,
                    &self.engine.lm,
                    Some(self.pack_overlay),
                    &blocked,
                ) {
                    raw_windows.push((res.entity_range, res.probe_draft_range));
                } else if c_hi - c_lo == 1 && self.chosen.spans.len() == 1 && has_kept_prefix {
                    if let Some((canon, exp_rej, exp_pref)) = expand_partial_tail_retype(
                        &pending.kept_prefix_spans, &self.chosen.spans[0], old_seq[c_lo].1,
                        self.effective_scheme, &self.engine.lm, Some(self.pack_overlay),
                    ) {
                        let _ = self.schedule_diverging_slice(
                            canon, exp_rej, exp_pref, 0, self.chosen.spans.len(), 2.2, false, InternalMaskPolicy::AllChosenSpans,
                        );
                    }
                }
            }
            raw_windows.sort_by_key(|(r, _)| (r.start, r.end));
            let mut merged: Vec<(Range<usize>, Option<Range<usize>>)> = Vec::with_capacity(raw_windows.len());
            for (w, probe) in raw_windows {
                if let Some((last, last_probe)) =
                    merged.last_mut().filter(|(last, _)| w.start < last.end && last.end.max(w.end) - last.start <= 6)
                {
                    last.end = last.end.max(w.end);
                    if last.len() != 2 {
                        *last_probe = None;
                    }
                } else {
                    merged.push((w, probe));
                }
            }
            for (win, probe_opt) in merged {
                if (win.start..win.end).any(|i| self.is_blocked(i)) { continue; }
                if let Some((canon_2code, pref_text, _)) =
                    extract_canonical_2code(&self.chosen.spans[win.clone()], self.effective_scheme)
                {
                    let rej_text: String = old_seq[win.clone()].iter().map(|(_, ch)| *ch).collect();
                    let wrote_entity = self.schedule_diverging_slice(
                        canon_2code, rej_text, pref_text, win.start, win.end, 2.2, false, InternalMaskPolicy::EntityInternal,
                    );
                    if wrote_entity {
                        if let Some(probe_range) = probe_opt {
                            let probe_rej: String = old_seq[probe_range.clone()].iter().map(|(_, ch)| *ch).collect();
                            self.schedule_probe_draft(probe_range, Some(probe_rej), 2.2);
                        }
                    }
                }
            }
        }
    }

    fn plan_per_span_overrides(&mut self, records: &[(usize, Option<usize>, CommitSpanRecord, u8)]) {
        for (span_idx, slice_idx_opt, rec, _) in records {
            if !rec.is_active_override
                || self.amended_span_mask.get(*span_idx).copied().unwrap_or(false)
                || self.entity_internal_skip_mask.get(*span_idx).copied().unwrap_or(false)
            {
                continue;
            }
            let next_cjk = self.chosen.spans.get(*span_idx + 1).and_then(|sp| sp.surface.chars().next().filter(|&c| is_cjk_char(c)));
            let span_actions = self.gate.plan_span_override_with_next(rec, next_cjk);
            if span_actions.is_empty() { continue; }
            match *slice_idx_opt {
                Some(s_idx) => {
                    for action in span_actions {
                        let orig_idx = self.planned.len();
                        self.planned.push(PlannedBatchItem { bucket_idx: s_idx, is_scoped: 0, slot_order: s_idx, orig_idx, action });
                    }
                }
                None => {
                    let bucket = self.total_slices.saturating_sub(1);
                    self.push_scoped_actions(bucket, span_actions);
                }
            }
        }
    }

    fn plan_stage_new_draft(&mut self) {
        let step4_amend_info = self.amend_pre_surface_for_range(0..self.chosen.spans.len());
        let step4_allowed_by_amend = if step4_amend_info.is_some() {
            !self.applied_amends.iter().any(|(acc, _, _)| acc.covered_range == (0..self.chosen.spans.len()))
        } else {
            !self.amended_span_mask.iter().any(|&m| m)
        };
        if self.full_override_sym_only || self.full_pending_sym_only || !step4_allowed_by_amend || self.promoted_draft_mask.iter().any(|&m| m) {
            return;
        }
        let Some((canon_2code, surf, had_long_code)) = extract_canonical_2code(&self.chosen.spans, self.effective_scheme) else { return };
        if !(had_long_code || step4_amend_info.is_some())
            || self.symmetry_vetoed_drafts.iter().any(|(c, s)| c == &canon_2code && s == &surf)
            || self.handled_drafts.iter().any(|(c, s)| c == &canon_2code && s == &surf)
            || self.recorded_positive_entities.iter().any(|(c, s, _)| c == &canon_2code && s == &surf)
        {
            return;
        }
        let surf_chars: Vec<char> = surf.chars().collect();
        let boundary_is_function = surf_chars.first().is_some_and(|&c| tiger_store::is_function_cjk_char(c))
            || surf_chars.last().is_some_and(|&c| tiger_store::is_function_cjk_char(c));
        let has_oov_transition = self.chosen.spans[1..].iter().any(|sp| sp.lm_score < -6.5);
        if boundary_is_function || !has_oov_transition || self.engine.lm.is_partitionable_known_phrase(&surf_chars, Some(self.pack_overlay)) {
            return;
        }
        let competing: Vec<&str> = [
            (self.effective_is_override && !self.baseline_simplified_text.is_empty()).then_some(self.baseline_simplified_text),
            self.matched_pending.map(|p| p.tail_text.as_str()).filter(|t| !t.is_empty()),
            step4_amend_info.as_ref().map(|(pre, _)| pre.as_str()),
        ].into_iter().flatten().collect();
        let step4_jump = step4_amend_info.as_ref().and_then(|(_, g)| *g).map(|g| (g + 0.65).clamp(1.0, 5.5));
        let d_actions = self.gate.plan_draft_or_promote_with_rejections(
            &canon_2code, &surf, &competing, &[], step4_jump, self.regime_tag, DraftWriteMode::StageOnly,
        );
        if !d_actions.is_empty() {
            let bucket = self.total_slices.saturating_sub(1);
            self.push_scoped_actions(bucket, d_actions);
        }
    }

    fn execute_batch(mut self, half_life_ticks: u64) -> Vec<CommitUndoOps> {
        self.planned.sort_by_key(|it| (it.bucket_idx, it.is_scoped, it.slot_order, it.orig_idx));
        let (ordered_buckets, ordered_actions): (Vec<_>, Vec<_>) =
            self.planned.into_iter().map(|it| (it.bucket_idx, it.action)).unzip();
        let batch = LearningCommitBatch { advance_tick: true, actions: ordered_actions };
        let (_, mut per_action_undos) = self.engine.store.apply_learning_commit_batch_detailed(&batch, half_life_ticks);
        let mut slice_undo = vec![CommitUndoOps::default(); self.total_slices];
        for (bucket_idx, u_ops) in ordered_buckets.into_iter().zip(per_action_undos.iter_mut()) {
            if !u_ops.is_empty() {
                if let Some(dst) = slice_undo.get_mut(bucket_idx) { dst.extend_from(u_ops); }
            }
        }
        slice_undo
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

fn align_initial_base_surface_checked(
    base_spans: &[SpanDebug],
    base_ivs: &[Range<usize>],
    chosen_slice: &[SpanDebug],
    rk_start: usize,
    rk_end: usize,
) -> Option<String> {
    let b_lo = base_ivs.iter().position(|iv| iv.start == rk_start)?;
    let b_hi = base_ivs.iter().position(|iv| iv.end == rk_end)? + 1;
    if b_lo >= b_hi {
        return None;
    }
    let norm_concat = |spans: &[SpanDebug]| -> String {
        let mut out = String::new();
        for sp in spans {
            out.push_str(&normalize_bare_code(&sp.raw_code));
        }
        out
    };
    if norm_concat(&base_spans[b_lo..b_hi]) != norm_concat(chosen_slice) {
        return None;
    }
    Some(base_spans[b_lo..b_hi].iter().map(|sp| sp.surface.as_str()).collect())
}

fn project_pinned_patches_to_amends(
    patches: &[PinnedPatch],
    chosen_spans: &[SpanDebug],
    initial_base_spans: Option<&[SpanDebug]>,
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
    let base_ivs = initial_base_spans.map(compute_span_key_intervals);
    let align_initial_base_surface = |sr: &Range<usize>| -> Option<String> {
        let (base_spans, b_ivs) = (initial_base_spans?, base_ivs.as_ref()?);
        if sr.is_empty() || sr.end > chosen_ivs.len() {
            return None;
        }
        let (rk_start, rk_end) = (chosen_ivs[sr.start].start, chosen_ivs[sr.end - 1].end);
        align_initial_base_surface_checked(base_spans, b_ivs, &chosen_spans[sr.clone()], rk_start, rk_end)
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
        let Some((span_range, rej)) = align_patch_span_range(p, chosen_spans, &align_key_range) else { continue };
        let preferred: String = chosen_spans[span_range.clone()].iter().map(|sp| sp.surface.as_str()).collect();
        if preferred.is_empty() || rej.is_empty() || preferred == rej { continue; }
        items.push(ProjectedItem { span_range, rejected: rej.to_string(), preferred, score_gap: p.score_gap, aux_len: p.aux_len });
    }

    items.sort_by_key(|it| (it.span_range.start, it.span_range.end));
    let mut coalesced: Vec<ProjectedItem> = Vec::with_capacity(items.len());
    for it in items {
        let can_merge = coalesced.last().is_some_and(|prev| {
            let new_end = prev.span_range.end.max(it.span_range.end);
            it.span_range.start <= prev.span_range.end
                && (new_end - prev.span_range.start) <= 6
                && chosen_spans[prev.span_range.start..new_end]
                    .iter()
                    .all(|sp| is_cjk_tiger_span_kind(sp.kind) && single_cjk_char(&sp.surface).is_some())
        });
        if can_merge {
            if let Some(prev) = coalesced.last_mut() {
                let prev_end = prev.span_range.end;
                let new_end = prev_end.max(it.span_range.end);
                if new_end > prev_end {
                    let overlap = prev_end.saturating_sub(it.span_range.start);
                    let suffix_spans = new_end - prev_end;
                    let it_rej_chars: Vec<char> = it.rejected.chars().collect();
                    if it_rej_chars.len() == it.span_range.len() && overlap <= it_rej_chars.len() {
                        prev.rejected.extend(it_rej_chars[overlap..].iter());
                    } else {
                        let skip = it_rej_chars.len().saturating_sub(suffix_spans);
                        prev.rejected.extend(it_rej_chars[skip..].iter());
                    }
                }
                prev.span_range.end = new_end;
                prev.preferred = chosen_spans[prev.span_range.clone()]
                    .iter()
                    .map(|sp| sp.surface.as_str())
                    .collect();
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
    for mut it in coalesced {
        if let Some(base_rej) = align_initial_base_surface(&it.span_range) {
            if !base_rej.is_empty() {
                if base_rej == it.preferred {
                    continue;
                }
                it.rejected = base_rej;
            }
        }
        if it.preferred.is_empty() || it.rejected.is_empty() || it.preferred == it.rejected {
            continue;
        }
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
        if bare_code.is_empty() || (effective_scheme == InputScheme::Tiger && bare_code == "jx" && it.preferred == "您") {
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
        if sp_end <= seg_start {
            continue;
        }
        if cap_len.is_none() {
            if sp_start == seg_start && sp.kind == SpanKind::EngCap {
                cap_len = Some(slen);
                continue;
            }
            return None;
        }
        has_tail = true;
        if is_cjk_tiger_span_kind(sp.kind)
            || matches!(sp.kind, SpanKind::EngAuto | SpanKind::CustomPhrase | SpanKind::FastPhrase)
        {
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
            ' ' => KeyAction::Space,
            '\n' => KeyAction::Enter,
            '\u{0008}' | '⌫' => KeyAction::Backspace,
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
        return ParsedBuffer {
            raw_display: keys.clone(),
            literal_ascii: keys.clone(),
            segments: vec![LatticeSegment::Dual { keys }],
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
                if let Some(LatticeSegment::Cap { raw, .. }) = segments.last_mut() {
                    raw.push(c);
                } else {
                    let mut raw = String::with_capacity(16);
                    raw.push(c);
                    segments.push(LatticeSegment::Cap { raw, explicit_close: false });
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
                segments.push(LatticeSegment::Verbatim { raw: String::new(), is_open: true });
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
                if let Some(LatticeSegment::Dual { keys }) = segments.last_mut() {
                    keys.push(c);
                } else {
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
                        if keys.is_empty() {
                            segments.pop();
                        }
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
                if let Some(LatticeSegment::Ident { raw }) = segments.last_mut() {
                    raw.push(c);
                } else {
                    segments.push(LatticeSegment::Ident { raw: c.to_string() });
                }
                mode = InputMode::DualTrack;
            }
            InputAtom::OpenPinyinBacktick => {
                segments.push(LatticeSegment::Pinyin { raw: String::new(), is_open: true });
                mode = InputMode::ReverseLookup;
            }
            InputAtom::PinyinChar(c) => {
                if let Some(LatticeSegment::Pinyin { raw, .. }) = segments.last_mut() {
                    raw.push(c);
                } else {
                    segments.push(LatticeSegment::Pinyin { raw: c.to_string(), is_open: true });
                }
                mode = InputMode::ReverseLookup;
            }
            InputAtom::QuickSymStart(c) => {
                segments.push(LatticeSegment::Symbol { trigger: c.to_string() });
                mode = InputMode::QuickSymbol;
            }
            InputAtom::QuickSymChar(c) => {
                if let Some(LatticeSegment::Symbol { trigger }) = segments.last_mut() {
                    trigger.push(c);
                } else {
                    segments.push(LatticeSegment::Symbol { trigger: c.to_string() });
                }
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
                if !*is_open {
                    raw_display.push('\'');
                }
                literal_ascii.push_str(raw);
            }
            LatticeSegment::Ident { raw } => {
                raw_display.push_str(raw);
                literal_ascii.push_str(raw);
            }
            LatticeSegment::Cap { raw, explicit_close } => {
                raw_display.push_str(raw);
                if *explicit_close {
                    raw_display.push('\'');
                }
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
    if parsed.structural_mode == InputMode::CapSpan && !decoded.trailing_cap_active {
        InputMode::DualTrack
    } else {
        parsed.structural_mode
    }
}

#[inline]
fn atom_key_count(atom: InputAtom) -> usize {
    usize::from(matches!(
        atom,
        InputAtom::CapStart(_)
            | InputAtom::CapAppend(_)
            | InputAtom::VerbatimChar(_)
            | InputAtom::DualChar(_)
            | InputAtom::TailIdent { .. }
            | InputAtom::IdentChar(_)
            | InputAtom::PinyinChar(_)
            | InputAtom::QuickSymStart(_)
            | InputAtom::QuickSymChar(_)
    ))
}

#[inline]
fn is_closing_atom(atom: InputAtom) -> bool {
    matches!(atom, InputAtom::CloseCapQuote | InputAtom::CloseVerbatimQuote)
}

fn drop_leading_key_atoms(atoms: &mut Vec<InputAtom>, keys_to_drop: usize) {
    if keys_to_drop == 0 {
        return;
    }
    let (mut dropped_keys, mut cut) = (0usize, 0usize);
    while cut < atoms.len() && dropped_keys < keys_to_drop {
        dropped_keys += atom_key_count(atoms[cut]);
        cut += 1;
    }
    while cut < atoms.len() && is_closing_atom(atoms[cut]) {
        cut += 1;
    }
    atoms.drain(0..cut);
    for atom in atoms.iter_mut() {
        match *atom {
            InputAtom::CapAppend(c) if c.is_ascii_lowercase() => *atom = InputAtom::DualChar(c),
            InputAtom::CapAppend(c) if c.is_ascii_uppercase() => {
                *atom = InputAtom::CapStart(c);
                break;
            }
            _ => break,
        }
    }
}

fn delete_atom_key_interval(atoms: &mut Vec<InputAtom>, del_start: usize, del_end: usize) {
    if del_start >= del_end || atoms.is_empty() {
        return;
    }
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
                let new_tail_len = (pull_start..pos).filter(|&k| k < del_start || k >= del_end).count();
                kept.push(InputAtom::TailIdent { tail_len: new_tail_len, ch });
            }
            other => kept.push(other),
        }
    }
    let mut cleaned: Vec<InputAtom> = Vec::with_capacity(kept.len());
    let mut i = 0usize;
    while i < kept.len() {
        match kept[i] {
            InputAtom::OpenVerbatimQuote => {
                let mut j = i + 1;
                let mut has_body = false;
                while j < kept.len() && !matches!(kept[j], InputAtom::CloseVerbatimQuote) {
                    has_body |= matches!(kept[j], InputAtom::VerbatimChar(_));
                    j += 1;
                }
                let end = if j < kept.len() { j + 1 } else { j };
                if has_body {
                    cleaned.extend_from_slice(&kept[i..end]);
                }
                i = end;
            }
            InputAtom::CloseVerbatimQuote => i += 1,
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
    sentence: &str,
    enable_stem2: bool,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
    pack_overlay: &PackOverlay,
) -> String {
    #[derive(Clone)]
    enum HintPiece {
        Zh(char),
        Ascii(String),
        Space,
        Other(char),
    }

    let is_tok = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | ':');
    let (mut pieces, mut chars) = (Vec::new(), sentence.chars().peekable());
    while let Some(ch) = chars.next() {
        if is_cjk_char(ch) || dict.contains_char(ch) {
            pieces.push(HintPiece::Zh(ch));
        } else if is_tok(ch) {
            let mut tok = String::from(ch);
            while let Some(&nc) = chars.peek().filter(|&&nc| is_tok(nc)) {
                tok.push(nc);
                chars.next();
            }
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
            let (left_zh, left_en) = (
                matches!(filtered.last(), Some(HintPiece::Zh(_))),
                matches!(filtered.last(), Some(HintPiece::Ascii(_))),
            );
            let (right_zh, right_en) = (
                matches!(pieces.get(i + 1), Some(HintPiece::Zh(_))),
                matches!(pieces.get(i + 1), Some(HintPiece::Ascii(_))),
            );
            if (left_zh && right_en) || (left_en && right_zh) {
                continue;
            }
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
                    if let Some(c1) = dict.char_meta(*ch).and_then(|m| m.one_jian_code.as_deref()) {
                        out.push_str(c1);
                        continue;
                    }
                }
                match dict.optimal_sentence_code(*ch, enable_stem2) {
                    Some(code) => out.push_str(&code),
                    None => out.push(*ch),
                }
            }
            HintPiece::Ascii(tok) => {
                let first = tok.chars().next().unwrap_or(' ');
                if first.is_ascii_uppercase()
                    && tok.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
                {
                    out.push_str(tok);
                    if next_is_zh_or_lower {
                        out.push('\'');
                    }
                } else {
                    let bare_lower = tok.bytes().all(|b| b.is_ascii_lowercase()) && tok.len() >= 3 && {
                        pack_overlay.lookup_en(tok).or_else(|| lexicon.exact(tok)).is_some_and(|e| {
                            tok.len() >= 5
                                || (e.surface == *tok && (e.is_tech || tok.len() == 4))
                                || (e.surface.eq_ignore_ascii_case(tok) && e.surface != *tok)
                        })
                    };
                    if bare_lower {
                        out.push_str(tok);
                    } else {
                        out.push('\'');
                        out.push_str(tok);
                        out.push('\'');
                    }
                }
            }
            HintPiece::Space => out.push(' '),
            HintPiece::Other(c) => out.push(*c),
        }
    }
    out
}

#[inline]
fn normalize_raw_keys(s: &str) -> String {
    s.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_lowercase()).collect()
}
#[inline]
fn is_en_span_kind(kind: SpanKind) -> bool {
    matches!(kind, SpanKind::EngAuto | SpanKind::EngCap | SpanKind::EngVerbatim)
}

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
        && other_surface.eq_ignore_ascii_case(cur_surface)
        && other_surface != cur_surface;
    crosses_zh_en || changes_case
}

fn minimal_diverging_slice<'a, T>(
    chosen_spans: &[SpanDebug],
    other_items: &'a [T],
    chosen_key_len: impl Fn(&SpanDebug) -> usize,
    other_extract: impl Fn(&'a T) -> (usize, &'a str),
    require_full_other: bool,
    pangu_spacing: bool,
) -> Option<(String, String, String, usize, usize)> {
    let (mut chosen_iv, mut c_end) = (Vec::with_capacity(chosen_spans.len()), 0usize);
    for sp in chosen_spans {
        let len = chosen_key_len(sp);
        chosen_iv.push((c_end, c_end + len, sp));
        c_end += len;
    }
    if c_end == 0 {
        return None;
    }

    let (mut other_iv, mut o_end, mut o_hi_opt) = (Vec::with_capacity(other_items.len()), 0usize, None);
    for item in other_items {
        let (len, surf) = other_extract(item);
        other_iv.push((o_end, o_end + len, surf));
        o_end += len;
        if !require_full_other {
            if o_end == c_end {
                o_hi_opt = Some(other_iv.len());
                break;
            }
            if o_end > c_end {
                break;
            }
        }
    }
    let mut o_hi = if require_full_other {
        if o_end != c_end {
            return None;
        }
        other_iv.len()
    } else {
        o_hi_opt?
    };

    let (mut c_lo, mut o_lo, mut c_hi) = (0usize, 0usize, chosen_iv.len());
    while c_lo < c_hi && o_lo < o_hi {
        let ((cs, ce, csp), (os, oe, osurf)) = (chosen_iv[c_lo], other_iv[o_lo]);
        if cs == os && ce == oe && csp.surface == osurf {
            c_lo += 1;
            o_lo += 1;
        } else {
            break;
        }
    }
    if c_lo == c_hi && o_lo == o_hi {
        return None;
    }
    while c_hi > c_lo && o_hi > o_lo {
        let ((cs, ce, csp), (os, oe, osurf)) = (chosen_iv[c_hi - 1], other_iv[o_hi - 1]);
        if cs == os && ce == oe && csp.surface == osurf {
            c_hi -= 1;
            o_hi -= 1;
        } else {
            break;
        }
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
    use crate::neural::test_helpers::{build_deterministic_tgrnn03_for_chars, fusion_params};
    use crate::neural::TinyTransformerLm;

    const MINI_YAML: &str = "...\n人\t2289348\tjr\n仅\t92355\tjr\n写\t109315\twf\n个\t1485568\tjg\n服\t127960\tvz\n务\t178334\ths\n调\t121390\tsmg\n用\t607554\tty\n";
    const MINI_EN: &str = "rust\trust\t-7.6\t1\ncode\tcode\t-6.6\t1\n";
    const MINI_LM: &str = "U\t人\t-4.7\nU\t仅\t-6.0\nU\t写\t-7.3\nU\t个\t-5.1\nU\t服\t-7.1\nU\t务\t-6.9\nU\t调\t-7.2\nU\t用\t-5.9\nB\t写个\t-2.2\nB\t服务\t-1.0\nB\t调用\t-1.1\nW\t服务\t2.0\nW\t调用\t2.0\n";

    fn mini_engine() -> Engine { Engine::from_parts(MINI_YAML, MINI_EN, MINI_LM).unwrap() }

    fn mini_engine_with_neural(alpha: f32, chars: &[char], logits: &[(char, f32)]) -> Engine {
        let mut eng = mini_engine();
        let bytes = build_deterministic_tgrnn03_for_chars([fusion_params(alpha, 0.0, 20.0); 4], chars, logits);
        eng.set_neural(TinyTransformerLm::from_bytes(bytes).unwrap());
        eng
    }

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
        let fresh = Session::new(cfg).handle_sequence_fast(&engine, "wfjgvzhssmgty");
        assert!(snap.candidates[0].text == "写个服务调用" && snap.candidates[0].text == fresh.candidates[0].text && (snap.candidates[0].score - fresh.candidates[0].score).abs() < 1e-9);
    }

    #[test]
    fn test_candidate_paging_next_prev_bounds_and_selection() {
        let engine = mini_engine();
        let mut session = Session::new(DecodeConfig { page_size: 1, ..DecodeConfig::default() });
        let p0 = feed_chars(&mut session, &engine, "jr");
        assert!(p0.page_index == 0 && p0.total_pages >= 2 && p0.candidates[0].text == "人");
        let total_pages = p0.total_pages;
        assert_eq!(session.process_key(&engine, KeyAction::PagePrev).page_index, 0);
        let p1 = session.process_key(&engine, KeyAction::PageNext);
        assert_eq!((p1.page_index, p1.total_pages, p1.candidates[0].text.as_str()), (1, total_pages, "仅"));
        let mut last = p1;
        while last.page_index + 1 < total_pages { last = session.process_key(&engine, KeyAction::PageNext); }
        assert_eq!(session.process_key(&engine, KeyAction::PageNext).page_index, total_pages - 1);
        while session.page_index > 1 { session.process_key(&engine, KeyAction::PagePrev); }
        let c = session.process_key(&engine, KeyAction::SelectCandidate { index: 1 });
        assert_eq!((c.committed.as_deref(), c.page_index, c.total_pages, c.raw_display.as_str()), (Some("仅"), 0, 1, ""));
    }

    #[test]
    fn test_partial_prefix_commit_preserves_trailing_raw_keys() {
        let engine = mini_engine();
        let mut session = Session::new(DecodeConfig { page_size: 16, ..DecodeConfig::default() });
        let before = feed_chars(&mut session, &engine, "wfjg");
        let partial_idx = before.candidates.iter().position(|c| c.consumed_keys == 2 && c.text == "写").unwrap() + 1;
        let after = session.process_key(&engine, KeyAction::SelectCandidate { index: partial_idx });
        assert_eq!((after.committed.as_deref(), after.committed_history.as_str(), after.raw_display.as_str(), after.active_key_count, after.page_index, after.candidates[0].text.as_str()), (Some("写"), "写", "jg", 2, 0, "个"));
    }

    #[test]
    fn test_session_revision_two_phase_defer_refine_and_space_commit() {
        let engine = mini_engine_with_neural(1.0, &['人', '仅'], &[('仅', 8.0)]);
        let mut session = Session::new(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
        assert_eq!(session.revision(), 0);
        let s1 = session.process_key_with_options(&engine, KeyAction::Char { ch: 'j' }, false, None, None, true);
        let s2 = session.process_key_with_options(&engine, KeyAction::Char { ch: 'r' }, false, None, None, true);
        assert!(s1.revision == 1 && s1.neural_pending && s2.revision == 2 && s2.neural_pending && s2.candidates[0].text == "人" && !session.last_step_telemetry().0);
        let sec = session.process_key_with_options(&engine, KeyAction::Char { ch: 'x' }, true, None, None, true);
        assert!(sec.revision == 2 && !sec.neural_pending);

        let seq = AtomicU64::new(10);
        assert!(session.refine_pending_neural(&engine, None, Some(NeuralCancelToken::new(&seq, 9))).is_none());
        let refined = session.refine_pending_neural(&engine, None, Some(NeuralCancelToken::new(&seq, 10))).unwrap();
        assert!(refined.revision == 2 && !refined.neural_pending && refined.committed.is_none() && refined.candidates[0].text == "仅" && session.last_step_telemetry().0);

        let rst = session.reset(true, &engine);
        assert!(rst.revision == 3 && !rst.neural_pending);
        for ch in "jr".chars() { session.process_key_with_options(&engine, KeyAction::Char { ch }, false, None, None, true); }
        let commit = session.process_key_with_options(&engine, KeyAction::Space, false, None, None, true);
        assert!(!commit.neural_pending && commit.committed.as_deref() == Some("仅") && commit.revision > 5);
    }

    #[test]
    fn test_detached_refinement_rejects_stale_revision_and_cancelled_output() {
        let engine = mini_engine_with_neural(1.0, &['人', '仅'], &[('仅', 8.0)]);
        let mut session = Session::new(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
        let (generation, mut cache) = (AtomicU64::new(1), IncrementalDecodeCache::new());
        let token = NeuralCancelToken::new(&generation, 1);
        for ch in "jr".chars() { session.process_key_with_options(&engine, KeyAction::Char { ch }, false, None, None, true); }
        let input = session.capture_pending_neural_input(&engine).unwrap();
        session.process_key_with_options(&engine, KeyAction::Char { ch: 'j' }, false, None, None, true);
        let out = input.decode(&engine, None, token, &mut cache).unwrap();
        assert!(session.commit_refined_neural_output(&engine, &mut Some(out), token).is_none());
        let out2 = session.capture_pending_neural_input(&engine).unwrap().decode(&engine, None, token, &mut cache).unwrap();
        generation.store(2, std::sync::atomic::Ordering::Relaxed);
        assert!(session.commit_refined_neural_output(&engine, &mut Some(out2), token).is_none());
        let tok2 = NeuralCancelToken::new(&generation, 2);
        let out3 = session.capture_pending_neural_input(&engine).unwrap().decode(&engine, None, tok2, &mut cache).unwrap();
        let refined = session.commit_refined_neural_output(&engine, &mut Some(out3), tok2).unwrap();
        assert!(refined.revision == session.revision() && !refined.neural_pending);
    }

    #[test]
    fn test_p1_3_detached_refinement_rejects_out_of_band_store_pack_and_engine_revisions() {
        let mut engine = mini_engine_with_neural(0.05, &['写', '人', '仅'], &[]);
        let mut session = Session::new(DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() });
        for _ in 0..4 {
            let snap = feed_chars(&mut session, &engine, "wfjr");
            let idx = snap.candidates.iter().position(|c| c.text == "写仅").unwrap() + 1;
            session.handle_key(&engine, KeyAction::SelectCandidate { index: idx });
            session.reset(true, &engine);
        }
        let (generation, mut cache) = (AtomicU64::new(1), IncrementalDecodeCache::new());
        let token = NeuralCancelToken::new(&generation, 1);
        for ch in "wfjrwf".chars() { session.process_key_with_options(&engine, KeyAction::Char { ch }, false, None, None, true); }

        let out_store = session.capture_pending_neural_input(&engine).unwrap().decode(&engine, None, token, &mut cache).unwrap();
        assert_eq!(out_store.normal_decoded().unwrap().candidates[0].text, "写仅写");
        assert!(engine.forget_user_habit("仅").unwrap() > 0);
        engine.upsert_custom_phrase(tiger_types::UpsertPhraseRequest {
            id: None, code: "zz".into(), content: "测试".into(), comment: String::new(), sort_order: 1, enabled: true, input_scheme: None,
        }).unwrap();
        assert!(session.commit_refined_neural_output(&engine, &mut Some(out_store), token).is_none());

        let out_pack = session.capture_pending_neural_input(&engine).unwrap().decode(&engine, None, token, &mut cache).unwrap();
        engine.register_pack_from_tsv(r#"{"id":"dev","name":"Dev"}"#, Some("tokio\ttokio\t-5.0\t1\n"), None).unwrap();
        engine.set_enabled_packs(&["dev".to_string()]);
        assert!(session.commit_refined_neural_output(&engine, &mut Some(out_pack), token).is_none());

        let out_eng = session.capture_pending_neural_input(&engine).unwrap().decode(&engine, None, token, &mut cache).unwrap();
        engine.override_neural_params(Some(0.10), None, None);
        assert!(session.commit_refined_neural_output(&engine, &mut Some(out_eng), token).is_none());
        assert_eq!(session.handle_key(&engine, KeyAction::Space).committed.as_deref(), Some("写人写"));
    }

    #[test]
    fn test_p0_6_commit_stage2_never_preempted_by_cancelled_token() {
        let engine = mini_engine_with_neural(1.0, &['人', '仅'], &[('仅', 8.0)]);
        let cfg = DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() };
        let seq = AtomicU64::new(99);
        for (act, expected) in [
            (KeyAction::Space, "仅"), (KeyAction::Char { ch: '.' }, "仅。"),
            (KeyAction::Char { ch: ';' }, "仅；"), (KeyAction::SelectCandidate { index: 1 }, "仅"),
        ] {
            let mut s = Session::new(cfg.clone());
            for ch in "jr".chars() { s.process_key_with_options(&engine, KeyAction::Char { ch }, false, None, None, true); }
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
        let yaml = "...\n写\t500000\twf\n个\t500000\tjg\n用\t500000\tty\n在\t500000\tng\n记\t500000\tsv\n录\t500000\tjb\n做\t500000\tjf\n模\t500000\tlm\n型\t500000\tmq\n上\t500000\tyf\n的\t500000\tuni\n人\t500000\tjj\n";
        let en = "github\tGitHub\t-5.05\t1\npost\tpost\t-7.90\t0\nsafe\tsafe\t-9.43\t0\nghost\tghost\t-10.66\t0\nhome\thome\t-6.92\t0\ntail\ttail\t-10.92\t0\nbyte\tbyte\t-10.93\t0\nwind\twind\t-9.75\t0\nbase\tbase\t-9.21\t0\nface\tface\t-9.20\t0\nsql\tSQL\t-5.35\t1\nhuge\thuge\t-9.34\t0\nobserved\tobserved\t-10.25\t0\n";
        let engine = Engine::from_parts(yaml, en, "").unwrap();
        let type_seq = |seq: &str| { let mut s = Session::new(DecodeConfig::default()); let snap = feed_chars(&mut s, &engine, seq); (s, snap) };

        for (seq, exp, cap_raw) in [
            ("jftyObsidian'svjb", "做用 Obsidian 记录", "Obsidian"),
            ("jjHuggingFace'lmmq", "人 HuggingFace 模型", "HuggingFace"),
        ] {
            let (s, snap) = type_seq(seq);
            assert_eq!((snap.mode, snap.candidates[0].text.as_str()), (InputMode::DualTrack, exp));
            assert!(matches!(s.parsed_segments().as_slice(), [LatticeSegment::Dual { .. }, LatticeSegment::Cap { raw, explicit_close: true }, LatticeSegment::Dual { .. }] if raw == cap_raw));
        }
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
        for (seq, exp) in [("wfjgGitHub'1", "写个 GitHub"), ("wfjg'go'1", "写个 go")] {
            let snap = feed_chars(&mut Session::new(DecodeConfig::default()), &engine, seq);
            assert!(snap.committed.as_deref() == Some(exp) && snap.raw_display.is_empty());
        }
        let mut s3 = Session::new(DecodeConfig { page_size: 16, ..DecodeConfig::default() });
        let snap = feed_chars(&mut s3, &engine, "GitHubwfjg");
        let gh_idx = snap.candidates.iter().position(|c| c.text == "GitHub" && c.consumed_keys == 6).unwrap() + 1;
        let after = s3.handle_key(&engine, KeyAction::SelectCandidate { index: gh_idx });
        assert_eq!((after.committed.as_deref(), after.candidates[0].text.as_str()), (Some("GitHub"), "写个"));
        let after_semi = feed_chars(&mut Session::new(DecodeConfig::default()), &engine, "GitHubwf;jg");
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
        for (code, content) in [("/wt", "问题测试"), (";w", "问题")] {
            engine.upsert_custom_phrase(tiger_types::UpsertPhraseRequest { id: None, code: code.into(), content: content.into(), comment: String::new(), sort_order: 1, enabled: true, input_scheme: None }).unwrap();
        }
        let sym_snap = feed_chars(&mut Session::new(cfg.clone()), &engine, "/wt");
        assert_eq!((sym_snap.candidates[0].text.as_str(), sym_snap.preedit_segments[0].display.as_str()), ("問題測試", "/wt"));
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
        s_multi.handle_key(&engine, KeyAction::SelectCandidate { index: idx_custom });
        assert!(engine.store.query_span_delta_with_half_life_ticks(None, "wf", "代码库", cfg.habit_half_life_ticks) > 0.0);
        let bs1 = s_multi.handle_key(&engine, KeyAction::Backspace);
        assert!(bs1.committed_history == "代码" && engine.store.query_span_delta_with_half_life_ticks(None, "wf", "代码库", cfg.habit_half_life_ticks).abs() < 1e-6 && s_multi.pending_retype.is_none());

        let (e_once, e_ret) = (Engine::from_parts(yaml, "", "").unwrap(), Engine::from_parts(yaml, "", "").unwrap());
        let mut s_once = Session::new(cfg.clone());
        feed_chars(&mut s_once, &e_once, "wf");
        s_once.handle_key(&e_once, KeyAction::SelectCandidate { index: 2 });
        let mut s_ret = Session::new(cfg.clone());
        feed_chars(&mut s_ret, &e_ret, "wf");
        s_ret.handle_key(&e_ret, KeyAction::Space);
        s_ret.handle_key(&e_ret, KeyAction::Backspace);
        feed_chars(&mut s_ret, &e_ret, "wf");
        s_ret.handle_key(&e_ret, KeyAction::SelectCandidate { index: 2 });
        assert!((e_ret.store.paired_correction_delta_with_half_life_ticks("wf", "写", cfg.habit_half_life_ticks) - e_once.store.paired_correction_delta_with_half_life_ticks("wf", "写", cfg.habit_half_life_ticks)).abs() < 1e-6);
    }

    #[test]
    fn test_r3_p1_1_capspan_non_tech_resolution_eng_tail_and_fast_seq_parity() {
        let engine = Engine::from_parts(
            "...\n写\t500000\twf\n些\t100000\twf\n个\t500000\tjg\n用\t500000\tty\n上\t500000\tyf\n里\t500000\twb\n面\t500000\tsg\n",
            "github\tGitHub\t-5.05\t1\nrust\tRust\t-5.10\t1\nobsidian\tObsidian\t-8.50\t0\ngoogle\tgoogle\t-6.20\t0\n", "",
        ).unwrap();
        let type_seq = |seq: &str| { let mut s = Session::new(DecodeConfig::default()); let last = feed_chars(&mut s, &engine, seq); (s, last) };

        for (seq, exp, exp_v) in [("Obsidianwbsg'foo'", "Obsidian 里面 foo", "foo"), ("Googlewfjgtyyf'foo'", "Google 写个用上 foo", "foo"), ("GitHubyfrust'foo'", "GitHub 上 Rustfoo", "foo")] {
            let (s, snap) = type_seq(seq);
            assert_eq!(snap.candidates[0].text, exp);
            assert!(matches!(s.parsed_segments().as_slice(), [LatticeSegment::Cap { explicit_close: false, .. }, LatticeSegment::Verbatim { raw, is_open: false }] if raw == exp_v));
        }
        for (seq, exp, c1e, c2e) in [("ObsidianwbsgMyClass", "Obsidian 里面 MyClass", "Obsidianwbsg", "MyClass"), ("GitHubyfrustPR", "GitHub 上 RustPR", "GitHubyfrust", "PR")] {
            let (s, snap) = type_seq(seq);
            assert_eq!(snap.candidates[0].text, exp);
            assert!(matches!(s.parsed_segments().as_slice(), [LatticeSegment::Cap { raw: c1, explicit_close: false }, LatticeSegment::Cap { raw: c2, explicit_close: false }] if c1 == c1e && c2 == c2e));
        }
        for seq in ["GitHubwbsg'foo'", "GitHubwfMyClass", "GitHubwf;jg"] {
            let (_, k) = type_seq(seq);
            let f = Session::new(DecodeConfig::default()).handle_sequence_fast(&engine, seq);
            assert_eq!((&f.candidates[0].text, &f.raw_display, f.mode, &f.committed_history), (&k.candidates[0].text, &k.raw_display, k.mode, &k.committed_history));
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
        assert_eq!(feed_chars(&mut s2, &engine, "ux0").candidates[0].text, "第 0");
        assert!(matches!(s2.parsed_segments().as_slice(), [LatticeSegment::Dual { keys, .. }, LatticeSegment::Ident { raw: d }] if keys == "ux" && d == "0"));
    }

    #[test]
    fn test_backspace_trailing_punct_preserves_habit_until_span_deleted() {
        let engine = mini_engine();
        let cfg = DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() };
        let mut session = Session::new(cfg.clone());
        feed_chars(&mut session, &engine, "wfrust");
        assert_eq!(session.handle_key(&engine, KeyAction::Space).committed_history, "写 rust");
        for _ in 0..5 { session.handle_key(&engine, KeyAction::Backspace); }
        let committed = feed_chars(&mut session, &engine, "Rust;");
        assert_eq!((committed.committed.as_deref(), committed.committed_history.as_str()), (Some(" Rust；"), "写 Rust；"));
        let h0 = engine.store.query_span_delta_with_half_life_ticks(Some('写'), "Rust", "Rust", cfg.habit_half_life_ticks);
        let p0 = engine.store.paired_correction_delta_with_half_life_ticks("rust", "Rust", cfg.habit_half_life_ticks);
        assert!(h0 > 0.0 && p0 > 0.0);
        assert_eq!(session.handle_key(&engine, KeyAction::Backspace).committed_history, "写 Rust");
        assert!((engine.store.query_span_delta_with_half_life_ticks(Some('写'), "Rust", "Rust", cfg.habit_half_life_ticks) - h0).abs() < 1e-9);
        assert!((engine.store.paired_correction_delta_with_half_life_ticks("rust", "Rust", cfg.habit_half_life_ticks) - p0).abs() < 1e-9);
        assert_eq!(session.handle_key(&engine, KeyAction::Backspace).committed_history, "写 Rus");
        assert!(engine.store.query_span_delta_with_half_life_ticks(Some('写'), "Rust", "Rust", cfg.habit_half_life_ticks).abs() < 1e-9);
        assert!(engine.store.paired_correction_delta_with_half_life_ticks("rust", "Rust", cfg.habit_half_life_ticks).abs() < 1e-9);
    }

    #[test]
    fn test_passthrough_and_host_prev_char_preserve_history_quotes_and_retype() {
        let engine = mini_engine();
        let cfg = DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() };
        let mut session = Session::new(cfg.clone());
        assert_eq!(session.handle_key(&engine, KeyAction::Char { ch: '"' }).committed.as_deref(), Some("“"));
        feed_chars(&mut session, &engine, "wfjg");
        assert_eq!(session.handle_key(&engine, KeyAction::Space).committed.as_deref(), Some("写个"));
        for ch in " 3.14".chars() { session.note_passthrough_char(ch); }
        session.note_host_prev_char('4');
        assert_eq!(session.snapshot(&engine).committed_history, "“写个 3.14");
        assert_eq!(session.handle_key(&engine, KeyAction::Char { ch: '.' }).committed.as_deref(), Some("."));
        assert_eq!(session.handle_key(&engine, KeyAction::Char { ch: '"' }).committed.as_deref(), Some("”"));
        assert_eq!(session.snapshot(&engine).committed_history, "“写个 3.14.”");
        session.note_host_prev_char('9');
        assert_eq!(session.handle_key(&engine, KeyAction::Char { ch: ':' }).committed.as_deref(), Some(":"));

        let mut s_ret = Session::new(cfg);
        feed_chars(&mut s_ret, &engine, "jr");
        s_ret.handle_key(&engine, KeyAction::Space);
        s_ret.handle_key(&engine, KeyAction::Backspace);
        s_ret.note_host_prev_char('：');
        assert!(s_ret.pending_retype.is_some());
    }

    #[test]
    fn test_phase2a_dual_track_cache_separation_and_inject_joined_exact_cache() {
        let engine = mini_engine_with_neural(1.0, &['写', '人', '仅'], &[('仅', 8.0)]);
        let mut session = Session::new(DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() });
        let mut external_full = IncrementalDecodeCache::new();
        for ch in "wfj".chars() {
            assert!(session.process_key_with_external_full_cache(&engine, KeyAction::Char { ch }, false, None, None, true, true, None).neural_pending);
        }
        assert!(session.last_span_is_single_incomplete_tail() && session.fast_cache.has_cached_prefix() && !session.fast_cache.has_neural_scratch() && !session.decode_cache.has_cached_prefix() && !external_full.has_cached_prefix());
        let snap_r = session.process_key_with_external_full_cache(&engine, KeyAction::Char { ch: 'r' }, false, None, None, true, true, None);
        assert!(!session.last_span_is_single_incomplete_tail() && snap_r.candidates[0].text == "写人" && !session.fast_cache.has_neural_scratch());
        let s1_len = session.displayed_candidates.len();
        let (seq, tok) = (AtomicU64::new(1), NeuralCancelToken::new(&SKIP_NEURAL_SEQ, 1));
        let _ = seq;
        let out = session.capture_pending_neural_input(&engine).unwrap().decode(&engine, None, tok, &mut external_full).unwrap();
        let wrong = session.capture_pending_neural_input(&engine).unwrap().decode(&engine, None, tok, &mut external_full).unwrap();
        assert!(external_full.has_neural_scratch() && !session.inject_joined_exact_cache(wrong, snap_r.revision + 99, &engine));
        assert!(session.inject_joined_exact_cache(out, snap_r.revision, &engine) && session.displayed_candidates.len() == s1_len && session.displayed_candidates[0].text == "写人");
        let committed = session.process_key_with_external_full_cache(&engine, KeyAction::Space, false, None, None, false, true, Some(&mut external_full));
        assert!(committed.committed.as_deref() == Some("写仅") && !session.fast_cache.has_cached_prefix() && !external_full.has_cached_prefix() && external_full.has_neural_scratch());
        let _ = session.reset(true, &engine);
        assert!(!session.fast_cache.has_neural_scratch() && !session.decode_cache.has_neural_scratch());
    }

    #[test]
    fn test_phase2a_action_needs_unchanged_full_decode_boundaries() {
        let engine = mini_engine();
        let mut session = Session::new(DecodeConfig::default());
        let check = |s: &Session, acts: &[KeyAction], exp: bool| {
            for act in acts { assert_eq!(s.action_needs_unchanged_full_decode(act), exp, "mismatch for {act:?}"); }
        };
        let chars = |cs: &[char]| cs.iter().map(|&ch| KeyAction::Char { ch }).collect::<Vec<_>>();

        check(&session, &[KeyAction::Space, KeyAction::Char { ch: ' ' }, KeyAction::PageNext, KeyAction::PagePrev, KeyAction::SelectCandidate { index: 1 }, KeyAction::Char { ch: '.' }, KeyAction::Char { ch: '1' }], false);
        session.handle_key(&engine, KeyAction::Char { ch: ';' });
        assert_eq!(session.cached_mode, InputMode::QuickSymbol);
        check(&session, &[KeyAction::Space, KeyAction::Char { ch: '1' }, KeyAction::Char { ch: '.' }], false);

        session.reset(true, &engine);
        assert!(feed_chars(&mut session, &engine, "wfjr").candidates.len() >= 2);
        check(&session, &[KeyAction::Space, KeyAction::Char { ch: ' ' }, KeyAction::PageNext, KeyAction::PagePrev, KeyAction::SelectCandidate { index: 1 }, KeyAction::SelectCandidate { index: 2 }], true);
        check(&session, &chars(&['1', '2', '.', ',', ';']), true);
        check(&session, &[KeyAction::SelectCandidate { index: 0 }, KeyAction::Backspace, KeyAction::Escape, KeyAction::Enter], false);
        check(&session, &chars(&['0', '9', 'a', 'A', '\'']), false);

        for (seq, trues, falses) in [
            ("rust", &[' ', ','][..], &['2', '.', '-', '_', '/', ':'][..]),
            ("rust2", &[' '][..], &['.', '3'][..]),
            ("v0", &[][..], &['.'][..]),
            ("v0.", &[][..], &['2'][..]),
            ("v0.2", &[' ', ','][..], &[][..]),
            ("Rust", &[' ', ',', ';'][..], &['2', 'a', '_', '-', '.', '\''][..]),
            ("'", &[][..], &['\''][..]),
            ("'go", &[][..], &['.', ';', '\''][..]),
            ("wf'", &['\''][..], &[][..]),
            ("`", &[][..], &[';'][..]),
            ("`a", &[';'][..], &[][..]),
        ] {
            session.reset(true, &engine);
            feed_chars(&mut session, &engine, seq);
            check(&session, &chars(trues), true);
            check(&session, &chars(falses), false);
        }
    }

    #[test]
    fn test_p1_2_select_candidate_out_of_range_preserves_exact_cache() {
        let engine = mini_engine();
        let mut session = Session::new(DecodeConfig::default());
        assert!(!feed_chars(&mut session, &engine, "wfjr").candidates.is_empty());
        let parsed = parse_atoms(&session.atoms);
        let (_, pack_rev) = engine.packs.resolve_overlay(&session.config.enabled_packs, &engine.dict);
        let extras = ExtraScoringContext {
            live_entities: None, cancel_token: None, fast_preedit: false,
            fast_phrases: Some(&engine.fast_phrases), compound2_override: None, amend_constraints: &[],
        };
        let oob_idx = session.config.page_size.max(1) + 4;
        let oob = session.handle_key(&engine, KeyAction::SelectCandidate { index: oob_idx });
        assert!(oob.committed.is_none() && oob.last_event_note.contains("out of range"));
        assert!(session.decode_cache.lookup_exact_full(&parsed.segments, &session.committed_history, &session.config, &engine.store, pack_rev, engine.engine_revision(), &extras).is_some());

        let refined = session.decode_cache.snapshot_exact();
        session.decode_cache.clear();
        session.refined_exact_cache = Some(refined);
        let oob2 = session.handle_key(&engine, KeyAction::SelectCandidate { index: oob_idx });
        assert!(oob2.committed.is_none() && oob2.last_event_note.contains("out of range"));
        assert!(session.refined_exact_cache.as_ref().and_then(|c| c.lookup_exact_full(&parsed.segments, &session.committed_history, &session.config, &engine.store, pack_rev, engine.engine_revision(), &extras)).is_some());
        assert!(!session.decode_cache.has_cached_prefix());
    }

    #[test]
    fn test_task2a_overlapping_amend_patches_merge_and_initial_base_no_transient_reject() {
        let mk_sp = |rc: &str, sf: &str| SpanDebug {
            raw_code: rc.into(), surface: sf.into(), kind: SpanKind::Primary2, dict_rank: 1,
            lm_score: -5.0, tier_delta: 0.0, rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0,
            annotation: None, total_span_score: -5.0,
        };
        let initial_base = vec![
            mk_sp("wo", "我"), mk_sp("xd", "想"), mk_sp("ii", "吃"),
            mk_sp("ia", "差"), mk_sp("jw", "价"), mk_sp("xn", "新"), mk_sp("jr", "卷"),
        ];
        let chosen = vec![
            mk_sp("wo", "我"), mk_sp("xd", "想"), mk_sp("ii", "吃"),
            mk_sp("ia", "茶"), mk_sp("jw", "夹"), mk_sp("xn", "心"), mk_sp("jr", "卷"),
        ];
        let patches = vec![
            PinnedPatch {
                raw_key_range: 6..8,
                constraint: SpanAuxConstraint { raw_start: 6, raw_end: 8, kind: ConstraintKind::ExactSurface { surface: "茶".into() }, preserve_two_code_regime: true },
                original_rejected_surface: "差".into(),
                cascade_merge: Some(CascadeMergeInfo { merged_raw_range: 6..12, original_merged_rejected: "差价新".into() }),
                score_gap: Some(2.5),
                aux_len: 2,
            },
            PinnedPatch {
                raw_key_range: 8..10,
                constraint: SpanAuxConstraint { raw_start: 8, raw_end: 10, kind: ConstraintKind::ExactSurface { surface: "夹".into() }, preserve_two_code_regime: true },
                original_rejected_surface: "加".into(),
                cascade_merge: Some(CascadeMergeInfo { merged_raw_range: 8..14, original_merged_rejected: "加薪卷".into() }),
                score_gap: Some(3.1),
                aux_len: 2,
            },
        ];

        // With initial base spans: merges overlapping [3..6) + [4..7) -> [3..7) and rebuilds
        // rejected_surface = "差价新卷" (zero transient "加薪卷"!).
        let amends = project_pinned_patches_to_amends(&patches, &chosen, Some(&initial_base), InputScheme::MohuZrm, 0);
        assert_eq!(amends.len(), 1);
        assert_eq!(amends[0].span_range, 3..7);
        assert_eq!(amends[0].bare_code, "iajwxnjr");
        assert_eq!(amends[0].rejected_surface, "差价新卷");
        assert_eq!(amends[0].preferred_surface, "茶夹心卷");
        assert_eq!(amends[0].score_gap, Some(3.1));

        // Fallback without initial_base_spans still deduplicates overlapping rejected/preferred ranges!
        let amends_fb = project_pinned_patches_to_amends(&patches, &chosen, None, InputScheme::MohuZrm, 0);
        assert_eq!(amends_fb.len(), 1);
        assert_eq!((&amends_fb[0].span_range, amends_fb[0].rejected_surface.as_str(), amends_fb[0].preferred_surface.as_str()), (&(3..7), "差价新卷", "茶夹心卷"));

        // End-to-end Session Smart Amend (2 chained pins on MohuZrm `woxdiiiajwxnjr`):
        // Initial #1 = `我想吃差价新卷`, pin `茶` -> intermediate `我想吃茶加薪卷`, pin `夹` -> `我想吃茶夹心卷`.
        let mohu_yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "我\t900000\twopd\n想\t900000\txdmx\n吃\t900000\tiikq\n",
            "差\t800000\tiaag\n茶\t600000\tialj\n",
            "价\t800000\tjwrr\n加\t750000\tjwlk\n夹\t500000\tjwhh\n",
            "新\t800000\txnlj\n薪\t700000\txnlc\n心\t750000\txndd\n",
            "卷\t800000\tjrlj\n",
        );
        let mohu_lm = concat!(
            "U\t我\t-3.5\nU\t想\t-4.0\nU\t吃\t-4.5\nU\t差\t-4.5\nU\t茶\t-5.5\n",
            "U\t价\t-4.5\nU\t加\t-4.8\nU\t夹\t-6.5\nU\t新\t-4.5\nU\t薪\t-5.5\nU\t心\t-4.8\nU\t卷\t-6.5\n",
            "B\t我想\t-1.0\nB\t想吃\t-1.0\nB\t吃差\t-1.8\nB\t差价\t-0.8\nB\t价新\t-1.5\n",
            "B\t茶加\t-1.2\nB\t加薪\t-0.8\nB\t夹心\t-0.8\n",
            "W\t我想\t2.0\nW\t想吃\t2.0\nW\t差价\t2.5\nW\t加薪\t2.5\nW\t夹心\t2.0\n",
        );
        let eng = Engine::from_parts_for_scheme(mohu_yaml, "", mohu_lm, InputScheme::MohuZrm).unwrap();
        let cfg = DecodeConfig { input_scheme: InputScheme::MohuZrm, enable_smart_amend: true, enable_user_learning: true, ..DecodeConfig::default() };
        let mut sess = Session::new(cfg.clone());
        assert_eq!(feed_chars(&mut sess, &eng, "woxdiiiajwxnjr").candidates[0].text, "我想吃差价新卷");
        sess.handle_key(&eng, KeyAction::FocusAmendSpan { span_index: 3 });
        sess.handle_key(&eng, KeyAction::Char { ch: 'l' });
        let mid = sess.handle_key(&eng, KeyAction::Char { ch: 'j' });
        assert_eq!(mid.candidates[0].text, "我想吃茶加薪卷");
        sess.handle_key(&eng, KeyAction::FocusAmendSpan { span_index: 4 });
        sess.handle_key(&eng, KeyAction::Char { ch: 'h' });
        let after = sess.handle_key(&eng, KeyAction::Char { ch: 'h' });
        assert_eq!(after.candidates[0].text, "我想吃茶夹心卷");
        assert_eq!(sess.handle_key(&eng, KeyAction::Space).committed.as_deref(), Some("我想吃茶夹心卷"));

        let k4 = format!("{}iajwxnjr", tiger_store::MOHU_ZRM_CODE_PREFIX);
        let k3a = format!("{}iajwxn", tiger_store::MOHU_ZRM_CODE_PREFIX);
        let k3b = format!("{}jwxnjr", tiger_store::MOHU_ZRM_CODE_PREFIX);
        assert!(eng.store.lookup_personal_entities_with_half_life_ticks(&k4, 10_000).iter().any(|(s, _, _)| s == "茶夹心卷"));
        assert!(eng.store.lookup_personal_entities_with_half_life_ticks(&k3a, 10_000).is_empty(), "must not split into 3-char 茶夹心");
        assert!(eng.store.lookup_personal_entities_with_half_life_ticks(&k3b, 10_000).is_empty(), "must not split into 3-char 夹心卷");
        let sync = eng.export_sync_snapshot();
        assert!(sync.negative_feedback.iter().any(|nf| nf.raw_code == k4 && nf.rejected_surface == "差价新卷" && nf.preferred_surface == "茶夹心卷"));
        assert!(sync.negative_feedback.iter().all(|nf| nf.rejected_surface != "加薪卷"), "transient 加薪卷 must never enter negative_feedback");

        // Atomic Backspace rollback removes entity & negative feedback completely.
        for _ in 0..7 { sess.handle_key(&eng, KeyAction::Backspace); }
        assert!(eng.store.lookup_personal_entities_with_half_life_ticks(&k4, 10_000).is_empty());
        assert!(eng.export_sync_snapshot().negative_feedback.is_empty());
    }

    #[test]
    fn test_task2b_2c_tiger_cha_jia_xin_juan_retype_amend_override_and_single_lj_guard() {
        let yaml = concat!(
            "...\n",
            "花\t132739\tlj\n",
            "茶\t28769\tlje\n",
            "夹\t14544\thhb\n",
            "心\t546749\thx\n",
            "悦\t30000\thh\n",
            "卷\t20000\thhz\n",
            "你\t2000000\tjx\n",
            "您\t60000\tjxy\n",
        );
        let lm = concat!(
            "U\t花\t-4.0\nU\t茶\t-5.5\nU\t夹\t-5.0\nU\t心\t-4.0\nU\t悦\t-4.2\nU\t卷\t-6.0\nU\t你\t-3.5\nU\t您\t-5.5\n",
            "B\t夹心\t-1.2\nW\t夹心\t2.0\n",
        );
        let cfg = DecodeConfig { enable_smart_amend: true, enable_user_learning: true, ..DecodeConfig::default() };

        // A. Retype `ljhhhxhh` (`花夹心悦`) -> BS×4 -> `ljehhbhxhhz` (`茶夹心卷`) learns 4-char canonical 2-code `ljhhhxhh -> 茶夹心卷`,
        //    while keeping single `lj` strictly `#1 花`!
        let eng_ret = Engine::from_parts(yaml, "", lm).unwrap();
        let mut s_ret = Session::new(cfg.clone());
        assert_eq!(feed_chars(&mut s_ret, &eng_ret, "ljhhhxhh").candidates[0].text, "花夹心悦");
        s_ret.handle_key(&eng_ret, KeyAction::Space);
        for _ in 0..4 { s_ret.handle_key(&eng_ret, KeyAction::Backspace); }
        assert_eq!(feed_chars(&mut s_ret, &eng_ret, "ljehhbhxhhz").candidates[0].text, "茶夹心卷");
        s_ret.handle_key(&eng_ret, KeyAction::Space);
        assert!(eng_ret.store.lookup_personal_entities_with_half_life_ticks("ljhhhxhh", 10_000).iter().any(|(s, _, _)| s == "茶夹心卷"));
        assert_eq!(feed_chars(&mut Session::new(cfg.clone()), &eng_ret, "lj").candidates[0].text, "花");
        for _ in 0..4 { s_ret.handle_key(&eng_ret, KeyAction::Backspace); }
        assert!(eng_ret.store.lookup_personal_entities_with_half_life_ticks("ljhhhxhh", 10_000).is_empty());

        // B. Smart Amend on `ljhhhxhh`: pin `茶` at span 0 + `卷` at span 3 coalesces into ONE 4-char `ljhhhxhh -> 茶夹心卷`!
        let eng_am = Engine::from_parts(yaml, "", lm).unwrap();
        let mut s_am = Session::new(cfg.clone());
        assert_eq!(feed_chars(&mut s_am, &eng_am, "ljhhhxhh").candidates[0].text, "花夹心悦");
        s_am.handle_key(&eng_am, KeyAction::FocusAmendSpan { span_index: 0 });
        s_am.handle_key(&eng_am, KeyAction::Char { ch: 'e' });
        s_am.handle_key(&eng_am, KeyAction::SelectCandidate { index: 1 });
        s_am.handle_key(&eng_am, KeyAction::FocusAmendSpan { span_index: 3 });
        s_am.handle_key(&eng_am, KeyAction::Char { ch: 'z' });
        s_am.handle_key(&eng_am, KeyAction::SelectCandidate { index: 1 });
        assert_eq!(s_am.handle_key(&eng_am, KeyAction::Space).committed.as_deref(), Some("茶夹心卷"));
        assert!(eng_am.store.lookup_personal_entities_with_half_life_ticks("ljhhhxhh", 10_000).iter().any(|(s, _, _)| s == "茶夹心卷"));
        assert_eq!(feed_chars(&mut Session::new(cfg.clone()), &eng_am, "lj").candidates[0].text, "花");

        // C. Candidate override on mixed 3/2-code `ljehhbhxhh` selecting `茶夹心卷` writes canonical 2-code `ljhhhxhh -> 茶夹心卷`!
        let eng_ov = Engine::from_parts(yaml, "", lm).unwrap();
        let mut s_ov = Session::new(cfg.clone());
        let snap_ov = feed_chars(&mut s_ov, &eng_ov, "ljehhbhxhh");
        assert_eq!(snap_ov.candidates[0].text, "茶夹心悦");
        let idx = snap_ov.candidates.iter().position(|c| c.text == "茶夹心卷").unwrap();
        s_ov.handle_key(&eng_ov, KeyAction::SelectCandidate { index: idx + 1 });
        assert!(eng_ov.store.lookup_personal_entities_with_half_life_ticks("ljhhhxhh", 10_000).iter().any(|(s, _, _)| s == "茶夹心卷"));

        // D. `Tiger + jx + 您` iron guard still blocks even 4-char `jxhhhxhh -> 您夹心卷`!
        let eng_jx = Engine::from_parts(yaml, "", lm).unwrap();
        let mut s_jx = Session::new(cfg);
        feed_chars(&mut s_jx, &eng_jx, "jxhhhxhh");
        s_jx.handle_key(&eng_jx, KeyAction::Space);
        for _ in 0..4 { s_jx.handle_key(&eng_jx, KeyAction::Backspace); }
        assert_eq!(feed_chars(&mut s_jx, &eng_jx, "jxyhhbhxhhz").candidates[0].text, "您夹心卷");
        s_jx.handle_key(&eng_jx, KeyAction::Space);
        assert!(eng_jx.store.lookup_personal_entities_with_half_life_ticks("jxhhhxhh", 10_000).is_empty());
    }

    #[test]
    fn test_task2c_rule1_qidanwuyu_rule2_partial_tail_rule3_long_sentence_and_anti_hijack() {
        let yaml = concat!(
            "...\n",
            "丹\t90000\tmzt\n奇\t50000\tmzk\n霞\t90000\ttcm\n蛋\t50000\ttc\n",
            "物\t90000\tqne\n语\t90000\tsw\n",
            "抹\t90000\tmo\n茶\t90000\tia\n加\t90000\tjw\n夹\t50000\tjwa\n",
            "新\t90000\txn\n心\t50000\txna\n卷\t90000\tjr\n",
            "什\t90000\tui\n么\t90000\tme\n时\t90000\tui\n候\t90000\tho\n来\t90000\tlw\n看\t90000\tkj\n",
            "编\t90000\tbm\n辑\t90000\tji\n码\t90000\tma\n表\t90000\tbc\n马\t70000\tma\n标\t70000\tbc\n",
            "今\t90000\tjb\n天\t90000\ttm\n去\t90000\tqu\n买\t90000\tmw\n",
        );
        let lm = concat!(
            "U\t丹\t-4.5\nU\t奇\t-5.0\nU\t霞\t-4.5\nU\t蛋\t-5.0\nU\t物\t-4.0\nU\t语\t-4.0\n",
            "U\t抹\t-4.0\nU\t茶\t-4.0\nU\t加\t-4.0\nU\t夹\t-5.5\nU\t新\t-4.0\nU\t心\t-5.5\nU\t卷\t-7.5\n",
            "U\t什\t-4.0\nU\t么\t-4.0\nU\t时\t-4.0\nU\t候\t-4.0\nU\t来\t-4.0\nU\t看\t-4.0\n",
            "U\t编\t-4.0\nU\t辑\t-4.0\nU\t码\t-4.0\nU\t表\t-4.0\nU\t马\t-5.0\nU\t标\t-5.0\n",
            "U\t今\t-4.0\nU\t天\t-4.0\nU\t去\t-4.0\nU\t买\t-4.0\n",
            "B\t丹霞\t-1.5\nB\t奇蛋\t-2.5\nB\t物语\t-1.5\nB\t抹茶\t-1.0\nB\t加新\t-1.5\nB\t夹心\t-1.5\nB\t时候\t-1.0\n",
            "B\t编辑\t-1.0\nB\t码表\t-1.0\nB\t今天\t-1.0\nB\t去买\t-1.0\n",
            "W\t丹霞\t1.2\nW\t物语\t1.2\nW\t抹茶\t2.0\nW\t夹心\t1.5\nW\t编辑\t2.0\nW\t码表\t2.0\nW\t今天\t2.0\nW\t去买\t2.0\n",
        );
        let cfg = DecodeConfig { enable_smart_amend: true, enable_user_learning: true, page_size: 9, ..DecodeConfig::default() };

        // Rule 1: standalone `mztcqnsw` picking `奇蛋物语` writes 4-char entity `mztcqnsw -> 奇蛋物语` in 1 step!
        let eng1 = Engine::from_parts(yaml, "", lm).unwrap();
        let mut s1 = Session::new(cfg.clone());
        let snap1 = feed_chars(&mut s1, &eng1, "mztcqnsw");
        assert_eq!(snap1.candidates[0].text, "丹霞物语");
        let q_idx = snap1.candidates.iter().position(|c| c.text == "奇蛋物语").unwrap();
        assert_eq!(s1.handle_key(&eng1, KeyAction::SelectCandidate { index: q_idx + 1 }).committed.as_deref(), Some("奇蛋物语"));
        assert!(eng1.store.lookup_personal_entities_with_half_life_ticks("mztcqnsw", 10_000).iter().any(|(s, _, _)| s == "奇蛋物语"));
        assert_eq!(feed_chars(&mut Session::new(cfg.clone()), &eng1, "mztcqnsw").candidates[0].text, "奇蛋物语");
        for _ in 0..4 { s1.handle_key(&eng1, KeyAction::Backspace); }
        assert!(eng1.store.lookup_personal_entities_with_half_life_ticks("mztcqnsw", 10_000).is_empty());

        // Rule 2: `抹茶加新卷` <BS>×3 -> retype `夹心卷` absorbs right-adjacent isolated `卷` -> `jwxnjr -> 夹心卷`!
        let eng2 = Engine::from_parts(yaml, "", lm).unwrap();
        let mut s2 = Session::new(cfg.clone());
        assert_eq!(feed_chars(&mut s2, &eng2, "moiajwxnjr").candidates[0].text, "抹茶加新卷");
        s2.handle_key(&eng2, KeyAction::Space);
        for _ in 0..3 { s2.handle_key(&eng2, KeyAction::Backspace); }
        assert_eq!(feed_chars(&mut s2, &eng2, "jwaxnajr").candidates[0].text, "夹心卷");
        s2.handle_key(&eng2, KeyAction::Space);
        assert!(eng2.store.lookup_personal_entities_with_half_life_ticks("jwxnjr", 10_000).iter().any(|(s, _, _)| s == "夹心卷"));
        for _ in 0..3 { s2.handle_key(&eng2, KeyAction::Backspace); }
        assert!(eng2.store.lookup_personal_entities_with_half_life_ticks("jwxnjr", 10_000).is_empty());

        // Rule 3: 10-char `什么时候来看丹霞物语` Smart Amend `6..8` (`丹霞->奇蛋`) writes permanent `mztc->奇蛋`
        //         AND 1-hit `StageOnly` draft `mztcqnsw->奇蛋物语`, both atomically undoable on Backspace!
        let eng3 = Engine::from_parts(yaml, "", lm).unwrap();
        let mut s3 = Session::new(cfg.clone());
        assert_eq!(feed_chars(&mut s3, &eng3, "uimeuiholwkjmzktcqnsw").candidates[0].text, "什么时候来看奇蛋物语");
        s3.push_amend_correction(AmendCorrection {
            scheme: InputScheme::Tiger, bare_code: "mztc".into(), rejected_surface: "丹霞".into(),
            preferred_surface: "奇蛋".into(), span_range: 6..8, score_gap: Some(3.0), regime_tag: 0, aux_len: 1, left_cjk: None,
        });
        assert_eq!(s3.handle_key(&eng3, KeyAction::Space).committed.as_deref(), Some("什么时候来看奇蛋物语"));
        assert!(eng3.store.lookup_personal_entities_with_half_life_ticks("mztc", 10_000).iter().any(|(s, _, _)| s == "奇蛋"));
        assert!(eng3.store.has_active_draft_phrase("mztcqnsw", "奇蛋物语"), "Rule 3 must stage 4-char 1-hit draft");
        assert!(eng3.store.lookup_personal_entities_with_half_life_ticks("mztcqnsw", 10_000).is_empty(), "Rule 3 draft must not be promoted immediately");
        // Backspace×1 deletes `语` and atomically undoes the Rule 3 draft while preserving `奇蛋`.
        s3.handle_key(&eng3, KeyAction::Backspace);
        assert!(!eng3.store.has_active_draft_phrase("mztcqnsw", "奇蛋物语"));
        assert!(eng3.store.lookup_personal_entities_with_half_life_ticks("mztc", 10_000).iter().any(|(s, _, _)| s == "奇蛋"));
        // Backspace×2 more deletes `物` and `蛋`, atomically undoing `奇蛋` too.
        s3.handle_key(&eng3, KeyAction::Backspace);
        s3.handle_key(&eng3, KeyAction::Backspace);
        assert!(eng3.store.lookup_personal_entities_with_half_life_ticks("mztc", 10_000).is_empty());

        // Adversarial anti-hijack: `编辑码表 -> 编辑马标` and `今天去买码表 -> 今天去买马标` write ONLY `mabc -> 马标`!
        for (keys, pick, forbidden_code) in [
            ("bmjimabc", "编辑马标", "bmjimabc"),
            ("jbtmqumwmabc", "今天去买马标", "qumwmabc"),
        ] {
            let eng_ah = Engine::from_parts(yaml, "", lm).unwrap();
            let mut s_ah = Session::new(cfg.clone());
            let sn = feed_chars(&mut s_ah, &eng_ah, keys);
            let idx = sn.candidates.iter().position(|c| c.text == pick).unwrap();
            s_ah.handle_key(&eng_ah, KeyAction::SelectCandidate { index: idx + 1 });
            assert!(eng_ah.store.lookup_personal_entities_with_half_life_ticks("mabc", 10_000).iter().any(|(s, _, _)| s == "马标"));
            assert!(eng_ah.store.lookup_personal_entities_with_half_life_ticks(forbidden_code, 10_000).is_empty(), "must never absorb left words into {forbidden_code}");
        }
    }

    #[test]
    fn test_p1_2_amend_initial_base_spans_truncated_on_bs_raw_code_checked_and_cleared_on_locked_delete() {
        let mohu_yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "我\t900000\twopd\n想\t900000\txdmx\n吃\t900000\tiikq\n",
            "差\t800000\tiaag\n茶\t600000\tialj\n",
            "价\t800000\tjwrr\n加\t750000\tjwlk\n夹\t500000\tjwhh\n",
            "新\t800000\txnlj\n薪\t700000\txnlc\n心\t750000\txndd\n",
            "卷\t800000\tjrlj\n",
            "包\t800000\tbcaa\n",
        );
        let mohu_lm = concat!(
            "U\t我\t-3.5\nU\t想\t-4.0\nU\t吃\t-4.5\nU\t差\t-4.5\nU\t茶\t-5.5\n",
            "U\t价\t-4.5\nU\t加\t-4.8\nU\t夹\t-6.5\nU\t新\t-4.5\nU\t薪\t-5.5\nU\t心\t-4.8\nU\t卷\t-6.5\nU\t包\t-5.0\n",
            "B\t我想\t-1.0\nB\t想吃\t-1.0\nB\t吃差\t-1.8\nB\t差价\t-0.8\nB\t价新\t-1.5\n",
            "B\t茶加\t-1.2\nB\t加薪\t-0.8\nB\t夹心\t-0.8\n",
            "W\t我想\t2.0\nW\t想吃\t2.0\nW\t差价\t2.5\nW\t加薪\t2.5\nW\t夹心\t2.0\n",
        );
        let eng = Engine::from_parts_for_scheme(mohu_yaml, "", mohu_lm, InputScheme::MohuZrm).unwrap();
        let cfg = DecodeConfig { input_scheme: InputScheme::MohuZrm, enable_smart_amend: true, enable_user_learning: true, ..DecodeConfig::default() };

        // 1. Normal-mode Backspace truncates `amend_initial_base_spans` to surviving `new_total_keys`,
        //    so retyping different tail keys (`bc` instead of `jr`) never leaks stale `卷` as rejected_surface.
        let mut s = Session::new(cfg.clone());
        assert_eq!(feed_chars(&mut s, &eng, "woxdiiiajwxnjr").candidates[0].text, "我想吃差价新卷");
        s.handle_key(&eng, KeyAction::FocusAmendSpan { span_index: 3 });
        s.handle_key(&eng, KeyAction::Char { ch: 'l' });
        s.handle_key(&eng, KeyAction::SelectCandidate { index: 1 });
        assert_eq!(s.amend_initial_base_spans.as_ref().map(Vec::len), Some(7));
        s.handle_key(&eng, KeyAction::Backspace);
        assert_eq!(s.amend_initial_base_spans.as_ref().map(Vec::len), Some(6), "span ending past new_total_keys must be truncated");
        s.handle_key(&eng, KeyAction::Backspace);
        assert_eq!(s.amend_initial_base_spans.as_ref().map(Vec::len), Some(6));
        assert!(feed_chars(&mut s, &eng, "bc").candidates[0].text.ends_with('包'));
        s.handle_key(&eng, KeyAction::Space);
        assert!(
            eng.export_sync_snapshot().negative_feedback.iter().all(|nf| !nf.rejected_surface.contains('卷')),
            "stale pre-BS tail `卷` must never leak into negative_feedback after retyping `bc`"
        );

        // 2. Direct normalized raw_code check: mismatched raw_code over identical key range returns None.
        let mk_sp = |rc: &str, sf: &str| SpanDebug {
            raw_code: rc.into(), surface: sf.into(), kind: SpanKind::Primary2, dict_rank: 1,
            lm_score: -5.0, tier_delta: 0.0, rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0,
            annotation: None, total_span_score: -5.0,
        };
        let old_base = vec![mk_sp("ia", "差"), mk_sp("jw", "价"), mk_sp("jr", "卷")];
        let new_chosen = vec![mk_sp("ia", "茶"), mk_sp("jw", "夹"), mk_sp("bc", "包")];
        let base_ivs = compute_span_key_intervals(&old_base);
        assert_eq!(align_initial_base_surface_checked(&old_base, &base_ivs, &new_chosen[0..2], 0, 4).as_deref(), Some("差价"));
        assert_eq!(align_initial_base_surface_checked(&old_base, &base_ivs, &new_chosen[0..3], 0, 6), None);

        // 3. LockedFocus deleting the pinned span clears `amend_initial_base_spans` when `pinned_patches` empties.
        let mut s_del = Session::new(cfg);
        feed_chars(&mut s_del, &eng, "woxdiiiajwxnjr");
        s_del.handle_key(&eng, KeyAction::FocusAmendSpan { span_index: 3 });
        s_del.handle_key(&eng, KeyAction::Char { ch: 'l' });
        s_del.handle_key(&eng, KeyAction::Char { ch: 'j' });
        assert!(!s_del.pinned_patches.is_empty() && s_del.amend_initial_base_spans.is_some());
        s_del.handle_key(&eng, KeyAction::FocusAmendSpan { span_index: 3 });
        s_del.handle_key(&eng, KeyAction::Backspace);
        assert!(s_del.pinned_patches.is_empty());
        assert!(s_del.amend_initial_base_spans.is_none());
    }

    #[test]
    fn test_p1_3_cross_regime_synthetic_draft_promotion_respects_cross_regime_cap() {
        let dict_yaml = concat!(
            "...\n",
            "昨\t90000\tzf\n天\t90000\ttj\n看\t90000\tkj\n了\t90000\tle\n",
            "起\t80000\tmz\n奇\t10000\tmz\n",
            "淡\t80000\ttc\n蛋\t10000\ttc\n",
            "无\t80000\tqn\n物\t10000\tqn\n",
            "语\t80000\tsw\n",
        );
        let lm_tsv = concat!(
            "U\t昨\t-3.0\nU\t天\t-3.0\nU\t看\t-3.0\nU\t了\t-2.5\n",
            "U\t起\t-3.0\nU\t奇\t-9.0\nU\t淡\t-3.0\nU\t蛋\t-9.0\n",
            "U\t无\t-3.0\nU\t物\t-9.0\nU\t语\t-3.0\n",
            "B\t昨天\t-1.2\nB\t天看\t-1.5\nB\t看了\t-1.2\nB\t了起\t-1.5\nB\t起淡\t-1.5\nB\t淡无\t-1.5\nB\t无语\t-1.2\n",
            "W\t昨天\t2.5\nW\t看了\t2.5\nW\t无语\t2.5\n",
        );
        let cfg = DecodeConfig { enable_user_learning: true, beam_width: 4, ..DecodeConfig::default() };

        // A. Cross-regime synthesized embedded draft (staged under 5g+neural tag=23 with pending_jump=5.5,
        //    promoted under 3g 2-code tag=1): MUST enforce `CROSS_REGIME_JUMP_CAP_NATS` (<= 2.20)!
        let eng_cross = Engine::from_parts(dict_yaml, "", lm_tsv).unwrap();
        let remote_tag = tiger_store::encode_regime_tag(true, true, true, 2);
        let local_tag = engine_regime_tag(&eng_cross, true);
        assert_ne!(remote_tag, local_tag);
        eng_cross.store.apply_learning_commit_batch_detailed(
            &LearningCommitBatch {
                advance_tick: true,
                actions: vec![LearningBatchAction::DraftOrPromote {
                    raw_code: "mztcqnsw".into(),
                    surface: "奇蛋物语".into(),
                    jump_nats: Some(5.5),
                    regime_tag: remote_tag,
                    mode: tiger_store::DraftWriteMode::StageOnly,
                    dependent_rejections: Vec::new(),
                }],
            },
            10_000,
        );
        let mut s_cross = Session::new(cfg.clone());
        let snap_cross = feed_chars(&mut s_cross, &eng_cross, "zftjkjlemztcqnsw");
        assert_eq!(snap_cross.candidates[1].text, "昨天看了奇蛋物语");
        assert!(snap_cross.candidates[1].is_synthetic_draft && snap_cross.candidates[1].genuine_score.is_none());
        assert_eq!(
            s_cross.handle_key(&eng_cross, KeyAction::SelectCandidate { index: 2 }).committed.as_deref(),
            Some("昨天看了奇蛋物语")
        );
        let cross_w = eng_cross
            .store
            .lookup_personal_entities_with_half_life_ticks("mztcqnsw", 10_000)
            .into_iter()
            .find(|(s, _, _)| s == "奇蛋物语")
            .expect("cross-regime promoted entity")
            .1;
        assert!(
            cross_w <= tiger_store::CROSS_REGIME_JUMP_CAP_NATS + 1e-6,
            "cross-regime synthesized draft promotion bypassed CROSS_REGIME_JUMP_CAP_NATS ({}): got {cross_w}",
            tiger_store::CROSS_REGIME_JUMP_CAP_NATS
        );

        // B. Same-regime synthesized embedded draft (`draft.regime_tag == local_tag`) with `pending_jump=5.5`
        //    preserves full `staged_jump.max(2.2)` -> weight 6.500!
        let eng_same = Engine::from_parts(dict_yaml, "", lm_tsv).unwrap();
        eng_same.store.apply_learning_commit_batch_detailed(
            &LearningCommitBatch {
                advance_tick: true,
                actions: vec![LearningBatchAction::DraftOrPromote {
                    raw_code: "mztcqnsw".into(),
                    surface: "奇蛋物语".into(),
                    jump_nats: Some(5.5),
                    regime_tag: local_tag,
                    mode: tiger_store::DraftWriteMode::StageOnly,
                    dependent_rejections: Vec::new(),
                }],
            },
            10_000,
        );
        let mut s_same = Session::new(cfg);
        let snap_same = feed_chars(&mut s_same, &eng_same, "zftjkjlemztcqnsw");
        assert!(snap_same.candidates[1].is_synthetic_draft && snap_same.candidates[1].genuine_score.is_none());
        s_same.handle_key(&eng_same, KeyAction::SelectCandidate { index: 2 });
        let same_w = eng_same
            .store
            .lookup_personal_entities_with_half_life_ticks("mztcqnsw", 10_000)
            .into_iter()
            .find(|(s, _, _)| s == "奇蛋物语")
            .expect("same-regime promoted entity")
            .1;
        assert!((same_w - 6.5).abs() < 1e-6, "same-regime synthesized draft should preserve staged 5.5 -> weight 6.5, got {same_w}");

        // C. Defensive checks in `active_draft_pending_jump_at_offset`: hidden or already-confirmed returns None.
        assert_eq!(eng_same.store.active_draft_pending_jump_at_offset("mztcqnsw", "奇蛋物语", 0), None);
        eng_same.store.record_draft_or_promote_with_half_life_ticks("zftjkjle", "昨天看了", Some(3.0), 10_000);
        assert!(eng_same.store.active_draft_pending_jump_at_offset("zftjkjle", "昨天看了", 0).is_some());
        eng_same.store.hide_candidate(InputScheme::Tiger, Some("zftjkjle"), "昨天看了").unwrap();
        assert_eq!(eng_same.store.active_draft_pending_jump_at_offset("zftjkjle", "昨天看了", 0), None);
    }
}
