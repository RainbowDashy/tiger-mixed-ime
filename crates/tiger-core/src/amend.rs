#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::ops::Range;

use tiger_store::UserStore;
use tiger_types::{CandidateView, DecodeConfig, InputScheme, SpanDebug, SpanKind, TextDiffRange};

use crate::decoder::{
    append_with_pangu, bridge_fivegram_hist_pub, eval_cache_bonus_for_chars,
    init_fivegram_hist_from_seed, populate_context_cache_bigrams, push_ring, scheme_code_key,
    trailing_clause_cjk, BeamHasher,
};
use crate::dict::TigerDict;
use crate::fivegram::FivegramProbCache;
use crate::learning::{is_cjk_tiger_span_kind, single_cjk_char};
use crate::lm::{is_cjk_char, seed_context_from_history, ContextToken, ZhLm};
use crate::neural::{NeuralCancelToken, NeuralScratch};
use crate::packs::PackOverlay;

/// Kind of per-span anchoring constraint injected into the dual-track lattice decoder.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ConstraintKind {
    /// Require the constrained span to match `raw_code + aux_keys` in the active scheme dictionary.
    AuxPrefix { aux_keys: String, allow_rare: bool },
    /// Pin the constrained span to an exact simplified surface string.
    ExactSurface { surface: String },
}

/// Immutable raw-key-offset anchoring constraint preserved across full-sentence re-decodes
/// without splicing keys into the raw stream (keeps `two_code_pass` intact).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SpanAuxConstraint {
    pub raw_start: usize,
    pub raw_end: usize,
    pub kind: ConstraintKind,
    /// Preserves `two_code_pass` eligibility when this constraint was pinned during 2-code decoding.
    pub preserve_two_code_regime: bool,
}

const FNV_INIT: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const FX_MUL: u64 = 0x517c_c1b7_2722_0a95;

#[inline]
fn fx_step(h: u64, v: u64) -> u64 {
    (h.rotate_left(5) ^ v).wrapping_mul(FX_MUL)
}

#[inline]
fn fnv1a_str(s: &str) -> u64 {
    let mut h = FNV_INIT;
    for &b in s.as_bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
    }
    h
}

/// Stable cache fingerprint for `&[SpanAuxConstraint]`. Returns `0` when empty (zero hot-path cost).
pub(crate) fn amend_constraints_fingerprint(constraints: &[SpanAuxConstraint]) -> u64 {
    if constraints.is_empty() {
        return 0;
    }
    let mut order: Vec<usize> = (0..constraints.len()).collect();
    order.sort_unstable_by_key(|&i| (constraints[i].raw_start, constraints[i].raw_end));
    let mut h = fx_step(FNV_INIT, constraints.len() as u64);
    for idx in order {
        let c = &constraints[idx];
        h = fx_step(h, c.raw_start as u64);
        h = fx_step(h, c.raw_end as u64);
        h = fx_step(h, u64::from(c.preserve_two_code_regime));
        match &c.kind {
            ConstraintKind::AuxPrefix { aux_keys, allow_rare } => {
                h = fx_step(h, 1);
                h = fx_step(h, u64::from(*allow_rare));
                h = fx_step(fx_step(h, aux_keys.len() as u64), fnv1a_str(aux_keys));
            }
            ConstraintKind::ExactSurface { surface } => {
                h = fx_step(h, 2);
                h = fx_step(fx_step(h, surface.len() as u64), fnv1a_str(surface));
            }
        }
    }
    if h == 0 { 1 } else { h }
}

/// Compute contiguous raw-key intervals for each span in `spans`.
pub(crate) fn compute_span_key_intervals(spans: &[SpanDebug]) -> Vec<Range<usize>> {
    let mut out = Vec::with_capacity(spans.len());
    let mut cursor = 0usize;
    for sp in spans {
        let len = sp.raw_code.chars().count();
        out.push(cursor..cursor + len);
        cursor += len;
    }
    out
}

/// Returns `true` if `sp` is a 2..=4-key CJK span eligible for Plan-A / SlotEmpty / LockedFocus.
#[inline]
pub(crate) fn is_editable_cjk_span(sp: &SpanDebug) -> bool {
    is_cjk_tiger_span_kind(sp.kind)
        && sp.kind != SpanKind::Single1
        && (2..=4).contains(&sp.raw_code.len())
        && sp.raw_code.bytes().all(|b| b.is_ascii_lowercase())
        && single_cjk_char(&sp.surface).is_some()
}

/// Returns `true` if `sp` can accept `aux_len` additional auxiliary code key(s) (`raw_len + aux_len <= 4`).
#[inline]
pub(crate) fn can_accept_aux_keys(sp: &SpanDebug, aux_len: usize) -> bool {
    is_editable_cjk_span(sp) && (2..=3).contains(&sp.raw_code.len()) && sp.raw_code.len() + aux_len <= 4
}

/// Layer 0: Compute Unicode-scalar (`char`) index ranges in `cand_text` that differ from `base_text`.
pub(crate) fn compute_text_diff_ranges(base_text: &str, cand_text: &str) -> Vec<TextDiffRange> {
    if base_text == cand_text || cand_text.is_empty() {
        return Vec::new();
    }
    let a: Vec<char> = base_text.chars().collect();
    let b: Vec<char> = cand_text.chars().collect();
    let (m, n) = (a.len(), b.len());
    if n == 0 {
        return Vec::new();
    }
    if m == 0 {
        return vec![TextDiffRange { char_start: 0, char_end: n }];
    }

    if m == n {
        let mut ranges = Vec::new();
        let mut i = 0usize;
        while i < n {
            if a[i] != b[i] {
                let start = i;
                while i < n && a[i] != b[i] {
                    i += 1;
                }
                ranges.push(TextDiffRange { char_start: start, char_end: i });
            } else {
                i += 1;
            }
        }
        return ranges;
    }

    let mut prefix = 0usize;
    while prefix < m && prefix < n && a[prefix] == b[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < (m - prefix) && suffix < (n - prefix) && a[m - 1 - suffix] == b[n - 1 - suffix] {
        suffix += 1;
    }
    let a_mid = &a[prefix..m - suffix];
    let b_mid = &b[prefix..n - suffix];
    if b_mid.is_empty() {
        return Vec::new();
    }
    if a_mid.is_empty() {
        return vec![TextDiffRange { char_start: prefix, char_end: n - suffix }];
    }

    let (am, bn) = (a_mid.len(), b_mid.len());
    if am.saturating_mul(bn) > 4096 {
        return vec![TextDiffRange { char_start: prefix, char_end: n - suffix }];
    }

    let stride = bn + 1;
    let mut dp = vec![0u16; (am + 1) * stride];
    for i in (0..am).rev() {
        for j in (0..bn).rev() {
            dp[i * stride + j] = if a_mid[i] == b_mid[j] {
                dp[(i + 1) * stride + (j + 1)] + 1
            } else {
                dp[(i + 1) * stride + j].max(dp[i * stride + (j + 1)])
            };
        }
    }
    let mut matched_b = vec![false; bn];
    let (mut i, mut j) = (0usize, 0usize);
    while i < am && j < bn {
        if a_mid[i] == b_mid[j] {
            matched_b[j] = true;
            i += 1;
            j += 1;
        } else if dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)] {
            i += 1;
        } else {
            j += 1;
        }
    }

    let mut ranges = Vec::new();
    let mut k = 0usize;
    while k < bn {
        if !matched_b[k] {
            let start = prefix + k;
            while k < bn && !matched_b[k] {
                k += 1;
            }
            ranges.push(TextDiffRange { char_start: start, char_end: prefix + k });
        } else {
            k += 1;
        }
    }
    ranges
}

/// Populate `diff_ranges` for full-sentence candidates `#2..#N` relative to `#1`.
pub(crate) fn populate_candidate_diff_ranges(candidates: &mut [CandidateView], active_key_count: usize) {
    if candidates.is_empty() {
        return;
    }
    candidates[0].diff_ranges.clear();
    if candidates.len() < 2 || candidates[0].consumed_keys < active_key_count {
        for c in candidates.iter_mut().skip(1) {
            c.diff_ranges.clear();
        }
        return;
    }
    let base_text = candidates[0].text.clone();
    for cand in candidates.iter_mut().skip(1) {
        if cand.consumed_keys < active_key_count || is_non_amendable_candidate(cand) {
            cand.diff_ranges.clear();
        } else {
            cand.diff_ranges = compute_text_diff_ranges(&base_text, &cand.text);
        }
    }
}

#[inline]
fn is_non_amendable_candidate(c: &CandidateView) -> bool {
    c.spans.iter().any(|sp| {
        matches!(sp.kind, SpanKind::FastPhrase | SpanKind::QuickSymbol | SpanKind::PinyinLookup)
    })
}

/// Collect up to 24 full-sentence amendable candidates and their normalized softmax weights.
fn full_cands_with_softmax(candidates: &[CandidateView], active_key_count: usize) -> ([usize; 24], [f64; 24], usize) {
    let (mut indices, mut probs, mut len) = ([0usize; 24], [0.0f64; 24], 0usize);
    for (idx, c) in candidates.iter().enumerate() {
        if c.consumed_keys == active_key_count && !c.spans.is_empty() && !is_non_amendable_candidate(c) {
            indices[len] = idx;
            len += 1;
            if len >= 24 {
                break;
            }
        }
    }
    if len > 0 {
        let s0 = candidates[indices[0]].score;
        let mut sum_w = 0.0_f64;
        for k in 0..len {
            let w = (candidates[indices[k]].score - s0).exp();
            probs[k] = w;
            sum_w += w;
        }
        let inv = 1.0 / sum_w.max(1e-12);
        for p in &mut probs[..len] {
            *p *= inv;
        }
    }
    (indices, probs, len)
}

#[inline]
fn is_range_pinned(pinned_ranges: &[Range<usize>], start: usize, end: usize) -> bool {
    pinned_ranges.iter().any(|p| p.start < end && p.end > start)
}

/// Find the single CJK char at exact raw-key interval `[sp_start, sp_end)` inside `cand`.
#[inline]
fn cand_cjk_at_interval(cand: &CandidateView, sp_start: usize, sp_end: usize) -> Option<char> {
    let mut cur = 0usize;
    for csp in &cand.spans {
        let end = cur + csp.raw_code.chars().count();
        if cur == sp_start && end == sp_end {
            return single_cjk_char(&csp.surface);
        }
        if cur > sp_start {
            return None;
        }
        cur = end;
    }
    None
}

/// Per-span uncertainty summary computed by the Plan-A N-best confusion network.
#[derive(Debug, Clone)]
pub(crate) struct PlanASpanInfo {
    pub span_index: usize,
    pub disagreement: f64,
    pub confusion_alts: Vec<(char, f64)>,
    pub tie_break: f64,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PlanAResult {
    pub spans: Vec<PlanASpanInfo>,
    pub ranked_suspects: Vec<usize>,
}

impl PlanAResult {
    pub(crate) fn info_for_span(&self, span_index: usize) -> Option<&PlanASpanInfo> {
        self.spans.iter().find(|s| s.span_index == span_index)
    }

    pub(crate) fn disagreement_for_span(&self, span_index: usize) -> f64 {
        self.info_for_span(span_index).map_or(0.0, |s| s.disagreement)
    }
}

/// Ultra-fast steady-zone Plan-A uncertainty mask for normal typing (`< 2 us`, zero LM lookups).
pub(crate) fn compute_steady_zone_suspect_mask(
    candidates: &[CandidateView],
    active_key_count: usize,
    pinned_ranges: &[Range<usize>],
    scheme: InputScheme,
    warn_threshold: f64,
    tail_guard_keys: usize,
) -> Vec<u8> {
    let guard = tail_guard_keys.max(4);
    if active_key_count <= guard || candidates.len() < 2 {
        return Vec::new();
    }
    let (full_indices, probs, full_len) = full_cands_with_softmax(candidates, active_key_count);
    if full_len < 2 || full_indices[0] != 0 {
        return Vec::new();
    }
    let top1 = &candidates[0];
    let max_steady_end = active_key_count - guard;
    let mut mask = vec![0u8; top1.spans.len()];
    let mut cursor = 0usize;
    for (span_idx, sp) in top1.spans.iter().enumerate() {
        let sp_start = cursor;
        let sp_end = cursor + sp.raw_code.chars().count();
        cursor = sp_end;
        if sp_end > max_steady_end {
            break;
        }
        if !is_editable_cjk_span(sp) || is_range_pinned(pinned_ranges, sp_start, sp_end) {
            continue;
        }
        let Some(top1_ch) = single_cjk_char(&sp.surface) else { continue };
        let is_tiger_jx_ni = scheme == InputScheme::Tiger && sp.raw_code == "jx" && top1_ch == '你';
        let mut agree_prob = probs[0];
        for k in 1..full_len {
            if let Some(ch) = cand_cjk_at_interval(&candidates[full_indices[k]], sp_start, sp_end) {
                if ch == top1_ch || (is_tiger_jx_ni && ch == '您') {
                    agree_prob += probs[k];
                }
            }
        }
        if (1.0 - agree_prob).clamp(0.0, 1.0) >= warn_threshold {
            mask[span_idx] = 1;
        }
    }
    mask
}

/// Zero-overhead Plan-A N-best confusion network (`< 5 us`, reads `SpanDebug.lm_score + cs_delta` directly).
pub(crate) fn compute_plan_a_suspects(
    candidates: &[CandidateView],
    active_key_count: usize,
    pinned_ranges: &[Range<usize>],
    scheme: InputScheme,
) -> PlanAResult {
    let (full_indices, probs, full_len) = full_cands_with_softmax(candidates, active_key_count);
    if full_len == 0 {
        return PlanAResult::default();
    }
    let top1 = &candidates[full_indices[0]];
    let mut span_infos = Vec::new();
    let mut cursor = 0usize;

    for (span_idx, sp) in top1.spans.iter().enumerate() {
        let sp_start = cursor;
        let sp_end = cursor + sp.raw_code.chars().count();
        cursor = sp_end;
        if !is_editable_cjk_span(sp) || is_range_pinned(pinned_ranges, sp_start, sp_end) {
            continue;
        }
        let Some(top1_char) = single_cjk_char(&sp.surface) else { continue };
        let is_tiger_jx_ni = scheme == InputScheme::Tiger && sp.raw_code == "jx" && top1_char == '你';

        let mut votes: HashMap<char, f64> = HashMap::new();
        for k in 0..full_len {
            if let Some(ch) = cand_cjk_at_interval(&candidates[full_indices[k]], sp_start, sp_end) {
                let eff = if is_tiger_jx_ni && ch == '您' { '你' } else { ch };
                *votes.entry(eff).or_insert(0.0) += probs[k];
            }
        }

        let disagreement = (1.0 - votes.get(&top1_char).copied().unwrap_or(0.0)).clamp(0.0, 1.0);
        let mut confusion_alts: Vec<(char, f64)> = votes
            .into_iter()
            .filter(|&(ch, v)| ch != top1_char && v > 1e-6)
            .collect();
        confusion_alts.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let step_surprisal = -(sp.lm_score + sp.cs_delta);
        let derived_boost = if sp.kind == SpanKind::Stem2 || sp.tier_delta < 0.0 { 0.35 } else { 0.0 };
        let rank_boost = if sp.dict_rank > 1 { 0.12 * (sp.dict_rank as f64).ln() } else { 0.0 };
        span_infos.push(PlanASpanInfo {
            span_index: span_idx,
            disagreement,
            confusion_alts,
            tie_break: step_surprisal + derived_boost + rank_boost,
        });
    }

    let mut ranked: Vec<&PlanASpanInfo> = span_infos.iter().collect();
    ranked.sort_by(|a, b| {
        let da = if a.disagreement < 1e-6 { 0.0 } else { a.disagreement };
        let db = if b.disagreement < 1e-6 { 0.0 } else { b.disagreement };
        db.total_cmp(&da)
            .then_with(|| b.tie_break.total_cmp(&a.tie_break))
            .then_with(|| b.span_index.cmp(&a.span_index))
    });
    let ranked_suspects = ranked.into_iter().map(|s| s.span_index).collect();
    PlanAResult { spans: span_infos, ranked_suspects }
}

#[derive(Debug, Clone, Copy)]
struct SpanLmState {
    tokens: [ContextToken; 2],
    zh_tail: [char; 5],
    zh_tail_len: u8,
    fg_hist: [u32; 4],
    fg_hist_len: u8,
    prev_cjk: Option<char>,
}

/// Precomputed per-span LM state for O(1)-window local scoring of Plan-B and focused span edits.
struct LocalSentenceModel {
    span_chars: Vec<Option<char>>,
    run_bounds: Vec<(usize, usize)>,
    pre_states: Vec<SpanLmState>,
    base_step_scores: Vec<f64>,
    base_iso_penalties: Vec<f64>,
    base_eos_score: f64,
    base_cache_bonus: f64,
    ctx_bigrams: HashSet<(char, char), BuildHasherDefault<BeamHasher>>,
    has_trailing_tail: bool,
    has_fg: bool,
    has_history: bool,
}

#[inline]
fn score_cjk_step(
    ch: char,
    tokens: [ContextToken; 2],
    tail: &[char; 5],
    tail_len: u8,
    fg: &[u32; 4],
    fg_len: u8,
    has_fg: bool,
    dict: &TigerDict,
    lm: &ZhLm,
    overlay_opt: Option<&PackOverlay>,
    prob_cache: Option<&mut FivegramProbCache>,
) -> f64 {
    let lm_s = if has_fg {
        let h_slice = &fg[..fg_len as usize];
        match prob_cache {
            Some(pc) => lm.score_zh_5g_cached_detailed(ch, h_slice, tail, tail_len, true, overlay_opt, pc).total,
            None => lm.score_zh_5g_detailed(ch, h_slice, tail, tail_len, true, overlay_opt).total,
        }
    } else {
        lm.score_zh_char_detailed(ch, tokens[0], tokens[1], tail, tail_len, dict, overlay_opt).total
    };
    lm_s + lm.cross_right_bonus(tokens[1], ch)
}

impl LocalSentenceModel {
    fn build(
        spans: &[SpanDebug],
        model_history: &str,
        dict: &TigerDict,
        lm: &ZhLm,
        pack_overlay: &PackOverlay,
    ) -> Self {
        let n = spans.len();
        let has_fg = lm.has_fivegram();
        let has_history = !model_history.is_empty();
        let overlay_opt = (!pack_overlay.zh_phrases_short.is_empty()).then_some(pack_overlay);
        let (seed_tokens, seed_tail, seed_tail_len) = seed_context_from_history(model_history);
        let history_last_cjk = trailing_clause_cjk(model_history);
        let (mut cur_fg, mut cur_fg_len) = init_fivegram_hist_from_seed(seed_tokens, &seed_tail, seed_tail_len);
        let (mut cur_tokens, mut cur_tail, mut cur_tail_len) = (seed_tokens, seed_tail, seed_tail_len);

        let span_chars: Vec<Option<char>> = spans
            .iter()
            .map(|sp| is_cjk_tiger_span_kind(sp.kind).then(|| single_cjk_char(&sp.surface)).flatten())
            .collect();

        let mut run_bounds = vec![(0usize, 0usize); n];
        let mut idx = 0usize;
        while idx < n {
            if span_chars[idx].is_some() {
                let start = idx;
                while idx < n && span_chars[idx].is_some() {
                    idx += 1;
                }
                for slot in &mut run_bounds[start..idx] {
                    *slot = (start, idx);
                }
            } else {
                run_bounds[idx] = (idx, idx + 1);
                idx += 1;
            }
        }

        let mut pre_states = Vec::with_capacity(n + 1);
        let mut base_step_scores = vec![0.0_f64; n];
        let step_en = |tokens: &mut [ContextToken; 2], tail: &mut [char; 5], tlen: &mut u8, fg: &mut [u32; 4], fglen: &mut u8| {
            *tokens = if tokens[1] == ContextToken::En { [tokens[0], ContextToken::En] } else { [tokens[1], ContextToken::En] };
            *tail = ['\0'; 5];
            *tlen = 0;
            (*fg, *fglen) = bridge_fivegram_hist_pub(fg, *fglen);
        };

        for (i, sp) in spans.iter().enumerate() {
            let prev_cjk = match cur_tokens[1] {
                ContextToken::Zh(c) => Some(c),
                _ if i == 0 => history_last_cjk,
                _ => None,
            };
            pre_states.push(SpanLmState {
                tokens: cur_tokens, zh_tail: cur_tail, zh_tail_len: cur_tail_len,
                fg_hist: cur_fg, fg_hist_len: cur_fg_len, prev_cjk,
            });
            if let Some(ch) = span_chars[i] {
                base_step_scores[i] = score_cjk_step(
                    ch, cur_tokens, &cur_tail, cur_tail_len, &cur_fg, cur_fg_len,
                    has_fg, dict, lm, overlay_opt, None,
                );
                cur_tokens = [cur_tokens[1], ContextToken::Zh(ch)];
                (cur_tail, cur_tail_len) = push_ring(&cur_tail, cur_tail_len, ch);
                (cur_fg, cur_fg_len) = push_ring(&cur_fg, cur_fg_len, ch as u32);
            } else if matches!(sp.kind, SpanKind::EngAuto | SpanKind::EngCap | SpanKind::EngVerbatim) {
                step_en(&mut cur_tokens, &mut cur_tail, &mut cur_tail_len, &mut cur_fg, &mut cur_fg_len);
            } else if sp.kind != SpanKind::IncompleteTail {
                let mut any_cjk = false;
                for ch in sp.surface.chars().filter(|&c| is_cjk_char(c)) {
                    any_cjk = true;
                    cur_tokens = [cur_tokens[1], ContextToken::Zh(ch)];
                    (cur_tail, cur_tail_len) = push_ring(&cur_tail, cur_tail_len, ch);
                    (cur_fg, cur_fg_len) = push_ring(&cur_fg, cur_fg_len, ch as u32);
                }
                if !any_cjk && sp.surface.chars().any(|c| c.is_ascii_alphanumeric()) {
                    step_en(&mut cur_tokens, &mut cur_tail, &mut cur_tail_len, &mut cur_fg, &mut cur_fg_len);
                }
            }
        }
        pre_states.push(SpanLmState {
            tokens: cur_tokens, zh_tail: cur_tail, zh_tail_len: cur_tail_len,
            fg_hist: cur_fg, fg_hist_len: cur_fg_len,
            prev_cjk: match cur_tokens[1] { ContextToken::Zh(c) => Some(c), _ => None },
        });

        let has_trailing_tail = spans.last().is_some_and(|sp| sp.kind == SpanKind::IncompleteTail);
        let mut base_iso_penalties = vec![0.0_f64; n];
        if n >= 2 {
            for i in 0..n {
                if let Some(ch) = span_chars[i] {
                    let l = (i > 0).then(|| span_chars[i - 1]).flatten();
                    let r = (i + 1 < n).then(|| span_chars[i + 1]).flatten();
                    base_iso_penalties[i] = if has_fg {
                        lm.char_isolation_penalty_5g(ch, l, r)
                    } else {
                        lm.char_isolation_penalty_3g(l, ch, r, dict)
                    };
                }
            }
        }

        let base_eos_score = if !has_trailing_tail && n > 0 {
            span_chars[n - 1].map_or(0.0, |last_ch| {
                if has_fg && (n >= 2 || has_history) {
                    let st = &pre_states[n];
                    0.65 * lm.eos_ln_prob_5g(&st.fg_hist[..st.fg_hist_len as usize])
                } else if !has_fg && n >= 2 {
                    0.45 * lm.eos_ln_prob_3g(last_ch, dict)
                } else {
                    0.0
                }
            })
        } else {
            0.0
        };

        let mut ctx_bigrams = HashSet::default();
        if !model_history.is_empty() {
            populate_context_cache_bigrams(model_history, &mut ctx_bigrams);
        }
        let base_cache_bonus = eval_cache_bonus_for_chars(span_chars.iter().copied(), &ctx_bigrams);

        Self {
            span_chars, run_bounds, pre_states, base_step_scores, base_iso_penalties,
            base_eos_score, base_cache_bonus, ctx_bigrams, has_trailing_tail, has_fg, has_history,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_local_delta(
        &self,
        spans: &[SpanDebug],
        edits: &[(usize, char)],
        config: &DecodeConfig,
        scheme: InputScheme,
        dict: &TigerDict,
        lm: &ZhLm,
        store: &UserStore,
        pack_overlay: &PackOverlay,
        prob_cache: &mut Option<FivegramProbCache>,
    ) -> f64 {
        if edits.is_empty() {
            return 0.0;
        }
        let n = spans.len();
        let lo = edits.iter().map(|&(i, _)| i).min().unwrap();
        let hi = edits.iter().map(|&(i, _)| i).max().unwrap();
        let (run_start, run_end) = self.run_bounds[lo];
        let overlay_opt = (!pack_overlay.zh_phrases_short.is_empty()).then_some(pack_overlay);
        let char_at = |idx: usize| -> Option<char> {
            edits.iter().find_map(|&(ei, ec)| (ei == idx).then_some(ec)).or(self.span_chars[idx])
        };

        let win_end = (hi + 6).min(run_end);
        let st0 = self.pre_states[lo];
        let (mut cur_tokens, mut cur_tail, mut cur_tail_len) = (st0.tokens, st0.zh_tail, st0.zh_tail_len);
        let (mut cur_fg, mut cur_fg_len) = (st0.fg_hist, st0.fg_hist_len);
        let mut delta = 0.0_f64;

        for j in lo..win_end {
            let Some(ch) = char_at(j) else { break };
            let new_step = score_cjk_step(
                ch, cur_tokens, &cur_tail, cur_tail_len, &cur_fg, cur_fg_len,
                self.has_fg, dict, lm, overlay_opt, prob_cache.as_mut(),
            );
            delta += new_step - self.base_step_scores[j];
            cur_tokens = [cur_tokens[1], ContextToken::Zh(ch)];
            (cur_tail, cur_tail_len) = push_ring(&cur_tail, cur_tail_len, ch);
            (cur_fg, cur_fg_len) = push_ring(&cur_fg, cur_fg_len, ch as u32);
        }

        if n >= 2 {
            for j in lo.saturating_sub(1).max(run_start)..(hi + 2).min(run_end) {
                if let Some(ch) = char_at(j) {
                    let l = (j > 0).then(|| char_at(j - 1)).flatten();
                    let r = (j + 1 < n).then(|| char_at(j + 1)).flatten();
                    let new_iso = if self.has_fg {
                        lm.char_isolation_penalty_5g(ch, l, r)
                    } else {
                        lm.char_isolation_penalty_3g(l, ch, r, dict)
                    };
                    delta -= new_iso - self.base_iso_penalties[j];
                }
            }
        }

        if !self.has_trailing_tail && run_end == n && hi >= run_end.saturating_sub(4) {
            if self.has_fg && (n >= 2 || self.has_history) {
                let h_slice = &cur_fg[..cur_fg_len as usize];
                let new_eos = match prob_cache.as_mut() {
                    Some(pc) => 0.65 * lm.eos_ln_prob_5g_cached(h_slice, pc),
                    None => 0.65 * lm.eos_ln_prob_5g(h_slice),
                };
                delta += new_eos - self.base_eos_score;
            } else if !self.has_fg && n >= 2 && hi == n - 1 {
                if let Some(last_ch) = char_at(n - 1) {
                    delta += 0.45 * lm.eos_ln_prob_3g(last_ch, dict) - self.base_eos_score;
                }
            }
        }

        if !self.ctx_bigrams.is_empty() {
            let new_cache = eval_cache_bonus_for_chars((0..n).map(&char_at), &self.ctx_bigrams);
            delta += new_cache - self.base_cache_bonus;
        }

        if config.enable_user_learning && store.has_learning_state() {
            let (hl, scale) = (config.habit_half_life_ticks, config.user_learning_scale);
            let mut ch_buf = [0u8; 4];
            let mut query_u = |prev: Option<char>, key: &str, ch: char| -> f64 {
                let s = ch.encode_utf8(&mut ch_buf);
                (scale
                    * (store.query_span_delta_with_half_life_ticks(prev, key, s, hl)
                        + store.paired_correction_delta_with_half_life_ticks(key, s, hl)
                        + prev.map_or(0.0, |pc| store.query_bigram_bonus_for_scheme_with_half_life_ticks(scheme, pc, ch, hl))))
                .min(1.0)
            };
            for j in lo..(hi + 2).min(run_end) {
                let (Some(old_ch), Some(new_ch)) = (self.span_chars[j], char_at(j)) else { continue };
                let old_prev = if j > run_start { self.span_chars[j - 1] } else { self.pre_states[j].prev_cjk };
                let new_prev = if j > run_start { char_at(j - 1) } else { self.pre_states[j].prev_cjk };
                if old_ch == new_ch && old_prev == new_prev {
                    continue;
                }
                let key = scheme_code_key(scheme, &spans[j].raw_code);
                delta += query_u(new_prev, &key, new_ch) - query_u(old_prev, &key, old_ch);
            }
        }
        delta
    }
}

/// Candidate produced by Plan-B global auxiliary-code teleportation search.
#[derive(Debug, Clone)]
pub(crate) struct PlanBCandidate {
    pub span_index: usize,
    pub raw_range: Range<usize>,
    pub target_char: char,
    pub cascade_neighbor: Option<(usize, char)>,
    pub text: String,
    pub delta_lm: f64,
    pub prefilter_score: f64,
    pub final_score: f64,
    pub entry_weight: u64,
    pub is_cascade: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct PlanBSearchOutput {
    pub total_active_matches: usize,
    pub shortlist: Vec<PlanBCandidate>,
    pub base_text: String,
}

#[inline]
pub(crate) fn plan_b_shortlist_cap(scheme: InputScheme, aux_len: usize) -> usize {
    match (scheme, aux_len) {
        (InputScheme::Tiger, 1) => 8,
        (InputScheme::Tiger, _) => 4,
        (InputScheme::MohuZrm, 1) => 12,
        (InputScheme::MohuZrm, _) => 6,
    }
}

pub(crate) fn render_modified_sentence(spans: &[SpanDebug], edits: &[(usize, char)], pangu_spacing: bool) -> String {
    let mut out = String::with_capacity(spans.len() * 4);
    let mut ch_buf = [0u8; 4];
    for (idx, sp) in spans.iter().enumerate() {
        let piece: &str = match edits.iter().find(|&&(ei, _)| ei == idx) {
            Some(&(_, ch)) => ch.encode_utf8(&mut ch_buf),
            None => sp.surface.as_str(),
        };
        append_with_pangu(&mut out, piece, pangu_spacing);
    }
    out
}

/// Zero-alloc single-char Hide check for inner amend search loops.
#[inline]
fn is_amend_char_hidden_fast(
    store: &UserStore,
    scheme: InputScheme,
    base_spans: &[SpanDebug],
    edits: &[(usize, char)],
    aux_override: Option<(usize, &str)>,
) -> bool {
    let mut ch_buf = [0u8; 4];
    for &(idx, ch) in edits {
        let Some(sp) = base_spans.get(idx) else { continue };
        let canon_s = crate::filter::convert_char_t2s(ch).encode_utf8(&mut ch_buf);
        if !sp.raw_code.is_empty() && store.is_candidate_hidden(scheme, &sp.raw_code, canon_s) {
            return true;
        }
        if let Some((ov_idx, full_code)) = aux_override {
            if ov_idx == idx
                && !full_code.is_empty()
                && full_code != sp.raw_code
                && store.is_candidate_hidden(scheme, full_code, canon_s)
            {
                return true;
            }
        }
    }
    false
}

/// Full Hide check (single-char fast path + utterance/sub-phrase/Mohu global wildcard).
pub(crate) fn is_amend_replacement_hidden(
    store: &UserStore,
    scheme: InputScheme,
    base_spans: &[SpanDebug],
    edits: &[(usize, char)],
    aux_override: Option<(usize, &str)>,
    pangu_spacing: bool,
) -> bool {
    if !store.has_candidate_overrides() || edits.is_empty() {
        return false;
    }
    if is_amend_char_hidden_fast(store, scheme, base_spans, edits, aux_override) {
        return true;
    }
    let rendered = render_modified_sentence(base_spans, edits, pangu_spacing);
    let canon_rendered = crate::filter::traditional_to_simplified_cow(&rendered);
    let mut canon_spans: Vec<(&str, std::borrow::Cow<'_, str>)> = Vec::with_capacity(base_spans.len());
    let mut all_code = String::new();
    let mut all_have_code = !base_spans.is_empty();
    for (i, sp) in base_spans.iter().enumerate() {
        if sp.raw_code.is_empty() {
            all_have_code = false;
        } else {
            all_code.push_str(&sp.raw_code);
        }
        let surf = if let Some(&(_, ch)) = edits.iter().find(|&&(ei, _)| ei == i) {
            std::borrow::Cow::Owned(crate::filter::convert_char_t2s(ch).to_string())
        } else {
            crate::filter::traditional_to_simplified_cow(&sp.surface)
        };
        canon_spans.push((sp.raw_code.as_str(), surf));
    }
    let span_refs: Vec<(&str, &str)> = canon_spans.iter().map(|(rc, sf)| (*rc, sf.as_ref())).collect();
    store.is_utterance_hidden(
        scheme,
        all_have_code.then_some(all_code.as_str()),
        canon_rendered.as_ref(),
        &span_refs,
        pangu_spacing,
    )
}

/// Stage-1 Plan-B global auxiliary-code search (`< 0.15 ms` via local CJK-run window deltas).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_b_stage1_search(
    top1: &CandidateView,
    aux_keys: &str,
    pinned_ranges: &[Range<usize>],
    plan_a: &PlanAResult,
    config: &DecodeConfig,
    scheme: InputScheme,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    model_history: &str,
    pack_overlay: &PackOverlay,
    is_two_code: bool,
) -> PlanBSearchOutput {
    let base_text = render_modified_sentence(&top1.spans, &[], config.pangu_spacing);
    let aux_len = aux_keys.len();
    if !(1..=2).contains(&aux_len) || !aux_keys.bytes().all(|b| b.is_ascii_lowercase()) {
        return PlanBSearchOutput { total_active_matches: 0, shortlist: Vec::new(), base_text };
    }

    let intervals = compute_span_key_intervals(&top1.spans);
    let local_model = LocalSentenceModel::build(&top1.spans, model_history, dict, lm, pack_overlay);
    let mut prob_cache = lm.has_fivegram().then(|| FivegramProbCache::with_capacity(512));
    let mut entries_buf = Vec::with_capacity(32);
    let mut nb_buf = Vec::with_capacity(32);
    let has_overrides = store.has_candidate_overrides();

    const W_NB_S1: f64 = 1.5;
    const CASCADE_PEN: f64 = -0.6;
    let rp_scale = |len: usize| match (scheme, len) {
        (InputScheme::MohuZrm, 2) => 1.0,
        (InputScheme::MohuZrm, 3) => 0.5,
        (InputScheme::MohuZrm, _) => 0.25,
        _ => 0.0,
    };

    let mut total_active_matches = 0usize;
    let mut raw_cands: Vec<PlanBCandidate> = Vec::with_capacity(32);

    for (span_idx, sp) in top1.spans.iter().enumerate() {
        let sp_range = &intervals[span_idx];
        if !can_accept_aux_keys(sp, aux_len) || is_range_pinned(pinned_ranges, sp_range.start, sp_range.end) {
            continue;
        }
        let Some(base_ch) = single_cjk_char(&sp.surface) else { continue };

        let mut full_code = String::with_capacity(4);
        full_code.push_str(&sp.raw_code);
        full_code.push_str(aux_keys);
        dict.active_entries_into(&full_code, false, &mut entries_buf);

        let base_rp = if scheme == InputScheme::MohuZrm {
            rp_scale(sp.raw_code.len()) * dict.reading_prior_ln_for_code(&sp.raw_code, base_ch)
        } else {
            0.0
        };
        let d_i = plan_a.disagreement_for_span(span_idx);
        let (run_start, run_end) = local_model.run_bounds[span_idx];
        let mut seen_chars: HashSet<char> = HashSet::new();

        for entry in entries_buf.iter() {
            if !dict.is_active_amend_entry(entry) || !seen_chars.insert(entry.ch) || entry.ch == base_ch {
                continue;
            }
            if has_overrides
                && is_amend_replacement_hidden(
                    store, scheme, &top1.spans, &[(span_idx, entry.ch)],
                    Some((span_idx, &full_code)), config.pangu_spacing,
                )
            {
                continue;
            }
            total_active_matches += 1;

            let entry_w = dict.entry_weight(entry);
            let rp_delta = if scheme == InputScheme::MohuZrm {
                rp_scale(full_code.len()) * dict.reading_prior_ln(entry.ch, entry.weight) - base_rp
            } else {
                0.0
            };
            let delta_lm = local_model.eval_local_delta(
                &top1.spans, &[(span_idx, entry.ch)], config, scheme, dict, lm, store, pack_overlay, &mut prob_cache,
            ) + rp_delta;
            let weight_bonus = 0.15 * ((1 + entry_w) as f64).ln();
            let prefilter_score = delta_lm + weight_bonus + W_NB_S1 * d_i;

            raw_cands.push(PlanBCandidate {
                span_index: span_idx,
                raw_range: sp_range.clone(),
                target_char: entry.ch,
                cascade_neighbor: None,
                text: render_modified_sentence(&top1.spans, &[(span_idx, entry.ch)], config.pangu_spacing),
                delta_lm,
                prefilter_score,
                final_score: prefilter_score,
                entry_weight: entry_w,
                is_cascade: false,
            });

            let mut try_neighbor = |nb_idx: usize, is_left: bool| {
                let nb_sp = &top1.spans[nb_idx];
                let nb_range = &intervals[nb_idx];
                if !is_editable_cjk_span(nb_sp) || is_range_pinned(pinned_ranges, nb_range.start, nb_range.end) {
                    return;
                }
                let Some(base_nb_ch) = single_cjk_char(&nb_sp.surface) else { return };
                dict.active_entries_into(&nb_sp.raw_code, false, &mut nb_buf);
                let nb_cap = if scheme == InputScheme::MohuZrm { 24 } else { 16 };
                let mut best_nb: Option<(char, f64, f64)> = None;
                for nb_entry in nb_buf.iter().take(nb_cap) {
                    if nb_entry.ch == base_nb_ch
                        || (nb_entry.cruise_only_prefix && (!is_two_code || scheme == InputScheme::MohuZrm))
                        || (!dict.is_active_amend_entry(nb_entry) && !is_two_code)
                    {
                        continue;
                    }
                    let (lc, rc) = if is_left { (nb_entry.ch, entry.ch) } else { (entry.ch, nb_entry.ch) };
                    let has_link = lm.pair_cohesion(lc, rc) >= 0.80
                        || pack_overlay.pair_cohesion(lc, rc) >= 0.80
                        || lm.fivegram.as_ref().is_some_and(|fg| fg.has_bigram(lc as u32, rc as u32))
                        || (!lm.has_fivegram() && lm.bigrams.contains_key(&(lc, rc)));
                    if !has_link {
                        continue;
                    }
                    let edits = if is_left {
                        [(nb_idx, nb_entry.ch), (span_idx, entry.ch)]
                    } else {
                        [(span_idx, entry.ch), (nb_idx, nb_entry.ch)]
                    };
                    if has_overrides
                        && is_amend_char_hidden_fast(store, scheme, &top1.spans, &edits, Some((span_idx, &full_code)))
                    {
                        continue;
                    }
                    let nb_rp_delta = if scheme == InputScheme::MohuZrm {
                        rp_scale(nb_sp.raw_code.len())
                            * (dict.reading_prior_ln(nb_entry.ch, nb_entry.weight)
                                - dict.reading_prior_ln_for_code(&nb_sp.raw_code, base_nb_ch))
                    } else {
                        0.0
                    };
                    let casc_delta_lm = local_model.eval_local_delta(
                        &top1.spans, &edits, config, scheme, dict, lm, store, pack_overlay, &mut prob_cache,
                    ) + rp_delta + nb_rp_delta;
                    let casc_pre = casc_delta_lm + weight_bonus + W_NB_S1 * d_i + CASCADE_PEN;
                    if casc_pre > prefilter_score + 0.05 && best_nb.is_none_or(|(_, _, bp)| casc_pre > bp) {
                        if has_overrides
                            && is_amend_replacement_hidden(
                                store, scheme, &top1.spans, &edits,
                                Some((span_idx, &full_code)), config.pangu_spacing,
                            )
                        {
                            continue;
                        }
                        best_nb = Some((nb_entry.ch, casc_delta_lm, casc_pre));
                    }
                }
                if let Some((nb_ch, casc_delta_lm, casc_pre)) = best_nb {
                    let edits = if is_left { [(nb_idx, nb_ch), (span_idx, entry.ch)] } else { [(span_idx, entry.ch), (nb_idx, nb_ch)] };
                    raw_cands.push(PlanBCandidate {
                        span_index: span_idx,
                        raw_range: sp_range.clone(),
                        target_char: entry.ch,
                        cascade_neighbor: Some((nb_idx, nb_ch)),
                        text: render_modified_sentence(&top1.spans, &edits, config.pangu_spacing),
                        delta_lm: casc_delta_lm,
                        prefilter_score: casc_pre,
                        final_score: casc_pre,
                        entry_weight: entry_w,
                        is_cascade: true,
                    });
                }
            };

            if span_idx > run_start {
                try_neighbor(span_idx - 1, true);
            }
            if span_idx + 1 < run_end {
                try_neighbor(span_idx + 1, false);
            }
        }
    }

    raw_cands.sort_by(|a, b| {
        b.prefilter_score
            .total_cmp(&a.prefilter_score)
            .then_with(|| b.span_index.cmp(&a.span_index))
            .then_with(|| a.text.cmp(&b.text))
    });

    let cap = plan_b_shortlist_cap(scheme, aux_len);
    let mut seen_texts: HashSet<String> = HashSet::with_capacity(cap * 2);
    let mut shortlist = Vec::with_capacity(cap);
    for cand in raw_cands {
        if seen_texts.insert(cand.text.clone()) {
            shortlist.push(cand);
            if shortlist.len() >= cap {
                break;
            }
        }
    }
    PlanBSearchOutput { total_active_matches, shortlist, base_text }
}

/// Stage-2 `TGRNN03` shared-prefix reranking for Plan-B shortlist (`w_nb_s2 = 0.0`).
pub(crate) fn plan_b_stage2_rerank(
    shortlist: &mut [PlanBCandidate],
    base_text: &str,
    model_history: &str,
    lm: &ZhLm,
    scratch: &mut NeuralScratch,
    cancel_token: Option<NeuralCancelToken<'_>>,
) -> Option<bool> {
    let Some(nn) = &lm.neural else { return Some(false) };
    if shortlist.is_empty() {
        return Some(false);
    }
    if cancel_token.is_some_and(|t| t.is_cancelled()) {
        return None;
    }

    let mut texts: Vec<&str> = Vec::with_capacity(shortlist.len() + 1);
    texts.push(base_text);
    texts.extend(shortlist.iter().map(|c| c.text.as_str()));

    let scores = nn.score_candidates_shared_prefix_for_regime_cancellable(
        model_history, &texts, true, lm.has_fivegram(), scratch, cancel_token,
    )?;
    let (base_ll, base_eos) = scores[0];
    if !base_ll.is_finite() || !base_eos.is_finite() {
        return Some(false);
    }

    for (cand, &(cand_ll, cand_eos)) in shortlist.iter_mut().zip(scores.iter().skip(1)) {
        if !cand_ll.is_finite() || !cand_eos.is_finite() {
            continue;
        }
        let weight_bonus = 0.15 * ((1 + cand.entry_weight) as f64).ln();
        let casc_pen = if cand.is_cascade { -0.6 } else { 0.0 };
        cand.final_score = 0.6 * cand.delta_lm + (cand_ll - base_ll) + 0.4 * (cand_eos - base_eos) + weight_bonus + casc_pen;
    }

    shortlist.sort_by(|a, b| {
        b.final_score
            .total_cmp(&a.final_score)
            .then_with(|| b.prefilter_score.total_cmp(&a.prefilter_score))
            .then_with(|| b.span_index.cmp(&a.span_index))
    });
    Some(true)
}

#[derive(Debug, Clone)]
pub(crate) struct SpanCharCandidate {
    pub ch: char,
    pub score: f64,
    pub comment: Option<String>,
}

/// Build ranked replacement characters for a focused CJK span (`SlotEmpty` or `LockedFocus`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_focused_span_candidates(
    top1: &CandidateView,
    span_index: usize,
    locked_aux: &str,
    allow_rare: bool,
    plan_a: &PlanAResult,
    config: &DecodeConfig,
    scheme: InputScheme,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    model_history: &str,
    pack_overlay: &PackOverlay,
) -> Vec<SpanCharCandidate> {
    let Some(sp) = top1.spans.get(span_index) else { return Vec::new() };
    if !is_editable_cjk_span(sp) || (!locked_aux.is_empty() && sp.raw_code.len() + locked_aux.len() > 4) {
        return Vec::new();
    }
    let Some(base_ch) = single_cjk_char(&sp.surface) else { return Vec::new() };

    let mut full_code = String::with_capacity(4);
    full_code.push_str(&sp.raw_code);
    full_code.push_str(locked_aux);

    let local_model = LocalSentenceModel::build(&top1.spans, model_history, dict, lm, pack_overlay);
    let mut prob_cache = lm.has_fivegram().then(|| FivegramProbCache::with_capacity(128));
    let mut entries_buf = Vec::with_capacity(64);
    dict.active_entries_into(&full_code, false, &mut entries_buf);

    let mut seen: HashSet<char> = HashSet::new();
    let mut out: Vec<SpanCharCandidate> = Vec::new();
    let has_overrides = store.has_candidate_overrides();

    if locked_aux.is_empty() {
        seen.insert(base_ch);
        if let Some(info) = plan_a.info_for_span(span_index) {
            for &(alt_ch, mass) in &info.confusion_alts {
                if !seen.insert(alt_ch) {
                    continue;
                }
                if has_overrides
                    && is_amend_replacement_hidden(store, scheme, &top1.spans, &[(span_index, alt_ch)], None, config.pangu_spacing)
                {
                    continue;
                }
                let delta = local_model.eval_local_delta(
                    &top1.spans, &[(span_index, alt_ch)], config, scheme, dict, lm, store, pack_overlay, &mut prob_cache,
                );
                out.push(SpanCharCandidate {
                    ch: alt_ch,
                    score: 100.0 + mass * 10.0 + delta,
                    comment: Some("替字·钉死".into()),
                });
            }
        }
    }

    let mut dict_cands: Vec<SpanCharCandidate> = Vec::new();
    for entry in entries_buf.iter() {
        if (!allow_rare && !dict.is_active_amend_entry(entry))
            || (scheme == InputScheme::Tiger
                && sp.raw_code == "jx"
                && base_ch == '你'
                && locked_aux.is_empty()
                && !allow_rare
                && entry.ch == '您')
            || !seen.insert(entry.ch)
        {
            continue;
        }
        if has_overrides
            && is_amend_replacement_hidden(
                store, scheme, &top1.spans, &[(span_index, entry.ch)],
                Some((span_index, &full_code)), config.pangu_spacing,
            )
        {
            continue;
        }
        let delta = local_model.eval_local_delta(
            &top1.spans, &[(span_index, entry.ch)], config, scheme, dict, lm, store, pack_overlay, &mut prob_cache,
        );
        dict_cands.push(SpanCharCandidate {
            ch: entry.ch,
            score: delta + 0.15 * ((1 + dict.entry_weight(entry)) as f64).ln(),
            comment: Some(if locked_aux.is_empty() { "同码·钉死".into() } else { format!("+{locked_aux}·钉死") }),
        });
        if dict_cands.len() >= 48 {
            break;
        }
    }
    dict_cands.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.ch.cmp(&b.ch)));
    out.extend(dict_cands);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_text_diff_ranges_equal_unequal_and_ext_b() {
        assert!(compute_text_diff_ranges("我用虎码", "我用虎码").is_empty());
        assert_eq!(compute_text_diff_ranges("开发账号", "开设账号"), vec![TextDiffRange { char_start: 1, char_end: 2 }]);
        assert_eq!(compute_text_diff_ranges("我用虎码输入", "我用胡马输入"), vec![TextDiffRange { char_start: 2, char_end: 4 }]);
        assert_eq!(compute_text_diff_ranges("𠭶测试", "𠭶调试"), vec![TextDiffRange { char_start: 1, char_end: 2 }]);
        assert_eq!(compute_text_diff_ranges("测试𠭶", "测试𠭷"), vec![TextDiffRange { char_start: 2, char_end: 3 }]);
        assert_eq!(compute_text_diff_ranges("写个服务", "写个新服务"), vec![TextDiffRange { char_start: 2, char_end: 3 }]);
    }

    #[test]
    fn test_amend_constraints_fingerprint_order_invariant_and_zero_when_empty() {
        assert_eq!(amend_constraints_fingerprint(&[]), 0);
        let c1 = SpanAuxConstraint {
            raw_start: 0, raw_end: 2,
            kind: ConstraintKind::ExactSurface { surface: "设".into() },
            preserve_two_code_regime: true,
        };
        let c2 = SpanAuxConstraint {
            raw_start: 4, raw_end: 6,
            kind: ConstraintKind::AuxPrefix { aux_keys: "s".into(), allow_rare: false },
            preserve_two_code_regime: true,
        };
        let fp_a = amend_constraints_fingerprint(&[c1.clone(), c2.clone()]);
        let fp_b = amend_constraints_fingerprint(&[c2, c1]);
        assert_ne!(fp_a, 0);
        assert_eq!(fp_a, fp_b);
    }
}
