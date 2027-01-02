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
use crate::packs::PackOverlay;

/// Disagreement noise floor: tail probability differences below this are treated as zero so tiny
/// N-best noise on confident common characters never beats genuine OOV/misdecoded spans.
pub(crate) const MIN_DISAGREEMENT: f64 = 0.08;

/// Bidirectional local anomaly threshold above which a span is considered a genuine suspect even
/// when N-best candidates agree (e.g. `Out24` or isolated OOV misdecodes).
pub(crate) const HOT_ANOMALY_THRESH: f64 = 6.8;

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

/// Returns `true` if `sp` is a 2..=4-key CJK span eligible for Plan-A / SlotFocus aux filtering.
#[inline]
pub(crate) fn is_editable_cjk_span(sp: &SpanDebug) -> bool {
    is_cjk_tiger_span_kind(sp.kind)
        && sp.kind != SpanKind::Single1
        && (2..=4).contains(&sp.raw_code.len())
        && sp.raw_code.bytes().all(|b| b.is_ascii_lowercase())
        && single_cjk_char(&sp.surface).is_some()
}

/// Returns `true` if `sp` is a 1..=4-key CJK span (or 1-key lowercase `IncompleteTail`)
/// eligible to participate in exact resegmentation.
#[inline]
pub(crate) fn is_resegmentable_cjk_span(sp: &SpanDebug) -> bool {
    if sp.kind == SpanKind::IncompleteTail {
        return sp.raw_code.len() == 1 && sp.raw_code.bytes().all(|b| b.is_ascii_lowercase());
    }
    is_cjk_tiger_span_kind(sp.kind)
        && (1..=4).contains(&sp.raw_code.len())
        && sp.raw_code.bytes().all(|b| b.is_ascii_lowercase())
        && single_cjk_char(&sp.surface).is_some()
}

/// Returns `true` if `sp` can accept `aux_len` additional auxiliary code key(s) (`raw_len + aux_len <= 4`).
#[inline]
#[allow(dead_code)]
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

/// Per-span uncertainty summary computed by the Plan-A N-best confusion network + bidirectional
/// local anomaly detector.
#[derive(Debug, Clone)]
pub(crate) struct PlanASpanInfo {
    pub span_index: usize,
    pub disagreement: f64,
    #[allow(dead_code)]
    pub bidir_anomaly: f64,
    pub is_hot: bool,
    pub hot_score: f64,
    pub confusion_alts: Vec<(char, f64)>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PlanAResult {
    pub spans: Vec<PlanASpanInfo>,
    #[allow(dead_code)]
    pub ranked_suspects: Vec<usize>,
    /// Single best genuine suspect span (`None` when all editable spans look healthy).
    pub top_suspect: Option<usize>,
}

impl PlanAResult {
    pub(crate) fn info_for_span(&self, span_index: usize) -> Option<&PlanASpanInfo> {
        self.spans.iter().find(|s| s.span_index == span_index)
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
    let eff_thresh = warn_threshold.max(MIN_DISAGREEMENT);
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
        if (1.0 - agree_prob).clamp(0.0, 1.0) >= eff_thresh {
            mask[span_idx] = 1;
        }
    }
    mask
}

#[inline]
fn has_strong_bigram_link(lm: &ZhLm, left: char, right: char) -> bool {
    if let Some(fg) = &lm.fivegram {
        fg.has_bigram(left as u32, right as u32)
    } else {
        lm.bigrams.lookup(&(left, right)).is_some_and(|v| v > -4.5)
    }
}

/// Plan-A N-best confusion network + BOS-compensated bidirectional local anomaly detector.
/// Clamps tail disagreement noise `< MIN_DISAGREEMENT` (`0.08`) to `0.0` so confident common chars
/// (such as sentence-initial `"比"` or Stem2 `"我"`) never beat genuinely uncertain or anomalous spans.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_plan_a_suspects(
    candidates: &[CandidateView],
    active_key_count: usize,
    pinned_ranges: &[Range<usize>],
    scheme: InputScheme,
    model_history: &str,
    dict: &TigerDict,
    lm: &ZhLm,
    pack_overlay: &PackOverlay,
) -> PlanAResult {
    let (full_indices, probs, full_len) = full_cands_with_softmax(candidates, active_key_count);
    if full_len == 0 {
        return PlanAResult::default();
    }
    let top1 = &candidates[full_indices[0]];
    let n = top1.spans.len();
    let local_model = LocalSentenceModel::build(&top1.spans, model_history, dict, lm, pack_overlay);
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

        let raw_disagreement = (1.0 - votes.get(&top1_char).copied().unwrap_or(0.0)).clamp(0.0, 1.0);
        let disagreement = if raw_disagreement < MIN_DISAGREEMENT { 0.0 } else { raw_disagreement };
        let mut confusion_alts: Vec<(char, f64)> = votes
            .into_iter()
            .filter(|&(ch, v)| ch != top1_char && v > 1e-6)
            .collect();
        confusion_alts.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let left_ch = if span_idx > 0 {
            local_model.span_chars[span_idx - 1]
        } else {
            local_model.pre_states[0].prev_cjk
        };
        let right_ch = (span_idx + 1 < n).then(|| local_model.span_chars[span_idx + 1]).flatten();

        let left_coh = left_ch.map_or(0.0, |l| {
            f64::from(lm.pair_cohesion(l, top1_char).max(pack_overlay.pair_cohesion(l, top1_char)))
        });
        let right_coh = right_ch.map_or(0.0, |r| {
            f64::from(lm.pair_cohesion(top1_char, r).max(pack_overlay.pair_cohesion(top1_char, r)))
        });
        let has_left_word = left_coh >= 0.85;
        let has_right_word = right_coh >= 0.85;
        let has_left_link = has_left_word || left_ch.is_some_and(|l| has_strong_bigram_link(lm, l, top1_char));
        let has_right_link = has_right_word || right_ch.is_some_and(|r| has_strong_bigram_link(lm, top1_char, r));

        let mut surp = -local_model.base_step_scores[span_idx];
        // Compensate sentence-initial BOS unigram cost when anchored to a strong right word/bigram.
        if span_idx == 0 && !local_model.has_history && has_right_link {
            surp -= 2.5;
        }
        if has_left_word && has_right_word {
            surp -= 2.2;
        } else if has_left_word || has_right_word {
            surp -= 1.2;
        } else if !has_left_link && !has_right_link && (left_ch.is_some() || right_ch.is_some()) {
            surp += 2.2;
        }
        if right_ch.is_some() && !has_right_link && local_model.base_step_scores[span_idx + 1] < -6.5 {
            surp += 0.25 * (-local_model.base_step_scores[span_idx + 1] - 5.5).max(0.0);
        }

        let iso_pen = local_model.base_iso_penalties[span_idx];
        let rank_boost = if sp.dict_rank > 1 { 0.15 * (sp.dict_rank as f64).ln() } else { 0.0 };
        let bidir_anomaly = surp + iso_pen + rank_boost;
        let is_hot = disagreement >= MIN_DISAGREEMENT || bidir_anomaly >= HOT_ANOMALY_THRESH;
        let hot_score = 12.0 * disagreement + (bidir_anomaly - 4.0).max(0.0);

        span_infos.push(PlanASpanInfo {
            span_index: span_idx,
            disagreement,
            bidir_anomaly,
            is_hot,
            hot_score,
            confusion_alts,
        });
    }

    let mut ranked: Vec<&PlanASpanInfo> = span_infos.iter().collect();
    ranked.sort_by(|a, b| {
        b.is_hot
            .cmp(&a.is_hot)
            .then_with(|| b.hot_score.total_cmp(&a.hot_score))
            .then_with(|| b.span_index.cmp(&a.span_index))
    });
    let ranked_suspects: Vec<usize> = ranked.iter().map(|s| s.span_index).collect();

    let top_suspect = ranked.first().filter(|s| s.is_hot).map(|peak| {
        let mut best_span = peak.span_index;
        let peak_score = peak.hot_score;
        let peak_dis = peak.disagreement;
        // Walk left across a contiguous hot suspect cluster (e.g. `奇蛋` or co-occurring `碎蛋`/`丹霞`)
        // so Tab lands cleanly at the left edge of the cluster and `→` hot-relays left-to-right through it.
        while best_span > 0 {
            let prev = best_span - 1;
            if span_infos.iter().find(|s| s.span_index == prev).is_some_and(|s| {
                s.is_hot
                    && (s.hot_score >= peak_score - 2.0
                        || (s.disagreement >= MIN_DISAGREEMENT
                            && peak_dis >= MIN_DISAGREEMENT
                            && (s.disagreement - peak_dis).abs() <= 0.05))
            }) {
                best_span = prev;
            } else {
                break;
            }
        }
        best_span
    });

    PlanAResult { spans: span_infos, ranked_suspects, top_suspect }
}

/// Partition decoded spans into deterministic word chunks (returns sorted starting `span_index`es).
/// Consecutive CJK spans stay in the same chunk (up to length 4) when adjacent pair cohesion >= 0.90
/// or a 3/4-char word covers them; non-CJK spans and cohesion drops start a new chunk.
pub(crate) fn compute_word_chunks(
    spans: &[SpanDebug],
    _dict: &TigerDict,
    lm: &ZhLm,
    pack_overlay: &PackOverlay,
) -> Vec<usize> {
    if spans.is_empty() {
        return Vec::new();
    }
    let chars: Vec<Option<char>> = spans
        .iter()
        .map(|sp| is_cjk_tiger_span_kind(sp.kind).then(|| single_cjk_char(&sp.surface)).flatten())
        .collect();
    let word_w = |slice: &[char]| -> f64 {
        let len = slice.len();
        if !(2..=4).contains(&len) {
            return 0.0;
        }
        let mut k5 = ['\0'; 5];
        k5[..len].copy_from_slice(slice);
        let base = lm.words_short.lookup(&k5).unwrap_or(0.0);
        let mut k6 = ['\0'; 6];
        k6[..len].copy_from_slice(slice);
        let pack = pack_overlay.zh_phrase_weight(&k6).unwrap_or(0.0);
        base.max(pack)
    };

    let mut chunks = Vec::with_capacity(spans.len());
    let mut i = 0usize;
    while i < spans.len() {
        chunks.push(i);
        let Some(first_ch) = chars[i] else {
            i += 1;
            continue;
        };
        let mut run = [first_ch, '\0', '\0', '\0'];
        let mut run_len = 1usize;
        i += 1;
        while i < spans.len() && run_len < 4 {
            let Some(cur_ch) = chars[i] else {
                break;
            };
            let prev_ch = run[run_len - 1];
            let left_pair = lm.pair_cohesion(prev_ch, cur_ch).max(pack_overlay.pair_cohesion(prev_ch, cur_ch));
            let pair_ok = left_pair >= 0.90;
            run[run_len] = cur_ch;
            let new_len = run_len + 1;
            let covers_word = (new_len >= 3 && word_w(&run[..new_len]) >= 0.90)
                || (new_len == 4 && word_w(&run[1..4]) >= 0.90);
            let lookahead_word = !pair_ok
                && !covers_word
                && new_len == 2
                && i + 1 < spans.len()
                && chars[i + 1].is_some_and(|c2| word_w(&[run[0], run[1], c2]) >= 0.90);
            let stronger_right_start = run_len >= 2
                && !covers_word
                && i + 1 < spans.len()
                && chars[i + 1].is_some_and(|next_ch| {
                    let right_pair = lm.pair_cohesion(cur_ch, next_ch).max(pack_overlay.pair_cohesion(cur_ch, next_ch));
                    right_pair >= 0.90 && right_pair > left_pair + 0.15
                });
            if (pair_ok || covers_word || lookahead_word) && !stronger_right_start {
                run_len = new_len;
                i += 1;
            } else {
                break;
            }
        }
    }
    chunks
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

/// Precomputed per-span LM state for O(1)-window local scoring of Plan-A, resegmentation, and focused span edits.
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
#[allow(clippy::too_many_arguments)]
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
        let (run_start, lo_run_end) = self.run_bounds[lo];
        let run_end = lo_run_end.max(self.run_bounds[hi].1);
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
            for (j, sp) in spans.iter().enumerate().take((hi + 2).min(run_end)).skip(lo) {
                let (Some(old_ch), Some(new_ch)) = (self.span_chars[j], char_at(j)) else { continue };
                let old_prev = if j > run_start { self.span_chars[j - 1] } else { self.pre_states[j].prev_cjk };
                let new_prev = if j > run_start { char_at(j - 1) } else { self.pre_states[j].prev_cjk };
                if old_ch == new_ch && old_prev == new_prev {
                    continue;
                }
                let key = scheme_code_key(scheme, &sp.raw_code);
                delta += query_u(new_prev, &key, new_ch) - query_u(old_prev, &key, old_ch);
            }
        }
        delta
    }

    fn eval_split_pair_delta(
        &self,
        idx: usize,
        lc: char,
        rc: char,
        dict: &TigerDict,
        lm: &ZhLm,
        pack_overlay: &PackOverlay,
        prob_cache: &mut Option<FivegramProbCache>,
    ) -> f64 {
        let n = self.span_chars.len();
        let (run_start, run_end) = self.run_bounds[idx];
        let overlay_opt = (!pack_overlay.zh_phrases_short.is_empty()).then_some(pack_overlay);
        let win_end = (idx + 6).min(run_end);
        let st0 = self.pre_states[idx];
        let (mut cur_tokens, mut cur_tail, mut cur_tail_len) = (st0.tokens, st0.zh_tail, st0.zh_tail_len);
        let (mut cur_fg, mut cur_fg_len) = (st0.fg_hist, st0.fg_hist_len);
        let mut delta = 0.0_f64;

        for ch in [lc, rc] {
            delta += score_cjk_step(
                ch, cur_tokens, &cur_tail, cur_tail_len, &cur_fg, cur_fg_len,
                self.has_fg, dict, lm, overlay_opt, prob_cache.as_mut(),
            );
            cur_tokens = [cur_tokens[1], ContextToken::Zh(ch)];
            (cur_tail, cur_tail_len) = push_ring(&cur_tail, cur_tail_len, ch);
            (cur_fg, cur_fg_len) = push_ring(&cur_fg, cur_fg_len, ch as u32);
        }
        delta -= self.base_step_scores[idx];
        for j in (idx + 1)..win_end {
            let Some(ch) = self.span_chars[j] else { break };
            let new_step = score_cjk_step(
                ch, cur_tokens, &cur_tail, cur_tail_len, &cur_fg, cur_fg_len,
                self.has_fg, dict, lm, overlay_opt, prob_cache.as_mut(),
            );
            delta += new_step - self.base_step_scores[j];
            cur_tokens = [cur_tokens[1], ContextToken::Zh(ch)];
            (cur_tail, cur_tail_len) = push_ring(&cur_tail, cur_tail_len, ch);
            (cur_fg, cur_fg_len) = push_ring(&cur_fg, cur_fg_len, ch as u32);
        }

        let iso_of = |ch: char, l: Option<char>, r: Option<char>| -> f64 {
            if self.has_fg {
                lm.char_isolation_penalty_5g(ch, l, r)
            } else {
                lm.char_isolation_penalty_3g(l, ch, r, dict)
            }
        };
        for j in idx.saturating_sub(1).max(run_start)..(idx + 2).min(run_end) {
            delta += self.base_iso_penalties[j];
        }
        let left_ch = (idx > run_start).then(|| self.span_chars[idx - 1]).flatten();
        let right_ch = (idx + 1 < run_end).then(|| self.span_chars[idx + 1]).flatten();
        if let Some(lch) = left_ch {
            let ll = (idx >= 2 && idx - 1 > run_start).then(|| self.span_chars[idx - 2]).flatten();
            delta -= iso_of(lch, ll, Some(lc));
        }
        delta -= iso_of(lc, left_ch, Some(rc));
        delta -= iso_of(rc, Some(lc), right_ch);
        if let Some(rch) = right_ch {
            let rr = (idx + 2 < run_end).then(|| self.span_chars[idx + 2]).flatten();
            delta -= iso_of(rch, Some(rc), rr);
        }

        if !self.has_trailing_tail && run_end == n && idx >= run_end.saturating_sub(4) {
            if self.has_fg {
                let h_slice = &cur_fg[..cur_fg_len as usize];
                let new_eos = match prob_cache.as_mut() {
                    Some(pc) => 0.65 * lm.eos_ln_prob_5g_cached(h_slice, pc),
                    None => 0.65 * lm.eos_ln_prob_5g(h_slice),
                };
                delta += new_eos - self.base_eos_score;
            } else if let Some(last_ch) = if idx + 1 < n { self.span_chars[n - 1] } else { Some(rc) } {
                delta += 0.45 * lm.eos_ln_prob_3g(last_ch, dict) - self.base_eos_score;
            }
        }

        if !self.ctx_bigrams.is_empty() {
            let iter = self.span_chars[..idx]
                .iter()
                .copied()
                .chain([Some(lc), Some(rc)])
                .chain(self.span_chars[idx + 1..].iter().copied());
            delta += eval_cache_bonus_for_chars(iter, &self.ctx_bigrams) - self.base_cache_bonus;
        }
        delta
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

#[derive(Debug, Clone)]
pub(crate) struct SpanCharCandidate {
    pub ch: char,
    pub score: f64,
    pub comment: Option<String>,
}

/// Normalize a 26-bit lowercase ASCII key mask: bit `i` (`0..26`) represents `'a' + i`.
/// Returns `0` ("no constraint / do not intervene") when empty (`0`) or all 26 keys are set (`0x03ff_ffff`).
#[inline]
pub(crate) fn normalize_legal_key_mask(mask: u32) -> u32 {
    const ALL_LOWER_MASK: u32 = 0x03ff_ffff;
    let m = mask & ALL_LOWER_MASK;
    if m == ALL_LOWER_MASK { 0 } else { m }
}

/// Compute the next legal auxiliary key bitmask (`'a'..='z'`) for `AmendPhase::SlotFocus`
/// when `!editing_raw`. Mirrors `build_focused_span_candidates(..., allow_rare = true)` so every
/// bit set to `1` yields at least one non-hidden exact-code candidate for `raw_code + locked_aux + ch`.
/// Returns `0` when no constraint applies (editing raw, non-editable/full span, 0 or 26 matches).
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_slot_focus_valid_aux_mask(
    top1: &CandidateView,
    span_index: usize,
    locked_aux: &str,
    editing_raw: bool,
    config: &DecodeConfig,
    scheme: InputScheme,
    dict: &TigerDict,
    store: &UserStore,
) -> u32 {
    if editing_raw {
        return 0;
    }
    let Some(sp) = top1.spans.get(span_index) else { return 0 };
    if !is_editable_cjk_span(sp)
        || sp.raw_code.len() >= 4
        || sp.raw_code.len() + locked_aux.len() >= 4
        || single_cjk_char(&sp.surface).is_none()
    {
        return 0;
    }

    let has_overrides = store.has_candidate_overrides();
    let mut full_code = String::with_capacity(4);
    full_code.push_str(&sp.raw_code);
    full_code.push_str(locked_aux);
    let prefix_len = full_code.len();
    let mut entries_buf = Vec::with_capacity(32);
    let mut mask = 0u32;

    for b in b'a'..=b'z' {
        full_code.truncate(prefix_len);
        full_code.push(b as char);
        dict.active_entries_into(&full_code, false, &mut entries_buf);
        let has_match = if has_overrides {
            entries_buf.iter().any(|entry| {
                !is_amend_replacement_hidden(
                    store,
                    scheme,
                    &top1.spans,
                    &[(span_index, entry.ch)],
                    Some((span_index, &full_code)),
                    config.pangu_spacing,
                )
            })
        } else {
            !entries_buf.is_empty()
        };
        if has_match {
            mask |= 1u32 << (b - b'a');
        }
    }

    normalize_legal_key_mask(mask)
}

/// Build ranked exact-code replacement characters for a focused CJK span in `SlotFocus`.
/// Zero fuzzy guessing: only exact matches for `raw_code + locked_aux` are returned.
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
                if mass < 0.02
                    || (!allow_rare && dict.char_max_weight(alt_ch) == 0)
                    || (scheme == InputScheme::Tiger && sp.raw_code == "jx" && base_ch == '你' && alt_ch == '您')
                    || !seen.insert(alt_ch)
                {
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

/// Build exact-code candidates for an isolated in-place `SlotDraft` (`editing_raw == true`).
/// Never guesses adjacent keys: strictly exact lookup of `draft_raw`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_draft_span_candidates(
    top1: &CandidateView,
    span_index: usize,
    draft_raw: &str,
    orig_is_cjk: bool,
    config: &DecodeConfig,
    scheme: InputScheme,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    model_history: &str,
    pack_overlay: &PackOverlay,
) -> Vec<SpanCharCandidate> {
    if !orig_is_cjk
        || draft_raw.is_empty()
        || draft_raw.len() > 4
        || !draft_raw.bytes().all(|b| b.is_ascii_lowercase())
        || top1.spans.get(span_index).is_none()
    {
        return Vec::new();
    }
    if draft_raw.len() == 1 && scheme == InputScheme::MohuZrm {
        return Vec::new();
    }

    let local_model = LocalSentenceModel::build(&top1.spans, model_history, dict, lm, pack_overlay);
    let mut prob_cache = lm.has_fivegram().then(|| FivegramProbCache::with_capacity(64));
    let mut entries_buf = Vec::with_capacity(64);
    let allow_single1 = draft_raw.len() == 1;
    dict.active_entries_into(draft_raw, allow_single1, &mut entries_buf);

    let has_overrides = store.has_candidate_overrides();
    let allow_rare = draft_raw.len() >= 3;
    let mut seen: HashSet<char> = HashSet::new();
    let mut out: Vec<SpanCharCandidate> = Vec::new();
    let mut ch_buf = [0u8; 4];

    for entry in entries_buf.iter() {
        if allow_single1 && entry.kind != SpanKind::Single1 {
            continue;
        }
        if !allow_single1 && !allow_rare && !dict.is_active_amend_entry(entry) {
            continue;
        }
        if scheme == InputScheme::Tiger && draft_raw == "jx" && entry.ch == '您' {
            continue;
        }
        if !seen.insert(entry.ch) {
            continue;
        }
        if has_overrides {
            let canon_s = crate::filter::convert_char_t2s(entry.ch).encode_utf8(&mut ch_buf);
            if store.is_candidate_hidden(scheme, draft_raw, canon_s) {
                continue;
            }
        }
        let delta = local_model.eval_local_delta(
            &top1.spans, &[(span_index, entry.ch)], config, scheme, dict, lm, store, pack_overlay, &mut prob_cache,
        );
        out.push(SpanCharCandidate {
            ch: entry.ch,
            score: delta + 0.15 * ((1 + dict.entry_weight(entry)) as f64).ln(),
            comment: Some(format!("{draft_raw}·改码")),
        });
        if out.len() >= 32 {
            break;
        }
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.ch.cmp(&b.ch)));
    out
}

/// Exact-key adjacent-pair resegmentation candidate (e.g. `2+3 <-> 3+2`, `3+1 <-> 2+2`, zero key changes).
#[derive(Debug, Clone)]
pub(crate) struct ResegmentCandidate {
    pub left_span_idx: usize,
    pub right_span_idx: usize,
    pub left_raw_range: Range<usize>,
    pub right_raw_range: Range<usize>,
    #[allow(dead_code)]
    pub new_left_len: usize,
    pub left_char: char,
    pub right_char: char,
    pub score: f64,
}

/// Filter up to 8 active non-cruise-only resegment candidates for one side of a split.
fn filter_resegment_side(
    dict: &TigerDict,
    scheme: InputScheme,
    code: &str,
    entries: &[crate::dict::DictEntry],
) -> Vec<(char, u64)> {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(8);
    for e in entries {
        if !dict.is_active_amend_entry(e)
            || (scheme == InputScheme::Tiger && code == "jx" && e.ch == '您')
            || (scheme == InputScheme::MohuZrm && e.cruise_only_prefix)
            || !seen.insert(e.ch)
        {
            continue;
        }
        out.push((e.ch, dict.entry_weight(e)));
        if out.len() >= 8 {
            break;
        }
    }
    out
}

/// Shared inner loop scoring exact `(left_char, right_char)` pairs across `left_code` + `right_code`.
#[allow(clippy::too_many_arguments)]
fn pick_best_resegment_pair(
    left_code: &str,
    right_code: &str,
    combined_code: &str,
    scheme: InputScheme,
    dict: &TigerDict,
    store: &UserStore,
    mut eval_delta: impl FnMut(char, char) -> f64,
) -> Option<(char, char, f64)> {
    let mut l_raw = Vec::with_capacity(32);
    let mut r_raw = Vec::with_capacity(32);
    dict.active_entries_into(left_code, false, &mut l_raw);
    dict.active_entries_into(right_code, false, &mut r_raw);
    let left_opts = filter_resegment_side(dict, scheme, left_code, &l_raw);
    let right_opts = filter_resegment_side(dict, scheme, right_code, &r_raw);
    if left_opts.is_empty() || right_opts.is_empty() {
        return None;
    }

    let has_overrides = store.has_candidate_overrides();
    let mut best: Option<(char, char, f64)> = None;
    let mut buf1 = [0u8; 4];
    let mut buf2 = [0u8; 4];

    for &(lc, lw) in &left_opts {
        let lc_canon = crate::filter::convert_char_t2s(lc);
        if has_overrides && store.is_candidate_hidden(scheme, left_code, lc_canon.encode_utf8(&mut buf1)) {
            continue;
        }
        for &(rc, rw) in &right_opts {
            let rc_canon = crate::filter::convert_char_t2s(rc);
            if has_overrides {
                if store.is_candidate_hidden(scheme, right_code, rc_canon.encode_utf8(&mut buf2)) {
                    continue;
                }
                let mut pair_str = String::with_capacity(8);
                pair_str.push(lc_canon);
                pair_str.push(rc_canon);
                if store.is_candidate_hidden(scheme, combined_code, &pair_str)
                    || (scheme == InputScheme::MohuZrm && store.is_candidate_hidden(scheme, "*", &pair_str))
                {
                    continue;
                }
            }
            let sc = eval_delta(lc, rc) + 0.15 * ((1 + lw) as f64).ln() + 0.15 * ((1 + rw) as f64).ln();
            if best.is_none_or(|(_, _, bs)| sc > bs) {
                best = Some((lc, rc, sc));
            }
        }
    }
    best
}

/// Score the best exact-key character pair for splitting `combined_code` of `(left_span_idx, right_span_idx)`
/// at `new_left_len` using an existing `LocalSentenceModel` and optional 5-gram cache.
#[allow(clippy::too_many_arguments)]
fn score_resegment_split_with_model(
    top1: &CandidateView,
    left_span_idx: usize,
    right_span_idx: usize,
    combined_start: usize,
    combined_code: &str,
    new_left_len: usize,
    config: &DecodeConfig,
    scheme: InputScheme,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    pack_overlay: &PackOverlay,
    local_model: &LocalSentenceModel,
    prob_cache: &mut Option<FivegramProbCache>,
) -> Option<ResegmentCandidate> {
    let total_len = combined_code.len();
    let new_right_len = total_len.checked_sub(new_left_len)?;
    if !(2..=4).contains(&new_left_len) || !(2..=4).contains(&new_right_len) {
        return None;
    }
    let left_code = &combined_code[..new_left_len];
    let right_code = &combined_code[new_left_len..];

    let (left_char, right_char, score) = pick_best_resegment_pair(
        left_code, right_code, combined_code, scheme, dict, store,
        |lc, rc| {
            local_model.eval_local_delta(
                &top1.spans,
                &[(left_span_idx, lc), (right_span_idx, rc)],
                config, scheme, dict, lm, store, pack_overlay, prob_cache,
            )
        },
    )?;
    let mid = combined_start + new_left_len;
    Some(ResegmentCandidate {
        left_span_idx,
        right_span_idx,
        left_raw_range: combined_start..mid,
        right_raw_range: mid..(combined_start + total_len),
        new_left_len,
        left_char,
        right_char,
        score,
    })
}

/// Score the best exact-key character pair for splitting `combined_code` of `(left_span_idx, right_span_idx)`
/// at `new_left_len` (enforcing `2..=4` on both sides, active dict entries, and Hide rules).
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_resegment_split(
    top1: &CandidateView,
    left_span_idx: usize,
    right_span_idx: usize,
    combined_start: usize,
    combined_code: &str,
    new_left_len: usize,
    config: &DecodeConfig,
    scheme: InputScheme,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    model_history: &str,
    pack_overlay: &PackOverlay,
) -> Option<ResegmentCandidate> {
    let total_len = combined_code.len();
    let new_right_len = total_len.checked_sub(new_left_len)?;
    if !(2..=4).contains(&new_left_len) || !(2..=4).contains(&new_right_len) {
        return None;
    }
    let local_model = LocalSentenceModel::build(&top1.spans, model_history, dict, lm, pack_overlay);
    let mut prob_cache = lm.has_fivegram().then(|| FivegramProbCache::with_capacity(128));
    score_resegment_split_with_model(
        top1, left_span_idx, right_span_idx, combined_start, combined_code, new_left_len,
        config, scheme, dict, lm, store, pack_overlay, &local_model, &mut prob_cache,
    )
}

/// Score splitting a single 4-key CJK span at `span_index` into two 2-key spans (`4 -> 2+2`).
#[allow(clippy::too_many_arguments)]
fn score_single4_split_2_2(
    top1: &CandidateView,
    span_index: usize,
    raw_start: usize,
    raw_code: &str,
    config: &DecodeConfig,
    scheme: InputScheme,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    pack_overlay: &PackOverlay,
    local_model: &LocalSentenceModel,
    prob_cache: &mut Option<FivegramProbCache>,
) -> Option<ResegmentCandidate> {
    if raw_code.len() != 4 {
        return None;
    }
    let (left_char, right_char, score) = pick_best_resegment_pair(
        &raw_code[..2], &raw_code[2..4], raw_code, scheme, dict, store,
        |lc, rc| local_model.eval_split_pair_delta(span_index, lc, rc, dict, lm, pack_overlay, prob_cache),
    )?;
    // Match the decoder's per-character length reward so adding a span competes fairly with adjacent pairs.
    let extra_char_rew = if lm.has_fivegram() { 2.05 } else { config.char_reward }
        + if scheme == InputScheme::MohuZrm {
            if lm.has_fivegram() { 1.45 } else if top1.consumed_keys >= 6 { 2.00 } else { 0.85 }
        } else {
            0.0
        };
    Some(ResegmentCandidate {
        left_span_idx: span_index,
        right_span_idx: span_index,
        left_raw_range: raw_start..(raw_start + 2),
        right_raw_range: (raw_start + 2)..(raw_start + 4),
        new_left_len: 2,
        left_char,
        right_char,
        score: score + extra_char_rew,
    })
}

/// Build top 1-2 plausible exact-key resegmentation candidates (`2+3 <-> 3+2`, `3+1 <-> 2+2`, `4 -> 2+2`, etc.)
/// for `span_index` (when clean: `aux == ""` and `!editing_raw`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_resegment_candidates(
    top1: &CandidateView,
    span_index: usize,
    pinned_ranges: &[Range<usize>],
    config: &DecodeConfig,
    scheme: InputScheme,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    model_history: &str,
    pack_overlay: &PackOverlay,
) -> Vec<ResegmentCandidate> {
    let Some(cur_sp) = top1.spans.get(span_index) else { return Vec::new() };
    if !is_resegmentable_cjk_span(cur_sp) {
        return Vec::new();
    }
    let intervals = compute_span_key_intervals(&top1.spans);
    let mut pairs = Vec::with_capacity(2);
    if span_index > 0 {
        pairs.push((span_index - 1, span_index));
    }
    if span_index + 1 < top1.spans.len() {
        pairs.push((span_index, span_index + 1));
    }

    let local_model = LocalSentenceModel::build(&top1.spans, model_history, dict, lm, pack_overlay);
    let mut prob_cache = lm.has_fivegram().then(|| FivegramProbCache::with_capacity(128));
    let mut out: Vec<ResegmentCandidate> = Vec::new();
    if cur_sp.raw_code.len() == 4
        && !is_range_pinned(pinned_ranges, intervals[span_index].start, intervals[span_index].end)
    {
        if let Some(cand) = score_single4_split_2_2(
            top1, span_index, intervals[span_index].start, &cur_sp.raw_code,
            config, scheme, dict, lm, store, pack_overlay, &local_model, &mut prob_cache,
        ) {
            out.push(cand);
        }
    }
    for (l_idx, r_idx) in pairs {
        let (l_sp, r_sp) = (&top1.spans[l_idx], &top1.spans[r_idx]);
        if !is_resegmentable_cjk_span(l_sp) || !is_resegmentable_cjk_span(r_sp) {
            continue;
        }
        let combined_start = intervals[l_idx].start;
        let combined_end = intervals[r_idx].end;
        if is_range_pinned(pinned_ranges, combined_start, combined_end) {
            continue;
        }
        let mut combined = String::with_capacity(l_sp.raw_code.len() + r_sp.raw_code.len());
        combined.push_str(&l_sp.raw_code);
        combined.push_str(&r_sp.raw_code);
        let total = combined.len();
        if !(4..=7).contains(&total) {
            continue;
        }
        let orig_l = l_sp.raw_code.len();
        for new_l in 2..=4usize {
            if new_l == orig_l || new_l >= total {
                continue;
            }
            let new_r = total - new_l;
            if !(2..=4).contains(&new_r) {
                continue;
            }
            if let Some(cand) = score_resegment_split_with_model(
                top1, l_idx, r_idx, combined_start, &combined, new_l,
                config, scheme, dict, lm, store, pack_overlay, &local_model, &mut prob_cache,
            ) {
                out.push(cand);
            }
        }
    }

    out.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.left_span_idx.cmp(&b.left_span_idx)));
    let mut deduped: Vec<ResegmentCandidate> = Vec::with_capacity(2);
    for c in out {
        if !deduped.iter().any(|x| {
            x.left_span_idx == c.left_span_idx
                && x.right_span_idx == c.right_span_idx
                && x.left_char == c.left_char
                && x.right_char == c.right_char
        }) {
            deduped.push(c);
            if deduped.len() >= 2 {
                break;
            }
        }
    }
    deduped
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

    fn mk_span(raw: &str, surf: &str, kind: SpanKind) -> SpanDebug {
        SpanDebug {
            raw_code: raw.into(),
            surface: surf.into(),
            kind,
            dict_rank: 1,
            lm_score: -3.0,
            tier_delta: 0.0,
            rank_penalty: 0.0,
            cs_delta: 0.0,
            user_delta: 0.0,
            annotation: None,
            total_span_score: -1.4,
        }
    }

    #[test]
    fn test_plan_a_bos_compensation_noise_floor_and_word_chunks_qidanwuyu() {
        let dict = TigerDict::from_yaml(concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n  - stem\n...\n",
            "比\t500000\tvv\n如\t500000\tbd\n说\t500000\tsh\n",
            "我\t2300000\tt\ttu\n用\t600000\tty\n二\t600000\tme\n码\t400000\tmn\n",
            "打\t500000\tua\n奇\t200000\tmz\n蛋\t200000\ttc\n物\t500000\tqn\n语\t500000\tsw\n",
        ))
        .unwrap();
        let lm = ZhLm::from_tsv(concat!(
            "U\t比\t-6.2\nU\t如\t-4.5\nU\t说\t-4.0\nU\t我\t-3.2\nU\t用\t-4.0\n",
            "U\t二\t-4.2\nU\t码\t-4.5\nU\t打\t-4.1\nU\t奇\t-8.8\nU\t蛋\t-8.9\nU\t物\t-4.2\nU\t语\t-4.3\n",
            "B\t比如\t-1.0\nW\t比如\t2.4\nB\t如说\t-1.1\nW\t比如说\t2.8\nB\t说我\t-2.2\n",
            "B\t我用\t-1.2\nW\t我用\t2.0\nB\t用二\t-3.0\nB\t二码\t-1.3\nW\t二码\t2.2\n",
            "B\t码打\t-3.2\nB\t物语\t-1.1\nW\t物语\t2.4\n",
        ));
        let overlay = PackOverlay::default();
        let spans = vec![
            mk_span("vv", "比", SpanKind::Primary2),
            mk_span("bd", "如", SpanKind::Primary2),
            mk_span("sh", "说", SpanKind::Primary2),
            mk_span("tu", "我", SpanKind::Stem2),
            mk_span("ty", "用", SpanKind::Primary2),
            mk_span("me", "二", SpanKind::Primary2),
            mk_span("mn", "码", SpanKind::Primary2),
            mk_span("ua", "打", SpanKind::Primary2),
            mk_span("mz", "奇", SpanKind::Primary2),
            mk_span("tc", "蛋", SpanKind::Primary2),
            mk_span("qn", "物", SpanKind::Primary2),
            mk_span("sw", "语", SpanKind::Primary2),
        ];
        // Tiny tail noise (0.01 < MIN_DISAGREEMENT 0.08) on span 3 ('我') must be clamped to 0.0!
        let mut alt_spans = spans.clone();
        alt_spans[3].surface = "俄".into();
        let cands = vec![
            CandidateView {
                text: "比如说我用二码打奇蛋物语".into(),
                score: -20.0,
                confidence: 0.99,
                comment: None,
                spans: spans.clone(),
                consumed_keys: 24,
                diff_ranges: Vec::new(),
                amend_span_index: None,
                is_regime_fallback: false,
                genuine_score: None,
                is_synthetic_draft: false,
            },
            CandidateView {
                text: "比如说俄用二码打奇蛋物语".into(),
                score: -24.6, // exp(-4.6) ~= 0.01 < 0.08 noise floor!
                confidence: 0.01,
                comment: None,
                spans: alt_spans,
                consumed_keys: 24,
                diff_ranges: Vec::new(),
                amend_span_index: None,
                is_regime_fallback: false,
                genuine_score: None,
                is_synthetic_draft: false,
            },
        ];
        let plan_a = compute_plan_a_suspects(&cands, 24, &[], InputScheme::Tiger, "", &dict, &lm, &overlay);
        assert_eq!(plan_a.info_for_span(3).unwrap().disagreement, 0.0, "noise < 0.08 must clamp to 0.0");
        assert!(!plan_a.info_for_span(0).unwrap().is_hot, "BOS '比' in '比如说' must NOT be flagged hot");
        assert!(!plan_a.info_for_span(3).unwrap().is_hot, "Stem2 '我' in '我用' must NOT be flagged hot");
        assert!(plan_a.info_for_span(8).unwrap().is_hot && plan_a.info_for_span(9).unwrap().is_hot, "OOV '奇蛋' must be hot");
        assert_eq!(plan_a.top_suspect, Some(8), "Tab must land on left edge of '奇蛋' cluster (span 8 '奇')");

        // Deterministic word chunks: 比如说(0) | 我用(3) | 二码(5) | 打(7) | 奇(8) | 蛋(9) | 物语(10).
        let chunks = compute_word_chunks(&spans, &dict, &lm, &overlay);
        assert_eq!(chunks, vec![0, 3, 5, 7, 8, 9, 10]);

        // Healthy sentence with zero genuine suspects -> top_suspect == None.
        let healthy_spans = spans[..5].to_vec(); // `比如说我用`
        let healthy_cands = vec![CandidateView {
            text: "比如说我用".into(),
            score: -10.0,
            confidence: 1.0,
            comment: None,
            spans: healthy_spans,
            consumed_keys: 10,
            diff_ranges: Vec::new(),
            amend_span_index: None,
            is_regime_fallback: false,
            genuine_score: None,
            is_synthetic_draft: false,
        }];
        let healthy_plan = compute_plan_a_suspects(&healthy_cands, 10, &[], InputScheme::Tiger, "", &dict, &lm, &overlay);
        assert_eq!(healthy_plan.top_suspect, None);
    }

    #[test]
    fn test_build_resegment_candidates_exact_3_1_to_2_2_and_zero_fuzzy() {
        let dict = TigerDict::from_yaml(concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "甲\t600000\tabc\n乙\t600000\td\n丙\t500000\tab\n丁\t500000\tcd\n",
        ))
        .unwrap();
        let lm = ZhLm::from_tsv("U\t甲\t-3.5\nU\t乙\t-3.5\nU\t丙\t-4.0\nU\t丁\t-4.0\nB\t丙丁\t-1.0\nW\t丙丁\t2.2\n");
        let store = UserStore::open_in_memory().unwrap();
        let overlay = PackOverlay::default();
        let top1 = CandidateView {
            text: "甲乙".into(),
            score: -8.0,
            confidence: 1.0,
            comment: None,
            spans: vec![mk_span("abc", "甲", SpanKind::Primary3), mk_span("d", "乙", SpanKind::Single1)],
            consumed_keys: 4,
            diff_ranges: Vec::new(),
            amend_span_index: None,
            is_regime_fallback: false,
            genuine_score: None,
            is_synthetic_draft: false,
        };
        let resegs = build_resegment_candidates(
            &top1, 0, &[], &DecodeConfig::default(), InputScheme::Tiger, &dict, &lm, &store, "", &overlay,
        );
        assert_eq!(resegs.len(), 1);
        assert_eq!((resegs[0].left_char, resegs[0].right_char, resegs[0].left_raw_range.clone(), resegs[0].right_raw_range.clone()),
            ('丙', '丁', 0..2, 2..4));
    }

    #[test]
    fn test_p2_5_mohu_zrm_3_1_incomplete_tail_resegment_to_2_2() {
        let dict = TigerDict::from_yaml_for_scheme(
            concat!(
                "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
                "甲\t600000\tabca\n",
                "丙\t500000\tabxx\n",
                "丁\t400000\tcdyy\n",
                "戊\t500000\tcdzz\n",
            ),
            InputScheme::MohuZrm,
        )
        .unwrap();
        let lm = ZhLm::from_tsv(
            "U\t甲\t-3.5\nU\t丙\t-4.0\nU\t丁\t-4.2\nU\t戊\t-4.0\nB\t丙丁\t-0.6\nW\t丙丁\t2.6\nB\t丙戊\t-5.0\n",
        );
        let store = UserStore::open_in_memory().unwrap();
        let overlay = PackOverlay::default();
        let top1 = CandidateView {
            text: "甲d".into(),
            score: -10.0,
            confidence: 1.0,
            comment: None,
            spans: vec![
                mk_span("abc", "甲", SpanKind::Primary3),
                mk_span("d", "d", SpanKind::IncompleteTail),
            ],
            consumed_keys: 4,
            diff_ranges: Vec::new(),
            amend_span_index: None,
            is_regime_fallback: false,
            genuine_score: None,
            is_synthetic_draft: false,
        };
        assert!(is_resegmentable_cjk_span(&top1.spans[1]));
        for focus_idx in [0usize, 1usize] {
            let resegs = build_resegment_candidates(
                &top1, focus_idx, &[], &DecodeConfig { input_scheme: InputScheme::MohuZrm, ..DecodeConfig::default() },
                InputScheme::MohuZrm, &dict, &lm, &store, "", &overlay,
            );
            assert_eq!(resegs.len(), 1);
            // Bigram/cohesion `丙丁` must outscore higher-unigram `丙戊`, proving `IncompleteTail` side is scored!
            assert_eq!(
                (resegs[0].left_char, resegs[0].right_char, resegs[0].left_raw_range.clone(), resegs[0].right_raw_range.clone()),
                ('丙', '丁', 0..2, 2..4),
            );
        }
    }

    #[test]
    fn test_compute_slot_focus_valid_aux_mask_tiger_and_mohu_and_hide() {
        let tiger_dict = TigerDict::from_yaml(concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "木\t500000\taask\n",
            "林\t500000\taask\n",
            "本\t300000\taabt\n",
            "末\t10\taaz\n",
        ))
        .unwrap();
        let store = UserStore::open_in_memory().unwrap();
        let cfg = DecodeConfig::default();
        let top1 = CandidateView {
            text: "木".into(),
            score: -1.0,
            confidence: 1.0,
            comment: None,
            spans: vec![mk_span("aa", "木", SpanKind::Primary2)],
            consumed_keys: 2,
            diff_ranges: Vec::new(),
            amend_span_index: None,
            is_regime_fallback: false,
            genuine_score: None,
            is_synthetic_draft: false,
        };

        // editing_raw == true strictly returns 0.
        assert_eq!(
            compute_slot_focus_valid_aux_mask(&top1, 0, "", true, &cfg, InputScheme::Tiger, &tiger_dict, &store),
            0
        );

        // Next aux key from "aa" -> `s` (aask), `b` (aabt), `z` (aaz; rare allowed because SlotFocus uses allow_rare=true).
        let expected_aa = (1u32 << (b's' - b'a')) | (1u32 << (b'b' - b'a')) | (1u32 << (b'z' - b'a'));
        assert_eq!(
            compute_slot_focus_valid_aux_mask(&top1, 0, "", false, &cfg, InputScheme::Tiger, &tiger_dict, &store),
            expected_aa
        );
        // After locked aux "s", only `k` matches "aask".
        assert_eq!(
            compute_slot_focus_valid_aux_mask(&top1, 0, "s", false, &cfg, InputScheme::Tiger, &tiger_dict, &store),
            1u32 << (b'k' - b'a')
        );
        // Once raw_code + aux hits 4 keys, returns 0.
        assert_eq!(
            compute_slot_focus_valid_aux_mask(&top1, 0, "sk", false, &cfg, InputScheme::Tiger, &tiger_dict, &store),
            0
        );
        // Hiding the only match for "aaz" drops `z` from the mask.
        store.hide_candidate(InputScheme::Tiger, Some("aaz"), "末").unwrap();
        assert_eq!(
            compute_slot_focus_valid_aux_mask(&top1, 0, "", false, &cfg, InputScheme::Tiger, &tiger_dict, &store),
            (1u32 << (b's' - b'a')) | (1u32 << (b'b' - b'a'))
        );

        // Full 26-key mask normalizes to 0.
        assert_eq!(normalize_legal_key_mask(0x03ff_ffff), 0);
        assert_eq!(normalize_legal_key_mask(0xffff_ffff), 0);
        assert_eq!(normalize_legal_key_mask(0), 0);
    }

    #[test]
    fn test_build_resegment_candidates_single_4code_to_2_2_and_cruise_guard() {
        let dict = TigerDict::from_yaml_for_scheme(
            concat!(
                "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
                "八\t740031\tbahb\n",
                "把\t3798288\tbaum\n",
                "候\t2064968\thbjg\n",
                "后\t6544446\thbxf\n",
            ),
            InputScheme::MohuZrm,
        )
        .unwrap();
        let lm = ZhLm::from_tsv(
            "U\t八\t-4.5\nU\t把\t-3.8\nU\t候\t-4.5\nU\t后\t-3.5\nB\t把候\t-0.6\nW\t把候\t2.6\nB\t把后\t-5.0\n",
        );
        let store = UserStore::open_in_memory().unwrap();
        let overlay = PackOverlay::default();
        let cfg = DecodeConfig { input_scheme: InputScheme::MohuZrm, ..DecodeConfig::default() };
        let top1 = CandidateView {
            text: "八".into(),
            score: -4.5,
            confidence: 1.0,
            comment: None,
            spans: vec![mk_span("bahb", "八", SpanKind::Primary4)],
            consumed_keys: 4,
            diff_ranges: Vec::new(),
            amend_span_index: None,
            is_regime_fallback: false,
            genuine_score: None,
            is_synthetic_draft: false,
        };
        let resegs = build_resegment_candidates(&top1, 0, &[], &cfg, InputScheme::MohuZrm, &dict, &lm, &store, "", &overlay);
        assert_eq!(resegs.len(), 1);
        assert_eq!(
            (resegs[0].left_span_idx, resegs[0].right_span_idx, resegs[0].left_raw_range.clone(), resegs[0].right_raw_range.clone(), resegs[0].left_char, resegs[0].right_char),
            (0, 0, 0..2, 2..4, '把', '候'),
        );
        // Pinned 0..4 suppresses redundant split suggestion.
        let pinned = build_resegment_candidates(&top1, 0, &[0..4], &cfg, InputScheme::MohuZrm, &dict, &lm, &store, "", &overlay);
        assert!(pinned.is_empty());
        // Missing right 2-code side produces no split candidate.
        let no_split = CandidateView {
            spans: vec![mk_span("bazz", "八", SpanKind::Primary4)],
            ..top1
        };
        assert!(build_resegment_candidates(&no_split, 0, &[], &cfg, InputScheme::MohuZrm, &dict, &lm, &store, "", &overlay).is_empty());
    }

    #[test]
    fn test_build_resegment_mid_sentence_4_to_2_2_keeps_top2_with_char_reward() {
        // Mid-sentence MohuZrm `woykbahbge` focused at `bahb` (span 2): competing low-frequency
        // adjacent splits (`ykb+ahb`, `ykba+hb`, `bah+bge`, `ba+hbge`) would crowd out `把候`
        // without the single-char length reward (`char_reward + 2.00 = 3.60` for Mohu 3-gram >= 6 keys).
        let dict = TigerDict::from_yaml_for_scheme(
            concat!(
                "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
                "我\t9000000\twotr\n",
                "应\t5000000\tykgg\n",
                "八\t740031\tbahb\n",
                "个\t8000000\tgejr\n",
                "把\t3798288\tbaum\n",
                "候\t2064968\thbjg\n",
                "后\t6544446\thbxf\n",
                "甲\t1000\tykb\n",
                "乙\t1000\tahb\n",
                "丙\t1000\tykba\n",
                "丁\t1000\thb\n",
                "戊\t1000\tbah\n",
                "己\t1000\tbge\n",
                "庚\t1000\thbge\n",
            ),
            InputScheme::MohuZrm,
        )
        .unwrap();
        let lm = ZhLm::from_tsv(concat!(
            "U\t我\t-2.5\nU\t应\t-3.5\nU\t八\t-4.5\nU\t个\t-2.8\n",
            "U\t把\t-3.8\nU\t候\t-4.5\nU\t后\t-3.5\n",
            "U\t甲\t-5.0\nU\t乙\t-5.0\nU\t丙\t-5.0\nU\t丁\t-5.0\n",
            "U\t戊\t-5.0\nU\t己\t-5.0\nU\t庚\t-5.0\n",
            "B\t我应\t-2.0\nB\t应八\t-2.5\nB\t八个\t-2.5\n",
            "B\t我甲\t-2.2\nB\t甲乙\t-1.8\nB\t乙个\t-2.2\n",
            "B\t我丙\t-2.3\nB\t丙丁\t-1.9\nB\t丁个\t-2.3\n",
            "B\t应戊\t-2.3\nB\t戊己\t-1.9\nB\t应把\t-2.4\nB\t把庚\t-1.9\n",
            "B\t把候\t-2.8\nB\t候个\t-2.6\nB\t把后\t-3.5\nB\t后个\t-3.0\n",
        ));
        let store = UserStore::open_in_memory().unwrap();
        let overlay = PackOverlay::default();
        let cfg = DecodeConfig { input_scheme: InputScheme::MohuZrm, ..DecodeConfig::default() };
        let top1 = CandidateView {
            text: "我应八个".into(),
            score: -10.0,
            confidence: 1.0,
            comment: None,
            spans: vec![
                mk_span("wo", "我", SpanKind::Primary2),
                mk_span("yk", "应", SpanKind::Primary2),
                mk_span("bahb", "八", SpanKind::Primary4),
                mk_span("ge", "个", SpanKind::Primary2),
            ],
            consumed_keys: 10,
            diff_ranges: Vec::new(),
            amend_span_index: None,
            is_regime_fallback: false,
            genuine_score: None,
            is_synthetic_draft: false,
        };
        let resegs = build_resegment_candidates(&top1, 2, &[], &cfg, InputScheme::MohuZrm, &dict, &lm, &store, "", &overlay);
        assert_eq!(resegs.len(), 2);
        assert!(
            resegs.iter().any(|r| {
                r.left_span_idx == 2
                    && r.right_span_idx == 2
                    && matches!((r.left_char, r.right_char), ('把', '候') | ('把', '后'))
            }),
            "expected mid-sentence 4->2+2 split ('把候'/'把后') in Top-2, got: {resegs:?}"
        );
    }
}
