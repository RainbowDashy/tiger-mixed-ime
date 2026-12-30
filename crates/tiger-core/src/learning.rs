use std::borrow::Cow;
use std::ops::Range;

use tiger_store::{
    is_function_cjk_char, is_valid_personal_entity, CommitSpanRecord, DraftWriteMode,
    LearningBatchAction, UserStore, MOHU_ZRM_CODE_PREFIX,
};
pub use tiger_store::{
    encode_regime_tag, DraftWriteMode as LearningDraftWriteMode, REGIME_FIVEGRAM, REGIME_NEURAL,
    REGIME_NEURAL_TIER_MASK, REGIME_NEURAL_TIER_SHIFT, REGIME_TWO_CODE,
};
use tiger_types::{InputScheme, LearningPrivacyMode, SpanDebug, SpanKind};

use crate::decoder::scheme_code_key;
use crate::dict::TigerDict;
use crate::lm::{is_cjk_char, ZhLm};
use crate::packs::PackOverlay;
use crate::Engine;

/// UI-agnostic explicit mid-sentence amend correction event (Wave 2 contract).
/// Consumed only on final sentence commit; discarded on `Escape` cancel.
#[derive(Debug, Clone, PartialEq)]
pub struct AmendCorrection {
    pub scheme: InputScheme,
    /// Unprefixed lowercase ASCII bare code (single-span bare code or concatenated canonical 2-code).
    pub bare_code: String,
    /// Baseline canonical simplified surface before amend.
    pub rejected_surface: String,
    /// Target canonical simplified surface after amend.
    pub preferred_surface: String,
    /// `[start, end)` span indices in committed `chosen.spans`.
    pub span_range: Range<usize>,
    /// Non-negative true score gap `(S_rejected - S_preferred).max(0.0)`; `None` if outside pool.
    pub score_gap: Option<f64>,
    /// Shared decoding regime bitmask (`REGIME_TWO_CODE | REGIME_FIVEGRAM | REGIME_NEURAL | neural_tier`).
    pub regime_tag: u8,
    /// Aux key count: `0 = digit_pick`, `1 = aux1`, `2 = aux2`.
    pub aux_len: u8,
    /// Immediately preceding simplified CJK char resolved at final commit time.
    pub left_cjk: Option<char>,
}

/// Effective accepted result of an [`AmendCorrection`] after revalidation and boundary resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcceptedAmendSummary {
    pub covered_range: Range<usize>,
    pub canonical_bare_code: String,
    pub effective_rejected: String,
    pub effective_preferred: String,
    pub recorded_entity: bool,
    pub probe_draft_range: Option<Range<usize>>,
}

/// Result of unified entity boundary resolution across override, retype, and amend planners.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedEntityBoundary {
    /// Final `[lo, hi)` span range to persist as a permanent personal entity / paired correction.
    pub entity_range: Range<usize>,
    /// Optional Rule-3 speculative 4-char canonical 2-code `StageOnly` draft range.
    pub probe_draft_range: Option<Range<usize>>,
}

#[inline]
pub fn engine_regime_tag(engine: &Engine, is_two_code: bool) -> u8 {
    let neural_tier = match engine.lm.neural.as_ref() {
        None => 0,
        Some(nn) if nn.d_model <= 512 => 2,
        Some(nn) if nn.d_model <= 768 => 3,
        Some(_) => 4,
    };
    encode_regime_tag(is_two_code, engine.has_fivegram(), engine.has_neural(), neural_tier)
}

#[inline]
pub fn is_cjk_tiger_span_kind(kind: SpanKind) -> bool {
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
pub fn strip_scheme_prefix(raw: &str) -> &str {
    let mut s = raw;
    while let Some(rest) = s.strip_prefix(MOHU_ZRM_CODE_PREFIX) {
        s = rest;
    }
    s
}

#[inline]
pub fn normalize_bare_code(raw: &str) -> String {
    strip_scheme_prefix(raw)
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

#[inline]
pub fn single_cjk_char(s: &str) -> Option<char> {
    let mut chars = s.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) if is_cjk_char(c) => Some(c),
        _ => None,
    }
}

/// Returns `true` if `a != b` and both belong to a context-free symmetric homocode group
/// (`你/您`, `他/她/它`, `的/地/得`, `那/哪`).
#[inline]
pub fn same_symmetry_group(a: char, b: char) -> bool {
    if a == b {
        return false;
    }
    const GROUPS: [&[char]; 4] = [
        &['你', '您'],
        &['他', '她', '它'],
        &['的', '地', '得'],
        &['那', '哪'],
    ];
    GROUPS.iter().any(|g| g.contains(&a) && g.contains(&b))
}

/// Returns `true` if `rejected` and `preferred` have equal char length, at least one diff,
/// and every differing pair falls inside `same_symmetry_group`.
pub fn is_symmetry_only_diff(rejected: &str, preferred: &str) -> bool {
    let (mut ri, mut pi) = (rejected.chars(), preferred.chars());
    let mut any_diff = false;
    loop {
        match (ri.next(), pi.next()) {
            (None, None) => return any_diff,
            (Some(rc), Some(pc)) => {
                if rc != pc {
                    if !same_symmetry_group(rc, pc) {
                        return false;
                    }
                    any_diff = true;
                }
            }
            _ => return false,
        }
    }
}

/// Extract canonical 2-code string and surface from `2..=6` single-CJK Tiger/Mohu spans.
/// Returns `Some(had_long_code)` where `had_long_code` is `true` if any span had `>= 3` keys.
pub fn fill_canonical_2code(
    spans: &[SpanDebug],
    scheme: InputScheme,
    canon: &mut String,
    surface: &mut String,
) -> Option<bool> {
    if !(2..=6).contains(&spans.len()) {
        return None;
    }
    canon.clear();
    surface.clear();
    let (mut had_long_code, mut has_content_cjk) = (false, false);
    for sp in spans {
        if !is_cjk_tiger_span_kind(sp.kind) {
            return None;
        }
        let ch = single_cjk_char(&sp.surface)?;
        let raw_bytes = sp.raw_code.as_bytes();
        if raw_bytes.len() < 2 || !raw_bytes.iter().all(u8::is_ascii_alphabetic) {
            return None;
        }
        let (b0, b1) = (raw_bytes[0].to_ascii_lowercase(), raw_bytes[1].to_ascii_lowercase());
        if scheme == InputScheme::Tiger && ch == '您' && b0 == b'j' && b1 == b'x' {
            return None;
        }
        canon.push(b0 as char);
        canon.push(b1 as char);
        surface.push(ch);
        had_long_code |= raw_bytes.len() >= 3;
        has_content_cjk |= !is_function_cjk_char(ch);
    }
    has_content_cjk.then_some(had_long_code)
}

pub fn extract_canonical_2code(spans: &[SpanDebug], scheme: InputScheme) -> Option<(String, String, bool)> {
    let mut canon = String::with_capacity(spans.len() * 2);
    let mut surface = String::with_capacity(spans.len() * 3);
    let had_long_code = fill_canonical_2code(spans, scheme, &mut canon, &mut surface)?;
    Some((canon, surface, had_long_code))
}

/// Extract canonical 2-code sequence from `(raw_code, surface, kind)` tuples (for `PendingRetype` alignment).
pub fn extract_canonical_2code_sequence<'a>(
    items: impl IntoIterator<Item = (&'a str, &'a str, SpanKind)>,
) -> Option<Vec<([u8; 2], char)>> {
    let mut out = Vec::new();
    for (rc, surf, kind) in items {
        if !is_cjk_tiger_span_kind(kind) {
            return None;
        }
        let ch = single_cjk_char(surf)?;
        let bare = normalize_bare_code(rc);
        let bytes = bare.as_bytes();
        if bytes.len() < 2 || !bytes.iter().all(u8::is_ascii_alphabetic) {
            return None;
        }
        out.push(([bytes[0], bytes[1]], ch));
    }
    (!out.is_empty()).then_some(out)
}

#[inline]
fn content_cjk_span_char(sp: &SpanDebug) -> Option<char> {
    if !is_cjk_tiger_span_kind(sp.kind) {
        return None;
    }
    let ch = single_cjk_char(&sp.surface)?;
    let bytes = sp.raw_code.as_bytes();
    (!is_function_cjk_char(ch) && bytes.len() >= 2 && bytes.iter().all(u8::is_ascii_alphabetic))
        .then_some(ch)
}

/// Expand a single-char diverging index `idx` within `committed_spans` into a minimal `2..=3`-char
/// content-CJK chunk (`len <= 6`, non-function CJK boundaries), stopping at `blocked_neighbors`.
pub fn expand_single_char_diverging_window_bounded(
    committed_spans: &[SpanDebug],
    idx: usize,
    rejected_char: Option<char>,
    lm: &ZhLm,
    pack_overlay: Option<&PackOverlay>,
    blocked_neighbors: &[bool],
) -> Option<Range<usize>> {
    let sp = committed_spans.get(idx)?;
    let chosen_ch = content_cjk_span_char(sp)?;
    if rejected_char.is_some_and(|rej| same_symmetry_group(rej, chosen_ch)) {
        return None;
    }

    let mut run_lo = idx;
    while run_lo > 0
        && !blocked_neighbors.get(run_lo - 1).copied().unwrap_or(false)
        && content_cjk_span_char(&committed_spans[run_lo - 1]).is_some()
    {
        run_lo -= 1;
    }
    let mut run_hi = idx + 1;
    while run_hi < committed_spans.len()
        && !blocked_neighbors.get(run_hi).copied().unwrap_or(false)
        && content_cjk_span_char(&committed_spans[run_hi]).is_some()
    {
        run_hi += 1;
    }

    let run_len = run_hi - run_lo;
    if run_len < 2 {
        return None;
    }
    let truncated_by_block = (run_lo > 0 && blocked_neighbors.get(run_lo - 1).copied().unwrap_or(false))
        || (run_hi < committed_spans.len() && blocked_neighbors.get(run_hi).copied().unwrap_or(false));
    if run_len <= 2 || (run_len == 3 && !truncated_by_block) {
        return Some(run_lo..run_hi);
    }

    let char_at = |i: usize| single_cjk_char(&committed_spans[i].surface).unwrap_or('\0');
    let is_known_pair = |a: char, b: char| lm.is_partitionable_known_phrase(&[a, b], pack_overlay);
    let left_known = idx > run_lo && {
        let l = char_at(idx - 1);
        rejected_char.is_some_and(|r| is_known_pair(l, r)) || is_known_pair(l, chosen_ch)
    };
    let right_known = idx + 1 < run_hi && {
        let r = char_at(idx + 1);
        rejected_char.is_some_and(|rej| is_known_pair(rej, r)) || is_known_pair(chosen_ch, r)
    };

    let (mut lo, mut hi) = (idx, idx + 1);
    if (left_known && !right_known) || hi >= run_hi {
        lo -= 1;
        if lo > run_lo && hi - lo < 3 && is_known_pair(char_at(lo - 1), char_at(lo)) {
            lo -= 1;
        }
    } else {
        hi += 1;
        if hi < run_hi && hi - lo < 3 && is_known_pair(char_at(hi - 1), char_at(hi)) {
            hi += 1;
        }
    }
    ((2..=6).contains(&(hi - lo))).then_some(lo..hi)
}

pub fn expand_single_char_diverging_window(
    committed_spans: &[SpanDebug],
    idx: usize,
    rejected_char: Option<char>,
    lm: &ZhLm,
    pack_overlay: Option<&PackOverlay>,
) -> Option<Range<usize>> {
    expand_single_char_diverging_window_bounded(committed_spans, idx, rejected_char, lm, pack_overlay, &[])
}

/// Unified entity boundary resolution implementing:
/// - **Rule 1**: Standalone short (`2..=4` content-CJK) OOV utterance whole-span preservation
///   without absorbing unchanged left prefixes on multi-char diffs or known left prefixes.
/// - **Rule 2**: Rightward-only absorption of an isolated OOV single-char fragment (`hi - lo >= 2`,
///   `len <= 6`) that neither pairs with `spans[hi-1]` nor starts a right-adjacent `2..=4`-char known word.
/// - **Rule 3**: Long-sentence (`len > 4`) 2-char OOV entity + trailing known 2-char word emits a
///   zero-risk 4-char canonical 2-code `StageOnly` draft probe without altering the 2-char entity.
#[allow(clippy::too_many_arguments)]
pub fn resolve_entity_boundary(
    committed_spans: &[SpanDebug],
    diff_range: Range<usize>,
    rejected_for_single: Option<char>,
    has_kept_prefix: bool,
    scheme: InputScheme,
    dict: &TigerDict,
    lm: &ZhLm,
    pack_overlay: Option<&PackOverlay>,
    blocked: &[bool],
) -> Option<ResolvedEntityBoundary> {
    let n = committed_spans.len();
    if diff_range.is_empty() || diff_range.end > n {
        return None;
    }
    if (diff_range.start..diff_range.end).any(|i| blocked.get(i).copied().unwrap_or(false)) {
        return None;
    }
    let adapter = SchemeLearningAdapter::new(scheme);

    // Rule 1: Standalone short utterance (2..=4 content-CJK spans).
    if (2..=4).contains(&n)
        && !has_kept_prefix
        && !(0..n).any(|i| blocked.get(i).copied().unwrap_or(false))
        && !adapter.spans_contain_tiger_jx_nin(committed_spans)
    {
        let mut all_chars = ['\0'; 4];
        let mut all_content = true;
        for (i, sp) in committed_spans.iter().enumerate() {
            match content_cjk_span_char(sp) {
                Some(ch) => all_chars[i] = ch,
                None => {
                    all_content = false;
                    break;
                }
            }
        }
        let single_sym_veto = diff_range.len() == 1
            && rejected_for_single.is_some_and(|r| same_symmetry_group(r, all_chars[diff_range.start]));
        if all_content
            && !single_sym_veto
            && !lm.is_partitionable_known_phrase(&all_chars[..n], pack_overlay)
        {
            let allow_whole = if diff_range.start == 0 {
                true
            } else if diff_range.len() == 1 && n >= 3 {
                let left_end = diff_range.start;
                !lm.is_partitionable_known_phrase(&all_chars[..left_end], pack_overlay)
                    && (left_end < 2 || !lm.is_partitionable_known_phrase(&all_chars[..2], pack_overlay))
            } else {
                false
            };
            if allow_whole {
                return Some(ResolvedEntityBoundary {
                    entity_range: 0..n,
                    probe_draft_range: None,
                });
            }
        }
    }

    // Base window: single-char expansion or validated multi-char content-CJK diff.
    let (lo, mut hi) = if diff_range.len() == 1 {
        let exp = expand_single_char_diverging_window_bounded(
            committed_spans,
            diff_range.start,
            rejected_for_single,
            lm,
            pack_overlay,
            blocked,
        )?;
        (exp.start, exp.end)
    } else {
        if !(diff_range.start..diff_range.end)
            .all(|i| content_cjk_span_char(&committed_spans[i]).is_some())
        {
            return None;
        }
        (diff_range.start, diff_range.end)
    };

    if hi - lo < 2 || hi - lo > 6 || adapter.spans_contain_tiger_jx_nin(&committed_spans[lo..hi]) {
        return None;
    }

    // Rule 2: Strictly rightward absorption of an isolated OOV single-char fragment.
    if hi - lo >= 2 && hi - lo < 6 && hi < n && !blocked.get(hi).copied().unwrap_or(false) {
        if let Some(c) = content_cjk_span_char(&committed_spans[hi]) {
            let starts_right_known_word = if hi + 1 < n {
                let mut right_buf = [c, '\0', '\0', '\0'];
                let mut right_len = 1usize;
                for k in 1..4usize.min(n - hi) {
                    let sp_next = &committed_spans[hi + k];
                    if is_cjk_tiger_span_kind(sp_next.kind) {
                        if let Some(nc) = single_cjk_char(&sp_next.surface) {
                            right_buf[right_len] = nc;
                            right_len += 1;
                            continue;
                        }
                    }
                    break;
                }
                let pair_coh = right_len >= 2 && lm.pair_cohesion(c, right_buf[1]) > 0.0;
                pair_coh
                    || (2..=right_len)
                        .any(|k| lm.is_partitionable_known_phrase(&right_buf[..k], pack_overlay))
            } else {
                false
            };

            if !starts_right_known_word {
                if let Some(pc) = content_cjk_span_char(&committed_spans[hi - 1]) {
                    let prev_pair_known = lm.is_partitionable_known_phrase(&[pc, c], pack_overlay)
                        || lm.pair_cohesion(pc, c) > 0.0;
                    let exp_len = hi + 1 - lo;
                    let mut exp_chars = ['\0'; 6];
                    let mut all_exp_cjk = exp_len <= 6;
                    if all_exp_cjk {
                        for (k, sp) in committed_spans[lo..=hi].iter().enumerate() {
                            match content_cjk_span_char(sp) {
                                Some(ch) => exp_chars[k] = ch,
                                None => {
                                    all_exp_cjk = false;
                                    break;
                                }
                            }
                        }
                    }
                    let sp_r = &committed_spans[hi];
                    let is_isolated_fragment = if lm.has_kn_meta() {
                        lm.unigram_ln_prob(c, dict) < -7.2
                            && (lm.has_fivegram() || sp_r.lm_score < -6.5)
                    } else {
                        sp_r.lm_score < -6.5
                            || (diff_range.len() >= 2 && sp_r.lm_score <= lm.unigram_ln_prob(c, dict) + 0.15)
                    };
                    if !prev_pair_known
                        && all_exp_cjk
                        && is_isolated_fragment
                        && !lm.is_partitionable_known_phrase(&exp_chars[..exp_len], pack_overlay)
                        && !adapter.spans_contain_tiger_jx_nin(&committed_spans[lo..=hi])
                    {
                        hi += 1;
                    }
                }
            }
        }
    }

    // Rule 3: Long-sentence 2-char OOV + trailing known 2-char word -> zero-risk 4-char draft probe.
    let probe_draft_range = if n > 4
        && hi - lo == 2
        && hi + 2 <= n
        && !blocked.get(hi).copied().unwrap_or(false)
        && !blocked.get(hi + 1).copied().unwrap_or(false)
        && (hi + 2 == n || content_cjk_span_char(&committed_spans[hi + 2]).is_none())
    {
        match (
            content_cjk_span_char(&committed_spans[lo]),
            content_cjk_span_char(&committed_spans[lo + 1]),
            content_cjk_span_char(&committed_spans[hi]),
            content_cjk_span_char(&committed_spans[hi + 1]),
        ) {
            (Some(c0), Some(c1), Some(r0), Some(r1))
                if !lm.is_partitionable_known_phrase(&[c0, c1], pack_overlay)
                    && lm.is_partitionable_known_phrase(&[r0, r1], pack_overlay)
                    && !lm.is_partitionable_known_phrase(&[c0, c1, r0, r1], pack_overlay)
                    && !adapter.spans_contain_tiger_jx_nin(&committed_spans[lo..hi + 2]) =>
            {
                Some(lo..hi + 2)
            }
            _ => None,
        }
    } else {
        None
    };

    Some(ResolvedEntityBoundary {
        entity_range: lo..hi,
        probe_draft_range,
    })
}

/// Scheme-specific learning policy adapter encapsulating structural differences between
/// `InputScheme::Tiger` and `InputScheme::MohuZrm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchemeLearningAdapter {
    scheme: InputScheme,
}

impl SchemeLearningAdapter {
    #[inline]
    pub const fn new(scheme: InputScheme) -> Self {
        Self { scheme }
    }

    #[inline]
    pub const fn scheme(&self) -> InputScheme {
        self.scheme
    }

    #[inline]
    pub fn code_key<'a>(&self, bare_code: &'a str) -> Cow<'a, str> {
        scheme_code_key(self.scheme, strip_scheme_prefix(bare_code))
    }

    /// Defensive `Tiger + "jx" + "您"` block (Core Invariant #3).
    pub fn is_forbidden_tiger_jx_nin(&self, bare_code: &str, surface: &str) -> bool {
        if self.scheme != InputScheme::Tiger {
            return false;
        }
        let bare = normalize_bare_code(bare_code);
        if bare == "jx" && surface == "您" {
            return true;
        }
        let chars: Vec<char> = surface.chars().collect();
        chars.len() >= 2
            && bare.len() == chars.len() * 2
            && chars.iter().enumerate().any(|(i, &ch)| ch == '您' && &bare[i * 2..i * 2 + 2] == "jx")
    }

    pub fn spans_contain_tiger_jx_nin(&self, spans: &[SpanDebug]) -> bool {
        self.scheme == InputScheme::Tiger
            && spans.iter().any(|sp| sp.surface == "您" && normalize_bare_code(&sp.raw_code) == "jx")
    }

    /// Unified single-slot short-code guard:
    /// - `MohuZrm`: blocks 1-key `Single1`.
    /// - `Tiger`: blocks 1-key `Single1`, `jx -> 您`, and replacing explicit 2-code `dict_rank == 1`
    ///   with a non-explicit derived prefix (`rejected_ch == None` guards any `r1 != preferred_ch`;
    ///   `rejected_ch == Some(rej)` guards `rank1_explicit == Some(rej)` inside multi-span amends).
    fn violates_short_code_guard_slot(
        &self,
        dict: &TigerDict,
        slot_code: &str,
        rejected_ch: Option<char>,
        preferred_ch: char,
    ) -> bool {
        let bare = normalize_bare_code(slot_code);
        if bare.len() == 1 {
            return true;
        }
        if self.scheme != InputScheme::Tiger || bare.len() != 2 {
            return false;
        }
        if bare == "jx" && preferred_ch == '您' {
            return true;
        }
        let (mut rank1_explicit, mut pref_is_explicit) = (None, false);
        for (rank, entry) in dict.active_entries(&bare, false) {
            if rank == 1 && entry.is_explicit_short {
                rank1_explicit = Some(entry.ch);
            }
            if entry.ch == preferred_ch && entry.is_explicit_short {
                pref_is_explicit = true;
            }
        }
        !pref_is_explicit
            && match rejected_ch {
                None => rank1_explicit.is_some_and(|r1| r1 != preferred_ch),
                Some(rej) => rank1_explicit == Some(rej),
            }
    }

    pub fn violates_short_code_guard(&self, dict: &TigerDict, bare_code: &str, preferred_surface: &str) -> bool {
        single_cjk_char(preferred_surface)
            .is_some_and(|ch| self.violates_short_code_guard_slot(dict, bare_code, None, ch))
    }

    pub fn violates_short_code_guard_for_pair(
        &self,
        dict: &TigerDict,
        bare_code: &str,
        rejected: &str,
        preferred: &str,
        preferred_spans: Option<&[SpanDebug]>,
    ) -> bool {
        let bare = normalize_bare_code(bare_code);
        if bare.is_empty() {
            return false;
        }
        if self.is_forbidden_tiger_jx_nin(&bare, preferred)
            || preferred_spans.is_some_and(|s| self.spans_contain_tiger_jx_nin(s))
        {
            return true;
        }
        if single_cjk_char(preferred).is_some() {
            return self.violates_short_code_guard(dict, &bare, preferred);
        }
        let rej_chars: Vec<char> = rejected.chars().collect();
        let pref_chars: Vec<char> = preferred.chars().collect();
        if rej_chars.len() < 2
            || rej_chars.len() != pref_chars.len()
            || !rej_chars.iter().all(|&c| is_cjk_char(c))
            || !pref_chars.iter().all(|&c| is_cjk_char(c))
        {
            return false;
        }
        let aligned_spans = preferred_spans.filter(|s| s.len() == pref_chars.len());
        let use_canon_slots = match aligned_spans {
            Some(spans) => extract_canonical_2code(spans, self.scheme).is_some_and(|(c, _, _)| c == bare),
            None => bare.len() == pref_chars.len() * 2 && bare.bytes().all(|b| b.is_ascii_alphabetic()),
        };
        if !use_canon_slots && aligned_spans.is_none() {
            return false;
        }
        // Length-tiered guard:
        // - `pref_chars.len() <= 2`: strictly enforces `Single1`, `jx -> 您`, and Tiger explicit-2code rank-1.
        // - `pref_chars.len() >= 3`: only enforces `Single1` and `Tiger + "jx" + "您"` (multi-char entities
        //   never write internal `code_habits`, so they cannot pollute single-char 2-code muscle memory).
        let relax_explicit_2code = pref_chars.len() >= 3;
        for (i, (&rc, &pc)) in rej_chars.iter().zip(&pref_chars).enumerate() {
            if let Some(spans) = aligned_spans {
                if normalize_bare_code(&spans[i].raw_code).len() == 1 {
                    return true;
                }
            }
            if rc == pc {
                continue;
            }
            let slot_code = if use_canon_slots {
                match bare.get(i * 2..i * 2 + 2) {
                    Some(s) => s,
                    None => continue,
                }
            } else {
                aligned_spans.unwrap()[i].raw_code.as_str()
            };
            let norm_slot = normalize_bare_code(slot_code);
            if norm_slot.len() == 1 || (self.scheme == InputScheme::Tiger && norm_slot == "jx" && pc == '您') {
                return true;
            }
            if !relax_explicit_2code && self.violates_short_code_guard_slot(dict, slot_code, Some(rc), pc) {
                return true;
            }
        }
        false
    }
}

/// Unified write gate enforcing privacy mode, symmetry guards, Tiger explicit-2code protection,
/// `jx:你 > 您` invariant, Hide never-resurrect, and scheme namespacing across all learning paths.
pub struct LearningWriteGate<'a> {
    store: &'a UserStore,
    dict: &'a TigerDict,
    lm: &'a ZhLm,
    pack_overlay: Option<&'a PackOverlay>,
    adapter: SchemeLearningAdapter,
    privacy_mode: LearningPrivacyMode,
    half_life_ticks: u64,
}

impl<'a> LearningWriteGate<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        store: &'a UserStore,
        dict: &'a TigerDict,
        lm: &'a ZhLm,
        pack_overlay: Option<&'a PackOverlay>,
        scheme: InputScheme,
        privacy_mode: LearningPrivacyMode,
        half_life_ticks: u64,
    ) -> Self {
        Self {
            store,
            dict,
            lm,
            pack_overlay,
            adapter: SchemeLearningAdapter::new(scheme),
            privacy_mode,
            half_life_ticks,
        }
    }

    pub fn for_engine(
        engine: &'a Engine,
        scheme: InputScheme,
        pack_overlay: Option<&'a PackOverlay>,
        privacy_mode: LearningPrivacyMode,
        half_life_ticks: u64,
    ) -> Self {
        let dict = engine.dict_for_scheme(scheme);
        Self::new(&engine.store, dict, &engine.lm, pack_overlay, dict.scheme(), privacy_mode, half_life_ticks)
    }

    #[inline]
    pub fn can_write(&self) -> bool {
        self.privacy_mode == LearningPrivacyMode::ReadWrite
    }

    #[inline]
    pub fn adapter(&self) -> SchemeLearningAdapter {
        self.adapter
    }

    #[inline]
    pub fn half_life_ticks(&self) -> u64 {
        self.half_life_ticks
    }

    #[inline]
    fn is_surface_allowed(&self, bare: &str, surface: &str) -> bool {
        !bare.is_empty()
            && !surface.is_empty()
            && !self.adapter.is_forbidden_tiger_jx_nin(bare, surface)
            && !self.store.is_candidate_hidden(
                self.adapter.scheme(),
                bare,
                crate::filter::traditional_to_simplified_cow(surface).as_ref(),
            )
    }

    /// Validate a `(bare_code, rejected -> preferred)` learning pair, returning normalized `bare` if valid.
    fn validate_pair(
        &self,
        bare_code: &str,
        rejected: &str,
        preferred: &str,
        preferred_spans: Option<&[SpanDebug]>,
        check_pair_short_code: bool,
    ) -> Option<String> {
        if !self.can_write() || rejected.is_empty() || preferred.is_empty() || rejected == preferred {
            return None;
        }
        let bare = normalize_bare_code(bare_code);
        if !self.is_surface_allowed(&bare, preferred) || is_symmetry_only_diff(rejected, preferred) {
            return None;
        }
        if preferred_spans.is_some_and(|s| self.adapter.spans_contain_tiger_jx_nin(s)) {
            return None;
        }
        let short_guard = if check_pair_short_code {
            self.adapter.violates_short_code_guard_for_pair(self.dict, &bare, rejected, preferred, preferred_spans)
        } else {
            self.adapter.violates_short_code_guard(self.dict, &bare, preferred)
        };
        (!short_guard).then_some(bare)
    }

    /// Plan a single-span override (`CommitSpanRecord`) with optional right-adjacent CJK context.
    pub fn plan_span_override_with_next(
        &self,
        rec: &CommitSpanRecord,
        next_char: Option<char>,
    ) -> Vec<LearningBatchAction> {
        if !self.can_write() || !rec.is_active_override || rec.raw_code.is_empty() || rec.surface.is_empty() {
            return Vec::new();
        }
        let bare = strip_scheme_prefix(&rec.raw_code);
        if (rec.is_standalone_single_cjk && !rec.is_modality_or_case_override)
            || !self.is_surface_allowed(bare, &rec.surface)
            || rec.beaten_top1_surface.as_deref().is_some_and(|b| is_symmetry_only_diff(b, &rec.surface))
            || (!rec.is_modality_or_case_override && self.adapter.violates_short_code_guard(self.dict, bare, &rec.surface))
        {
            return Vec::new();
        }
        // Protect singleton substitutions involving a function char against hijacking known words.
        if !rec.is_modality_or_case_override {
            if let Some(pref_ch) = single_cjk_char(&rec.surface) {
                let beaten_ch = rec.beaten_top1_surface.as_deref().and_then(single_cjk_char);
                let involves_func = is_function_cjk_char(pref_ch)
                    || beaten_ch.is_some_and(is_function_cjk_char)
                    || rec.prev_char.is_some_and(is_function_cjk_char);
                if involves_func {
                    let known = |chars: &[char]| self.lm.is_partitionable_known_phrase(chars, self.pack_overlay);
                    let beaten_known = match (rec.prev_char, beaten_ch, next_char) {
                        (Some(p), Some(b), _) if known(&[p, b]) => true,
                        (_, Some(b), Some(n)) if known(&[b, n]) => true,
                        (Some(p), Some(b), Some(n)) if known(&[p, b, n]) => true,
                        _ => false,
                    };
                    if beaten_known {
                        return Vec::new();
                    }
                    if beaten_ch.is_none() && is_function_cjk_char(pref_ch) {
                        let norm_bare = normalize_bare_code(bare);
                        let collides_known = !norm_bare.is_empty()
                            && self.dict.active_entries(&norm_bare, false).take(8).any(|(_, entry)| {
                                entry.ch != pref_ch
                                    && (rec.prev_char.is_some_and(|p| known(&[p, entry.ch]))
                                        || next_char.is_some_and(|n| known(&[entry.ch, n])))
                            });
                        if collides_known {
                            return Vec::new();
                        }
                    }
                }
            }
        }
        let mut normalized = rec.clone();
        normalized.raw_code = self.adapter.code_key(bare).into_owned();
        vec![LearningBatchAction::SpanOverride(normalized)]
    }

    /// Plan a multi-char diverging slice (paired correction + optional personal entity + optional
    /// canonical 2-code `StageOnly` draft) without triple-stacking internal habits/bigrams.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_diverging_slice(
        &self,
        bare_code: &str,
        rejected: &str,
        preferred: &str,
        preferred_spans: Option<&[SpanDebug]>,
        jump_nats: Option<f64>,
        regime_tag: u8,
        include_paired_reject: bool,
        include_positive_entity: bool,
        record_canon_draft: bool,
    ) -> Vec<LearningBatchAction> {
        let Some(bare) = self.validate_pair(bare_code, rejected, preferred, preferred_spans, true) else {
            return Vec::new();
        };
        let mut actions = Vec::with_capacity(3);
        let div_key = self.adapter.code_key(&bare).into_owned();
        if include_paired_reject {
            actions.push(LearningBatchAction::PairedCorrection {
                raw_code: div_key.clone(),
                rejected: rejected.to_string(),
                preferred: preferred.to_string(),
            });
        }
        if include_positive_entity && is_valid_personal_entity(&div_key, preferred) {
            actions.push(LearningBatchAction::PersonalEntity {
                raw_code: div_key,
                surface: preferred.to_string(),
                jump_nats,
            });
        }
        if record_canon_draft {
            if let Some(spans) = preferred_spans {
                if let Some((canon_2code, surf, _)) = extract_canonical_2code(spans, self.adapter.scheme()) {
                    let canon_key = self.adapter.code_key(&canon_2code).into_owned();
                    if canon_2code != bare
                        && surf == preferred
                        && self.is_surface_allowed(&canon_2code, &surf)
                        && is_valid_personal_entity(&canon_key, &surf)
                    {
                        actions.push(LearningBatchAction::DraftOrPromote {
                            raw_code: canon_key,
                            surface: surf,
                            jump_nats,
                            regime_tag,
                            mode: DraftWriteMode::StageOnly,
                            dependent_rejections: Vec::new(),
                        });
                    }
                }
            }
        }
        actions
    }

    pub fn plan_paired_correction_only(
        &self,
        bare_code: &str,
        rejected: &str,
        preferred: &str,
    ) -> Vec<LearningBatchAction> {
        let Some(bare) = self.validate_pair(bare_code, rejected, preferred, None, true) else {
            return Vec::new();
        };
        vec![LearningBatchAction::PairedCorrection {
            raw_code: self.adapter.code_key(&bare).into_owned(),
            rejected: rejected.to_string(),
            preferred: preferred.to_string(),
        }]
    }

    /// Plan staging or promoting a draft phrase together with optional promotion-dependent paired
    /// rejections evaluated atomically under the store write lock.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_draft_or_promote_with_rejections(
        &self,
        bare_code: &str,
        surface: &str,
        competing_surfaces: &[&str],
        candidate_rejections: &[&str],
        jump_nats: Option<f64>,
        regime_tag: u8,
        mode: DraftWriteMode,
    ) -> Vec<LearningBatchAction> {
        if !self.can_write()
            || competing_surfaces
                .iter()
                .any(|comp| !comp.is_empty() && *comp != surface && is_symmetry_only_diff(comp, surface))
        {
            return Vec::new();
        }
        let bare = normalize_bare_code(bare_code);
        if !self.is_surface_allowed(&bare, surface) {
            return Vec::new();
        }
        let key = self.adapter.code_key(&bare).into_owned();
        if !is_valid_personal_entity(&key, surface) {
            return Vec::new();
        }
        let mut dependent_rejections: Vec<(String, String)> = Vec::new();
        if mode != DraftWriteMode::StageOnly {
            for &rej in candidate_rejections {
                if !dependent_rejections.iter().any(|(r, _)| r == rej)
                    && self.validate_pair(&bare, rej, surface, None, false).is_some()
                {
                    dependent_rejections.push((rej.to_string(), surface.to_string()));
                }
            }
        }
        vec![LearningBatchAction::DraftOrPromote {
            raw_code: key,
            surface: surface.to_string(),
            jump_nats,
            regime_tag,
            mode,
            dependent_rejections,
        }]
    }

    /// Revalidate and plan a Wave 2 mid-sentence [`AmendCorrection`] using unified boundary
    /// resolution while bounding expansion at independently overridden neighbors (`blocked_neighbors`).
    pub fn plan_amend_correction_with_blocked_neighbors(
        &self,
        amend: &AmendCorrection,
        committed_spans: &[SpanDebug],
        blocked_neighbors: &[bool],
    ) -> Option<(Vec<LearningBatchAction>, AcceptedAmendSummary)> {
        if amend.scheme != self.adapter.scheme()
            || amend.span_range.is_empty()
            || amend.span_range.end > committed_spans.len()
            || !self.can_write()
            || amend.rejected_surface.is_empty()
            || amend.preferred_surface.is_empty()
            || amend.rejected_surface == amend.preferred_surface
        {
            return None;
        }
        let slice_spans = &committed_spans[amend.span_range.clone()];
        let bare = normalize_bare_code(&amend.bare_code);
        if !self.is_surface_allowed(&bare, &amend.preferred_surface)
            || is_symmetry_only_diff(&amend.rejected_surface, &amend.preferred_surface)
            || self.adapter.spans_contain_tiger_jx_nin(slice_spans)
        {
            return None;
        }
        // Single1 is permanently forbidden at all lengths; Tiger explicit-2code guard is enforced
        // after boundary resolution (length-tiered: strict on len <= 2, relaxed on len >= 3).
        if bare.len() == 1 {
            return None;
        }

        // Revalidate committed simplified surface & raw/canonical codes against `slice_spans`.
        let direct_surface: String = slice_spans.iter().map(|s| s.surface.as_str()).collect();
        let pangu_surface = {
            let mut s = String::with_capacity(direct_surface.len() + 4);
            for sp in slice_spans.iter().filter(|sp| !sp.surface.is_empty()) {
                crate::decoder::append_with_pangu(&mut s, &sp.surface, true);
            }
            s
        };
        if amend.preferred_surface != direct_surface && amend.preferred_surface != pangu_surface {
            return None;
        }
        let code_matches = if amend.span_range.len() == 1 {
            let span_raw = normalize_bare_code(&slice_spans[0].raw_code);
            bare == span_raw
                || (is_cjk_tiger_span_kind(slice_spans[0].kind) && span_raw.len() >= 2 && bare == span_raw[..2])
        } else {
            let concat_raw: String = slice_spans.iter().map(|s| normalize_bare_code(&s.raw_code)).collect();
            bare == concat_raw
                || extract_canonical_2code(slice_spans, self.adapter.scheme())
                    .is_some_and(|(c, _, _)| c == bare)
        };
        if !code_matches {
            return None;
        }

        let jump = amend
            .score_gap
            .filter(|g| g.is_finite() && *g >= 0.0)
            .map_or(2.2, |g| (g + 0.65).clamp(1.0, 5.5));

        let build_splice_rej = |target: &Range<usize>| -> String {
            let mut out = String::new();
            for sp in &committed_spans[target.start..amend.span_range.start] {
                out.push_str(&sp.surface);
            }
            out.push_str(&amend.rejected_surface);
            for sp in &committed_spans[amend.span_range.end..target.end] {
                out.push_str(&sp.surface);
            }
            out
        };

        let is_pure_cjk_amend = if amend.span_range.len() == 1 {
            single_cjk_char(&amend.preferred_surface).is_some()
                && single_cjk_char(&amend.rejected_surface).is_some()
        } else {
            slice_spans
                .iter()
                .all(|sp| is_cjk_tiger_span_kind(sp.kind) && single_cjk_char(&sp.surface).is_some())
        };

        if is_pure_cjk_amend {
            let rej_single = (amend.span_range.len() == 1)
                .then(|| single_cjk_char(&amend.rejected_surface))
                .flatten();
            if let Some(resolved) = resolve_entity_boundary(
                committed_spans,
                amend.span_range.clone(),
                rej_single,
                false,
                self.adapter.scheme(),
                self.dict,
                self.lm,
                self.pack_overlay,
                blocked_neighbors,
            ) {
                let exp_range = resolved.entity_range;
                let exp_spans = &committed_spans[exp_range.clone()];
                if self.adapter.spans_contain_tiger_jx_nin(exp_spans) {
                    return None;
                }
                if let Some((canon_2code, exp_pref, _)) =
                    extract_canonical_2code(exp_spans, self.adapter.scheme())
                {
                    let exp_rej = build_splice_rej(&exp_range);
                    let mut actions = self.plan_diverging_slice(
                        &canon_2code,
                        &exp_rej,
                        &exp_pref,
                        Some(exp_spans),
                        Some(jump),
                        amend.regime_tag,
                        true,
                        true,
                        false,
                    );
                    if actions.is_empty() {
                        return None;
                    }
                    let recorded_entity = actions
                        .iter()
                        .any(|a| matches!(a, LearningBatchAction::PersonalEntity { .. }));
                    let mut emitted_probe_range = None;
                    if recorded_entity {
                        if let Some(probe_range) = resolved.probe_draft_range {
                            if let Some((probe_code, probe_surf, _)) = extract_canonical_2code(
                                &committed_spans[probe_range.clone()],
                                self.adapter.scheme(),
                            ) {
                                let probe_rej = build_splice_rej(&probe_range);
                                let probe_actions = self.plan_draft_or_promote_with_rejections(
                                    &probe_code,
                                    &probe_surf,
                                    &[probe_rej.as_str()],
                                    &[],
                                    Some(jump),
                                    amend.regime_tag,
                                    DraftWriteMode::StageOnly,
                                );
                                if !probe_actions.is_empty() {
                                    actions.extend(probe_actions);
                                    emitted_probe_range = Some(probe_range);
                                }
                            }
                        }
                    }
                    return Some((
                        actions,
                        AcceptedAmendSummary {
                            covered_range: exp_range,
                            canonical_bare_code: canon_2code,
                            effective_rejected: exp_rej,
                            effective_preferred: exp_pref,
                            recorded_entity,
                            probe_draft_range: emitted_probe_range,
                        },
                    ));
                }
            }
        }

        if amend.span_range.len() == 1 {
            let idx = amend.span_range.start;
            let pref_single = single_cjk_char(&amend.preferred_surface);
            let rej_single = single_cjk_char(&amend.rejected_surface);
            if pref_single.is_some() && rej_single.is_some() {
                if self.adapter.violates_short_code_guard(self.dict, &bare, &amend.preferred_surface) {
                    return None;
                }
                let left_cjk = amend.left_cjk?;
                let rec = CommitSpanRecord {
                    prev_char: Some(left_cjk),
                    raw_code: bare.clone(),
                    surface: amend.preferred_surface.clone(),
                    beaten_top1_surface: Some(amend.rejected_surface.clone()),
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: Some(jump),
                };
                let next_cjk = committed_spans
                    .get(idx + 1)
                    .and_then(|sp| sp.surface.chars().next().filter(|&c| is_cjk_char(c)));
                let actions = self.plan_span_override_with_next(&rec, next_cjk);
                return (!actions.is_empty()).then(|| {
                    (
                        actions,
                        AcceptedAmendSummary {
                            covered_range: amend.span_range.clone(),
                            canonical_bare_code: bare,
                            effective_rejected: amend.rejected_surface.clone(),
                            effective_preferred: amend.preferred_surface.clone(),
                            recorded_entity: false,
                            probe_draft_range: None,
                        },
                    )
                });
            }

            let rec = CommitSpanRecord {
                prev_char: amend.left_cjk,
                raw_code: bare.clone(),
                surface: amend.preferred_surface.clone(),
                beaten_top1_surface: Some(amend.rejected_surface.clone()),
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: false,
                margin_jump_nats: Some(jump),
            };
            let mut actions = self.plan_span_override_with_next(&rec, None);
            actions.extend(self.plan_paired_correction_only(&bare, &amend.rejected_surface, &amend.preferred_surface));
            return (!actions.is_empty()).then(|| {
                (
                    actions,
                    AcceptedAmendSummary {
                        covered_range: amend.span_range.clone(),
                        canonical_bare_code: bare,
                        effective_rejected: amend.rejected_surface.clone(),
                        effective_preferred: amend.preferred_surface.clone(),
                        recorded_entity: false,
                        probe_draft_range: None,
                    },
                )
            });
        }

        let actions = self.plan_diverging_slice(
            &bare, &amend.rejected_surface, &amend.preferred_surface, Some(slice_spans),
            Some(jump), amend.regime_tag, true, true, false,
        );
        if actions.is_empty() {
            return None;
        }
        let recorded_entity = actions.iter().any(|a| matches!(a, LearningBatchAction::PersonalEntity { .. }));
        Some((
            actions,
            AcceptedAmendSummary {
                covered_range: amend.span_range.clone(),
                canonical_bare_code: bare,
                effective_rejected: amend.rejected_surface.clone(),
                effective_preferred: amend.preferred_surface.clone(),
                recorded_entity,
                probe_draft_range: None,
            },
        ))
    }

    pub fn plan_amend_correction(
        &self,
        amend: &AmendCorrection,
        committed_spans: &[SpanDebug],
    ) -> Option<(Vec<LearningBatchAction>, AcceptedAmendSummary)> {
        self.plan_amend_correction_with_blocked_neighbors(amend, committed_spans, &[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn mk_span(raw_code: &str, surface: &str, kind: SpanKind, lm_score: f64) -> SpanDebug {
        SpanDebug {
            raw_code: raw_code.to_string(),
            surface: surface.to_string(),
            kind,
            dict_rank: 1,
            lm_score,
            tier_delta: 0.0,
            rank_penalty: 0.0,
            cs_delta: 0.0,
            user_delta: 0.0,
            annotation: None,
            total_span_score: lm_score,
        }
    }

    fn tiger_cha_engine() -> Engine {
        let yaml = concat!(
            "...\n",
            "的\t9000000\tu\n",
            "花\t132739\tlj\n",
            "茶\t28769\tlje\n",
            "夹\t14544\thhb\n",
            "心\t546749\thx\n",
            "悦\t8458\thhd\n",
            "卷\t36925\thhz\n",
            "你\t2000000\tjx\n",
            "您\t60000\tjxy\n",
            "好\t900000\tvg\n",
            "丹\t29369\tmzt\n",
            "奇\t97826\tmzk\n",
            "霞\t9642\ttcm\n",
            "蛋\t18579\ttc\n",
            "物\t295512\tqne\n",
            "语\t98874\tsw\n",
            "编\t50000\tbm\n",
            "辑\t50000\tji\n",
            "码\t50000\tma\n",
            "表\t50000\tbc\n",
            "马\t50000\tma\n",
            "标\t50000\tbc\n",
            "今\t50000\tjb\n",
            "天\t50000\ttm\n",
            "去\t50000\tqu\n",
            "买\t50000\tmw\n",
            "费\t50000\tfw\n",
            "尽\t50000\tjj\n",
            "劲\t50000\tjj\n",
            "千\t50000\tqm\n",
            "辛\t50000\txb\n",
            "万\t50000\twj\n",
            "苦\t50000\tku\n",
            "什\t50000\tui\n",
            "么\t50000\tme\n",
            "时\t50000\tui\n",
            "候\t50000\tho\n",
            "来\t50000\tlw\n",
            "看\t50000\tkj\n",
            "我\t50000\two\n",
            "想\t50000\txd\n",
            "吃\t50000\tii\n",
            "抹\t50000\tmo\n",
            "加\t50000\tjw\n",
            "新\t50000\txn\n",
            "差\t50000\tia\n",
            "价\t50000\tjw\n",
        );
        let lm = concat!(
            "U\t花\t-7.4\nU\t茶\t-8.8\nU\t夹\t-9.4\nU\t心\t-6.2\nU\t悦\t-9.9\nU\t卷\t-8.6\n",
            "U\t你\t-3.5\nU\t您\t-5.5\nU\t好\t-6.1\nU\t丹\t-8.8\nU\t奇\t-7.7\nU\t霞\t-9.8\n",
            "U\t蛋\t-9.2\nU\t物\t-6.7\nU\t语\t-7.7\nU\t编\t-6.5\nU\t辑\t-6.5\nU\t码\t-8.0\n",
            "U\t表\t-6.8\nU\t马\t-7.0\nU\t标\t-7.8\nU\t今\t-5.5\nU\t天\t-6.1\nU\t去\t-6.0\n",
            "U\t买\t-8.2\nU\t费\t-7.0\nU\t尽\t-7.2\nU\t劲\t-7.4\nU\t千\t-7.8\nU\t辛\t-9.1\n",
            "U\t万\t-7.2\nU\t苦\t-7.9\nU\t抹\t-9.8\n",
            "W\t夹心\t1.1\nW\t抹茶\t1.2\nW\t丹霞\t1.2\nW\t物语\t1.1\nW\t编辑\t1.5\n",
            "W\t码表\t1.6\nW\t今天\t1.5\nW\t去买\t1.3\nW\t费尽\t1.2\nW\t费劲\t1.2\nW\t千辛万苦\t1.8\n",
        );
        Engine::from_parts(yaml, "", lm).unwrap()
    }

    #[test]
    fn test_tiger_short_code_guard_length_tiered_and_redlines() {
        let eng = tiger_cha_engine();
        let adapter = SchemeLearningAdapter::new(InputScheme::Tiger);

        // Hard redline 1: Single1 permanently blocked at all lengths.
        assert!(adapter.violates_short_code_guard(&eng.dict, "u", "茶"));
        let spans_s1 = vec![
            mk_span("u", "的", SpanKind::Single1, -4.0),
            mk_span("hhb", "夹", SpanKind::Primary3, -8.0),
            mk_span("hx", "心", SpanKind::Primary2, -6.2),
        ];
        assert!(adapter.violates_short_code_guard_for_pair(&eng.dict, "uhhbhx", "花夹心", "的夹心", Some(&spans_s1)));

        // Hard redline 2: len 1 and len 2 strictly protect Tiger explicit-2code rank-1 (`lj:花`).
        assert!(adapter.violates_short_code_guard(&eng.dict, "lj", "茶"));
        assert!(adapter.violates_short_code_guard_for_pair(&eng.dict, "ljhh", "花夹", "茶夹", None));

        // Hard redline 3: `Tiger + "jx" + "您"` strictly forbidden at ALL lengths (1..=6).
        assert!(adapter.violates_short_code_guard(&eng.dict, "jx", "您"));
        assert!(adapter.violates_short_code_guard_for_pair(&eng.dict, "jxvg", "你好", "您好", None));
        assert!(adapter.violates_short_code_guard_for_pair(&eng.dict, "jxhhhx", "你夹心", "您夹心", None));
        assert!(adapter.violates_short_code_guard_for_pair(&eng.dict, "jxhhhxhh", "你夹心悦", "您夹心卷", None));
        assert!(adapter.violates_short_code_guard_for_pair(&eng.dict, "jxhhhxhhqnsw", "你夹心悦物语", "您夹心卷物语", None));

        // Tiered relaxation: 3..=6-char entities allow replacing Tiger explicit-2code rank-1 (`花 -> 茶`).
        assert!(!adapter.violates_short_code_guard_for_pair(&eng.dict, "ljhhhx", "花夹心", "茶夹心", None));
        assert!(!adapter.violates_short_code_guard_for_pair(&eng.dict, "ljhhhxhh", "花夹心悦", "茶夹心卷", None));

        // Gate single-char amend: `0..1` (`花->茶`) inside 4-char `茶夹心卷` expands via Rule 1 to 4 chars and passes,
        // while `0..1` (`花->茶`) inside 2-char `茶夹` resolves to 2 chars and remains strictly blocked!
        let gate = LearningWriteGate::for_engine(&eng, InputScheme::Tiger, None, LearningPrivacyMode::ReadWrite, 10_000);
        let spans4 = vec![
            mk_span("lje", "茶", SpanKind::Primary3, -8.8),
            mk_span("hhb", "夹", SpanKind::Primary3, -9.4),
            mk_span("hx", "心", SpanKind::Primary2, -6.2),
            mk_span("hhz", "卷", SpanKind::Primary3, -8.6),
        ];
        let amend4 = AmendCorrection {
            scheme: InputScheme::Tiger, bare_code: "lj".into(), rejected_surface: "花".into(),
            preferred_surface: "茶".into(), span_range: 0..1, score_gap: Some(3.0), regime_tag: 0, aux_len: 1, left_cjk: None,
        };
        let (acts4, sum4) = gate.plan_amend_correction(&amend4, &spans4).expect("4-char Tiger entity should pass tiered guard");
        assert_eq!((sum4.covered_range, sum4.canonical_bare_code.as_str(), sum4.effective_preferred.as_str(), sum4.recorded_entity), (0..4, "ljhhhxhh", "茶夹心卷", true));
        assert!(acts4.iter().any(|a| matches!(a, LearningBatchAction::PersonalEntity { raw_code, surface, .. } if raw_code == "ljhhhxhh" && surface == "茶夹心卷")));

        let spans2 = spans4[..2].to_vec();
        assert!(gate.plan_amend_correction(&amend4, &spans2).is_none(), "2-char 花夹->茶夹 must remain blocked");
    }

    #[test]
    fn test_resolve_entity_boundary_rules_1_2_3_and_adversarial_anti_hijack() {
        let eng = tiger_cha_engine();

        // Rule 1: standalone 4-char `奇蛋物语` (`0..2` diff), `茶夹心卷` (`0..3` diff), and `ljehhbhxhh` (`3..4` single-char diff).
        let qidan4 = vec![
            mk_span("mz", "奇", SpanKind::Primary2, -7.7),
            mk_span("tc", "蛋", SpanKind::Primary2, -9.2),
            mk_span("qn", "物", SpanKind::Primary2, -6.7),
            mk_span("sw", "语", SpanKind::Primary2, -7.7),
        ];
        assert_eq!(
            resolve_entity_boundary(&qidan4, 0..2, None, false, InputScheme::Tiger, &eng.dict, &eng.lm, None, &[]),
            Some(ResolvedEntityBoundary { entity_range: 0..4, probe_draft_range: None }),
        );
        let chajuan4 = vec![
            mk_span("lje", "茶", SpanKind::Primary3, -8.8),
            mk_span("hhb", "夹", SpanKind::Primary3, -9.4),
            mk_span("hx", "心", SpanKind::Primary2, -6.2),
            mk_span("hh", "卷", SpanKind::Primary2, -8.6),
        ];
        assert_eq!(
            resolve_entity_boundary(&chajuan4, 0..3, None, false, InputScheme::Tiger, &eng.dict, &eng.lm, None, &[]),
            Some(ResolvedEntityBoundary { entity_range: 0..4, probe_draft_range: None }),
        );
        assert_eq!(
            resolve_entity_boundary(&chajuan4, 3..4, Some('悦'), false, InputScheme::Tiger, &eng.dict, &eng.lm, None, &[]),
            Some(ResolvedEntityBoundary { entity_range: 0..4, probe_draft_range: None }),
        );

        // Rule 2: partial-tail `夹心|卷` (`has_kept_prefix = true`) and long-sentence `茶夹心|卷` absorb isolated `卷`.
        let partial_jiaxinjuan = vec![
            mk_span("hh", "夹", SpanKind::Primary2, -9.4),
            mk_span("hx", "心", SpanKind::Primary2, -6.2),
            mk_span("hh", "卷", SpanKind::Primary2, -8.6),
        ];
        assert_eq!(
            resolve_entity_boundary(&partial_jiaxinjuan, 0..2, None, true, InputScheme::Tiger, &eng.dict, &eng.lm, None, &[]),
            Some(ResolvedEntityBoundary { entity_range: 0..3, probe_draft_range: None }),
        );
        let long_chajuan = vec![
            mk_span("wo", "我", SpanKind::Primary2, -4.0),
            mk_span("xd", "想", SpanKind::Primary2, -5.0),
            mk_span("ii", "吃", SpanKind::Primary2, -6.0),
            mk_span("ia", "茶", SpanKind::Primary2, -8.8),
            mk_span("jw", "夹", SpanKind::Primary2, -9.4),
            mk_span("xn", "心", SpanKind::Primary2, -6.2),
            mk_span("jr", "卷", SpanKind::Primary2, -8.6),
        ];
        assert_eq!(
            resolve_entity_boundary(&long_chajuan, 3..6, None, false, InputScheme::MohuZrm, &eng.dict, &eng.lm, None, &[]),
            Some(ResolvedEntityBoundary { entity_range: 3..7, probe_draft_range: None }),
        );

        // Rule 3: 10-char `什么时候来看奇蛋物语` (and with trailing function char `的`) keeps 2-char entity `6..8` + stages 4-char `6..10` draft!
        let mut long_qidan = vec![
            mk_span("ui", "什", SpanKind::Primary2, -5.0),
            mk_span("me", "么", SpanKind::Primary2, -5.0),
            mk_span("ui", "时", SpanKind::Primary2, -5.0),
            mk_span("ho", "候", SpanKind::Primary2, -5.0),
            mk_span("lw", "来", SpanKind::Primary2, -5.0),
            mk_span("kj", "看", SpanKind::Primary2, -5.0),
            mk_span("mz", "奇", SpanKind::Primary2, -7.7),
            mk_span("tc", "蛋", SpanKind::Primary2, -9.2),
            mk_span("qn", "物", SpanKind::Primary2, -6.7),
            mk_span("sw", "语", SpanKind::Primary2, -7.7),
        ];
        assert_eq!(
            resolve_entity_boundary(&long_qidan, 6..8, None, false, InputScheme::Tiger, &eng.dict, &eng.lm, None, &[]),
            Some(ResolvedEntityBoundary { entity_range: 6..8, probe_draft_range: Some(6..10) }),
        );
        long_qidan.push(mk_span("de", "的", SpanKind::Primary2, -3.0));
        assert_eq!(
            resolve_entity_boundary(&long_qidan, 6..8, None, false, InputScheme::Tiger, &eng.dict, &eng.lm, None, &[]),
            Some(ResolvedEntityBoundary { entity_range: 6..8, probe_draft_range: Some(6..10) }),
        );
        long_qidan.pop();
        long_qidan.push(mk_span("vg", "好", SpanKind::Primary2, -6.1));
        assert_eq!(
            resolve_entity_boundary(&long_qidan, 6..8, None, false, InputScheme::Tiger, &eng.dict, &eng.lm, None, &[]),
            Some(ResolvedEntityBoundary { entity_range: 6..8, probe_draft_range: None }),
        );

        // Adversarial anti-hijack: NEVER absorb left known words or right-adjacent known idioms.
        let edit_mabiao = vec![
            mk_span("bm", "编", SpanKind::Primary2, -6.5),
            mk_span("ji", "辑", SpanKind::Primary2, -6.5),
            mk_span("ma", "马", SpanKind::Primary2, -7.0),
            mk_span("bc", "标", SpanKind::Primary2, -7.8),
        ];
        assert_eq!(
            resolve_entity_boundary(&edit_mabiao, 2..4, None, false, InputScheme::MohuZrm, &eng.dict, &eng.lm, None, &[]),
            Some(ResolvedEntityBoundary { entity_range: 2..4, probe_draft_range: None }),
        );
        let buy_mabiao = vec![
            mk_span("jb", "今", SpanKind::Primary2, -5.5),
            mk_span("tm", "天", SpanKind::Primary2, -6.1),
            mk_span("qu", "去", SpanKind::Primary2, -6.0),
            mk_span("mw", "买", SpanKind::Primary2, -8.2),
            mk_span("ma", "马", SpanKind::Primary2, -7.0),
            mk_span("bc", "标", SpanKind::Primary2, -7.8),
        ];
        assert_eq!(
            resolve_entity_boundary(&buy_mabiao, 4..6, None, false, InputScheme::MohuZrm, &eng.dict, &eng.lm, None, &[]),
            Some(ResolvedEntityBoundary { entity_range: 4..6, probe_draft_range: None }),
        );
        let feijin_idiom = vec![
            mk_span("fw", "费", SpanKind::Primary2, -7.0),
            mk_span("jj", "劲", SpanKind::Primary2, -7.4),
            mk_span("qm", "千", SpanKind::Primary2, -7.8),
            mk_span("xb", "辛", SpanKind::Primary2, -9.1),
            mk_span("wj", "万", SpanKind::Primary2, -7.2),
            mk_span("ku", "苦", SpanKind::Primary2, -7.9),
        ];
        assert_eq!(
            resolve_entity_boundary(&feijin_idiom, 0..2, None, false, InputScheme::MohuZrm, &eng.dict, &eng.lm, None, &[]),
            Some(ResolvedEntityBoundary { entity_range: 0..2, probe_draft_range: None }),
        );

        // Real zh_lm.tsv empirical Rule 2 check (if workspace data dir exists):
        // `夹心|卷` & `茶夹心|卷` absorb `卷`, while common sentence-ending verbs (`好`/`来`/`说`/`去`) do NOT!
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        if data_dir.join("zh_lm.tsv").is_file() && data_dir.join("tigress.dict.yaml").is_file() {
            let real_eng = Engine::load_from_dir_in_memory_store(&data_dir).unwrap();
            assert!(real_eng.lm.has_kn_meta());
            assert_eq!(
                resolve_entity_boundary(&partial_jiaxinjuan, 0..2, None, true, InputScheme::Tiger, &real_eng.dict, &real_eng.lm, None, &[]),
                Some(ResolvedEntityBoundary { entity_range: 0..3, probe_draft_range: None }),
            );
            assert_eq!(
                resolve_entity_boundary(&long_chajuan, 3..6, None, false, InputScheme::MohuZrm, &real_eng.dict, &real_eng.lm, None, &[]),
                Some(ResolvedEntityBoundary { entity_range: 3..7, probe_draft_range: None }),
            );
            for verb in ["好", "来", "说", "去", "看", "用"] {
                let mabiao_verb = vec![
                    mk_span("jb", "今", SpanKind::Primary2, -5.5),
                    mk_span("tm", "天", SpanKind::Primary2, -6.1),
                    mk_span("ma", "马", SpanKind::Primary2, -7.0),
                    mk_span("bc", "标", SpanKind::Primary2, -7.8),
                    mk_span("aa", verb, SpanKind::Primary2, -7.8),
                ];
                assert_eq!(
                    resolve_entity_boundary(&mabiao_verb, 2..4, None, false, InputScheme::MohuZrm, &real_eng.dict, &real_eng.lm, None, &[]),
                    Some(ResolvedEntityBoundary { entity_range: 2..4, probe_draft_range: None }),
                    "Rule 2 must never absorb common verb `{verb}` after 马标",
                );
            }
            assert_eq!(
                resolve_entity_boundary(&feijin_idiom, 0..2, None, false, InputScheme::MohuZrm, &real_eng.dict, &real_eng.lm, None, &[]),
                Some(ResolvedEntityBoundary { entity_range: 0..2, probe_draft_range: None }),
            );
        }
    }
}
