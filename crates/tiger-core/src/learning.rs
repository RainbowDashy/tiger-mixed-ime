use std::borrow::Cow;
use std::ops::Range;

use tiger_store::{
    is_function_cjk_char, is_valid_personal_entity, CommitSpanRecord, CommitUndoOps,
    DraftWriteMode, LearningBatchAction, LearningCommitBatch, UserStore, MOHU_ZRM_CODE_PREFIX,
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
///
/// Consumed only on final sentence commit (`Space` / punctuation auto-commit / candidate select);
/// discarded on `Escape` cancel.
#[derive(Debug, Clone, PartialEq)]
pub struct AmendCorrection {
    pub scheme: InputScheme,
    /// Unprefixed lowercase ASCII bare code (never prefixed with `"mohu_zrm:"`):
    /// - `span_range.len() == 1`: raw bare code of that single span (2-key or `std` 3-key);
    ///   expanded by `LearningWriteGate` via `committed_spans` before canonical 2-code reduction.
    /// - `span_range.len() >= 2` (neighbor cascade or merged adjacent amends): concatenated
    ///   canonical 2-code string (e.g. `"qygfda"`).
    pub bare_code: String,
    /// Baseline canonical simplified surface before amend (e.g. `"请跟打"`).
    pub rejected_surface: String,
    /// Target canonical simplified surface after amend (e.g. `"晴跟打"`).
    pub preferred_surface: String,
    /// `[start, end)` span indices in committed `chosen.spans` (undo binding & span-level dedup).
    pub span_range: Range<usize>,
    /// Non-negative true score gap `(S_rejected - S_preferred).max(0.0)`; `None` if target was
    /// outside the candidate pool.
    pub score_gap: Option<f64>,
    /// Shared decoding regime bitmask (`REGIME_TWO_CODE | REGIME_FIVEGRAM | REGIME_NEURAL | neural_tier`).
    pub regime_tag: u8,
    /// Aux key count: `0 = digit_pick`, `1 = aux1`, `2 = aux2`.
    pub aux_len: u8,
    /// Immediately preceding simplified CJK char; resolved strictly at final commit time from
    /// `committed_spans[..span_range.start]` (or `committed_history`), never snapshotted mid-preedit.
    pub left_cjk: Option<char>,
}

/// Effective accepted result of an [`AmendCorrection`] after revalidation and optional single-char
/// window expansion (used for B10 span masking, B11 3-way `PendingRetype` dedup, and B13 positive dedup).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcceptedAmendSummary {
    pub covered_range: Range<usize>,
    pub canonical_bare_code: String,
    pub effective_rejected: String,
    pub effective_preferred: String,
    pub recorded_entity: bool,
}

/// Compute the shared `regime_tag` bitmask for an `Engine` and `is_two_code` decoding mode.
#[inline]
pub fn engine_regime_tag(engine: &Engine, is_two_code: bool) -> u8 {
    let neural_tier = match engine.lm.neural.as_ref() {
        None => 0,
        Some(nn) if !nn.is_bpe() => 1,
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

/// Returns `true` if `a != b` and both belong to one of the 4 context-free symmetric
/// homocode/homophone groups (`你/您`, `他/她/它`, `的/地/得`, `那/哪`).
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

/// Returns `true` if `rejected` and `preferred` have equal character length, contain at least
/// one differing character, and EVERY differing character pair falls inside `same_symmetry_group`.
pub fn is_symmetry_only_diff(rejected: &str, preferred: &str) -> bool {
    let r_chars: Vec<char> = rejected.chars().collect();
    let p_chars: Vec<char> = preferred.chars().collect();
    if r_chars.is_empty() || r_chars.len() != p_chars.len() {
        return false;
    }
    let mut any_diff = false;
    for (&rc, &pc) in r_chars.iter().zip(&p_chars) {
        if rc != pc {
            if !same_symmetry_group(rc, pc) {
                return false;
            }
            any_diff = true;
        }
    }
    any_diff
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
    let mut had_long_code = false;
    let mut has_content_cjk = false;
    for sp in spans {
        if !is_cjk_tiger_span_kind(sp.kind) {
            return None;
        }
        let ch = single_cjk_char(&sp.surface)?;
        let raw_bytes = sp.raw_code.as_bytes();
        if raw_bytes.len() < 2 || !raw_bytes.iter().all(u8::is_ascii_alphabetic) {
            return None;
        }
        let b0 = raw_bytes[0].to_ascii_lowercase();
        let b1 = raw_bytes[1].to_ascii_lowercase();
        if scheme == InputScheme::Tiger && ch == '您' && b0 == b'j' && b1 == b'x' {
            return None;
        }
        canon.push(b0 as char);
        canon.push(b1 as char);
        surface.push(ch);
        if raw_bytes.len() >= 3 {
            had_long_code = true;
        }
        if !is_function_cjk_char(ch) {
            has_content_cjk = true;
        }
    }
    has_content_cjk.then_some(had_long_code)
}

pub fn extract_canonical_2code(spans: &[SpanDebug], scheme: InputScheme) -> Option<(String, String, bool)> {
    let mut canon = String::with_capacity(spans.len() * 2);
    let mut surface = String::with_capacity(spans.len() * 3);
    let had_long_code = fill_canonical_2code(spans, scheme, &mut canon, &mut surface)?;
    Some((canon, surface, had_long_code))
}

/// Extract canonical 2-code string from raw `(raw_code, surface, kind)` tuples (for `PendingRetype`).
/// Works for any `1..=N` pure CJK spans (returns `None` if any span is non-CJK or has `< 2` alpha keys).
pub fn extract_canonical_2code_sequence_from_raw(
    spans: &[(String, String, SpanKind)],
) -> Option<Vec<([u8; 2], char)>> {
    if spans.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(spans.len());
    for (rc, surf, kind) in spans {
        if !is_cjk_tiger_span_kind(*kind) {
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
    Some(out)
}

/// Extract canonical 2-code sequence from `SpanDebug` slice (for `PendingRetype` alignment).
pub fn extract_canonical_2code_sequence_from_spans(spans: &[SpanDebug]) -> Option<Vec<([u8; 2], char)>> {
    if spans.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(spans.len());
    for sp in spans {
        if !is_cjk_tiger_span_kind(sp.kind) {
            return None;
        }
        let ch = single_cjk_char(&sp.surface)?;
        let bare = normalize_bare_code(&sp.raw_code);
        let bytes = bare.as_bytes();
        if bytes.len() < 2 || !bytes.iter().all(u8::is_ascii_alphabetic) {
            return None;
        }
        out.push(([bytes[0], bytes[1]], ch));
    }
    Some(out)
}

/// Expand a single-char diverging index `idx` within `committed_spans` into a minimal `2..=3`-char
/// content-CJK chunk (`len <= 6`, non-function CJK boundaries) so single-char divergences such as
/// `请 -> 晴` inside `晴跟打` are not silently dropped by the standalone single-CJK guard.
///
/// Returns `None` if:
/// - `rejected_char` and `chosen_char` are in the same symmetry group (`他/她/它`, `你/您`, `的/地/得`, `那/哪`),
/// - `committed_spans[idx]` is not a valid single-CJK Tiger/Mohu span with `>= 2` ASCII alpha keys, or
/// - no adjacent non-function CJK neighbor exists to form a valid `2..=6`-char content-CJK phrase.
pub fn expand_single_char_diverging_window(
    committed_spans: &[SpanDebug],
    idx: usize,
    rejected_char: Option<char>,
    lm: &ZhLm,
    pack_overlay: Option<&PackOverlay>,
) -> Option<Range<usize>> {
    expand_single_char_diverging_window_bounded(committed_spans, idx, rejected_char, lm, pack_overlay, &[])
}

pub fn expand_single_char_diverging_window_bounded(
    committed_spans: &[SpanDebug],
    idx: usize,
    rejected_char: Option<char>,
    lm: &ZhLm,
    pack_overlay: Option<&PackOverlay>,
    blocked_neighbors: &[bool],
) -> Option<Range<usize>> {
    let sp = committed_spans.get(idx)?;
    if !is_cjk_tiger_span_kind(sp.kind) {
        return None;
    }
    let chosen_ch = single_cjk_char(&sp.surface)?;
    if let Some(rej_ch) = rejected_char {
        if same_symmetry_group(rej_ch, chosen_ch) {
            return None;
        }
    }
    let is_expandable = |s: &SpanDebug| -> Option<char> {
        if !is_cjk_tiger_span_kind(s.kind) {
            return None;
        }
        let ch = single_cjk_char(&s.surface)?;
        if is_function_cjk_char(ch) {
            return None;
        }
        let bytes = s.raw_code.as_bytes();
        if bytes.len() < 2 || !bytes.iter().all(u8::is_ascii_alphabetic) {
            return None;
        }
        Some(ch)
    };
    if is_expandable(sp).is_none() {
        return None;
    }

    let mut run_lo = idx;
    while run_lo > 0
        && !blocked_neighbors.get(run_lo - 1).copied().unwrap_or(false)
        && is_expandable(&committed_spans[run_lo - 1]).is_some()
    {
        run_lo -= 1;
    }
    let mut run_hi = idx + 1;
    while run_hi < committed_spans.len()
        && !blocked_neighbors.get(run_hi).copied().unwrap_or(false)
        && is_expandable(&committed_spans[run_hi]).is_some()
    {
        run_hi += 1;
    }

    let run_len = run_hi - run_lo;
    if run_len < 2 {
        return None;
    }
    if run_len <= 3 {
        return Some(run_lo..run_hi);
    }

    let char_at = |i: usize| -> char { single_cjk_char(&committed_spans[i].surface).unwrap_or('\0') };
    let is_known_pair = |a: char, b: char| -> bool {
        lm.is_partitionable_known_phrase(&[a, b], pack_overlay)
    };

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

    /// Namespace an unprefixed bare code for `UserStore` (defensively stripping any accidental prefix).
    #[inline]
    pub fn code_key<'a>(&self, bare_code: &'a str) -> Cow<'a, str> {
        scheme_code_key(self.scheme, strip_scheme_prefix(bare_code))
    }

    #[inline]
    pub const fn allows_standalone_single_cjk(&self) -> bool {
        false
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
        // Check 2-code aligned multi-char entities (`bare.len() == 2 * chars.len()`).
        let chars: Vec<char> = surface.chars().collect();
        if chars.len() >= 2 && bare.len() == chars.len() * 2 {
            for (i, &ch) in chars.iter().enumerate() {
                if ch == '您' && &bare[i * 2..i * 2 + 2] == "jx" {
                    return true;
                }
            }
        }
        false
    }

    pub fn spans_contain_tiger_jx_nin(&self, spans: &[SpanDebug]) -> bool {
        if self.scheme != InputScheme::Tiger {
            return false;
        }
        spans.iter().any(|sp| {
            sp.surface == "您" && normalize_bare_code(&sp.raw_code) == "jx"
        })
    }

    /// Guard single-char muscle memory:
    /// - Under `Tiger`: 1-key `Single1` and explicit 2-code `dict_rank == 1` cannot be overwritten
    ///   by a non-explicit derived prefix char.
    /// - Under `MohuZrm`: 1-key `Single1` cannot be overwritten.
    pub fn violates_short_code_guard(&self, dict: &TigerDict, bare_code: &str, preferred_surface: &str) -> bool {
        let Some(ch) = single_cjk_char(preferred_surface) else {
            return false;
        };
        let bare = normalize_bare_code(bare_code);
        match self.scheme {
            InputScheme::MohuZrm => bare.len() == 1,
            InputScheme::Tiger => {
                if bare.len() == 1 {
                    return true;
                }
                if bare.len() == 2 {
                    if bare == "jx" && ch == '您' {
                        return true;
                    }
                    let mut rank1_explicit = None;
                    let mut pref_is_explicit = false;
                    for (rank, entry) in dict.active_entries(&bare, false) {
                        if rank == 1 && entry.is_explicit_short {
                            rank1_explicit = Some(entry.ch);
                        }
                        if entry.ch == ch && entry.is_explicit_short {
                            pref_is_explicit = true;
                        }
                    }
                    if let Some(r1_ch) = rank1_explicit {
                        if r1_ch != ch && !pref_is_explicit {
                            return true;
                        }
                    }
                }
                false
            }
        }
    }

    /// Validate a single changed CJK slot (`rejected_ch -> preferred_ch`) inside a multi-span
    /// amendment against explicit short-code protection (B6):
    /// - Under `Tiger`: blocks `jx -> 您` unconditionally and blocks replacing an explicit 2-code
    ///   `dict_rank == 1` character (`rank1_explicit == Some(rejected_ch)`) with a non-explicit
    ///   derived prefix (`!pref_is_explicit`), while still allowing disambiguation between two
    ///   non-rank-1 derived chars under a code with an unrelated explicit rank-1 char
    ///   (e.g. `jxvg: 基好 -> 计好` where `jx` rank-1 is `你`).
    /// - Under `MohuZrm`: blocks 1-key `Single1` slots.
    pub fn violates_short_code_guard_for_slot(
        &self,
        dict: &TigerDict,
        slot_code: &str,
        rejected_ch: char,
        preferred_ch: char,
    ) -> bool {
        let bare = normalize_bare_code(slot_code);
        match self.scheme {
            InputScheme::MohuZrm => bare.len() == 1,
            InputScheme::Tiger => {
                if bare.len() == 1 {
                    return true;
                }
                if bare.len() == 2 {
                    if bare == "jx" && preferred_ch == '您' {
                        return true;
                    }
                    let mut rank1_explicit = None;
                    let mut pref_is_explicit = false;
                    for (rank, entry) in dict.active_entries(&bare, false) {
                        if rank == 1 && entry.is_explicit_short {
                            rank1_explicit = Some(entry.ch);
                        }
                        if entry.ch == preferred_ch && entry.is_explicit_short {
                            pref_is_explicit = true;
                        }
                    }
                    if rank1_explicit == Some(rejected_ch) && !pref_is_explicit {
                        return true;
                    }
                }
                false
            }
        }
    }

    /// Validate a diverging `(rejected -> preferred)` slice at destination `bare_code` against
    /// explicit short-code protection across single-char AND multi-char destinations (B4):
    /// - Single-char `preferred`: delegates to `violates_short_code_guard`.
    /// - Multi-char equal-length CJK pair (`rej_chars.len() == pref_chars.len() >= 2`):
    ///   validates every changed slot `i` (`rej_chars[i] != pref_chars[i]`) via
    ///   `violates_short_code_guard_for_slot`:
    ///   * When `preferred_spans` aligns 1:1 with `pref_chars`, checks canonical 2-key slots if
    ///     `bare_code` equals `extract_canonical_2code(spans)`, else checks each span's raw code.
    ///   * When `preferred_spans` is absent and `bare_code` has exact canonical 2-code length
    ///     (`2 * pref_chars.len()` ASCII letters), checks each canonical 2-key slot `&bare[2i..2i+2]`.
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
        if let Some(spans) = preferred_spans.filter(|s| s.len() == pref_chars.len()) {
            let canon_opt = extract_canonical_2code(spans, self.scheme).map(|(c, _, _)| c);
            let is_canon_dest = canon_opt.as_deref() == Some(bare.as_str());
            for (i, (&rc, &pc)) in rej_chars.iter().zip(&pref_chars).enumerate() {
                if rc == pc {
                    continue;
                }
                if is_canon_dest {
                    if let Some(slot_2) = bare.get(i * 2..i * 2 + 2) {
                        if self.violates_short_code_guard_for_slot(dict, slot_2, rc, pc) {
                            return true;
                        }
                    }
                } else {
                    let slot_raw = normalize_bare_code(&spans[i].raw_code);
                    if self.violates_short_code_guard_for_slot(dict, &slot_raw, rc, pc) {
                        return true;
                    }
                }
            }
            return false;
        }
        if bare.len() == pref_chars.len() * 2 && bare.bytes().all(|b| b.is_ascii_alphabetic()) {
            for (i, (&rc, &pc)) in rej_chars.iter().zip(&pref_chars).enumerate() {
                if rc != pc {
                    if let Some(slot_2) = bare.get(i * 2..i * 2 + 2) {
                        if self.violates_short_code_guard_for_slot(dict, slot_2, rc, pc) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}

/// Unified write gate enforcing privacy mode, symmetry guards, Tiger explicit-2code protection,
/// `jx:你 > 您` invariant, and scheme namespacing across all learning paths.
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
        Self::new(
            &engine.store,
            dict,
            &engine.lm,
            pack_overlay,
            dict.scheme(),
            privacy_mode,
            half_life_ticks,
        )
    }

    #[inline]
    pub fn can_write(&self) -> bool {
        self.privacy_mode == LearningPrivacyMode::ReadWrite
    }

    #[inline]
    pub fn adapter(&self) -> SchemeLearningAdapter {
        self.adapter
    }

    /// Plan a single-span override (`CommitSpanRecord`) through the unified gate (M2).
    pub fn plan_span_override(&self, rec: &CommitSpanRecord) -> Vec<LearningBatchAction> {
        self.plan_span_override_with_next(rec, None)
    }

    /// Plan a single-span override with optional right-adjacent CJK context (`next_char`),
    /// protecting known dictionary words against 1-shot singleton substitutions involving
    /// function characters (B1).
    pub fn plan_span_override_with_next(
        &self,
        rec: &CommitSpanRecord,
        next_char: Option<char>,
    ) -> Vec<LearningBatchAction> {
        if !self.can_write() || !rec.is_active_override || rec.raw_code.is_empty() || rec.surface.is_empty() {
            return Vec::new();
        }
        let bare = strip_scheme_prefix(&rec.raw_code);
        if bare.is_empty() {
            return Vec::new();
        }
        if rec.is_standalone_single_cjk && !rec.is_modality_or_case_override && !self.adapter.allows_standalone_single_cjk() {
            return Vec::new();
        }
        if self.adapter.is_forbidden_tiger_jx_nin(bare, &rec.surface) {
            return Vec::new();
        }
        if self.store.is_candidate_hidden(
            self.adapter.scheme(),
            bare,
            crate::filter::traditional_to_simplified_cow(&rec.surface).as_ref(),
        ) {
            return Vec::new();
        }
        if let Some(beaten) = rec.beaten_top1_surface.as_deref() {
            if is_symmetry_only_diff(beaten, &rec.surface) {
                return Vec::new();
            }
        }
        if !rec.is_modality_or_case_override && self.adapter.violates_short_code_guard(self.dict, bare, &rec.surface) {
            return Vec::new();
        }
        // B1 (Round-5): Protect singleton substitutions involving a function character from
        // transferring a one-shot contextual habit boost or beaten-candidate penalty against
        // a known dictionary word (e.g. `发布 -> 发不`, `不是 -> 不市`, `报道 -> 报到`, `不同 -> 布同`).
        if !rec.is_modality_or_case_override {
            if let Some(pref_ch) = single_cjk_char(&rec.surface) {
                let beaten_ch = rec.beaten_top1_surface.as_deref().and_then(single_cjk_char);
                let involves_func = is_function_cjk_char(pref_ch)
                    || beaten_ch.is_some_and(is_function_cjk_char)
                    || rec.prev_char.is_some_and(is_function_cjk_char);
                if involves_func {
                    let beaten_known = match (rec.prev_char, beaten_ch, next_char) {
                        (Some(p), Some(b), _)
                            if self.lm.is_partitionable_known_phrase(&[p, b], self.pack_overlay) =>
                        {
                            true
                        }
                        (_, Some(b), Some(n))
                            if self.lm.is_partitionable_known_phrase(&[b, n], self.pack_overlay) =>
                        {
                            true
                        }
                        (Some(p), Some(b), Some(n))
                            if self.lm.is_partitionable_known_phrase(&[p, b, n], self.pack_overlay) =>
                        {
                            true
                        }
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
                                    && (rec.prev_char.is_some_and(|p| {
                                        self.lm.is_partitionable_known_phrase(&[p, entry.ch], self.pack_overlay)
                                    }) || next_char.is_some_and(|n| {
                                        self.lm.is_partitionable_known_phrase(&[entry.ch, n], self.pack_overlay)
                                    }))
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

    /// Record a single-span override (`CommitSpanRecord`) through the unified gate.
    pub fn record_span_override(&self, rec: &CommitSpanRecord, _full_text: &str) -> CommitUndoOps {
        let actions = self.plan_span_override(rec);
        if actions.is_empty() {
            return CommitUndoOps::default();
        }
        self.store
            .apply_learning_commit_batch(
                &LearningCommitBatch { advance_tick: false, actions },
                self.half_life_ticks,
            )
            .1
    }

    /// Plan a multi-char diverging slice (paired correction + optional personal entity + optional
    /// canonical 2-code draft) without triple-stacking internal `ctx_habits` or `user_bigrams` (M2/B13).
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
        if !self.can_write() || rejected.is_empty() || preferred.is_empty() || rejected == preferred {
            return Vec::new();
        }
        let bare = normalize_bare_code(bare_code);
        if bare.is_empty() {
            return Vec::new();
        }
        if is_symmetry_only_diff(rejected, preferred) {
            return Vec::new();
        }
        if self.adapter.is_forbidden_tiger_jx_nin(&bare, preferred) {
            return Vec::new();
        }
        if self.store.is_candidate_hidden(
            self.adapter.scheme(),
            &bare,
            crate::filter::traditional_to_simplified_cow(preferred).as_ref(),
        ) {
            return Vec::new();
        }
        if let Some(spans) = preferred_spans {
            if self.adapter.spans_contain_tiger_jx_nin(spans) {
                return Vec::new();
            }
        }
        if self.adapter.violates_short_code_guard_for_pair(
            self.dict,
            &bare,
            rejected,
            preferred,
            preferred_spans,
        ) {
            return Vec::new();
        }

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
                        && !self.adapter.is_forbidden_tiger_jx_nin(&canon_2code, &surf)
                        && !self.store.is_candidate_hidden(
                            self.adapter.scheme(),
                            &canon_2code,
                            crate::filter::traditional_to_simplified_cow(&surf).as_ref(),
                        )
                        && is_valid_personal_entity(&canon_key, &surf)
                    {
                        // B5: Secondary canonical draft writes are strictly `StageOnly` so
                        // promotion is reserved exclusively for Step 1b (`PromoteActiveOnly`).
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

    /// Record a multi-char diverging slice (paired correction + personal entity + optional canonical 2-code draft)
    /// without triple-stacking internal `ctx_habits` or `user_bigrams`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_diverging_slice(
        &self,
        bare_code: &str,
        rejected: &str,
        preferred: &str,
        preferred_spans: Option<&[SpanDebug]>,
        jump_nats: Option<f64>,
        regime_tag: u8,
        record_canon_draft: bool,
    ) -> CommitUndoOps {
        let actions = self.plan_diverging_slice(
            bare_code, rejected, preferred, preferred_spans, jump_nats, regime_tag, true, true, record_canon_draft,
        );
        if actions.is_empty() {
            return CommitUndoOps::default();
        }
        self.store
            .apply_learning_commit_batch(
                &LearningCommitBatch { advance_tick: false, actions },
                self.half_life_ticks,
            )
            .1
    }

    /// Plan a single deduped paired correction through the unified gate (M2).
    pub fn plan_paired_correction_only(
        &self,
        bare_code: &str,
        rejected: &str,
        preferred: &str,
    ) -> Vec<LearningBatchAction> {
        if !self.can_write() || rejected.is_empty() || preferred.is_empty() || rejected == preferred {
            return Vec::new();
        }
        let bare = normalize_bare_code(bare_code);
        if bare.is_empty()
            || is_symmetry_only_diff(rejected, preferred)
            || self.adapter.is_forbidden_tiger_jx_nin(&bare, preferred)
            || self.store.is_candidate_hidden(
                self.adapter.scheme(),
                &bare,
                crate::filter::traditional_to_simplified_cow(preferred).as_ref(),
            )
            || self.adapter.violates_short_code_guard_for_pair(self.dict, &bare, rejected, preferred, None)
        {
            return Vec::new();
        }
        let key = self.adapter.code_key(&bare).into_owned();
        vec![LearningBatchAction::PairedCorrection {
            raw_code: key,
            rejected: rejected.to_string(),
            preferred: preferred.to_string(),
        }]
    }

    /// Plan a paired rejection accompanying an ALREADY-ACCEPTED Step 1b 2-hit draft promotion
    /// (e.g. 2-hit 4-char OOV draft `mztcqnsw -> 奇蛋物语` overriding `丹霞物语`).
    /// Still enforces privacy mode, symmetry guard, `Tiger + jx + 您`, and single-char short-code guard.
    pub fn plan_promoted_draft_paired_rejection(
        &self,
        bare_code: &str,
        rejected: &str,
        preferred: &str,
    ) -> Vec<LearningBatchAction> {
        if !self.can_write() || rejected.is_empty() || preferred.is_empty() || rejected == preferred {
            return Vec::new();
        }
        let bare = normalize_bare_code(bare_code);
        if bare.is_empty()
            || is_symmetry_only_diff(rejected, preferred)
            || self.adapter.is_forbidden_tiger_jx_nin(&bare, preferred)
            || self.store.is_candidate_hidden(
                self.adapter.scheme(),
                &bare,
                crate::filter::traditional_to_simplified_cow(preferred).as_ref(),
            )
            || self.adapter.violates_short_code_guard(self.dict, &bare, preferred)
        {
            return Vec::new();
        }
        let key = self.adapter.code_key(&bare).into_owned();
        vec![LearningBatchAction::PairedCorrection {
            raw_code: key,
            rejected: rejected.to_string(),
            preferred: preferred.to_string(),
        }]
    }

    /// Record a single deduped paired correction through the unified gate (used e.g. for `PendingRetype` + `AmendCorrection` 3-way dedup).
    pub fn record_paired_correction_only(
        &self,
        bare_code: &str,
        rejected: &str,
        preferred: &str,
    ) -> CommitUndoOps {
        let actions = self.plan_paired_correction_only(bare_code, rejected, preferred);
        if actions.is_empty() {
            return CommitUndoOps::default();
        }
        self.store
            .apply_learning_commit_batch(
                &LearningCommitBatch { advance_tick: false, actions },
                self.half_life_ticks,
            )
            .1
    }

    /// Plan staging or promoting a draft phrase through the unified gate (M2, R-B8, B5).
    /// When `competing_surfaces` contains any surface that differs from `surface` ONLY by a
    /// symmetry group (`他/她/它`, `你/您`, `的/地/得`, `那/哪`), promotion/staging is blocked.
    pub fn plan_draft_or_promote(
        &self,
        bare_code: &str,
        surface: &str,
        jump_nats: Option<f64>,
        regime_tag: u8,
        mode: DraftWriteMode,
    ) -> Vec<LearningBatchAction> {
        self.plan_draft_or_promote_against(bare_code, surface, &[], jump_nats, regime_tag, mode)
    }

    pub fn plan_draft_or_promote_against(
        &self,
        bare_code: &str,
        surface: &str,
        competing_surfaces: &[&str],
        jump_nats: Option<f64>,
        regime_tag: u8,
        mode: DraftWriteMode,
    ) -> Vec<LearningBatchAction> {
        self.plan_draft_or_promote_with_rejections(
            bare_code,
            surface,
            competing_surfaces,
            &[],
            jump_nats,
            regime_tag,
            mode,
        )
    }

    /// Plan staging or promoting a draft phrase together with promotion-dependent paired
    /// rejections evaluated atomically under the store write lock (M1).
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
        if !self.can_write() || bare_code.is_empty() || surface.is_empty() {
            return Vec::new();
        }
        if competing_surfaces
            .iter()
            .any(|comp| !comp.is_empty() && *comp != surface && is_symmetry_only_diff(comp, surface))
        {
            return Vec::new();
        }
        let bare = normalize_bare_code(bare_code);
        if bare.is_empty()
            || self.adapter.is_forbidden_tiger_jx_nin(&bare, surface)
            || self.store.is_candidate_hidden(
                self.adapter.scheme(),
                &bare,
                crate::filter::traditional_to_simplified_cow(surface).as_ref(),
            )
        {
            return Vec::new();
        }
        let key = self.adapter.code_key(&bare).into_owned();
        if !is_valid_personal_entity(&key, surface) {
            return Vec::new();
        }
        let mut dependent_rejections: Vec<(String, String)> = Vec::new();
        if mode != DraftWriteMode::StageOnly {
            for &rej in candidate_rejections {
                if !rej.is_empty()
                    && rej != surface
                    && !dependent_rejections.iter().any(|(r, _)| r == rej)
                    && !self.plan_promoted_draft_paired_rejection(&bare, rej, surface).is_empty()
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

    /// Stage or promote a draft phrase through the unified gate.
    pub fn record_draft_or_promote(
        &self,
        bare_code: &str,
        surface: &str,
        jump_nats: Option<f64>,
        regime_tag: u8,
    ) -> CommitUndoOps {
        let actions = self.plan_draft_or_promote(bare_code, surface, jump_nats, regime_tag, DraftWriteMode::StageOrPromote);
        if actions.is_empty() {
            return CommitUndoOps::default();
        }
        self.store
            .apply_learning_commit_batch(
                &LearningCommitBatch { advance_tick: false, actions },
                self.half_life_ticks,
            )
            .1
    }

    /// Revalidate and plan a Wave 2 mid-sentence [`AmendCorrection`] against `committed_spans` (B10/M2/M7).
    ///
    /// Returns `Some((actions, AcceptedAmendSummary))` only when the amend passes privacy, scheme,
    /// bounds, simplified surface & canonical/raw code revalidation against `committed_spans`,
    /// symmetry guard, `Tiger + jx + 您` block, and pre-expansion short-code guard (M7), AND
    /// produces at least one store action.
    pub fn plan_amend_correction(
        &self,
        amend: &AmendCorrection,
        committed_spans: &[SpanDebug],
    ) -> Option<(Vec<LearningBatchAction>, AcceptedAmendSummary)> {
        self.plan_amend_correction_with_blocked_neighbors(amend, committed_spans, &[])
    }

    /// Revalidate and plan a Wave 2 mid-sentence [`AmendCorrection`] while bounding single-char
    /// window expansion at independently overridden neighboring spans (`blocked_neighbors`, P1-8).
    pub fn plan_amend_correction_with_blocked_neighbors(
        &self,
        amend: &AmendCorrection,
        committed_spans: &[SpanDebug],
        blocked_neighbors: &[bool],
    ) -> Option<(Vec<LearningBatchAction>, AcceptedAmendSummary)> {
        if !self.can_write() || amend.scheme != self.adapter.scheme() {
            return None;
        }
        if amend.span_range.is_empty() || amend.span_range.end > committed_spans.len() {
            return None;
        }
        let bare = normalize_bare_code(&amend.bare_code);
        if bare.is_empty()
            || amend.rejected_surface.is_empty()
            || amend.preferred_surface.is_empty()
            || amend.rejected_surface == amend.preferred_surface
        {
            return None;
        }
        if is_symmetry_only_diff(&amend.rejected_surface, &amend.preferred_surface) {
            return None;
        }
        if self.adapter.is_forbidden_tiger_jx_nin(&bare, &amend.preferred_surface) {
            return None;
        }
        if self.store.is_candidate_hidden(
            self.adapter.scheme(),
            &bare,
            crate::filter::traditional_to_simplified_cow(&amend.preferred_surface).as_ref(),
        ) {
            return None;
        }
        let slice_spans = &committed_spans[amend.span_range.clone()];
        if self.adapter.spans_contain_tiger_jx_nin(slice_spans) {
            return None;
        }

        // B10: Revalidate committed simplified surface & canonical/raw codes against `slice_spans`
        // so stale amends from an abandoned or edited composition can never write to an unrelated commit.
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
                || (is_cjk_tiger_span_kind(slice_spans[0].kind)
                    && span_raw.len() >= 2
                    && bare == span_raw[..2])
        } else {
            let concat_raw: String = slice_spans.iter().map(|s| normalize_bare_code(&s.raw_code)).collect();
            let canon_opt = extract_canonical_2code(slice_spans, self.adapter.scheme()).map(|(c, _, _)| c);
            bare == concat_raw || canon_opt.as_deref() == Some(bare.as_str())
        };
        if !code_matches {
            return None;
        }

        let jump = amend
            .score_gap
            .filter(|g| g.is_finite() && *g >= 0.0)
            .map_or(2.2, |g| (g + 0.65).clamp(1.0, 5.5));

        if amend.span_range.len() == 1 {
            let idx = amend.span_range.start;
            let pref_single = single_cjk_char(&amend.preferred_surface);
            let rej_single = single_cjk_char(&amend.rejected_surface);
            if pref_single.is_some() && rej_single.is_some() {
                // M7: Validate the original changed single-char slot BEFORE single-char window expansion
                // so Tiger explicit-2code `dict_rank == 1` protection cannot be bypassed via neighbors.
                if self.adapter.violates_short_code_guard(self.dict, &bare, &amend.preferred_surface) {
                    return None;
                }
                if let Some(exp_range) = expand_single_char_diverging_window_bounded(
                    committed_spans,
                    idx,
                    rej_single,
                    self.lm,
                    self.pack_overlay,
                    blocked_neighbors,
                ) {
                    let exp_spans = &committed_spans[exp_range.clone()];
                    if self.adapter.spans_contain_tiger_jx_nin(exp_spans) {
                        return None;
                    }
                    if let Some((canon_2code, exp_pref, _)) =
                        extract_canonical_2code(exp_spans, self.adapter.scheme())
                    {
                        // R-B9: Validate the original changed slot's canonical 2-key destination whenever
                        // expansion will write a canonical entity (blocks 3-key `bare_code = "mzk"` bypass of M7).
                        let slot_rel = idx - exp_range.start;
                        let slot_canon_2 = canon_2code
                            .get(slot_rel * 2..slot_rel * 2 + 2)
                            .unwrap_or("");
                        if !slot_canon_2.is_empty()
                            && self.adapter.violates_short_code_guard(
                                self.dict,
                                slot_canon_2,
                                &amend.preferred_surface,
                            )
                        {
                            return None;
                        }
                        let mut exp_rej = String::with_capacity(exp_pref.len());
                        for (rel_i, sp) in exp_spans.iter().enumerate() {
                            if exp_range.start + rel_i == idx {
                                exp_rej.push_str(&amend.rejected_surface);
                            } else {
                                exp_rej.push_str(&sp.surface);
                            }
                        }
                        if !is_symmetry_only_diff(&exp_rej, &exp_pref)
                            && !self.adapter.is_forbidden_tiger_jx_nin(&canon_2code, &exp_pref)
                        {
                            let actions = self.plan_diverging_slice(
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
                            if !actions.is_empty() {
                                let recorded_entity = actions
                                    .iter()
                                    .any(|a| matches!(a, LearningBatchAction::PersonalEntity { .. }));
                                return Some((
                                    actions,
                                    AcceptedAmendSummary {
                                        covered_range: exp_range,
                                        canonical_bare_code: canon_2code,
                                        effective_rejected: exp_rej,
                                        effective_preferred: exp_pref,
                                        recorded_entity,
                                    },
                                ));
                            }
                        }
                    }
                }
                // Could not expand (standalone single char or function-char boundaries):
                // enforce standalone single-CJK guard; allow contextual habit only if `left_cjk` exists.
                let is_standalone = committed_spans.len() == 1 && amend.left_cjk.is_none();
                if is_standalone || amend.left_cjk.is_none() {
                    return None;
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
                let next_cjk = committed_spans
                    .get(idx + 1)
                    .and_then(|sp| sp.surface.chars().next().filter(|&c| is_cjk_char(c)));
                let actions = self.plan_span_override_with_next(&rec, next_cjk);
                if actions.is_empty() {
                    return None;
                }
                return Some((
                    actions,
                    AcceptedAmendSummary {
                        covered_range: amend.span_range.clone(),
                        canonical_bare_code: bare,
                        effective_rejected: amend.rejected_surface.clone(),
                        effective_preferred: amend.preferred_surface.clone(),
                        recorded_entity: false,
                    },
                ));
            }

            // Single non-CJK or cross-modality span (e.g. English/CustomPhrase).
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
            let mut actions = self.plan_span_override(&rec);
            actions.extend(self.plan_paired_correction_only(
                &bare,
                &amend.rejected_surface,
                &amend.preferred_surface,
            ));
            if actions.is_empty() {
                return None;
            }
            return Some((
                actions,
                AcceptedAmendSummary {
                    covered_range: amend.span_range.clone(),
                    canonical_bare_code: bare,
                    effective_rejected: amend.rejected_surface.clone(),
                    effective_preferred: amend.preferred_surface.clone(),
                    recorded_entity: false,
                },
            ));
        }

        // Multi-span amend (`span_range.len() >= 2`): direct entity + word-level paired correction
        // with zero internal `ctx_habits` / `user_bigrams` triple-stacking.
        // B4/B6: Changed-slot short-code validation is centralized inside `plan_diverging_slice`
        // via `violates_short_code_guard_for_pair`.
        let actions = self.plan_diverging_slice(
            &bare,
            &amend.rejected_surface,
            &amend.preferred_surface,
            Some(slice_spans),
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
        Some((
            actions,
            AcceptedAmendSummary {
                covered_range: amend.span_range.clone(),
                canonical_bare_code: bare,
                effective_rejected: amend.rejected_surface.clone(),
                effective_preferred: amend.preferred_surface.clone(),
                recorded_entity,
            },
        ))
    }

    /// Direct-write entry point for Wave 2 mid-sentence `AmendCorrection` events.
    ///
    /// Contract invariants:
    /// - **Never advances `commit_tick`**: `Session::record_and_commit_candidate` is the sole
    ///   owner of `commit_tick` advancement (called once per committed sentence).
    /// - Applies privacy mode, surface/code revalidation, symmetry guard, Tiger explicit-2code guard,
    ///   and `Tiger + "jx" + "您"` defensive block uniformly.
    pub fn record_amend_correction(
        &self,
        amend: &AmendCorrection,
        committed_spans: &[SpanDebug],
        _commit_tick: u64,
    ) -> CommitUndoOps {
        let Some((actions, _)) = self.plan_amend_correction(amend, committed_spans) else {
            return CommitUndoOps::default();
        };
        self.store
            .apply_learning_commit_batch(
                &LearningCommitBatch { advance_tick: false, actions },
                self.half_life_ticks,
            )
            .1
    }
}

#[inline]
pub(crate) fn extend_undo_ops(dst: &mut CommitUndoOps, src: &mut CommitUndoOps) {
    dst.extend_from(src);
}
