use std::borrow::Cow;
use std::ops::Range;

use tiger_store::{
    is_function_cjk_char, is_valid_personal_entity, CommitSpanRecord, CommitUndoOps, UserStore,
    MOHU_ZRM_CODE_PREFIX,
};
pub use tiger_store::{
    encode_regime_tag, REGIME_FIVEGRAM, REGIME_NEURAL, REGIME_NEURAL_TIER_MASK,
    REGIME_NEURAL_TIER_SHIFT, REGIME_TWO_CODE,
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
    while run_lo > 0 && is_expandable(&committed_spans[run_lo - 1]).is_some() {
        run_lo -= 1;
    }
    let mut run_hi = idx + 1;
    while run_hi < committed_spans.len() && is_expandable(&committed_spans[run_hi]).is_some() {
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

    /// Record a single-span override (`CommitSpanRecord`) through the unified gate.
    pub fn record_span_override(&self, rec: &CommitSpanRecord, full_text: &str) -> CommitUndoOps {
        if !self.can_write() || !rec.is_active_override || rec.raw_code.is_empty() || rec.surface.is_empty() {
            return CommitUndoOps::default();
        }
        let bare = strip_scheme_prefix(&rec.raw_code);
        if bare.is_empty() {
            return CommitUndoOps::default();
        }
        if rec.is_standalone_single_cjk && !rec.is_modality_or_case_override && !self.adapter.allows_standalone_single_cjk() {
            return CommitUndoOps::default();
        }
        if self.adapter.is_forbidden_tiger_jx_nin(bare, &rec.surface) {
            return CommitUndoOps::default();
        }
        if let Some(beaten) = rec.beaten_top1_surface.as_deref() {
            if is_symmetry_only_diff(beaten, &rec.surface) {
                return CommitUndoOps::default();
            }
        }
        if !rec.is_modality_or_case_override && self.adapter.violates_short_code_guard(self.dict, bare, &rec.surface) {
            return CommitUndoOps::default();
        }
        let mut normalized = rec.clone();
        normalized.raw_code = self.adapter.code_key(bare).into_owned();
        self.store
            .record_commit_with_half_life_ticks(std::slice::from_ref(&normalized), full_text, self.half_life_ticks)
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
        if !self.can_write() || rejected.is_empty() || preferred.is_empty() || rejected == preferred {
            return CommitUndoOps::default();
        }
        let bare = normalize_bare_code(bare_code);
        if bare.is_empty() {
            return CommitUndoOps::default();
        }
        if is_symmetry_only_diff(rejected, preferred) {
            return CommitUndoOps::default();
        }
        if self.adapter.is_forbidden_tiger_jx_nin(&bare, preferred) {
            return CommitUndoOps::default();
        }
        if let Some(spans) = preferred_spans {
            if self.adapter.spans_contain_tiger_jx_nin(spans) {
                return CommitUndoOps::default();
            }
        }
        if self.adapter.violates_short_code_guard(self.dict, &bare, preferred) {
            return CommitUndoOps::default();
        }

        let mut ops = CommitUndoOps::default();
        let div_key = self.adapter.code_key(&bare);
        if let Some(nf_op) = self.store.record_paired_correction_with_half_life_ticks(
            &div_key,
            rejected,
            preferred,
            self.half_life_ticks,
        ) {
            ops.neg_feedback_ops.push(nf_op);
        }
        if is_valid_personal_entity(&div_key, preferred) {
            if let Some(eop) = self.store.record_personal_entity_with_half_life_ticks(
                &div_key,
                preferred,
                jump_nats,
                self.half_life_ticks,
            ) {
                ops.entity_ops.push(eop);
            }
        }
        if record_canon_draft {
            if let Some(spans) = preferred_spans {
                if let Some((canon_2code, surf, _)) = extract_canonical_2code(spans, self.adapter.scheme()) {
                    if canon_2code != bare
                        && surf == preferred
                        && !self.adapter.is_forbidden_tiger_jx_nin(&canon_2code, &surf)
                    {
                        let canon_key = self.adapter.code_key(&canon_2code);
                        let mut d_ops = self.store.record_draft_or_promote_with_regime_and_half_life_ticks(
                            &canon_key,
                            &surf,
                            jump_nats,
                            regime_tag,
                            self.half_life_ticks,
                        );
                        extend_undo_ops(&mut ops, &mut d_ops);
                    }
                }
            }
        }
        ops
    }

    /// Record a single deduped paired correction through the unified gate (used e.g. for `PendingRetype` + `AmendCorrection` 3-way dedup).
    pub fn record_paired_correction_only(
        &self,
        bare_code: &str,
        rejected: &str,
        preferred: &str,
    ) -> CommitUndoOps {
        if !self.can_write() || rejected.is_empty() || preferred.is_empty() || rejected == preferred {
            return CommitUndoOps::default();
        }
        let bare = normalize_bare_code(bare_code);
        if bare.is_empty()
            || is_symmetry_only_diff(rejected, preferred)
            || self.adapter.is_forbidden_tiger_jx_nin(&bare, preferred)
        {
            return CommitUndoOps::default();
        }
        let key = self.adapter.code_key(&bare);
        let mut ops = CommitUndoOps::default();
        if let Some(nf_op) = self.store.record_paired_correction_with_half_life_ticks(
            &key,
            rejected,
            preferred,
            self.half_life_ticks,
        ) {
            ops.neg_feedback_ops.push(nf_op);
        }
        ops
    }

    /// Stage or promote a draft phrase through the unified gate.
    pub fn record_draft_or_promote(
        &self,
        bare_code: &str,
        surface: &str,
        jump_nats: Option<f64>,
        regime_tag: u8,
    ) -> CommitUndoOps {
        if !self.can_write() || bare_code.is_empty() || surface.is_empty() {
            return CommitUndoOps::default();
        }
        let bare = normalize_bare_code(bare_code);
        if bare.is_empty() || self.adapter.is_forbidden_tiger_jx_nin(&bare, surface) {
            return CommitUndoOps::default();
        }
        let key = self.adapter.code_key(&bare);
        self.store.record_draft_or_promote_with_regime_and_half_life_ticks(
            &key,
            surface,
            jump_nats,
            regime_tag,
            self.half_life_ticks,
        )
    }

    /// Direct-write entry point for Wave 2 mid-sentence `AmendCorrection` events.
    ///
    /// Contract invariants:
    /// - **Never advances `commit_tick`**: `Session::record_and_commit_candidate` is the sole
    ///   owner of `store.advance_commit_tick()` (called once per committed sentence).
    /// - Applies privacy mode, symmetry guard, Tiger explicit-2code guard, and `Tiger + "jx" + "您"`
    ///   defensive block uniformly.
    /// - For single-char amends (`span_range.len() == 1`), expands via `expand_single_char_diverging_window`
    ///   into a 2–3-char content-CJK chunk when possible before canonical 2-code reduction.
    /// - Writes `personal_entities` + word-level `negative_feedback` for multi-char entities without
    ///   triple-stacking internal `ctx_habits` or `user_bigrams`.
    pub fn record_amend_correction(
        &self,
        amend: &AmendCorrection,
        committed_spans: &[SpanDebug],
        commit_tick: u64,
    ) -> CommitUndoOps {
        self.record_amend_correction_with_covered_range(amend, committed_spans, commit_tick).0
    }

    /// Internal variant that also returns the effective covered span range (which may be wider than
    /// `amend.span_range` when a single-char amend expanded into a 2–3-char window).
    pub(crate) fn record_amend_correction_with_covered_range(
        &self,
        amend: &AmendCorrection,
        committed_spans: &[SpanDebug],
        _commit_tick: u64,
    ) -> (CommitUndoOps, Range<usize>) {
        let empty = (CommitUndoOps::default(), amend.span_range.clone());
        if !self.can_write() || amend.scheme != self.adapter.scheme() {
            return empty;
        }
        if amend.span_range.is_empty() || amend.span_range.end > committed_spans.len() {
            return empty;
        }
        let bare = normalize_bare_code(&amend.bare_code);
        if bare.is_empty()
            || amend.rejected_surface.is_empty()
            || amend.preferred_surface.is_empty()
            || amend.rejected_surface == amend.preferred_surface
        {
            return empty;
        }
        if is_symmetry_only_diff(&amend.rejected_surface, &amend.preferred_surface) {
            return empty;
        }
        if self.adapter.is_forbidden_tiger_jx_nin(&bare, &amend.preferred_surface) {
            return empty;
        }
        let slice_spans = &committed_spans[amend.span_range.clone()];
        if self.adapter.spans_contain_tiger_jx_nin(slice_spans) {
            return empty;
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
                if let Some(exp_range) = expand_single_char_diverging_window(
                    committed_spans,
                    idx,
                    rej_single,
                    self.lm,
                    self.pack_overlay,
                ) {
                    let exp_spans = &committed_spans[exp_range.clone()];
                    if self.adapter.spans_contain_tiger_jx_nin(exp_spans) {
                        return empty;
                    }
                    if let Some((canon_2code, exp_pref, _)) =
                        extract_canonical_2code(exp_spans, self.adapter.scheme())
                    {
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
                            let ops = self.record_diverging_slice(
                                &canon_2code,
                                &exp_rej,
                                &exp_pref,
                                Some(exp_spans),
                                Some(jump),
                                amend.regime_tag,
                                false,
                            );
                            return (ops, exp_range);
                        }
                    }
                }
                // Could not expand (standalone single char or function-char boundaries):
                // enforce standalone single-CJK and short-code guards; allow contextual habit only if `left_cjk` exists.
                let is_standalone = committed_spans.len() == 1 && amend.left_cjk.is_none();
                if is_standalone || amend.left_cjk.is_none() {
                    return empty;
                }
                if self.adapter.violates_short_code_guard(self.dict, &bare, &amend.preferred_surface) {
                    return empty;
                }
                let rec = CommitSpanRecord {
                    prev_char: amend.left_cjk,
                    raw_code: bare,
                    surface: amend.preferred_surface.clone(),
                    beaten_top1_surface: Some(amend.rejected_surface.clone()),
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: Some(jump),
                };
                let ops = self.record_span_override(&rec, &amend.preferred_surface);
                return (ops, amend.span_range.clone());
            }

            // Single non-CJK or cross-modality span (e.g. English/CustomPhrase).
            let mut ops = CommitUndoOps::default();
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
            let mut h_ops = self.record_span_override(&rec, &amend.preferred_surface);
            extend_undo_ops(&mut ops, &mut h_ops);
            let mut nf_ops = self.record_paired_correction_only(&bare, &amend.rejected_surface, &amend.preferred_surface);
            extend_undo_ops(&mut ops, &mut nf_ops);
            return (ops, amend.span_range.clone());
        }

        // Multi-span amend (`span_range.len() >= 2`): direct entity + word-level paired correction
        // with zero internal `ctx_habits` / `user_bigrams` triple-stacking.
        let ops = self.record_diverging_slice(
            &bare,
            &amend.rejected_surface,
            &amend.preferred_surface,
            Some(slice_spans),
            Some(jump),
            amend.regime_tag,
            false,
        );
        (ops, amend.span_range.clone())
    }
}

#[inline]
pub(crate) fn extend_undo_ops(dst: &mut CommitUndoOps, src: &mut CommitUndoOps) {
    dst.habit_ops.append(&mut src.habit_ops);
    dst.bigram_ops.append(&mut src.bigram_ops);
    dst.entity_ops.append(&mut src.entity_ops);
    dst.neg_feedback_ops.append(&mut src.neg_feedback_ops);
    dst.draft_ops.append(&mut src.draft_ops);
}
