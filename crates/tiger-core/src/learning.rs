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

/// Effective accepted result of an [`AmendCorrection`] after revalidation and optional single-char expansion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcceptedAmendSummary {
    pub covered_range: Range<usize>,
    pub canonical_bare_code: String,
    pub effective_rejected: String,
    pub effective_preferred: String,
    pub recorded_entity: bool,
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
    if !is_cjk_tiger_span_kind(sp.kind) {
        return None;
    }
    let chosen_ch = single_cjk_char(&sp.surface)?;
    if rejected_char.is_some_and(|rej| same_symmetry_group(rej, chosen_ch)) {
        return None;
    }
    let is_expandable = |s: &SpanDebug| -> Option<char> {
        if !is_cjk_tiger_span_kind(s.kind) {
            return None;
        }
        let ch = single_cjk_char(&s.surface)?;
        let bytes = s.raw_code.as_bytes();
        (!is_function_cjk_char(ch) && bytes.len() >= 2 && bytes.iter().all(u8::is_ascii_alphabetic)).then_some(ch)
    };
    is_expandable(sp)?;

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
        for (i, (&rc, &pc)) in rej_chars.iter().zip(&pref_chars).enumerate() {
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
            if self.violates_short_code_guard_slot(dict, slot_code, Some(rc), pc) {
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

    /// Revalidate and plan a Wave 2 mid-sentence [`AmendCorrection`] while bounding single-char
    /// window expansion at independently overridden neighboring spans (`blocked_neighbors`).
    pub fn plan_amend_correction_with_blocked_neighbors(
        &self,
        amend: &AmendCorrection,
        committed_spans: &[SpanDebug],
        blocked_neighbors: &[bool],
    ) -> Option<(Vec<LearningBatchAction>, AcceptedAmendSummary)> {
        if amend.scheme != self.adapter.scheme()
            || amend.span_range.is_empty()
            || amend.span_range.end > committed_spans.len()
        {
            return None;
        }
        let slice_spans = &committed_spans[amend.span_range.clone()];
        let bare = self.validate_pair(
            &amend.bare_code,
            &amend.rejected_surface,
            &amend.preferred_surface,
            Some(slice_spans),
            false,
        )?;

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

        if amend.span_range.len() == 1 {
            let idx = amend.span_range.start;
            let pref_single = single_cjk_char(&amend.preferred_surface);
            let rej_single = single_cjk_char(&amend.rejected_surface);
            if pref_single.is_some() && rej_single.is_some() {
                if let Some(exp_range) = expand_single_char_diverging_window_bounded(
                    committed_spans, idx, rej_single, self.lm, self.pack_overlay, blocked_neighbors,
                ) {
                    let exp_spans = &committed_spans[exp_range.clone()];
                    if self.adapter.spans_contain_tiger_jx_nin(exp_spans) {
                        return None;
                    }
                    if let Some((canon_2code, exp_pref, _)) =
                        extract_canonical_2code(exp_spans, self.adapter.scheme())
                    {
                        let slot_rel = idx - exp_range.start;
                        let slot_canon_2 = canon_2code.get(slot_rel * 2..slot_rel * 2 + 2).unwrap_or("");
                        if !slot_canon_2.is_empty()
                            && self.adapter.violates_short_code_guard(self.dict, slot_canon_2, &amend.preferred_surface)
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
                        let actions = self.plan_diverging_slice(
                            &canon_2code, &exp_rej, &exp_pref, Some(exp_spans), Some(jump),
                            amend.regime_tag, true, true, false,
                        );
                        if !actions.is_empty() {
                            let recorded_entity = actions.iter().any(|a| matches!(a, LearningBatchAction::PersonalEntity { .. }));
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
                let left_cjk = amend.left_cjk?;
                if committed_spans.len() == 1 {
                    // `left_cjk` is present; non-standalone contextual habit allowed.
                }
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
