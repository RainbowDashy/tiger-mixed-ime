use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use tiger_store::{CompanionAssets, UserStore};
use tiger_types::{
    CandidateView, DecodeConfig, InputScheme, PreeditFocusKind, PreeditSegment, SpanDebug, SpanKind,
};

use crate::amend::{
    amend_constraints_fingerprint, populate_candidate_diff_ranges, ConstraintKind, SpanAuxConstraint,
};
use crate::dict::{DictEntry, TigerDict};
use crate::fast_phrases::FastPhraseTable;
use crate::fivegram::{FivegramProbCache, ResolvedFgCtx, BOS_CP};
use crate::lexicon::{resolve_cap_surface, EnEntry, EnglishLexicon};
use crate::lm::{
    is_cjk_char, seed_context_from_history, Compound2Entry, Compound2Map, ContextToken,
    ResolvedZhTail, ZhLm, MOHU_ZRM_COMPOUND2_MAX_SLOT_RANK,
};
use crate::neural::{NeuralCancelToken, NeuralScratch, ProtectedContRange, OVERRIDE_GATE};
use crate::packs::PackOverlay;

/// Segment of parsed user input fed into the dual-track lattice decoder.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum LatticeSegment {
    Verbatim { raw: String, is_open: bool },
    Ident { raw: String },
    Cap { raw: String, explicit_close: bool },
    Dual { keys: String },
    Pinyin { raw: String, is_open: bool },
    Symbol { trigger: String },
}

impl LatticeSegment {
    fn key_len(&self) -> usize {
        match self {
            Self::Verbatim { raw, .. } | Self::Ident { raw } | Self::Cap { raw, .. } | Self::Pinyin { raw, .. } => raw.chars().count(),
            Self::Dual { keys } => keys.len(),
            Self::Symbol { trigger } => trigger.chars().count(),
        }
    }

    fn prefix_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Verbatim { raw: a, .. }, Self::Verbatim { raw: b, .. })
            | (Self::Pinyin { raw: a, .. }, Self::Pinyin { raw: b, .. }) => a == b,
            _ => self == other,
        }
    }
}

/// Compact 24-byte inline SSO string (`<= 15` UTF-8 bytes inline, `Box<str>` fallback)
/// eliminating thousands of per-keystroke `MALLOC_NANO` allocations across lattice edges.
#[derive(Debug, Clone)]
enum MiniStr {
    Inline { len: u8, buf: [u8; 15] },
    Heap(Box<str>),
}

impl MiniStr {
    #[inline]
    fn from_slice(s: &str) -> Self {
        let bytes = s.as_bytes();
        if bytes.len() <= 15 {
            let mut buf = [0u8; 15];
            buf[..bytes.len()].copy_from_slice(bytes);
            Self::Inline { len: bytes.len() as u8, buf }
        } else {
            Self::Heap(s.into())
        }
    }

    #[inline]
    fn from_char(ch: char) -> Self {
        let mut buf = [0u8; 15];
        let len = ch.encode_utf8(&mut buf).len() as u8;
        Self::Inline { len, buf }
    }

    #[inline]
    fn from_chars2(c1: char, c2: char) -> Self {
        let mut buf = [0u8; 15];
        let n1 = c1.encode_utf8(&mut buf).len();
        let n2 = c2.encode_utf8(&mut buf[n1..]).len();
        Self::Inline { len: (n1 + n2) as u8, buf }
    }

    #[inline]
    fn as_str(&self) -> &str {
        match self {
            Self::Inline { len, buf } => std::str::from_utf8(&buf[..*len as usize]).unwrap_or(""),
            Self::Heap(s) => s,
        }
    }
}

impl std::ops::Deref for MiniStr {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str { self.as_str() }
}

impl AsRef<str> for MiniStr {
    #[inline]
    fn as_ref(&self) -> &str { self.as_str() }
}

impl PartialEq<str> for MiniStr {
    #[inline]
    fn eq(&self, other: &str) -> bool { self.as_str() == other }
}

impl PartialEq<&str> for MiniStr {
    #[inline]
    fn eq(&self, other: &&str) -> bool { self.as_str() == *other }
}

impl PartialEq<String> for MiniStr {
    #[inline]
    fn eq(&self, other: &String) -> bool { self.as_str() == other.as_str() }
}

impl From<&str> for MiniStr {
    #[inline]
    fn from(s: &str) -> Self { Self::from_slice(s) }
}

impl From<String> for MiniStr {
    #[inline]
    fn from(s: String) -> Self {
        if s.len() <= 15 { Self::from_slice(&s) } else { Self::Heap(s.into_boxed_str()) }
    }
}

#[derive(Debug, Clone)]
struct CandidateEdge {
    raw_start: usize, raw_end: usize, raw_code: MiniStr, surface: MiniStr, kind: SpanKind,
    dict_rank: usize, intrinsic_score: f64, annotation: Option<String>, payload: EdgePayload,
}

impl CandidateEdge {
    #[allow(clippy::too_many_arguments)]
    fn new(
        raw_start: usize, raw_end: usize, raw_code: impl Into<MiniStr>, surface: impl Into<MiniStr>, kind: SpanKind,
        dict_rank: usize, intrinsic_score: f64, annotation: Option<String>, payload: EdgePayload,
    ) -> Self {
        Self { raw_start, raw_end, raw_code: raw_code.into(), surface: surface.into(), kind, dict_rank, intrinsic_score, annotation, payload }
    }
}

#[derive(Debug, Clone, Copy)]
struct ZhPhraseStep {
    ch: char, code_start: u8, code_end: u8, kind: SpanKind, is_explicit_short: bool, dict_rank: u16, tier_delta: f64, rank_penalty: f64,
}

const EMPTY_ZH_PHRASE_STEP: ZhPhraseStep = ZhPhraseStep {
    ch: '\0', code_start: 0, code_end: 0, kind: SpanKind::Primary2, is_explicit_short: false, dict_rank: 1, tier_delta: 0.0, rank_penalty: 0.0,
};

#[derive(Debug, Clone)]
enum EdgePayload {
    Zh { ch: char, is_explicit_short: bool, tier_delta: f64, rank_penalty: f64, is_amended: bool, is_rescued: bool },
    ZhCompound2 {
        c1: char, kind1: SpanKind, rank1: usize, tier_delta1: f64, rank_pen1: f64,
        c2: char, kind2: SpanKind, rank2: usize, tier_delta2: f64, rank_pen2: f64,
    },
    /// Multi-char `2..=6` CJK bridge edge for active Domain Pack phrases and Personal Entities.
    /// Steps each char sequentially through `eval_zh_step`, hashes each char identically via
    /// `hash_span_step`, and expands transparently into per-char spans.
    ZhPhrase {
        steps: Box<[ZhPhraseStep; 6]>,
        len: u8,
        entity_user_boost: f64,
        standalone_topup: f64,
        is_personal_entity: bool,
        is_draft: bool,
        is_known_phrase: bool,
        confirmations: u32,
    },
    En { lm_base: f64, cs_base: f64, char_reward_equiv: f64 },
    Phrase { lm_base: f64, char_reward_equiv: f64 },
    Tail { score: f64 },
}

const NO_NODE: u32 = u32::MAX;
const NO_EDGE_POS: u16 = u16::MAX;
const PATH_HASH_INIT: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;
const FX_MUL: u64 = 0x517c_c1b7_2722_0a95;

#[inline]
fn fx_step(h: u64, v: u64) -> u64 {
    (h.rotate_left(5) ^ v).wrapping_mul(FX_MUL)
}

#[inline]
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = PATH_HASH_INIT;
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(FNV1A_PRIME);
    }
    h
}

#[inline]
fn hash_str_into(h: u64, s: &str) -> u64 {
    fx_step(fx_step(h, s.len() as u64), fnv1a64(s.as_bytes()))
}

#[inline]
fn pack_ctx_token(t: ContextToken) -> u32 {
    match t {
        ContextToken::Bos => 0,
        ContextToken::En => 1,
        ContextToken::Zh(ch) => (ch as u32) | 0x8000_0000,
    }
}

#[inline]
fn unpack_ctx_token(v: u32) -> ContextToken {
    if v == 0 {
        ContextToken::Bos
    } else if v == 1 {
        ContextToken::En
    } else {
        ContextToken::Zh(char::from_u32(v & 0x7FFF_FFFF).unwrap_or('\0'))
    }
}

#[inline]
fn pack_state_k0(tokens: [ContextToken; 2]) -> u64 {
    (u64::from(pack_ctx_token(tokens[0])) << 32) | u64::from(pack_ctx_token(tokens[1]))
}

#[inline]
fn unpack_state_k0(k0: u64) -> [ContextToken; 2] {
    [unpack_ctx_token((k0 >> 32) as u32), unpack_ctx_token(k0 as u32)]
}

#[inline]
fn state_k0_last_zh_char(k0: u64) -> Option<char> {
    let t1 = k0 as u32;
    if (t1 & 0x8000_0000) != 0 {
        char::from_u32(t1 & 0x7FFF_FFFF)
    } else {
        None
    }
}

#[inline]
fn pack_fg_flags(fg_hist_len: u8, is_tail: bool, is_py_or_custom: bool) -> u8 {
    (fg_hist_len & 0x0F)
        | if is_tail { 0x10 } else { 0 }
        | if is_py_or_custom { 0x20 } else { 0 }
}

#[inline]
fn f64_total_key(x: f64) -> i64 {
    let bits = x.to_bits() as i64;
    bits ^ (((bits >> 63) as u64) >> 1) as i64
}

#[derive(Debug, Clone, Copy)]
struct SpanMeta {
    raw_start: usize,
    raw_end: usize,
    matched_word_w: f32,
    matched_order: u8,
    hist_depth: u8,
    is_explicit_short: bool,
}

#[derive(Debug, Clone, Default)]
struct BeamHyp {
    score: f64,
    /// Complete pre-rerank Stage-1 total score preserved across Stage-2 neural fusion (B8).
    stage1_score: f64,
    pure_lm1_score: f64,
    user_score: f64,
    rendered: String,
    spans: Vec<SpanDebug>,
    span_meta: Vec<SpanMeta>,
    /// True iff this hypothesis is a single full-span confirmed (`!is_draft`) personal entity.
    is_full_confirmed_personal_entity: bool,
    /// True iff this hypothesis is a cross-regime fallback (e.g. MohuZrm Pass-1 Primary4/3
    /// spliced into Pass-2 `2+2`), requiring fixed conservative jump in `session.rs`.
    is_regime_fallback: bool,
    /// Span index ranges `(start, end)` belonging to confirmed (`confirmations >= 2`) pure-CJK
    /// true-OOV (`!is_known_phrase`) personal entities eligible for P1-4b BPE continuation NLL floor.
    confirmed_oov_span_ranges: Vec<(usize, usize)>,
    /// Span index ranges `(start, end)` belonging to confirmed (`confirmations >= 2`) personal
    /// entities eligible for P1-4b `#2` UNK CJK exemption in Stage-2.
    confirmed2_entity_span_ranges: Vec<(usize, usize)>,
}

/// Compact 80-byte DP arena node (`136 B -> 80 B`): packs `[ContextToken; 2]` into `u64`,
/// carries exact cumulative `cum_user_score`, keeps 5-char `zh_tail` for 6-char pack/entity
/// matching and 4-char `fg_hist` Markov state, and defers debug/pure-LM span fields to
/// `materialize_spans` over the warm `FivegramProbCache`.
#[derive(Debug, Clone, Copy)]
struct ArenaNode {
    score: f64,
    path_hash: u64,
    tokens_packed: u64,
    cum_user_score: f64,
    zh_tail: [char; 5],
    fg_hist: [u32; 4],
    prev_node: u32,
    edge_pos: u16,
    edge_idx: u16,
    span_count: u16,
    zh_tail_len: u8,
    fg_flags: u8,
}

const _: () = assert!(std::mem::size_of::<ArenaNode>() == 80);

impl ArenaNode {
    #[inline]
    fn fg_hist_len(&self) -> u8 {
        self.fg_flags & 0x0F
    }
    #[inline]
    fn is_tail(&self) -> bool {
        (self.fg_flags & 0x10) != 0
    }
    #[inline]
    fn is_py_or_custom(&self) -> bool {
        (self.fg_flags & 0x20) != 0
    }
}

#[derive(Debug, Clone, Copy)]
struct ScoredFinal {
    adj_score: f64,
    eos_pure_lm: f64,
    user_score: f64,
    node_idx: usize,
}

#[derive(Debug, Clone, Copy)]
struct PruneHeapItem {
    prio_key: i64,
    score_key: i64,
    idx: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CandidateGateMeta {
    pub last_matched_word_w: f64,
    pub min_fg_order: Option<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct DecodeStepTelemetry {
    pub neural_escalated: bool,
    pub stage1_top1_text: Option<String>,
    pub stage1_top2_gap: Option<f64>,
    /// Per-full-candidate `(pure_lm1_score, user_score)` aligned 1:1 with full candidates.
    pub candidate_orthogonal_scores: Vec<(f64, f64)>,
    /// Per-full-candidate complete pre-rerank Stage-1 total score aligned 1:1 with full candidates (B8).
    /// Combined with `candidate_orthogonal_scores`, recovers `s_chan_and_seg = (stage1_score - user_score) - pure_lm1_score`.
    pub candidate_stage1_scores: Vec<f64>,
    /// Exact `decoder.rs` Stage-2 backoff gate multiplier (`0.0`, `0.5`, or `1.0`) on Stage-1 Top-1.
    pub stage2_bo_boost_mult: f64,
    /// Exact `decoder.rs` Stage-2 isolated 2-char compound `W >= 0.72` predicate on Stage-1 Top-1.
    pub stage2_top0_isolated_2char_w: Option<f64>,
    /// Per-full-candidate Stage-2 gate metadata aligned 1:1 with full candidates.
    pub candidate_gate_meta: Vec<CandidateGateMeta>,
    /// Pre-interpolation genuine ranking scores for surfaced/clamped fallback candidates
    /// (standalone 1-hit drafts and Mohu Pass-1 Primary4 fallbacks), keyed by canonical
    /// simplified rendered text so `Session` recovers exact learning gaps regardless of
    /// `apply_fast_phrases`, `apply_post_filters`, or display score clamping (M4).
    pub fallback_genuine_scores: Vec<(String, f64)>,
    /// Audit-only complete post-rerank, post-fast-phrase, post-filter candidate list
    /// `(text, consumed_keys, final_score)` captured BEFORE pagination when `!fast_preedit`
    /// so PrefixReuse parity audits cover all ranks (1..=32+), not only visible page 0 (M5).
    pub candidate_final_audit: Vec<(String, usize, f64)>,
}

/// Causal pipeline stage responsible for a Top-1 sentence miss.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
pub enum WaterfallStage {
    DictOrGateMiss,
    SlotCapMiss,
    BeamPruneMiss,
    RerankPoolTruncMiss,
    NeuralFlipRegression,
    NeuralGateBlock,
    NeuralGuardBlock,
    NeuralSnlmApproxMiss,
    HomocodeSymmetryTie,
    ModelRankMiss,
}

impl WaterfallStage {
    pub const ALL: [Self; 10] = [
        Self::DictOrGateMiss, Self::SlotCapMiss, Self::BeamPruneMiss,
        Self::RerankPoolTruncMiss, Self::NeuralFlipRegression, Self::NeuralGateBlock,
        Self::NeuralGuardBlock, Self::NeuralSnlmApproxMiss, Self::HomocodeSymmetryTie, Self::ModelRankMiss,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::DictOrGateMiss => "DictOrGateMiss",
            Self::SlotCapMiss => "SlotCapMiss",
            Self::BeamPruneMiss => "BeamPruneMiss",
            Self::RerankPoolTruncMiss => "RerankPoolTruncMiss",
            Self::NeuralFlipRegression => "NeuralFlipRegression",
            Self::NeuralGateBlock => "NeuralGateBlock",
            Self::NeuralGuardBlock => "NeuralGuardBlock",
            Self::NeuralSnlmApproxMiss => "NeuralSnlmApproxMiss",
            Self::HomocodeSymmetryTie => "HomocodeSymmetryTie",
            Self::ModelRankMiss => "ModelRankMiss",
        }
    }
}

/// Per-sentence counterfactual waterfall error attribution diagnostic.
#[derive(Debug, Clone, PartialEq)]
pub struct WaterfallCaseDiag {
    pub stage: WaterfallStage,
    pub stage1_rank: Option<usize>,
    pub score_deficit: Option<f64>,
}

const DEFAULT_SLOT_CAPS: (usize, usize, usize) = (36, 12, 8);
const MOHU_ZRM_SLOT_CAPS: (usize, usize, usize) = (64, 16, 10);
const MOHU_ZRM_TWO_CODE_SLOT_CAPS: (usize, usize, usize) = (64, 0, 0);
const UNLIMITED_SLOT_CAPS: (usize, usize, usize) = (usize::MAX, usize::MAX, usize::MAX);

#[inline]
const fn default_slot_caps_for(scheme: InputScheme, two_code_pass: bool) -> (usize, usize, usize) {
    match (scheme, two_code_pass) {
        (InputScheme::Tiger, _) => DEFAULT_SLOT_CAPS,
        (InputScheme::MohuZrm, true) => MOHU_ZRM_TWO_CODE_SLOT_CAPS,
        (InputScheme::MohuZrm, false) => MOHU_ZRM_SLOT_CAPS,
    }
}

/// Namespace code-keyed `UserStore` records by input scheme while keeping `Tiger` keys
/// unprefixed for 100% backward compatibility with existing SQLite DBs and `.tigersync` files.
#[inline]
pub(crate) fn scheme_code_key<'a>(scheme: InputScheme, raw_code: &'a str) -> Cow<'a, str> {
    if raw_code.is_empty() || scheme == InputScheme::Tiger {
        Cow::Borrowed(raw_code)
    } else {
        let mut s = String::with_capacity("mohu_zrm:".len() + raw_code.len());
        s.push_str("mohu_zrm:");
        s.push_str(raw_code);
        Cow::Owned(s)
    }
}

#[inline]
const fn mohu_p34_base_tier_bonus(kind: SpanKind, has_fivegram: bool) -> f64 {
    match kind {
        SpanKind::Primary3 => if has_fivegram { 0.0 } else { 0.25 },
        SpanKind::Primary4 => if has_fivegram { 0.35 } else { 0.95 },
        _ => 0.0,
    }
}

#[derive(Debug, Clone)]
pub struct DecodeOutput {
    pub candidates: Vec<CandidateView>,
    pub preedit_segments: Vec<PreeditSegment>,
    pub active_key_count: usize,
    pub trailing_cap_active: bool,
    /// Number of leading `extras.amend_constraints` that survived LIFO satisfiability fallback
    /// (equals `extras.amend_constraints.len()` when no fallback occurred).
    pub surviving_amend_constraints: usize,
    pub telemetry: DecodeStepTelemetry,
}

/// Optional extra scoring hooks for live-context entities, cancellation, fast preedit preview, fast phrases, and amend constraints.
#[derive(Default)]
pub struct ExtraScoringContext<'a> {
    pub live_entities: Option<&'a HashMap<String, f64>>,
    pub cancel_token: Option<NeuralCancelToken<'a>>,
    pub fast_preedit: bool,
    pub fast_phrases: Option<&'a FastPhraseTable>,
    pub compound2_override: Option<&'a Compound2Map>,
    /// Diagnostic audit hook (R-M10): suppress all draft-phrase surfacing for causal counterfactual checks.
    pub suppress_drafts: bool,
    /// Active per-span smart-amend lattice anchoring constraints (empty = 0 overhead, 0.00% drift).
    pub amend_constraints: &'a [SpanAuxConstraint],
}

impl<'a> ExtraScoringContext<'a> {
    pub fn span_bonus(&self, surface: &str) -> f64 {
        let Some(entities) = self.live_entities else {
            return 0.0;
        };
        if let Some(&b) = entities.get(surface) {
            return b;
        }
        let lower = surface.to_ascii_lowercase();
        (lower != surface).then(|| entities.get(&lower).copied()).flatten().unwrap_or(0.0)
    }

    pub fn zh_tail_entity_bonus(&self, tail: &[char], tail_len: u8, ch: char) -> f64 {
        let Some(entities) = self.live_entities.filter(|m| !m.is_empty()) else {
            return 0.0;
        };
        let mut buf = ['\0'; 6];
        let tlen = (tail_len as usize).min(tail.len()).min(5);
        buf[..tlen].copy_from_slice(&tail[..tlen]);
        buf[tlen] = ch;
        let total = tlen + 1;
        let mut best = 0.0f64;
        for len in 2..=total {
            let s: String = buf[total - len..total].iter().collect();
            if let Some(&b) = entities.get(&s) {
                best = best.max(b);
            }
        }
        best
    }

    fn entities_fingerprint(&self) -> u64 {
        let mut h = fx_step(PATH_HASH_INIT, 0xa5a5_5a5a);
        if let Some(entities) = self.live_entities {
            h = fx_step(h, entities.len() as u64);
            let (mut xor_acc, mut sum_acc) = (0u64, 0u64);
            for (k, v) in entities {
                let eh = fx_step(hash_str_into(PATH_HASH_INIT, k), v.to_bits());
                xor_acc ^= eh;
                sum_acc = sum_acc.wrapping_add(eh);
            }
            h = fx_step(fx_step(h, xor_acc), sum_acc);
        }
        h
    }

    #[inline]
    fn amend_fingerprint(&self) -> u64 {
        amend_constraints_fingerprint(self.amend_constraints)
    }

    fn cacheable_fingerprint(&self) -> u64 {
        let base = fx_step(
            self.entities_fingerprint(),
            u64::from(self.fast_preedit) | (u64::from(self.suppress_drafts) << 1),
        );
        let with_fp = fx_step(base, self.fast_phrases.map_or(0, FastPhraseTable::revision));
        let afp = self.amend_fingerprint();
        if afp == 0 { with_fp } else { fx_step(with_fp, afp) }
    }
}

#[derive(Clone, Copy)]
struct DecodeEnv<'a> {
    config: &'a DecodeConfig,
    dict: &'a TigerDict,
    lexicon: &'a EnglishLexicon,
    lm: &'a ZhLm,
    store: &'a UserStore,
    pack_overlay: &'a PackOverlay,
    extras: &'a ExtraScoringContext<'a>,
    reject_tail_max_len: Option<&'a HashMap<char, u8>>,
    scheme: InputScheme,
    has_custom_phrases: bool,
    has_user_signals: bool,
    two_code_pass: bool,
}

impl<'a> DecodeEnv<'a> {
    #[inline]
    fn is_mohu_zrm(&self) -> bool { self.scheme == InputScheme::MohuZrm }
    #[inline]
    fn has_fg(&self) -> bool { self.lm.has_fivegram() }
    #[inline]
    fn char_rew(&self) -> f64 { if self.lm.has_fivegram() { 2.05 } else { self.config.char_reward } }
    #[inline]
    fn lookup_en(&self, lower: &str) -> Option<&'a EnEntry> {
        self.pack_overlay.lookup_en(lower).or_else(|| self.lexicon.exact(lower))
    }
    #[inline]
    fn has_en_prefix(&self, lower: &str) -> bool {
        self.lexicon.has_prefix(lower) || self.pack_overlay.has_en_prefix(lower)
    }
    #[inline]
    fn habit_delta(&self, prev_cjk: Option<char>, raw_code: &str, surface: &str) -> f64 {
        if !self.config.enable_user_learning {
            return 0.0;
        }
        let hl = self.config.habit_half_life_ticks;
        let key = scheme_code_key(self.scheme, raw_code);
        self.config.user_learning_scale
            * (self.store.query_span_delta_with_half_life_ticks(prev_cjk, &key, surface, hl)
                + query_paired_correction(self.store, self.scheme, raw_code, surface, hl))
    }
    #[inline]
    fn bigram_habit_delta(&self, prev_cjk: Option<char>, ch: char) -> f64 {
        match prev_cjk.filter(|_| self.config.enable_user_learning) {
            Some(pc) => self.config.user_learning_scale
                * self.store.query_bigram_bonus_for_scheme_with_half_life_ticks(
                    self.scheme,
                    pc,
                    ch,
                    self.config.habit_half_life_ticks,
                ),
            None => 0.0,
        }
    }
}

/// Consistent learning-clock revision pair for decode caches and async refinement validation (B7).
/// Returns `(store.revision(), 0)` when `enable_user_learning == false` so `NOLEARN` sessions never
/// suffer cache churn from another session advancing `commit_tick`.
#[inline]
pub(crate) fn effective_store_scoring_revision(store: &UserStore, enable_user_learning: bool) -> (u64, u64) {
    if enable_user_learning {
        store.scoring_revision()
    } else {
        (store.revision(), 0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FullCacheKey {
    segments_fp: u64,
    config_fp: u64,
    history_tail_fp: u64,
    extras_fp: u64,
    amend_fp: u64,
    store_revision: (u64, u64),
    pack_revision: u64,
    engine_revision: u64,
}

#[derive(Debug, Clone)]
struct PrefixBeamState {
    segments: Vec<LatticeSegment>,
    total_keys: usize,
    config_fp: u64,
    history_tail_fp: u64,
    extras_fp: u64,
    entities_fp: u64,
    amend_fp: u64,
    store_revision: (u64, u64),
    pack_revision: u64,
    engine_revision: u64,
    edges_by_start: Vec<Vec<CandidateEdge>>,
    arena: Vec<ArenaNode>,
    dp_ranges: Vec<(u32, u32)>,
}

struct PrefixReuse {
    arena: Vec<ArenaNode>,
    dp_ranges: Vec<(u32, u32)>,
    common_keys: usize,
}

// These tables contain engine-generated integer keys, never raw user strings.
#[derive(Debug, Clone, Default)]
struct BeamHasher(u64);

impl Hasher for BeamHasher {
    fn finish(&self) -> u64 { self.0 }
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.write_u64(u64::from_ne_bytes(chunk));
        }
        for &byte in rem { self.write_u64(u64::from(byte)); }
    }
    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct StateCountSlot {
    k0: u64,
    k1: u64,
    gen: u32,
    count: u8,
}

#[derive(Debug, Clone)]
struct StateCountTable {
    slots: Vec<StateCountSlot>,
    mask: usize,
    gen: u32,
    used: usize,
}

impl Default for StateCountTable {
    fn default() -> Self {
        Self { slots: Vec::new(), mask: 0, gen: 1, used: 0 }
    }
}

impl StateCountTable {
    #[inline]
    fn clear(&mut self) {
        self.used = 0;
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            for s in &mut self.slots {
                s.gen = 0;
            }
            self.gen = 1;
        }
    }

    fn grow(&mut self) {
        let new_cap = if self.slots.is_empty() { 512 } else { self.slots.len() * 2 };
        let new_mask = new_cap - 1;
        let mut next = vec![StateCountSlot::default(); new_cap];
        let cur_gen = self.gen;
        for &s in &self.slots {
            if s.gen == cur_gen {
                let h = fx_step(fx_step(0, s.k0), s.k1);
                let mut idx = ((h ^ (h >> 32)) as usize) & new_mask;
                while next[idx].gen == cur_gen {
                    idx = (idx + 1) & new_mask;
                }
                next[idx] = s;
            }
        }
        self.slots = next;
        self.mask = new_mask;
    }

    #[inline]
    fn get(&self, k0: u64, k1: u64) -> u8 {
        if self.slots.is_empty() {
            return 0;
        }
        let h = fx_step(fx_step(0, k0), k1);
        let mut idx = ((h ^ (h >> 32)) as usize) & self.mask;
        let g = self.gen;
        loop {
            let s = self.slots[idx];
            if s.gen != g {
                return 0;
            }
            if s.k0 == k0 && s.k1 == k1 {
                return s.count;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn increment(&mut self, k0: u64, k1: u64) {
        if (self.used + 1) * 2 >= self.slots.len() {
            self.grow();
        }
        let h = fx_step(fx_step(0, k0), k1);
        let mut idx = ((h ^ (h >> 32)) as usize) & self.mask;
        let g = self.gen;
        loop {
            let s = self.slots[idx];
            if s.gen != g {
                self.slots[idx] = StateCountSlot { k0, k1, gen: g, count: 1 };
                self.used += 1;
                return;
            }
            if s.k0 == k0 && s.k1 == k1 {
                self.slots[idx].count = s.count.saturating_add(1);
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn trim(&mut self) {
        self.clear();
        if self.slots.len() > 2048 {
            *self = Self::default();
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct SeenHashSlot {
    h: u64,
    gen: u32,
}

#[derive(Debug, Clone)]
struct SeenHashTable {
    slots: Vec<SeenHashSlot>,
    mask: usize,
    gen: u32,
    used: usize,
}

impl Default for SeenHashTable {
    fn default() -> Self {
        Self { slots: Vec::new(), mask: 0, gen: 1, used: 0 }
    }
}

impl SeenHashTable {
    #[inline]
    fn clear(&mut self) {
        self.used = 0;
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            for s in &mut self.slots {
                s.gen = 0;
            }
            self.gen = 1;
        }
    }

    fn grow(&mut self) {
        let new_cap = if self.slots.is_empty() { 512 } else { self.slots.len() * 2 };
        let new_mask = new_cap - 1;
        let mut next = vec![SeenHashSlot::default(); new_cap];
        let cur_gen = self.gen;
        for &s in &self.slots {
            if s.gen == cur_gen {
                let mut idx = ((s.h ^ (s.h >> 32)) as usize) & new_mask;
                while next[idx].gen == cur_gen {
                    idx = (idx + 1) & new_mask;
                }
                next[idx] = s;
            }
        }
        self.slots = next;
        self.mask = new_mask;
    }

    #[inline]
    fn insert(&mut self, h: u64) -> bool {
        if (self.used + 1) * 2 >= self.slots.len() {
            self.grow();
        }
        let mut idx = ((h ^ (h >> 32)) as usize) & self.mask;
        let g = self.gen;
        loop {
            let s = self.slots[idx];
            if s.gen != g {
                self.slots[idx] = SeenHashSlot { h, gen: g };
                self.used += 1;
                return true;
            }
            if s.h == h {
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn trim(&mut self) {
        self.clear();
        if self.slots.len() > 2048 {
            *self = Self::default();
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct LookaheadSlot {
    cp: u32,
    gen: u32,
    val: f64,
}

#[derive(Debug, Clone)]
struct LookaheadTable {
    slots: Vec<LookaheadSlot>,
    mask: usize,
    gen: u32,
    used: usize,
}

impl Default for LookaheadTable {
    fn default() -> Self {
        Self { slots: Vec::new(), mask: 0, gen: 1, used: 0 }
    }
}

impl LookaheadTable {
    #[inline]
    fn clear(&mut self) {
        self.used = 0;
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            for s in &mut self.slots {
                s.gen = 0;
            }
            self.gen = 1;
        }
    }

    fn grow(&mut self) {
        let new_cap = if self.slots.is_empty() { 256 } else { self.slots.len() * 2 };
        let new_mask = new_cap - 1;
        let mut next = vec![LookaheadSlot::default(); new_cap];
        let cur_gen = self.gen;
        for &s in &self.slots {
            if s.gen == cur_gen {
                let h = fx_step(0, u64::from(s.cp));
                let mut idx = ((h ^ (h >> 32)) as usize) & new_mask;
                while next[idx].gen == cur_gen {
                    idx = (idx + 1) & new_mask;
                }
                next[idx] = s;
            }
        }
        self.slots = next;
        self.mask = new_mask;
    }

    #[inline]
    fn get(&self, ch: char) -> Option<f64> {
        if self.slots.is_empty() {
            return None;
        }
        let cp = ch as u32;
        let h = fx_step(0, u64::from(cp));
        let mut idx = ((h ^ (h >> 32)) as usize) & self.mask;
        let g = self.gen;
        loop {
            let s = self.slots[idx];
            if s.gen != g {
                return None;
            }
            if s.cp == cp {
                return Some(s.val);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn put(&mut self, ch: char, val: f64) {
        if (self.used + 1) * 2 >= self.slots.len() {
            self.grow();
        }
        let cp = ch as u32;
        let h = fx_step(0, u64::from(cp));
        let mut idx = ((h ^ (h >> 32)) as usize) & self.mask;
        let g = self.gen;
        loop {
            let s = self.slots[idx];
            if s.gen != g {
                self.slots[idx] = LookaheadSlot { cp, gen: g, val };
                self.used += 1;
                return;
            }
            if s.cp == cp {
                self.slots[idx].val = val;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn trim(&mut self) {
        self.clear();
        if self.slots.len() > 1024 {
            *self = Self::default();
        }
    }
}

#[derive(Debug, Clone, Default)]
struct BeamScratch {
    buckets: Vec<Vec<ArenaNode>>,
    free_buckets: Vec<Vec<ArenaNode>>,
    tail_edges_buf: Vec<Vec<CandidateEdge>>,
    active_edges: Vec<(usize, u32)>,
    state_counts: StateCountTable,
    seen_hashes: SeenHashTable,
    prune_heap: Vec<PruneHeapItem>,
    lookahead_scores: LookaheadTable,
    ctx_bigrams_key: String,
    ctx_bigrams: HashSet<(char, char), BuildHasherDefault<BeamHasher>>,
    dict_entries_buf: Vec<DictEntry>,
    compound2_buf: Vec<Compound2Entry>,
    chain_buf: Vec<ArenaNode>,
    zh_run: Vec<char>,
    render_buf: String,
    final_nodes: Vec<ArenaNode>,
    scored_finals: Vec<ScoredFinal>,
}

/// Lightweight exact-match snapshot (~2 KB) published by background Stage-2 refinement
/// so `Session` never duplicates multi-megabyte `IncrementalDecodeCache` scratch arenas.
#[derive(Debug, Clone, Default)]
pub struct ExactDecodeCache {
    last_full_key: Option<FullCacheKey>,
    last_output: Option<DecodeOutput>,
}

impl ExactDecodeCache {
    #[allow(clippy::too_many_arguments)]
    fn build_key(
        segments: &[LatticeSegment],
        committed_history: &str,
        config: &DecodeConfig,
        store: &UserStore,
        pack_revision: u64,
        engine_revision: u64,
        extras: &ExtraScoringContext<'_>,
    ) -> FullCacheKey {
        FullCacheKey {
            segments_fp: segments_fingerprint(segments),
            config_fp: config_fingerprint(config),
            history_tail_fp: history_tail_fp(committed_history),
            extras_fp: extras.cacheable_fingerprint(),
            amend_fp: extras.amend_fingerprint(),
            store_revision: effective_store_scoring_revision(store, config.enable_user_learning),
            pack_revision,
            engine_revision,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lookup_exact_full(
        &self,
        segments: &[LatticeSegment],
        committed_history: &str,
        config: &DecodeConfig,
        store: &UserStore,
        pack_revision: u64,
        engine_revision: u64,
        extras: &ExtraScoringContext<'_>,
    ) -> Option<DecodeOutput> {
        let key = Self::build_key(segments, committed_history, config, store, pack_revision, engine_revision, extras);
        (self.last_full_key.as_ref() == Some(&key))
            .then(|| self.last_output.clone())
            .flatten()
    }

    #[inline]
    pub(crate) fn last_output_ref(&self) -> Option<&DecodeOutput> {
        self.last_output.as_ref()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lookup_exact_full_paged(
        &self,
        segments: &[LatticeSegment],
        committed_history: &str,
        config: &DecodeConfig,
        store: &UserStore,
        pack_revision: u64,
        engine_revision: u64,
        extras: &ExtraScoringContext<'_>,
        page_index: usize,
    ) -> Option<(usize, usize, DecodeOutput)> {
        let key = Self::build_key(segments, committed_history, config, store, pack_revision, engine_revision, extras);
        (self.last_full_key.as_ref() == Some(&key))
            .then(|| self.last_output.as_ref().map(|out| slice_cached_page(out, config.page_size, page_index)))
            .flatten()
    }

    /// Zero-clone move of an exact cached `DecodeOutput` (used right before commit clears the cache).
    #[allow(clippy::too_many_arguments)]
    pub fn take_exact_full(
        &mut self,
        segments: &[LatticeSegment],
        committed_history: &str,
        config: &DecodeConfig,
        store: &UserStore,
        pack_revision: u64,
        engine_revision: u64,
        extras: &ExtraScoringContext<'_>,
    ) -> Option<DecodeOutput> {
        let key = Self::build_key(segments, committed_history, config, store, pack_revision, engine_revision, extras);
        if self.last_full_key.as_ref() == Some(&key) {
            if let Some(out) = self.last_output.take() {
                self.last_full_key = None;
                return Some(out);
            }
        }
        None
    }
}

/// Incremental prefix & exact-match decode cache for `Session`.
#[derive(Debug, Clone, Default)]
pub struct IncrementalDecodeCache {
    last_full_key: Option<FullCacheKey>,
    last_output: Option<DecodeOutput>,
    prefix_state: Option<PrefixBeamState>,
    two_code_prefix_state: Option<PrefixBeamState>,
    prob_cache: Option<FivegramProbCache>,
    prob_cache_revision: Option<u64>,
    beam_scratch: BeamScratch,
    neural_scratch: Option<NeuralScratch>,
    last_prefix_reused_keys: usize,
    used_two_code_pass: bool,
    store_phrases_rev: Option<u64>,
    has_custom_phrases: bool,
}

impl IncrementalDecodeCache {
    pub fn new() -> Self { Self::default() }

    pub fn snapshot_exact(&self) -> ExactDecodeCache {
        ExactDecodeCache {
            last_full_key: self.last_full_key.clone(),
            last_output: self.last_output.clone(),
        }
    }

    fn clear_preedit_state(&mut self) {
        self.last_full_key = None;
        self.last_output = None;
        self.prefix_state = None;
        self.two_code_prefix_state = None;
        self.trim_beam_scratch();
        if let Some(ns) = &mut self.neural_scratch { ns.trim_transient(); }
        self.last_prefix_reused_keys = 0;
        self.used_two_code_pass = false;
        self.store_phrases_rev = None;
    }

    pub fn clear(&mut self) {
        self.clear_preedit_state();
        if let Some(pc) = &mut self.prob_cache { pc.clear(); }
        self.prob_cache_revision = None;
    }

    /// Shrink transient buffers when a session becomes idle (commit / Escape / reset).
    /// When `drop_all` is false, preserves `prob_cache` (keyed by `engine_revision`) and
    /// `NeuralKvTrie` across commits; when `drop_all` is true (e.g. `Session::reset(true, ...)`),
    /// releases both so idle sessions retain `< 16 KB`.
    pub fn trim_idle(&mut self, drop_all: bool) {
        if drop_all {
            self.clear();
            self.prob_cache = None;
            if let Some(mut ns) = self.neural_scratch.take() {
                ns.clear_and_shrink();
            }
            self.beam_scratch = BeamScratch::default();
        } else {
            self.clear_preedit_state();
        }
    }

    pub fn trim_transient_buffers(&mut self) {
        self.trim_beam_scratch();
        if let Some(ns) = &mut self.neural_scratch { ns.trim_transient(); }
    }

    fn trim_beam_scratch(&mut self) {
        // Recycle warm buckets into `free_buckets` (keeping up to 2 buckets with cap <= 4096)
        // so subsequent sentences/commits avoid repeated Vec reallocations while bounding dirty RSS.
        for bucket in &mut self.beam_scratch.buckets {
            let mut b = std::mem::take(bucket);
            b.clear();
            if b.capacity() > 0 && b.capacity() <= 4096 && self.beam_scratch.free_buckets.len() < 2 {
                self.beam_scratch.free_buckets.push(b);
            }
        }
        self.beam_scratch.buckets.clear();
        self.beam_scratch.buckets.shrink_to(16);
        self.beam_scratch.free_buckets.truncate(2);
        for bucket in &mut self.beam_scratch.free_buckets {
            bucket.clear();
            if bucket.capacity() > 4096 { *bucket = Vec::new(); }
        }
        for row in &mut self.beam_scratch.tail_edges_buf {
            row.clear();
        }
        if self.beam_scratch.tail_edges_buf.len() > 64 {
            self.beam_scratch.tail_edges_buf.truncate(64);
        }
        self.beam_scratch.active_edges.clear();
        if self.beam_scratch.active_edges.capacity() > 128 { self.beam_scratch.active_edges.shrink_to(128); }
        self.beam_scratch.state_counts.trim();
        self.beam_scratch.seen_hashes.trim();
        self.beam_scratch.prune_heap.clear();
        if self.beam_scratch.prune_heap.capacity() > 8192 { self.beam_scratch.prune_heap = Vec::new(); }
        self.beam_scratch.lookahead_scores.trim();
        self.beam_scratch.dict_entries_buf.clear();
        self.beam_scratch.compound2_buf.clear();
        self.beam_scratch.chain_buf.clear();
        self.beam_scratch.zh_run.clear();
        self.beam_scratch.render_buf.clear();
        self.beam_scratch.final_nodes.clear();
        self.beam_scratch.scored_finals.clear();
    }

    #[cfg(test)]
    pub fn has_cached_prefix(&self) -> bool { self.prefix_state.is_some() }

    #[cfg(test)]
    pub fn has_neural_scratch(&self) -> bool { self.neural_scratch.is_some() }

    #[cfg(test)]
    pub fn last_cached_key_len(&self) -> usize {
        self.prefix_state.as_ref().map_or(0, |p| p.total_keys)
    }

    pub fn last_prefix_reused_keys(&self) -> usize { self.last_prefix_reused_keys }
    #[inline]
    pub(crate) fn used_two_code_pass(&self) -> bool { self.used_two_code_pass }

    #[inline]
    pub(crate) fn last_output_ref(&self) -> Option<&DecodeOutput> {
        self.last_output.as_ref()
    }

    #[inline]
    pub(crate) fn neural_scratch_mut(&mut self) -> &mut NeuralScratch {
        self.neural_scratch.get_or_insert_with(NeuralScratch::default)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lookup_exact_full(
        &self,
        segments: &[LatticeSegment],
        committed_history: &str,
        config: &DecodeConfig,
        store: &UserStore,
        pack_revision: u64,
        engine_revision: u64,
        extras: &ExtraScoringContext<'_>,
    ) -> Option<DecodeOutput> {
        let key = ExactDecodeCache::build_key(segments, committed_history, config, store, pack_revision, engine_revision, extras);
        (self.last_full_key.as_ref() == Some(&key))
            .then(|| self.last_output.clone())
            .flatten()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lookup_exact_full_paged(
        &self,
        segments: &[LatticeSegment],
        committed_history: &str,
        config: &DecodeConfig,
        store: &UserStore,
        pack_revision: u64,
        engine_revision: u64,
        extras: &ExtraScoringContext<'_>,
        page_index: usize,
    ) -> Option<(usize, usize, DecodeOutput)> {
        let key = ExactDecodeCache::build_key(segments, committed_history, config, store, pack_revision, engine_revision, extras);
        (self.last_full_key.as_ref() == Some(&key))
            .then(|| self.last_output.as_ref().map(|out| slice_cached_page(out, config.page_size, page_index)))
            .flatten()
    }

    /// Zero-clone move of an exact cached `DecodeOutput` (used right before commit clears the cache).
    #[allow(clippy::too_many_arguments)]
    pub fn take_exact_full(
        &mut self,
        segments: &[LatticeSegment],
        committed_history: &str,
        config: &DecodeConfig,
        store: &UserStore,
        pack_revision: u64,
        engine_revision: u64,
        extras: &ExtraScoringContext<'_>,
    ) -> Option<DecodeOutput> {
        let key = ExactDecodeCache::build_key(segments, committed_history, config, store, pack_revision, engine_revision, extras);
        if self.last_full_key.as_ref() == Some(&key) {
            if let Some(out) = self.last_output.take() {
                self.last_full_key = None;
                self.last_prefix_reused_keys = out.active_key_count;
                return Some(out);
            }
        }
        None
    }
}

fn segments_fingerprint(segments: &[LatticeSegment]) -> u64 {
    let mut h = fx_step(PATH_HASH_INIT, segments.len() as u64);
    for seg in segments {
        match seg {
            LatticeSegment::Verbatim { raw, is_open } => {
                h = hash_str_into(fx_step(h, if *is_open { 11 } else { 10 }), raw);
            }
            LatticeSegment::Ident { raw } => {
                h = hash_str_into(fx_step(h, 20), raw);
            }
            LatticeSegment::Cap { raw, explicit_close } => {
                h = hash_str_into(fx_step(h, if *explicit_close { 31 } else { 30 }), raw);
            }
            LatticeSegment::Dual { keys } => {
                h = hash_str_into(fx_step(h, 40), keys);
            }
            LatticeSegment::Pinyin { raw, is_open } => {
                h = hash_str_into(fx_step(h, if *is_open { 51 } else { 50 }), raw);
            }
            LatticeSegment::Symbol { trigger } => {
                h = hash_str_into(fx_step(h, 60), trigger);
            }
        }
    }
    h
}

fn config_fingerprint(c: &DecodeConfig) -> u64 {
    let mut h = PATH_HASH_INIT;
    for f in [
        c.redundant3_penalty, c.redundant4_penalty, c.rare4_protection_bonus, c.rank_penalty_beta,
        c.cs_gate_2letter, c.cs_gate_3letter, c.cs_gate_4letter, c.cs_bonus_5plus,
        c.char_reward, c.user_learning_scale,
    ] {
        h = fx_step(h, f.to_bits());
    }
    h = fx_step(h, c.beam_width as u64);
    let flags = u64::from(c.pangu_spacing)
        | (u64::from(c.smart_punctuation) << 1)
        | (u64::from(c.enable_user_learning) << 2)
        | (u64::from(c.quick_symbol_auto_commit) << 3)
        | (u64::from(c.enable_post_filters) << 4)
        | (u64::from(c.traditional_output) << 5)
        | (u64::from(c.enable_fast_phrases) << 6)
        | ((c.input_scheme as u64) << 7);
    h = fx_step(h, flags);
    h = fx_step(h, u64::from(c.config_version));
    h = fx_step(h, c.page_size as u64);
    h = fx_step(h, c.habit_half_life_ticks);
    h = fx_step(h, c.enabled_packs.len() as u64);
    for p in &c.enabled_packs {
        h = hash_str_into(h, p);
    }
    h
}

#[inline]
fn history_tail_slice(committed_history: &str) -> &str {
    if committed_history.len() <= 96 {
        return committed_history;
    }
    match committed_history.char_indices().rev().nth(95) {
        Some((byte_idx, _)) => &committed_history[byte_idx..],
        None => committed_history,
    }
}

#[inline]
fn history_tail_fp(committed_history: &str) -> u64 {
    fnv1a64(history_tail_slice(committed_history).as_bytes())
}

fn compute_common_prefix_keys(prev: &[LatticeSegment], prev_total: usize, cur: &[LatticeSegment], cur_total: usize) -> usize {
    let mut offset = 0usize;
    for (p, c) in prev.iter().zip(cur.iter()) {
        if p.prefix_eq(c) {
            let len = p.key_len();
            if matches!(p, LatticeSegment::Cap { explicit_close: false, .. })
                && ((offset + len == prev_total) != (offset + len == cur_total))
            {
                break;
            }
            offset += len;
        } else if let (
            LatticeSegment::Dual { keys: pk },
            LatticeSegment::Dual { keys: ck },
        ) = (p, c)
        {
            let common = pk.as_bytes().iter().zip(ck.as_bytes()).take_while(|(a, b)| a == b).count();
            offset += common;
            break;
        } else {
            break;
        }
    }
    offset
}

struct SegmentScan {
    total_keys: usize,
    allow_single1: bool,
    trailing_empty_verbatim: bool,
    trailing_empty_pinyin: bool,
}

fn scan_segments(segments: &[LatticeSegment]) -> SegmentScan {
    let (mut total_keys, mut non_empty, mut has_non_dual) = (0usize, 0usize, false);
    let (mut trailing_empty_verbatim, mut trailing_empty_pinyin) = (false, false);
    for (idx, seg) in segments.iter().enumerate() {
        let is_last = idx + 1 == segments.len();
        let n = seg.key_len();
        match seg {
            LatticeSegment::Verbatim { is_open, .. } => {
                has_non_dual = true;
                if n == 0 && *is_open && is_last { trailing_empty_verbatim = true; }
            }
            LatticeSegment::Pinyin { is_open, .. } => {
                has_non_dual = true;
                if n == 0 && *is_open && is_last { trailing_empty_pinyin = true; }
            }
            LatticeSegment::Dual { .. } => {}
            _ => has_non_dual = true,
        }
        if n > 0 {
            total_keys += n;
            non_empty += 1;
        }
    }
    SegmentScan {
        total_keys,
        allow_single1: total_keys == 1 && non_empty == 1 && !has_non_dual,
        trailing_empty_verbatim,
        trailing_empty_pinyin,
    }
}

fn max_returned_cands_for(
    _segments: &[LatticeSegment],
    config: &DecodeConfig,
    lm: &ZhLm,
    scheme: InputScheme,
    two_code_pass: bool,
    fast_preedit: bool,
) -> usize {
    if fast_preedit {
        config.page_size.max(2)
    } else {
        let rerank_pool = if lm.has_neural() && (two_code_pass || scheme == InputScheme::MohuZrm) { 32 } else { 8 };
        config.page_size.max(rerank_pool)
    }
}

#[cfg(test)]
thread_local! {
    static REGIME_PROBE: std::cell::RefCell<serde_json::Value> = const { std::cell::RefCell::new(serde_json::Value::Null) };
}

#[derive(Debug, Clone, Copy)]
struct TwoCodeSig {
    eligible: bool,
    all_explicit_std: bool,
}

/// Detect whether an unlocked `Dual` utterance is a candidate for `2code` decoding
/// across both even and odd key counts (including mixed `EngAuto` spans).
fn detect_two_code_signature(
    hyp: &BeamHyp,
    segments: &[LatticeSegment],
    total_keys: usize,
    lm: &ZhLm,
    fast_preedit: bool,
    compound2_buf: &mut Vec<Compound2Entry>,
) -> TwoCodeSig {
    let none = TwoCodeSig { eligible: false, all_explicit_std: false };
    if total_keys < 4
        || !segments.iter().all(|s| matches!(
            s,
            LatticeSegment::Dual { .. } | LatticeSegment::Cap { .. } | LatticeSegment::Verbatim { .. }
        ))
    {
        return none;
    }
    let has_fg = lm.has_fivegram();
    let weak_order = if has_fg { 2 } else { 1 };
    let strong_order = if has_fg { 3 } else { 2 };
    let (mut pairs, mut derived, mut weak_explicit_pairs, mut cjk_keys, mut en_keys, mut tail_keys, mut weak_full, mut strong_full) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut bos_weak_full = false;
    let mut pair_codes = [[0u8; 2]; 2];
    let n_spans = hyp.spans.len();
    for (idx, (sp, sm)) in hyp.spans.iter().zip(hyp.span_meta.iter()).enumerate() {
        let len = sm.raw_end - sm.raw_start;
        if is_zh_span_kind(sp.kind) {
            if idx == 1 && bos_weak_full && (sm.matched_word_w >= 0.85 || sm.matched_order >= strong_order) {
                weak_full -= 1;
                strong_full += 1;
            }
            cjk_keys += len;
            if len == 2 {
                if pairs < 2 && sp.raw_code.len() == 2 {
                    let b = sp.raw_code.as_bytes();
                    pair_codes[pairs] = [b[0], b[1]];
                }
                pairs += 1;
                if sp.kind == SpanKind::Stem2 || sp.tier_delta < 0.0 {
                    derived += 1;
                } else if sm.raw_start > 0
                    && ((sm.matched_order <= weak_order && sm.matched_word_w < 0.85)
                        || (sm.matched_order == strong_order && sm.matched_word_w == 0.0))
                {
                    weak_explicit_pairs += 1;
                }
            } else if sm.matched_order <= weak_order && sm.matched_word_w == 0.0 {
                weak_full += 1;
                if idx == 0 && sm.raw_start == 0 {
                    bos_weak_full = true;
                }
            } else {
                strong_full += 1;
            }
        } else if matches!(sp.kind, SpanKind::EngAuto | SpanKind::EngCap | SpanKind::EngVerbatim) {
            en_keys += len;
        } else if sp.kind == SpanKind::IncompleteTail && idx + 1 == n_spans {
            tail_keys += len;
        } else {
            return none;
        }
    }
    let non_en_keys = total_keys.saturating_sub(en_keys);
    if non_en_keys < 4 {
        return none;
    }
    let has_derived = derived >= 1;
    let all_explicit = derived == 0 && weak_full == 0 && strong_full == 0 && pairs * 2 == cjk_keys;
    if non_en_keys.is_multiple_of(2) {
        let all_explicit_pairs = if all_explicit && tail_keys == 0 && pairs >= 2 {
            if non_en_keys == 4 && pairs == 2 {
                if fast_preedit {
                    let key4 = [pair_codes[0][0], pair_codes[0][1], pair_codes[1][0], pair_codes[1][1]];
                    lm.lookup_compound2_into(key4, compound2_buf);
                    !compound2_buf.is_empty()
                        || hyp.span_meta.last().is_some_and(|sm| sm.matched_word_w < 1.0)
                } else {
                    true
                }
            } else {
                weak_explicit_pairs >= 1
            }
        } else {
            false
        };
        let eligible = (tail_keys > 0 && strong_full == 0 && (has_derived || weak_full >= 1 || pairs >= 1))
            || (has_derived && pairs >= 2 && pairs * 2 * 100 >= cjk_keys * 60)
            || (weak_full >= 1 && pairs >= 2 && strong_full == 0 && pairs * 2 * 100 >= cjk_keys * 50)
            || (non_en_keys >= 6 && weak_full >= 2 && strong_full == 0)
            || (non_en_keys >= 10 && weak_full >= 2 && strong_full <= 1)
            || all_explicit_pairs;
        TwoCodeSig { eligible, all_explicit_std: all_explicit_pairs }
    } else {
        // Odd non-EN key length (>= 5): allow continuous `2code` decoding with a 1-key IncompleteTail.
        let all_explicit_odd = all_explicit && tail_keys == 1 && pairs >= 2 && weak_explicit_pairs >= 1;
        let eligible = (has_derived && tail_keys == 1 && (pairs >= 2 || (non_en_keys >= 7 && strong_full == 0)))
            || (has_derived && pairs >= 2 && (pairs * 2 + 1) * 100 >= cjk_keys * 60)
            || (pairs >= 1 && weak_full >= 1 && strong_full == 0)
            || (non_en_keys >= 7 && weak_full >= 2 && strong_full <= 1)
            || all_explicit_odd;
        TwoCodeSig { eligible, all_explicit_std: all_explicit_odd }
    }
}

fn is_valid_two_code_hyp(two: &BeamHyp) -> bool {
    let mut zh_pairs = 0usize;
    let n = two.spans.len();
    for (idx, (sp, sm)) in two.spans.iter().zip(two.span_meta.iter()).enumerate() {
        let len = sm.raw_end - sm.raw_start;
        if is_zh_span_kind(sp.kind) && len == 2 {
            zh_pairs += 1;
        } else if matches!(sp.kind, SpanKind::EngAuto | SpanKind::EngCap | SpanKind::EngVerbatim)
            || (idx + 1 == n && sp.kind == SpanKind::IncompleteTail && len == 1)
        {
            continue;
        } else {
            return false;
        }
    }
    zh_pairs >= 2
}

fn mohu_regime_score(hyp: &BeamHyp, has_fivegram: bool) -> f64 {
    let delta_rew = if has_fivegram { 1.45 } else { 0.85 };
    let mut cjk_chars = 0usize;
    let mut en_keys = 0usize;
    let mut p34_bonus = 0.0_f64;
    for (sp, sm) in hyp.spans.iter().zip(hyp.span_meta.iter()) {
        if is_zh_span_kind(sp.kind) {
            cjk_chars += sp.surface.chars().filter(|&c| is_cjk_char(c)).count();
            p34_bonus += mohu_p34_base_tier_bonus(sp.kind, has_fivegram);
        } else if matches!(sp.kind, SpanKind::EngAuto | SpanKind::EngCap | SpanKind::EngVerbatim) {
            en_keys += sm.raw_end.saturating_sub(sm.raw_start);
        }
    }
    hyp.score - p34_bonus + delta_rew * (cjk_chars as f64 + (en_keys as f64) * 0.5)
}
#[cfg(test)]
fn regime_quality(hyp: &BeamHyp, char_reward: f64) -> f64 {
    regime_quality_with_tail(hyp, char_reward, -1.8)
}

fn is_neural_2code_regime(
    scheme: InputScheme,
    two_code_pass: bool,
    nn_is_bpe: bool,
    committed_history_empty: bool,
    top0: &BeamHyp,
) -> bool {
    if scheme == InputScheme::MohuZrm {
        if committed_history_empty && top0.spans.len() == 1 {
            return false;
        }
        if two_code_pass {
            return true;
        }
        let mut zh_total = 0usize;
        let mut zh_len2 = 0usize;
        for (sp, sm) in top0.spans.iter().zip(top0.span_meta.iter()) {
            if is_zh_span_kind(sp.kind) {
                zh_total += 1;
                if sm.raw_end - sm.raw_start == 2 {
                    zh_len2 += 1;
                }
            }
        }
        zh_total >= 2 && zh_len2 * 2 >= zh_total
    } else {
        two_code_pass || (nn_is_bpe && top0.spans.len() >= 3
            && top0.spans.iter().zip(top0.span_meta.iter()).all(|(sp, sm)| {
                (is_zh_span_kind(sp.kind) && sm.raw_end - sm.raw_start == 2)
                    || matches!(sp.kind, SpanKind::EngAuto | SpanKind::EngCap | SpanKind::EngVerbatim)
            }))
    }
}

fn regime_quality_with_tail(hyp: &BeamHyp, char_reward: f64, tail_key_pen: f64) -> f64 {
    let mut cjk_chars = 0usize;
    let mut tail_adj = 0.0_f64;
    let mut chan_strip = 0.0_f64;
    for (sp, sm) in hyp.spans.iter().zip(hyp.span_meta.iter()) {
        for c in sp.surface.chars() {
            if is_cjk_char(c) {
                cjk_chars += 1;
            }
        }
        let klen = sm.raw_end - sm.raw_start;
        if sp.kind == SpanKind::IncompleteTail {
            tail_adj += tail_key_pen * (klen as f64) - sp.total_span_score;
        }
        if klen >= 2 {
            chan_strip += sp.tier_delta + sp.rank_penalty;
        }
    }
    hyp.score + tail_adj - cjk_chars as f64 * char_reward - chan_strip
}

fn prepare_tail_edges_buf(buf: &mut Vec<Vec<CandidateEdge>>, total_keys: usize) {
    let keep = buf.len().min(total_keys);
    for row in &mut buf[..keep] {
        row.clear();
    }
    buf.truncate(total_keys);
    buf.resize_with(total_keys, Vec::new);
}

fn slice_cached_page(cached: &DecodeOutput, page_size: usize, page_index: usize) -> (usize, usize, DecodeOutput) {
    let ps = page_size.max(1);
    let total = cached.candidates.len();
    let total_pages = total.div_ceil(ps).max(1);
    let clamped_idx = page_index.min(total_pages - 1);
    let start = clamped_idx * ps;
    let end = (start + ps).min(total);
    let candidates = if start < total { cached.candidates[start..end].to_vec() } else { Vec::new() };
    (
        clamped_idx,
        total_pages,
        DecodeOutput {
            candidates,
            preedit_segments: cached.preedit_segments.clone(),
            active_key_count: cached.active_key_count,
            trailing_cap_active: cached.trailing_cap_active,
            surviving_amend_constraints: cached.surviving_amend_constraints,
            telemetry: cached.telemetry.clone(),
        },
    )
}

fn slice_owned_page(mut output: DecodeOutput, page_size: usize, page_index: usize) -> (usize, usize, DecodeOutput) {
    let ps = page_size.max(1);
    let total = output.candidates.len();
    let total_pages = total.div_ceil(ps).max(1);
    let clamped_idx = page_index.min(total_pages - 1);
    let start = clamped_idx * ps;
    let end = (start + ps).min(total);
    if start == 0 {
        output.candidates.truncate(end);
    } else if start < total {
        output.candidates = output.candidates.drain(start..end).collect();
    } else {
        output.candidates.clear();
    }
    (clamped_idx, total_pages, output)
}

fn push_trailing_mode_badges(preedit: &mut Vec<PreeditSegment>, trailing_verbatim: bool, trailing_pinyin: bool) {
    if trailing_verbatim {
        preedit.push(PreeditSegment {
            display: "'".into(), raw: "'".into(), style: "en_verbatim".into(), badge: Some("EN".into()),
            suspect_level: 0, focus_kind: PreeditFocusKind::None, span_index: None,
        });
    }
    if trailing_pinyin {
        preedit.push(PreeditSegment {
            display: "`".into(), raw: "`".into(), style: "py_lookup".into(),
            badge: Some("拼·输入拼音反查拆法".into()),
            suspect_level: 0, focus_kind: PreeditFocusKind::None, span_index: None,
        });
    }
}

#[allow(clippy::too_many_arguments)]
pub fn decode_lattice_with_extras(
    segments: &[LatticeSegment],
    committed_history: &str,
    config: &DecodeConfig,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
    lm: &ZhLm,
    companion: &CompanionAssets,
    store: &UserStore,
    pack_overlay: &PackOverlay,
    pack_revision: u64,
    engine_revision: u64,
    extras: &ExtraScoringContext<'_>,
    cache: Option<&mut IncrementalDecodeCache>,
) -> DecodeOutput {
    decode_lattice_impl(
        segments, committed_history, config, dict, lexicon, lm,
        companion, store, pack_overlay, pack_revision, engine_revision, extras, cache, 0, false,
    ).2
}

/// Session-oriented cached decode returning only the requested candidate page (`page_size` items)
/// while storing the full `DecodeOutput` in `cache.last_output` without cloning surplus candidates.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_lattice_with_extras_paged(
    segments: &[LatticeSegment],
    committed_history: &str,
    config: &DecodeConfig,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
    lm: &ZhLm,
    companion: &CompanionAssets,
    store: &UserStore,
    pack_overlay: &PackOverlay,
    pack_revision: u64,
    engine_revision: u64,
    extras: &ExtraScoringContext<'_>,
    cache: Option<&mut IncrementalDecodeCache>,
    page_index: usize,
) -> (usize, usize, DecodeOutput) {
    decode_lattice_impl(
        segments, committed_history, config, dict, lexicon, lm,
        companion, store, pack_overlay, pack_revision, engine_revision, extras, cache, page_index, true,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_lattice_impl(
    segments: &[LatticeSegment],
    committed_history: &str,
    config: &DecodeConfig,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
    lm: &ZhLm,
    companion: &CompanionAssets,
    store: &UserStore,
    pack_overlay: &PackOverlay,
    pack_revision: u64,
    engine_revision: u64,
    extras: &ExtraScoringContext<'_>,
    mut cache: Option<&mut IncrementalDecodeCache>,
    page_index: usize,
    paged_return: bool,
) -> (usize, usize, DecodeOutput) {
    if let [LatticeSegment::Symbol { trigger }] = segments {
        if let Some(c) = cache.as_deref_mut() {
            c.clear();
        }
        let out = decode_symbol_trigger(trigger, config, companion, store);
        return if paged_return { slice_owned_page(out, config.page_size, page_index) } else { (0, 1, out) };
    }

    let config_fp = config_fingerprint(config);
    let history_tail_fp = history_tail_fp(committed_history);
    let store_revision = effective_store_scoring_revision(store, config.enable_user_learning);
    let entities_fp = extras.entities_fingerprint();
    let extras_fp = extras.cacheable_fingerprint();
    let amend_fp = extras.amend_fingerprint();
    let full_key = FullCacheKey {
        segments_fp: segments_fingerprint(segments),
        config_fp,
        history_tail_fp,
        extras_fp,
        amend_fp,
        store_revision,
        pack_revision,
        engine_revision,
    };

    if let Some(c) = cache.as_deref_mut() {
        if c.last_full_key.as_ref() == Some(&full_key) {
            if let Some(ref cached_out) = c.last_output {
                c.last_prefix_reused_keys = cached_out.active_key_count;
                return if paged_return {
                    slice_cached_page(cached_out, config.page_size, page_index)
                } else {
                    (0, 1, cached_out.clone())
                };
            }
        }
    }

    let norm_history_owned = (config.traditional_output && !committed_history.is_empty())
        .then(|| crate::filter::traditional_to_simplified(committed_history));
    let model_history: &str = norm_history_owned.as_deref().unwrap_or(committed_history);

    let scan = scan_segments(segments);
    let total_keys = scan.total_keys;
    if total_keys == 0 {
        if let Some(c) = cache.as_deref_mut() {
            c.last_prefix_reused_keys = 0;
        }
        let mut preedit_segments = Vec::new();
        push_trailing_mode_badges(&mut preedit_segments, scan.trailing_empty_verbatim, scan.trailing_empty_pinyin);
        return (0, 1, DecodeOutput {
            candidates: Vec::new(), preedit_segments,
            active_key_count: 0, trailing_cap_active: false,
            surviving_amend_constraints: 0,
            telemetry: DecodeStepTelemetry::default(),
        });
    }

    if let [LatticeSegment::Pinyin { raw, .. }] = segments {
        if !raw.is_empty() {
            let output = decode_standalone_pinyin(raw, total_keys, config, dict, companion);
            if let Some(c) = cache.as_deref_mut() {
                c.last_full_key = Some(full_key);
                c.prefix_state = None;
                if paged_return {
                    let res = slice_cached_page(&output, config.page_size, page_index);
                    c.last_output = Some(output);
                    return res;
                }
                c.last_output = Some(output.clone());
            }
            return if paged_return { slice_owned_page(output, config.page_size, page_index) } else { (0, 1, output) };
        }
    }

    let has_custom_phrases = match cache.as_deref_mut() {
        Some(c) if c.store_phrases_rev == Some(store_revision.0) => c.has_custom_phrases,
        Some(c) => {
            let has = !store.list_custom_phrases().is_empty();
            c.store_phrases_rev = Some(store_revision.0);
            c.has_custom_phrases = has;
            has
        }
        None => !store.list_custom_phrases().is_empty(),
    };
    let has_user_signals = config.enable_user_learning || extras.live_entities.is_some_and(|m| !m.is_empty());
    let reject_tails = if config.enable_user_learning && store.has_multichar_rejects() {
        store.snapshot_multichar_reject_tails()
    } else {
        HashMap::new()
    };
    let active_scheme = dict.scheme();
    let is_mohu_zrm = active_scheme == InputScheme::MohuZrm;
    let slot_caps = default_slot_caps_for(active_scheme, false);
    let env = DecodeEnv {
        config, dict, lexicon, lm, store, pack_overlay, extras,
        reject_tail_max_len: (!reject_tails.is_empty()).then_some(&reject_tails),
        scheme: active_scheme,
        has_custom_phrases, has_user_signals, two_code_pass: false,
    };
    let mut prob_cache_opt = lm.has_fivegram().then(|| {
        match cache.as_deref_mut().and_then(|c| c.prob_cache.take()) {
            Some(mut pc) => {
                if cache.as_deref().is_some_and(|c| c.prob_cache_revision != Some(engine_revision)) { pc.clear(); }
                pc
            }
            None => FivegramProbCache::with_capacity(4096),
        }
    });
    let mut neural_scratch_opt = cache.as_deref_mut().and_then(|c| c.neural_scratch.take());

    let can_cache_prefix = total_keys >= 2 && cache.is_some();
    let cur_cached_segs: Vec<LatticeSegment> = if can_cache_prefix {
        segments.iter().filter(|s| s.key_len() > 0).cloned().collect()
    } else {
        Vec::new()
    };

    let mut previous_prefix = cache.as_deref_mut().and_then(|c| c.prefix_state.take());
    let edge_common_opt = previous_prefix.as_ref().filter(|_| total_keys >= 2).and_then(|ps| {
        if ps.total_keys >= 2
            && ps.config_fp == config_fp
            && ps.history_tail_fp == history_tail_fp
            && ps.entities_fp == entities_fp
            && ps.amend_fp == amend_fp
            && ps.store_revision == store_revision
            && ps.pack_revision == pack_revision
            && ps.engine_revision == engine_revision
            && (!lm.has_fivegram() || (ps.total_keys == 2) == (total_keys == 2))
        {
            let common_keys = compute_common_prefix_keys(&ps.segments, ps.total_keys, &cur_cached_segs, total_keys);
            (common_keys > 0 && common_keys < ps.dp_ranges.len()).then_some(common_keys)
        } else {
            None
        }
    });
    let dp_common_opt = edge_common_opt.filter(|_| {
        previous_prefix.as_ref().is_some_and(|ps| ps.extras_fp == extras_fp)
    });
    let reused_edge_keys = edge_common_opt.unwrap_or(0);
    let mut edges_by_start = previous_prefix.as_mut().map(|ps| std::mem::take(&mut ps.edges_by_start)).unwrap_or_default();
    edges_by_start.resize_with(total_keys, Vec::new);
    edges_by_start.truncate(total_keys);
    for (pos, edges) in edges_by_start.iter_mut().enumerate() {
        if pos < reused_edge_keys {
            edges.retain(|e| e.raw_end <= reused_edge_keys);
        } else {
            edges.clear();
        }
    }
    let reused_prefix = dp_common_opt.and_then(|common_keys| previous_prefix.take().map(|ps| PrefixReuse {
        arena: ps.arena, dp_ranges: ps.dp_ranges, common_keys,
    }));
    let mut beam_scratch = cache.as_deref_mut().map(|c| std::mem::take(&mut c.beam_scratch)).unwrap_or_default();
    let mut tail_edges_by_start = std::mem::take(&mut beam_scratch.tail_edges_buf);
    prepare_tail_edges_buf(&mut tail_edges_by_start, total_keys);
    populate_lattice_edges(
        &env, segments, total_keys, reused_edge_keys, scan.allow_single1, slot_caps,
        &mut beam_scratch.dict_entries_buf, &mut beam_scratch.compound2_buf,
        &mut edges_by_start, &mut tail_edges_by_start,
    );

    let full_dual_code = match segments {
        [LatticeSegment::Dual { keys }] if keys.len() == total_keys => Some(keys.as_str()),
        _ => None,
    };

    let max_returned_cands = max_returned_cands_for(segments, config, lm, active_scheme, false, extras.fast_preedit);

    let (mut unique_hyps, dp_snapshot) = run_beam_dp(
        &env, total_keys, full_dual_code, model_history, &edges_by_start, &tail_edges_by_start,
        reused_prefix, can_cache_prefix, max_returned_cands, false, prob_cache_opt.as_mut(), &mut beam_scratch,
    );
    beam_scratch.tail_edges_buf = tail_edges_by_start;

    // LIFO fallback if active `amend_constraints` yield an unsatisfiable lattice (never return empty).
    if unique_hyps.is_empty() && !extras.amend_constraints.is_empty() {
        let fallback_extras = ExtraScoringContext {
            live_entities: extras.live_entities,
            cancel_token: extras.cancel_token,
            fast_preedit: extras.fast_preedit,
            fast_phrases: extras.fast_phrases,
            compound2_override: extras.compound2_override,
            suppress_drafts: extras.suppress_drafts,
            amend_constraints: &extras.amend_constraints[..extras.amend_constraints.len() - 1],
        };
        if let Some(c) = cache.as_deref_mut() {
            if let Some(pc) = prob_cache_opt.take() {
                c.prob_cache = Some(pc);
                c.prob_cache_revision = Some(engine_revision);
            }
            c.beam_scratch = beam_scratch;
            if let Some(ns) = neural_scratch_opt.take() {
                c.neural_scratch = Some(ns);
            }
        }
        return decode_lattice_impl(
            segments, committed_history, config, dict, lexicon, lm,
            companion, store, pack_overlay, pack_revision, engine_revision,
            &fallback_extras, None, page_index, paged_return,
        );
    }

    #[cfg(test)]
    REGIME_PROBE.with(|p| *p.borrow_mut() = serde_json::Value::Null);
    let mut used_two_code_pass = false;
    let mut effective_reused_keys = reused_edge_keys;
    let mut mohu_pass1_fallbacks: Vec<BeamHyp> = Vec::new();
    let mut standalone_draft_fallbacks: Vec<BeamHyp> = Vec::new();
    let mohu_non_en_keys = if is_mohu_zrm {
        let en_keys: usize = unique_hyps.first().map_or(0, |h| {
            h.spans
                .iter()
                .zip(h.span_meta.iter())
                .filter(|(sp, _)| matches!(sp.kind, SpanKind::EngAuto | SpanKind::EngCap | SpanKind::EngVerbatim))
                .map(|(_, sm)| sm.raw_end.saturating_sub(sm.raw_start))
                .sum()
        });
        total_keys.saturating_sub(en_keys)
    } else {
        0
    };
    let mohu_two_eligible = is_mohu_zrm
        && mohu_non_en_keys >= 4
        && segments.iter().all(|s| matches!(
            s,
            LatticeSegment::Dual { .. } | LatticeSegment::Cap { .. } | LatticeSegment::Verbatim { .. }
        ));
    let amend_preserves_two_code = extras
        .amend_constraints
        .iter()
        .any(|c| c.preserve_two_code_regime && c.raw_end.saturating_sub(c.raw_start) == 2)
        && total_keys >= 4
        && segments.iter().all(|s| matches!(
            s,
            LatticeSegment::Dual { .. } | LatticeSegment::Cap { .. } | LatticeSegment::Verbatim { .. }
        ));
    let two_sig = if is_mohu_zrm {
        TwoCodeSig {
            eligible: mohu_two_eligible,
            all_explicit_std: false,
        }
    } else {
        let mut sig = unique_hyps
            .first()
            .map_or(TwoCodeSig { eligible: false, all_explicit_std: false }, |h| {
                detect_two_code_signature(
                    h, segments, total_keys, lm, extras.fast_preedit, &mut beam_scratch.compound2_buf,
                )
            });
        if amend_preserves_two_code {
            sig.eligible = true;
            sig.all_explicit_std = false;
        }
        sig
    };
    let full_dual_keys = if config.enable_user_learning && segments.len() == 1 {
        match &segments[0] {
            LatticeSegment::Dual { keys } if (4..=12).contains(&keys.len()) && keys.len() % 2 == 0 => {
                Some(keys.as_str())
            }
            _ => None,
        }
    } else {
        None
    };
    let has_active_full_confirmed_entity = full_dual_keys.is_some_and(|keys| {
        store.has_any_active_personal_entity(
            &scheme_code_key(active_scheme, keys),
            config.habit_half_life_ticks,
        )
    });
    let has_active_full_draft = !extras.suppress_drafts
        && full_dual_keys.is_some_and(|keys| {
            store.has_any_active_draft_for_code(&scheme_code_key(active_scheme, keys))
        });
    let entity_triggers_two_code = !is_mohu_zrm && !two_sig.eligible && has_active_full_confirmed_entity;
    if two_sig.eligible || entity_triggers_two_code {
        let two_env = DecodeEnv { two_code_pass: true, ..env };
        let mut previous_two = cache.as_deref_mut().and_then(|c| c.two_code_prefix_state.take());
        let two_edge_reused = previous_two.as_ref().filter(|ps| ps.total_keys >= 2
            && ps.config_fp == config_fp
            && ps.history_tail_fp == history_tail_fp && ps.entities_fp == entities_fp
            && ps.amend_fp == amend_fp
            && ps.store_revision == store_revision && ps.pack_revision == pack_revision
            && ps.engine_revision == engine_revision
            && (ps.total_keys == 2) == (total_keys == 2))
            .map_or(0, |ps| {
                let ck = compute_common_prefix_keys(&ps.segments, ps.total_keys, &cur_cached_segs, total_keys);
                if ck < ps.dp_ranges.len() { ck } else { 0 }
            });
        let two_dp_reused = if two_edge_reused > 0
            && previous_two.as_ref().is_some_and(|ps| ps.extras_fp == extras_fp)
        {
            two_edge_reused
        } else {
            0
        };
        let mut two_edges = previous_two.as_mut().map(|ps| std::mem::take(&mut ps.edges_by_start)).unwrap_or_default();
        two_edges.resize_with(total_keys, Vec::new);
        two_edges.truncate(total_keys);
        for (pos, edges) in two_edges.iter_mut().enumerate() {
            if pos < two_edge_reused { edges.retain(|e| e.raw_end <= two_edge_reused); } else { edges.clear(); }
        }
        let mut two_tails = std::mem::take(&mut beam_scratch.tail_edges_buf);
        prepare_tail_edges_buf(&mut two_tails, total_keys);
        populate_lattice_edges(
            &two_env, segments, total_keys, two_edge_reused, scan.allow_single1,
            default_slot_caps_for(active_scheme, true),
            &mut beam_scratch.dict_entries_buf, &mut beam_scratch.compound2_buf,
            &mut two_edges, &mut two_tails,
        );
        let two_prefix = previous_two.filter(|_| two_dp_reused > 0).map(|ps| PrefixReuse {
            arena: ps.arena, dp_ranges: ps.dp_ranges, common_keys: two_dp_reused,
        });
        let two_pool = max_returned_cands_for(segments, config, lm, active_scheme, true, extras.fast_preedit);
        let (two_hyps, two_snapshot) = run_beam_dp(
            &two_env, total_keys, full_dual_code, model_history, &two_edges, &two_tails,
            two_prefix, can_cache_prefix, two_pool, false, prob_cache_opt.as_mut(), &mut beam_scratch,
        );
        beam_scratch.tail_edges_buf = two_tails;
        if let Some(c) = cache.as_deref_mut() {
            let still_fresh = effective_store_scoring_revision(store, config.enable_user_learning) == store_revision;
            c.two_code_prefix_state = if still_fresh {
                two_snapshot.map(|(arena, dp_ranges)| PrefixBeamState {
                    segments: cur_cached_segs.clone(), total_keys, config_fp, history_tail_fp,
                    extras_fp, entities_fp, amend_fp, store_revision, pack_revision, engine_revision,
                    edges_by_start: two_edges, arena, dp_ranges,
                })
            } else {
                None
            };
        }
        #[cfg(test)]
        if std::env::var_os("TIGER_DEV_PROBE").is_some() { REGIME_PROBE.with(|p| *p.borrow_mut() = serde_json::json!({
            "std": unique_hyps.first().map(|h| h.rendered.clone()),
            "two": two_hyps.first().map(|h| h.rendered.clone()),
            "std_quality": unique_hyps.first().map(|h| regime_quality(h, env.char_rew())),
            "two_quality": two_hyps.first().map(|h| regime_quality(h, env.char_rew())),
        })); }
        let accept_two = if is_mohu_zrm {
            match (two_hyps.first(), unique_hyps.first()) {
                (Some(two), Some(mix)) if is_valid_two_code_hyp(two) => {
                    let two_has_tail = two.spans.last().is_some_and(|sp| sp.kind == SpanKind::IncompleteTail);
                    let mix_has_tail = mix.spans.last().is_some_and(|sp| sp.kind == SpanKind::IncompleteTail);
                    let mix_has_p34 = mix.spans.iter().any(|sp| matches!(sp.kind, SpanKind::Primary3 | SpanKind::Primary4));
                    if !two_has_tail && mix_has_tail {
                        true
                    } else if two_has_tail && !mix_has_tail {
                        false
                    } else if !mix_has_p34 {
                        two.score >= mix.score - 1e-6
                    } else {
                        mohu_regime_score(two, lm.has_fivegram()) >= mohu_regime_score(mix, lm.has_fivegram())
                    }
                }
                (Some(two), None) if is_valid_two_code_hyp(two) => true,
                _ => false,
            }
        } else {
            match (two_hyps.first(), unique_hyps.first()) {
                (Some(two), Some(std)) if is_valid_two_code_hyp(two) => {
                    let two_has_tail = two.spans.last().is_some_and(|sp| sp.kind == SpanKind::IncompleteTail);
                    let std_has_tail = std.spans.last().is_some_and(|sp| sp.kind == SpanKind::IncompleteTail);
                    let std_formed_word = std.span_meta.last().is_some_and(|sm| sm.matched_word_w >= 0.85 || sm.matched_order >= 3);
                    let margin = if two_sig.all_explicit_std && total_keys <= 4 && std_formed_word {
                        0.45
                    } else if two_has_tail && !std_has_tail && total_keys < 9 {
                        0.35
                    } else {
                        -1e-9
                    };
                    let std_tail_pen = if !two_has_tail && std_has_tail { -6.5 } else { -1.8 };
                    let two_q = regime_quality_with_tail(two, env.char_rew(), -1.8);
                    let std_q = regime_quality_with_tail(std, env.char_rew(), std_tail_pen);
                    let check_n = if extras.fast_preedit { 1 } else { 8 };
                    let unlocked_close_derived = !two_sig.all_explicit_std
                        || two.user_score > std.user_score + 1e-6
                        || two_hyps.iter().take(check_n).any(|h| {
                            two.score - h.score <= 3.20
                                && h.spans.iter().zip(h.span_meta.iter()).any(|(sp, sm)| {
                                    sp.kind == SpanKind::Stem2
                                        || sp.tier_delta < 0.0
                                        || (is_zh_span_kind(sp.kind) && !sm.is_explicit_short)
                                })
                        });
                    unlocked_close_derived && two_q >= std_q + margin
                }
                _ => false,
            }
        };
        if accept_two {
            if is_mohu_zrm && !extras.fast_preedit {
                // Preserve non-duplicate top Pass-1 `Primary4` (and `Primary3`) hypotheses as
                // lower-ranked selectable candidates so exact 4-key chars (e.g. `吧=badm`,
                // `㖠=badm`, `我=wotu`) remain reachable even when Pass 2 (`2+2`) wins #1.
                for h in unique_hyps.iter().filter(|h| h.spans.len() == 1 && h.spans[0].kind == SpanKind::Primary4) {
                    if !mohu_pass1_fallbacks.iter().any(|x| x.rendered == h.rendered) {
                        mohu_pass1_fallbacks.push(h.clone());
                    }
                }
                if total_keys == 4
                    && matches!(segments, [LatticeSegment::Dual { keys }] if keys.len() == 4)
                {
                    let char_rew = env.char_rew();
                    let prev_cjk = trailing_clause_cjk(model_history);
                    for edge in &edges_by_start[0] {
                        if edge.raw_end == 4 && edge.kind == SpanKind::Primary4 {
                            if let EdgePayload::Zh { ch, is_explicit_short, tier_delta, rank_penalty, .. } = edge.payload {
                                let surface = edge.surface.as_str();
                                if mohu_pass1_fallbacks.iter().any(|h| h.rendered == surface) {
                                    continue;
                                }
                                let lm_score = env.lm.unigram_ln_prob(ch, env.dict);
                                let user_delta = if env.has_user_signals {
                                    env.habit_delta(prev_cjk, &edge.raw_code, surface) + env.extras.span_bonus(surface)
                                } else {
                                    0.0
                                };
                                let total_span_score = lm_score + tier_delta + rank_penalty + char_rew + user_delta;
                                mohu_pass1_fallbacks.push(BeamHyp {
                                    score: total_span_score,
                                    stage1_score: total_span_score,
                                    pure_lm1_score: lm_score,
                                    user_score: user_delta,
                                    rendered: surface.to_string(),
                                    spans: vec![SpanDebug {
                                        raw_code: edge.raw_code.to_string(),
                                        surface: surface.to_string(),
                                        kind: SpanKind::Primary4,
                                        dict_rank: edge.dict_rank,
                                        lm_score,
                                        tier_delta,
                                        rank_penalty,
                                        cs_delta: 0.0,
                                        user_delta,
                                        annotation: None,
                                        total_span_score,
                                    }],
                                    span_meta: vec![SpanMeta {
                                        raw_start: 0,
                                        raw_end: 4,
                                        matched_word_w: 0.0,
                                        matched_order: 1,
                                        hist_depth: 0,
                                        is_explicit_short,
                                    }],
                                    is_regime_fallback: true,
                                    ..BeamHyp::default()
                                });
                            }
                        }
                    }
                }
                for h in unique_hyps.iter().filter(|h| {
                    !(h.spans.len() == 1 && h.spans[0].kind == SpanKind::Primary4)
                        && h.spans.iter().any(|sp| matches!(sp.kind, SpanKind::Primary3 | SpanKind::Primary4))
                }) {
                    if mohu_pass1_fallbacks.len() >= 8 {
                        break;
                    }
                    if !mohu_pass1_fallbacks.iter().any(|x| x.rendered == h.rendered) {
                        mohu_pass1_fallbacks.push(h.clone());
                    }
                }
            }
            unique_hyps = two_hyps;
            used_two_code_pass = true;
            effective_reused_keys = effective_reused_keys.max(two_edge_reused);
        }
    }

    // P1-3 (a) Pre-Stage-2 Hide interception: filter hidden candidates BEFORE computing Stage-2
    // gates (`s1_model_gap`, `stage2_bo_boost_mult`, `top0_isolated_2char_w`) and BEFORE Stage-2
    // rerank so hidden candidates never occupy Top-K or pollute Stage-2 margin gates.
    if store.has_candidate_overrides() {
        unique_hyps.retain(|h| !is_hyp_hidden(store, active_scheme, full_dual_code, config.pangu_spacing, h));
        mohu_pass1_fallbacks.retain(|h| !is_hyp_hidden(store, active_scheme, full_dual_code, config.pangu_spacing, h));
    }

    let stage1_top1_text = (!extras.fast_preedit && lm.has_neural())
        .then(|| unique_hyps.first().map(|h| h.rendered.clone()))
        .flatten();
    let stage1_top2_gap = (unique_hyps.len() >= 2).then(|| unique_hyps[0].score - unique_hyps[1].score);
    let stage2_bo_boost_mult = if extras.fast_preedit {
        0.0
    } else {
        compute_stage2_bo_boost_mult(&unique_hyps, lm.has_fivegram())
    };
    let stage2_top0_isolated_2char_w = if extras.fast_preedit {
        None
    } else {
        compute_top0_isolated_2char_w(&unique_hyps, lm.has_fivegram(), model_history).map(f64::from)
    };

    let neural_escalated = if extras.fast_preedit {
        false
    } else {
        maybe_rerank_with_neural_with_opts(
            model_history, used_two_code_pass, active_scheme, lm, store, segments, &mut unique_hyps, &mut neural_scratch_opt,
            NeuralRerankOptions::default(), extras.cancel_token, extras.amend_constraints,
        )
    };

    let mut fallback_genuine_scores: Vec<(String, f64)> = Vec::new();
    if !mohu_pass1_fallbacks.is_empty() && !unique_hyps.is_empty() {
        let insert_at = unique_hyps.len().min(5);
        let hi_score = unique_hyps[insert_at - 1].score;
        let lo_score = unique_hyps.get(insert_at).map(|h| h.score);
        let mut to_insert: Vec<BeamHyp> = Vec::new();
        for mut fb in mohu_pass1_fallbacks {
            if unique_hyps.iter().any(|h| h.rendered == fb.rendered)
                || to_insert.iter().any(|h| h.rendered == fb.rendered)
            {
                continue;
            }
            fb.is_regime_fallback = true;
            to_insert.push(fb);
            if to_insert.len() >= 8 {
                break;
            }
        }
        if !to_insert.is_empty() {
            // Keep exact single-char Primary4 fallbacks first, ordered descending by real score,
            // then assign strictly non-increasing scores inside `(lo_score, hi_score)` so scores
            // and softmax confidences stay monotonic across the full candidate list.
            // Cross-regime Mohu Pass-1 fallbacks carry `is_regime_fallback = true` so `session.rs`
            // uses a fixed conservative step (2.2 nats) without cross-regime subtraction.
            to_insert.sort_by(|a, b| {
                let a_p4 = a.spans.len() == 1 && a.spans[0].kind == SpanKind::Primary4;
                let b_p4 = b.spans.len() == 1 && b.spans[0].kind == SpanKind::Primary4;
                b_p4.cmp(&a_p4).then_with(|| b.score.total_cmp(&a.score))
            });
            let n = to_insert.len();
            if let Some(lo) = lo_score {
                let gap = (hi_score - lo).max(0.0);
                for (i, fb) in to_insert.iter_mut().enumerate() {
                    fb.score = hi_score - gap * ((i + 1) as f64 / (n + 1) as f64);
                }
            } else {
                let mut prev = hi_score;
                for fb in &mut to_insert {
                    fb.score = fb.score.min(prev - 0.01);
                    prev = fb.score;
                }
            }
            unique_hyps.splice(insert_at..insert_at, to_insert);
        }
    }

    if has_active_full_draft && !extras.fast_preedit {
        if let Some(keys) = full_dual_keys {
            standalone_draft_fallbacks = collect_standalone_draft_hyps(
                &env, keys, total_keys, model_history, prob_cache_opt.as_mut(),
            );
        }
    }

    if !standalone_draft_fallbacks.is_empty() && !unique_hyps.is_empty() {
        // B9 + M3 + M4: presentation-only post-Stage-2 surfacing of verified active standalone
        // 1-hit drafts into Top-5 (strictly `< #1`). Drafts never enter DP or Stage-2 inputs,
        // genuine pre-interpolation scores are preserved in `fallback_genuine_scores`, and the
        // complete Top-5 draft budget (up to 2 drafts) is reserved so existing rank-5 drafts
        // cannot be displaced to rank 6+ and equal-leader ties never produce `fb.score >= #1`.
        standalone_draft_fallbacks.sort_by(|a, b| {
            b.score.total_cmp(&a.score).then_with(|| a.rendered.cmp(&b.rendered))
        });
        let mut target_drafts: Vec<BeamHyp> = Vec::with_capacity(2);
        for fb in standalone_draft_fallbacks {
            let matches_clean_top0 = unique_hyps[0].rendered == fb.rendered
                && !unique_hyps[0].spans.iter().any(|sp| sp.kind == SpanKind::IncompleteTail);
            if matches_clean_top0 || target_drafts.iter().any(|h| h.rendered == fb.rendered) {
                continue;
            }
            target_drafts.push(fb);
            if target_drafts.len() >= 2 {
                break;
            }
        }
        let clean_top5_idx = |rendered: &str, hyps: &[BeamHyp]| -> Option<usize> {
            hyps.iter().enumerate().take(5).skip(1).find_map(|(idx, h)| {
                (h.rendered == rendered
                    && !h.spans.iter().any(|sp| sp.kind == SpanKind::IncompleteTail))
                .then_some(idx)
            })
        };
        let n_missing = target_drafts
            .iter()
            .filter(|fb| clean_top5_idx(&fb.rendered, &unique_hyps).is_none())
            .count();
        if n_missing > 0 {
            let mut to_surface: Vec<(BeamHyp, f64)> = Vec::with_capacity(target_drafts.len());
            for fb in target_drafts {
                if let Some(existing_idx) = clean_top5_idx(&fb.rendered, &unique_hyps) {
                    if existing_idx + n_missing < 5 {
                        continue;
                    }
                    let existing = unique_hyps.remove(existing_idx);
                    let genuine_score = existing.score;
                    to_surface.push((existing, genuine_score));
                } else {
                    let genuine_score = if let Some(dup_idx) = unique_hyps.iter().position(|h| h.rendered == fb.rendered) {
                        if dup_idx == 0 {
                            continue;
                        }
                        let existing = unique_hyps.remove(dup_idx);
                        if existing.spans.iter().any(|sp| sp.kind == SpanKind::IncompleteTail) {
                            fb.score
                        } else {
                            existing.score
                        }
                    } else {
                        fb.score
                    };
                    to_surface.push((fb, genuine_score));
                }
            }
            if !to_surface.is_empty() {
                to_surface.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.rendered.cmp(&b.0.rendered)));
                let n = to_surface.len();
                let max_insert = 5usize.saturating_sub(n).max(1).min(unique_hyps.len());
                let top0_score = unique_hyps[0].score;
                let mut insert_at = 1usize.min(unique_hyps.len());
                while insert_at < max_insert && unique_hyps[insert_at].score >= top0_score {
                    insert_at += 1;
                }
                let hi_score = unique_hyps[insert_at - 1].score;
                let lo_score = unique_hyps.get(insert_at).map(|h| h.score);
                let strict_eps = (top0_score.abs() * 1e-9).max(1e-6);
                let mut spliced = Vec::with_capacity(n);
                let mut prev_score = hi_score;
                let mut need_clamp_tail = false;
                for (i, (mut fb, genuine_score)) in to_surface.into_iter().enumerate() {
                    fallback_genuine_scores.push((fb.rendered.clone(), genuine_score));
                    let cand_score = if let Some(lo) = lo_score {
                        let gap = (hi_score - lo).max(0.0);
                        let span = gap.min(0.10);
                        let interp = lo + span * ((n - i) as f64 / (n + 1) as f64);
                        if gap > 0.0 && interp < top0_score && interp < prev_score && interp >= lo {
                            interp
                        } else {
                            need_clamp_tail = true;
                            top0_score.min(prev_score) - strict_eps
                        }
                    } else {
                        fb.score.min(top0_score.min(prev_score) - 0.01)
                    };
                    fb.score = cand_score;
                    prev_score = cand_score;
                    spliced.push(fb);
                }
                if need_clamp_tail {
                    let floor_score = prev_score;
                    for tail_h in unique_hyps.iter_mut().skip(insert_at) {
                        if tail_h.score > floor_score {
                            if !fallback_genuine_scores.iter().any(|(r, _)| r == &tail_h.rendered) {
                                fallback_genuine_scores.push((tail_h.rendered.clone(), tail_h.score));
                            }
                            tail_h.score = floor_score;
                        }
                    }
                }
                unique_hyps.splice(insert_at..insert_at, spliced);
            }
        }
    }

    let mut telemetry = DecodeStepTelemetry {
        neural_escalated,
        stage1_top1_text,
        stage1_top2_gap,
        candidate_orthogonal_scores: if extras.fast_preedit {
            Vec::new()
        } else {
            unique_hyps.iter().map(|h| (h.pure_lm1_score, h.user_score)).collect()
        },
        candidate_stage1_scores: if extras.fast_preedit {
            Vec::new()
        } else {
            unique_hyps.iter().map(|h| h.stage1_score).collect()
        },
        stage2_bo_boost_mult,
        stage2_top0_isolated_2char_w,
        candidate_gate_meta: if extras.fast_preedit {
            Vec::new()
        } else {
            unique_hyps
                .iter()
                .map(|h| CandidateGateMeta {
                    last_matched_word_w: h.span_meta.last().map_or(0.0, |sm| f64::from(sm.matched_word_w)),
                    min_fg_order: lm.has_fivegram().then(|| {
                        h.span_meta.iter().filter(|sm| sm.matched_order > 0).map(|sm| sm.matched_order).min()
                    }).flatten(),
                })
                .collect()
        },
        fallback_genuine_scores,
        candidate_final_audit: Vec::new(),
    };

    let max_score = unique_hyps.first().map_or(0.0, |h| h.score);
    let sum_exp = unique_hyps.iter().map(|h| (h.score - max_score).exp()).sum::<f64>().max(1e-12);
    let trailing_cap_active = unique_hyps
        .first()
        .and_then(|h| h.spans.last().zip(h.span_meta.last()))
        .is_some_and(|(sp, sm)| sp.kind == SpanKind::EngCap && sm.raw_end == total_keys);

    let mut preedit_segments = Vec::with_capacity(unique_hyps.first().map_or(2, |h| h.spans.len() + 2));
    if let Some(best) = unique_hyps.first() {
        for (span_idx, sp) in best.spans.iter().enumerate() {
            let style = match sp.kind {
                SpanKind::EngVerbatim => "en_verbatim",
                SpanKind::EngCap => "en_cap",
                SpanKind::EngAuto => "en_auto",
                SpanKind::PinyinLookup => "py_lookup",
                SpanKind::QuickSymbol => "quick_sym",
                SpanKind::IncompleteTail => "tail_raw",
                _ => "active_zh",
            };
            let badge = if sp.kind == SpanKind::PinyinLookup {
                Some("拼".into())
            } else if sp.kind == SpanKind::EngVerbatim {
                Some("EN".into())
            } else if sp.kind == SpanKind::QuickSymbol {
                Some("符".into())
            } else {
                None
            };
            let display = if sp.kind == SpanKind::PinyinLookup {
                format!("`{}", sp.raw_code)
            } else {
                sp.raw_code.clone()
            };
            preedit_segments.push(PreeditSegment {
                display, raw: sp.raw_code.clone(), style: style.into(), badge,
                suspect_level: 0, focus_kind: PreeditFocusKind::None, span_index: Some(span_idx),
            });
        }
    }
    push_trailing_mode_badges(&mut preedit_segments, scan.trailing_empty_verbatim, scan.trailing_empty_pinyin);

    let has_open_special_mode = scan.trailing_empty_verbatim
        || scan.trailing_empty_pinyin
        || segments.iter().any(|seg| matches!(
            seg,
            LatticeSegment::Verbatim { is_open: true, .. }
                | LatticeSegment::Pinyin { is_open: true, .. }
                | LatticeSegment::Symbol { .. }
        ));

    let mut partial_candidates: Vec<CandidateView> = Vec::new();
    if !(extras.fast_preedit && unique_hyps.len() >= config.page_size) && total_keys >= 4 && !has_open_special_mode {
        if let Some(best) = unique_hyps.first().filter(|b| b.spans.len() >= 2) {
            let min_full_score = unique_hyps.last().map_or(best.score, |h| h.score);
            for prefix_span_count in 1..best.spans.len() {
                if partial_candidates.len() >= 3 {
                    break;
                }
                let prefix_spans = &best.spans[..prefix_span_count];
                let prefix_meta = &best.span_meta[..prefix_span_count];
                if prefix_spans.last().is_some_and(|sp| sp.kind == SpanKind::IncompleteTail) {
                    continue;
                }
                let consumed_keys = prefix_meta.last().map_or(0, |sm| sm.raw_end);
                if consumed_keys == 0 || consumed_keys >= total_keys {
                    continue;
                }
                let text = render_spans_text(prefix_spans, config.pangu_spacing);
                if text.is_empty()
                    || unique_hyps.iter().any(|h| h.rendered == text)
                    || partial_candidates.iter().any(|c| c.text == text)
                {
                    continue;
                }
                partial_candidates.push(CandidateView {
                    text,
                    score: min_full_score - 1.0 - (partial_candidates.len() as f64) * 0.1,
                    confidence: 0.0,
                    comment: Some("前段上屏".into()),
                    spans: prefix_spans.to_vec(),
                    consumed_keys,
                    diff_ranges: Vec::new(),
                    amend_span_index: None,
                    is_regime_fallback: false,
                });
            }
        }
    }

    let mut candidates: Vec<CandidateView> = Vec::with_capacity(unique_hyps.len() + partial_candidates.len());
    for h in unique_hyps {
        let text = h.rendered;
        let confidence = ((h.score - max_score).exp() / sum_exp).clamp(0.0, 1.0);
        let spans = h.spans;
        let py_anns: Vec<&str> = spans
            .iter()
            .filter(|sp| sp.kind == SpanKind::PinyinLookup)
            .filter_map(|sp| sp.annotation.as_deref().filter(|s| !s.is_empty()))
            .collect();
        let custom_ann = spans
            .iter()
            .find(|sp| sp.kind == SpanKind::CustomPhrase)
            .and_then(|sp| sp.annotation.as_deref().filter(|s| !s.is_empty()));
        let comment = if !py_anns.is_empty() {
            Some(format!("🔍 {}", py_anns.join(" | ")))
        } else {
            custom_ann.map(str::to_string)
        };
        candidates.push(CandidateView {
            text, score: h.score, confidence, comment, spans, consumed_keys: total_keys,
            diff_ranges: Vec::new(), amend_span_index: None, is_regime_fallback: h.is_regime_fallback,
        });
    }
    candidates.extend(partial_candidates);
    if extras.amend_constraints.is_empty() {
        if let Some(fp_table) = extras.fast_phrases {
            apply_fast_phrases(
                segments, total_keys, active_scheme, config, fp_table,
                &mut candidates, &mut preedit_segments,
            );
        }
    }
    // P1-3 (b) Post-FastPhrase, Pre-OpenCC Hide interception & two-stage Pin-at-N placement:
    // overrides built-in FastPhrase, runs on canonical Simplified before S->T conversion, and
    // synthesizes valid `SpanDebug` candidates for Pins pruned by beam/slot-cap.
    if store.has_candidate_overrides() {
        apply_candidate_overrides(
            full_dual_code,
            total_keys,
            active_scheme,
            config,
            dict,
            lm,
            store,
            extras.amend_constraints.is_empty(),
            scan.trailing_empty_verbatim,
            scan.trailing_empty_pinyin,
            &mut candidates,
            &mut preedit_segments,
        );
    }
    let mut candidates = if config.enable_post_filters && config.traditional_output {
        crate::filter::apply_post_filters(candidates, config)
    } else {
        candidates
    };
    populate_candidate_diff_ranges(&mut candidates, total_keys);
    if !extras.fast_preedit {
        telemetry.candidate_final_audit = candidates
            .iter()
            .map(|c| (c.text.clone(), c.consumed_keys, c.score))
            .collect();
    }

    let output = DecodeOutput {
        candidates, preedit_segments, active_key_count: total_keys, trailing_cap_active,
        surviving_amend_constraints: extras.amend_constraints.len(),
        telemetry,
    };

    if let Some(c) = cache {
        if let Some(pc) = prob_cache_opt {
            c.prob_cache = Some(pc);
            c.prob_cache_revision = Some(engine_revision);
        }
        c.beam_scratch = beam_scratch;
        c.used_two_code_pass = used_two_code_pass;
        if let Some(ns) = neural_scratch_opt { c.neural_scratch = Some(ns); }
        c.last_prefix_reused_keys = effective_reused_keys;
        let store_rev_still_fresh =
            effective_store_scoring_revision(store, config.enable_user_learning) == store_revision;
        if store_rev_still_fresh {
            c.prefix_state = dp_snapshot.map(|(arena, dp_ranges)| PrefixBeamState {
                segments: cur_cached_segs, total_keys, config_fp, history_tail_fp,
                extras_fp, entities_fp, amend_fp, store_revision, pack_revision, engine_revision, edges_by_start, arena, dp_ranges,
            });
        } else {
            c.prefix_state = None;
            c.two_code_prefix_state = None;
        }
        if !store_rev_still_fresh || extras.fast_preedit || extras.cancel_token.is_some_and(|t| t.is_cancelled()) {
            c.last_full_key = None;
            c.last_output = None;
        } else {
            c.last_full_key = Some(full_key);
            if paged_return {
                let page_res = slice_cached_page(&output, config.page_size, page_index);
                c.last_output = Some(output);
                return page_res;
            }
            c.last_output = Some(output.clone());
        }
    }

    if paged_return {
        slice_owned_page(output, config.page_size, page_index)
    } else {
        (0, 1, output)
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_fast_phrases(
    segments: &[LatticeSegment],
    total_keys: usize,
    scheme: InputScheme,
    config: &DecodeConfig,
    fast_phrases: &FastPhraseTable,
    candidates: &mut Vec<CandidateView>,
    preedit_segments: &mut Vec<PreeditSegment>,
) {
    if !config.enable_fast_phrases
        || fast_phrases.is_empty()
        || fast_phrases.scheme() != scheme
        || segments.len() != 1
    {
        return;
    }
    let LatticeSegment::Dual { keys } = &segments[0] else {
        return;
    };
    let klen = keys.len();
    let valid_klen = match klen {
        1 | 3 | 4 => true,
        2 => scheme == InputScheme::MohuZrm && fast_phrases.allows_two_key(),
        _ => false,
    };
    if klen != total_keys || !valid_klen || !keys.bytes().all(|b| b.is_ascii_lowercase()) {
        return;
    }
    let Some(entries) = fast_phrases.lookup(keys) else {
        return;
    };
    if entries.is_empty() {
        return;
    }
    // Only yield to a user CustomPhrase that covers the entire input key sequence
    // (a 2-key prefix CustomPhrase like `ws` must not suppress an exact 3/4-key fast phrase like `wsm`).
    if candidates.first().is_some_and(|c| {
        c.spans.len() == 1 && c.spans[0].kind == SpanKind::CustomPhrase && c.consumed_keys == total_keys
    }) {
        return;
    }

    let base_score = candidates.first().map_or(0.0, |c| c.score);
    let second_score = candidates.get(1).map(|c| c.score);
    let comment_str = if scheme == InputScheme::MohuZrm {
        Some("⚡️".to_string())
    } else {
        (klen >= 3).then(|| "快词".to_string())
    };
    let mk_cand = |text: &str, rank: usize, score: f64| CandidateView {
        text: text.to_string(),
        score,
        confidence: 0.0,
        comment: comment_str.clone(),
        spans: vec![SpanDebug {
            raw_code: keys.clone(),
            surface: text.to_string(),
            kind: SpanKind::FastPhrase,
            dict_rank: rank,
            lm_score: score,
            tier_delta: 0.0,
            rank_penalty: 0.0,
            cs_delta: 0.0,
            user_delta: 0.0,
            annotation: comment_str.clone(),
            total_span_score: score,
        }],
        consumed_keys: total_keys,
        diff_ranges: Vec::new(),
        amend_span_index: None,
        is_regime_fallback: false,
    };

    let pin1_entries: Vec<&str> = entries.iter().filter(|e| e.pin_slot == 1).map(|e| e.text.as_str()).collect();
    let pin2_entries: Vec<&str> = entries.iter().filter(|e| e.pin_slot >= 2).map(|e| e.text.as_str()).collect();
    let replaced_top1 = !pin1_entries.is_empty();

    let prev = std::mem::take(candidates);
    let mut merged = Vec::with_capacity(prev.len() + entries.len());
    let mut seen: HashSet<String> = HashSet::with_capacity(prev.len() + entries.len());
    let mut push_unique = |cand: CandidateView| {
        if seen.insert(cand.text.clone()) {
            merged.push(cand);
        }
    };

    if klen == 1 {
        let mut primary = Vec::new();
        let mut tails = Vec::new();
        for c in prev {
            let is_tail = c.spans.len() == 1 && c.spans[0].kind == SpanKind::IncompleteTail;
            if is_tail {
                tails.push(c);
            } else {
                primary.push(c);
            }
        }
        if replaced_top1 {
            // Place pin1 strictly above pin2 and pin2 strictly above `base_score`, regardless of overlay size.
            let n1 = pin1_entries.len().max(1);
            let n2 = pin2_entries.len().max(1);
            let mut slot = 0usize;
            for (idx, &text) in pin1_entries.iter().enumerate() {
                let frac = (idx as f64) / (n1 as f64);
                let score = base_score + 3.0 - 1.2 * frac;
                slot += 1;
                push_unique(mk_cand(text, slot, score));
            }
            for (idx, &text) in pin2_entries.iter().enumerate() {
                let frac = (idx + 1) as f64 / (n2 + 1) as f64;
                let score = base_score + 1.0 * (1.0 - frac);
                slot += 1;
                push_unique(mk_cand(text, slot, score));
            }
            for c in primary { push_unique(c); }
            for c in tails { push_unique(c); }
        } else {
            // Keep #1 Single1 at `base_score`, place pin2 strictly between `base_score` and tail score.
            let floor = tails.first().map_or(base_score - 6.0, |t| t.score);
            let gap = (base_score - floor).max(0.5);
            let n2 = pin2_entries.len().max(1);
            for c in primary { push_unique(c); }
            for (idx, &text) in pin2_entries.iter().enumerate() {
                let frac = (idx + 1) as f64 / (n2 + 2) as f64;
                let score = base_score - gap * 0.55 * frac;
                push_unique(mk_cand(text, idx + 2, score));
            }
            for c in tails { push_unique(c); }
        }
    } else {
        let mut prev_iter = prev.into_iter();
        let first_prev = prev_iter.next();
        if replaced_top1 {
            for (idx, &text) in pin1_entries.iter().enumerate() {
                let score = base_score + 3.0 - 0.15 * (idx as f64);
                push_unique(mk_cand(text, idx + 1, score));
            }
            if let Some(first) = first_prev {
                push_unique(first);
            }
            if !pin2_entries.is_empty() {
                let gap = second_score.map_or(2.0, |s2| (base_score - s2).max(0.0));
                let n2 = pin2_entries.len();
                for (idx, &text) in pin2_entries.iter().enumerate() {
                    let frac = (idx + 1) as f64 / (n2 + 1) as f64;
                    let score = base_score - gap * frac;
                    push_unique(mk_cand(text, idx + 2, score));
                }
            }
            for c in prev_iter { push_unique(c); }
            *preedit_segments = vec![PreeditSegment {
                display: keys.clone(),
                raw: keys.clone(),
                style: "active_zh".into(),
                badge: None,
                suspect_level: 0,
                focus_kind: PreeditFocusKind::None,
                span_index: None,
            }];
        } else {
            if let Some(first) = first_prev {
                push_unique(first);
            }
            if !pin2_entries.is_empty() {
                let gap = second_score.map_or(2.0, |s2| (base_score - s2).max(0.0));
                let n2 = pin2_entries.len();
                for (idx, &text) in pin2_entries.iter().enumerate() {
                    let frac = (idx + 1) as f64 / (n2 + 1) as f64;
                    let score = base_score - gap * frac;
                    push_unique(mk_cand(text, idx + 2, score));
                }
            }
            for c in prev_iter { push_unique(c); }
        }
    }

    // Recompute normalized softmax confidences across `merged` so confidences sum to 1.0
    // with no duplicate 100% entries after FastPhrase injection.
    if !merged.is_empty() {
        let max_s = merged.iter().map(|c| c.score).fold(f64::NEG_INFINITY, f64::max);
        let sum_e: f64 = merged.iter().map(|c| (c.score - max_s).exp()).sum::<f64>().max(1e-12);
        for c in &mut merged {
            c.confidence = ((c.score - max_s).exp() / sum_e).clamp(0.0, 1.0);
        }
    }
    *candidates = merged;
}

fn is_spans_hidden_canon(
    store: &UserStore,
    scheme: InputScheme,
    full_code: Option<&str>,
    rendered: &str,
    spans: &[SpanDebug],
    pangu_spacing: bool,
) -> bool {
    if !store.has_candidate_overrides() {
        return false;
    }
    let canon_full = crate::filter::traditional_to_simplified_cow(rendered);
    let canon_spans: Vec<(&str, std::borrow::Cow<'_, str>)> = spans
        .iter()
        .map(|sp| (sp.raw_code.as_str(), crate::filter::traditional_to_simplified_cow(&sp.surface)))
        .collect();
    let span_refs: Vec<(&str, &str)> = canon_spans
        .iter()
        .map(|(rc, sf)| (*rc, sf.as_ref()))
        .collect();
    store.is_utterance_hidden(scheme, full_code, canon_full.as_ref(), &span_refs, pangu_spacing)
}

fn is_hyp_hidden(
    store: &UserStore,
    scheme: InputScheme,
    full_code: Option<&str>,
    pangu_spacing: bool,
    hyp: &BeamHyp,
) -> bool {
    is_spans_hidden_canon(store, scheme, full_code, &hyp.rendered, &hyp.spans, pangu_spacing)
}

pub(crate) fn is_candidate_view_hidden_for_store(
    store: &UserStore,
    scheme: InputScheme,
    full_code: Option<&str>,
    total_keys: usize,
    pangu_spacing: bool,
    cand: &CandidateView,
) -> bool {
    if !store.has_candidate_overrides() {
        return false;
    }
    let cand_code_owned: Option<String> = if cand.consumed_keys == total_keys {
        full_code.map(str::to_string)
    } else if !cand.spans.is_empty() {
        Some(cand.spans.iter().map(|sp| sp.raw_code.as_str()).collect())
    } else {
        None
    };
    is_spans_hidden_canon(store, scheme, cand_code_owned.as_deref(), &cand.text, &cand.spans, pangu_spacing)
}

#[inline]
fn is_edge_hidden_pre_dp(
    env: &DecodeEnv<'_>,
    slice: &str,
    surface: &str,
    g_start: usize,
    g_end: usize,
    total_keys: usize,
) -> bool {
    if !env.store.has_candidate_overrides() {
        return false;
    }
    let canon = crate::filter::traditional_to_simplified_cow(surface);
    if g_start == 0
        && g_end == total_keys
        && env.store.is_candidate_pinned(env.scheme, slice, canon.as_ref())
    {
        return false;
    }
    if env.store.is_candidate_hidden(env.scheme, slice, canon.as_ref()) {
        return true;
    }
    env.is_mohu_zrm()
        && canon.chars().count() >= 2
        && env.store.contains_global_mohu_hide(canon.as_ref())
}

fn rebuild_preedit_segments_from_top1(
    spans: &[SpanDebug],
    trailing_empty_verbatim: bool,
    trailing_empty_pinyin: bool,
) -> Vec<PreeditSegment> {
    let mut segs = Vec::with_capacity(spans.len() + 2);
    for (span_idx, sp) in spans.iter().enumerate() {
        let style = match sp.kind {
            SpanKind::EngVerbatim => "en_verbatim",
            SpanKind::EngCap => "en_cap",
            SpanKind::EngAuto => "en_auto",
            SpanKind::PinyinLookup => "py_lookup",
            SpanKind::QuickSymbol => "quick_sym",
            SpanKind::IncompleteTail => "tail_raw",
            _ => "active_zh",
        };
        let badge = if sp.kind == SpanKind::PinyinLookup {
            Some("拼".into())
        } else if sp.kind == SpanKind::EngVerbatim {
            Some("EN".into())
        } else if sp.kind == SpanKind::QuickSymbol {
            Some("符".into())
        } else {
            None
        };
        let display = if sp.kind == SpanKind::PinyinLookup {
            format!("`{}", sp.raw_code)
        } else {
            sp.raw_code.clone()
        };
        segs.push(PreeditSegment {
            display,
            raw: sp.raw_code.clone(),
            style: style.into(),
            badge,
            suspect_level: 0,
            focus_kind: PreeditFocusKind::None,
            span_index: Some(span_idx),
        });
    }
    push_trailing_mode_badges(&mut segs, trailing_empty_verbatim, trailing_empty_pinyin);
    segs
}

#[allow(clippy::too_many_arguments)]
fn synthesize_pinned_candidate(
    keys: &str,
    surface: &str,
    total_keys: usize,
    scheme: InputScheme,
    dict: &TigerDict,
    lm: &ZhLm,
    config: &DecodeConfig,
    base_score: f64,
) -> CandidateView {
    let chars: Vec<char> = surface.chars().collect();
    let all_cjk = !chars.is_empty() && chars.iter().all(|&c| is_cjk_char(c));
    let has_fivegram = lm.has_fivegram();
    let spans: Vec<SpanDebug> = if all_cjk && chars.len() == 1 && (1..=4).contains(&keys.len()) {
        let ch = chars[0];
        let (kind, dict_rank) = dict
            .active_entries(keys, keys.len() == 1)
            .find(|(_, e)| e.ch == ch)
            .map_or_else(
                || {
                    let k = match keys.len() {
                        1 => SpanKind::Single1,
                        2 => SpanKind::Primary2,
                        3 => SpanKind::Primary3,
                        _ => SpanKind::Primary4,
                    };
                    (k, 1usize)
                },
                |(r, e)| (e.kind, r),
            );
        let lm_s = lm.unigram_ln_prob(ch, dict);
        vec![SpanDebug {
            raw_code: keys.to_string(),
            surface: surface.to_string(),
            kind,
            dict_rank,
            lm_score: lm_s,
            tier_delta: 0.0,
            rank_penalty: 0.0,
            cs_delta: 0.0,
            user_delta: 0.0,
            annotation: Some("📌".into()),
            total_span_score: lm_s,
        }]
    } else if all_cjk && (2..=6).contains(&chars.len()) && keys.len() >= chars.len() * 2 {
        let prefer_2code = keys.len() == chars.len() * 2;
        let aligned = align_personal_entity_steps(
            keys, &chars, dict, total_keys, prefer_2code, has_fivegram, lm, config, true,
        )
        .or_else(|| {
            align_personal_entity_steps(
                keys, &chars, dict, total_keys, !prefer_2code, has_fivegram, lm, config, true,
            )
        });
        if let Some(steps) = aligned {
            steps[..chars.len()]
                .iter()
                .map(|st| {
                    let sub_code = &keys[st.code_start as usize..st.code_end as usize];
                    let lm_s = lm.unigram_ln_prob(st.ch, dict);
                    SpanDebug {
                        raw_code: sub_code.to_string(),
                        surface: st.ch.to_string(),
                        kind: st.kind,
                        dict_rank: st.dict_rank as usize,
                        lm_score: lm_s,
                        tier_delta: st.tier_delta,
                        rank_penalty: st.rank_penalty,
                        cs_delta: 0.0,
                        user_delta: 0.0,
                        annotation: None,
                        total_span_score: lm_s + st.tier_delta + st.rank_penalty,
                    }
                })
                .collect()
        } else {
            let plen = chars.len();
            let (base_len, rem) = (keys.len() / plen, keys.len() % plen);
            let mut cursor = 0usize;
            chars
                .iter()
                .enumerate()
                .map(|(i, &ch)| {
                    let clen = (base_len + usize::from(i < rem)).max(1).min(keys.len().saturating_sub(cursor));
                    let sub_code = &keys[cursor..cursor + clen];
                    cursor += clen;
                    let kind = match clen {
                        1 => SpanKind::Single1,
                        2 => SpanKind::Primary2,
                        3 => SpanKind::Primary3,
                        _ => SpanKind::Primary4,
                    };
                    let lm_s = lm.unigram_ln_prob(ch, dict);
                    SpanDebug {
                        raw_code: sub_code.to_string(),
                        surface: ch.to_string(),
                        kind,
                        dict_rank: 1,
                        lm_score: lm_s,
                        tier_delta: 0.0,
                        rank_penalty: 0.0,
                        cs_delta: 0.0,
                        user_delta: 0.0,
                        annotation: None,
                        total_span_score: lm_s,
                    }
                })
                .collect()
        }
    } else {
        let kind = if surface.is_ascii() && surface.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
            SpanKind::EngAuto
        } else {
            SpanKind::CustomPhrase
        };
        let _ = scheme;
        vec![SpanDebug {
            raw_code: keys.to_string(),
            surface: surface.to_string(),
            kind,
            dict_rank: 1,
            lm_score: base_score,
            tier_delta: 0.0,
            rank_penalty: 0.0,
            cs_delta: 0.0,
            user_delta: 0.0,
            annotation: Some("📌".into()),
            total_span_score: base_score,
        }]
    };

    CandidateView {
        text: surface.to_string(),
        score: base_score,
        confidence: 0.0,
        comment: Some("📌".into()),
        spans,
        consumed_keys: total_keys,
        diff_ranges: Vec::new(),
        amend_span_index: None,
        is_regime_fallback: false,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_candidate_overrides(
    full_dual_code: Option<&str>,
    total_keys: usize,
    scheme: InputScheme,
    config: &DecodeConfig,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    allow_pins: bool,
    trailing_empty_verbatim: bool,
    trailing_empty_pinyin: bool,
    candidates: &mut Vec<CandidateView>,
    preedit_segments: &mut Vec<PreeditSegment>,
) {
    let prev_top0_text = candidates.first().map(|c| c.text.clone());

    // Step (b1): Post-FastPhrase Hide filter (overrides built-in FastPhrase, Traditional variants,
    // contiguous multi-span windows, and global MohuZrm sub-phrase matches).
    candidates.retain(|c| {
        !is_candidate_view_hidden_for_store(store, scheme, full_dual_code, total_keys, config.pangu_spacing, c)
    });

    // Step (b2): Two-stage Pin-at-N placement (Pin > FastPhrase > Learned > Static).
    if allow_pins {
        if let Some(keys) = full_dual_code {
            let pins = store.active_pins_for_code(scheme, keys);
            if !pins.is_empty() {
                let mut full_cands: Vec<CandidateView> = Vec::with_capacity(candidates.len());
                let mut partial_cands: Vec<CandidateView> = Vec::new();
                for c in std::mem::take(candidates) {
                    if c.consumed_keys == total_keys {
                        full_cands.push(c);
                    } else {
                        partial_cands.push(c);
                    }
                }
                let base_score = full_cands.first().map_or(0.0, |c| c.score);
                let will_convert_trad = config.enable_post_filters && config.traditional_output;
                let display_surface = |text: &str| -> String {
                    if will_convert_trad {
                        crate::filter::simplified_to_traditional(text)
                    } else {
                        text.to_string()
                    }
                };

                // Stage 1: Extract canonical/display-equivalent matches (so Traditional FastPhrases
                // move into the requested Pin slot rather than surviving at slot 1 and deleting the
                // Pin after OpenCC S->T dedup) or synthesize valid SpanDebug candidates.
                let mut extracted: Vec<(u8, CandidateView)> = Vec::with_capacity(pins.len());
                let mut seen_pin_disp: HashSet<String> = HashSet::with_capacity(pins.len());
                for (pin_slot, surface) in pins {
                    let pin_disp = display_surface(&surface);
                    if !seen_pin_disp.insert(pin_disp.clone()) {
                        continue;
                    }
                    let mut matched: Option<CandidateView> = None;
                    let mut idx = 0usize;
                    while idx < full_cands.len() {
                        let is_exact = full_cands[idx].text == surface;
                        let is_equiv = is_exact
                            || crate::filter::traditional_to_simplified_cow(&full_cands[idx].text).as_ref()
                                == surface.as_str()
                            || (will_convert_trad && display_surface(&full_cands[idx].text) == pin_disp);
                        if is_equiv {
                            let removed = full_cands.remove(idx);
                            if matched.is_none() || (is_exact && matched.as_ref().is_some_and(|m| m.text != surface)) {
                                matched = Some(removed);
                            }
                        } else {
                            idx += 1;
                        }
                    }
                    let mut cand = match matched {
                        Some(mut c) => {
                            if c.comment.is_none() {
                                c.comment = Some("📌".into());
                            }
                            c
                        }
                        None => synthesize_pinned_candidate(
                            keys, &surface, total_keys, scheme, dict, lm, config, base_score,
                        ),
                    };
                    if cand.spans.is_empty() {
                        cand.spans.push(SpanDebug {
                            raw_code: keys.to_string(),
                            surface: surface.clone(),
                            kind: SpanKind::CustomPhrase,
                            dict_rank: 1,
                            lm_score: base_score,
                            tier_delta: 0.0,
                            rank_penalty: 0.0,
                            cs_delta: 0.0,
                            user_delta: 0.0,
                            annotation: Some("📌".into()),
                            total_span_score: base_score,
                        });
                    }
                    extracted.push((pin_slot, cand));
                }

                // Deduplicate remaining unpinned full candidates by eventual display surface BEFORE
                // computing `final_len` and reserving Pin slots so OpenCC S->T dedup can never
                // collapse two unpinned variants ahead of a Pin and shift its requested slot.
                let mut seen_unpinned_disp: HashSet<String> = HashSet::with_capacity(full_cands.len());
                full_cands.retain(|c| seen_unpinned_disp.insert(display_surface(&c.text)));

                // Stage 2: Reserve every distinct requested slot for its winning Pin first, then
                // distribute colliding Pins among remaining vacancies so an older collision on
                // slot N never displaces an independently requested Pin at slot N+1.
                let final_len = full_cands.len() + extracted.len();
                let mut placed: Vec<Option<CandidateView>> = vec![None; final_len];
                let mut is_pinned_slot: Vec<bool> = vec![false; final_len];
                let mut displaced: Vec<(usize, CandidateView)> = Vec::new();
                for (pin_slot, cand) in extracted {
                    let desired = (pin_slot.saturating_sub(1) as usize).min(final_len - 1);
                    if placed[desired].is_none() {
                        placed[desired] = Some(cand);
                        is_pinned_slot[desired] = true;
                    } else {
                        displaced.push((desired, cand));
                    }
                }
                for (desired, cand) in displaced {
                    let target = if let Some(fwd) = ((desired + 1)..final_len).find(|&j| placed[j].is_none()) {
                        fwd
                    } else {
                        (0..desired)
                            .rev()
                            .find(|&j| placed[j].is_none())
                            .unwrap_or(desired)
                    };
                    placed[target] = Some(cand);
                    is_pinned_slot[target] = true;
                }
                let mut rem_iter = full_cands.into_iter();
                for slot in &mut placed {
                    if slot.is_none() {
                        *slot = rem_iter.next();
                    }
                }
                let mut merged_full: Vec<CandidateView> = placed.into_iter().flatten().collect();

                if !merged_full.is_empty() {
                    for i in (0..merged_full.len()).rev() {
                        if is_pinned_slot[i] {
                            let below = merged_full.get(i + 1).map(|c| c.score);
                            let above = i.checked_sub(1).and_then(|p| merged_full.get(p)).map(|c| c.score);
                            match (above, below) {
                                (None, Some(lo)) => {
                                    merged_full[i].score = merged_full[i].score.max(lo + 0.5);
                                }
                                (Some(hi), Some(lo)) => {
                                    if hi > lo {
                                        merged_full[i].score = 0.5 * (hi + lo);
                                    } else {
                                        merged_full[i].score = lo;
                                    }
                                }
                                (Some(hi), None) => {
                                    merged_full[i].score = merged_full[i].score.min(hi - 0.01);
                                }
                                (None, None) => {}
                            }
                        }
                    }
                    let max_s = merged_full.iter().map(|c| c.score).fold(f64::NEG_INFINITY, f64::max);
                    let sum_e: f64 = merged_full.iter().map(|c| (c.score - max_s).exp()).sum::<f64>().max(1e-12);
                    for c in &mut merged_full {
                        c.confidence = ((c.score - max_s).exp() / sum_e).clamp(0.0, 1.0);
                    }
                }
                merged_full.extend(partial_cands);
                *candidates = merged_full;
            }
        }
    }

    let new_top0_text = candidates.first().map(|c| c.text.as_str());
    if new_top0_text != prev_top0_text.as_deref() {
        if let Some(top0) = candidates.first() {
            if !top0.spans.is_empty() {
                *preedit_segments = rebuild_preedit_segments_from_top1(
                    &top0.spans,
                    trailing_empty_verbatim,
                    trailing_empty_pinyin,
                );
            }
        }
    }
}

fn mohu_short_and_full_codes(dict: &TigerDict, ch: char) -> Option<(String, String)> {
    let info = dict.lookup_char_info(ch, true)?;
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
    if short_code.is_empty() && full_code.is_empty() {
        None
    } else {
        Some((short_code, full_code))
    }
}

fn format_mohu_code_pair(short_code: &str, full_code: &str) -> String {
    if !short_code.is_empty() && !full_code.is_empty() && short_code != full_code {
        format!("{short_code}/{full_code}")
    } else if !full_code.is_empty() {
        full_code.to_string()
    } else {
        short_code.to_string()
    }
}

fn format_mohu_zrm_annotation(text: &str, dict: &TigerDict, companion: &CompanionAssets) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    if chars.len() == 1 {
        let ch = chars[0];
        let Some((short_code, full_code)) = mohu_short_and_full_codes(dict, ch) else {
            return String::new();
        };
        let code_part = format_mohu_code_pair(&short_code, &full_code);
        let root = companion.root_info(ch);
        let py = root
            .as_ref()
            .and_then(|r| r.tone_pinyin.split_whitespace().next())
            .unwrap_or("");
        let split = root.as_ref().map_or("", |r| r.annotated_split.as_str());
        let parts: Vec<&str> = [py, code_part.as_str(), split]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        return parts.join(" · ");
    }

    let mut per_char = Vec::with_capacity(chars.len().min(4) + 1);
    let mut any_found = false;
    for &ch in chars.iter().take(4) {
        if let Some((short_code, full_code)) = mohu_short_and_full_codes(dict, ch) {
            any_found = true;
            let code_part = format_mohu_code_pair(&short_code, &full_code);
            let split = companion
                .root_info(ch)
                .map(|r| r.annotated_split.split(" + ").take(3).collect::<Vec<_>>().join(" + "))
                .unwrap_or_default();
            per_char.push(if split.is_empty() {
                format!("{ch}[{code_part}]")
            } else {
                format!("{ch}[{code_part}: {split}]")
            });
        } else if is_cjk_char(ch) {
            per_char.push(ch.to_string());
        }
    }
    if !any_found {
        return String::new();
    }
    if chars.len() > 4 {
        per_char.push("…".to_string());
    }
    per_char.join("  ")
}

fn decode_standalone_pinyin(
    raw: &str,
    total_keys: usize,
    config: &DecodeConfig,
    dict: &TigerDict,
    companion: &CompanionAssets,
) -> DecodeOutput {
    const STANDALONE_PINYIN_FALLBACK_LIMIT: usize = 64;
    let ceq = (total_keys as f64 / 2.6) * config.char_reward;
    let py_cands = companion.lookup_pinyin_all_exact(raw, STANDALONE_PINYIN_FALLBACK_LIMIT);
    let is_mohu_zrm = dict.scheme() == InputScheme::MohuZrm;

    let raw_candidates: Vec<CandidateView> = if py_cands.is_empty() {
        let score = 2.0 + ceq;
        vec![CandidateView {
            text: raw.into(),
            score,
            confidence: 1.0,
            comment: None,
            spans: vec![SpanDebug {
                raw_code: raw.into(), surface: raw.into(), kind: SpanKind::PinyinLookup,
                dict_rank: 1, lm_score: 2.0, tier_delta: 0.0,
                rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0, annotation: None, total_span_score: score,
            }],
            consumed_keys: total_keys,
            diff_ranges: Vec::new(),
            amend_span_index: None,
            is_regime_fallback: false,
        }]
    } else {
        let sum_exp = (0..py_cands.len()).map(|i| (-0.42 * (i as f64)).exp()).sum::<f64>().max(1e-12);
        py_cands
            .into_iter()
            .enumerate()
            .map(|(idx, pc)| {
                let lm_base = 4.5 - 0.42 * (idx as f64);
                let score = lm_base + ceq;
                let confidence = ((-0.42 * (idx as f64)).exp() / sum_exp).clamp(0.0, 1.0);
                let ann = if is_mohu_zrm {
                    let mh = format_mohu_zrm_annotation(&pc.text, dict, companion);
                    (!mh.is_empty()).then_some(mh)
                } else {
                    (!pc.tiger_hint.is_empty()).then_some(pc.tiger_hint)
                };
                let comment = ann.as_deref().map(|a| format!("🔍 {a}"));
                CandidateView {
                    text: pc.text.clone(),
                    score,
                    confidence,
                    comment,
                    spans: vec![SpanDebug {
                        raw_code: raw.into(), surface: pc.text, kind: SpanKind::PinyinLookup,
                        dict_rank: idx + 1, lm_score: lm_base,
                        tier_delta: 0.0, rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0,
                        annotation: ann, total_span_score: score,
                    }],
                    consumed_keys: total_keys,
                    diff_ranges: Vec::new(),
                    amend_span_index: None,
                    is_regime_fallback: false,
                }
            })
            .collect()
    };

    let candidates = crate::filter::apply_post_filters(raw_candidates, config);
    let candidate_final_audit = candidates
        .iter()
        .map(|c| (c.text.clone(), c.consumed_keys, c.score))
        .collect();
    let display = format!("`{raw}");
    DecodeOutput {
        candidates,
        preedit_segments: vec![PreeditSegment {
            display, raw: raw.into(), style: "py_lookup".into(), badge: Some("拼".into()),
            suspect_level: 0, focus_kind: PreeditFocusKind::None, span_index: None,
        }],
        active_key_count: total_keys,
        trailing_cap_active: false,
        surviving_amend_constraints: 0,
        telemetry: DecodeStepTelemetry { candidate_final_audit, ..DecodeStepTelemetry::default() },
    }
}

fn decode_symbol_trigger(trigger: &str, config: &DecodeConfig, companion: &CompanionAssets, store: &UserStore) -> DecodeOutput {
    let active_key_count = trigger.chars().count();
    let syms = companion.lookup_symbols(trigger, &store.list_custom_phrases(), 9);
    let preedit_segments = vec![PreeditSegment {
        display: trigger.into(), raw: trigger.into(), style: "quick_sym".into(), badge: Some("符".into()),
        suspect_level: 0, focus_kind: PreeditFocusKind::None, span_index: None,
    }];

    let candidates = if syms.is_empty() {
        vec![CandidateView {
            text: trigger.into(),
            score: 0.0,
            confidence: 1.0,
            comment: None,
            spans: vec![SpanDebug {
                raw_code: trigger.into(), surface: trigger.into(), kind: SpanKind::QuickSymbol,
                dict_rank: 1, lm_score: 0.0, tier_delta: 0.0,
                rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0, annotation: None, total_span_score: 0.0,
            }],
            consumed_keys: active_key_count,
            diff_ranges: Vec::new(),
            amend_span_index: None,
            is_regime_fallback: false,
        }]
    } else {
        let sum_exp = (0..syms.len()).map(|i| (-(i as f64) * 0.6).exp()).sum::<f64>().max(1e-12);
        syms.into_iter()
            .enumerate()
            .map(|(idx, sym)| {
                let score = -(idx as f64) * 0.6;
                let confidence = (score.exp() / sum_exp).clamp(0.0, 1.0);
                let kind = if sym.is_custom { SpanKind::CustomPhrase } else { SpanKind::QuickSymbol };
                let label = if sym.label.is_empty() {
                    if sym.is_custom { "自定义短语".into() } else { sym.trigger.clone() }
                } else {
                    sym.label
                };
                CandidateView {
                    text: sym.surface.clone(),
                    score,
                    confidence,
                    comment: Some(label.clone()),
                    spans: vec![SpanDebug {
                        raw_code: sym.trigger, surface: sym.surface, kind, dict_rank: idx + 1,
                        lm_score: score, tier_delta: 0.0,
                        rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0, annotation: Some(label),
                        total_span_score: score,
                    }],
                    consumed_keys: active_key_count,
                    diff_ranges: Vec::new(),
                    amend_span_index: None,
                    is_regime_fallback: false,
                }
            })
            .collect()
    };

    let candidates = crate::filter::apply_post_filters(candidates, config);
    let candidate_final_audit = candidates
        .iter()
        .map(|c| (c.text.clone(), c.consumed_keys, c.score))
        .collect();
    DecodeOutput {
        candidates,
        preedit_segments,
        active_key_count,
        trailing_cap_active: false,
        surviving_amend_constraints: 0,
        telemetry: DecodeStepTelemetry { candidate_final_audit, ..DecodeStepTelemetry::default() },
    }
}

#[inline]
fn overlaps_any_constraint(start: usize, end: usize, constraints: &[SpanAuxConstraint]) -> bool {
    constraints.iter().any(|c| start < c.raw_end && end > c.raw_start)
}

#[inline]
fn exact_constraint_at(start: usize, end: usize, constraints: &[SpanAuxConstraint]) -> Option<&SpanAuxConstraint> {
    constraints.iter().find(|c| c.raw_start == start && c.raw_end == end)
}

#[allow(clippy::too_many_arguments)]
fn populate_lattice_edges(
    env: &DecodeEnv<'_>,
    segments: &[LatticeSegment],
    total_keys: usize,
    reused_edge_keys: usize,
    allow_single1: bool,
    slot_caps: (usize, usize, usize),
    dict_entries_buf: &mut Vec<DictEntry>,
    compound2_buf: &mut Vec<Compound2Entry>,
    edges_by_start: &mut [Vec<CandidateEdge>],
    tail_edges_by_start: &mut [Vec<CandidateEdge>],
) {
    let constraints = env.extras.amend_constraints;
    let mut cursor = 0usize;
    for seg in segments {
        let len = seg.key_len();
        if len == 0 {
            continue;
        }
        match seg {
            LatticeSegment::Verbatim { raw, .. } => {
                if cursor + len > reused_edge_keys && !overlaps_any_constraint(cursor, cursor + len, constraints) {
                    let ceq = (len as f64 / 2.6) * env.config.char_reward;
                    edges_by_start[cursor].push(CandidateEdge::new(
                        cursor, cursor + len, raw.clone(), raw.clone(), SpanKind::EngVerbatim, 1,
                        8.0 + ceq, None, EdgePayload::En { lm_base: 2.5, cs_base: 0.0, char_reward_equiv: ceq },
                    ));
                }
            }
            LatticeSegment::Ident { raw } => {
                if cursor + len > reused_edge_keys && !overlaps_any_constraint(cursor, cursor + len, constraints) {
                    let ceq = (len as f64 / 2.6) * env.config.char_reward;
                    let surface = env.lookup_en(raw).map_or_else(|| raw.clone(), |e| e.surface.clone());
                    edges_by_start[cursor].push(CandidateEdge::new(
                        cursor, cursor + len, raw.clone(), surface, SpanKind::EngVerbatim, 1,
                        6.0 + ceq, None, EdgePayload::En { lm_base: 2.0, cs_base: 0.0, char_reward_equiv: ceq },
                    ));
                }
            }
            LatticeSegment::Cap { raw, explicit_close } => {
                let chars: Vec<char> = raw.chars().collect();
                let hard_len = chars.iter().rposition(|c| !c.is_ascii_lowercase()).map_or(1, |i| i + 1);
                if cursor + len <= reused_edge_keys {
                    if !*explicit_close && cursor + len == total_keys && hard_len < len {
                        let tail_str: String = chars[hard_len..len].iter().collect();
                        populate_dual_tail_edges(&tail_str, cursor + hard_len, total_keys, env.dict, constraints, tail_edges_by_start);
                    }
                } else if *explicit_close {
                    if !overlaps_any_constraint(cursor, cursor + len, constraints) {
                        let lower = raw.to_ascii_lowercase();
                        let surface = resolve_cap_surface(raw, env.lookup_en(&lower));
                        let ceq = (len as f64 / 2.6) * env.config.char_reward;
                        edges_by_start[cursor].push(CandidateEdge::new(
                            cursor, cursor + len, raw.clone(), surface, SpanKind::EngCap, 1,
                            7.0 + ceq, None, EdgePayload::En { lm_base: 2.4, cs_base: 0.0, char_reward_equiv: ceq },
                        ));
                    }
                } else {
                    let mut matched_lex_at: Option<usize> = None;
                    for cap_len in hard_len..=len {
                        let cap_str: String = chars[..cap_len].iter().collect();
                        let lower_full = cap_str.to_ascii_lowercase();
                        let lex_full = env.lookup_en(&lower_full);
                        let last_upper = chars[..cap_len].iter().rposition(|c| c.is_ascii_uppercase()).unwrap_or(0);
                        let sub_lower: String = chars[last_upper..cap_len].iter().map(|c| c.to_ascii_lowercase()).collect();
                        let lex_sub = (sub_lower.len() >= 2).then(|| env.lookup_en(&sub_lower)).flatten();
                        if lex_full.is_some() || lex_sub.is_some() {
                            matched_lex_at = Some(cap_len);
                        }
                        if overlaps_any_constraint(cursor, cursor + cap_len, constraints) {
                            continue;
                        }
                        let surface = if last_upper == 0 { resolve_cap_surface(&cap_str, lex_full) } else { cap_str.clone() };
                        let tail_ext = cap_len - hard_len;
                        let has_prior_lower = chars[..hard_len.saturating_sub(1)].iter().any(|c| c.is_ascii_lowercase());
                        let is_at_seg_end = cap_len == len && cursor + len == total_keys;

                        let (lm_base, reward_len) = if lex_full.is_some() || lex_sub.is_some() {
                            (2.2, cap_len)
                        } else if tail_ext == 0 {
                            let base = if !has_prior_lower {
                                if cap_len >= 2 || is_at_seg_end { 1.8 } else { -3.5 }
                            } else if is_at_seg_end {
                                1.2
                            } else {
                                -4.0
                            };
                            (base, cap_len)
                        } else {
                            let is_prefix = env.has_en_prefix(&lower_full)
                                || (sub_lower.len() >= 2 && env.has_en_prefix(&sub_lower));
                            if is_at_seg_end && is_prefix {
                                (1.6, cap_len)
                            } else if is_at_seg_end && has_prior_lower && matched_lex_at.is_none() && tail_ext <= 4 {
                                (-1.5, cap_len)
                            } else {
                                let overshoot = matched_lex_at.map_or(tail_ext, |m| cap_len.saturating_sub(m)).max(1);
                                let pen_per_key = if env.has_fg() { 5.5 } else { 4.2 };
                                (-pen_per_key * (overshoot as f64), cap_len.saturating_sub(overshoot))
                            }
                        };
                        let ceq = (reward_len as f64 / 2.6) * env.config.char_reward;
                        edges_by_start[cursor].push(CandidateEdge::new(
                            cursor, cursor + cap_len, cap_str, surface, SpanKind::EngCap, 1,
                            lm_base + ceq, None, EdgePayload::En { lm_base, cs_base: 0.0, char_reward_equiv: ceq },
                        ));
                    }
                    if hard_len < len {
                        let tail_str: String = chars[hard_len..len].iter().collect();
                        populate_dual_edges(
                            env, &tail_str, cursor + hard_len, total_keys, 1, false,
                            slot_caps, dict_entries_buf, compound2_buf, edges_by_start, tail_edges_by_start,
                        );
                    }
                }
            }
            LatticeSegment::Dual { keys } => {
                if cursor + len <= reused_edge_keys {
                    if cursor + len == total_keys {
                        populate_dual_tail_edges(keys, cursor, total_keys, env.dict, constraints, tail_edges_by_start);
                    }
                } else {
                    let min_end = if cursor < reused_edge_keys { (reused_edge_keys - cursor) + 1 } else { 1 };
                    populate_dual_edges(
                        env, keys, cursor, total_keys, min_end, allow_single1,
                        slot_caps, dict_entries_buf, compound2_buf, edges_by_start, tail_edges_by_start,
                    );
                }
            }
            LatticeSegment::Pinyin { raw, .. } => {
                if cursor + len > reused_edge_keys && !overlaps_any_constraint(cursor, cursor + len, constraints) {
                    let ceq = (len as f64 / 2.6) * env.config.char_reward;
                    edges_by_start[cursor].push(CandidateEdge::new(
                        cursor, cursor + len, raw.clone(), raw.clone(), SpanKind::PinyinLookup, 1,
                        2.0 + ceq, None, EdgePayload::Phrase { lm_base: 2.0, char_reward_equiv: ceq },
                    ));
                }
            }
            LatticeSegment::Symbol { trigger } => {
                if cursor + len > reused_edge_keys && !overlaps_any_constraint(cursor, cursor + len, constraints) {
                    let ceq = (len as f64 / 2.6) * env.config.char_reward;
                    edges_by_start[cursor].push(CandidateEdge::new(
                        cursor, cursor + len, trigger.clone(), trigger.clone(), SpanKind::QuickSymbol, 1,
                        3.0 + ceq, None, EdgePayload::Phrase { lm_base: 2.0, char_reward_equiv: ceq },
                    ));
                }
            }
        }
        cursor += len;
    }
}

#[allow(clippy::too_many_arguments)]
fn populate_dual_edges(
    env: &DecodeEnv<'_>, keys: &str, base_offset: usize, total_keys: usize,
    min_end: usize, allow_single1: bool, slot_caps: (usize, usize, usize),
    dict_entries_buf: &mut Vec<DictEntry>, compound2_buf: &mut Vec<Compound2Entry>,
    edges_by_start: &mut [Vec<CandidateEdge>], tail_edges_by_start: &mut [Vec<CandidateEdge>],
) {
    let has_fivegram = env.has_fg();
    let char_rew = env.char_rew();
    let n = keys.len();
    let key_bytes = keys.as_bytes();
    let keys_all_lower = key_bytes.iter().all(u8::is_ascii_lowercase);
    let no_pack_en = env.pack_overlay.en_exact.is_empty();
    let max_other_len = 4usize
        .max(if env.has_custom_phrases { 8 } else { 0 })
        .max(env.pack_overlay.max_phrase_code_len)
        .max(if env.config.enable_user_learning { 24 } else { 0 });

    for start in 0..n {
        let max_end = (start + 24).min(n);
        let end_lo = (start + 1).max(min_end);
        if end_lo > max_end {
            continue;
        }
        let g_start = base_offset + start;
        let tail_all_lower = keys_all_lower || key_bytes[start..max_end].iter().all(u8::is_ascii_lowercase);
        let mut en_possible = start + 3 <= max_end
            && (!no_pack_en
                || !tail_all_lower
                || env.lexicon.has_prefix(&keys[start..start + 2]));

        for end in end_lo..=max_end {
            let slen = end - start;
            if slen > max_other_len && !en_possible {
                break;
            }
            let slice = &keys[start..end];
            let g_end = base_offset + end;
            let dst = &mut edges_by_start[g_start];
            let slot_base = dst.len();

            let constraints = env.extras.amend_constraints;
            if !constraints.is_empty() {
                if let Some(constraint) = exact_constraint_at(g_start, g_end, constraints) {
                    let span_kind = match slen {
                        2 => SpanKind::Primary2,
                        3 => SpanKind::Primary3,
                        _ => SpanKind::Primary4,
                    };
                    match &constraint.kind {
                        ConstraintKind::AuxPrefix { aux_keys, allow_rare } => {
                            let full_len = slice.len() + aux_keys.len();
                            if (2..=4).contains(&full_len) && slice.bytes().all(|b| b.is_ascii_lowercase()) {
                                let mut full_prefix = String::with_capacity(full_len);
                                full_prefix.push_str(slice);
                                full_prefix.push_str(aux_keys);
                                env.dict.active_entries_into(&full_prefix, false, dict_entries_buf);
                                let mut emitted_rank = 0usize;
                                for entry in dict_entries_buf.iter() {
                                    if !*allow_rare && !env.dict.is_active_amend_entry(entry) {
                                        continue;
                                    }
                                    emitted_rank += 1;
                                    let surface = MiniStr::from_char(entry.ch);
                                    let intrinsic = char_rew;
                                    dst.push(CandidateEdge::new(
                                        g_start, g_end, slice, surface, span_kind, emitted_rank,
                                        intrinsic, None,
                                        EdgePayload::Zh {
                                            ch: entry.ch,
                                            is_explicit_short: true,
                                            tier_delta: 0.0,
                                            rank_penalty: 0.0,
                                            is_amended: true,
                                            is_rescued: false,
                                        },
                                    ));
                                }
                            }
                        }
                        ConstraintKind::ExactSurface { surface } => {
                            let mut chars = surface.chars();
                            if let (Some(ch), None) = (chars.next(), chars.next()) {
                                dst.push(CandidateEdge::new(
                                    g_start, g_end, slice, MiniStr::from_char(ch), span_kind, 1,
                                    char_rew, None,
                                    EdgePayload::Zh {
                                        ch,
                                        is_explicit_short: true,
                                        tier_delta: 0.0,
                                        rank_penalty: 0.0,
                                        is_amended: true,
                                        is_rescued: false,
                                    },
                                ));
                            } else if !surface.is_empty() {
                                let ceq = (slen as f64 / 2.0) * char_rew;
                                dst.push(CandidateEdge::new(
                                    g_start, g_end, slice, surface.as_str(), span_kind, 1,
                                    ceq, None,
                                    EdgePayload::Phrase { lm_base: 0.0, char_reward_equiv: ceq },
                                ));
                            }
                        }
                    }
                    continue;
                }
                if overlaps_any_constraint(g_start, g_end, constraints) {
                    continue;
                }
            }

            if env.has_custom_phrases && (2..=8).contains(&slen) {
                let phrase_key = scheme_code_key(env.scheme, slice);
                for (p_idx, phrase) in env.store.match_inline_phrases(&phrase_key).into_iter().filter(|p| p.enabled).enumerate() {
                    let surface = CompanionAssets::expand_macros(&phrase.content);
                    if surface.is_empty()
                        || is_edge_hidden_pre_dp(env, slice, &surface, g_start, g_end, total_keys)
                    {
                        continue;
                    }
                    let ann = Some(if phrase.comment.is_empty() { "自定义短语".into() } else { phrase.comment });
                    let ceq = (slen as f64 / 2.0) * char_rew;
                    let lm_base = 6.5 - 0.20 * (p_idx as f64);
                    let intrinsic = 12.0 + ceq - 0.20 * (p_idx as f64)
                        + env.habit_delta(None, slice, &surface)
                        + env.extras.span_bonus(&surface);
                    dst.push(CandidateEdge::new(
                        g_start, g_end, slice, surface, SpanKind::CustomPhrase, p_idx + 1,
                        intrinsic, ann, EdgePayload::Phrase { lm_base, char_reward_equiv: ceq },
                    ));
                }
            }

            let mut tiger_has_unigram = false;
            if (slen == 1 && allow_single1) || (2..=4).contains(&slen) {
                let take_limit = match slen {
                    2 => slot_caps.0,
                    3 => slot_caps.1,
                    _ => slot_caps.2,
                };
                if take_limit > 0 {
                    let scan_limit = if env.config.enable_user_learning { take_limit.saturating_mul(2).max(32) } else { take_limit };
                    let tiger_base = dst.len();
                    let mut any_tiger_habit = false;
                    let track_mohu_meta = env.is_mohu_zrm() && env.has_user_signals;
                    let mut mohu_sort_meta: Vec<(u64, bool, bool)> = Vec::new();
                    let has_overrides = env.store.has_candidate_overrides();
                    // P1-4a Gate 2: collect confirmed personal entity first chars & active positive-habit
                    // single chars for this code bucket (0 ns when learning disabled or store cold).
                    let rescued_chars = if env.config.enable_user_learning && env.store.has_learning_state() {
                        env.store.collect_rescued_single_chars_for_code(
                            env.scheme,
                            slice,
                            env.config.habit_half_life_ticks,
                        )
                    } else {
                        Vec::new()
                    };

                    env.dict.active_entries_into(slice, allow_single1, dict_entries_buf);
                    let bucket_len = dict_entries_buf.len();
                    let limit = bucket_len.min(scan_limit);
                    // Hold Gate-1 (`cruise_only_prefix` rescued) & Gate-2 (`idx >= scan_limit` rescued)
                    // entries in a separate union buffer so rescued entries NEVER consume ordinary
                    // `take_limit` dictionary slots when `any_tiger_habit` triggers sorting.
                    let mut rescued_extra: Vec<(CandidateEdge, u64)> = Vec::new();
                    for (idx, entry) in dict_entries_buf[..limit].iter().enumerate() {
                        let is_rescued = !rescued_chars.is_empty() && rescued_chars.contains(&entry.ch);
                        let is_gate1_only = entry.cruise_only_prefix && (!env.two_code_pass || env.is_mohu_zrm());
                        if is_gate1_only && !is_rescued {
                            continue;
                        }
                        let surface = MiniStr::from_char(entry.ch);
                        if has_overrides
                            && bucket_len > 1
                            && is_edge_hidden_pre_dp(env, slice, surface.as_str(), g_start, g_end, total_keys)
                        {
                            continue;
                        }
                        let dict_rank = idx + 1;
                        let reading_prior = if env.is_mohu_zrm() { env.dict.reading_prior_ln(entry.ch, entry.weight) } else { 0.0 };
                        let (tier_delta, rank_penalty) = compute_zh_char_channel(
                            entry.ch, entry.kind, entry.is_explicit_short, entry.cruise_only_prefix,
                            dict_rank, slen, total_keys, has_fivegram, env.two_code_pass, env.scheme, reading_prior, env.lm, env.config,
                        );
                        let user_total = if env.has_user_signals {
                            let cf_habit = env.habit_delta(None, slice, &surface);
                            let extra_bonus = env.extras.span_bonus(&surface);
                            if !is_gate1_only && (cf_habit.abs() > 1e-9 || extra_bonus.abs() > 1e-9) {
                                any_tiger_habit = true;
                            }
                            clamp_jx_user(env.scheme, entry.ch, slice, cf_habit + extra_bonus)
                        } else {
                            0.0
                        };
                        let base_intrinsic = tier_delta + rank_penalty + char_rew + user_total;
                        let edge = CandidateEdge::new(
                            g_start, g_end, slice, surface, entry.kind, dict_rank,
                            base_intrinsic, None,
                            EdgePayload::Zh {
                                ch: entry.ch,
                                is_explicit_short: entry.is_explicit_short,
                                tier_delta,
                                rank_penalty,
                                is_amended: false,
                                is_rescued,
                            },
                        );
                        if is_gate1_only {
                            rescued_extra.push((edge, entry.weight));
                        } else {
                            if track_mohu_meta {
                                mohu_sort_meta.push((entry.weight, entry.cruise_only_prefix, user_total > 1e-9));
                            }
                            dst.push(edge);
                        }
                    }
                    // P1-4a Gate 2: collect rescued confirmed-entity first chars / high-habit
                    // single chars sitting beyond `scan_limit` into `rescued_extra` (unioned AFTER
                    // ordinary top-`take_limit` selection so no regular slot is ever evicted).
                    if !rescued_chars.is_empty() && bucket_len > limit {
                        for (rel_idx, entry) in dict_entries_buf[limit..].iter().enumerate() {
                            if !rescued_chars.contains(&entry.ch) {
                                continue;
                            }
                            let surface = MiniStr::from_char(entry.ch);
                            if has_overrides
                                && is_edge_hidden_pre_dp(env, slice, surface.as_str(), g_start, g_end, total_keys)
                            {
                                continue;
                            }
                            let dict_rank = limit + rel_idx + 1;
                            let reading_prior = if env.is_mohu_zrm() { env.dict.reading_prior_ln(entry.ch, entry.weight) } else { 0.0 };
                            let (tier_delta, rank_penalty) = compute_zh_char_channel(
                                entry.ch, entry.kind, entry.is_explicit_short, entry.cruise_only_prefix,
                                dict_rank, slen, total_keys, has_fivegram, env.two_code_pass, env.scheme, reading_prior, env.lm, env.config,
                            );
                            let user_total = if env.has_user_signals {
                                let cf_habit = env.habit_delta(None, slice, &surface);
                                let extra_bonus = env.extras.span_bonus(&surface);
                                clamp_jx_user(env.scheme, entry.ch, slice, cf_habit + extra_bonus)
                            } else {
                                0.0
                            };
                            let base_intrinsic = tier_delta + rank_penalty + char_rew + user_total;
                            rescued_extra.push((
                                CandidateEdge::new(
                                    g_start, g_end, slice, surface, entry.kind, dict_rank,
                                    base_intrinsic, None,
                                    EdgePayload::Zh {
                                        ch: entry.ch,
                                        is_explicit_short: entry.is_explicit_short,
                                        tier_delta,
                                        rank_penalty,
                                        is_amended: false,
                                        is_rescued: true,
                                    },
                                ),
                                entry.weight,
                            ));
                        }
                    }
                    if any_tiger_habit {
                        if env.is_mohu_zrm() {
                            // Use per-reading weight (not max_weight across unrelated readings)
                            // and partition non-habit `cruise_only_prefix` rows after genuine rows
                            // so rare secondary readings never evict active `rank <= 64` chars.
                            let mut paired: Vec<(bool, CandidateEdge)> = dst
                                .drain(tiger_base..)
                                .zip(mohu_sort_meta)
                                .map(|(mut cand, (reading_w, cruise_only, pos_user))| {
                                    cand.intrinsic_score += env.dict.fallback_unigram_ln_prob_for_weight(reading_w);
                                    (cruise_only && !pos_user, cand)
                                })
                                .collect();
                            paired.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.intrinsic_score.total_cmp(&a.1.intrinsic_score)));
                            dst.extend(paired.into_iter().map(|(_, cand)| cand));
                        } else {
                            for cand in &mut dst[tiger_base..] {
                                if let EdgePayload::Zh { ch, .. } = cand.payload {
                                    cand.intrinsic_score += env.dict.fallback_unigram_ln_prob(ch);
                                }
                            }
                            dst[tiger_base..].sort_by(|a, b| b.intrinsic_score.total_cmp(&a.intrinsic_score));
                        }
                        tiger_has_unigram = true;
                    }
                    if dst.len() - tiger_base > take_limit {
                        if rescued_chars.is_empty() {
                            dst.truncate(tiger_base + take_limit);
                        } else {
                            // Keep top `take_limit` regular entries intact while guaranteeing every
                            // rescued edge within `scan_limit` survives truncation.
                            let overflow_rescued: Vec<CandidateEdge> = dst
                                .drain(tiger_base + take_limit..)
                                .filter(|c| matches!(c.payload, EdgePayload::Zh { is_rescued: true, .. }))
                                .collect();
                            dst.extend(overflow_rescued);
                        }
                    }
                    for (mut edge, reading_w) in rescued_extra {
                        let EdgePayload::Zh { ch, .. } = edge.payload else { continue };
                        if dst[tiger_base..].iter().any(|c| {
                            matches!(c.payload, EdgePayload::Zh { ch: existing, .. } if existing == ch)
                        }) {
                            continue;
                        }
                        if tiger_has_unigram {
                            edge.intrinsic_score += if env.is_mohu_zrm() {
                                env.dict.fallback_unigram_ln_prob_for_weight(reading_w)
                            } else {
                                env.dict.fallback_unigram_ln_prob(ch)
                            };
                        }
                        dst.push(edge);
                    }
                }
            }

            // Core Invariant #1: require `min_en_auto_len = 3` so 2-letter acronyms never hijack 2-code Tiger chars.
            let min_en_auto_len = 3usize;
            if en_possible && slen >= min_en_auto_len {
                if let Some(en_entry) = env.lookup_en(slice) {
                    let allow_en_auto = if slen == 3 {
                        en_entry.is_tech && en_entry.surface == slice
                    } else {
                        en_entry.is_tech || en_entry.surface == slice
                    };
                    if allow_en_auto && !is_edge_hidden_pre_dp(env, slice, &en_entry.surface, g_start, g_end, total_keys) {
                        if !tiger_has_unigram {
                            for cand in &mut dst[slot_base..] {
                                if let EdgePayload::Zh { ch, .. } = cand.payload {
                                    cand.intrinsic_score += env.dict.fallback_unigram_ln_prob(ch);
                                }
                            }
                        }
                        let (lm_base, cs_base, ceq) = compute_en_auto_terms(
                            en_entry.log_prob, slen, en_entry.is_tech, has_fivegram, env.config,
                        );
                        let intrinsic = lm_base + cs_base + ceq
                            + if env.has_user_signals {
                                env.habit_delta(None, slice, &en_entry.surface)
                                    + env.extras.span_bonus(&en_entry.surface)
                            } else {
                                0.0
                            };
                        let en_edge = CandidateEdge::new(
                            g_start, g_end, slice, en_entry.surface.as_str(), SpanKind::EngAuto, 1,
                            intrinsic, None, EdgePayload::En { lm_base, cs_base, char_reward_equiv: ceq },
                        );
                        let rel = dst[slot_base..].iter().position(|c| intrinsic > c.intrinsic_score).unwrap_or(dst.len() - slot_base);
                        dst.insert(slot_base + rel, en_edge);
                    }
                }
                if end < max_end && no_pack_en && tail_all_lower && !env.lexicon.has_prefix(slice) {
                    en_possible = false;
                }
            }

            // Core Invariant #4: emit `ZhCompound2` strictly in the internal `2code` beam pass (`slen == 4`).
            if env.two_code_pass && slen == 4 {
                let b = slice.as_bytes();
                env.lm.lookup_compound2_into_with_override([b[0], b[1], b[2], b[3]], env.extras.compound2_override, compound2_buf);
                if !compound2_buf.is_empty() {
                    let is_mohu = env.is_mohu_zrm();
                    let max_comp_rank = if is_mohu { slot_caps.0.max(MOHU_ZRM_COMPOUND2_MAX_SLOT_RANK) } else { slot_caps.0 };
                    let rank_scale = if has_fivegram { 0.05 } else if is_mohu { 0.08 } else { 0.06 };
                    let nin_pen = if is_mohu { 0.0 } else if has_fivegram { -11.50 } else { -2.40 };
                    for comp in compound2_buf.iter() {
                        let (r1, r2) = (comp.dict_rank1 as usize, comp.dict_rank2 as usize);
                        if r1 > max_comp_rank || r2 > max_comp_rank {
                            continue;
                        }
                        if is_mohu && (comp.cruise_only1 || comp.cruise_only2) {
                            continue;
                        }
                        let rp_prior1 = if is_mohu { env.dict.reading_prior_ln_for_code(&slice[0..2], comp.c1) } else { 0.0 };
                        let rp_prior2 = if is_mohu { env.dict.reading_prior_ln_for_code(&slice[2..4], comp.c2) } else { 0.0 };
                        let td1 = (if comp.kind1 == SpanKind::Primary2 && comp.cruise_only1 { -0.55 } else { 0.0 })
                            + if comp.c1 == '您' { nin_pen } else { 0.0 }
                            + rp_prior1;
                        let td2 = (if comp.kind2 == SpanKind::Primary2 && comp.cruise_only2 { -0.55 } else { 0.0 })
                            + if comp.c2 == '您' { nin_pen } else { 0.0 }
                            + rp_prior2;
                        let rp1 = -rank_scale * env.config.rank_penalty_beta * ln_rank(r1);
                        let rp2 = -rank_scale * env.config.rank_penalty_beta * ln_rank(r2);
                        let surface = MiniStr::from_chars2(comp.c1, comp.c2);
                        if is_edge_hidden_pre_dp(env, slice, surface.as_str(), g_start, g_end, total_keys) {
                            continue;
                        }
                        let intrinsic = td1 + td2 + rp1 + rp2 + 2.0 * char_rew;
                        dst.push(CandidateEdge::new(
                            g_start, g_end, slice, surface, comp.kind1, r1, intrinsic, None,
                            EdgePayload::ZhCompound2 {
                                c1: comp.c1, kind1: comp.kind1, rank1: r1, tier_delta1: td1, rank_pen1: rp1,
                                c2: comp.c2, kind2: comp.kind2, rank2: r2, tier_delta2: td2, rank_pen2: rp2,
                            },
                        ));
                    }
                }
            }

            if slen >= 4 && slen <= env.pack_overlay.max_phrase_code_len {
                for op in env.pack_overlay.lookup_phrases(slice) {
                    if op.requires_stem2 && !env.two_code_pass {
                        continue;
                    }
                    if env.is_mohu_zrm() && op.chars.iter().any(|oc| oc.cruise_only) {
                        continue;
                    }
                    if is_edge_hidden_pre_dp(env, slice, &op.surface, g_start, g_end, total_keys) {
                        continue;
                    }
                    let plen = op.chars.len();
                    if !(2..=6).contains(&plen) || (plen == 2 && dst[slot_base..].iter().any(|c| {
                        matches!(c.payload, EdgePayload::ZhCompound2 { .. }) && c.surface == op.surface
                    })) {
                        continue;
                    }
                    let mut steps = [EMPTY_ZH_PHRASE_STEP; 6];
                    let mut intrinsic = 0.0_f64;
                    for (i, oc) in op.chars.iter().enumerate() {
                        let sub_code = &slice[oc.code_start as usize..oc.code_end as usize];
                        let reading_prior = if env.is_mohu_zrm() { env.dict.reading_prior_ln_for_code(sub_code, oc.ch) } else { 0.0 };
                        let (td, rp) = compute_zh_char_channel(
                            oc.ch, oc.kind, oc.is_explicit_short, oc.cruise_only, oc.dict_rank as usize,
                            (oc.code_end - oc.code_start) as usize, total_keys, has_fivegram, env.two_code_pass, env.scheme, reading_prior, env.lm, env.config,
                        );
                        steps[i] = ZhPhraseStep {
                            ch: oc.ch, code_start: oc.code_start, code_end: oc.code_end,
                            kind: oc.kind, is_explicit_short: oc.is_explicit_short, dict_rank: oc.dict_rank,
                            tier_delta: td, rank_penalty: rp,
                        };
                        intrinsic += env.dict.fallback_unigram_ln_prob(oc.ch) + td + rp + char_rew;
                    }
                    dst.push(CandidateEdge::new(
                        g_start, g_end, slice, op.surface.as_str(), steps[0].kind, steps[0].dict_rank as usize,
                        intrinsic, None,
                        EdgePayload::ZhPhrase {
                            steps: Box::new(steps),
                            len: plen as u8,
                            entity_user_boost: 0.0,
                            standalone_topup: 0.0,
                            is_personal_entity: false,
                            is_draft: false,
                            is_known_phrase: true,
                            confirmations: 0,
                        },
                    ));
                }
            }

            if env.config.enable_user_learning && (2..=24).contains(&slen) {
                // B9: inject ONLY confirmed `personal_entities` into DP (`edges_by_start`).
                // Unconfirmed 1-hit drafts NEVER enter DP or Stage-2 inputs; they are surfaced
                // presentation-only strictly below `#1` after Stage-2 via `collect_standalone_draft_hyps`.
                let ent_key = scheme_code_key(env.scheme, slice);
                for (surface, weight, confirmations) in env.store.lookup_personal_entities_with_half_life_ticks(&ent_key, env.config.habit_half_life_ticks) {
                    if is_edge_hidden_pre_dp(env, slice, &surface, g_start, g_end, total_keys) {
                        continue;
                    }
                    let chars: Vec<char> = surface.chars().collect();
                    let plen = chars.len();
                    if !(2..=6).contains(&plen) {
                        continue;
                    }
                    // P1-4a Gate 1: confirmed (`!is_draft`) personal entities may align through
                    // `cruise_only_prefix` (preserving `Tiger jx:您` rejection).
                    let Some(steps) = align_personal_entity_steps(slice, &chars, env.dict, total_keys, env.two_code_pass, has_fivegram, env.lm, env.config, true) else {
                        continue;
                    };
                    let is_known_phrase = env.lm.is_partitionable_known_phrase(&chars, Some(env.pack_overlay));
                    let raw_boost = (env.config.user_learning_scale * weight).max(0.0);
                    let (entity_user_boost, standalone_topup) = if is_known_phrase {
                        // Static known words (`排查`, `费劲`, `公历`, `期盼`): 0.0 context-free DP boost
                        // inside longer sentences so a preference never hijacks unrelated sentences
                        // (e.g. `好久不见聊得特别投机` vs `排查`, `费尽千辛万苦` vs `费劲`), while
                        // `standalone_topup` (<= 8.5) still lifts them immediately to `#1` in isolation.
                        (0.0, raw_boost.min(8.5))
                    } else if plen == 2 {
                        // Confirmed true 2-char OOV entity (e.g. `马标`): capped <= 1.0 inside DP to
                        // prevent short-code homocode hijacks in long sentences; remains outside the
                        // known-word 3.0-nat preference ledger (R-M6).
                        let dp_b = raw_boost.min(1.0);
                        (dp_b, (raw_boost.min(8.5) - dp_b).max(0.0))
                    } else {
                        // Confirmed true OOV 3..=6-char entity: <= 5.5 inside DP; standalone top-up <= 8.5.
                        let dp_b = raw_boost.min(5.5);
                        (dp_b, (raw_boost.min(8.5) - dp_b).max(0.0))
                    };
                    let intrinsic = entity_user_boost + steps[..plen].iter().map(|st| {
                        env.dict.fallback_unigram_ln_prob(st.ch) + st.tier_delta + st.rank_penalty + char_rew
                    }).sum::<f64>();
                    dst.push(CandidateEdge::new(
                        g_start, g_end, slice, surface, steps[0].kind, steps[0].dict_rank as usize,
                        intrinsic, None,
                        EdgePayload::ZhPhrase {
                            steps: Box::new(steps),
                            len: plen as u8,
                            entity_user_boost,
                            standalone_topup,
                            is_personal_entity: true,
                            is_draft: false,
                            is_known_phrase,
                            confirmations,
                        },
                    ));
                }
            }
        }
    }

    if base_offset + n == total_keys {
        populate_dual_tail_edges(keys, base_offset, total_keys, env.dict, env.extras.amend_constraints, tail_edges_by_start);
    }
}

fn populate_dual_tail_edges(
    keys: &str,
    base_offset: usize,
    total_keys: usize,
    dict: &TigerDict,
    constraints: &[SpanAuxConstraint],
    tail_edges_by_start: &mut [Vec<CandidateEdge>],
) {
    let n = keys.len();
    for tail_len in 1..=3usize.min(n) {
        let start = n - tail_len;
        let slice = &keys[start..n];
        let g_start = base_offset + start;
        if overlaps_any_constraint(g_start, total_keys, constraints) {
            continue;
        }
        if let Some(pref) = dict.best_prefix_completion(slice) {
            let score = -9.5 * (tail_len as f64);
            tail_edges_by_start[g_start].push(CandidateEdge::new(
                g_start, total_keys, slice, MiniStr::from_char(pref.ch), SpanKind::IncompleteTail,
                1, score, None, EdgePayload::Tail { score },
            ));
        }
        let raw_score = -10.2 * (tail_len as f64);
        tail_edges_by_start[g_start].push(CandidateEdge::new(
            g_start, total_keys, slice, slice, SpanKind::IncompleteTail,
            1, raw_score, None, EdgePayload::Tail { score: raw_score },
        ));
    }
}

fn compute_en_auto_terms(raw_log_prob: f64, slen: usize, is_tech: bool, has_fivegram: bool, config: &DecodeConfig) -> (f64, f64, f64) {
    let cs_base = match slen {
        0 | 1 => -20.0,
        2 => -config.cs_gate_2letter.max(0.0),
        3 => -config.cs_gate_3letter.max(0.0),
        4 => -config.cs_gate_4letter.max(0.0),
        _ => config.cs_bonus_5plus,
    };
    if has_fivegram {
        let short3_guard = if slen == 3 { -1.55 } else { 0.0 };
        let lm_base = -2.05 * (slen as f64) + 0.40 * (raw_log_prob + 5.2) - 2.8 + short3_guard;
        return (lm_base, cs_base, (slen as f64 / 2.55) * 2.05);
    }
    let non_tech_guard = if is_tech { 0.0 } else { -2.4 };
    let short_guard = if slen == 3 { -2.0 } else if slen == 4 && !is_tech { -1.8 } else { 0.0 };
    let lm_base = -1.95 * (slen as f64) + 0.42 * (raw_log_prob + 5.0) + non_tech_guard + short_guard;
    (lm_base, cs_base, (slen as f64 / 2.6) * config.char_reward)
}

#[inline]
fn edge_for_node<'a>(node: &ArenaNode, edges: &'a [Vec<CandidateEdge>], tails: &'a [Vec<CandidateEdge>]) -> &'a CandidateEdge {
    if node.is_tail() {
        &tails[node.edge_pos as usize][node.edge_idx as usize]
    } else {
        &edges[node.edge_pos as usize][node.edge_idx as usize]
    }
}

#[inline]
pub(crate) fn bridge_fivegram_hist_pub(fg_hist: &[u32; 4], fg_hist_len: u8) -> ([u32; 4], u8) {
    bridge_fivegram_hist(fg_hist, fg_hist_len)
}

#[inline]
fn bridge_fivegram_hist(fg_hist: &[u32; 4], fg_hist_len: u8) -> ([u32; 4], u8) {
    let mut non_bos = [0u32; 4];
    let mut n = 0usize;
    for &cp in &fg_hist[..fg_hist_len as usize] {
        if cp != BOS_CP {
            non_bos[n] = cp;
            n += 1;
        }
    }
    let mut bridged = [0u32; 4];
    let take = n.min(2);
    bridged[..take].copy_from_slice(&non_bos[n - take..n]);
    (bridged, take as u8)
}

#[inline]
fn push_ring<T: Copy, const N: usize>(buf: &[T; N], len: u8, val: T) -> ([T; N], u8) {
    let mut out = *buf;
    let n = len as usize;
    if n < N {
        out[n] = val;
        (out, len + 1)
    } else {
        out.copy_within(1..N, 0);
        out[N - 1] = val;
        (out, N as u8)
    }
}

#[inline]
fn funnel_beam_at(pos: usize, base_beam: usize, is_2code: bool) -> usize {
    if !is_2code {
        base_beam
    } else if pos <= 10 {
        (base_beam * 2).min(192).max(base_beam)
    } else if pos <= 16 {
        (base_beam * 3 / 2).min(144).max(base_beam)
    } else {
        base_beam
    }
}

#[inline]
fn funnel_beam_for(pos: usize, base_beam: usize, is_2code: bool, is_mohu_zrm: bool) -> usize {
    if !is_mohu_zrm {
        return funnel_beam_at(pos, base_beam, is_2code);
    }
    if !is_2code {
        base_beam
    } else if pos <= 10 {
        (base_beam * 2).min(256).max(base_beam)
    } else if pos <= 16 {
        (base_beam * 3 / 2).min(208).max(base_beam)
    } else {
        base_beam
    }
}

const CACHE_FN_CHARS: [char; 47] = [
    '上', '不', '与', '个', '为', '也', '了', '于', '从', '他', '们', '会', '你', '到', '又', '及',
    '可', '向', '和', '在', '地', '她', '它', '对', '就', '往', '很', '得', '您', '我', '或', '把',
    '是', '有', '没', '的', '着', '给', '被', '要', '让', '说', '过', '还', '这', '那', '都',
];

#[inline]
fn is_cache_fn_char(ch: char) -> bool {
    if ch < '上' || ch > '都' {
        return false;
    }
    CACHE_FN_CHARS.binary_search(&ch).is_ok()
}

fn populate_context_cache_bigrams(
    committed_history: &str,
    out: &mut HashSet<(char, char), BuildHasherDefault<BeamHasher>>,
) {
    out.clear();
    let mut prev: Option<char> = None;
    for ch in history_tail_slice(committed_history).chars() {
        if let Some(a) = prev {
            if is_cjk_char(a) && is_cjk_char(ch) && !is_cache_fn_char(a) && !is_cache_fn_char(ch) {
                out.insert((a, ch));
            }
        }
        prev = Some(ch);
    }
}

/// Return the last CJK character within the current trailing clause of `history`.
pub(crate) fn trailing_clause_cjk(history: &str) -> Option<char> {
    for ch in history.chars().rev() {
        if is_cjk_char(ch) {
            return Some(ch);
        }
        if !(ch == ' ' || ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.' | '/')) {
            return None;
        }
    }
    None
}

/// Core Invariant #3: never allow positive user boost on 2-key `jx -> 您` or negative user delta on `jx -> 你` (Tiger only).
#[inline]
fn clamp_jx_user(scheme: InputScheme, ch: char, raw_code: &str, user_delta: f64) -> f64 {
    if scheme == InputScheme::Tiger && raw_code == "jx" {
        if ch == '您' && user_delta > 0.0 { return 0.0; }
        if ch == '你' && user_delta < 0.0 { return 0.0; }
    }
    user_delta
}

#[inline]
fn has_unlocked_nin_step(scheme: InputScheme, raw_code: &str, steps: &[ZhPhraseStep]) -> bool {
    scheme == InputScheme::Tiger
        && steps.iter().any(|st| st.ch == '您' && &raw_code[st.code_start as usize..st.code_end as usize] == "jx")
}

#[inline]
fn is_zh_span_kind(kind: SpanKind) -> bool {
    matches!(
        kind,
        SpanKind::Primary2 | SpanKind::Stem2 | SpanKind::Primary3 | SpanKind::Primary4 | SpanKind::Redundant3 | SpanKind::Redundant4
    )
}

const LN_RANK_LUT: [f64; 65] = [
    0.0,
    0.0,
    std::f64::consts::LN_2,
    1.098_612_288_668_109_8,
    1.386_294_361_119_890_6,
    1.609_437_912_434_100_3,
    1.791_759_469_228_055,
    1.945_910_149_055_313_2,
    2.079_441_541_679_835_7,
    2.197_224_577_336_219_6,
    std::f64::consts::LN_10,
    2.397_895_272_798_370_7,
    2.484_906_649_788_000_4,
    2.564_949_357_461_536_7,
    2.639_057_329_615_258_4,
    2.708_050_201_102_21,
    2.772_588_722_239_781,
    2.833_213_344_056_216,
    2.890_371_757_896_164_5,
    2.944_438_979_166_440_3,
    2.995_732_273_553_991,
    3.044_522_437_723_423,
    3.091_042_453_358_316,
    3.135_494_215_929_149_7,
    3.178_053_830_347_945_8,
    3.218_875_824_868_200_6,
    3.258_096_538_021_482,
    3.295_836_866_004_329,
    3.332_204_510_175_204,
    3.367_295_829_986_474,
    3.401_197_381_662_155_5,
    3.433_987_204_485_146_3,
    3.465_735_902_799_726_5,
    3.496_507_561_466_480_2,
    3.526_360_524_616_161_6,
    3.555_348_061_489_413_5,
    3.583_518_938_456_11,
    3.610_917_912_644_224_3,
    3.637_586_159_726_385_7,
    3.663_561_646_129_646_3,
    3.688_879_454_113_936_3,
    3.713_572_066_704_308,
    3.737_669_618_283_368_4,
    3.761_200_115_693_562_4,
    3.784_189_633_918_261,
    3.806_662_489_770_319_6,
    3.828_641_396_489_095,
    3.850_147_601_710_058_4,
    3.871_201_010_907_891,
    3.891_820_298_110_626_5,
    3.912_023_005_428_146,
    3.931_825_632_724_325_7,
    3.951_243_718_581_427_5,
    3.970_291_913_552_122,
    3.988_984_046_564_274_5,
    4.007_333_185_232_471,
    4.025_351_690_735_15,
    4.043_051_267_834_55,
    4.060_443_010_546_419,
    4.077_537_443_905_72,
    4.094_344_562_222_1,
    4.110_873_864_173_311,
    4.127_134_385_045_092,
    4.143_134_726_391_533,
    4.158_883_083_359_671_5,
];

#[inline]
fn ln_rank(rank: usize) -> f64 {
    let r = rank.max(1);
    if r < LN_RANK_LUT.len() { LN_RANK_LUT[r] } else { (r as f64).ln() }
}

#[allow(clippy::too_many_arguments)]
fn compute_zh_char_channel(
    ch: char,
    kind: SpanKind,
    is_explicit_short: bool,
    cruise_only_prefix: bool,
    dict_rank: usize,
    sub_len: usize,
    total_keys: usize,
    has_fivegram: bool,
    two_code_pass: bool,
    scheme: InputScheme,
    reading_prior_ln: f64,
    lm: &ZhLm,
    config: &DecodeConfig,
) -> (f64, f64) {
    if scheme == InputScheme::MohuZrm {
        let (tier_delta, rp_scale) = match kind {
            SpanKind::Primary2 => (if cruise_only_prefix { -0.55 } else { 0.0 }, 1.0),
            SpanKind::Primary3 => (mohu_p34_base_tier_bonus(kind, has_fivegram), 0.5),
            SpanKind::Primary4 => (mohu_p34_base_tier_bonus(kind, has_fivegram), 0.25),
            _ => (0.0, 1.0),
        };
        let reading_prior = reading_prior_ln * rp_scale;
        let rank_scale = if has_fivegram {
            0.05
        } else if sub_len == 2 {
            0.08
        } else {
            0.25
        };
        return (tier_delta + reading_prior, -rank_scale * config.rank_penalty_beta * ln_rank(dict_rank));
    }
    let rare4_bonus = || {
        if two_code_pass && (lm.is_oov_or_ext_5g(ch) || !lm.is_common_char_for_2code(ch)) {
            0.0
        } else {
            config.rare4_protection_bonus
        }
    };
    let raw_tier_delta = if has_fivegram {
        match kind {
            SpanKind::Redundant3 => -0.35 * config.redundant3_penalty,
            SpanKind::Redundant4 => -0.35 * config.redundant4_penalty,
            SpanKind::Primary4 => rare4_bonus() + 0.55,
            SpanKind::Primary3 => if is_explicit_short { 0.45 } else { -0.75 },
            SpanKind::Primary2 => {
                if two_code_pass {
                    if cruise_only_prefix { -0.55 } else if total_keys == 2 { if is_explicit_short { 0.15 } else { -2.20 } } else { 0.0 }
                } else if is_explicit_short {
                    if dict_rank == 1 { 0.35 } else { 0.20 }
                } else if total_keys == 2 {
                    -2.20
                } else {
                    -0.80
                }
            }
            SpanKind::Stem2 => if two_code_pass { 0.0 } else { -0.45 },
            _ => 0.0,
        }
    } else {
        match kind {
            SpanKind::Redundant3 => -0.25 * config.redundant3_penalty,
            SpanKind::Redundant4 => -0.25 * config.redundant4_penalty,
            SpanKind::Primary4 => rare4_bonus() + 0.55,
            SpanKind::Primary3 => if is_explicit_short { 0.50 } else { -0.40 },
            SpanKind::Primary2 => {
                if two_code_pass {
                    if cruise_only_prefix { -0.55 } else if is_explicit_short && total_keys == 2 { 0.15 } else { 0.0 }
                } else if is_explicit_short {
                    if dict_rank == 1 { 0.45 } else { 0.20 }
                } else {
                    -0.60
                }
            }
            SpanKind::Stem2 => if two_code_pass { 0.0 } else { -0.85 },
            _ => 0.0,
        }
    };
    let nin_demotion = if ch == '您' && sub_len == 2 {
        if has_fivegram { -11.50 } else { -2.40 }
    } else {
        0.0
    };
    let rank_scale = if has_fivegram {
        0.05
    } else if sub_len == 2 {
        if two_code_pass { 0.06 } else if is_explicit_short { 0.26 } else { 0.30 }
    } else {
        0.45
    };
    (raw_tier_delta + nin_demotion, -rank_scale * config.rank_penalty_beta * ln_rank(dict_rank))
}

#[allow(clippy::too_many_arguments)]
fn align_entity_rec(
    slice: &str,
    chars: &[char],
    idx: usize,
    pos: usize,
    dict: &TigerDict,
    two_code_pass: bool,
    allow_confirmed_cruise: bool,
    out: &mut [(u8, u8, SpanKind, bool, bool, u16)],
) -> bool {
    let (rem_chars, rem_keys) = (chars.len() - idx, slice.len() - pos);
    if rem_chars == 0 {
        return rem_keys == 0;
    }
    if rem_keys < rem_chars * 2 || rem_keys > rem_chars * 4 {
        return false;
    }
    let ch = chars[idx];
    let allow_cruise = allow_confirmed_cruise || (two_code_pass && dict.scheme() != InputScheme::MohuZrm);
    for clen in [2usize, 3, 4] {
        if pos + clen > slice.len() {
            continue;
        }
        let sub = &slice[pos..pos + clen];
        // Strictly preserve Tiger `jx:您` rejection even under confirmed-entity cruise rescue.
        if dict.scheme() == InputScheme::Tiger && ch == '您' && sub == "jx" {
            continue;
        }
        if let Some((rank, entry)) = dict.active_entries(sub, false).find(|(_, e)| e.ch == ch && (!e.cruise_only_prefix || allow_cruise)) {
            out[idx] = (
                pos as u8, (pos + clen) as u8, entry.kind, entry.is_explicit_short,
                entry.cruise_only_prefix, rank.min(u16::MAX as usize) as u16,
            );
            if align_entity_rec(slice, chars, idx + 1, pos + clen, dict, two_code_pass, allow_confirmed_cruise, out) {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn align_personal_entity_steps(
    slice: &str,
    chars: &[char],
    dict: &TigerDict,
    total_keys: usize,
    two_code_pass: bool,
    has_fivegram: bool,
    lm: &ZhLm,
    config: &DecodeConfig,
    allow_confirmed_cruise: bool,
) -> Option<[ZhPhraseStep; 6]> {
    let plen = chars.len();
    if !(2..=6).contains(&plen) || slice.len() < plen * 2 || slice.len() > u8::MAX as usize {
        return None;
    }
    let mut raw_align = [(0u8, 0u8, SpanKind::Primary2, false, false, 64u16); 6];
    if !align_entity_rec(slice, chars, 0, 0, dict, two_code_pass, allow_confirmed_cruise, &mut raw_align[..plen]) {
        let (base_len, rem) = (slice.len() / plen, slice.len() % plen);
        let mut cursor = 0usize;
        let allow_cruise = allow_confirmed_cruise || (two_code_pass && dict.scheme() != InputScheme::MohuZrm);
        for (i, &ch) in chars.iter().enumerate() {
            let clen = base_len + usize::from(i < rem);
            let sub = &slice[cursor..cursor + clen];
            if dict.scheme() == InputScheme::Tiger && ch == '您' && sub == "jx" {
                return None;
            }
            let aligned = if two_code_pass {
                clen == 2 && dict.active_entries(sub, false).any(|(_, e)| e.ch == ch && (!e.cruise_only_prefix || allow_cruise))
            } else {
                dict.active_entries(sub, false).any(|(_, e)| e.ch == ch && (!e.cruise_only_prefix || allow_cruise))
            };
            if !aligned && dict.contains_char(ch) {
                return None;
            }
            let kind = match clen {
                2 => SpanKind::Primary2,
                3 => SpanKind::Primary3,
                _ => SpanKind::Primary4,
            };
            let is_exp = !dict.contains_char(ch);
            raw_align[i] = (cursor as u8, (cursor + clen) as u8, kind, is_exp, clen == 2 && two_code_pass, 64);
            cursor += clen;
        }
    }
    let mut steps = [EMPTY_ZH_PHRASE_STEP; 6];
    for i in 0..plen {
        let (cs, ce, kind, is_explicit_short, cruise_only, rank) = raw_align[i];
        let sub_code = &slice[cs as usize..ce as usize];
        let reading_prior = if dict.scheme() == InputScheme::MohuZrm { dict.reading_prior_ln_for_code(sub_code, chars[i]) } else { 0.0 };
        let (td, rp) = compute_zh_char_channel(
            chars[i], kind, is_explicit_short, cruise_only, rank as usize,
            (ce - cs) as usize, total_keys, has_fivegram, two_code_pass, dict.scheme(), reading_prior, lm, config,
        );
        steps[i] = ZhPhraseStep { ch: chars[i], code_start: cs, code_end: ce, kind, is_explicit_short, dict_rank: rank, tier_delta: td, rank_penalty: rp };
    }
    Some(steps)
}

#[inline]
fn query_paired_correction(store: &UserStore, scheme: InputScheme, raw_code: &str, surface: &str, half_life_ticks: u64) -> f64 {
    let key = scheme_code_key(scheme, raw_code);
    let d = store.paired_correction_delta_with_half_life_ticks(&key, surface, half_life_ticks);
    if d != 0.0 || !raw_code.bytes().any(|b| b.is_ascii_uppercase()) {
        d
    } else {
        let lower = raw_code.to_ascii_lowercase();
        let lower_key = scheme_code_key(scheme, &lower);
        store.paired_correction_delta_with_half_life_ticks(&lower_key, surface, half_life_ticks)
    }
}

type DpSnapshot = (Vec<ArenaNode>, Vec<(u32, u32)>);

#[inline]
fn edge_node_limit(
    edge: &CandidateEdge,
    total_nodes: u32,
    is_2code: bool,
    is_mohu_zrm: bool,
    fast_preedit: bool,
) -> u32 {
    let EdgePayload::Zh { is_amended, is_rescued, .. } = edge.payload else {
        return total_nodes;
    };
    if is_amended || is_rescued {
        return total_nodes;
    }
    let slen = edge.raw_end - edge.raw_start;
    if fast_preedit {
        if is_2code {
            if edge.dict_rank > 12 { return 0; }
            return if edge.dict_rank > 4 { total_nodes.min(3) } else { total_nodes.min(8) };
        }
        let (max_rank, hi_rank, hi_nodes, lo_nodes) = match slen {
            2 => (6, 2, 2, 6),
            3 => (4, 2, 2, 5),
            _ => (3, 1, 2, 5),
        };
        if edge.dict_rank > max_rank {
            return 0;
        }
        return total_nodes.min(if edge.dict_rank > hi_rank { hi_nodes } else { lo_nodes });
    }
    if is_mohu_zrm && slen == 2 {
        if is_2code {
            if edge.dict_rank > 48 { return total_nodes.min(16); }
            if edge.dict_rank > 24 { return total_nodes.min(36); }
            if edge.dict_rank > 12 { return total_nodes.min(64); }
        } else {
            if edge.dict_rank > 48 { return total_nodes.min(12); }
            if edge.dict_rank > 24 { return total_nodes.min(24); }
            if edge.dict_rank > 12 { return total_nodes.min(48); }
        }
        return total_nodes;
    }
    if !is_2code && slen == 2 && edge.dict_rank > 12 {
        return total_nodes.min(12);
    }
    if is_2code && slen == 2 && edge.dict_rank > 18 {
        return total_nodes.min(48);
    }
    total_nodes
}

#[inline]
fn edge_uses_fivegram(edge: &CandidateEdge) -> bool {
    matches!(edge.payload, EdgePayload::Zh { .. } | EdgePayload::ZhCompound2 { .. } | EdgePayload::ZhPhrase { .. })
}

#[inline]
fn pop_largest_free_bucket(free_buckets: &mut Vec<Vec<ArenaNode>>) -> Option<Vec<ArenaNode>> {
    let n = free_buckets.len();
    if n == 0 {
        return None;
    }
    let mut best_i = 0usize;
    let mut best_cap = free_buckets[0].capacity();
    for (i, b) in free_buckets.iter().enumerate().skip(1) {
        let c = b.capacity();
        if c > best_cap {
            best_cap = c;
            best_i = i;
        }
    }
    Some(free_buckets.swap_remove(best_i))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn expand_dp_position(
    env: &DecodeEnv<'_>,
    arena: &[ArenaNode],
    pos: usize,
    r_start: u32,
    r_end: u32,
    edges_by_start: &[Vec<CandidateEdge>],
    tail_edges_by_start: &[Vec<CandidateEdge>],
    min_raw_end: usize,
    has_fg: bool,
    is_2code: bool,
    fast_preedit: bool,
    history_last_cjk: Option<char>,
    active_edges: &mut Vec<(usize, u32)>,
    buckets: &mut [Vec<ArenaNode>],
    free_buckets: &mut Vec<Vec<ArenaNode>>,
    mut prob_cache: Option<&mut FivegramProbCache>,
) {
    if pos >= usize::from(NO_EDGE_POS) {
        return;
    }
    let edges_at_pos = &edges_by_start[pos];
    active_edges.clear();
    let total_nodes = r_end - r_start;
    let mut max_take = 0u32;
    let mut any_zh_edge = false;
    let mut dst_counts = [0usize; 32];
    let mut max_delta = 0usize;
    for (edge_idx, edge) in edges_at_pos.iter().take(usize::from(u16::MAX)).enumerate() {
        if min_raw_end > 0 && edge.raw_end <= min_raw_end {
            continue;
        }
        let n_take = edge_node_limit(edge, total_nodes, is_2code, env.is_mohu_zrm(), fast_preedit);
        if n_take == 0 {
            continue;
        }
        max_take = max_take.max(n_take);
        if !any_zh_edge && edge_uses_fivegram(edge) {
            any_zh_edge = true;
        }
        let dst_idx = edge.raw_end;
        let delta = dst_idx - pos;
        if delta < dst_counts.len() {
            dst_counts[delta] += n_take as usize;
            if delta > max_delta {
                max_delta = delta;
            }
        } else {
            let dst = &mut buckets[dst_idx];
            if dst.capacity() == 0 {
                if let Some(recycled) = pop_largest_free_bucket(free_buckets) {
                    *dst = recycled;
                }
            }
            dst.reserve(n_take as usize);
        }
        active_edges.push((edge_idx, n_take));
    }
    if active_edges.is_empty() {
        return;
    }
    for (d, &incoming) in dst_counts.iter().enumerate().take(max_delta + 1).skip(1) {
        if incoming > 0 {
            let dst = &mut buckets[pos + d];
            if dst.capacity() == 0 {
                if let Some(recycled) = pop_largest_free_bucket(free_buckets) {
                    *dst = recycled;
                }
            }
            if dst.len() + incoming > dst.capacity() {
                dst.reserve(incoming);
            }
        }
    }
    for offset in 0..max_take {
        let node_idx = r_start + offset;
        let node = &arena[node_idx as usize];
        let node_fg_ctx = if has_fg && any_zh_edge {
            env.lm.resolve_fivegram_ctx(&node.fg_hist[..node.fg_hist_len() as usize])
        } else {
            None
        };
        let node_zh_tail = if any_zh_edge && node.zh_tail_len > 0 {
            Some(env.lm.resolve_zh_tail(&node.zh_tail[..node.zh_tail_len as usize]))
        } else {
            None
        };
        for &(edge_idx, n_take) in active_edges.iter() {
            if offset >= n_take {
                continue;
            }
            let edge = &edges_at_pos[edge_idx];
            buckets[edge.raw_end].push(extend_node(
                env, node, pos, node_idx, edge_idx as u16, false,
                edge, arena, edges_by_start, tail_edges_by_start,
                history_last_cjk, node_fg_ctx.as_ref(), node_zh_tail.as_ref(), prob_cache.as_deref_mut(),
            ));
        }
    }
}

#[inline]
fn render_chain_into(
    chain: &[ArenaNode],
    edges_by_start: &[Vec<CandidateEdge>],
    tail_edges_by_start: &[Vec<CandidateEdge>],
    pangu_spacing: bool,
    buf: &mut String,
) {
    buf.clear();
    for n in chain {
        append_with_pangu(buf, &edge_for_node(n, edges_by_start, tail_edges_by_start).surface, pangu_spacing);
    }
}

#[inline]
fn edge_last_cjk(edge: &CandidateEdge) -> Option<char> {
    match &edge.payload {
        EdgePayload::Zh { ch, .. } => is_cjk_char(*ch).then_some(*ch),
        EdgePayload::ZhCompound2 { c2, .. } => is_cjk_char(*c2).then_some(*c2),
        EdgePayload::ZhPhrase { steps, len, .. } if *len > 0 => {
            let c = steps[*len as usize - 1].ch;
            is_cjk_char(c).then_some(c)
        }
        _ => edge.surface.chars().last().filter(|&c| is_cjk_char(c)),
    }
}

#[inline]
fn edge_first_cjk(edge: &CandidateEdge) -> Option<char> {
    match &edge.payload {
        EdgePayload::Zh { ch, .. } => is_cjk_char(*ch).then_some(*ch),
        EdgePayload::ZhCompound2 { c1, .. } => is_cjk_char(*c1).then_some(*c1),
        EdgePayload::ZhPhrase { steps, len, .. } if *len > 0 => {
            let c = steps[0].ch;
            is_cjk_char(c).then_some(c)
        }
        _ => edge.surface.chars().next().filter(|&c| is_cjk_char(c)),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_beam_dp(
    env: &DecodeEnv<'_>,
    total_keys: usize,
    full_dual_code: Option<&str>,
    committed_history: &str,
    edges_by_start: &[Vec<CandidateEdge>],
    tail_edges_by_start: &[Vec<CandidateEdge>],
    reused_prefix: Option<PrefixReuse>,
    capture_prefix_snapshot: bool,
    max_returned_cands: usize,
    return_all_finals: bool,
    mut prob_cache: Option<&mut FivegramProbCache>,
    scratch: &mut BeamScratch,
) -> (Vec<BeamHyp>, Option<DpSnapshot>) {
    let (config, dict, lm, pack_overlay) = (env.config, env.dict, env.lm, env.pack_overlay);
    let (has_fg, is_2code, is_mohu_zrm, fast_preedit) = (lm.has_fivegram(), env.two_code_pass, env.is_mohu_zrm(), env.extras.fast_preedit);
    let beam_width = if fast_preedit {
        match (has_fg, is_2code) {
            (true, true) => config.beam_width.clamp(8, 12),
            (true, false) | (false, true) => config.beam_width.clamp(6, 8),
            (false, false) => config.beam_width.min(6),
        }
    } else if is_mohu_zrm {
        match (has_fg, is_2code) {
            (true, true) => config.beam_width.max(160),
            (true, false) => config.beam_width.max(96),
            (false, true) => config.beam_width.max(128),
            (false, false) => config.beam_width.max(80),
        }
    } else {
        match (has_fg, is_2code) {
            (true, true) => config.beam_width.max(112),
            (true, false) => config.beam_width.max(48),
            (false, true) => config.beam_width.max(64),
            (false, false) => config.beam_width.max(12),
        }
    };
    let final_beam_width = if fast_preedit {
        beam_width.max(max_returned_cands)
    } else {
        beam_width.max(32).max(max_returned_cands)
    };
    let (seed_tokens, seed_tail, seed_tail_len) = seed_context_from_history(committed_history);
    let history_last_cjk = trailing_clause_cjk(committed_history);

    let mut init_fg = [0u32; 4];
    let init_fg_len: u8 = if seed_tail_len == 0 {
        init_fg[0] = BOS_CP;
        1
    } else {
        let st = seed_tail_len as usize;
        let fg_take = st.min(4);
        let fg_start = st - fg_take;
        let off = usize::from(fg_take < 4 && seed_tokens[0] == ContextToken::Bos);
        if off == 1 {
            init_fg[0] = BOS_CP;
        }
        for i in 0..fg_take {
            init_fg[off + i] = seed_tail[fg_start + i] as u32;
        }
        (fg_take + off) as u8
    };

    let init_arena_cap = (((total_keys / 2) + 2) * beam_width).max(if is_2code && !fast_preedit { 2048 } else { 256 });
    let mut arena: Vec<ArenaNode>;
    let mut dp_ranges = vec![(0u32, 0u32); total_keys + 1];
    let reused_len = if let Some(prefix) = reused_prefix {
        let effective_reuse = if (is_2code || is_mohu_zrm) && !fast_preedit {
            prefix.common_keys.saturating_sub(2).min(total_keys)
        } else if prefix.common_keys == total_keys && (beam_width < final_beam_width || is_2code) {
            total_keys.saturating_sub(1)
        } else {
            prefix.common_keys.min(total_keys)
        };
        if effective_reuse > 0 && effective_reuse < prefix.dp_ranges.len() {
            let arena_end = prefix.dp_ranges[..=effective_reuse].iter().map(|&(_, end)| end as usize).max().unwrap_or(0);
            arena = prefix.arena;
            arena.truncate(arena_end);
            dp_ranges[..=effective_reuse].copy_from_slice(&prefix.dp_ranges[..=effective_reuse]);
            effective_reuse
        } else {
            arena = Vec::with_capacity(init_arena_cap);
            0
        }
    } else {
        arena = Vec::with_capacity(init_arena_cap);
        0
    };

    if reused_len == 0 {
        arena.push(ArenaNode {
            score: 0.0,
            path_hash: PATH_HASH_INIT,
            tokens_packed: pack_state_k0(seed_tokens),
            cum_user_score: 0.0,
            zh_tail: seed_tail,
            fg_hist: init_fg,
            prev_node: NO_NODE,
            edge_pos: NO_EDGE_POS,
            edge_idx: 0,
            span_count: 0,
            zh_tail_len: seed_tail_len,
            fg_flags: pack_fg_flags(init_fg_len, false, false),
        });
        dp_ranges[0] = (0, 1);
    }

    let need_buckets = total_keys + 1;
    for (bi, bucket) in scratch.buckets.iter_mut().enumerate() {
        if bi < need_buckets {
            bucket.clear();
        } else {
            let mut drained = std::mem::take(bucket);
            drained.clear();
            if drained.capacity() > 0 && drained.capacity() <= 32_768 && scratch.free_buckets.len() < 16 {
                scratch.free_buckets.push(drained);
            }
        }
    }
    scratch.buckets.truncate(need_buckets);
    scratch.buckets.resize_with(need_buckets, Vec::new);

    let BeamScratch {
        buckets, free_buckets, active_edges, state_counts, seen_hashes, prune_heap,
        lookahead_scores, ctx_bigrams_key, ctx_bigrams, chain_buf, zh_run, render_buf,
        final_nodes, scored_finals, ..
    } = scratch;

    if reused_len < total_keys {
        for pos in 0..reused_len {
            let (r_start, r_end) = dp_ranges[pos];
            if r_start == r_end {
                continue;
            }
            expand_dp_position(
                env, &arena, pos, r_start, r_end, edges_by_start, tail_edges_by_start, reused_len,
                has_fg, is_2code, fast_preedit,
                history_last_cjk, active_edges, buckets, free_buckets, prob_cache.as_deref_mut(),
            );
        }

        for pos in reused_len..total_keys {
            if pos > reused_len {
                if buckets[pos].is_empty() {
                    continue;
                }
                let next_edges: &[CandidateEdge] = if fast_preedit { &[] } else { &edges_by_start[pos] };
                dp_ranges[pos] = prune_nodes_into(
                    &buckets[pos], funnel_beam_for(pos, beam_width, is_2code && !fast_preedit, is_mohu_zrm), has_fg,
                    next_edges, lm, pack_overlay, is_2code, is_mohu_zrm, is_2code && !fast_preedit && pos <= 10,
                    state_counts, seen_hashes, prune_heap, lookahead_scores, &mut arena,
                );
                let mut drained = std::mem::take(&mut buckets[pos]);
                drained.clear();
                if drained.capacity() <= 32_768 && free_buckets.len() < 16 {
                    free_buckets.push(drained);
                }
            }
            let (r_start, r_end) = dp_ranges[pos];
            if r_start == r_end {
                continue;
            }
            expand_dp_position(
                env, &arena, pos, r_start, r_end, edges_by_start, tail_edges_by_start, 0,
                has_fg, is_2code, fast_preedit,
                history_last_cjk, active_edges, buckets, free_buckets, prob_cache.as_deref_mut(),
            );
        }

        if capture_prefix_snapshot {
            let snap_beam = funnel_beam_for(total_keys, beam_width, is_2code && !fast_preedit, is_mohu_zrm);
            let snap_early = is_2code && !fast_preedit && total_keys <= 10;
            let range = prune_nodes_into(
                &buckets[total_keys], snap_beam, has_fg, &[], lm, pack_overlay, is_2code, is_mohu_zrm, snap_early,
                state_counts, seen_hashes, prune_heap, lookahead_scores, &mut arena,
            );
            dp_ranges[total_keys] = range;
            if snap_beam >= final_beam_width && !snap_early {
                buckets[total_keys].clear();
                buckets[total_keys].extend_from_slice(&arena[range.0 as usize..range.1 as usize]);
            }
        }
    } else {
        if buckets[total_keys].capacity() == 0 {
            if let Some(recycled) = pop_largest_free_bucket(free_buckets) { buckets[total_keys] = recycled; }
        }
        let (r_start, r_end) = dp_ranges[total_keys];
        buckets[total_keys].extend_from_slice(&arena[r_start as usize..r_end as usize]);
    }

    let final_bucket = &mut buckets[total_keys];
    for pos in 0..total_keys.min(usize::from(NO_EDGE_POS)) {
        let tail_edges = &tail_edges_by_start[pos];
        if tail_edges.is_empty() {
            continue;
        }
        let (r_start, r_end) = dp_ranges[pos];
        let take_n = (r_end - r_start).min(if fast_preedit { 2 } else { 8 });
        if take_n == 0 {
            continue;
        }
        let any_zh_tail = tail_edges.iter().any(edge_uses_fivegram);
        for offset in 0..take_n {
            let node_idx = r_start + offset;
            let node = &arena[node_idx as usize];
            let node_fg_ctx = if has_fg && any_zh_tail {
                lm.resolve_fivegram_ctx(&node.fg_hist[..node.fg_hist_len() as usize])
            } else {
                None
            };
            let node_zh_tail = if any_zh_tail && node.zh_tail_len > 0 {
                Some(lm.resolve_zh_tail(&node.zh_tail[..node.zh_tail_len as usize]))
            } else {
                None
            };
            for (edge_idx, tail_edge) in tail_edges.iter().take(usize::from(u16::MAX)).enumerate() {
                final_bucket.push(extend_node(
                    env, node, pos, node_idx, edge_idx as u16, true,
                    tail_edge, &arena, edges_by_start, tail_edges_by_start,
                    history_last_cjk, node_fg_ctx.as_ref(), node_zh_tail.as_ref(), prob_cache.as_deref_mut(),
                ));
            }
        }
    }

    final_nodes.clear();
    prune_nodes_into(
        final_bucket, final_beam_width, has_fg, &[], lm, pack_overlay, is_2code, is_mohu_zrm, false,
        state_counts, seen_hashes, prune_heap, lookahead_scores, final_nodes,
    );
    final_bucket.clear();

    // B4: Preserve every exact full-input confirmed personal entity edge independently through
    // terminal scoring (outside `dp_ranges[total_keys]`, so reusable prefix snapshots stay clean)
    // before `seen_rendered` deduplicates by final score. Without this, an ordinary `Zh+Zh` or
    // `ZhCompound2` path with a positive contextual habit can share the same `path_hash` and
    // evict a known-word personal entity (`entity_user_boost = 0.0`) before `standalone_topup` runs.
    if env.config.enable_user_learning && !edges_by_start.is_empty() {
        let root = &arena[0];
        let mut root_fg_ctx_opt = None;
        let mut root_zh_tail_opt = None;
        let mut ctx_resolved = false;
        for (edge_idx, edge) in edges_by_start[0].iter().take(usize::from(u16::MAX)).enumerate() {
            if edge.raw_end == total_keys
                && matches!(
                    edge.payload,
                    EdgePayload::ZhPhrase {
                        is_personal_entity: true,
                        is_draft: false,
                        ..
                    }
                )
            {
                let already_in_finals = final_nodes.iter().any(|n| {
                    n.prev_node == 0 && n.edge_pos == 0 && !n.is_tail() && n.edge_idx == edge_idx as u16
                });
                if !already_in_finals {
                    if !ctx_resolved {
                        ctx_resolved = true;
                        if has_fg {
                            root_fg_ctx_opt = lm.resolve_fivegram_ctx(&root.fg_hist[..root.fg_hist_len() as usize]);
                        }
                        if root.zh_tail_len > 0 {
                            root_zh_tail_opt = Some(lm.resolve_zh_tail(&root.zh_tail[..root.zh_tail_len as usize]));
                        }
                    }
                    final_nodes.push(extend_node(
                        env,
                        root,
                        0,
                        0,
                        edge_idx as u16,
                        false,
                        edge,
                        &arena,
                        edges_by_start,
                        tail_edges_by_start,
                        history_last_cjk,
                        root_fg_ctx_opt.as_ref(),
                        root_zh_tail_opt.as_ref(),
                        prob_cache.as_deref_mut(),
                    ));
                }
            }
        }
    }

    if committed_history.is_empty() {
        if !ctx_bigrams_key.is_empty() {
            ctx_bigrams_key.clear();
            ctx_bigrams.clear();
        }
    } else if ctx_bigrams_key.as_str() != committed_history {
        ctx_bigrams_key.clear();
        ctx_bigrams_key.push_str(committed_history);
        populate_context_cache_bigrams(committed_history, ctx_bigrams);
    }

    scored_finals.clear();
    for (idx, node) in final_nodes.iter().enumerate() {
        let mut adj_score = node.score;
        let mut eos_pure_lm = 0.0_f64;
        let mut entity_iso_exemption = 0.0_f64;
        collect_node_chain(node, &arena, chain_buf);

        let last_edge = chain_buf.last().map(|n| edge_for_node(n, edges_by_start, tail_edges_by_start));
        let last_zh_ch = state_k0_last_zh_char(node.tokens_packed);
        if has_fg {
            let fg_len = node.fg_hist_len();
            if last_edge.is_some_and(|e| e.kind != SpanKind::IncompleteTail)
                && last_zh_ch.is_some()
                && fg_len > 0
                && (node.span_count >= 2 || !committed_history.is_empty())
            {
                let h_slice = &node.fg_hist[..fg_len as usize];
                let eos_lp = match prob_cache.as_deref_mut() {
                    Some(pc) => lm.eos_ln_prob_5g_cached(h_slice, pc),
                    None => lm.eos_ln_prob_5g(h_slice),
                };
                eos_pure_lm = 0.65 * eos_lp;
                adj_score += eos_pure_lm;
            }
        } else if node.span_count >= 2 && last_edge.is_some_and(|e| e.kind != SpanKind::IncompleteTail) {
            if let Some(last_ch) = last_zh_ch {
                eos_pure_lm = 0.45 * lm.eos_ln_prob_3g(last_ch, dict);
                adj_score += eos_pure_lm;
            }
        }

        if !fast_preedit && node.span_count >= 2 {
            zh_run.clear();
            let iso_pen = |l: Option<char>, ch: char, r: Option<char>| {
                if has_fg { lm.char_isolation_penalty_5g(ch, l, r) } else { lm.char_isolation_penalty_3g(l, ch, r, dict) }
            };
            let clen = chain_buf.len();
            for i in 0..clen {
                let edge = edge_for_node(&chain_buf[i], edges_by_start, tail_edges_by_start);
                let left_zh = (i > 0)
                    .then(|| edge_last_cjk(edge_for_node(&chain_buf[i - 1], edges_by_start, tail_edges_by_start)))
                    .flatten();
                let right_zh = (i + 1 < clen)
                    .then(|| edge_first_cjk(edge_for_node(&chain_buf[i + 1], edges_by_start, tail_edges_by_start)))
                    .flatten();

                match &edge.payload {
                    EdgePayload::Zh { ch, .. } => {
                        if is_zh_span_kind(edge.kind) {
                            if has_fg {
                                adj_score -= lm.char_isolation_penalty_5g(*ch, left_zh, right_zh);
                            } else if is_cjk_char(*ch) {
                                zh_run.push(*ch);
                                adj_score -= lm.char_isolation_penalty_3g(left_zh, *ch, right_zh, dict);
                            }
                        } else if !has_fg {
                            if zh_run.len() >= 3 {
                                adj_score += 0.65 * lm.nbest_partition_adjustment(zh_run, Some(pack_overlay));
                            }
                            zh_run.clear();
                        }
                    }
                    EdgePayload::ZhCompound2 { c1, c2, .. } => {
                        if !has_fg {
                            zh_run.push(*c1);
                            zh_run.push(*c2);
                        }
                        adj_score -= iso_pen(left_zh, *c1, Some(*c2));
                        adj_score -= iso_pen(Some(*c1), *c2, right_zh);
                    }
                    EdgePayload::ZhPhrase { steps, len, is_personal_entity, is_draft, is_known_phrase, .. } => {
                        let plen = *len as usize;
                        let exempt_iso = *is_personal_entity
                            && !*is_draft
                            && !*is_known_phrase
                            && !has_unlocked_nin_step(env.scheme, &edge.raw_code, &steps[..plen]);
                        for k in 0..plen {
                            let ch = steps[k].ch;
                            if !has_fg {
                                zh_run.push(ch);
                            }
                            let l = if k == 0 { left_zh } else { Some(steps[k - 1].ch) };
                            let r = if k + 1 == plen { right_zh } else { Some(steps[k + 1].ch) };
                            let iso = iso_pen(l, ch, r);
                            if exempt_iso { entity_iso_exemption += iso; } else { adj_score -= iso; }
                        }
                    }
                    _ => {
                        if is_zh_span_kind(edge.kind) {
                            let ch = edge.surface.chars().next().unwrap_or('\0');
                            if has_fg {
                                adj_score -= lm.char_isolation_penalty_5g(ch, left_zh, right_zh);
                            } else if is_cjk_char(ch) {
                                zh_run.push(ch);
                                adj_score -= lm.char_isolation_penalty_3g(left_zh, ch, right_zh, dict);
                            }
                        } else if !has_fg {
                            if zh_run.len() >= 3 {
                                adj_score += 0.65 * lm.nbest_partition_adjustment(zh_run, Some(pack_overlay));
                            }
                            zh_run.clear();
                        }
                    }
                }
            }
            if !has_fg && zh_run.len() >= 3 {
                adj_score += 0.65 * lm.nbest_partition_adjustment(zh_run, Some(pack_overlay));
            }
        }

        // Core Invariant #4: rolling 96-char Cache-LM bonus isolated inside `user_score`.
        let mut cache_bonus = 0.0_f64;
        if !committed_history.is_empty() && !ctx_bigrams.is_empty() {
            let (mut prev_cjk, mut first_hit, mut hits) = (None, None, 0usize);
            let mut push_ch = |ch: char| -> bool {
                if is_cjk_char(ch) {
                    if let Some(p) = prev_cjk {
                        let pair = (p, ch);
                        if ctx_bigrams.contains(&pair) {
                            match first_hit {
                                None => {
                                    first_hit = Some(pair);
                                    hits = 1;
                                }
                                Some(prev_hit) if prev_hit != pair => {
                                    hits = 2;
                                    return true;
                                }
                                _ => {}
                            }
                        }
                    }
                    prev_cjk = Some(ch);
                } else {
                    prev_cjk = None;
                }
                false
            };
            'cache_scan: for n in chain_buf.iter() {
                let edge = edge_for_node(n, edges_by_start, tail_edges_by_start);
                if edge.kind == SpanKind::IncompleteTail {
                    push_ch('\0');
                    continue;
                }
                match &edge.payload {
                    EdgePayload::Zh { ch, .. } => {
                        if push_ch(*ch) { break 'cache_scan; }
                    }
                    EdgePayload::ZhCompound2 { c1, c2, .. } => {
                        if push_ch(*c1) || push_ch(*c2) { break 'cache_scan; }
                    }
                    EdgePayload::ZhPhrase { steps, len, .. } => {
                        for st in &steps[..(*len as usize)] {
                            if push_ch(st.ch) { break 'cache_scan; }
                        }
                    }
                    _ => {
                        for ch in edge.surface.chars() {
                            if push_ch(ch) { break 'cache_scan; }
                        }
                    }
                }
            }
            if hits > 0 {
                cache_bonus = (1.05 * hits as f64).min(2.00);
                adj_score += cache_bonus;
            }
        }
        let mut extra_user_score = 0.0_f64;
        if env.config.enable_user_learning {
            // 1. P0-2: Standalone top-up (ONLY when `chain_buf.len() == 1` and confirmed personal entity).
            if chain_buf.len() == 1 {
                let single_edge = edge_for_node(&chain_buf[0], edges_by_start, tail_edges_by_start);
                if let EdgePayload::ZhPhrase { steps, len, standalone_topup, is_personal_entity: true, is_draft: false, .. } = &single_edge.payload {
                    if *standalone_topup > 0.0
                        && !has_unlocked_nin_step(env.scheme, &single_edge.raw_code, &steps[..(*len as usize)])
                    {
                        adj_score += *standalone_topup;
                        extra_user_score += *standalone_topup;
                    }
                }
            }

            // 2. P0-1 (B1 fix): Standalone terminal multi-char negative feedback (applies full penalty
            // to standalone known words whose DP penalty was 0.0, and tops up non-known fragments from -1.8 to -3.5).
            if let Some(tails) = env.reject_tail_max_len {
                let standalone_neg = eval_terminal_standalone_multichar_reject(
                    env, tails, chain_buf, edges_by_start, tail_edges_by_start,
                );
                if standalone_neg < 0.0 {
                    adj_score += standalone_neg;
                    extra_user_score += standalone_neg;
                }
            }

            // 3. P0-2 (B8 fix): Three-ledger separation — cap cumulative positive known-word / habit /
            // bigram preference to `<= 3.0` nats independently of negative rejection penalties, Cache-LM,
            // and OOV compensation (never gated on net `node.cum_user_score > 3.0`), dual-subtracting
            // `excess` from BOTH `adj_score` and `user_score` so Stage-2 static channel score is invariant.
            if env.store.has_learning_state() && (chain_buf.len() >= 2 || node.span_count >= 4) {
                let known_pref = compute_chain_known_habit_pref_sum(
                    env, chain_buf, &arena, edges_by_start, tail_edges_by_start, history_last_cjk,
                );
                if known_pref > 3.0 {
                    let excess = known_pref - 3.0;
                    adj_score -= excess;
                    extra_user_score -= excess;
                }
            }
        }
        let user_score: f64 = node.cum_user_score + cache_bonus + entity_iso_exemption + extra_user_score;
        scored_finals.push(ScoredFinal { adj_score, eos_pure_lm, user_score, node_idx: idx });
    }

    scored_finals.sort_unstable_by(|a, b| b.adj_score.total_cmp(&a.adj_score).then_with(|| a.node_idx.cmp(&b.node_idx)));

    let materialize_cap = if return_all_finals { final_beam_width } else { max_returned_cands };
    let mut seen_rendered: HashSet<String> = if materialize_cap > 16 {
        HashSet::with_capacity(materialize_cap * 2)
    } else {
        HashSet::new()
    };
    let mut mat_fg_ctx_storage = [(NO_NODE, ResolvedFgCtx::default()); 64];
    let mut mat_fg_ctx_cache = (has_fg && !fast_preedit).then_some(&mut mat_fg_ctx_storage);
    let mut unique_hyps: Vec<BeamHyp> = Vec::with_capacity(materialize_cap);
    let check_overrides = env.store.has_candidate_overrides();
    for &sf in scored_finals.iter() {
        collect_node_chain(&final_nodes[sf.node_idx], &arena, chain_buf);
        render_chain_into(chain_buf, edges_by_start, tail_edges_by_start, config.pangu_spacing, render_buf);
        let is_new = if materialize_cap <= 16 {
            !unique_hyps.iter().any(|h| h.rendered.as_str() == render_buf.as_str())
        } else {
            !seen_rendered.contains(render_buf.as_str())
        };
        if is_new {
            let rendered = render_buf.clone();
            let (spans, span_meta, pure_lm1_score) = materialize_spans(
                env, sf.eos_pure_lm, chain_buf, &arena, edges_by_start, tail_edges_by_start,
                history_last_cjk, prob_cache.as_deref_mut(), mat_fg_ctx_cache.as_deref_mut(),
            );
            // Exclude hidden hypotheses BEFORE consuming `materialize_cap` so eligible
            // alternatives refill the pool instead of being starved by high-scoring hidden paths.
            if check_overrides
                && is_spans_hidden_canon(env.store, env.scheme, full_dual_code, &rendered, &spans, config.pangu_spacing)
            {
                continue;
            }
            if materialize_cap > 16 {
                seen_rendered.insert(rendered.clone());
            }
            let is_full_confirmed_personal_entity = chain_buf.len() == 1 && {
                let single_edge = edge_for_node(&chain_buf[0], edges_by_start, tail_edges_by_start);
                matches!(
                    &single_edge.payload,
                    EdgePayload::ZhPhrase { steps, len, is_personal_entity: true, is_draft: false, .. }
                        if !has_unlocked_nin_step(env.scheme, &single_edge.raw_code, &steps[..(*len as usize)])
                )
            };
            let mut confirmed_oov_span_ranges: Vec<(usize, usize)> = Vec::new();
            let mut confirmed2_entity_span_ranges: Vec<(usize, usize)> = Vec::new();
            if env.config.enable_user_learning {
                let mut sp_cursor = 0usize;
                for n in chain_buf.iter() {
                    let edge = edge_for_node(n, edges_by_start, tail_edges_by_start);
                    match &edge.payload {
                        EdgePayload::ZhCompound2 { .. } => sp_cursor += 2,
                        EdgePayload::ZhPhrase {
                            steps,
                            len,
                            is_personal_entity,
                            is_draft,
                            is_known_phrase,
                            confirmations,
                            ..
                        } => {
                            let plen = *len as usize;
                            if *is_personal_entity
                                && !*is_draft
                                && *confirmations >= 2
                                && plen >= 2
                                && !has_unlocked_nin_step(env.scheme, &edge.raw_code, &steps[..plen])
                            {
                                let range = (sp_cursor, sp_cursor + plen);
                                confirmed2_entity_span_ranges.push(range);
                                if !*is_known_phrase
                                    && steps[..plen].iter().all(|st| is_cjk_char(st.ch))
                                {
                                    confirmed_oov_span_ranges.push(range);
                                }
                            }
                            sp_cursor += plen;
                        }
                        _ => sp_cursor += 1,
                    }
                }
            }
            unique_hyps.push(BeamHyp {
                score: sf.adj_score,
                stage1_score: sf.adj_score,
                pure_lm1_score,
                user_score: sf.user_score,
                rendered,
                spans,
                span_meta,
                is_full_confirmed_personal_entity,
                is_regime_fallback: false,
                confirmed_oov_span_ranges,
                confirmed2_entity_span_ranges,
            });
            if unique_hyps.len() >= materialize_cap {
                break;
            }
        }
    }

    let dp_snapshot = capture_prefix_snapshot.then_some((arena, dp_ranges));
    (unique_hyps, dp_snapshot)
}

fn collect_standalone_draft_hyps(
    env: &DecodeEnv<'_>,
    keys: &str,
    total_keys: usize,
    committed_history: &str,
    mut prob_cache: Option<&mut FivegramProbCache>,
) -> Vec<BeamHyp> {
    let ent_key = scheme_code_key(env.scheme, keys);
    let drafts = env.store.lookup_draft_phrases(&ent_key);
    if drafts.is_empty() {
        return Vec::new();
    }
    let has_fg = env.has_fg();
    let draft_env = DecodeEnv { two_code_pass: true, ..*env };
    let mut local_start_edges: Vec<CandidateEdge> = Vec::with_capacity(drafts.len());
    let has_overrides = draft_env.store.has_candidate_overrides();
    for entry in drafts {
        if has_overrides {
            let canon = crate::filter::traditional_to_simplified_cow(&entry.surface);
            let pinned = draft_env.store.is_candidate_pinned(draft_env.scheme, keys, canon.as_ref());
            if !pinned
                && (draft_env.store.is_candidate_hidden(draft_env.scheme, keys, canon.as_ref())
                    || (draft_env.is_mohu_zrm()
                        && canon.chars().count() >= 2
                        && draft_env.store.contains_global_mohu_hide(canon.as_ref())))
            {
                continue;
            }
        }
        let chars: Vec<char> = entry.surface.chars().collect();
        let plen = chars.len();
        if !(2..=6).contains(&plen) {
            continue;
        }
        let Some(steps) = align_personal_entity_steps(
            keys, &chars, draft_env.dict, total_keys, true, has_fg, draft_env.lm, draft_env.config, false,
        ) else {
            continue;
        };
        if has_unlocked_nin_step(draft_env.scheme, keys, &steps[..plen]) {
            continue;
        }
        // P1-4: Suppress standalone 1-hit drafts that conflict with any active hard amend anchor.
        if !env.extras.amend_constraints.is_empty() {
            let mut single_buf = [0u8; 4];
            let satisfies_all = env.extras.amend_constraints.iter().all(|c| {
                steps[..plen].iter().any(|st| {
                    usize::from(st.code_start) == c.raw_start
                        && usize::from(st.code_end) == c.raw_end
                        && match &c.kind {
                            ConstraintKind::ExactSurface { surface } => {
                                st.ch.encode_utf8(&mut single_buf) == surface.as_str()
                            }
                            ConstraintKind::AuxPrefix { aux_keys, allow_rare } => {
                                let sub_code = &keys[usize::from(st.code_start)..usize::from(st.code_end)];
                                let mut full_code = String::with_capacity(sub_code.len() + aux_keys.len());
                                full_code.push_str(sub_code);
                                full_code.push_str(aux_keys);
                                let mut buf = Vec::new();
                                draft_env.dict.active_entries_into(&full_code, false, &mut buf);
                                buf.iter().any(|e| {
                                    e.ch == st.ch && (*allow_rare || draft_env.dict.is_active_amend_entry(e))
                                })
                            }
                        }
                })
            });
            if !satisfies_all {
                continue;
            }
        }
        let is_known_phrase = draft_env.lm.is_partitionable_known_phrase(&chars, Some(draft_env.pack_overlay));
        local_start_edges.push(CandidateEdge::new(
            0, total_keys, keys, entry.surface,
            steps[0].kind, steps[0].dict_rank as usize,
            0.0, None,
            EdgePayload::ZhPhrase {
                steps: Box::new(steps),
                len: plen as u8,
                entity_user_boost: 0.0,
                standalone_topup: 0.0,
                is_personal_entity: true,
                is_draft: true,
                is_known_phrase,
                confirmations: 0,
            },
        ));
    }
    if local_start_edges.is_empty() {
        return Vec::new();
    }
    let draft_edges_by_start = [local_start_edges];
    let empty_tails: [Vec<CandidateEdge>; 1] = [Vec::new()];

    let (seed_tokens, seed_tail, seed_tail_len) = seed_context_from_history(committed_history);
    let history_last_cjk = trailing_clause_cjk(committed_history);
    let mut init_fg = [0u32; 4];
    let init_fg_len: u8 = if seed_tail_len == 0 {
        init_fg[0] = BOS_CP;
        1
    } else {
        let st = seed_tail_len as usize;
        let fg_take = st.min(4);
        let fg_start = st - fg_take;
        let off = usize::from(fg_take < 4 && seed_tokens[0] == ContextToken::Bos);
        if off == 1 {
            init_fg[0] = BOS_CP;
        }
        for i in 0..fg_take {
            init_fg[off + i] = seed_tail[fg_start + i] as u32;
        }
        (fg_take + off) as u8
    };
    let root = ArenaNode {
        score: 0.0,
        path_hash: PATH_HASH_INIT,
        tokens_packed: pack_state_k0(seed_tokens),
        cum_user_score: 0.0,
        zh_tail: seed_tail,
        fg_hist: init_fg,
        prev_node: NO_NODE,
        edge_pos: NO_EDGE_POS,
        edge_idx: 0,
        span_count: 0,
        zh_tail_len: seed_tail_len,
        fg_flags: pack_fg_flags(init_fg_len, false, false),
    };
    let arena = [root];
    let root_fg_ctx = has_fg
        .then(|| draft_env.lm.resolve_fivegram_ctx(&root.fg_hist[..root.fg_hist_len() as usize]))
        .flatten();
    let root_zh_tail = (root.zh_tail_len > 0)
        .then(|| draft_env.lm.resolve_zh_tail(&root.zh_tail[..root.zh_tail_len as usize]));
    let mut ctx_bigrams: HashSet<(char, char), BuildHasherDefault<BeamHasher>> = HashSet::default();
    if !committed_history.is_empty() {
        populate_context_cache_bigrams(committed_history, &mut ctx_bigrams);
    }

    let mut out = Vec::with_capacity(draft_edges_by_start[0].len());
    for (edge_idx, edge) in draft_edges_by_start[0].iter().enumerate() {
        let node = extend_node(
            &draft_env, &arena[0], 0, 0, edge_idx as u16, false, edge,
            &arena, &draft_edges_by_start, &empty_tails,
            history_last_cjk, root_fg_ctx.as_ref(), root_zh_tail.as_ref(), prob_cache.as_deref_mut(),
        );
        let chain = [node];
        let mut adj_score = node.score;
        let mut eos_pure_lm = 0.0_f64;
        let last_zh_ch = state_k0_last_zh_char(node.tokens_packed);
        if has_fg {
            let fg_len = node.fg_hist_len();
            if last_zh_ch.is_some() && fg_len > 0 && (node.span_count >= 2 || !committed_history.is_empty()) {
                let h_slice = &node.fg_hist[..fg_len as usize];
                let eos_lp = match prob_cache.as_deref_mut() {
                    Some(pc) => draft_env.lm.eos_ln_prob_5g_cached(h_slice, pc),
                    None => draft_env.lm.eos_ln_prob_5g(h_slice),
                };
                eos_pure_lm = 0.65 * eos_lp;
                adj_score += eos_pure_lm;
            }
        } else if node.span_count >= 2 {
            if let Some(last_ch) = last_zh_ch {
                eos_pure_lm = 0.45 * draft_env.lm.eos_ln_prob_3g(last_ch, draft_env.dict);
                adj_score += eos_pure_lm;
            }
        }
        if let EdgePayload::ZhPhrase { steps, len, .. } = &edge.payload {
            let plen = *len as usize;
            let mut zh_run = Vec::with_capacity(plen);
            for k in 0..plen {
                let ch = steps[k].ch;
                if !has_fg { zh_run.push(ch); }
                let l = (k > 0).then(|| steps[k - 1].ch);
                let r = (k + 1 < plen).then(|| steps[k + 1].ch);
                let iso = if has_fg {
                    draft_env.lm.char_isolation_penalty_5g(ch, l, r)
                } else {
                    draft_env.lm.char_isolation_penalty_3g(l, ch, r, draft_env.dict)
                };
                adj_score -= iso;
            }
            if !has_fg && zh_run.len() >= 3 {
                adj_score += 0.65 * draft_env.lm.nbest_partition_adjustment(&zh_run, Some(draft_env.pack_overlay));
            }
        }
        let mut cache_bonus = 0.0_f64;
        if !ctx_bigrams.is_empty() {
            if let EdgePayload::ZhPhrase { steps, len, .. } = &edge.payload {
                let (mut prev_cjk, mut first_hit, mut hits) = (None, None, 0usize);
                for st in &steps[..(*len as usize)] {
                    if is_cjk_char(st.ch) {
                        if let Some(p) = prev_cjk {
                            let pair = (p, st.ch);
                            if ctx_bigrams.contains(&pair) {
                                match first_hit {
                                    None => { first_hit = Some(pair); hits = 1; }
                                    Some(prev) if prev != pair => { hits = 2; break; }
                                    _ => {}
                                }
                            }
                        }
                        prev_cjk = Some(st.ch);
                    } else {
                        prev_cjk = None;
                    }
                }
                if hits > 0 {
                    cache_bonus = (1.05 * hits as f64).min(2.00);
                    adj_score += cache_bonus;
                }
            }
        }
        let mut extra_user = 0.0_f64;
        if let Some(tails) = draft_env.reject_tail_max_len {
            let standalone_neg = eval_terminal_standalone_multichar_reject(
                &draft_env, tails, &chain, &draft_edges_by_start, &empty_tails,
            );
            if standalone_neg < 0.0 {
                adj_score += standalone_neg;
                extra_user += standalone_neg;
            }
        }
        let user_score = node.cum_user_score + cache_bonus + extra_user;
        let (spans, span_meta, pure_lm1_score) = materialize_spans(
            &draft_env, eos_pure_lm, &chain, &arena, &draft_edges_by_start, &empty_tails,
            history_last_cjk, prob_cache.as_deref_mut(), None,
        );
        out.push(BeamHyp {
            score: adj_score,
            stage1_score: adj_score,
            pure_lm1_score,
            user_score,
            rendered: edge.surface.as_str().to_string(),
            spans,
            span_meta,
            ..BeamHyp::default()
        });
    }
    out
}

fn collect_node_chain(end_node: &ArenaNode, arena: &[ArenaNode], out: &mut Vec<ArenaNode>) {
    out.clear();
    let mut cur = *end_node;
    while cur.edge_pos != NO_EDGE_POS {
        out.push(cur);
        if cur.prev_node == NO_NODE {
            break;
        }
        cur = arena[cur.prev_node as usize];
    }
    out.reverse();
}

#[inline]
fn resolve_prev_cjk(prev1: ContextToken, pos: usize, history_last_cjk: Option<char>) -> Option<char> {
    match prev1 {
        ContextToken::Zh(c) => Some(c),
        _ if pos == 0 => history_last_cjk,
        _ => None,
    }
}

struct ZhStepEval {
    lm_score: f64,
    pure_lm: f64,
    cs_delta: f64,
    user_delta: f64,
    total_span_score: f64,
    matched_word_w: f32,
    matched_order: u8,
    hist_depth: u8,
    next_tokens: [ContextToken; 2],
    next_tail: [char; 5],
    next_tail_len: u8,
    next_fg: [u32; 4],
    next_fg_len: u8,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_zh_step(
    env: &DecodeEnv<'_>,
    ch: char,
    raw_code: &str,
    surface: &str,
    tier_delta: f64,
    rank_penalty: f64,
    tokens: [ContextToken; 2],
    zh_tail: &[char; 5],
    zh_tail_len: u8,
    fg_hist: &[u32; 4],
    fg_hist_len: u8,
    prev_cjk: Option<char>,
    fg_ctx: Option<&ResolvedFgCtx>,
    zh_tail_resolved: Option<&ResolvedZhTail>,
    prob_cache: Option<&mut FivegramProbCache>,
) -> ZhStepEval {
    let (prev2, prev1) = (tokens[0], tokens[1]);
    let overlay_opt = (!env.pack_overlay.zh_phrases_short.is_empty()).then_some(env.pack_overlay);
    let bd = if env.has_fg() {
        let h_slice = &fg_hist[..fg_hist_len as usize];
        match (fg_ctx, zh_tail_resolved, prob_cache) {
            (Some(ctx), Some(tail), Some(pc)) => env.lm.score_zh_5g_cached_with_ctx_and_tail_detailed(
                ch, ctx, tail, true, overlay_opt, pc,
            ),
            (Some(ctx), Some(tail), None) => env.lm.score_zh_5g_with_ctx_and_tail_detailed(
                ch, ctx, tail, true, overlay_opt,
            ),
            (Some(ctx), None, Some(pc)) => env.lm.score_zh_5g_cached_with_ctx_detailed(
                ch, ctx, zh_tail, zh_tail_len, true, overlay_opt, pc,
            ),
            (Some(ctx), None, None) => env.lm.score_zh_5g_with_ctx_detailed(
                ch, ctx, zh_tail, zh_tail_len, true, overlay_opt,
            ),
            (None, Some(tail), Some(pc)) => env.lm.score_zh_5g_cached_detailed_with_resolved_tail(
                ch, h_slice, tail, true, overlay_opt, pc,
            ),
            (None, Some(tail), None) => env.lm.score_zh_5g_detailed_with_resolved_tail(
                ch, h_slice, tail, true, overlay_opt,
            ),
            (None, None, Some(pc)) => env.lm.score_zh_5g_cached_detailed(
                ch, h_slice, zh_tail, zh_tail_len, true, overlay_opt, pc,
            ),
            (None, None, None) => env.lm.score_zh_5g_detailed(
                ch, h_slice, zh_tail, zh_tail_len, true, overlay_opt,
            ),
        }
    } else if let Some(tail) = zh_tail_resolved {
        env.lm.score_zh_char_detailed_with_resolved_tail(ch, prev2, prev1, tail, env.dict, overlay_opt)
    } else {
        env.lm.score_zh_char_detailed(ch, prev2, prev1, zh_tail, zh_tail_len, env.dict, overlay_opt)
    };
    let lm_score = bd.total;
    let cs_delta = env.lm.cross_right_bonus(prev1, ch);
    let user_delta = if env.has_user_signals {
        // B8: cap positive persistent habit + bigram preference to <= 1.0 nats per DP step
        // (preserving full negative rejection penalties and live-context entity bonuses).
        let persistent_pref = (env.habit_delta(prev_cjk, raw_code, surface)
            + env.bigram_habit_delta(prev_cjk, ch))
            .min(1.0);
        let raw_user = persistent_pref
            + env.extras.span_bonus(surface)
            + env.extras.zh_tail_entity_bonus(zh_tail, zh_tail_len, ch);
        clamp_jx_user(env.scheme, ch, raw_code, raw_user)
    } else {
        0.0
    };
    let total_span_score = lm_score + tier_delta + rank_penalty + cs_delta + env.char_rew() + user_delta;
    let (next_tail, next_tail_len) = push_ring(zh_tail, zh_tail_len, ch);
    let (next_fg, next_fg_len) = push_ring(fg_hist, fg_hist_len, ch as u32);
    ZhStepEval {
        lm_score, pure_lm: bd.ngram_ln_prob, cs_delta, user_delta, total_span_score,
        matched_word_w: bd.matched_word_w as f32, matched_order: bd.matched_order, hist_depth: bd.hist_depth,
        next_tokens: [prev1, ContextToken::Zh(ch)], next_tail, next_tail_len, next_fg, next_fg_len,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_compound2_steps(
    env: &DecodeEnv<'_>,
    raw_code: &str,
    c1: char,
    td1: f64,
    rp1: f64,
    c2: char,
    td2: f64,
    rp2: f64,
    prev_hyp: &ArenaNode,
    pos: usize,
    history_last_cjk: Option<char>,
    fg_ctx: Option<&ResolvedFgCtx>,
    zh_tail_resolved: Option<&ResolvedZhTail>,
    mut prob_cache: Option<&mut FivegramProbCache>,
) -> (ZhStepEval, ZhStepEval) {
    let prev_tokens = unpack_state_k0(prev_hyp.tokens_packed);
    let prev_cjk = resolve_prev_cjk(prev_tokens[1], pos, history_last_cjk);
    let (mut b1, mut b2) = ([0u8; 4], [0u8; 4]);
    let (s1, s2) = if env.has_user_signals {
        (c1.encode_utf8(&mut b1) as &str, c2.encode_utf8(&mut b2) as &str)
    } else {
        ("", "")
    };
    let step1 = eval_zh_step(
        env, c1, &raw_code[0..2], s1, td1, rp1, prev_tokens,
        &prev_hyp.zh_tail, prev_hyp.zh_tail_len, &prev_hyp.fg_hist, prev_hyp.fg_hist_len(), prev_cjk,
        fg_ctx, zh_tail_resolved, prob_cache.as_deref_mut(),
    );
    let step2 = eval_zh_step(
        env, c2, &raw_code[2..4], s2, td2, rp2, step1.next_tokens,
        &step1.next_tail, step1.next_tail_len, &step1.next_fg, step1.next_fg_len, Some(c1),
        None, None, prob_cache,
    );
    (step1, step2)
}

#[inline]
fn query_multichar_reject_penalty_buf(
    env: &DecodeEnv<'_>,
    chars: &[char],
    codes: &[&str],
) -> f64 {
    let mut surf_buf = [0u8; 24];
    let mut slen = 0usize;
    for &ch in chars {
        let enc = ch.encode_utf8(&mut surf_buf[slen..]);
        slen += enc.len();
    }
    let surf_str = match std::str::from_utf8(&surf_buf[..slen]) {
        Ok(s) => s,
        Err(_) => return 0.0,
    };

    let mut key_buf = [0u8; 64];
    let mut klen = 0usize;
    if env.scheme == InputScheme::MohuZrm {
        let p = b"mohu_zrm:";
        key_buf[..p.len()].copy_from_slice(p);
        klen = p.len();
    }
    for &sub in codes {
        let b = sub.as_bytes();
        if klen + b.len() > key_buf.len() {
            return 0.0;
        }
        key_buf[klen..klen + b.len()].copy_from_slice(b);
        klen += b.len();
    }
    let key_str = match std::str::from_utf8(&key_buf[..klen]) {
        Ok(s) => s,
        Err(_) => return 0.0,
    };
    let hl = env.config.habit_half_life_ticks;
    // M6: exact rejection key lookup only — bare-code rejections never leak into explicit longer codes.
    env.store.paired_rejection_penalty_only_with_half_life_ticks(key_str, surf_str, hl)
}

/// P0-1 (B1 fix): Tail-char gated DP backtracking for pure-negative multi-char CJK `paired_correction`.
/// Runs only when `env.reject_tail_max_len` contains `cur_ch`; applies `0.0` in DP to known dictionary
/// phrases (`is_partitionable_known_phrase`) and clamps non-known fragments to `[-1.8, 0.0]`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_dp_multichar_reject_penalty(
    env: &DecodeEnv<'_>,
    cur_ch: char,
    cur_code: &str,
    inline_prev: &[(char, &str)],
    prev_node_idx: u32,
    arena: &[ArenaNode],
    edges_by_start: &[Vec<CandidateEdge>],
    tail_edges_by_start: &[Vec<CandidateEdge>],
) -> f64 {
    let Some(tails) = env.reject_tail_max_len else {
        return 0.0;
    };
    let Some(&max_len_u8) = tails.get(&cur_ch) else {
        return 0.0;
    };
    let max_len = (max_len_u8 as usize).clamp(2, 6);

    // Collect up to `max_len` (char, sub_code) entries in reverse order (index 0 = current char).
    let mut rev_chars = ['\0'; 6];
    let mut rev_codes = [""; 6];
    rev_chars[0] = cur_ch;
    rev_codes[0] = cur_code;
    let mut collected = 1usize;

    for &(ch, code) in inline_prev.iter().rev() {
        if collected >= max_len {
            break;
        }
        rev_chars[collected] = ch;
        rev_codes[collected] = code;
        collected += 1;
    }

    let mut walk_idx = prev_node_idx;
    while collected < max_len && walk_idx != NO_NODE {
        let node = &arena[walk_idx as usize];
        if node.edge_pos == NO_EDGE_POS {
            break;
        }
        let edge = edge_for_node(node, edges_by_start, tail_edges_by_start);
        match &edge.payload {
            EdgePayload::Zh { ch, .. } => {
                rev_chars[collected] = *ch;
                rev_codes[collected] = edge.raw_code.as_str();
                collected += 1;
            }
            EdgePayload::ZhCompound2 { c1, c2, .. } => {
                rev_chars[collected] = *c2;
                rev_codes[collected] = &edge.raw_code[2..4];
                collected += 1;
                if collected < max_len {
                    rev_chars[collected] = *c1;
                    rev_codes[collected] = &edge.raw_code[0..2];
                    collected += 1;
                }
            }
            EdgePayload::ZhPhrase { steps, len, .. } => {
                for st in steps[..(*len as usize)].iter().rev() {
                    if collected >= max_len {
                        break;
                    }
                    rev_chars[collected] = st.ch;
                    rev_codes[collected] = &edge.raw_code[st.code_start as usize..st.code_end as usize];
                    collected += 1;
                }
            }
            _ => break,
        }
        walk_idx = node.prev_node;
    }

    if collected < 2 {
        return 0.0;
    }

    let mut fwd_chars = ['\0'; 6];
    let mut fwd_codes = [""; 6];
    let mut best_pen = 0.0_f64;
    for len in 2..=collected {
        for i in 0..len {
            fwd_chars[i] = rev_chars[len - 1 - i];
            fwd_codes[i] = rev_codes[len - 1 - i];
        }
        // Known dictionary phrases get 0.0 DP penalty (applied only at standalone terminal!).
        if env.lm.is_partitionable_known_phrase(&fwd_chars[..len], Some(env.pack_overlay)) {
            continue;
        }
        let raw_pen = query_multichar_reject_penalty_buf(env, &fwd_chars[..len], &fwd_codes[..len]);
        if raw_pen < 0.0 {
            let dp_pen = (env.config.user_learning_scale * raw_pen).clamp(-1.8, 0.0);
            best_pen = best_pen.min(dp_pen);
        }
    }
    best_pen
}

fn eval_terminal_standalone_multichar_reject(
    env: &DecodeEnv<'_>,
    tails: &HashMap<char, u8>,
    chain: &[ArenaNode],
    edges_by_start: &[Vec<CandidateEdge>],
    tail_edges_by_start: &[Vec<CandidateEdge>],
) -> f64 {
    let mut chars = ['\0'; 6];
    let mut codes = [""; 6];
    let mut n = 0usize;
    for node in chain {
        let edge = edge_for_node(node, edges_by_start, tail_edges_by_start);
        match &edge.payload {
            EdgePayload::Zh { ch, .. } => {
                if n >= 6 { return 0.0; }
                chars[n] = *ch;
                codes[n] = edge.raw_code.as_str();
                n += 1;
            }
            EdgePayload::ZhCompound2 { c1, c2, .. } => {
                if n + 2 > 6 { return 0.0; }
                chars[n] = *c1;
                codes[n] = &edge.raw_code[0..2];
                chars[n + 1] = *c2;
                codes[n + 1] = &edge.raw_code[2..4];
                n += 2;
            }
            EdgePayload::ZhPhrase { steps, len, .. } => {
                let plen = *len as usize;
                if n + plen > 6 { return 0.0; }
                for st in &steps[..plen] {
                    chars[n] = st.ch;
                    codes[n] = &edge.raw_code[st.code_start as usize..st.code_end as usize];
                    n += 1;
                }
            }
            _ => return 0.0,
        }
    }
    if n < 2 {
        return 0.0;
    }
    let Some(&max_len) = tails.get(&chars[n - 1]) else {
        return 0.0;
    };
    if (max_len as usize) < n {
        return 0.0;
    }
    let raw_pen = query_multichar_reject_penalty_buf(env, &chars[..n], &codes[..n]);
    if raw_pen >= 0.0 {
        return 0.0;
    }
    let full_pen = (env.config.user_learning_scale * raw_pen).clamp(-3.5, 0.0);
    if env.lm.is_partitionable_known_phrase(&chars[..n], Some(env.pack_overlay)) {
        full_pen
    } else {
        let already_applied = (env.config.user_learning_scale * raw_pen).clamp(-1.8, 0.0);
        (full_pen - already_applied).min(0.0)
    }
}

fn compute_chain_known_habit_pref_sum(
    env: &DecodeEnv<'_>,
    chain: &[ArenaNode],
    arena: &[ArenaNode],
    edges_by_start: &[Vec<CandidateEdge>],
    tail_edges_by_start: &[Vec<CandidateEdge>],
    history_last_cjk: Option<char>,
) -> f64 {
    let mut sum = 0.0_f64;
    let mut c1_buf = [0u8; 4];
    let mut c2_buf = [0u8; 4];
    for node in chain {
        let edge = edge_for_node(node, edges_by_start, tail_edges_by_start);
        let prev_hyp = &arena[node.prev_node as usize];
        let prev_tokens = unpack_state_k0(prev_hyp.tokens_packed);
        let prev_cjk = resolve_prev_cjk(prev_tokens[1], node.edge_pos as usize, history_last_cjk);
        match &edge.payload {
            EdgePayload::Zh { ch, .. } => {
                let raw = (env.habit_delta(prev_cjk, &edge.raw_code, &edge.surface)
                    + env.bigram_habit_delta(prev_cjk, *ch))
                    .min(1.0);
                let u = clamp_jx_user(env.scheme, *ch, &edge.raw_code, raw);
                if u > 0.0 { sum += u; }
            }
            EdgePayload::ZhCompound2 { c1, c2, .. } => {
                let s1 = c1.encode_utf8(&mut c1_buf);
                let s2 = c2.encode_utf8(&mut c2_buf);
                let u1 = clamp_jx_user(
                    env.scheme,
                    *c1,
                    &edge.raw_code[0..2],
                    (env.habit_delta(prev_cjk, &edge.raw_code[0..2], s1) + env.bigram_habit_delta(prev_cjk, *c1)).min(1.0),
                );
                let u2 = clamp_jx_user(
                    env.scheme,
                    *c2,
                    &edge.raw_code[2..4],
                    (env.habit_delta(Some(*c1), &edge.raw_code[2..4], s2) + env.bigram_habit_delta(Some(*c1), *c2)).min(1.0),
                );
                if u1 > 0.0 { sum += u1; }
                if u2 > 0.0 { sum += u2; }
            }
            EdgePayload::ZhPhrase { steps, len, entity_user_boost, is_personal_entity, is_draft, is_known_phrase, .. } => {
                let plen = *len as usize;
                let has_unlocked_nin = has_unlocked_nin_step(env.scheme, &edge.raw_code, &steps[..plen]);
                if !has_unlocked_nin {
                    // R-M6: Only drafts and static known phrases draw from the 3.0-nat known-word
                    // preference ledger; confirmed true OOV entities (including 2-char OOV) stay outside.
                    if *is_personal_entity && (*is_draft || *is_known_phrase) && *entity_user_boost > 0.0 {
                        sum += *entity_user_boost;
                    }
                    let mut cur_prev = prev_cjk;
                    for (idx, st) in steps[..plen].iter().enumerate() {
                        if !(*is_personal_entity && idx > 0) {
                            let s = st.ch.encode_utf8(&mut c1_buf);
                            let sub_code = &edge.raw_code[st.code_start as usize..st.code_end as usize];
                            let u = clamp_jx_user(
                                env.scheme,
                                st.ch,
                                sub_code,
                                (env.habit_delta(cur_prev, sub_code, s) + env.bigram_habit_delta(cur_prev, st.ch)).min(1.0),
                            );
                            if u > 0.0 { sum += u; }
                        }
                        cur_prev = Some(st.ch);
                    }
                }
            }
            EdgePayload::En { .. } => {
                let u = env.habit_delta(prev_cjk, &edge.raw_code, &edge.surface).min(1.0);
                if u > 0.0 { sum += u; }
            }
            EdgePayload::Phrase { .. } => {
                let mut u = env.habit_delta(prev_cjk, &edge.raw_code, &edge.surface);
                if edge.surface.chars().count() == 1 {
                    if let Some(c) = edge.surface.chars().next().filter(|&c| is_cjk_char(c)) {
                        u += env.bigram_habit_delta(prev_cjk, c);
                    }
                }
                let u = u.min(1.0);
                if u > 0.0 { sum += u; }
            }
            EdgePayload::Tail { .. } => {}
        }
    }
    sum
}

#[allow(clippy::too_many_arguments)]
fn eval_phrase_steps(
    env: &DecodeEnv<'_>,
    raw_code: &str,
    steps: &[ZhPhraseStep],
    entity_user_boost: f64,
    standalone_topup: f64,
    is_personal_entity: bool,
    is_draft: bool,
    is_known_phrase: bool,
    prev_hyp: &ArenaNode,
    prev_node_idx: u32,
    pos: usize,
    arena: &[ArenaNode],
    edges_by_start: &[Vec<CandidateEdge>],
    tail_edges_by_start: &[Vec<CandidateEdge>],
    history_last_cjk: Option<char>,
    fg_ctx: Option<&ResolvedFgCtx>,
    zh_tail_resolved: Option<&ResolvedZhTail>,
    mut prob_cache: Option<&mut FivegramProbCache>,
    mut on_step: impl FnMut(&ZhPhraseStep, &str, &str, &ZhStepEval, f64, f64),
) -> ([ContextToken; 2], [char; 5], u8, [u32; 4], u8) {
    let plen = steps.len();
    let mut cur_tokens = unpack_state_k0(prev_hyp.tokens_packed);
    let mut cur_tail = prev_hyp.zh_tail;
    let mut cur_tail_len = prev_hyp.zh_tail_len;
    let mut cur_fg = prev_hyp.fg_hist;
    let mut cur_fg_len = prev_hyp.fg_hist_len();
    let mut cur_prev_cjk = resolve_prev_cjk(cur_tokens[1], pos, history_last_cjk);
    let has_unlocked_nin = has_unlocked_nin_step(env.scheme, raw_code, steps);
    let mut nin_user_budget = if has_unlocked_nin { 0.0 } else { f64::INFINITY };
    let allow_oov_rescue = is_personal_entity && !is_draft && !is_known_phrase;
    let full_entity_strength = ((entity_user_boost + standalone_topup) / 1.80).clamp(0.0, 1.0);
    let mut inline_prev = [('\0', ""); 6];

    for (idx, step) in steps.iter().enumerate() {
        let mut s_buf = [0u8; 4];
        let s = step.ch.encode_utf8(&mut s_buf);
        let sub_code = &raw_code[step.code_start as usize..step.code_end as usize];
        let mut ev = eval_zh_step(
            env, step.ch, sub_code, s, step.tier_delta, step.rank_penalty,
            cur_tokens, &cur_tail, cur_tail_len, &cur_fg, cur_fg_len, cur_prev_cjk,
            if idx == 0 { fg_ctx } else { None },
            if idx == 0 { zh_tail_resolved } else { None },
            prob_cache.as_deref_mut(),
        );
        // P0-1 (B2 read-side defense): personal entity internal steps (`idx > 0`) do not stack
        // single-char `ctx_habits` or `user_bigrams` on top of entity boost.
        if is_personal_entity && idx > 0 && env.has_user_signals {
            let live_only = env.extras.span_bonus(s) + env.extras.zh_tail_entity_bonus(&cur_tail, cur_tail_len, step.ch);
            let clamped_live = clamp_jx_user(env.scheme, step.ch, sub_code, live_only);
            ev.total_span_score += clamped_live - ev.user_delta;
            ev.user_delta = clamped_live;
        }
        // P0-1 (B1 fix): apply tail-gated multi-char negative feedback identically on `ZhPhrase` paths.
        let neg_pen = eval_dp_multichar_reject_penalty(
            env, step.ch, sub_code, &inline_prev[..idx], prev_node_idx, arena, edges_by_start, tail_edges_by_start,
        );
        if neg_pen < 0.0 {
            ev.user_delta += neg_pen;
            ev.total_span_score += neg_pen;
        }
        inline_prev[idx] = (step.ch, sub_code);

        let oov_exemption = if allow_oov_rescue && env.has_fg() && ev.matched_word_w == 0.0 && env.lm.is_oov_or_ext_5g(step.ch) {
            4.5
        } else {
            0.0
        };
        let internal_oov_rescue = if allow_oov_rescue && plen >= 3 && idx > 0 && ev.matched_order <= 1 && full_entity_strength > 0.0 {
            (-2.0 - (ev.lm_score + oov_exemption)).clamp(0.0, 5.5) * full_entity_strength
        } else {
            0.0
        };
        let raw_extra_boost = oov_exemption + internal_oov_rescue + if idx + 1 == plen { entity_user_boost } else { 0.0 };
        let (capped_step_user, capped_extra_boost) = if has_unlocked_nin {
            let mut take_budget = |val: f64| {
                if val > 0.0 {
                    let allowed = val.min(nin_user_budget);
                    nin_user_budget = (nin_user_budget - allowed).max(0.0);
                    allowed
                } else {
                    val
                }
            };
            (take_budget(ev.user_delta), take_budget(raw_extra_boost))
        } else {
            (ev.user_delta, raw_extra_boost)
        };
        let step_total = ev.total_span_score + (capped_step_user - ev.user_delta) + capped_extra_boost;
        on_step(step, sub_code, s, &ev, capped_step_user + capped_extra_boost, step_total);
        (cur_tokens, cur_tail, cur_tail_len, cur_fg, cur_fg_len, cur_prev_cjk) =
            (ev.next_tokens, ev.next_tail, ev.next_tail_len, ev.next_fg, ev.next_fg_len, Some(step.ch));
    }
    (cur_tokens, cur_tail, cur_tail_len, cur_fg, cur_fg_len)
}

#[allow(clippy::too_many_arguments)]
fn extend_node(
    env: &DecodeEnv<'_>,
    hyp: &ArenaNode,
    pos: usize,
    prev_node: u32,
    edge_idx: u16,
    is_tail: bool,
    edge: &CandidateEdge,
    arena: &[ArenaNode],
    edges_by_start: &[Vec<CandidateEdge>],
    tail_edges_by_start: &[Vec<CandidateEdge>],
    history_last_cjk: Option<char>,
    fg_ctx: Option<&ResolvedFgCtx>,
    zh_tail_resolved: Option<&ResolvedZhTail>,
    prob_cache: Option<&mut FivegramProbCache>,
) -> ArenaNode {
    let prev_tokens = unpack_state_k0(hyp.tokens_packed);
    let (prev2, prev1) = (prev_tokens[0], prev_tokens[1]);
    let is_py_or_custom = matches!(edge.kind, SpanKind::PinyinLookup | SpanKind::CustomPhrase);
    let span_count = hyp.span_count.saturating_add(1);
    let prev_cjk = resolve_prev_cjk(prev1, pos, history_last_cjk);
    let prev_fg_len = hyp.fg_hist_len();

    match &edge.payload {
        EdgePayload::Zh { ch, tier_delta, rank_penalty, .. } => {
            let step = eval_zh_step(
                env, *ch, &edge.raw_code, &edge.surface, *tier_delta, *rank_penalty,
                prev_tokens, &hyp.zh_tail, hyp.zh_tail_len, &hyp.fg_hist, prev_fg_len, prev_cjk,
                fg_ctx, zh_tail_resolved, prob_cache,
            );
            let neg_pen = eval_dp_multichar_reject_penalty(
                env, *ch, &edge.raw_code, &[], prev_node, arena, edges_by_start, tail_edges_by_start,
            );
            ArenaNode {
                score: hyp.score + step.total_span_score + neg_pen,
                path_hash: hash_span_step_char(hyp.path_hash, *ch, edge.kind),
                tokens_packed: pack_state_k0(step.next_tokens),
                cum_user_score: hyp.cum_user_score + step.user_delta + neg_pen,
                zh_tail: step.next_tail,
                fg_hist: step.next_fg,
                prev_node,
                edge_pos: pos as u16,
                edge_idx,
                span_count,
                zh_tail_len: step.next_tail_len,
                fg_flags: pack_fg_flags(step.next_fg_len, is_tail, is_py_or_custom),
            }
        }
        EdgePayload::ZhCompound2 { c1, kind1, tier_delta1, rank_pen1, c2, kind2, tier_delta2, rank_pen2, .. } => {
            let (step1, step2) = eval_compound2_steps(
                env, &edge.raw_code, *c1, *tier_delta1, *rank_pen1, *c2, *tier_delta2, *rank_pen2,
                hyp, pos, history_last_cjk, fg_ctx, zh_tail_resolved, prob_cache,
            );
            let neg1 = eval_dp_multichar_reject_penalty(
                env, *c1, &edge.raw_code[0..2], &[], prev_node, arena, edges_by_start, tail_edges_by_start,
            );
            let neg2 = eval_dp_multichar_reject_penalty(
                env, *c2, &edge.raw_code[2..4], &[(*c1, &edge.raw_code[0..2])], prev_node, arena, edges_by_start, tail_edges_by_start,
            );
            let next_hash = hash_span_step_char(hash_span_step_char(hyp.path_hash, *c1, *kind1), *c2, *kind2);
            ArenaNode {
                score: (hyp.score + step1.total_span_score + neg1) + (step2.total_span_score + neg2),
                path_hash: next_hash,
                tokens_packed: pack_state_k0(step2.next_tokens),
                cum_user_score: hyp.cum_user_score + (step1.user_delta + neg1 + step2.user_delta + neg2),
                zh_tail: step2.next_tail,
                fg_hist: step2.next_fg,
                prev_node,
                edge_pos: pos as u16,
                edge_idx,
                span_count: hyp.span_count.saturating_add(2),
                zh_tail_len: step2.next_tail_len,
                fg_flags: pack_fg_flags(step2.next_fg_len, is_tail, false),
            }
        }
        EdgePayload::ZhPhrase { steps, len, entity_user_boost, standalone_topup, is_personal_entity, is_draft, is_known_phrase, .. } => {
            let plen = *len as usize;
            let mut cur_hash = hyp.path_hash;
            let mut cur_score = hyp.score;
            let mut sum_user = 0.0_f64;
            let (cur_tokens, cur_tail, cur_tail_len, cur_fg, cur_fg_len) = eval_phrase_steps(
                env, &edge.raw_code, &steps[..plen], *entity_user_boost, *standalone_topup,
                *is_personal_entity, *is_draft, *is_known_phrase,
                hyp, prev_node, pos, arena, edges_by_start, tail_edges_by_start,
                history_last_cjk, fg_ctx, zh_tail_resolved, prob_cache,
                |step, _, _, _, step_user, step_total| {
                    cur_hash = hash_span_step_char(cur_hash, step.ch, step.kind);
                    cur_score += step_total;
                    sum_user += step_user;
                },
            );
            ArenaNode {
                score: cur_score,
                path_hash: cur_hash,
                tokens_packed: pack_state_k0(cur_tokens),
                cum_user_score: hyp.cum_user_score + sum_user,
                zh_tail: cur_tail,
                fg_hist: cur_fg,
                prev_node,
                edge_pos: pos as u16,
                edge_idx,
                span_count: hyp.span_count.saturating_add(plen as u16),
                zh_tail_len: cur_tail_len,
                fg_flags: pack_fg_flags(cur_fg_len, is_tail, false),
            }
        }
        EdgePayload::En { lm_base, cs_base, char_reward_equiv } => {
            let cs_delta = *cs_base + env.lm.cross_left_bonus(prev1);
            let user_delta = if env.has_user_signals {
                env.habit_delta(prev_cjk, &edge.raw_code, &edge.surface).min(1.0)
                    + env.extras.span_bonus(&edge.surface)
            } else {
                0.0
            };
            let total_span_score = *lm_base + cs_delta + *char_reward_equiv + user_delta;
            let next_tokens = if prev1 == ContextToken::En { [prev2, ContextToken::En] } else { [prev1, ContextToken::En] };
            let (bridged_fg, bridged_len) = bridge_fivegram_hist(&hyp.fg_hist, prev_fg_len);
            ArenaNode {
                score: hyp.score + total_span_score,
                path_hash: hash_span_step(hyp.path_hash, &edge.surface, edge.kind),
                tokens_packed: pack_state_k0(next_tokens),
                cum_user_score: hyp.cum_user_score + user_delta,
                zh_tail: ['\0'; 5],
                fg_hist: bridged_fg,
                prev_node,
                edge_pos: pos as u16,
                edge_idx,
                span_count,
                zh_tail_len: 0,
                fg_flags: pack_fg_flags(bridged_len, is_tail, is_py_or_custom),
            }
        }
        EdgePayload::Phrase { lm_base, char_reward_equiv } => {
            let first_ch = edge.surface.chars().next();
            let cs_delta = match first_ch {
                Some(c) if is_cjk_char(c) => env.lm.cross_right_bonus(prev1, c),
                Some(c) if c.is_ascii_alphanumeric() => env.lm.cross_left_bonus(prev1),
                _ => 0.0,
            };
            let user_delta = if env.has_user_signals {
                let mut u = env.habit_delta(prev_cjk, &edge.raw_code, &edge.surface);
                if edge.surface.chars().count() == 1 {
                    if let Some(c) = first_ch.filter(|&c| is_cjk_char(c)) {
                        u += env.bigram_habit_delta(prev_cjk, c);
                    }
                }
                u.min(1.0) + env.extras.span_bonus(&edge.surface)
            } else {
                0.0
            };
            let total_span_score = *lm_base + cs_delta + *char_reward_equiv + user_delta;

            let (mut next_tokens, mut next_tail, mut next_tail_len, mut next_fg, mut next_fg_len) =
                (prev_tokens, hyp.zh_tail, hyp.zh_tail_len, hyp.fg_hist, prev_fg_len);
            let mut any_cjk = false;
            for ch in edge.surface.chars().filter(|&c| is_cjk_char(c)) {
                any_cjk = true;
                next_tokens = [next_tokens[1], ContextToken::Zh(ch)];
                (next_tail, next_tail_len) = push_ring(&next_tail, next_tail_len, ch);
                (next_fg, next_fg_len) = push_ring(&next_fg, next_fg_len, ch as u32);
            }
            if !any_cjk && edge.surface.chars().any(|c| c.is_ascii_alphanumeric()) {
                next_tokens = if prev1 == ContextToken::En { [prev2, ContextToken::En] } else { [prev1, ContextToken::En] };
                (next_tail, next_tail_len) = (['\0'; 5], 0);
                (next_fg, next_fg_len) = bridge_fivegram_hist(&hyp.fg_hist, prev_fg_len);
            }
            ArenaNode {
                score: hyp.score + total_span_score,
                path_hash: hash_span_step(hyp.path_hash, &edge.surface, edge.kind),
                tokens_packed: pack_state_k0(next_tokens),
                cum_user_score: hyp.cum_user_score + user_delta,
                zh_tail: next_tail,
                fg_hist: next_fg,
                prev_node,
                edge_pos: pos as u16,
                edge_idx,
                span_count,
                zh_tail_len: next_tail_len,
                fg_flags: pack_fg_flags(next_fg_len, is_tail, is_py_or_custom),
            }
        }
        EdgePayload::Tail { score } => ArenaNode {
            score: hyp.score + *score,
            path_hash: hash_span_step(hyp.path_hash, &edge.surface, edge.kind),
            tokens_packed: hyp.tokens_packed,
            cum_user_score: hyp.cum_user_score,
            zh_tail: hyp.zh_tail,
            fg_hist: hyp.fg_hist,
            prev_node,
            edge_pos: pos as u16,
            edge_idx,
            span_count,
            zh_tail_len: hyp.zh_tail_len,
            fg_flags: pack_fg_flags(prev_fg_len, is_tail, false),
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn materialize_spans(
    env: &DecodeEnv<'_>,
    eos_pure_lm: f64,
    chain: &[ArenaNode],
    arena: &[ArenaNode],
    edges_by_start: &[Vec<CandidateEdge>],
    tail_edges_by_start: &[Vec<CandidateEdge>],
    history_last_cjk: Option<char>,
    mut prob_cache: Option<&mut FivegramProbCache>,
    mut fg_ctx_cache: Option<&mut [(u32, ResolvedFgCtx); 64]>,
) -> (Vec<SpanDebug>, Vec<SpanMeta>, f64) {
    let cap = chain.len() + 2;
    let mut spans = Vec::with_capacity(cap);
    let mut metas = Vec::with_capacity(cap);
    let mut pure_lm1_sum = 0.0_f64;

    let mut resolve_mat_fg = |prev_node: u32, prev_hyp: &ArenaNode| -> Option<ResolvedFgCtx> {
        let c = fg_ctx_cache.as_deref_mut()?;
        let slot = (prev_node as usize) & 63;
        if c[slot].0 == prev_node {
            return Some(c[slot].1);
        }
        let ctx = env.lm.resolve_fivegram_ctx(&prev_hyp.fg_hist[..prev_hyp.fg_hist_len() as usize])?;
        c[slot] = (prev_node, ctx);
        Some(ctx)
    };

    for node in chain {
        let edge = edge_for_node(node, edges_by_start, tail_edges_by_start);
        let prev_hyp = &arena[node.prev_node as usize];
        let prev_tokens = unpack_state_k0(prev_hyp.tokens_packed);
        let prev1 = prev_tokens[1];
        let prev_cjk = resolve_prev_cjk(prev1, node.edge_pos as usize, history_last_cjk);

        match &edge.payload {
            EdgePayload::Zh { ch, is_explicit_short, tier_delta, rank_penalty, .. } => {
                let prev_fg_ctx = resolve_mat_fg(node.prev_node, prev_hyp);
                let step = eval_zh_step(
                    env, *ch, &edge.raw_code, &edge.surface, *tier_delta, *rank_penalty,
                    prev_tokens, &prev_hyp.zh_tail, prev_hyp.zh_tail_len,
                    &prev_hyp.fg_hist, prev_hyp.fg_hist_len(), prev_cjk,
                    prev_fg_ctx.as_ref(), None, prob_cache.as_deref_mut(),
                );
                let neg_pen = eval_dp_multichar_reject_penalty(
                    env, *ch, &edge.raw_code, &[], node.prev_node, arena, edges_by_start, tail_edges_by_start,
                );
                pure_lm1_sum += step.pure_lm;
                spans.push(SpanDebug {
                    raw_code: edge.raw_code.as_str().to_string(),
                    surface: edge.surface.as_str().to_string(),
                    kind: edge.kind,
                    dict_rank: edge.dict_rank,
                    lm_score: step.lm_score,
                    tier_delta: *tier_delta,
                    rank_penalty: *rank_penalty,
                    cs_delta: step.cs_delta,
                    user_delta: step.user_delta + neg_pen,
                    annotation: edge.annotation.clone(),
                    total_span_score: step.total_span_score + neg_pen,
                });
                metas.push(SpanMeta {
                    raw_start: edge.raw_start,
                    raw_end: edge.raw_end,
                    matched_word_w: step.matched_word_w,
                    matched_order: step.matched_order,
                    hist_depth: step.hist_depth,
                    is_explicit_short: *is_explicit_short,
                });
            }
            EdgePayload::ZhCompound2 { c1, kind1, rank1, tier_delta1, rank_pen1, c2, kind2, rank2, tier_delta2, rank_pen2 } => {
                let prev_fg_ctx = resolve_mat_fg(node.prev_node, prev_hyp);
                let (step1, step2) = eval_compound2_steps(
                    env, &edge.raw_code, *c1, *tier_delta1, *rank_pen1, *c2, *tier_delta2, *rank_pen2,
                    prev_hyp, node.edge_pos as usize, history_last_cjk, prev_fg_ctx.as_ref(), None, prob_cache.as_deref_mut(),
                );
                let neg1 = eval_dp_multichar_reject_penalty(
                    env, *c1, &edge.raw_code[0..2], &[], node.prev_node, arena, edges_by_start, tail_edges_by_start,
                );
                let neg2 = eval_dp_multichar_reject_penalty(
                    env, *c2, &edge.raw_code[2..4], &[(*c1, &edge.raw_code[0..2])], node.prev_node, arena, edges_by_start, tail_edges_by_start,
                );
                pure_lm1_sum += step1.pure_lm + step2.pure_lm;
                for (rs, re, code, ch, kind, rank, td, rp, st, neg_p) in [
                    (edge.raw_start, edge.raw_start + 2, &edge.raw_code[0..2], *c1, *kind1, *rank1, *tier_delta1, *rank_pen1, &step1, neg1),
                    (edge.raw_start + 2, edge.raw_end, &edge.raw_code[2..4], *c2, *kind2, *rank2, *tier_delta2, *rank_pen2, &step2, neg2),
                ] {
                    let is_explicit_short = kind != SpanKind::Stem2
                        && td >= 0.0
                        && env.dict.active_entries(code, false)
                            .find(|(_, e)| e.ch == ch)
                            .is_some_and(|(_, e)| e.is_explicit_short);
                    spans.push(SpanDebug {
                        raw_code: code.to_string(),
                        surface: ch.to_string(),
                        kind,
                        dict_rank: rank,
                        lm_score: st.lm_score,
                        tier_delta: td,
                        rank_penalty: rp,
                        cs_delta: st.cs_delta,
                        user_delta: st.user_delta + neg_p,
                        annotation: None,
                        total_span_score: st.total_span_score + neg_p,
                    });
                    metas.push(SpanMeta {
                        raw_start: rs,
                        raw_end: re,
                        matched_word_w: st.matched_word_w,
                        matched_order: st.matched_order,
                        hist_depth: st.hist_depth,
                        is_explicit_short,
                    });
                }
            }
            EdgePayload::ZhPhrase { steps, len, entity_user_boost, standalone_topup, is_personal_entity, is_draft, is_known_phrase, .. } => {
                let prev_fg_ctx = resolve_mat_fg(node.prev_node, prev_hyp);
                let mut sum_pure_lm = 0.0_f64;
                eval_phrase_steps(
                    env, &edge.raw_code, &steps[..(*len as usize)], *entity_user_boost, *standalone_topup,
                    *is_personal_entity, *is_draft, *is_known_phrase,
                    prev_hyp, node.prev_node, node.edge_pos as usize, arena, edges_by_start, tail_edges_by_start,
                    history_last_cjk, prev_fg_ctx.as_ref(), None, prob_cache.as_deref_mut(),
                    |step, sub_code, s, ev, step_user, step_total| {
                        sum_pure_lm += ev.pure_lm;
                        spans.push(SpanDebug {
                            raw_code: sub_code.to_string(),
                            surface: s.to_string(),
                            kind: step.kind,
                            dict_rank: step.dict_rank as usize,
                            lm_score: ev.lm_score,
                            tier_delta: step.tier_delta,
                            rank_penalty: step.rank_penalty,
                            cs_delta: ev.cs_delta,
                            user_delta: step_user,
                            annotation: None,
                            total_span_score: step_total,
                        });
                        metas.push(SpanMeta {
                            raw_start: edge.raw_start + step.code_start as usize,
                            raw_end: edge.raw_start + step.code_end as usize,
                            matched_word_w: ev.matched_word_w,
                            matched_order: ev.matched_order,
                            hist_depth: ev.hist_depth,
                            is_explicit_short: step.is_explicit_short,
                        });
                    },
                );
                pure_lm1_sum += sum_pure_lm;
            }
            EdgePayload::En { lm_base, cs_base, char_reward_equiv } => {
                let cs_delta = *cs_base + env.lm.cross_left_bonus(prev1);
                let user_delta = if env.has_user_signals {
                    env.habit_delta(prev_cjk, &edge.raw_code, &edge.surface).min(1.0)
                        + env.extras.span_bonus(&edge.surface)
                } else {
                    0.0
                };
                let total_span_score = *lm_base + cs_delta + *char_reward_equiv + user_delta;
                spans.push(SpanDebug {
                    raw_code: edge.raw_code.as_str().to_string(),
                    surface: edge.surface.as_str().to_string(),
                    kind: edge.kind,
                    dict_rank: edge.dict_rank,
                    lm_score: *lm_base,
                    tier_delta: 0.0,
                    rank_penalty: 0.0,
                    cs_delta,
                    user_delta,
                    annotation: edge.annotation.clone(),
                    total_span_score,
                });
                metas.push(SpanMeta {
                    raw_start: edge.raw_start,
                    raw_end: edge.raw_end,
                    matched_word_w: 0.0,
                    matched_order: 0,
                    hist_depth: 0,
                    is_explicit_short: false,
                });
            }
            EdgePayload::Phrase { lm_base, char_reward_equiv } => {
                let first_ch = edge.surface.chars().next();
                let cs_delta = match first_ch {
                    Some(c) if is_cjk_char(c) => env.lm.cross_right_bonus(prev1, c),
                    Some(c) if c.is_ascii_alphanumeric() => env.lm.cross_left_bonus(prev1),
                    _ => 0.0,
                };
                let user_delta = if env.has_user_signals {
                    let mut u = env.habit_delta(prev_cjk, &edge.raw_code, &edge.surface);
                    if edge.surface.chars().count() == 1 {
                        if let Some(c) = first_ch.filter(|&c| is_cjk_char(c)) {
                            u += env.bigram_habit_delta(prev_cjk, c);
                        }
                    }
                    u.min(1.0) + env.extras.span_bonus(&edge.surface)
                } else {
                    0.0
                };
                let total_span_score = *lm_base + cs_delta + *char_reward_equiv + user_delta;
                spans.push(SpanDebug {
                    raw_code: edge.raw_code.as_str().to_string(),
                    surface: edge.surface.as_str().to_string(),
                    kind: edge.kind,
                    dict_rank: edge.dict_rank,
                    lm_score: *lm_base,
                    tier_delta: 0.0,
                    rank_penalty: 0.0,
                    cs_delta,
                    user_delta,
                    annotation: edge.annotation.clone(),
                    total_span_score,
                });
                metas.push(SpanMeta {
                    raw_start: edge.raw_start,
                    raw_end: edge.raw_end,
                    matched_word_w: 0.0,
                    matched_order: 0,
                    hist_depth: 0,
                    is_explicit_short: false,
                });
            }
            EdgePayload::Tail { score } => {
                spans.push(SpanDebug {
                    raw_code: edge.raw_code.as_str().to_string(),
                    surface: edge.surface.as_str().to_string(),
                    kind: edge.kind,
                    dict_rank: edge.dict_rank,
                    lm_score: *score,
                    tier_delta: 0.0,
                    rank_penalty: 0.0,
                    cs_delta: 0.0,
                    user_delta: 0.0,
                    annotation: edge.annotation.clone(),
                    total_span_score: *score,
                });
                metas.push(SpanMeta {
                    raw_start: edge.raw_start,
                    raw_end: edge.raw_end,
                    matched_word_w: 0.0,
                    matched_order: 0,
                    hist_depth: 0,
                    is_explicit_short: false,
                });
            }
        }
    }
    (spans, metas, pure_lm1_sum + eos_pure_lm)
}

#[inline]
fn hash_span_step(mut h: u64, surface: &str, kind: SpanKind) -> u64 {
    for b in surface.bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(FNV1A_PRIME);
    }
    h = (h ^ 0xff).wrapping_mul(FNV1A_PRIME);
    (h ^ u64::from(kind as u8)).wrapping_mul(FNV1A_PRIME)
}

#[inline]
fn hash_span_step_char(mut h: u64, ch: char, kind: SpanKind) -> u64 {
    let cp = ch as u32;
    if cp < 0x80 {
        h = (h ^ u64::from(cp)).wrapping_mul(FNV1A_PRIME);
    } else if cp < 0x800 {
        h = (h ^ u64::from(0xC0 | (cp >> 6))).wrapping_mul(FNV1A_PRIME);
        h = (h ^ u64::from(0x80 | (cp & 0x3F))).wrapping_mul(FNV1A_PRIME);
    } else if cp < 0x10000 {
        h = (h ^ u64::from(0xE0 | (cp >> 12))).wrapping_mul(FNV1A_PRIME);
        h = (h ^ u64::from(0x80 | ((cp >> 6) & 0x3F))).wrapping_mul(FNV1A_PRIME);
        h = (h ^ u64::from(0x80 | (cp & 0x3F))).wrapping_mul(FNV1A_PRIME);
    } else {
        h = (h ^ u64::from(0xF0 | (cp >> 18))).wrapping_mul(FNV1A_PRIME);
        h = (h ^ u64::from(0x80 | ((cp >> 12) & 0x3F))).wrapping_mul(FNV1A_PRIME);
        h = (h ^ u64::from(0x80 | ((cp >> 6) & 0x3F))).wrapping_mul(FNV1A_PRIME);
        h = (h ^ u64::from(0x80 | (cp & 0x3F))).wrapping_mul(FNV1A_PRIME);
    }
    h = (h ^ 0xff).wrapping_mul(FNV1A_PRIME);
    (h ^ u64::from(kind as u8)).wrapping_mul(FNV1A_PRIME)
}

#[inline]
fn prune_heap_better(a: PruneHeapItem, b: PruneHeapItem) -> bool {
    if a.prio_key != b.prio_key {
        a.prio_key > b.prio_key
    } else if a.score_key != b.score_key {
        a.score_key > b.score_key
    } else {
        a.idx < b.idx
    }
}

#[inline]
fn prune_heap_sift_down(heap: &mut [PruneHeapItem], n: usize, start_idx: usize) {
    let mut cur = start_idx;
    let val = heap[cur];
    loop {
        let left = (cur << 1) + 1;
        if left >= n {
            break;
        }
        let mut best = left;
        let right = left + 1;
        if right < n && prune_heap_better(heap[right], heap[left]) {
            best = right;
        }
        if !prune_heap_better(heap[best], val) {
            break;
        }
        heap[cur] = heap[best];
        cur = best;
    }
    heap[cur] = val;
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prune_nodes_into(
    nodes: &[ArenaNode],
    beam_width: usize,
    has_fg: bool,
    next_edges: &[CandidateEdge],
    lm: &ZhLm,
    pack_overlay: &PackOverlay,
    is_2code: bool,
    is_mohu_zrm: bool,
    early_funnel: bool,
    state_counts: &mut StateCountTable,
    seen_hashes: &mut SeenHashTable,
    prune_heap: &mut Vec<PruneHeapItem>,
    lookahead_scores: &mut LookaheadTable,
    dst: &mut Vec<ArenaNode>,
) -> (u32, u32) {
    let n = nodes.len();
    let start = dst.len() as u32;
    if n == 0 || beam_width == 0 {
        return (start, start);
    }

    state_counts.clear();
    seen_hashes.clear();
    let max_per_state: u8 = if is_mohu_zrm {
        match (has_fg, early_funnel) {
            (true, true) => 9,
            (true, false) | (false, true) => 7,
            (false, false) => 5,
        }
    } else {
        match (has_fg, early_funnel) {
            (true, true) => 7,
            (true, false) | (false, true) => 5,
            (false, false) => 3,
        }
    };
    let mut kept_count = 0usize;

    // Core Invariant #4: key 5-gram state diversity on all 4 `fg_hist` codepoints;
    // once `span_count >= 5` rolls early `2code` words past the 4-char Markov window,
    // allow wider suffix-converged state diversity for Stage-2 neural disambiguation.
    let mut try_keep = |node: ArenaNode| -> bool {
        let fg_len = node.fg_hist_len();
        let py_or_custom = node.is_py_or_custom();
        let k0 = node.tokens_packed;
        let k1: u64 = if has_fg {
            let c3 = if fg_len >= 3 { u64::from(node.fg_hist[(fg_len - 3) as usize]) } else { 0 };
            let c4 = if fg_len >= 4 { u64::from(node.fg_hist[(fg_len - 4) as usize]) } else { 0 };
            (c3 << 32) | c4
        } else {
            0
        };
        let state_cap = if has_fg && is_2code && fg_len >= 4 && node.span_count >= 5 {
            36
        } else {
            max_per_state
        };
        if !py_or_custom && state_counts.get(k0, k1) >= state_cap {
            return false;
        }
        if !seen_hashes.insert(node.path_hash) {
            return false;
        }
        if !py_or_custom {
            state_counts.increment(k0, k1);
        }
        dst.push(node);
        kept_count += 1;
        kept_count >= beam_width
    };

    if n == 1 {
        let _ = try_keep(nodes[0]);
        return (start, dst.len() as u32);
    }

    let mut next_zh = [('\0', 1u8); 64];
    let mut next_zh_len = 0usize;
    let next_zh_cap = if is_mohu_zrm { 64 } else { 40 };
    if is_2code || is_mohu_zrm {
        for edge in next_edges {
            if edge.raw_end - edge.raw_start == 2 {
                if let EdgePayload::Zh { ch, .. } = edge.payload {
                    next_zh[next_zh_len] = (ch, edge.dict_rank.clamp(1, 255) as u8);
                    next_zh_len += 1;
                    if next_zh_len == next_zh_cap {
                        break;
                    }
                }
            }
        }
    }

    prune_heap.clear();
    prune_heap.reserve(n);
    if next_zh_len == 0 {
        for (idx, node) in nodes.iter().enumerate() {
            let sk = f64_total_key(node.score);
            prune_heap.push(PruneHeapItem { prio_key: sk, score_key: sk, idx: idx as u32 });
        }
    } else {
        let (scale, floor_w, max_la) = if is_2code { (1.15, 0.55, 2.60) } else { (0.28, 0.90, 0.85) };
        lookahead_scores.clear();
        for (idx, node) in nodes.iter().enumerate() {
            let mut lookahead_bonus = 0.0_f64;
            if !node.is_tail() {
                if let Some(c1) = state_k0_last_zh_char(node.tokens_packed) {
                    lookahead_bonus = match lookahead_scores.get(c1) {
                        Some(v) => v,
                        None => {
                            let mut best_la = 0.0_f64;
                            let lm_max = lm.max_pair_cohesion(c1);
                            let pack_max = pack_overlay.max_pair_cohesion(c1);
                            if lm_max.max(pack_max) >= 0.85 {
                                let check_lm = lm_max >= 0.85;
                                let check_pack = pack_max >= 0.85;
                                for &(c2, rk) in &next_zh[..next_zh_len] {
                                    let mut w = if check_lm { lm.pair_cohesion(c1, c2) } else { 0.0 };
                                    if check_pack {
                                        w = w.max(pack_overlay.pair_cohesion(c1, c2));
                                    }
                                    if w >= 0.85 {
                                        best_la = best_la.max(scale * (f64::from(w) - floor_w) - 0.04 * ln_rank(rk as usize));
                                    }
                                }
                            }
                            let clamped = best_la.clamp(0.0, max_la);
                            lookahead_scores.put(c1, clamped);
                            clamped
                        }
                    };
                }
            }
            let pk = f64_total_key(node.score + lookahead_bonus);
            let sk = f64_total_key(node.score);
            prune_heap.push(PruneHeapItem { prio_key: pk, score_key: sk, idx: idx as u32 });
        }
    }

    // O(N) Floyd binary max-heapify + lazy top-K extraction stopping at `kept_count >= beam_width`.
    let h = prune_heap.as_mut_slice();
    for hi in (0..(n >> 1)).rev() {
        prune_heap_sift_down(h, n, hi);
    }
    let mut rem = n;
    while rem > 0 {
        let top_idx = h[0].idx as usize;
        rem -= 1;
        if rem > 0 {
            h[0] = h[rem];
            prune_heap_sift_down(h, rem, 0);
        }
        if try_keep(nodes[top_idx]) {
            break;
        }
    }

    (start, dst.len() as u32)
}

fn render_spans_text(spans: &[SpanDebug], pangu_spacing: bool) -> String {
    let mut out = String::with_capacity(spans.len() * 4);
    for sp in spans {
        append_with_pangu(&mut out, &sp.surface, pangu_spacing);
    }
    out
}

fn en_auto_signature(hyp: &BeamHyp) -> Vec<(usize, usize)> {
    hyp.spans
        .iter()
        .zip(hyp.span_meta.iter())
        .filter(|(sp, _)| sp.kind == SpanKind::EngAuto)
        .map(|(_, sm)| (sm.raw_start, sm.raw_end))
        .collect()
}

fn jx_ni_spans(hyp: &BeamHyp) -> Vec<(usize, usize)> {
    hyp.spans
        .iter()
        .zip(hyp.span_meta.iter())
        .filter(|(sp, _)| sp.raw_code == "jx" && sp.surface == "你")
        .map(|(_, sm)| (sm.raw_start, sm.raw_end))
        .collect()
}

fn flips_ni_to_nin(hyp: &BeamHyp, ni_spans: &[(usize, usize)]) -> bool {
    !ni_spans.is_empty()
        && hyp.spans.iter().zip(hyp.span_meta.iter()).any(|(sp, sm)| {
            sp.raw_code == "jx" && sp.surface == "您"
                && ni_spans.contains(&(sm.raw_start, sm.raw_end))
        })
}

#[derive(Debug, Clone, Copy, Default)]
struct NeuralRerankOptions {
    ignore_gate: bool,
    relax_guards: bool,
    force_exact_log_z: bool,
}

#[inline]
fn neural_rerank_k_cap(top_k: usize, total_hyps: usize, has_fg: bool, is_2code: bool) -> usize {
    let cap = if is_2code {
        top_k.max(32)
    } else if has_fg {
        top_k.min(5)
    } else {
        top_k.min(8)
    };
    total_hyps.min(cap)
}

#[inline]
fn count_cjk_chars_and_ascii_words(s: &str) -> usize {
    let mut count = 0usize;
    let mut in_ascii_word = false;
    for ch in s.chars() {
        if is_cjk_char(ch) {
            count += 1;
            in_ascii_word = false;
        } else if ch.is_ascii_alphanumeric() {
            if !in_ascii_word {
                count += 1;
                in_ascii_word = true;
            }
        } else {
            in_ascii_word = false;
        }
    }
    count
}

fn compute_stage2_bo_boost_mult(unique_hyps: &[BeamHyp], has_fivegram: bool) -> f64 {
    if !has_fivegram || unique_hyps.len() < 2 {
        return 0.0;
    }
    let (mut severe_bo, mut mild_bo) = (false, false);
    for (sp, sm) in unique_hyps[0].spans.iter().zip(unique_hyps[0].span_meta.iter()) {
        let is_bos_initial = sm.raw_start == 0 && sm.hist_depth == 1;
        if sm.hist_depth < 2 && !is_bos_initial {
            continue;
        }
        let shared_with_top2 = unique_hyps[1].spans.iter().zip(unique_hyps[1].span_meta.iter()).any(|(o, om)| {
            om.raw_start == sm.raw_start && om.raw_end == sm.raw_end && o.surface == sp.surface
        });
        if !shared_with_top2 && sm.matched_word_w < 1.2 {
            if is_bos_initial || sm.matched_order <= 2 {
                severe_bo = true;
                break;
            } else if sm.hist_depth >= 3 && sm.matched_order == 3 {
                mild_bo = true;
            }
        }
    }
    if severe_bo { 1.0 } else if mild_bo { 0.5 } else { 0.0 }
}

fn compute_top0_isolated_2char_w(unique_hyps: &[BeamHyp], has_fivegram: bool, committed_history: &str) -> Option<f32> {
    if !has_fivegram || !committed_history.is_empty() || unique_hyps.is_empty() {
        return None;
    }
    let top0 = &unique_hyps[0];
    (top0.span_meta.len() == 2 && top0.span_meta[1].raw_end == 4)
        .then(|| top0.span_meta[1].matched_word_w)
        .filter(|&w0| w0 >= 0.72)
}

fn build_protected_cont_ranges_for_hyp(
    hyp: &BeamHyp,
    scheme: InputScheme,
    store: &UserStore,
    check_pins: bool,
) -> Vec<ProtectedContRange> {
    let mut span_ranges: Vec<(usize, usize)> = hyp.confirmed_oov_span_ranges.clone();
    if check_pins && hyp.spans.len() >= 2 {
        let max_w = hyp.spans.len().min(6);
        let mut raw_buf = String::with_capacity(24);
        let mut surf_buf = String::with_capacity(24);
        for wlen in (2..=max_w).rev() {
            for lo in 0..=(hyp.spans.len() - wlen) {
                let hi = lo + wlen;
                if span_ranges.iter().any(|&(a, b)| a == lo && b == hi) {
                    continue;
                }
                if !hyp.spans[lo..hi].iter().all(|sp| {
                    !sp.surface.is_empty() && sp.surface.chars().all(is_cjk_char)
                }) {
                    continue;
                }
                raw_buf.clear();
                surf_buf.clear();
                for sp in &hyp.spans[lo..hi] {
                    raw_buf.push_str(&sp.raw_code);
                    surf_buf.push_str(&sp.surface);
                }
                if !raw_buf.is_empty() && store.is_candidate_pinned(scheme, &raw_buf, &surf_buf) {
                    span_ranges.push((lo, hi));
                }
            }
        }
    }
    if span_ranges.is_empty() {
        return Vec::new();
    }

    // Walk `hyp.spans` with the EXACT same state machine as `crate::neural::normalize_bpe_text`
    // so byte offsets match normalized BPE tokens down to the single byte even when Pangu spaces
    // between CJK and ASCII are stripped by `normalize_bpe_text`.
    let mut span_byte_bounds: Vec<(usize, usize)> = Vec::with_capacity(hyp.spans.len());
    let mut last_kept: Option<char> = None;
    let mut pending_ws = false;
    let mut norm_byte_pos = 0usize;
    for sp in &hyp.spans {
        let mut sp_start = norm_byte_pos;
        let mut started = false;
        for ch in sp.surface.chars() {
            if matches!(ch, ' ' | '\t' | '\r' | '\n' | '\u{3000}') {
                if last_kept.is_some() {
                    pending_ws = true;
                }
            } else {
                if pending_ws {
                    if last_kept.is_some_and(|prev| prev.is_ascii()) && ch.is_ascii() {
                        norm_byte_pos += 1;
                    }
                    pending_ws = false;
                }
                if !started {
                    sp_start = norm_byte_pos;
                    started = true;
                }
                norm_byte_pos += ch.len_utf8();
                last_kept = Some(ch);
            }
        }
        span_byte_bounds.push((sp_start, norm_byte_pos));
    }

    let mut out: Vec<ProtectedContRange> = Vec::with_capacity(span_ranges.len());
    for (lo, hi) in span_ranges {
        if lo >= hi || hi > hyp.spans.len() {
            continue;
        }
        let mut first_char: Option<char> = None;
        let mut total_chars = 0usize;
        let mut all_cjk = true;
        for sp in &hyp.spans[lo..hi] {
            for ch in sp.surface.chars() {
                if !is_cjk_char(ch) {
                    all_cjk = false;
                    break;
                }
                if first_char.is_none() {
                    first_char = Some(ch);
                }
                total_chars += 1;
            }
            if !all_cjk {
                break;
            }
        }
        if !all_cjk || total_chars < 2 {
            continue;
        }
        let c0 = first_char.unwrap();
        let e_start = span_byte_bounds[lo].0;
        let e_end = span_byte_bounds[hi - 1].1;
        let e_cont_start = e_start + c0.len_utf8();
        if e_cont_start < e_end {
            out.push(ProtectedContRange {
                cont_byte_start: e_cont_start,
                byte_end: e_end,
                cont_chars: total_chars - 1,
            });
        }
    }
    out.sort_by_key(|r| (r.cont_byte_start, r.byte_end));
    let mut non_overlapping: Vec<ProtectedContRange> = Vec::with_capacity(out.len());
    for r in out {
        if non_overlapping.last().is_none_or(|prev| r.cont_byte_start >= prev.byte_end) {
            non_overlapping.push(r);
        }
    }
    non_overlapping
}

#[allow(clippy::too_many_arguments)]
fn maybe_rerank_with_neural_with_opts(
    committed_history: &str,
    two_code_pass: bool,
    scheme: InputScheme,
    lm: &ZhLm,
    store: &UserStore,
    segments: &[LatticeSegment],
    unique_hyps: &mut [BeamHyp],
    neural_scratch: &mut Option<NeuralScratch>,
    opts: NeuralRerankOptions,
    cancel_token: Option<NeuralCancelToken<'_>>,
    amend_constraints: &[SpanAuxConstraint],
) -> bool {
    let Some(nn) = &lm.neural else {
        return false;
    };
    if unique_hyps.len() < 2
        || matches!(segments, [LatticeSegment::Pinyin { .. } | LatticeSegment::Symbol { .. }])
        || unique_hyps[0].spans.last().is_some_and(|s| s.kind == SpanKind::IncompleteTail)
    {
        return false;
    }

    // P1-4a Zero-latency-tax gate: when `#1` is a full-span confirmed personal entity leading
    // `#2` by > 4.0 nats in total score and no competitor carries high `user_score`, skip Stage-2
    // directly (`NOLEARN` has `user_score == 0`, so this gate can never fire under `NOLEARN`).
    if !opts.ignore_gate
        && unique_hyps[0].is_full_confirmed_personal_entity
        && unique_hyps[0].user_score > 0.0
        && (unique_hyps[0].score - unique_hyps[1].score) > 4.0
        && !unique_hyps[1..].iter().any(|h| h.user_score >= 1.0)
    {
        return false;
    }

    let is_2code = is_neural_2code_regime(scheme, two_code_pass, nn.is_bpe(), committed_history.is_empty(), &unique_hyps[0]);
    let fp = nn.active_fusion_params(lm.has_fivegram(), is_2code);
    if fp.alpha == 0.0 {
        return false;
    }

    let s1_model_score = |h: &BeamHyp| h.score - h.user_score;
    let max_other_model = unique_hyps[1..].iter().map(&s1_model_score).fold(f64::NEG_INFINITY, f64::max);
    let s1_model_gap = (s1_model_score(&unique_hyps[0]) - max_other_model).min(unique_hyps[0].score - unique_hyps[1].score);

    let mut eff_gate = f64::from(fp.gate_tau);
    let eff_bo_boost = if is_2code && fp.backoff_gate_boost == 0.0 {
        1.25
    } else {
        f64::from(fp.backoff_gate_boost)
    };
    if lm.has_fivegram() && eff_bo_boost > 0.0 {
        eff_gate += compute_stage2_bo_boost_mult(unique_hyps, true) * eff_bo_boost;
    }
    if !is_2code
        && nn.is_bpe()
        && lm.has_fivegram()
        && committed_history.is_empty()
        && unique_hyps[0].spans.len() == 1
        && unique_hyps[0].span_meta[0].raw_end < 4
        && (nn.override_mask() & OVERRIDE_GATE) == 0
    {
        eff_gate = eff_gate.min(1.2);
    }
    if !opts.ignore_gate && fp.gate_tau > 0.0 && s1_model_gap >= eff_gate {
        return false;
    }

    let k = neural_rerank_k_cap(nn.top_k_rerank(), unique_hyps.len(), lm.has_fivegram(), is_2code);
    if k < 2 {
        return false;
    }

    // Core Invariant #1: lock `en_auto_signature` under `!nn.is_bpe()`, unlock under `nn.is_bpe()`.
    let top0_en_sig = (!opts.relax_guards && !nn.is_bpe()).then(|| en_auto_signature(&unique_hyps[0]));
    let top0_ni_spans: Vec<(usize, usize)> = if !opts.relax_guards && scheme == InputScheme::Tiger {
        jx_ni_spans(&unique_hyps[0])
            .into_iter()
            .filter(|&(s, e)| !overlaps_any_constraint(s, e, amend_constraints))
            .collect()
    } else {
        Vec::new()
    };
    let top0_unk_cjk: Vec<(usize, usize, &str)> = if !opts.relax_guards {
        unique_hyps[0]
            .spans
            .iter()
            .zip(unique_hyps[0].span_meta.iter())
            .filter(|(sp, sm)| {
                !overlaps_any_constraint(sm.raw_start, sm.raw_end, amend_constraints)
                    && nn.contains_unk_cjk(&sp.surface)
            })
            .map(|(sp, sm)| (sm.raw_start, sm.raw_end, sp.surface.as_str()))
            .collect()
    } else {
        Vec::new()
    };

    let top0_total_score = unique_hyps[0].score;
    let top0_model_score = unique_hyps[..k].iter().map(&s1_model_score).fold(f64::NEG_INFINITY, f64::max);
    let max_cand_gap = if is_2code {
        10.5
    } else if lm.has_fivegram() {
        (18.0 * f64::from(fp.alpha) * (1.0 - f64::from(fp.lambda_s1))).clamp(3.6, 5.5)
    } else {
        5.5
    };
    let prune_tail_gap = nn.is_bpe() && !opts.ignore_gate && !opts.relax_guards;
    let top0_isolated_2char_w = (!opts.relax_guards)
        .then(|| compute_top0_isolated_2char_w(unique_hyps, lm.has_fivegram(), committed_history))
        .flatten();

    let mut eligible_indices = Vec::with_capacity(k);
    eligible_indices.push(0usize);
    for (i, hyp) in unique_hyps.iter().enumerate().take(k).skip(1) {
        if prune_tail_gap
            && (top0_model_score - s1_model_score(hyp)) > max_cand_gap
            && (top0_total_score - hyp.score) > max_cand_gap
        {
            continue;
        }
        if let Some(w0) = top0_isolated_2char_w {
            // P1-4a: exempt candidates carrying positive `user_score` (learned entity/habit) from
            // isolated 2-char cohesion pruning so `#2` personal entities reach Stage-2 normally.
            if hyp.user_score <= 0.0 && hyp.span_meta.last().map_or(0.0, |sm| sm.matched_word_w) <= w0 + 0.10 {
                continue;
            }
        }
        if hyp.spans.last().is_some_and(|s| s.kind == SpanKind::IncompleteTail)
            || top0_en_sig.as_ref().is_some_and(|sig0| en_auto_signature(hyp) != *sig0)
            || flips_ni_to_nin(hyp, &top0_ni_spans)
        {
            continue;
        }
        if !opts.relax_guards
            && top0_unk_cjk.is_empty()
            && hyp.spans.iter().enumerate().zip(hyp.span_meta.iter()).any(|((sp_idx, sp), sm)| {
                !overlaps_any_constraint(sm.raw_start, sm.raw_end, amend_constraints)
                    && !hyp.confirmed2_entity_span_ranges.iter().any(|&(lo, hi)| sp_idx >= lo && sp_idx < hi)
                    && nn.contains_unk_cjk(&sp.surface)
            })
        {
            continue;
        }
        if !top0_unk_cjk.is_empty()
            && top0_unk_cjk.iter().any(|&(s, e, surf0)| {
                if let Some((other, _)) = hyp.spans.iter().zip(hyp.span_meta.iter()).find(|(_, om)| om.raw_start == s && om.raw_end == e) {
                    other.surface != surf0 && !nn.contains_unk_cjk(&other.surface)
                } else {
                    let mut overlapping = hyp.spans.iter().zip(hyp.span_meta.iter()).filter(|(_, om)| om.raw_start < e && om.raw_end > s).peekable();
                    overlapping.peek().is_some() && !overlapping.any(|(o, _)| nn.contains_unk_cjk(&o.surface))
                }
            })
        {
            continue;
        }
        eligible_indices.push(i);
    }

    if eligible_indices.len() < 2 || (!opts.force_exact_log_z && cancel_token.is_some_and(|c| c.is_cancelled())) {
        return false;
    }

    let cand_texts: Vec<String> = eligible_indices
        .iter()
        .map(|&idx| unique_hyps[idx].rendered.clone())
        .collect();
    let check_pins = nn.is_bpe() && store.has_any_pins_for_scheme(scheme);
    let any_confirmed_oov = nn.is_bpe()
        && eligible_indices
            .iter()
            .any(|&idx| !unique_hyps[idx].confirmed_oov_span_ranges.is_empty());
    let protected_ranges: Option<Vec<Vec<ProtectedContRange>>> = if any_confirmed_oov || check_pins {
        let built: Vec<Vec<ProtectedContRange>> = eligible_indices
            .iter()
            .map(|&idx| build_protected_cont_ranges_for_hyp(&unique_hyps[idx], scheme, store, check_pins))
            .collect();
        built.iter().any(|v| !v.is_empty()).then_some(built)
    } else {
        None
    };
    let scratch = neural_scratch.get_or_insert_with(NeuralScratch::new);
    let use_exact_z = opts.force_exact_log_z || nn.exact_log_z();
    let effective_cancel = if opts.force_exact_log_z { None } else { cancel_token };
    let Some(nn_scores) = nn.score_candidates_shared_prefix_for_regime_with_protected_cancellable(
        committed_history, &cand_texts, protected_ranges.as_deref(), true, use_exact_z, lm.has_fivegram(), scratch, effective_cancel,
    ) else {
        return false;
    };

    let (alpha_f64, one_minus_lambda) = (f64::from(fp.alpha), 1.0 - f64::from(fp.lambda_s1));
    let (gamma_f64, eos_w_f64) = (f64::from(fp.char_gamma), f64::from(fp.eos_w));
    let stage1_max = unique_hyps[eligible_indices[0]].score;
    let mut fused_scores = Vec::with_capacity(eligible_indices.len());
    let mut fused_max = f64::NEG_INFINITY;
    for (pos, (&idx, &(cand_ll, eos_lp))) in eligible_indices.iter().zip(nn_scores.iter()).enumerate() {
        if !cand_ll.is_finite() || !eos_lp.is_finite() {
            return false;
        }
        let h = &unique_hyps[idx];
        let len_units = if gamma_f64 == 0.0 {
            0.0
        } else if nn.is_tgrnn03() {
            count_cjk_chars_and_ascii_words(&cand_texts[pos]) as f64
        } else if nn.is_bpe() {
            nn.count_candidate_tokens(&cand_texts[pos]) as f64
        } else {
            cand_texts[pos].chars().filter(|&c| is_cjk_char(c)).count() as f64
        };
        let s_chan_and_seg = (h.score - h.user_score) - h.pure_lm1_score;
        let f = s_chan_and_seg + one_minus_lambda * (h.pure_lm1_score + alpha_f64 * cand_ll)
            + gamma_f64 * len_units + eos_w_f64 * eos_lp + h.user_score;
        if !f.is_finite() {
            return false;
        }
        fused_max = fused_max.max(f);
        fused_scores.push(f);
    }

    let delta_shift = stage1_max - fused_max;
    if !delta_shift.is_finite() {
        return false;
    }
    let mut order: Vec<(usize, f64)> = fused_scores.iter().enumerate().map(|(pos, &f)| (pos, f + delta_shift)).collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut taken: Vec<Option<BeamHyp>> = eligible_indices
        .iter()
        .map(|&idx| Some(std::mem::replace(&mut unique_hyps[idx], BeamHyp::default())))
        .collect();
    for (&dst_slot, (src_pos, shifted_score)) in eligible_indices.iter().zip(order) {
        let mut hyp = taken[src_pos].take().expect("unique eligible slot");
        hyp.score = shifted_score;
        unique_hyps[dst_slot] = hyp;
    }
    unique_hyps.sort_by(|a, b| b.score.total_cmp(&a.score));
    true
}

pub(crate) fn strip_spaces(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

fn is_single_char_symmetric_homocode(a: &str, b: &str) -> bool {
    const GROUPS: [&[char]; 4] = [&['你', '您'], &['他', '她', '它'], &['的', '地', '得'], &['那', '哪']];
    let (mut ai, mut bi, mut diff) = (a.chars(), b.chars(), None);
    loop {
        match (ai.next(), bi.next()) {
            (None, None) => break,
            (Some(ca), Some(cb)) if ca != cb => {
                if diff.is_some() {
                    return false;
                }
                diff = Some((ca, cb));
            }
            (Some(_), Some(_)) => {}
            _ => return false,
        }
    }
    diff.is_some_and(|(ca, cb)| GROUPS.iter().any(|g| g.contains(&ca) && g.contains(&cb)))
}

fn lattice_can_render_any(
    total_keys: usize,
    edges_by_start: &[Vec<CandidateEdge>],
    target_no_space_alts: &[String],
) -> bool {
    for alt in target_no_space_alts {
        let alt_chars: Vec<char> = alt.chars().collect();
        let (m, stride) = (alt_chars.len(), alt_chars.len() + 1);
        let mut visited = vec![false; (total_keys + 1) * stride];
        let mut offsets_at: Vec<Vec<usize>> = vec![Vec::new(); total_keys + 1];
        visited[0] = true;
        offsets_at[0].push(0);

        for pos in 0..total_keys {
            if offsets_at[pos].is_empty() {
                continue;
            }
            let cur_offsets = std::mem::take(&mut offsets_at[pos]);
            for edge in &edges_by_start[pos] {
                if edge.raw_end <= pos || edge.raw_end > total_keys {
                    continue;
                }
                for &char_off in &cur_offsets {
                    let (mut off, mut ok) = (char_off, true);
                    for ec in edge.surface.chars().filter(|c| !c.is_whitespace()) {
                        if off < m && alt_chars[off] == ec {
                            off += 1;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    let dst_idx = edge.raw_end * stride + off;
                    if ok && !visited[dst_idx] {
                        visited[dst_idx] = true;
                        offsets_at[edge.raw_end].push(off);
                    }
                }
            }
        }
        if visited[total_keys * stride + m] {
            return true;
        }
    }
    false
}

fn hyp_cmp(hyp: &BeamHyp, _pangu_spacing: bool) -> String {
    strip_spaces(&hyp.rendered)
}

fn find_matching_hyp(hyps: &[BeamHyp], suffix_alts: &[String], pangu_spacing: bool) -> Option<(usize, f64, String)> {
    hyps.iter().enumerate().find_map(|(idx, hyp)| {
        let cmp = hyp_cmp(hyp, pangu_spacing);
        suffix_alts.contains(&cmp).then_some((idx + 1, hyp.score, cmp))
    })
}

/// Exact counterfactual stage-by-stage waterfall error attribution on parsed `segments`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn diagnose_waterfall_segments(
    segments: &[LatticeSegment],
    committed_history: &str,
    live_telemetry: &DecodeStepTelemetry,
    suffix_alts: &[String],
    config: &DecodeConfig,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
    lm: &ZhLm,
    companion: &CompanionAssets,
    store: &UserStore,
    pack_overlay: &PackOverlay,
    compound2_override: Option<&Compound2Map>,
) -> WaterfallCaseDiag {
    if let [LatticeSegment::Symbol { trigger }] = segments {
        let out = decode_symbol_trigger(trigger, config, companion, store);
        let top1_cmp = out.candidates.first().map(|c| strip_spaces(&c.text)).unwrap_or_default();
        let top1_score = out.candidates.first().map(|c| c.score);
        let Some((rank, m_score, m_cmp)) = out.candidates.iter().enumerate().find_map(|(idx, c)| {
            let cmp = strip_spaces(&c.text);
            suffix_alts.contains(&cmp).then_some((idx + 1, c.score, cmp))
        }) else {
            return WaterfallCaseDiag { stage: WaterfallStage::DictOrGateMiss, stage1_rank: None, score_deficit: None };
        };
        let deficit = top1_score.map(|b| b - m_score);
        let stage = if deficit.is_some_and(|d| d <= 0.15) || is_single_char_symmetric_homocode(&top1_cmp, &m_cmp) {
            WaterfallStage::HomocodeSymmetryTie
        } else {
            WaterfallStage::ModelRankMiss
        };
        return WaterfallCaseDiag { stage, stage1_rank: Some(rank), score_deficit: deficit };
    }

    let norm_history_owned = (config.traditional_output && !committed_history.is_empty())
        .then(|| crate::filter::traditional_to_simplified(committed_history));
    let committed_history: &str = norm_history_owned.as_deref().unwrap_or(committed_history);

    let scan = scan_segments(segments);
    let total_keys = scan.total_keys;
    if total_keys == 0 {
        return WaterfallCaseDiag { stage: WaterfallStage::DictOrGateMiss, stage1_rank: None, score_deficit: None };
    }

    let active_scheme = dict.scheme();
    let is_mohu_zrm = active_scheme == InputScheme::MohuZrm;
    let extras = ExtraScoringContext { compound2_override, ..Default::default() };
    let mut probe_cache = IncrementalDecodeCache::new();
    let _ = decode_lattice_with_extras(
        segments, committed_history, config, dict, lexicon, lm,
        companion, store, pack_overlay, 0, 0, &extras, Some(&mut probe_cache),
    );
    let used_two_code_pass = probe_cache.used_two_code_pass;
    let slot_caps = default_slot_caps_for(active_scheme, used_two_code_pass);
    let mode_free_two_capable = !used_two_code_pass
        && total_keys >= 4
        && segments.iter().all(|s| matches!(
            s,
            LatticeSegment::Dual { .. } | LatticeSegment::Cap { .. } | LatticeSegment::Verbatim { .. }
        ));
    let mohu_mixed_fallback = is_mohu_zrm && used_two_code_pass;

    let has_custom_phrases = !store.list_custom_phrases().is_empty();
    let reject_tails = if config.enable_user_learning && store.has_multichar_rejects() {
        store.snapshot_multichar_reject_tails()
    } else {
        HashMap::new()
    };
    let env = DecodeEnv {
        config, dict, lexicon, lm, store, pack_overlay,
        extras: &extras, reject_tail_max_len: (!reject_tails.is_empty()).then_some(&reject_tails),
        scheme: active_scheme, has_custom_phrases, has_user_signals: config.enable_user_learning, two_code_pass: used_two_code_pass,
    };

    let mut dict_buf = Vec::new();
    let mut comp2_buf = Vec::new();
    let mut unlim_edges = vec![Vec::new(); total_keys];
    let mut unlim_tails = vec![Vec::new(); total_keys];
    let unlim_caps = if is_mohu_zrm && used_two_code_pass { (usize::MAX, 0, 0) } else { UNLIMITED_SLOT_CAPS };
    populate_lattice_edges(&env, segments, total_keys, 0, scan.allow_single1, unlim_caps, &mut dict_buf, &mut comp2_buf, &mut unlim_edges, &mut unlim_tails);
    if !lattice_can_render_any(total_keys, &unlim_edges, suffix_alts) {
        if mode_free_two_capable || mohu_mixed_fallback {
            let alt_two_code = !used_two_code_pass;
            let alt_env = DecodeEnv { two_code_pass: alt_two_code, ..env };
            let alt_unlim_caps = if is_mohu_zrm && alt_two_code { (usize::MAX, 0, 0) } else { UNLIMITED_SLOT_CAPS };
            let alt_caps = default_slot_caps_for(active_scheme, alt_two_code);
            let mut two_unlim = vec![Vec::new(); total_keys];
            let mut two_tails = vec![Vec::new(); total_keys];
            populate_lattice_edges(&alt_env, segments, total_keys, 0, scan.allow_single1, alt_unlim_caps, &mut dict_buf, &mut comp2_buf, &mut two_unlim, &mut two_tails);
            if lattice_can_render_any(total_keys, &two_unlim, suffix_alts) {
                let mut two_cap = vec![Vec::new(); total_keys];
                let mut two_cap_tails = vec![Vec::new(); total_keys];
                populate_lattice_edges(&alt_env, segments, total_keys, 0, scan.allow_single1, alt_caps, &mut dict_buf, &mut comp2_buf, &mut two_cap, &mut two_cap_tails);
                if !lattice_can_render_any(total_keys, &two_cap, suffix_alts) {
                    return WaterfallCaseDiag { stage: WaterfallStage::SlotCapMiss, stage1_rank: None, score_deficit: None };
                }
                return WaterfallCaseDiag { stage: WaterfallStage::ModelRankMiss, stage1_rank: None, score_deficit: None };
            }
        }
        return WaterfallCaseDiag { stage: WaterfallStage::DictOrGateMiss, stage1_rank: None, score_deficit: None };
    }

    let mut prob_cache_opt = lm.has_fivegram().then(FivegramProbCache::new);
    let probe_mohu_pass2_rank = |prob_cache: &mut Option<FivegramProbCache>| -> Option<usize> {
        if !(is_mohu_zrm && !used_two_code_pass && mode_free_two_capable) {
            return None;
        }
        let alt_env = DecodeEnv { two_code_pass: true, ..env };
        let alt_caps = default_slot_caps_for(active_scheme, true);
        let mut two_cap = vec![Vec::new(); total_keys];
        let mut two_cap_tails = vec![Vec::new(); total_keys];
        let mut dbuf = Vec::new();
        let mut cbuf = Vec::new();
        populate_lattice_edges(&alt_env, segments, total_keys, 0, scan.allow_single1, alt_caps, &mut dbuf, &mut cbuf, &mut two_cap, &mut two_cap_tails);
        if !lattice_can_render_any(total_keys, &two_cap, suffix_alts) {
            return None;
        }
        let wf_full_dual = match segments {
            [LatticeSegment::Dual { keys }] if keys.len() == total_keys => Some(keys.as_str()),
            _ => None,
        };
        let two_pool = max_returned_cands_for(segments, config, lm, active_scheme, true, false);
        let (two_s1, _) = run_beam_dp(
            &alt_env, total_keys, wf_full_dual, committed_history, &two_cap, &two_cap_tails,
            None, false, two_pool, true, prob_cache.as_mut(), &mut BeamScratch::default(),
        );
        find_matching_hyp(&two_s1, suffix_alts, config.pangu_spacing).map(|(r, _, _)| r)
    };

    let mut cap_edges = vec![Vec::new(); total_keys];
    let mut cap_tails = vec![Vec::new(); total_keys];
    populate_lattice_edges(&env, segments, total_keys, 0, scan.allow_single1, slot_caps, &mut dict_buf, &mut comp2_buf, &mut cap_edges, &mut cap_tails);
    if !lattice_can_render_any(total_keys, &cap_edges, suffix_alts) {
        if let Some(alt_rank) = probe_mohu_pass2_rank(&mut prob_cache_opt) {
            return WaterfallCaseDiag { stage: WaterfallStage::ModelRankMiss, stage1_rank: Some(alt_rank), score_deficit: None };
        }
        return WaterfallCaseDiag { stage: WaterfallStage::SlotCapMiss, stage1_rank: None, score_deficit: None };
    }

    let max_returned_cands = max_returned_cands_for(segments, config, lm, active_scheme, used_two_code_pass, false);
    let mut nn_scratch: Option<NeuralScratch> = None;

    let wf_full_dual = match segments {
        [LatticeSegment::Dual { keys }] if keys.len() == total_keys => Some(keys.as_str()),
        _ => None,
    };
    let (stage1_all, _) = run_beam_dp(
        &env, total_keys, wf_full_dual, committed_history, &cap_edges, &cap_tails,
        None, false, max_returned_cands, true, prob_cache_opt.as_mut(), &mut BeamScratch::default(),
    );
    let stage1_rank = find_matching_hyp(&stage1_all, suffix_alts, config.pangu_spacing).map(|(r, _, _)| r);
    let mut final_hyps: Vec<BeamHyp> = stage1_all.iter().take(max_returned_cands).cloned().collect();
    if lm.has_neural() {
        let _ = maybe_rerank_with_neural_with_opts(
            committed_history, used_two_code_pass, active_scheme, lm, store, segments, &mut final_hyps, &mut nn_scratch, NeuralRerankOptions::default(), None, &[],
        );
    }

    let top1_score = final_hyps.first().map(|h| h.score);
    let final_match = find_matching_hyp(&final_hyps, suffix_alts, config.pangu_spacing)
        .or_else(|| (!lm.has_neural()).then(|| find_matching_hyp(&stage1_all, suffix_alts, config.pangu_spacing)).flatten());
    let score_deficit = top1_score.zip(final_match.as_ref()).map(|(best, (_, alt_s, _))| best - *alt_s);

    let top1_matches = |hyps: &[BeamHyp]| hyps.first().is_some_and(|h| suffix_alts.contains(&hyp_cmp(h, config.pangu_spacing)));

    let Some(s1_rank) = stage1_rank else {
        if let Some(alt_rank) = probe_mohu_pass2_rank(&mut prob_cache_opt) {
            return WaterfallCaseDiag { stage: WaterfallStage::ModelRankMiss, stage1_rank: Some(alt_rank), score_deficit: None };
        }
        return WaterfallCaseDiag { stage: WaterfallStage::BeamPruneMiss, stage1_rank: None, score_deficit: None };
    };

    if let Some(nn) = &lm.neural {
        let is_2code = stage1_all.first().is_some_and(|h| {
            is_neural_2code_regime(active_scheme, used_two_code_pass, nn.is_bpe(), committed_history.is_empty(), h)
        });
        let k_pool = neural_rerank_k_cap(nn.top_k_rerank(), max_returned_cands, lm.has_fivegram(), is_2code);
        if s1_rank > k_pool {
            return WaterfallCaseDiag { stage: WaterfallStage::RerankPoolTruncMiss, stage1_rank: Some(s1_rank), score_deficit };
        }

        let live_s1_top1_matches = live_telemetry.stage1_top1_text.as_deref().is_some_and(|t| suffix_alts.contains(&strip_spaces(t)));
        if !top1_matches(&final_hyps) && (live_s1_top1_matches || s1_rank == 1) {
            return WaterfallCaseDiag {
                stage: WaterfallStage::NeuralFlipRegression,
                stage1_rank: Some(if live_s1_top1_matches { 1 } else { s1_rank }),
                score_deficit,
            };
        }

        let base_s1_pool: Vec<BeamHyp> = stage1_all.iter().take(max_returned_cands).cloned().collect();

        for (enabled, opts, stage) in [
            (true, NeuralRerankOptions { ignore_gate: true, relax_guards: false, force_exact_log_z: false }, WaterfallStage::NeuralGateBlock),
            (true, NeuralRerankOptions { ignore_gate: true, relax_guards: true, force_exact_log_z: false }, WaterfallStage::NeuralGuardBlock),
            (!nn.exact_log_z(), NeuralRerankOptions { ignore_gate: true, relax_guards: false, force_exact_log_z: true }, WaterfallStage::NeuralSnlmApproxMiss),
        ] {
            if enabled {
                let mut cf = base_s1_pool.clone();
                let _ = maybe_rerank_with_neural_with_opts(committed_history, used_two_code_pass, active_scheme, lm, store, segments, &mut cf, &mut nn_scratch, opts, None, &[]);
                if top1_matches(&cf) {
                    return WaterfallCaseDiag { stage, stage1_rank: Some(s1_rank), score_deficit };
                }
            }
        }
    }

    let top1_cmp = final_hyps.first().map(|h| hyp_cmp(h, config.pangu_spacing)).unwrap_or_default();
    let is_sym = final_match.is_some_and(|(_, _, cmp)| is_single_char_symmetric_homocode(&top1_cmp, &cmp));
    WaterfallCaseDiag {
        stage: if score_deficit.is_some_and(|d| d <= 0.15) || is_sym {
            WaterfallStage::HomocodeSymmetryTie
        } else {
            WaterfallStage::ModelRankMiss
        },
        stage1_rank: Some(s1_rank),
        score_deficit,
    }
}

pub fn append_with_pangu(target: &mut String, addition: &str, pangu_spacing: bool) {
    if addition.is_empty() {
        return;
    }
    if pangu_spacing {
        if let (Some(left), Some(right)) = (target.chars().last(), addition.chars().next()) {
            if needs_pangu_space(left, right) {
                target.push(' ');
            }
        }
    }
    target.push_str(addition);
}

pub fn needs_pangu_space(left: char, right: char) -> bool {
    (is_cjk_char(left) && right.is_ascii_alphanumeric()) || (left.is_ascii_alphanumeric() && is_cjk_char(right))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fivegram::{build_test_tcsknm03, FivegramLm};
    use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
    use crate::neural::{TinyTransformerLm, EN_ID};

    const TEST_YAML: &str = "...\n人\t2289348\tjr\n仅\t92355\tjr\n写\t109315\twf\n个\t1485568\tjg\n服\t127960\tvz\n务\t178334\ths\n调\t121390\tsmg\n用\t607554\tty\n";
    const TEST_EN: &str = "rust\trust\t-7.6\t1\ncode\tcode\t-6.6\t1\ngithub\tGitHub\t-7.0\t1\n";
    const TEST_LM: &str = concat!(
        "U\t人\t-4.7\nU\t仅\t-6.0\nU\t写\t-7.3\nU\t个\t-5.1\nU\t服\t-7.1\nU\t务\t-6.9\nU\t调\t-7.2\nU\t用\t-5.9\n",
        "B\t写个\t-2.2\nB\t服务\t-1.0\nB\t调用\t-1.1\nW\t服务\t2.0\nW\t调用\t2.0\n",
    );

    struct TestFixture {
        dict: TigerDict,
        lexicon: EnglishLexicon,
        lm: ZhLm,
        companion: CompanionAssets,
        store: UserStore,
        config: DecodeConfig,
    }

    impl TestFixture {
        fn new() -> Self {
            Self {
                dict: TigerDict::from_yaml(TEST_YAML).expect("dict"),
                lexicon: EnglishLexicon::from_tsv(TEST_EN),
                lm: ZhLm::from_tsv(TEST_LM),
                companion: CompanionAssets::empty(),
                store: UserStore::open_in_memory().expect("store"),
                config: DecodeConfig::default(),
            }
        }

        fn decode(&self, segments: &[LatticeSegment], cache: Option<&mut IncrementalDecodeCache>) -> DecodeOutput {
            self.decode_ext(segments, "", PackOverlay::empty_ref(), 0, &ExtraScoringContext::default(), cache)
        }

        #[allow(clippy::too_many_arguments)]
        fn decode_ext(
            &self,
            segments: &[LatticeSegment],
            history: &str,
            overlay: &PackOverlay,
            pack_rev: u64,
            extras: &ExtraScoringContext<'_>,
            cache: Option<&mut IncrementalDecodeCache>,
        ) -> DecodeOutput {
            decode_lattice_with_extras(
                segments, history, &self.config, &self.dict, &self.lexicon,
                &self.lm, &self.companion, &self.store, overlay, pack_rev, 0, extras, cache,
            )
        }

        fn env<'a>(&'a self, overlay: &'a PackOverlay, extras: &'a ExtraScoringContext<'a>) -> DecodeEnv<'a> {
            DecodeEnv {
                config: &self.config, dict: &self.dict, lexicon: &self.lexicon, lm: &self.lm,
                store: &self.store, pack_overlay: overlay, extras,
                reject_tail_max_len: None,
                scheme: self.dict.scheme(),
                has_custom_phrases: !self.store.list_custom_phrases().is_empty(),
                has_user_signals: self.config.enable_user_learning || extras.live_entities.is_some_and(|m| !m.is_empty()),
                two_code_pass: false,
            }
        }
    }

    fn dual(keys: &str) -> LatticeSegment {
        LatticeSegment::Dual { keys: keys.to_string() }
    }

    fn assert_candidates_eq(a: &[CandidateView], b: &[CandidateView]) {
        assert_eq!(a.len(), b.len(), "candidate count mismatch");
        for (idx, (ca, cb)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(ca.text, cb.text, "candidate #{idx} text mismatch");
            assert_eq!(ca.consumed_keys, cb.consumed_keys, "candidate #{idx} consumed_keys mismatch");
            assert!((ca.score - cb.score).abs() < 1e-9, "candidate #{idx} score mismatch: {} vs {}", ca.score, cb.score);
            assert_eq!(ca.comment, cb.comment, "candidate #{idx} comment mismatch");
        }
    }

    #[test]
    fn test_incremental_cache_hits_on_append_and_backspace() {
        let fx = TestFixture::new();
        let mut cache = IncrementalDecodeCache::new();
        let mut prev_len = 0usize;
        for keys in ["wf", "wfj", "wfjg", "wfjgvz", "wfjgvzhs"] {
            let segs = [dual(keys)];
            let (cached, uncached) = (fx.decode(&segs, Some(&mut cache)), fx.decode(&segs, None));
            assert_candidates_eq(&cached.candidates, &uncached.candidates);
            if prev_len >= 2 {
                assert_eq!(cache.last_prefix_reused_keys(), prev_len);
            }
            assert!(cache.has_cached_prefix());
            assert_eq!(cache.last_cached_key_len(), keys.len());
            prev_len = keys.len();
        }
        for keys in ["wfjgvzh", "wfjgvz", "wfjg", "wfj", "wf"] {
            let segs = [dual(keys)];
            let (cached, uncached) = (fx.decode(&segs, Some(&mut cache)), fx.decode(&segs, None));
            assert_candidates_eq(&cached.candidates, &uncached.candidates);
            assert_eq!(cache.last_prefix_reused_keys(), keys.len());
            assert_eq!(cache.last_cached_key_len(), keys.len());
        }
    }

    #[test]
    fn test_incremental_cache_hits_on_small_beam_backspace() {
        let mut fx = TestFixture::new();
        fx.config.beam_width = 12;
        let mut cache = IncrementalDecodeCache::new();
        let _ = fx.decode(&[dual("wfjgvzhs")], Some(&mut cache));
        let segs_back = [dual("wfjgvz")];
        assert_candidates_eq(&fx.decode(&segs_back, Some(&mut cache)).candidates, &fx.decode(&segs_back, None).candidates);
        assert_eq!(cache.last_prefix_reused_keys(), 6);
    }

    #[test]
    fn test_incremental_cache_hits_on_multi_segment_buffers() {
        let fx = TestFixture::new();
        let mut cache = IncrementalDecodeCache::new();
        let verb_go = || LatticeSegment::Verbatim { raw: "go".to_string(), is_open: false };
        let s1 = [verb_go(), dual("wf")];
        assert_candidates_eq(&fx.decode(&s1, Some(&mut cache)).candidates, &fx.decode(&s1, None).candidates);
        assert_eq!(cache.last_cached_key_len(), 4);

        let s2 = [verb_go(), dual("wfjg")];
        assert_candidates_eq(&fx.decode(&s2, Some(&mut cache)).candidates, &fx.decode(&s2, None).candidates);
        assert_eq!(cache.last_prefix_reused_keys(), 4);

        let s3 = [verb_go(), dual("wfj")];
        assert_candidates_eq(&fx.decode(&s3, Some(&mut cache)).candidates, &fx.decode(&s3, None).candidates);
        assert_eq!(cache.last_prefix_reused_keys(), 5);

        let cap_gh = || LatticeSegment::Cap { raw: "GitHub".to_string(), explicit_close: true };
        let c1 = [cap_gh(), dual("wf")];
        assert_candidates_eq(&fx.decode(&c1, Some(&mut cache)).candidates, &fx.decode(&c1, None).candidates);
        let c2 = [cap_gh(), dual("wfjg")];
        assert_candidates_eq(&fx.decode(&c2, Some(&mut cache)).candidates, &fx.decode(&c2, None).candidates);
        assert_eq!(cache.last_prefix_reused_keys(), 8);
    }

    #[test]
    fn test_partial_prefix_candidates_and_consumed_keys() {
        let fx = TestFixture::new();
        let out = fx.decode(&[dual("wfjgvzhs")], None);
        assert_eq!((&out.candidates[0].text[..], out.candidates[0].consumed_keys), ("写个服务", 8));

        let first_partial_idx = out.candidates.iter().position(|c| c.consumed_keys < 8).unwrap();
        assert!(out.candidates[..first_partial_idx].iter().all(|c| c.consumed_keys == 8));
        let partials = &out.candidates[first_partial_idx..];
        assert!(!partials.is_empty() && partials.len() <= 3);
        for p in partials {
            assert!(p.consumed_keys > 0 && p.consumed_keys < 8);
            assert_eq!(p.comment.as_deref(), Some("前段上屏"));
        }
        assert_eq!((&partials[0].text[..], partials[0].consumed_keys), ("写", 2));
        assert_eq!((&partials[1].text[..], partials[1].consumed_keys), ("写个", 4));
        assert_eq!((&partials[2].text[..], partials[2].consumed_keys), ("写个服", 6));

        assert!(fx.decode(&[dual("wf")], None).candidates.iter().all(|c| c.consumed_keys == 2));
        let open_verb = fx.decode(&[dual("wfjg"), LatticeSegment::Verbatim { raw: "go".into(), is_open: true }], None);
        assert!(open_verb.candidates.iter().all(|c| c.consumed_keys == 6));
    }

    #[test]
    fn test_cap_overshoot_guard() {
        let fx = TestFixture::new();
        let cap_out = fx.decode(&[LatticeSegment::Cap { raw: "GitHubwf".into(), explicit_close: false }], None);
        assert_eq!(cap_out.candidates[0].text, "GitHub 写");
        assert_eq!(cap_out.candidates[0].spans.len(), 2);
        assert_eq!((cap_out.candidates[0].spans[0].kind, &cap_out.candidates[0].spans[0].surface[..]), (SpanKind::EngCap, "GitHub"));

        let en_lead = fx.decode(&[dual("githubwfjgvzhs")], None);
        assert_eq!(en_lead.candidates[0].spans[0].kind, SpanKind::EngAuto);
    }

    #[test]
    fn test_page_size_expands_returned_full_candidates_and_score_decomposition() {
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml("...\n人\t2289348\tjr\n仅\t92355\tjr\n仁\t51200\tjr\n仇\t31000\tjr\n").unwrap();
        let segs = [dual("jrjrjr")];
        let mut cache = IncrementalDecodeCache::new();

        assert_eq!(fx.config.page_size, 8);
        let out8 = fx.decode(&segs, Some(&mut cache));
        let full8: Vec<&CandidateView> = out8.candidates.iter().filter(|c| c.consumed_keys == out8.active_key_count).collect();
        assert_eq!(full8.len(), 8);

        fx.config.page_size = 16;
        let out16 = fx.decode(&segs, Some(&mut cache));
        let full16: Vec<&CandidateView> = out16.candidates.iter().filter(|c| c.consumed_keys == out16.active_key_count).collect();
        assert_eq!(full16.len(), 16);
        for (a, b) in full8.iter().zip(full16.iter().take(8)) {
            assert_eq!(a.text, b.text);
            assert!((a.score - b.score).abs() < 1e-12);
        }
        for cand in &full16 {
            let channel_score: f64 = cand.spans.iter().map(|sp| sp.total_span_score - sp.lm_score).sum();
            let lm_score = cand.score - channel_score;
            assert!(((lm_score + channel_score) - cand.score).abs() < 1e-12);
        }
    }

    #[test]
    fn test_neural_rerank_margin_gate_flip_and_en_hijack_guard() {
        let mut fx = TestFixture::new();
        let segs_jr = [dual("jr")];
        let base_out = fx.decode(&segs_jr, None);
        assert_eq!((&base_out.candidates[0].text[..], &base_out.candidates[1].text[..]), ("人", "仅"));
        let stage1_max = base_out.candidates[0].score;
        let stage1_gap = stage1_max - base_out.candidates[1].score;
        assert!(stage1_gap > 0.1);

        let cfg_gated = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: (stage1_gap * 0.5) as f32, ..SyntheticConfig::default() };
        fx.lm.set_neural(TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&cfg_gated, &['人', '仅'], &[(6, -8.0), (7, 8.0)], true)).unwrap());
        let gated_out = fx.decode(&segs_jr, None);
        assert_eq!(gated_out.candidates[0].text, "人");
        assert!((gated_out.candidates[0].score - stage1_max).abs() < 1e-12);

        let mut cache = IncrementalDecodeCache::new();
        fx.lm.neural.as_mut().unwrap().override_params(Some(1.0), Some(0.0), Some((stage1_gap + 5.0) as f32));
        let flipped_out = fx.decode(&segs_jr, Some(&mut cache));
        assert_eq!((&flipped_out.candidates[0].text[..], &flipped_out.candidates[1].text[..]), ("仅", "人"));
        assert!((flipped_out.candidates[0].score - stage1_max).abs() < 1e-9);
        assert!(cache.neural_scratch.is_some());

        let mut hfx = TestFixture::new();
        hfx.dict = TigerDict::from_yaml("...\n甲\t2000000\tab\n乙\t2000000\tef\n").unwrap();
        hfx.lexicon = EnglishLexicon::from_tsv("abef\tabef\t-5.5\t1\n");
        hfx.lm = ZhLm::from_tsv("U\t甲\t-4.5\nU\t乙\t-4.5\nB\t甲乙\t-1.2\nW\t甲乙\t1.4\n");

        let segs_hijack = [dual("abef")];
        let pre_nn = hfx.decode(&segs_hijack, None);
        assert_eq!(pre_nn.candidates[0].text, "甲乙");
        assert!(pre_nn.candidates.iter().any(|c| c.text == "abef" && c.spans.iter().any(|s| s.kind == SpanKind::EngAuto)));

        let cfg_hijack = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: 50.0, ..SyntheticConfig::default() };
        hfx.lm.set_neural(TinyTransformerLm::from_bytes(
            build_synthetic_tgrnn01(&cfg_hijack, &['甲', '乙'], &[(EN_ID as usize, 25.0), (6, -10.0), (7, -10.0)], true),
        ).unwrap());
        let guarded_out = hfx.decode(&segs_hijack, None);
        assert_eq!(guarded_out.candidates[0].text, "甲乙");

        let diag = diagnose_waterfall_segments(
            &segs_hijack, "", &guarded_out.telemetry, &["abef".to_string()],
            &hfx.config, &hfx.dict, &hfx.lexicon, &hfx.lm, &hfx.companion, &hfx.store, PackOverlay::empty_ref(), None,
        );
        assert_eq!(diag.stage, WaterfallStage::NeuralGuardBlock);
    }

    #[test]
    fn test_2code_cruise_pass_and_rare4_suppression() {
        let fx = TestFixture::new();
        let segs10_2c = [dual("wfjgvzsmty")];
        let mut cache_2c = IncrementalDecodeCache::new();
        let _ = fx.decode(&segs10_2c, Some(&mut cache_2c));
        assert!(cache_2c.used_two_code_pass);

        let mut rfx = TestFixture::new();
        rfx.dict = TigerDict::from_yaml("...\n𠭶\t50\tabcd\n我\t2000000\tabcd\n").unwrap();
        rfx.lm = ZhLm::from_tsv("U\t我\t-4.5\n");
        rfx.config.rare4_protection_bonus = 0.6;

        let out_std = rfx.decode(&[dual("abcd")], None);
        let rare_std = out_std.candidates.iter().find(|c| c.text == "𠭶").unwrap();
        assert!((rare_std.spans[0].tier_delta - 1.15).abs() < 1e-9);

        let (td_rare_std, _) = compute_zh_char_channel('𠭶', SpanKind::Primary4, false, false, 2, 4, 4, false, false, InputScheme::Tiger, 0.0, &rfx.lm, &rfx.config);
        let (td_rare_2c, _) = compute_zh_char_channel('𠭶', SpanKind::Primary4, false, false, 2, 4, 4, false, true, InputScheme::Tiger, 0.0, &rfx.lm, &rfx.config);
        let (td_common_2c, _) = compute_zh_char_channel('我', SpanKind::Primary4, false, false, 1, 4, 4, false, true, InputScheme::Tiger, 0.0, &rfx.lm, &rfx.config);
        assert!((td_rare_std - 1.15).abs() < 1e-9);
        assert!((td_rare_2c - 0.55).abs() < 1e-9);
        assert!((td_common_2c - 1.15).abs() < 1e-9);
    }

    #[test]
    fn test_ni_outranks_nin_on_jx_preserving_jxy() {
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml("...\n谢\t500000\tsz\n你\t1150732\tjx\n你\t256\tjxyx\n您\t70259\tjxy\n您\t397\tjxyh\n").unwrap();
        fx.lm = ZhLm::from_tsv("U\t谢\t-5.0\nU\t你\t-4.5\nU\t您\t-4.6\nB\t谢谢\t-0.8\nB\t谢你\t-2.4\nB\t谢您\t-1.2\nW\t谢谢\t1.8\n");
        let cfg_nn = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: 50.0, ..SyntheticConfig::default() };
        fx.lm.set_neural(TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&cfg_nn, &['谢', '你', '您'], &[(7, -8.0), (8, 20.0)], true)).unwrap());

        let out = fx.decode(&[dual("szszjx")], None);
        assert_eq!(out.candidates[0].text, "谢谢你");
        assert!(out.candidates.iter().any(|c| c.text == "谢谢您"));
        assert_eq!(fx.decode(&[dual("jx")], None).candidates[0].text, "你");
        assert_eq!(fx.decode(&[dual("szszjxy")], None).candidates[0].text, "谢谢您");
        assert_eq!(fx.decode(&[dual("jxyh")], None).candidates[0].text, "您");
    }

    #[test]
    fn test_orthogonal_convex_fusion_user_delta_isolation_and_unk_guard() {
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml("...\n甲\t2000000\taa\n丙\t1000000\taa\n乙\t2000000\tbb\n丁\t1000000\tbb\n").unwrap();
        fx.lm = ZhLm::from_tsv("U\t甲\t-6.0\nU\t丙\t-5.0\nU\t乙\t-6.0\nU\t丁\t-5.0\nB\t甲乙\t-2.0\nB\t丙丁\t-1.2\nW\t甲乙\t3.0\n");

        let base = fx.decode(&[dual("aabb")], None);
        assert_eq!((&base.candidates[0].text[..], &base.candidates[1].text[..]), ("甲乙", "丙丁"));
        let s1_gap = base.candidates[0].score - base.candidates[1].score;
        assert!(s1_gap > 1.5 && s1_gap < 2.6);

        let cfg_nn = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: 20.0, ..SyntheticConfig::default() };
        let mut nn = TinyTransformerLm::from_bytes(
            build_synthetic_tgrnn01(&cfg_nn, &['甲', '乙', '丙', '丁'], &[(6, 0.0), (7, 0.0), (8, 1.25), (9, 1.25)], true),
        ).unwrap();
        nn.override_fusion_params(Some(0.0), Some(0.0), Some(0.0));
        fx.lm.set_neural(nn);
        let out_add = fx.decode(&[dual("aabb")], None);
        assert!(out_add.telemetry.neural_escalated && out_add.candidates[0].text == "丙丁");

        fx.lm.neural.as_mut().unwrap().override_fusion_params(Some(0.5), Some(0.0), Some(0.0));
        let out_orth = fx.decode(&[dual("aabb")], None);
        assert!(out_orth.telemetry.neural_escalated && out_orth.candidates[0].text == "甲乙");

        let mut ufx = TestFixture::new();
        let base_jr = ufx.decode(&[dual("jr")], None);
        assert_eq!((&base_jr.candidates[0].text[..], &base_jr.candidates[1].text[..]), ("人", "仅"));
        let model_gap = base_jr.candidates[0].score - base_jr.candidates[1].score;
        assert!(model_gap > 0.2);

        let cfg_u = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: (model_gap + 0.8) as f32, ..SyntheticConfig::default() };
        ufx.lm.set_neural(TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&cfg_u, &['人', '仅'], &[(6, 0.0), (7, 3.0)], true)).unwrap());

        let entities = HashMap::from([("人".to_string(), 4.0)]);
        let extras = ExtraScoringContext { live_entities: Some(&entities), ..Default::default() };
        let out_user = ufx.decode_ext(&[dual("jr")], "", PackOverlay::empty_ref(), 0, &extras, None);
        assert!(out_user.telemetry.neural_escalated && out_user.candidates[0].text == "人");

        ufx.lm.set_neural(TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&cfg_u, &['仅'], &[(6, 20.0)], true)).unwrap());
        assert_eq!(ufx.decode(&[dual("jr")], None).candidates[0].text, "人");
    }

    #[test]
    fn test_backoff_aware_gate_tau_escalates_on_5g_backoff_and_skips_on_observed_4gram() {
        let build_5g = |include_4gram_jia: bool| {
            let quad: &[crate::fivegram::TestNgramBlock<'_>] = if include_4gram_jia { &[(&[3, 4, 5], 0, &[(6, 225)])] } else { &[] };
            build_test_tcsknm03(
                &[("<unk>", 10), ("<s>", 20), ("</s>", 20), ("我", 220), ("们", 210), ("的", 240), ("甲", 180), ("乙", 180)],
                [&[(&[5], 0, &[(6, 225), (7, 195)])], &[], quad, &[]],
            )
        };

        let yaml = "...\n我\t2000000\taa\n们\t2000000\tbb\n的\t2000000\tcc\n甲\t2000000\tdd\n乙\t1000000\tdd\n";
        let cfg_nn = SyntheticConfig { alpha_5g: 1.0, eos_w_5g: 0.0, gate_tau_5g: 1.0, ..SyntheticConfig::default() };
        let nn_bytes = build_synthetic_tgrnn01(&cfg_nn, &['我', '们', '的', '甲', '乙'], &[(9, -8.0), (10, 8.0)], true);

        let make_fx = |include_4g: bool| {
            let mut fx = TestFixture::new();
            fx.dict = TigerDict::from_yaml(yaml).unwrap();
            fx.lm = ZhLm::from_tsv("");
            fx.lm.set_fivegram(FivegramLm::from_bytes(build_5g(include_4g)).unwrap());
            let mut nn = TinyTransformerLm::from_bytes(nn_bytes.clone()).unwrap();
            nn.override_fusion_params(Some(0.0), Some(0.0), Some(1.60));
            fx.lm.set_neural(nn);
            fx
        };

        let out_bo = make_fx(false).decode(&[dual("aabbccdd")], None);
        let gap_bo = out_bo.telemetry.stage1_top2_gap.unwrap();
        assert!(gap_bo > 1.0 && gap_bo < 2.6 && out_bo.telemetry.neural_escalated);
        assert_eq!(out_bo.candidates[0].text, "我们的乙");

        let out_obs = make_fx(true).decode(&[dual("aabbccdd")], None);
        let gap_obs = out_obs.telemetry.stage1_top2_gap.unwrap();
        assert!((gap_obs - gap_bo).abs() < 1e-9 && !out_obs.telemetry.neural_escalated);
        assert_eq!(out_obs.candidates[0].text, "我们的甲");
    }

    #[test]
    fn test_astar_compound_lookahead_and_incremental_cache_parity() {
        let lm_direct = ZhLm::from_tsv("W\t虎码\t2.6\n");
        let mk_node = |ch: char, score: f64, hash: u64| ArenaNode {
            score, path_hash: hash, tokens_packed: pack_state_k0([ContextToken::Bos, ContextToken::Zh(ch)]),
            cum_user_score: 0.0, zh_tail: [ch, '\0', '\0', '\0', '\0'],
            fg_hist: [BOS_CP, ch as u32, 0, 0], prev_node: 0, edge_pos: 0, edge_idx: 0,
            span_count: 1, zh_tail_len: 1, fg_flags: pack_fg_flags(2, false, false),
        };
        let next_edge_ma = CandidateEdge::new(
            2, 4, "mn", "码", SpanKind::Primary2, 1, 0.0, None,
            EdgePayload::Zh { ch: '码', is_explicit_short: true, tier_delta: 0.0, rank_penalty: 0.0, is_amended: false, is_rescued: false },
        );
        let (mut sc, mut sh, mut ph, mut la) = (StateCountTable::default(), SeenHashTable::default(), Vec::new(), LookaheadTable::default());

        let nodes_no_la = vec![mk_node('其', -3.0, 1), mk_node('期', -3.2, 2), mk_node('虎', -3.8, 3)];
        let mut dst_no_la = Vec::new();
        prune_nodes_into(&nodes_no_la, 2, false, &[], &lm_direct, PackOverlay::empty_ref(), true, false, false, &mut sc, &mut sh, &mut ph, &mut la, &mut dst_no_la);
        assert!(dst_no_la.iter().all(|n| state_k0_last_zh_char(n.tokens_packed) != Some('虎')));

        let nodes_la = vec![mk_node('其', -3.0, 1), mk_node('期', -3.2, 2), mk_node('虎', -3.8, 3)];
        let mut dst_la = Vec::new();
        prune_nodes_into(
            &nodes_la, 2, false, std::slice::from_ref(&next_edge_ma), &lm_direct, PackOverlay::empty_ref(),
            true, false, false, &mut sc, &mut sh, &mut ph, &mut la, &mut dst_la,
        );
        let hu_node = dst_la.iter().find(|n| state_k0_last_zh_char(n.tokens_packed) == Some('虎')).unwrap();
        assert!((hu_node.score - (-3.8)).abs() < 1e-12);

        let (mut yaml, mut lm_tsv) = (String::from("...\n"), String::new());
        let (mut p_chars, mut c_chars) = (Vec::new(), Vec::new());
        for i in 0..9u32 {
            let ch = char::from_u32(0x5100 + i).unwrap();
            p_chars.push(ch);
            yaml.push_str(&format!("{ch}\t{}\tcc\n", 2_000_000 - (i as u64) * 40_000));
            lm_tsv.push_str(&format!("U\t{ch}\t{:.2}\n", -4.50 - (i as f64) * 0.05));
        }
        for i in 0..8u32 {
            let ch = char::from_u32(0x5200 + i).unwrap();
            c_chars.push(ch);
            yaml.push_str(&format!("{ch}\t{}\taa\n", 2_000_000 - (i as u64) * 40_000));
            lm_tsv.push_str(&format!("U\t{ch}\t{:.2}\n", if i == 7 { -5.35 } else { -4.50 - (i as f64) * 0.04 }));
        }
        yaml.push_str("丁\t1000000\tbbz\n写\t1000000\twfz\n个\t1000000\tjg\n");
        let (lead_p, target_c1) = (p_chars[0], c_chars[7]);
        lm_tsv.push_str(&format!(
            "U\t丁\t-4.5\nU\t写\t-4.5\nU\t个\t-4.5\nB\t{target_c1}丁\t-0.5\nW\t{target_c1}丁\t2.6\nB\t写个\t-1.2\nW\t写个\t2.0\n"
        ));

        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(&yaml).unwrap();
        fx.lm = ZhLm::from_tsv(&lm_tsv);
        fx.config.beam_width = 2;

        assert_eq!(fx.decode(&[dual("ccaabb")], None).candidates[0].text, format!("{lead_p}{target_c1}丁"));

        let mut cache = IncrementalDecodeCache::new();
        for keys in [
            "cc", "cca", "ccaa", "ccaab", "ccaabb", "ccaabbw", "ccaabbwf", "ccaabbwfj",
            "ccaabbwfjg", "ccaabbwfj", "ccaabbwf", "ccaabbw", "ccaabb", "ccaab", "ccaa",
        ] {
            let segs = [dual(keys)];
            assert_candidates_eq(&fx.decode(&segs, Some(&mut cache)).candidates, &fx.decode(&segs, None).candidates);
        }
    }

    #[test]
    fn test_early_sentence_2code_funnel_and_incremental_cache_parity_pos_2_to_14() {
        for (pos, base, is_2c, exp) in [
            (1, 64, true, 128), (10, 64, true, 128), (10, 96, true, 192), (10, 128, true, 192),
            (11, 64, true, 96), (16, 64, true, 96), (11, 96, true, 144), (16, 96, true, 144),
            (17, 64, true, 64), (17, 96, true, 96), (4, 64, false, 64),
        ] {
            assert_eq!(funnel_beam_at(pos, base, is_2c), exp);
        }

        let lm_empty = ZhLm::from_tsv("");
        let mk_same_state = |idx: u64| ArenaNode {
            score: -(idx as f64) * 0.1, path_hash: 100 + idx,
            tokens_packed: pack_state_k0([ContextToken::Bos, ContextToken::Zh('甲')]),
            cum_user_score: 0.0, zh_tail: ['甲', '\0', '\0', '\0', '\0'],
            fg_hist: [BOS_CP, '甲' as u32, 0, 0], prev_node: 0, edge_pos: 0, edge_idx: 0,
            span_count: 1, zh_tail_len: 1, fg_flags: pack_fg_flags(2, false, false),
        };
        let (mut sc, mut sh, mut ph, mut la) = (StateCountTable::default(), SeenHashTable::default(), Vec::new(), LookaheadTable::default());
        for (has_fg, ef, exp_len) in [(false, false, 3), (false, true, 5), (true, false, 5), (true, true, 7)] {
            let nodes: Vec<ArenaNode> = (0..10).map(mk_same_state).collect();
            let mut dst = Vec::new();
            prune_nodes_into(&nodes, 16, has_fg, &[], &lm_empty, PackOverlay::empty_ref(), true, false, ef, &mut sc, &mut sh, &mut ph, &mut la, &mut dst);
            assert_eq!(dst.len(), exp_len);
        }

        let slot_codes = ["aazz", "bbzz", "cczz", "ddzz", "eezz", "ffzz", "ggzz", "hhzz", "iizz"];
        let (mut yaml, mut lm_tsv, mut slot_chars) = (String::from("...\n"), String::new(), Vec::new());
        for (s_idx, code) in slot_codes.iter().enumerate() {
            let mut chars = Vec::new();
            for i in 0..6u32 {
                let ch = char::from_u32(0x5300 + (s_idx as u32) * 16 + i).unwrap();
                chars.push(ch);
                yaml.push_str(&format!("{ch}\t{}\t{code}\n", 2_000_000 - (i as u64) * 50_000));
                lm_tsv.push_str(&format!("U\t{ch}\t{:.2}\n", -4.60 - (i as f64) * 0.08));
            }
            slot_chars.push(chars);
        }
        lm_tsv.push_str(&format!(
            "W\t{}{}{}\t2.10\nB\t{}{}\t-0.90\nB\t{}{}\t-0.90\nW\t{}{}\t2.00\n",
            slot_chars[2][4], slot_chars[3][3], slot_chars[4][2],
            slot_chars[2][4], slot_chars[3][3],
            slot_chars[3][3], slot_chars[4][2],
            slot_chars[5][5], slot_chars[6][1],
        ));

        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(&yaml).unwrap();
        fx.lm = ZhLm::from_tsv(&lm_tsv);
        fx.config.beam_width = 64;

        let full_keys = "aabbccddeeffgghhii";
        let mut cache = IncrementalDecodeCache::new();
        for len in (2..=18).chain((2..=17).rev()).chain([2, 4, 6, 8, 10, 12, 14, 16, 18, 12, 10, 6, 2]) {
            let segs = [dual(&full_keys[..len])];
            assert_candidates_eq(&fx.decode(&segs, Some(&mut cache)).candidates, &fx.decode(&segs, None).candidates);
        }
    }

    #[test]
    fn test_left_context_rolling_cache_lm_prior_and_function_char_exclusion() {
        let yaml = concat!(
            "...\n甲\t2000000\taazz\n量\t1500000\taazz\n乙\t2000000\tbbzz\n子\t1500000\tbbzz\n",
            "丙\t2000000\tcczz\n纠\t1500000\tcczz\n丁\t2000000\tddzz\n缠\t1500000\tddzz\n我\t2000000\teezz\n的\t2000000\tffzz\n",
        );
        let lm_tsv = concat!(
            "U\t甲\t-5.0\nU\t量\t-5.2\nU\t乙\t-5.0\nU\t子\t-5.2\nU\t丙\t-5.0\nU\t纠\t-5.2\nU\t丁\t-5.0\nU\t缠\t-5.2\nU\t我\t-4.0\nU\t的\t-4.0\n",
            "B\t甲乙\t-1.4\nB\t乙丙\t-1.4\nB\t丙丁\t-1.4\nB\t量子\t-1.5\nB\t子纠\t-1.5\nB\t纠缠\t-1.5\nB\t我的\t-1.0\n",
        );
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(yaml).unwrap();
        fx.lm = ZhLm::from_tsv(lm_tsv);
        let extras = ExtraScoringContext::default();

        let out_no_hist = fx.decode(&[dual("aabbccdd")], None);
        assert_eq!((&out_no_hist.candidates[0].text[..], &out_no_hist.candidates[1].text[..]), ("甲乙丙丁", "量子纠缠"));
        let base_model_gap = out_no_hist.candidates[0].score - out_no_hist.candidates[1].score;
        assert!(base_model_gap > 0.5 && base_model_gap < 1.8);

        let hist = "刚才讨论了量子纠缠现象。";
        let out_with_hist = fx.decode_ext(&[dual("aabbccdd")], hist, PackOverlay::empty_ref(), 0, &extras, None);
        assert_eq!(out_with_hist.candidates[0].text, "量子纠缠");
        assert!(((out_with_hist.candidates[0].score - out_no_hist.candidates[1].score) - 2.00).abs() < 1e-6);

        let cfg_nn = SyntheticConfig { alpha_3g: 0.4, eos_w_3g: 0.0, gate_tau_3g: 0.2, ..SyntheticConfig::default() };
        let nn_bytes = build_synthetic_tgrnn01(
            &cfg_nn,
            &['甲', '乙', '丙', '丁', '量', '子', '纠', '缠'],
            &[(6, 0.1), (7, 0.1), (8, 0.1), (9, 0.1), (10, 0.0), (11, 0.0), (12, 0.0), (13, 0.0)],
            true,
        );
        let mut nn = TinyTransformerLm::from_bytes(nn_bytes).unwrap();
        nn.override_fusion_params(Some(0.5), Some(0.0), Some(0.0));
        fx.lm.set_neural(nn);

        let out_nn_hist = fx.decode_ext(&[dual("aabbccdd")], hist, PackOverlay::empty_ref(), 0, &extras, None);
        assert!(out_nn_hist.telemetry.neural_escalated && out_nn_hist.candidates[0].text == "量子纠缠");

        let mut fx_fn = TestFixture::new();
        fx_fn.dict = TigerDict::from_yaml(yaml).unwrap();
        fx_fn.lm = ZhLm::from_tsv(lm_tsv);
        let out_fn_empty = fx_fn.decode(&[dual("eeff")], None);
        let out_fn_hist = fx_fn.decode_ext(&[dual("eeff")], "我的你的他的这里是的。", PackOverlay::empty_ref(), 0, &extras, None);
        assert_eq!((&out_fn_empty.candidates[0].text[..], &out_fn_hist.candidates[0].text[..]), ("我的", "我的"));
        assert!((out_fn_hist.candidates[0].score - out_fn_empty.candidates[0].score).abs() < 1e-9);
    }

    #[test]
    fn test_neural_cancel_token_preemption_preserves_uncorrupted_stage1_candidates() {
        use std::sync::atomic::{AtomicU64, Ordering};

        let fx_s1 = TestFixture::new();
        let stage1_out = fx_s1.decode(&[dual("jr")], None);
        assert_eq!((&stage1_out.candidates[0].text[..], &stage1_out.candidates[1].text[..]), ("人", "仅"));
        assert!(!stage1_out.telemetry.neural_escalated);

        let cfg_nn = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: 20.0, ..SyntheticConfig::default() };
        let mut fx_nn = TestFixture::new();
        fx_nn.lm.set_neural(TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&cfg_nn, &['人', '仅'], &[(6, 0.0), (7, 8.0)], true)).unwrap());

        let latest_seq = AtomicU64::new(42);
        let mut cache = IncrementalDecodeCache::new();

        let cancelled_extras = ExtraScoringContext { cancel_token: Some(NeuralCancelToken::new(&latest_seq, 41)), ..Default::default() };
        let out_cancelled = fx_nn.decode_ext(&[dual("jr")], "", PackOverlay::empty_ref(), 0, &cancelled_extras, Some(&mut cache));
        assert!(!out_cancelled.telemetry.neural_escalated);
        assert_candidates_eq(&out_cancelled.candidates, &stage1_out.candidates);

        let active_extras = ExtraScoringContext { cancel_token: Some(NeuralCancelToken::new(&latest_seq, 42)), ..Default::default() };
        let out_active = fx_nn.decode_ext(&[dual("jr")], "", PackOverlay::empty_ref(), 0, &active_extras, Some(&mut cache));
        assert!(out_active.telemetry.neural_escalated && out_active.candidates[0].text == "仅");

        latest_seq.store(43, Ordering::Relaxed);
        let out_cancelled_2 = fx_nn.decode_ext(&[dual("jr")], "", PackOverlay::empty_ref(), 0, &active_extras, None);
        assert!(!out_cancelled_2.telemetry.neural_escalated);
        assert_candidates_eq(&out_cancelled_2.candidates, &stage1_out.candidates);
    }

    #[test]
    fn test_zh_compound2_zero_distortion_rescue_cache_parity_and_std_untouched() {
        let mut yaml = String::from("...\n甲\t2000000\taazz\n乙\t2000000\tbbzz\n");
        let mut lm_tsv = String::from("U\t甲\t-4.50\nU\t乙\t-4.50\n");
        let c_chars: Vec<char> = (0..4u32).map(|i| char::from_u32(0x5600 + i).unwrap()).collect();
        let d_chars: Vec<char> = (0..4u32).map(|i| char::from_u32(0x5610 + i).unwrap()).collect();
        for (code, chars) in [("cczz", &c_chars), ("ddzz", &d_chars)] {
            for (i, &ch) in chars.iter().enumerate() {
                yaml.push_str(&format!("{ch}\t{}\t{code}\n", 2_000_000 - i * 20_000));
                lm_tsv.push_str(&format!("U\t{ch}\t{:.2}\n", -4.50 - (i as f64) * 0.02));
            }
        }
        for i in 0..14u32 {
            let ch = char::from_u32(0x5620 + i).unwrap();
            yaml.push_str(&format!("{ch}\t{}\teezz\n", 2_000_000 - (i as usize) * 30_000));
            lm_tsv.push_str(&format!("U\t{ch}\t{:.2}\n", -4.50 - (i as f64) * 0.02));
        }
        yaml.push_str("仿\t50000\teezz\n射\t1500000\tffzz\n");
        lm_tsv.push_str("U\t仿\t-10.20\nU\t射\t-10.00\nB\t仿射\t-0.10\nW\t仿射\t2.50\n");
        for i in 0..3u32 {
            let ch = char::from_u32(0x5640 + i).unwrap();
            yaml.push_str(&format!("{ch}\t{}\tggzz\n", 2_000_000 - (i as usize) * 30_000));
            lm_tsv.push_str(&format!("U\t{ch}\t{:.2}\n", -4.60 - (i as f64) * 0.03));
        }
        yaml.push_str("低\t120000\tggzz\n秩\t1200000\thhzz\n微\t1500000\tiizz\n调\t1500000\tjjzz\n");
        lm_tsv.push_str("U\t低\t-7.80\nU\t秩\t-8.50\nB\t低秩\t-0.30\nW\t低秩\t2.10\nU\t微\t-5.00\nU\t调\t-5.00\nB\t微调\t-0.80\nW\t微调\t2.12\n");

        let dict = TigerDict::from_yaml(&yaml).unwrap();
        let lm_no_bridge = ZhLm::from_tsv(&lm_tsv);
        let mut lm_with_bridge = ZhLm::from_tsv(&lm_tsv);
        lm_with_bridge.build_compound2_index(&dict);

        assert_eq!(dict.active_rank_of("ee", '仿', SpanKind::Primary2), 15);
        assert!(lm_with_bridge.lookup_compound2(*b"eeff").iter().any(|e| e.c1 == '仿' && e.c2 == '射' && e.dict_rank1 == 15 && e.dict_rank2 == 1));

        let expected12 = format!("甲乙{}{}仿射", c_chars[0], d_chars[0]);
        let segs12 = [dual("aabbccddeeff")];

        let mut fx_no_bridge = TestFixture::new();
        fx_no_bridge.dict = TigerDict::from_yaml(&yaml).unwrap();
        fx_no_bridge.lm = lm_no_bridge;
        fx_no_bridge.config.beam_width = 4;
        assert!(!fx_no_bridge.decode(&segs12, None).candidates.iter().any(|c| c.text == expected12));

        fx_no_bridge.config.beam_width = 512;
        let oracle_out = fx_no_bridge.decode(&segs12, None);
        assert_eq!(oracle_out.candidates[0].text, expected12);

        let mut fx_bridge = TestFixture::new();
        fx_bridge.dict = TigerDict::from_yaml(&yaml).unwrap();
        fx_bridge.lm = lm_with_bridge;
        fx_bridge.config.beam_width = 4;
        let rescued_out = fx_bridge.decode(&segs12, None);
        assert_eq!(rescued_out.candidates[0].text, expected12);
        assert!((rescued_out.candidates[0].score - oracle_out.candidates[0].score).abs() < 1e-12);
        assert_eq!(rescued_out.candidates[0].spans.len(), 6);
        for (sp_r, sp_o) in rescued_out.candidates[0].spans.iter().zip(oracle_out.candidates[0].spans.iter()) {
            assert_eq!((&sp_r.raw_code, &sp_r.surface, sp_r.kind, sp_r.dict_rank), (&sp_o.raw_code, &sp_o.surface, sp_o.kind, sp_o.dict_rank));
            assert!((sp_r.lm_score - sp_o.lm_score).abs() < 1e-12 && (sp_r.tier_delta - sp_o.tier_delta).abs() < 1e-12);
            assert!((sp_r.rank_penalty - sp_o.rank_penalty).abs() < 1e-12 && (sp_r.total_span_score - sp_o.total_span_score).abs() < 1e-12);
        }
        assert_eq!((&rescued_out.candidates[0].spans[4].raw_code[..], &rescued_out.candidates[0].spans[4].surface[..], rescued_out.candidates[0].spans[4].dict_rank), ("ee", "仿", 15));
        assert_eq!((&rescued_out.candidates[0].spans[5].raw_code[..], &rescued_out.candidates[0].spans[5].surface[..], rescued_out.candidates[0].spans[5].dict_rank), ("ff", "射", 1));

        let extras = ExtraScoringContext::default();
        let full_keys = "aabbccddeeffgghhiijj";
        let mut cache = IncrementalDecodeCache::new();
        for len in (1..=20).chain((1..=19).rev()).chain([4, 8, 12, 16, 20, 14, 10, 6]) {
            let segs = [dual(&full_keys[..len])];
            assert_candidates_eq(&fx_bridge.decode(&segs, Some(&mut cache)).candidates, &fx_bridge.decode(&segs, None).candidates);
        }

        let std_full_keys = "aazzbbzzeezzffzzgghhzzii";
        fx_no_bridge.config.beam_width = 48;
        fx_bridge.config.beam_width = 48;
        let (std_no_bridge, std_with_bridge) = (fx_no_bridge.decode(&[dual("aazzbbzzeezzffzz")], None), fx_bridge.decode(&[dual("aazzbbzzeezzffzz")], None));
        assert_candidates_eq(&std_no_bridge.candidates, &std_with_bridge.candidates);

        let (mut std_edges, mut std_tails) = (vec![Vec::new(); std_full_keys.len()], vec![Vec::new(); std_full_keys.len()]);
        populate_lattice_edges(&fx_bridge.env(PackOverlay::empty_ref(), &extras), &[dual(std_full_keys)], std_full_keys.len(), 0, false, DEFAULT_SLOT_CAPS, &mut Vec::new(), &mut Vec::new(), &mut std_edges, &mut std_tails);
        assert!(std_edges.iter().flatten().all(|e| !matches!(e.payload, EdgePayload::ZhCompound2 { .. })));
    }

    #[test]
    fn test_bos_initial_backoff_gate_and_isolated_2char_anti_flip_guard() {
        let bos_5g = build_test_tcsknm03(
            &[("<unk>", 10), ("<s>", 20), ("</s>", 20), ("甲", 190), ("乙", 180), ("丙", 200), ("丁", 200), ("东", 200), ("欧", 190), ("区", 188)],
            [&[(&[1], 0, &[(3, 225), (4, 195)]), (&[7], 0, &[(8, 220), (9, 210)])], &[], &[], &[]],
        );

        let cfg_nn = SyntheticConfig { alpha_5g: 1.0, eos_w_5g: 0.0, gate_tau_5g: 1.0, ..SyntheticConfig::default() };
        let nn_bytes = build_synthetic_tgrnn01(&cfg_nn, &['甲', '乙', '丙', '丁', '东', '欧', '区'], &[(6, -8.0), (7, 8.0), (11, -8.0), (12, 8.0)], true);

        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml("...\n甲\t2000000\taax\n乙\t1000000\taaz\n丙\t2000000\tbb\n丁\t2000000\tcc\n东\t2000000\try\n欧\t2000000\tnbz\n区\t1500000\tnbw\n").unwrap();
        fx.lm = ZhLm::from_tsv("W\t东欧\t0.76\nW\t东区\t0.75\n");
        fx.lm.set_fivegram(FivegramLm::from_bytes(bos_5g).unwrap());
        let mut nn = TinyTransformerLm::from_bytes(nn_bytes).unwrap();
        nn.override_fusion_params(Some(0.0), Some(0.0), Some(0.0));
        fx.lm.set_neural(nn);

        let out_bos = fx.decode(&[dual("aabbcc")], None);
        assert!(out_bos.telemetry.neural_escalated && out_bos.candidates[0].text == "乙丙丁");
        assert!(!out_bos.telemetry.candidate_orthogonal_scores.is_empty());

        assert_eq!(fx.decode(&[dual("rynb")], None).candidates[0].text, "东欧");
        let out_ctx = fx.decode_ext(&[dual("rynb")], "欢迎来到", PackOverlay::empty_ref(), 0, &ExtraScoringContext::default(), None);
        assert_eq!(out_ctx.candidates[0].text, "东区");
    }

    #[test]
    fn test_store_revision_cache_invalidation_and_paired_correction_parity() {
        let mut fx = TestFixture::new();
        fx.config.enable_user_learning = true;
        let mut cache = IncrementalDecodeCache::new();

        for (step_idx, keys) in ["wf", "wfj", "wfjg", "wfjgvz", "wfjgvzhs", "wfjgvz", "wfjg"].into_iter().enumerate() {
            let segs = [dual(keys)];
            assert_candidates_eq(&fx.decode(&segs, Some(&mut cache)).candidates, &fx.decode(&segs, None).candidates);
            if step_idx >= 1 {
                assert!(cache.last_prefix_reused_keys() >= 2);
            }
        }

        let rev_before = fx.store.revision();
        let pre_en = fx.decode(&[dual("wfrust")], Some(&mut cache));
        let pre_rust_score = pre_en.candidates.iter().find(|c| c.text == "写 rust").unwrap().score;

        fx.store.record_paired_correction("rust", "rust", "竹诉");
        assert!(fx.store.revision() > rev_before);

        let post_cached = fx.decode(&[dual("wfrust")], Some(&mut cache));
        assert_candidates_eq(&post_cached.candidates, &fx.decode(&[dual("wfrust")], None).candidates);
        assert_eq!(cache.last_prefix_reused_keys(), 0);
        if let Some(post_rust) = post_cached.candidates.iter().find(|c| c.text == "写 rust") {
            assert!(post_rust.score < pre_rust_score - 0.5);
        }

        let ext_cached = fx.decode(&[dual("wfrustjg")], Some(&mut cache));
        assert_candidates_eq(&ext_cached.candidates, &fx.decode(&[dual("wfrustjg")], None).candidates);
        assert_eq!(cache.last_prefix_reused_keys(), 6);
    }

    #[test]
    fn test_stage2_eligible_resort_and_user_promoted_pool() {
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml("...\n甲\t2000000\tab\n丙\t1500000\tab\n乙\t2000000\tef\n丁\t1500000\tef\n").unwrap();
        fx.lexicon = EnglishLexicon::from_tsv("abef\tabef\t-4.2\t1\n");
        fx.lm = ZhLm::from_tsv("U\t甲\t-4.5\nU\t乙\t-4.5\nU\t丙\t-4.8\nU\t丁\t-4.8\nB\t甲乙\t-1.0\nB\t丙丁\t-1.8\nB\t甲丁\t-2.4\nW\t甲乙\t1.8\n");
        let cfg_nn = SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: 50.0, ..SyntheticConfig::default() };
        fx.lm.set_neural(TinyTransformerLm::from_bytes(
            build_synthetic_tgrnn01(&cfg_nn, &['甲', '乙', '丙', '丁'], &[(6, 2.0), (7, 2.0), (8, -12.0), (9, -12.0)], true),
        ).unwrap());

        let out_resort = fx.decode(&[dual("abef")], None);
        assert!(out_resort.telemetry.neural_escalated);
        let full_cands: Vec<&CandidateView> = out_resort.candidates.iter().filter(|c| c.consumed_keys == 4).collect();
        for pair in full_cands.windows(2) {
            assert!(pair[0].score >= pair[1].score - 1e-12);
        }

        let mut fx2 = TestFixture::new();
        fx2.dict = TigerDict::from_yaml("...\n甲\t2000000\taa\n丙\t500000\taa\n乙\t2000000\tbb\n丁\t1800000\tbb\n").unwrap();
        fx2.lm = ZhLm::from_tsv("U\t甲\t-4.5\nU\t乙\t-4.5\nU\t丁\t-4.7\nU\t丙\t-9.5\nB\t甲乙\t-1.2\nB\t甲丁\t-1.5\nB\t丙丁\t-4.5\n");
        let cfg_tight = SyntheticConfig { alpha_3g: 0.5, eos_w_3g: 0.0, gate_tau_3g: 1.2, ..SyntheticConfig::default() };
        fx2.lm.set_neural(TinyTransformerLm::from_bytes(
            build_synthetic_tgrnn01(&cfg_tight, &['甲', '乙', '丙', '丁'], &[(6, 0.0), (7, 0.0), (8, 0.0), (9, 2.0)], true),
        ).unwrap());

        let entities = HashMap::from([("丙丁".to_string(), 8.8)]);
        let extras_u = ExtraScoringContext { live_entities: Some(&entities), ..Default::default() };
        assert!(fx2.decode_ext(&[dual("aabb")], "", PackOverlay::empty_ref(), 0, &extras_u, None).telemetry.neural_escalated);
    }

    #[test]
    fn test_p0_3_zh_phrase_channel_parity_and_no_2code_leak_in_std() {
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml("...\n词\t50000\tsz\n库\t50000\txyc\n").unwrap();
        fx.lm = ZhLm::from_tsv("U\t词\t-5.0\nU\t库\t-5.2\nB\t词库\t-1.8\n");
        fx.lexicon = EnglishLexicon::minimal_fallback();
        let extras = ExtraScoringContext::default();

        let dir = std::env::temp_dir().join(format!("tiger_dec_p03_{}", std::process::id()));
        let pdir = dir.join("packs/p03");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&pdir).unwrap();
        std::fs::write(pdir.join("manifest.json"), r#"{"id":"p03","zh_phrases":"zh.tsv"}"#).unwrap();
        std::fs::write(pdir.join("zh.tsv"), "词库\t1.80\n").unwrap();
        let mgr = crate::packs::PackManager::discover(&dir, None);
        let (ov, ov_rev) = mgr.resolve_overlay(&["p03".to_string()], &fx.dict);

        let (mut std_edges, mut std_tails) = (vec![Vec::new(); 4], vec![Vec::new(); 4]);
        populate_lattice_edges(&fx.env(&ov, &extras), &[dual("szxy")], 4, 0, false, DEFAULT_SLOT_CAPS, &mut Vec::new(), &mut Vec::new(), &mut std_edges, &mut std_tails);
        assert!(!std_edges[0].iter().any(|e| matches!(e.payload, EdgePayload::ZhPhrase { .. })));

        let out_with_overlay = fx.decode_ext(&[dual("szxyc")], "", &ov, ov_rev, &extras, None);
        let mut lm_only_ov = PackOverlay::default();
        lm_only_ov.zh_phrases_short = ov.zh_phrases_short.clone();
        let out_char_by_char = fx.decode_ext(&[dual("szxyc")], "", &lm_only_ov, ov_rev + 1, &extras, None);
        assert_eq!((&out_with_overlay.candidates[0].text[..], &out_char_by_char.candidates[0].text[..]), ("词库", "词库"));
        assert!((out_with_overlay.candidates[0].score - out_char_by_char.candidates[0].score).abs() < 1e-12);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_p0_5_standard_5gram_total_keys_2_incremental_cache_parity() {
        let buf = build_test_tcsknm03(
            &[("<unk>", 10), ("<s>", 20), ("</s>", 20), ("甲", 200), ("乙", 180), ("丙", 190)],
            [&[], &[], &[], &[]],
        );
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml("...\n甲\t2000000\taaac\n乙\t500000\taa\n丙\t1000000\tbb\n").unwrap();
        fx.lm = ZhLm::from_tsv("U\t甲\t-4.0\nU\t乙\t-5.5\nU\t丙\t-4.5\n");
        fx.lm.set_fivegram(FivegramLm::from_bytes(buf).unwrap());

        let mut cache = IncrementalDecodeCache::new();
        let _ = fx.decode(&[dual("aa")], Some(&mut cache));
        let (cached_4, fresh_4) = (fx.decode(&[dual("aabb")], Some(&mut cache)), fx.decode(&[dual("aabb")], None));
        assert_eq!(cached_4.candidates.len(), fresh_4.candidates.len());
        for (a, b) in cached_4.candidates.iter().zip(fresh_4.candidates.iter()) {
            assert_eq!(a.text, b.text);
            assert!((a.score - b.score).abs() < 1e-12);
        }
    }

    #[test]
    fn test_p1_3_personal_entity_nin_demotion_user_score_isolation_and_align_guards() {
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml("...\n你\t1500000\tjx\n您\t70259\tjxy\n好\t1500000\tdd\n").unwrap();
        fx.lm = ZhLm::from_tsv("U\t你\t-4.5\nU\t您\t-4.8\nU\t好\t-4.5\nB\t你好\t-1.2\nB\t您好\t-1.2\n");
        fx.config.enable_user_learning = true;
        fx.store.record_personal_entity("jxdd", "您好", Some(5.0));
        assert_eq!(fx.decode(&[dual("jxdd")], None).candidates[0].text, "你好");

        let rare_yaml = "...\n甲\t2000000\taa\n𠀀\t500\tbb\n乙\t2000000\tbb\n";
        let rare_lm = "U\t甲\t-4.5\nU\t乙\t-4.5\nB\t甲乙\t-1.5\n";
        let mut fx_base = TestFixture::new();
        fx_base.dict = TigerDict::from_yaml(rare_yaml).unwrap();
        fx_base.lm = ZhLm::from_tsv(rare_lm);
        fx_base.config.enable_user_learning = false;
        let out_base = fx_base.decode(&[dual("aabb")], None);
        let base_rare = out_base.candidates.iter().find(|c| c.text == "甲𠀀").unwrap();

        let mut fx_ent = TestFixture::new();
        fx_ent.dict = TigerDict::from_yaml(rare_yaml).unwrap();
        fx_ent.lm = ZhLm::from_tsv(rare_lm);
        fx_ent.config.enable_user_learning = true;
        fx_ent.store.record_personal_entity("aabb", "甲𠀀", Some(3.0));
        let out_ent = fx_ent.decode(&[dual("aabb")], None);
        let ent_idx = out_ent.candidates.iter().position(|c| c.text == "甲𠀀").unwrap();
        let (_, ent_user_score) = out_ent.telemetry.candidate_orthogonal_scores[ent_idx];
        assert!(((out_ent.candidates[ent_idx].score - ent_user_score) - base_rare.score).abs() < 1e-9);

        let std_cfg = DecodeConfig::default();
        assert!(align_personal_entity_steps("ab", &['你', '好'], &fx.dict, 2, false, false, &fx.lm, &std_cfg, false).is_none());
        let fb = align_personal_entity_steps("qqww", &['龍', '鳳'], &fx.dict, 4, false, false, &fx.lm, &std_cfg, false).unwrap();
        assert_eq!((fb[0].dict_rank, fb[1].dict_rank), (64, 64));
    }

    #[test]
    fn test_p2_2_ident_segment_resolves_pack_surface_while_verbatim_stays_literal() {
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml("...\n写\t100000\twf\n").unwrap();
        fx.lm = ZhLm::from_tsv("U\t写\t-5.0\n");
        fx.lexicon = EnglishLexicon::minimal_fallback();
        let extras = ExtraScoringContext::default();

        let mut ov = PackOverlay::default();
        ov.max_en_len = 16;
        for (lower, surface) in [("qwen3", "Qwen3"), ("next.js", "Next.js")] {
            ov.en_exact.insert(lower.into(), EnEntry { lower: lower.into(), surface: surface.into(), log_prob: -5.0, is_tech: true });
        }

        assert_eq!(fx.decode_ext(&[LatticeSegment::Ident { raw: "qwen3".into() }], "", &ov, 2, &extras, None).candidates[0].text, "Qwen3");
        assert_eq!(fx.decode_ext(&[LatticeSegment::Ident { raw: "next.js".into() }], "", &ov, 2, &extras, None).candidates[0].text, "Next.js");
        assert_eq!(
            fx.decode_ext(&[LatticeSegment::Verbatim { raw: "qwen3".into(), is_open: false }], "", &ov, 2, &extras, None).candidates[0].text,
            "qwen3"
        );
    }

    #[test]
    fn test_r2_unlocked_jx_ni_beats_nin_under_personal_entity_neg_feedback_and_no_2code_leak() {
        let mut yaml = String::from("...\n你\t500000\tjx\n您\t100000\tjxy\n好\t500000\taa\n甲\t500000\tbb\n");
        for i in 0..3505u32 {
            let ch = char::from_u32(0x4E00 + i).unwrap();
            if matches!(ch, '你' | '您' | '好' | '甲' | '僻') {
                continue;
            }
            let (c1, c2, c3) = ((b'g' + ((i / 196) % 14) as u8) as char, (b'g' + ((i / 14) % 14) as u8) as char, (b'g' + (i % 14) as u8) as char);
            yaml.push_str(&format!("{ch}\t{}\t{c1}{c2}{c3}\n", 400_000 - i));
        }
        yaml.push_str("僻\t100\tbbcc\n");

        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(&yaml).unwrap();
        fx.lexicon = EnglishLexicon::from_tsv("");
        fx.lm = ZhLm::from_tsv("U\t你\t-3.5\nU\t您\t-3.5\nU\t好\t-3.5\nB\t你\t好\t-1.5\nB\t您\t好\t-1.5\n");
        fx.config.enable_user_learning = true;

        for _ in 0..5 {
            fx.store.record_personal_entity_with_half_life_ticks("jxaa", "您好", Some(5.0), 10_000);
            fx.store.record_paired_correction_with_half_life_ticks("jx", "你", "您", 10_000);
        }
        assert_eq!(fx.decode_ext(&[dual("jxaa")], "", PackOverlay::empty_ref(), 1, &ExtraScoringContext::default(), None).candidates[0].text, "你好");

        fx.store.record_personal_entity_with_half_life_ticks("bbaa", "僻好", Some(4.0), 10_000);
        let chars_pi_hao = ['僻', '好'];
        let cfg = DecodeConfig::default();
        assert!(align_personal_entity_steps("bbaa", &chars_pi_hao, &fx.dict, 4, false, false, &fx.lm, &cfg, false).is_none());
        assert!(align_personal_entity_steps("bbaa", &chars_pi_hao, &fx.dict, 4, true, false, &fx.lm, &cfg, false).is_some());
        assert!(align_personal_entity_steps("bbaa", &chars_pi_hao, &fx.dict, 4, false, false, &fx.lm, &cfg, true).is_some());
        assert!(align_personal_entity_steps("jxaa", &['您', '好'], &fx.dict, 4, false, false, &fx.lm, &cfg, true).is_none());
        assert!(align_personal_entity_steps("jxaa", &['您', '好'], &fx.dict, 4, true, false, &fx.lm, &cfg, true).is_none());
    }

    #[test]
    fn test_r2_custom_phrase_invalidates_cache_when_learning_disabled() {
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml("...\n写\t50000\twf\n个\t50000\tjg\n").unwrap();
        fx.lexicon = EnglishLexicon::from_tsv("");
        fx.lm = ZhLm::from_tsv("");
        fx.config.enable_user_learning = false;
        let extras = ExtraScoringContext::default();
        let mut cache = IncrementalDecodeCache::new();
        let segs = [dual("wfjg")];

        let out1 = fx.decode_ext(&segs, "", PackOverlay::empty_ref(), 1, &extras, Some(&mut cache));
        assert_eq!(out1.candidates[0].text, "写个");

        fx.store.upsert_phrase(tiger_types::UpsertPhraseRequest {
            id: None, code: "wfjg".into(), content: "自定义输出".into(), comment: String::new(), sort_order: 1, enabled: true, input_scheme: None,
        }).unwrap();
        assert!(cache.lookup_exact_full(&segs, "", &fx.config, &fx.store, 1, 0, &extras).is_none());

        let out2 = fx.decode_ext(&segs, "", PackOverlay::empty_ref(), 1, &extras, Some(&mut cache));
        assert_eq!(out2.candidates[0].text, "自定义输出");
    }

    #[test]
    fn test_waterfall_5g_neural_rank_6_to_8_attributed_to_rerank_pool_trunc_miss() {
        let chars = ['一', '二', '三', '四', '五', '六', '七', '八'];
        let mut yaml = String::from("...\n");
        let mut vocab = vec![("<unk>", 10u8), ("<s>", 20), ("</s>", 20)];
        for (i, &c) in chars.iter().enumerate() {
            yaml.push_str(&format!("{c}\t{}\taa\n", 1_000_000 - i * 50_000));
            vocab.push((match i { 0 => "一", 1 => "二", 2 => "三", 3 => "四", 4 => "五", 5 => "六", 6 => "七", _ => "八" }, 240 - (i as u8) * 5));
        }
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(&yaml).unwrap();
        fx.lexicon = EnglishLexicon::from_tsv("");
        fx.lm = ZhLm::from_tsv("");
        fx.lm.set_fivegram(FivegramLm::from_bytes(build_test_tcsknm03(&vocab, [&[], &[], &[], &[]])).unwrap());
        let nn_cfg = SyntheticConfig { top_k_rerank: 8, gate_tau_5g: 20.0, ..SyntheticConfig::default() };
        fx.lm.set_neural(TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(&nn_cfg, &chars, &[(11, 9.0)], true)).unwrap());

        let segs = [dual("aa")];
        let out = fx.decode(&segs, None);
        let diag = diagnose_waterfall_segments(
            &segs, "", &out.telemetry, &["六".to_string()],
            &fx.config, &fx.dict, &fx.lexicon, &fx.lm, &fx.companion, &fx.store, PackOverlay::empty_ref(), None,
        );
        assert_eq!((diag.stage, diag.stage1_rank), (WaterfallStage::RerankPoolTruncMiss, Some(6)));
    }


    #[test]
    fn test_fivegram_cache_persists_until_engine_revision_changes() {
        let make_model = |p| FivegramLm::from_bytes(build_test_tcsknm03(
            &[("<unk>", 10), ("<s>", 20), ("</s>", 20), ("甲", 180), ("乙", 170), ("丙", p)],
            [&[], &[], &[], &[]],
        )).unwrap();
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml("...\n甲\t1000000\taa\n乙\t1000000\tbb\n").unwrap();
        fx.lm.set_fivegram(make_model(70));
        let other = make_model(230);
        let hist = ['丙' as u32, '丙' as u32, '丙' as u32, '丙' as u32];
        let cp = '丙' as u32;
        let expected = fx.lm.fivegram.as_ref().unwrap().step_ln_prob(&hist, cp);
        let marker = other.step_ln_prob(&hist, cp);
        assert!((expected - marker).abs() > 1.0);
        let mut cache = IncrementalDecodeCache::new();
        let _ = fx.decode(&[dual("aa")], Some(&mut cache));
        let _ = other.step_ln_prob_cached(&hist, cp, cache.prob_cache.as_mut().unwrap());
        let _ = fx.decode(&[dual("aabb")], Some(&mut cache));
        assert_eq!(fx.lm.step_ln_prob_cached(&hist, cp, cache.prob_cache.as_mut().unwrap()), marker);
        let _ = decode_lattice_with_extras(
            &[dual("aabb")], "", &fx.config, &fx.dict, &fx.lexicon, &fx.lm,
            &fx.companion, &fx.store, PackOverlay::empty_ref(), 0, 1,
            &ExtraScoringContext::default(), Some(&mut cache),
        );
        assert_eq!(cache.prob_cache_revision, Some(1));
        assert_eq!(fx.lm.step_ln_prob_cached(&hist, cp, cache.prob_cache.as_mut().unwrap()), expected);
        assert!(cache.beam_scratch.buckets.iter().any(|b| b.capacity() > 0));
        let _ = other.step_ln_prob_cached(&hist, cp, cache.prob_cache.as_mut().unwrap());
        cache.clear();
        assert_eq!(cache.prob_cache_revision, None);
        assert_eq!(fx.lm.step_ln_prob_cached(&hist, cp, cache.prob_cache.as_mut().unwrap()), expected);
    }

    #[test]
    fn test_mode_free_stems_cruise_compounds_and_full_codes() {
        let mut yaml = String::from(concat!("...\n我\t2000000\tt\ttu\n是\t2000000\to\tot\n",
            "的\t2000000\tu\tun\n你\t2000000\tjx\n您\t100000\tjxy\n",
            "坏\t20000\tab\n杂\t20000\tcd\n噪\t20000\tef\n声\t20000\tgh\n月\t1000002\tvv\n腰\t1000001\tvv\n友\t1000000\tuucd\n甲\t1000000\tabcd\n乙\t1000000\tefgh\n朋\t10\tvvab\n"));
        for i in 0..3505u32 {
            let ch = char::from_u32(0x3400 + i).unwrap();
            yaml.push_str(&format!("{ch}\t10000\tgggg\n"));
        }
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(&yaml).unwrap();
        fx.lexicon = EnglishLexicon::from_tsv("");
        fx.lm = ZhLm::from_tsv(concat!(
            "U\t我\t-4.0\nU\t是\t-4.0\nU\t你\t-4.0\nU\t您\t-5.0\nU\t的\t-4.0\n",
            "U\t朋\t-5.0\nU\t友\t-5.0\nU\t甲\t-4.0\nU\t乙\t-4.0\n",
            "U\t坏\t-10.0\nU\t杂\t-10.0\nU\t噪\t-10.0\nU\t声\t-10.0\n",
            "B\t我是\t-0.1\nB\t是你\t-0.1\nB\t你的\t-0.1\nB\t的朋\t-0.1\nB\t朋友\t-0.1\n",
            "W\t我是\t2.0\nW\t你的\t2.0\nW\t朋友\t2.0\nB\t甲乙\t-0.1\nW\t甲乙\t2.0\n",
        ));
        fx.lm.build_compound2_index(&fx.dict);
        assert!(fx.dict.active_entries("vv", false).any(|(_, e)| e.ch == '朋' && e.cruise_only_prefix));
        assert!(!fx.lm.lookup_compound2(*b"vvuu").is_empty());
        let keys = "tuotjxunvvuu";
        assert_eq!(fx.decode(&[dual(keys)], None).candidates[0].text, "我是你的朋友");
        for (raw, expected) in [("abcd", "甲"), ("abcdefgh", "甲乙"), ("jx", "你")] {
            assert_eq!(fx.decode(&[dual(raw)], None).candidates[0].text, expected);
        }
        let mut cache = IncrementalDecodeCache::new();
        for len in (1..=keys.len()).chain((1..keys.len()).rev()) {
            assert_candidates_eq(&fx.decode(&[dual(&keys[..len])], Some(&mut cache)).candidates,
                &fx.decode(&[dual(&keys[..len])], None).candidates);
        }
    }

    /// Dev-only mode-free accuracy and Stage-1 keystroke benchmark. Model paths are
    /// supplied by the caller; no holdout corpus is accepted by this harness.
    #[test]
    #[ignore]
    fn benchmark_mode_free_chime_dev() {
        use std::{path::Path, time::Instant};
        let corpus = std::env::var("TIGER_DEV_CORPUS").expect("TIGER_DEV_CORPUS");
        assert_eq!(Path::new(&corpus).file_name().unwrap(), "chime_dev.tsv");
        let data = std::env::var("TIGER_DEV_DATA").unwrap_or_else(|_| "data".into());
        let mut engine = crate::Engine::load_text_only_for_compile(Path::new(&data)).unwrap();
        if let Ok(path) = std::env::var("TIGER_DEV_FIVEGRAM") {
            engine.lm.set_fivegram(FivegramLm::load(Path::new(&path)).unwrap());
        }
        if let Ok(path) = std::env::var("TIGER_DEV_NEURAL") {
            engine.set_neural(TinyTransformerLm::load(Path::new(&path)).unwrap());
        }
        let normalize = |s: &str| s.chars().filter(|&c| !matches!(c,
            '，' | '。' | '！' | '？' | '、' | '；' | '：' | '“' | '”' | '‘' | '’' |
            '（' | '）' | '《' | '》' | '【' | '】' | '—' | '…' | ',' | '.' | '!' | '?'
        )).collect::<String>().trim().to_string();
        let raw = std::fs::read_to_string(corpus).unwrap();
        let targets: Vec<Vec<String>> = raw.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
            .map(|l| l.split('\t').nth(5).unwrap().split('|').map(&normalize).collect()).collect();
        assert_eq!(targets.len(), 1258);
        let mut records = Vec::new();
        for two_code in [false, true] {
            let cases: Vec<_> = targets.iter().map(|alts| {
                let mut keys = String::new();
                let mut ascii = String::new();
                for ch in alts[0].chars() {
                    if is_cjk_char(ch) {
                        keys.push_str(&engine.encode_sentence_hint(&ascii, false));
                        ascii.clear();
                        if two_code {
                            let info = engine.dict.lookup_char_info(ch, true).unwrap();
                            let code = info.codes.iter().find(|b| b.code.len() == 2)
                                .map_or_else(|| info.codes[0].code.chars().take(2).collect(), |b| b.code.clone());
                            keys.push_str(&code);
                        } else {
                            keys.push_str(&engine.encode_sentence_hint(&ch.to_string(), false));
                        }
                    } else {
                        ascii.push(ch);
                    }
                }
                keys.push_str(&engine.encode_sentence_hint(&ascii, false));
                if !two_code { keys = engine.encode_sentence_hint(&alts[0], false); }
                (alts, keys)
            }).collect();
            let config = DecodeConfig { enable_user_learning: false, ..DecodeConfig::default() };
            let mut hits = 0;
            let mut top5 = 0;
            let mut outputs = Vec::new();
            for (alts, keys) in &cases {
                let mut session = crate::Session::new(config.clone());
                let out = if std::env::var_os("TIGER_DEV_INCREMENTAL").is_some() {
                    let mut out = session.snapshot(&engine);
                    for ch in keys.chars() {
                        let action = if ch == ' ' { tiger_types::KeyAction::Space } else { tiger_types::KeyAction::Char { ch } };
                        out = session.handle_key(&engine, action);
                    }
                    out
                } else { session.handle_sequence_fast(&engine, keys) };
                let correct = |text: &str| alts.iter().any(|a| a.replace(' ', "") == text.replace(' ', ""));
                let got = format!("{}{}", out.committed_history, out.candidates.first().map_or("", |c| c.text.as_str()));
                hits += usize::from(correct(&got));
                top5 += usize::from(out.candidates.iter().take(5).any(|c| correct(&format!("{}{}", out.committed_history, c.text))));
                let diag = (!correct(&got) && std::env::var_os("TIGER_DEV_WATERFALL").is_some())
                    .then(|| engine.diagnose_waterfall(keys, alts, &config, Some(&session)));
                outputs.push(serde_json::json!({"expected": alts, "keys": keys, "got": got, "waterfall": diag.map(|d| format!("{d:?}")),
                    "regime": REGIME_PROBE.with(|p| p.borrow().clone()),
                    "committed": out.committed_history,
                    "neural_escalated": session.step_telemetry_ref().neural_escalated,
                    "stage1_gap": session.step_telemetry_ref().stage1_top2_gap,
                    "stage1_top1": session.step_telemetry_ref().stage1_top1_text,
                    "spans": out.candidates.first().map(|c| c.spans.iter().map(|s| (&s.raw_code, &s.surface, s.kind)).collect::<Vec<_>>()),
                    "candidates": out.candidates.iter().take(8).map(|c| &c.text).collect::<Vec<_>>() }));
            }
            eprintln!("DEV two_code={two_code} hits={hits}/{} top5={top5}", cases.len());
            let mut latency = Vec::new();
            if std::env::var_os("TIGER_DEV_LATENCY").is_some() {
                let nn = engine.lm.neural.take();
                for (_, keys) in &cases {
                    let mut session = crate::Session::new(config.clone());
                    for ch in keys.chars() {
                        let start = Instant::now();
                        let _ = session.handle_key(&engine, tiger_types::KeyAction::Char { ch });
                        latency.push(start.elapsed().as_nanos() as f64 / 1000.0);
                    }
                }
                engine.lm.neural = nn;
            }
            latency.sort_by(f64::total_cmp);
            let pct = |p: f64| latency.get(((latency.len().saturating_sub(1)) as f64 * p) as usize).copied();
            let record = serde_json::json!({"two_code": two_code, "hits": hits, "total": cases.len(), "top5": top5,
                "stage1_us": [pct(0.5), pct(0.95), pct(0.99)], "outputs": outputs});
            eprintln!("DEV stage1_us={:?}", record["stage1_us"]);
            records.push(record);
        }
        if let Ok(path) = std::env::var("TIGER_DEV_REPORT") {
            std::fs::write(path, serde_json::to_vec_pretty(&records).unwrap()).unwrap();
        }
    }

    #[test]
    fn test_neural_non_finite_fusion_aborts_and_returns_false() {
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml("...\n人\t2289348\tjr\n仅\t92355\tjr\n").unwrap();
        let bytes = build_synthetic_tgrnn01(
            &SyntheticConfig { alpha_3g: 1.0, eos_w_3g: 0.0, gate_tau_3g: 50.0, ..SyntheticConfig::default() },
            &['人', '仅'], &[(6, -2.0), (7, 2.0)], true,
        );
        fx.lm.set_neural(TinyTransformerLm::from_bytes(bytes).unwrap());
        let mut hyps = vec![
            BeamHyp { score: f64::INFINITY, stage1_score: f64::INFINITY, pure_lm1_score: -1.0, user_score: 0.0, rendered: "人".into(), ..BeamHyp::default() },
            BeamHyp { score: f64::INFINITY, stage1_score: f64::INFINITY, pure_lm1_score: -2.0, user_score: 0.0, rendered: "仅".into(), ..BeamHyp::default() },
        ];
        let mut scratch = None;
        let escalated = maybe_rerank_with_neural_with_opts(
            "", false, InputScheme::Tiger, &fx.lm, &fx.store, &[dual("jr")], &mut hyps, &mut scratch, NeuralRerankOptions::default(), None, &[],
        );
        assert!(!escalated, "non-finite fusion score must abort and return false");
        assert_eq!(hyps[0].rendered, "人");
    }

    #[test]
    fn test_waterfall_mode_free_cruise_only_prefix_attributed_to_model_rank_miss() {
        let mut yaml = String::from("...\n");
        // Populate 3,505 distinct chars so rank 3,505 gets `cruise_only_prefix = true` on its 2-prefix `zz`.
        for i in 0..3505u32 {
            let ch = char::from_u32(0x4E00 + i).unwrap();
            let weight = 5_000_000u64 - (i as u64) * 1000;
            if i == 3504 {
                yaml.push_str(&format!("{ch}\t{weight}\tzzkk\n"));
            } else {
                let c0 = (b'a' + ((i / (26 * 25)) % 25) as u8) as char;
                let c1 = (b'a' + ((i / 25) % 26) as u8) as char;
                let c2 = (b'a' + (i % 25) as u8) as char;
                yaml.push_str(&format!("{ch}\t{weight}\t{c0}{c1}{c2}x\n"));
            }
        }
        let cruise_ch = char::from_u32(0x4E00 + 3504).unwrap();
        // Add a strong 4-code char on `zzab` so mode-free decoding prefers 4-code `std` over `2code` `zz` + `ab`.
        yaml.push_str("强\t9000000\tzzab\n辅\t8000000\tab\n");
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(&yaml).unwrap();
        fx.lm = ZhLm::from_tsv(&format!("U\t强\t-1.0\nU\t{cruise_ch}\t-9.0\nU\t辅\t-9.0\n"));
        let segs = [dual("zzab")];
        let out = fx.decode(&segs, None);
        assert_eq!(out.candidates[0].text, "强");
        let expected = format!("{cruise_ch}辅");
        let diag = diagnose_waterfall_segments(
            &segs, "", &out.telemetry, &[expected],
            &fx.config, &fx.dict, &fx.lexicon, &fx.lm, &fx.companion, &fx.store, PackOverlay::empty_ref(), None,
        );
        assert_eq!(diag.stage, WaterfallStage::ModelRankMiss);
    }

    #[test]
    fn test_hoisted_resolve_ctx_parity_and_compound2_across_fivegram_backends() {
        let (tcs_b, tgr4_b, tgr5_b, tgr6_b) = crate::fivegram::build_matched_fivegram_backends();
        let yaml = concat!(
            "...\n我\t2000000\tt\ttu\n们\t2000000\tjm\n的\t2000000\tu\tun\n",
            "月\t1500000\tvv\n腰\t1400000\tvv\n肚\t1300000\tvv\n朋\t120000\tvvab\n",
            "友\t1500000\tuu\n家\t1500000\twd\n国\t1500000\tkg\n",
        );
        let lm_tsv = concat!(
            "U\t我\t-4.0\nU\t们\t-4.2\nU\t的\t-3.5\nU\t朋\t-5.2\nU\t友\t-5.0\nU\t家\t-4.8\nU\t国\t-4.8\n",
            "W\t我们\t1.95\nW\t朋友\t2.10\nW\t国家\t1.80\n",
        );

        let mut tgr5_out_cands = None;
        let mut tgr6_out_cands = None;
        for (label, bytes) in [
            ("TCSKNM03", tcs_b),
            ("TGRLM04", tgr4_b),
            ("TGRLM05", tgr5_b),
            ("TGRLM06", tgr6_b),
        ] {
            let mut fx = TestFixture::new();
            fx.dict = TigerDict::from_yaml(yaml).unwrap();
            fx.lexicon = EnglishLexicon::from_tsv("");
            fx.lm = ZhLm::from_tsv(lm_tsv);
            fx.lm.set_fivegram(FivegramLm::from_bytes(bytes).unwrap());
            fx.lm.build_compound2_index(&fx.dict);
            fx.config.enable_user_learning = false;
            assert!(!fx.lm.lookup_compound2(*b"vvuu").is_empty(), "{label}: expected ZhCompound2 bridge for vvuu");

            // 1. Direct hoisted vs unhoisted `eval_compound2_steps` and two 2-key `eval_zh_step` parity (< 1e-12),
            // both with and without `FivegramProbCache`.
            let env = DecodeEnv {
                config: &fx.config, dict: &fx.dict, lexicon: &fx.lexicon, lm: &fx.lm,
                store: &fx.store, pack_overlay: PackOverlay::empty_ref(),
                extras: &ExtraScoringContext::default(), reject_tail_max_len: None,
                scheme: InputScheme::Tiger, two_code_pass: true, has_custom_phrases: false, has_user_signals: false,
            };
            let prev_node = ArenaNode {
                score: -10.0, path_hash: 0x1234,
                tokens_packed: pack_state_k0([ContextToken::Zh('们'), ContextToken::Zh('的')]),
                cum_user_score: 0.0,
                zh_tail: ['我', '们', '的', '\0', '\0'],
                fg_hist: [BOS_CP, '我' as u32, '们' as u32, '的' as u32],
                prev_node: NO_NODE, edge_pos: 4, edge_idx: 0, span_count: 3,
                zh_tail_len: 3, fg_flags: pack_fg_flags(4, false, false),
            };
            let hoisted_ctx = fx.lm.resolve_fivegram_ctx(&prev_node.fg_hist[..prev_node.fg_hist_len() as usize]).unwrap();
            let hoisted_tail = fx.lm.resolve_zh_tail(&prev_node.zh_tail[..prev_node.zh_tail_len as usize]);
            let (c2_h1, c2_h2) = eval_compound2_steps(
                &env, "vvuu", '朋', -0.55, -0.1, '友', 0.0, 0.0,
                &prev_node, 6, None, Some(&hoisted_ctx), Some(&hoisted_tail), None,
            );
            let (c2_u1, c2_u2) = eval_compound2_steps(
                &env, "vvuu", '朋', -0.55, -0.1, '友', 0.0, 0.0,
                &prev_node, 6, None, None, None, None,
            );
            let mut pcache = FivegramProbCache::new();
            let (c2_c1, c2_c2) = eval_compound2_steps(
                &env, "vvuu", '朋', -0.55, -0.1, '友', 0.0, 0.0,
                &prev_node, 6, None, Some(&hoisted_ctx), Some(&hoisted_tail), Some(&mut pcache),
            );
            // Two separate 2-key Zh edges (unhoisted & hoisted)
            let zh_s1 = eval_zh_step(
                &env, '朋', "vv", "朋", -0.55, -0.1,
                unpack_state_k0(prev_node.tokens_packed), &prev_node.zh_tail, prev_node.zh_tail_len,
                &prev_node.fg_hist, prev_node.fg_hist_len(), Some('的'), None, None, None,
            );
            let ctx_after_c1 = fx.lm.resolve_fivegram_ctx(&zh_s1.next_fg[..zh_s1.next_fg_len as usize]).unwrap();
            let tail_after_c1 = fx.lm.resolve_zh_tail(&zh_s1.next_tail[..zh_s1.next_tail_len as usize]);
            let zh_s2 = eval_zh_step(
                &env, '友', "uu", "友", 0.0, 0.0,
                zh_s1.next_tokens, &zh_s1.next_tail, zh_s1.next_tail_len,
                &zh_s1.next_fg, zh_s1.next_fg_len, Some('朋'), Some(&ctx_after_c1), Some(&tail_after_c1), None,
            );
            for (name, a1, a2) in [("unhoisted", &c2_u1, &c2_u2), ("cached", &c2_c1, &c2_c2), ("two_zh", &zh_s1, &zh_s2)] {
                assert!((c2_h1.total_span_score - a1.total_span_score).abs() < 1e-12, "{label} {name} step1");
                assert!((c2_h2.total_span_score - a2.total_span_score).abs() < 1e-12, "{label} {name} step2");
                assert_eq!((c2_h1.matched_order, c2_h2.matched_order), (a1.matched_order, a2.matched_order), "{label} {name} order");
            }

            // 2. End-to-end 2code decoding with PrefixReuse + FivegramProbCache vs fresh uncached decode.
            let keys = "tujmunvvuu";
            let fresh_full = fx.decode(&[dual(keys)], None);
            assert_eq!(fresh_full.candidates[0].text, "我们的朋友", "{label} should decode compound2 target");
            let mut inc_cache = IncrementalDecodeCache::new();
            for len in (1..=keys.len()).chain((1..keys.len()).rev()) {
                let inc = fx.decode(&[dual(&keys[..len])], Some(&mut inc_cache));
                let fresh = fx.decode(&[dual(&keys[..len])], None);
                assert_candidates_eq(&inc.candidates, &fresh.candidates);
            }
            if label == "TGRLM05" {
                tgr5_out_cands = Some(fresh_full.candidates);
            } else if label == "TGRLM06" {
                tgr6_out_cands = Some(fresh_full.candidates);
            }
        }
        assert_candidates_eq(tgr5_out_cands.as_ref().unwrap(), tgr6_out_cands.as_ref().unwrap());
    }

    #[test]
    fn test_tgrnn03_4regime_fusion_char_gamma_fast_path_and_bos_regime_scaling() {
        use crate::neural::NeuralFusionParams;

        // Tokens: 258=甲[0..2], 259=甲, 260=乙[0..2], 261=乙, 262=丙[0..2] (=丁[0..2]),
        //         263=丙, 264=丁, 265=甲乙 (merged 2-char single token!)
        let b_jia = "甲".as_bytes();
        let b_yi = "乙".as_bytes();
        let b_bing = "丙".as_bytes();
        let b_ding = "丁".as_bytes();
        let b_jiayi = "甲乙".as_bytes();
        assert_eq!(&b_bing[..2], &b_ding[..2]);
        let extra_tokens: [&[u8]; 8] = [
            &b_jia[..2], b_jia, &b_yi[..2], b_yi, &b_bing[..2], b_bing, b_ding, b_jiayi,
        ];
        let merges = [
            (u16::from(b_jia[0]), u16::from(b_jia[1]), 258), (258, u16::from(b_jia[2]), 259),
            (u16::from(b_yi[0]), u16::from(b_yi[1]), 260), (260, u16::from(b_yi[2]), 261),
            (u16::from(b_bing[0]), u16::from(b_bing[1]), 262), (262, u16::from(b_bing[2]), 263),
            (262, u16::from(b_ding[2]), 264),
            (259, 261, 265),
        ];

        // 1. 4-regime independent selection (`3g_std`, `3g_2code`, `5g_std`, `5g_2code`) end-to-end.
        let closed = NeuralFusionParams { alpha: 1.0, lambda_s1: 0.0, char_gamma: 0.0, eos_w: 0.0, gate_tau: 0.01, backoff_gate_boost: 0.0 };
        let open = NeuralFusionParams { alpha: 1.0, lambda_s1: 0.0, char_gamma: 0.0, eos_w: 0.0, gate_tau: 50.0, backoff_gate_boost: 0.0 };
        // Boost token 261 ("乙") heavily (`logit = 128 * 0.05 = +6.4` vs `0.0` for "甲").
        let nn_2code_open = TinyTransformerLm::from_bytes(
            crate::neural::test_helpers::build_deterministic_tgrnn03([closed, open, closed, open], 1.0, 1.0, &extra_tokens, &merges, &[(261, 0.05)]),
        ).unwrap();
        let nn_std_open = TinyTransformerLm::from_bytes(
            crate::neural::test_helpers::build_deterministic_tgrnn03([open, closed, open, closed], 1.0, 1.0, &extra_tokens, &merges, &[(261, 0.05)]),
        ).unwrap();
        assert!(nn_2code_open.is_tgrnn03() && nn_2code_open.exact_log_z());

        let fg_bytes = build_test_tcsknm03(
            &[("<unk>", 10), ("<s>", 20), ("</s>", 20), ("甲", 200), ("乙", 160), ("丙", 190), ("丁", 190)],
            [&[], &[], &[], &[]],
        );
        let mk_fx = |with_fg: bool, nn: TinyTransformerLm| {
            let mut fx = TestFixture::new();
            fx.dict = TigerDict::from_yaml(concat!(
                "...\n甲\t2000000\taabb\n乙\t800000\taabb\n",
                "丙\t2000000\tcc\n丁\t2000000\tdd\n",
            )).unwrap();
            fx.lexicon = EnglishLexicon::from_tsv("");
            fx.lm = ZhLm::from_tsv("U\t甲\t-4.0\nU\t乙\t-5.5\nU\t丙\t-4.2\nU\t丁\t-4.2\n");
            if with_fg {
                fx.lm.set_fivegram(FivegramLm::from_bytes(fg_bytes.clone()).unwrap());
            }
            fx.lm.set_neural(nn);
            fx.config.enable_user_learning = false;
            fx
        };

        // 4-code `std` input "aabb" ("甲" vs "乙") vs 3-span `2code` input "aaccdd" ("甲丙丁" vs "乙丙丁").
        for with_fg in [false, true] {
            let fx_2c = mk_fx(with_fg, TinyTransformerLm::from_bytes(
                crate::neural::test_helpers::build_deterministic_tgrnn03([closed, open, closed, open], 1.0, 1.0, &extra_tokens, &merges, &[(261, 0.05)]),
            ).unwrap());
            let out_std = fx_2c.decode(&[dual("aabb")], None);
            assert_eq!(out_std.candidates[0].text, "甲", "with_fg={with_fg}: std regime closed must keep Stage-1 Top-1");
            assert!(!out_std.telemetry.neural_escalated);
            let out_2c = fx_2c.decode(&[dual("aaccdd")], None);
            assert_eq!(out_2c.candidates[0].text, "乙丙丁", "with_fg={with_fg}: 2code regime open must flip to 乙丙丁");
            assert!(out_2c.telemetry.neural_escalated);

            let fx_std = mk_fx(with_fg, TinyTransformerLm::from_bytes(
                crate::neural::test_helpers::build_deterministic_tgrnn03([open, closed, open, closed], 1.0, 1.0, &extra_tokens, &merges, &[(261, 0.05)]),
            ).unwrap());
            let out_std2 = fx_std.decode(&[dual("aabb")], None);
            assert_eq!(out_std2.candidates[0].text, "乙", "with_fg={with_fg}: std regime open must flip to 乙");
            assert!(out_std2.telemetry.neural_escalated);
            let out_2c2 = fx_std.decode(&[dual("aaccdd")], None);
            assert_eq!(out_2c2.candidates[0].text, "甲丙丁", "with_fg={with_fg}: 2code regime closed must keep Stage-1 Top-1");
            assert!(!out_2c2.telemetry.neural_escalated);
        }
        let _ = (nn_2code_open, nn_std_open);

        // 2. `TGRNN03` forces on-disk header `char_gamma = 0.0`; explicit runtime override
        // (`TIGER_NEURAL_GAMMA` / `override_fusion_params`) counts CJK chars + ASCII words (not BPE tokens).
        let r_gam0 = NeuralFusionParams { alpha: 0.60, lambda_s1: 0.25, char_gamma: 0.0, eos_w: 0.15, gate_tau: 50.0, backoff_gate_boost: 0.0 };
        let r_gam_pos = NeuralFusionParams { char_gamma: 0.50, ..r_gam0 };
        let nn_gam0 = TinyTransformerLm::from_bytes(
            crate::neural::test_helpers::build_deterministic_tgrnn03([r_gam0; 4], 1.0, 1.0, &extra_tokens, &merges, &[(265, 0.04), (263, 0.02), (264, 0.02)]),
        ).unwrap();
        let mut nn_gam_hdr = TinyTransformerLm::from_bytes(
            crate::neural::test_helpers::build_deterministic_tgrnn03([r_gam_pos; 4], 1.0, 1.0, &extra_tokens, &merges, &[(265, 0.04), (263, 0.02), (264, 0.02)]),
        ).unwrap();
        // Header char_gamma must be forced to 0.0 on TGRNN03.
        assert_eq!(nn_gam_hdr.active_fusion_params(false, false).char_gamma, 0.0);
        assert_eq!(nn_gam0.count_candidate_tokens("甲乙"), 1);
        assert_eq!(nn_gam0.count_candidate_tokens("丙丁"), 2);

        let raw_scores = nn_gam0
            .score_candidates_shared_prefix_for_regime_cancellable("", &["甲乙", "丙丁"], true, true, false, &mut NeuralScratch::new(), None)
            .unwrap();
        let empty_store = UserStore::open_in_memory().unwrap();
        let make_hyps = || vec![
            BeamHyp { score: -5.0, stage1_score: -5.0, pure_lm1_score: -6.0, user_score: 0.4, rendered: "甲乙".into(), ..BeamHyp::default() },
            BeamHyp { score: -5.2, stage1_score: -5.2, pure_lm1_score: -6.5, user_score: 0.1, rendered: "丙丁".into(), ..BeamHyp::default() },
        ];
        let mut lm0 = ZhLm::from_tsv("");
        lm0.set_neural(nn_gam0);
        let mut h0 = make_hyps();
        assert!(maybe_rerank_with_neural_with_opts("", false, InputScheme::Tiger, &lm0, &empty_store, &[dual("aabb")], &mut h0, &mut None, NeuralRerankOptions::default(), None, &[]));

        // Explicit runtime override sets char_gamma = 0.50; "甲乙" (2 CJK chars) and "丙丁" (2 CJK chars)
        // receive identical len_units (2.0), whereas "甲乙rust" (2 CJK + 1 ASCII word = 3.0) vs "丙丁" (2.0) gets +0.50!
        nn_gam_hdr.override_fusion_params(None, Some(0.50), None);
        let mut lm1 = ZhLm::from_tsv("");
        lm1.set_neural(nn_gam_hdr);
        let mut h1 = make_hyps();
        assert!(maybe_rerank_with_neural_with_opts("", false, InputScheme::Tiger, &lm1, &empty_store, &[dual("aabb")], &mut h1, &mut None, NeuralRerankOptions::default(), None, &[]));

        let eval_f = |h: &BeamHyp, (ll, eos): (f64, f64), gamma: f32, units: f64| {
            let s_chan_and_seg = (h.score - h.user_score) - h.pure_lm1_score;
            s_chan_and_seg + (1.0 - f64::from(r_gam0.lambda_s1)) * (h.pure_lm1_score + f64::from(r_gam0.alpha) * ll)
                + f64::from(gamma) * units + f64::from(r_gam0.eos_w) * eos + h.user_score
        };
        let orig = make_hyps();
        let exp_gap0 = eval_f(&orig[0], raw_scores[0], 0.0, 0.0) - eval_f(&orig[1], raw_scores[1], 0.0, 0.0);
        let exp_gap1 = eval_f(&orig[0], raw_scores[0], 0.50, 2.0) - eval_f(&orig[1], raw_scores[1], 0.50, 2.0);
        let got_gap = |hs: &[BeamHyp]| {
            let s_a = hs.iter().find(|h| h.rendered == "甲乙").unwrap().score;
            let s_b = hs.iter().find(|h| h.rendered == "丙丁").unwrap().score;
            s_a - s_b
        };
        assert!((got_gap(&h0) - exp_gap0).abs() < 1e-12, "char_gamma=0 fast path mismatch");
        assert!((got_gap(&h1) - exp_gap1).abs() < 1e-12, "TGRNN03 char_gamma=0.5 CJK-char len_units mismatch");
        assert!((got_gap(&h1) - got_gap(&h0)).abs() < 1e-12, "same CJK char count must have 0 gamma delta on TGRNN03");
        assert_eq!(count_cjk_chars_and_ascii_words("甲乙rust代码42"), 6);

        // 3. `bos_char_scale_3g` vs `bos_char_scale_5g` regime selection inside `maybe_rerank_with_neural_with_opts`.
        // `lm_head[261("乙")] = 0.05` => logit delta `+6.4` nats over `259("甲")`.
        // Under 3g (`bos_char_scale_3g = 0.25`), neural delta is `0.25 * 6.4 = +1.6` < `3.0` Stage-1 gap -> keeps "甲".
        // Under 5g (`bos_char_scale_5g = 1.00`), neural delta is `1.00 * 6.4 = +6.4` > `3.0` Stage-1 gap -> flips to "乙"!
        let r_bos = NeuralFusionParams { alpha: 1.0, lambda_s1: 0.0, char_gamma: 0.0, eos_w: 0.0, gate_tau: 50.0, backoff_gate_boost: 0.0 };
        let nn_bos_bytes = crate::neural::test_helpers::build_deterministic_tgrnn03([r_bos; 4], 0.25, 1.0, &extra_tokens, &merges, &[(261, 0.05)]);
        let mk_bos_hyps = || vec![
            BeamHyp { score: -1.0, stage1_score: -1.0, pure_lm1_score: -1.0, user_score: 0.0, rendered: "甲".into(), ..BeamHyp::default() },
            BeamHyp { score: -4.0, stage1_score: -4.0, pure_lm1_score: -4.0, user_score: 0.0, rendered: "乙".into(), ..BeamHyp::default() },
        ];

        let mut lm_3g = ZhLm::from_tsv("");
        lm_3g.set_neural(TinyTransformerLm::from_bytes(nn_bos_bytes.clone()).unwrap());
        let mut hyps_3g = mk_bos_hyps();
        assert!(maybe_rerank_with_neural_with_opts("", false, InputScheme::Tiger, &lm_3g, &empty_store, &[dual("aa")], &mut hyps_3g, &mut None, NeuralRerankOptions::default(), None, &[]));
        assert_eq!(hyps_3g[0].rendered, "甲", "3g bos_char_scale=0.25 must damp +6.4 delta to +1.6 (< 3.0 gap)");
        assert!(((hyps_3g[0].score - hyps_3g[1].score) - (3.0 - 0.25 * 6.4)).abs() < 1e-2);

        let mut lm_5g = ZhLm::from_tsv("");
        lm_5g.set_fivegram(FivegramLm::from_bytes(fg_bytes).unwrap());
        lm_5g.set_neural(TinyTransformerLm::from_bytes(nn_bos_bytes).unwrap());
        let mut hyps_5g = mk_bos_hyps();
        assert!(maybe_rerank_with_neural_with_opts("", false, InputScheme::Tiger, &lm_5g, &empty_store, &[dual("aa")], &mut hyps_5g, &mut None, NeuralRerankOptions::default(), None, &[]));
        assert_eq!(hyps_5g[0].rendered, "乙", "5g bos_char_scale=1.0 must keep full +6.4 delta (> 3.0 gap)");
        assert!(((hyps_5g[0].score - hyps_5g[1].score) - (6.4 - 3.0)).abs() < 1e-2);

        // 4. `MohuZrm` Stage-2 neural fusion preserves Stage-1 `s_chan_and_seg` (`reading_prior`) at 1.0x
        //    without compounding it by `lm_scale` (preventing neural flip regressions on everyday secondary readings).
        let r_rp = NeuralFusionParams { alpha: 1.5, lambda_s1: 0.2, char_gamma: 0.0, eos_w: 0.0, gate_tau: 50.0, backoff_gate_boost: 0.0 };
        let nn_rp_bytes = crate::neural::test_helpers::build_deterministic_tgrnn03([r_rp; 4], 1.0, 1.0, &extra_tokens, &merges, &[(261, 0.05)]);
        let mut lm_rp = ZhLm::from_tsv("");
        lm_rp.set_neural(TinyTransformerLm::from_bytes(nn_rp_bytes).unwrap());
        let mk_rp_hyps = || {
            let sp_pri = SpanDebug {
                raw_code: "aa".into(), surface: "甲".into(), kind: SpanKind::Primary2, dict_rank: 1,
                lm_score: -5.0, tier_delta: 0.0, rank_penalty: 0.0, cs_delta: 0.0,
                user_delta: 0.0, annotation: None, total_span_score: -5.0,
            };
            let sp_sec = SpanDebug {
                raw_code: "aa".into(), surface: "乙".into(), kind: SpanKind::Primary2, dict_rank: 2,
                lm_score: -2.0, tier_delta: -3.0, rank_penalty: 0.0, cs_delta: 0.0,
                user_delta: 0.0, annotation: None, total_span_score: -5.0,
            };
            let sm = SpanMeta { raw_start: 0, raw_end: 2, matched_word_w: 0.0, matched_order: 1, hist_depth: 0, is_explicit_short: true };
            vec![
                BeamHyp { score: -5.0, stage1_score: -5.0, pure_lm1_score: -5.0, user_score: 0.0, rendered: "甲".into(), spans: vec![sp_pri], span_meta: vec![sm], ..BeamHyp::default() },
                BeamHyp { score: -5.1, stage1_score: -5.1, pure_lm1_score: -2.1, user_score: 0.0, rendered: "乙".into(), spans: vec![sp_sec], span_meta: vec![sm], ..BeamHyp::default() },
            ]
        };
        let mut hyps_mohu_rp = mk_rp_hyps();
        let mut hyps_tiger_rp = mk_rp_hyps();
        assert!(maybe_rerank_with_neural_with_opts("", true, InputScheme::MohuZrm, &lm_rp, &empty_store, &[dual("aabb")], &mut hyps_mohu_rp, &mut None, NeuralRerankOptions::default(), None, &[]));
        assert!(maybe_rerank_with_neural_with_opts("", true, InputScheme::Tiger, &lm_rp, &empty_store, &[dual("aabb")], &mut hyps_tiger_rp, &mut None, NeuralRerankOptions::default(), None, &[]));
        let gap_mohu = hyps_mohu_rp.iter().find(|h| h.rendered == "甲").unwrap().score
            - hyps_mohu_rp.iter().find(|h| h.rendered == "乙").unwrap().score;
        let gap_tiger = hyps_tiger_rp.iter().find(|h| h.rendered == "甲").unwrap().score
            - hyps_tiger_rp.iter().find(|h| h.rendered == "乙").unwrap().score;
        assert!(
            (gap_mohu - gap_tiger).abs() < 1e-6,
            "MohuZrm Stage-2 neural fusion must not compound reading_prior beyond 1.0x: mohu={gap_mohu} tiger={gap_tiger}"
        );
    }

    #[test]
    fn test_stage2_dynamic_gate_helpers_exact_multipliers() {
        let mk_sp = |raw_start: usize, raw_end: usize, surface: &str, matched_order: u8, hist_depth: u8, matched_word_w: f32| (
            SpanDebug {
                raw_code: "ab".into(), surface: surface.into(), kind: SpanKind::Primary2, dict_rank: 1,
                lm_score: -2.0, tier_delta: 0.0, rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0,
                annotation: None, total_span_score: -2.0,
            },
            SpanMeta { raw_start, raw_end, matched_order, hist_depth, matched_word_w, is_explicit_short: true },
        );
        let mk_hyp = |rendered: &str, pairs: Vec<(SpanDebug, SpanMeta)>| {
            let (spans, span_meta): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
            BeamHyp { score: -4.0, stage1_score: -4.0, pure_lm1_score: -4.0, user_score: 0.0, rendered: rendered.into(), spans, span_meta, ..BeamHyp::default() }
        };

        // Severe backoff (unshared span with matched_order <= 2 & W < 1.2) -> 1.0
        let h_sev = vec![
            mk_hyp("甲乙", vec![mk_sp(0, 2, "甲", 4, 2, 0.0), mk_sp(2, 4, "乙", 2, 2, 0.5)]),
            mk_hyp("甲丙", vec![mk_sp(0, 2, "甲", 4, 2, 0.0), mk_sp(2, 4, "丙", 4, 2, 0.5)]),
        ];
        assert_eq!(compute_stage2_bo_boost_mult(&h_sev, true), 1.0);
        assert_eq!(compute_stage2_bo_boost_mult(&h_sev, false), 0.0);

        // Mild backoff (hist_depth >= 3 && matched_order == 3 & W < 1.2) -> 0.5
        let h_mild = vec![
            mk_hyp("甲乙丙", vec![mk_sp(0, 2, "甲", 4, 2, 0.0), mk_sp(2, 4, "乙", 4, 2, 0.0), mk_sp(4, 6, "丙", 3, 3, 0.4)]),
            mk_hyp("甲乙丁", vec![mk_sp(0, 2, "甲", 4, 2, 0.0), mk_sp(2, 4, "乙", 4, 2, 0.0), mk_sp(4, 6, "丁", 4, 3, 0.4)]),
        ];
        assert_eq!(compute_stage2_bo_boost_mult(&h_mild, true), 0.5);

        // High-W compound (W >= 1.2) or order >= 4 -> 0.0
        let h_none = vec![
            mk_hyp("甲乙", vec![mk_sp(0, 2, "甲", 4, 2, 0.0), mk_sp(2, 4, "乙", 2, 2, 1.5)]),
            mk_hyp("甲丙", vec![mk_sp(0, 2, "甲", 4, 2, 0.0), mk_sp(2, 4, "丙", 4, 2, 0.5)]),
        ];
        assert_eq!(compute_stage2_bo_boost_mult(&h_none, true), 0.0);

        // Isolated 2-char compound W >= 0.72 predicate
        assert_eq!(compute_top0_isolated_2char_w(&h_none, true, ""), Some(1.5));
        assert_eq!(compute_top0_isolated_2char_w(&h_none, true, "前文"), None);
        assert_eq!(compute_top0_isolated_2char_w(&h_none, false, ""), None);
        assert_eq!(compute_top0_isolated_2char_w(&h_sev, true, ""), None);
    }

    #[test]
    fn test_mohu_zrm_reading_prior_two_regime_and_tiger_isolation() {
        let yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "周\t1000000\tvbkj\n",
            "末\t500000\tmomh\n",
            "没\t7560391\tmzss\n",
            "没\t99019\tmoss\n",
            "收\t800000\tubsz\n",
            "八\t1000000\tbaab\n",
            "点\t1000000\tdmzs\n",
            "吧\t2403165\tbadm\n",
            "错\t839927\tcozl\n",
            "在\t5000000\tzlng\n",
            "您\t500000\tnnrx\n",
            "家\t900000\tjxbg\n",
        );
        let lm_tsv = concat!(
            "U\t周\t-5.0\nU\t末\t-6.2\nU\t没\t-4.2\nU\t收\t-5.8\n",
            "U\t八\t-5.4\nU\t点\t-5.0\nU\t吧\t-5.1\nU\t错\t-5.6\nU\t在\t-4.0\nU\t您\t-5.2\nU\t家\t-5.0\n",
            "B\t周末\t-1.4\nW\t周末\t2.2\n",
            "B\t周没\t-3.0\n",
            "B\t没收\t-0.6\nW\t没收\t2.4\n",
            "B\t末收\t-8.5\n",
            "B\t八点\t-1.0\nW\t八点\t2.2\n",
            "B\t错在\t-5.5\n",
        );
        let dict = TigerDict::from_yaml_for_scheme(yaml, InputScheme::MohuZrm).unwrap();
        let lm = ZhLm::from_tsv(lm_tsv);
        let comp2 = lm.make_mohu_zrm_compound2_index(&dict);
        let lexicon = EnglishLexicon::from_tsv("rust\tRust\t-7.6\t1\n");
        let companion = CompanionAssets::empty();
        let store = UserStore::open_in_memory().unwrap();
        let config = DecodeConfig { input_scheme: InputScheme::MohuZrm, ..DecodeConfig::default() };
        let extras = ExtraScoringContext { compound2_override: Some(&comp2), ..Default::default() };

        let decode_mohu = |keys: &str| {
            decode_lattice_with_extras(
                &[dual(keys)], "", &config, &dict, &lexicon, &lm, &companion,
                &store, PackOverlay::empty_ref(), 0, 0, &extras, None,
            )
        };

        // 1. Reading prior keeps `周末` above rare-reading `周没`, while `没收` still wins `moub`.
        assert_eq!(decode_mohu("vbmo").candidates[0].text, "周末");
        assert_eq!(decode_mohu("moub").candidates[0].text, "没收");

        // 2. Two-regime separation: bare 2-key `badm` -> `八点` (not 4-key `吧`),
        //    while exact 4-key `吧` remains reachable on candidate pages, and
        //    4-key `cozl` -> `错` (not weak 2+2 `错在`) and 3-key `bad` -> `吧`!
        let badm_out = decode_mohu("badm");
        assert_eq!(badm_out.candidates[0].text, "八点");
        assert!(
            badm_out.candidates.iter().any(|c| c.text == "吧" && c.spans.len() == 1 && c.spans[0].kind == SpanKind::Primary4),
            "exact 4-key `吧=badm` must remain reachable when Pass 2 (`八点`) wins #1: {:?}",
            badm_out.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
        );
        assert_eq!(decode_mohu("cozl").candidates[0].text, "错");
        assert_eq!(decode_mohu("bad").candidates[0].text, "吧");

        // 3. Tiger-only `nin_demotion` and `clamp_jx_user` must NOT apply to MohuZrm.
        let (td_nin_mohu, _) = compute_zh_char_channel(
            '您', SpanKind::Primary2, true, false, 1, 2, 2, false, false, InputScheme::MohuZrm, 0.0, &lm, &config,
        );
        assert!((td_nin_mohu - 0.0).abs() < 1e-12, "MohuZrm must not apply Tiger nin_demotion");
        assert_eq!(clamp_jx_user(InputScheme::MohuZrm, '您', "jx", 2.0), 2.0);
        assert_eq!(clamp_jx_user(InputScheme::Tiger, '您', "jx", 2.0), 0.0);
    }

    #[test]
    fn test_mohu_zrm_compound2_parity_regime_en_guard_bos_guard_and_align_isolation() {
        // 1. ZhCompound2 < 1e-12 score parity under MohuZrm with non-zero reading_prior_ln.
        let yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "没\t7560391\tmzss\n",
            "没\t99019\tmoss\n",
            "收\t800000\tubsz\n",
            "墨\t1500000\tmoht\n",
            "水\t1200000\tubss\n",
            "末\t500000\tmomh\n",
            "守\t700000\tubbc\n",
            "八\t1000000\tbaab\n",
            "点\t1000000\tdmzs\n",
            "吧\t2403165\tbadm\n",
            "㖠\t0\tbadm\n",
            "入\t900000\trurh\n",
            "室\t900000\tuibc\n",
            "体\t900000\ttijb\n",
            "育\t900000\tyutw\n",
        );
        let lm_tsv = concat!(
            "U\t没\t-4.2\nU\t收\t-5.8\nU\t墨\t-6.1\nU\t水\t-5.2\nU\t末\t-6.2\nU\t守\t-5.9\n",
            "U\t八\t-5.4\nU\t点\t-5.0\nU\t吧\t-5.1\nU\t㖠\t-15.0\nU\t入\t-5.5\nU\t室\t-5.7\nU\t体\t-5.3\nU\t育\t-5.4\n",
            "B\t没收\t-0.8\nW\t没收\t2.4\n",
            "B\t墨水\t-1.2\nW\t墨水\t2.0\n",
            "B\t八点\t-1.0\nW\t八点\t2.2\n",
        );
        let dict = TigerDict::from_yaml_for_scheme(yaml, InputScheme::MohuZrm).unwrap();
        let lm = ZhLm::from_tsv(lm_tsv);
        let comp2 = lm.make_mohu_zrm_compound2_index(&dict);
        assert!(
            comp2.get(b"moub").is_some_and(|v| v.iter().any(|c| c.c1 == '没' && c.c2 == '收')),
            "compound2 index must include polyphone `没收` at `moub`"
        );
        assert!(dict.reading_prior_ln_for_code("mo", '没') < -4.0);

        let lexicon = EnglishLexicon::from_tsv("rust\tRust\t-7.6\t1\n");
        let companion = CompanionAssets::from_strs(
            "吧\tdmba\tdm\t口(d)+巴(m)\tba\n",
            "",
            "ba\t吧\t5000\n",
        );
        let store = UserStore::open_in_memory().unwrap();
        let config = DecodeConfig { input_scheme: InputScheme::MohuZrm, enable_user_learning: false, ..DecodeConfig::default() };
        let empty_comp2 = HashMap::new();
        let out_fused = decode_lattice_with_extras(
            &[dual("moub")], "", &config, &dict, &lexicon, &lm, &companion,
            &store, PackOverlay::empty_ref(), 0, 0,
            &ExtraScoringContext { compound2_override: Some(&comp2), ..Default::default() },
            None,
        );
        let out_seq = decode_lattice_with_extras(
            &[dual("moub")], "", &config, &dict, &lexicon, &lm, &companion,
            &store, PackOverlay::empty_ref(), 0, 0,
            &ExtraScoringContext { compound2_override: Some(&empty_comp2), ..Default::default() },
            None,
        );
        let s_fused = out_fused.candidates.iter().find(|c| c.text == "没收").expect("fused 没收").score;
        let s_seq = out_seq.candidates.iter().find(|c| c.text == "没收").expect("sequential 没收").score;
        assert!(
            (s_fused - s_seq).abs() < 1e-12,
            "ZhCompound2 MohuZrm score must match sequential Primary2+Primary2 within 1e-12: fused={s_fused} seq={s_seq}"
        );

        // 2. Exact 4-key weight-0 char `㖠=badm` AND common `吧=badm` remain reachable even when `八点` wins #1.
        let badm_out = decode_lattice_with_extras(
            &[dual("badm")], "", &config, &dict, &lexicon, &lm, &companion,
            &store, PackOverlay::empty_ref(), 0, 0,
            &ExtraScoringContext { compound2_override: Some(&comp2), ..Default::default() },
            None,
        );
        assert_eq!(badm_out.candidates[0].text, "八点");
        assert!(badm_out.candidates.iter().any(|c| c.text == "吧"));
        assert!(badm_out.candidates.iter().any(|c| c.text == "㖠"));

        // 3. Reverse lookup (`ba`) under MohuZrm displays Mohu `ba/badm` + Huma root split, not Tiger codes.
        let py_out = decode_lattice_with_extras(
            &[LatticeSegment::Pinyin { raw: "ba".into(), is_open: true }], "", &config, &dict, &lexicon, &lm, &companion,
            &store, PackOverlay::empty_ref(), 0, 0, &ExtraScoringContext::default(), None,
        );
        let ba_comment = py_out.candidates[0].comment.as_deref().unwrap_or("");
        assert!(ba_comment.contains("ba/badm") && ba_comment.contains("口(d)+巴(m)"), "got comment: {ba_comment}");
        assert!(!ba_comment.contains("dmba"), "MohuZrm reverse lookup must not show Tiger code: {ba_comment}");

        // 4. `is_neural_2code_regime` keeps standalone 2-key single char with empty history out of 2code regime.
        let single_2key_hyp = BeamHyp {
            score: -5.0,
            stage1_score: -5.0,
            pure_lm1_score: -5.0,
            user_score: 0.0,
            rendered: "八".into(),
            spans: vec![SpanDebug {
                raw_code: "ba".into(), surface: "八".into(), kind: SpanKind::Primary2, dict_rank: 1,
                lm_score: -5.0, tier_delta: 0.0, rank_penalty: 0.0,
                cs_delta: 0.0, user_delta: 0.0, annotation: None, total_span_score: -5.0,
            }],
            span_meta: vec![SpanMeta { raw_start: 0, raw_end: 2, matched_word_w: 0.0, matched_order: 1, hist_depth: 0, is_explicit_short: true }],
            ..BeamHyp::default()
        };
        assert!(!is_neural_2code_regime(InputScheme::MohuZrm, false, true, true, &single_2key_hyp));
        assert!(!is_neural_2code_regime(InputScheme::MohuZrm, false, true, false, &single_2key_hyp));

        // 5. `mohu_regime_score` gives zero unearned advantage for replacing a 4-key English span with 2 CJK chars,
        //    and strips constant Primary4 base tier bonus even when net tier_delta is negative from reading_prior.
        let mk_span = |raw: &str, surf: &str, kind: SpanKind, td: f64| SpanDebug {
            raw_code: raw.into(), surface: surf.into(), kind, dict_rank: 1,
            lm_score: 0.0, tier_delta: td, rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0,
            annotation: None, total_span_score: 0.0,
        };
        let en_hyp = BeamHyp {
            score: -10.0, stage1_score: -10.0, pure_lm1_score: -10.0, user_score: 0.0, rendered: "Rust".into(),
            spans: vec![mk_span("rust", "Rust", SpanKind::EngAuto, 0.0)],
            span_meta: vec![SpanMeta { raw_start: 0, raw_end: 4, matched_word_w: 0.0, matched_order: 0, hist_depth: 0, is_explicit_short: false }],
            ..BeamHyp::default()
        };
        let cjk2_hyp = BeamHyp {
            score: -10.0, stage1_score: -10.0, pure_lm1_score: -10.0, user_score: 0.0, rendered: "入室".into(),
            spans: vec![mk_span("ru", "入", SpanKind::Primary2, 0.0), mk_span("st", "室", SpanKind::Primary2, 0.0)],
            span_meta: vec![
                SpanMeta { raw_start: 0, raw_end: 2, matched_word_w: 0.0, matched_order: 1, hist_depth: 0, is_explicit_short: true },
                SpanMeta { raw_start: 2, raw_end: 4, matched_word_w: 0.0, matched_order: 1, hist_depth: 1, is_explicit_short: true },
            ],
            ..BeamHyp::default()
        };
        assert!((mohu_regime_score(&en_hyp, true) - mohu_regime_score(&cjk2_hyp, true)).abs() < 1e-12);
        let neg_p4_hyp = BeamHyp {
            score: -8.0, stage1_score: -8.0, pure_lm1_score: -8.0, user_score: 0.0, rendered: "没".into(),
            spans: vec![mk_span("moss", "没", SpanKind::Primary4, -0.75)],
            span_meta: vec![SpanMeta { raw_start: 0, raw_end: 4, matched_word_w: 0.0, matched_order: 1, hist_depth: 0, is_explicit_short: true }],
            ..BeamHyp::default()
        };
        // Expected: score (-8.0) - Primary4 base bonus (0.35 in 5g) + 1 * delta_rew (1.45) = -6.90.
        assert!((mohu_regime_score(&neg_p4_hyp, true) - (-8.0 - 0.35 + 1.45)).abs() < 1e-12);

        // 6. `align_personal_entity_steps` rejects foreign-scheme entities in `two_code_pass` when chars exist in dict.
        assert!(
            align_personal_entity_steps("xxxx", &['八', '点'], &dict, 4, true, false, &lm, &config, false).is_none(),
            "two_code_pass must reject entity whose dict chars do not match 2-key slice"
        );
        assert!(
            align_personal_entity_steps("badm", &['八', '点'], &dict, 4, true, false, &lm, &config, false).is_some(),
            "two_code_pass must accept entity whose dict chars match 2-key slice"
        );
    }

    #[test]
    fn test_mohu_zrm_fallback_monotonicity_history_context_and_cruise_habit_sort_guard() {
        // Build a MohuZrm dict with > 5 Pass-2 candidates for `badm` PLUS exact Primary4 `吧` and `㖠`,
        // AND a 70-char `ba` bucket with high-max-weight `cruise_only_prefix` (weight=0/1) secondary readings.
        let mut yaml = String::from("---\ncolumns:\n  - text\n  - weight\n  - code\n...\n");
        let mut lm_tsv = String::new();
        // 64 genuine `ba` chars (`0x4E00..`) with moderate weights `5000 - i*50`
        let genuine_ba: Vec<char> = (0..64u32).map(|i| char::from_u32(0x4E00 + i).unwrap()).collect();
        for (i, &ch) in genuine_ba.iter().enumerate() {
            let w = 5000 - (i as u64) * 50;
            let c3 = (b'a' + (i % 26) as u8) as char;
            let c4 = (b'a' + ((i / 26) % 26) as u8) as char;
            yaml.push_str(&format!("{ch}\t{w}\tba{c3}{c4}\n"));
            lm_tsv.push_str(&format!("U\t{ch}\t{:.2}\n", -5.0 - 0.02 * (i as f64)));
        }
        // 6 high-frequency chars whose PRIMARY reading is on `zz` (weight=2_000_000) and whose
        // SECONDARY `ba` reading is `weight=1` (`cruise_only_prefix = true`!).
        let cruise_chars = ['的', '了', '在', '是', '我', '有'];
        for (i, &ch) in cruise_chars.iter().enumerate() {
            let c4 = (b'a' + i as u8) as char;
            yaml.push_str(&format!("{ch}\t2000000\tzzq{c4}\n"));
            yaml.push_str(&format!("{ch}\t1\tbaz{c4}\n"));
            lm_tsv.push_str(&format!("U\t{ch}\t-2.5\n"));
        }
        // Secondary `dm` chars + exact 4-key `吧=badm` (weight 4000) & `㖠=badm` (weight 0) + context `好`.
        yaml.push_str("点\t300000\tdmdm\n电\t200000\tdmdd\n店\t150000\tdmdz\n");
        yaml.push_str("吧\t4000\tbadm\n㖠\t0\tbadm\n好\t300000\thchc\n");
        lm_tsv.push_str("U\t点\t-4.5\nU\t电\t-4.8\nU\t店\t-5.0\nU\t吧\t-5.5\nU\t㖠\t-16.0\nU\t好\t-4.5\n");
        lm_tsv.push_str("B\t一点\t-1.0\nW\t一点\t2.4\n");

        let dict = TigerDict::from_yaml_for_scheme(&yaml, InputScheme::MohuZrm).unwrap();
        let lm = ZhLm::from_tsv(&lm_tsv);
        let lexicon = EnglishLexicon::from_tsv("rust\tRust\t-7.6\t1\n");
        let companion = CompanionAssets::empty();
        let store = UserStore::open_in_memory().unwrap();
        let comp2 = lm.make_mohu_zrm_compound2_index(&dict);

        // 1. Spliced Primary4 fallbacks on `badm` with > 5 Pass-2 candidates must maintain strictly
        //    non-increasing scores and softmax confidences across the entire candidate list.
        let cfg_nolearn = DecodeConfig {
            input_scheme: InputScheme::MohuZrm,
            enable_user_learning: false,
            page_size: 20,
            ..DecodeConfig::default()
        };
        let out = decode_lattice_with_extras(
            &[dual("badm")], "", &cfg_nolearn, &dict, &lexicon, &lm, &companion,
            &store, PackOverlay::empty_ref(), 0, 0,
            &ExtraScoringContext { compound2_override: Some(&comp2), ..Default::default() },
            None,
        );
        assert_eq!(out.candidates[0].text, "一点");
        assert!(out.candidates.len() > 7, "expected >7 candidates (5+ Pass-2 + fallbacks), got {}", out.candidates.len());
        assert!(out.candidates.iter().any(|c| c.text == "吧"));
        assert!(out.candidates.iter().any(|c| c.text == "㖠"));
        for w in out.candidates.windows(2) {
            assert!(
                w[0].score >= w[1].score - 1e-12 && w[0].confidence >= w[1].confidence - 1e-12,
                "candidate list must be monotonic: {:?} ({:.4}, {:.4}) before {:?} ({:.4}, {:.4})",
                w[0].text, w[0].score, w[0].confidence, w[1].text, w[1].score, w[1].confidence
            );
        }

        // 2. Contextual habit on `mohu_zrm:badm` after `好` must be applied during `total_keys == 4` synthesis.
        let cfg_learn = DecodeConfig {
            input_scheme: InputScheme::MohuZrm,
            enable_user_learning: true,
            page_size: 20,
            ..DecodeConfig::default()
        };
        let _ = store.record_commit(
            &[tiger_store::CommitSpanRecord {
                prev_char: Some('好'),
                raw_code: "mohu_zrm:badm".into(),
                surface: "㖠".into(),
                beaten_top1_surface: Some("吧".into()),
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: false,
                margin_jump_nats: None,
            }],
            "好㖠",
        );
        let out_ctx = decode_lattice_with_extras(
            &[dual("badm")], "好", &cfg_learn, &dict, &lexicon, &lm, &companion,
            &store, PackOverlay::empty_ref(), 0, 0,
            &ExtraScoringContext { compound2_override: Some(&comp2), ..Default::default() },
            None,
        );
        let p4_lu = out_ctx.candidates.iter().find(|c| c.text == "㖠").expect("㖠 present");
        assert!(
            p4_lu.spans[0].user_delta > 0.0,
            "total_keys==4 fallback synthesis must query contextual habit via trailing_clause_cjk(model_history)"
        );

        // 3. Pass-2 habit re-sort guard: add a habit on genuine_ba[0] in `mohu_zrm:ba`; the 64th genuine
        //    char (`genuine_ba[63]`) must NOT be evicted by the 6 high-max-weight `cruise_only_prefix` chars!
        let _ = store.record_commit(
            &[tiger_store::CommitSpanRecord {
                prev_char: None,
                raw_code: "mohu_zrm:ba".into(),
                surface: genuine_ba[0].to_string(),
                beaten_top1_surface: Some(genuine_ba[1].to_string()),
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: false,
                margin_jump_nats: None,
            }],
            &genuine_ba[0].to_string(),
        );
        let mut edges_by_start: Vec<Vec<CandidateEdge>> = vec![Vec::new(); 4];
        let mut tail_edges_by_start: Vec<Vec<CandidateEdge>> = vec![Vec::new(); 4];
        let mut dict_buf = Vec::new();
        let mut comp2_buf = Vec::new();
        let env = DecodeEnv {
            config: &cfg_learn,
            dict: &dict,
            lexicon: &lexicon,
            lm: &lm,
            store: &store,
            pack_overlay: PackOverlay::empty_ref(),
            extras: &ExtraScoringContext { compound2_override: Some(&comp2), ..Default::default() },
            reject_tail_max_len: None,
            scheme: InputScheme::MohuZrm,
            has_user_signals: true,
            has_custom_phrases: false,
            two_code_pass: true,
        };
        populate_dual_edges(
            &env, "badm", 0, 4, 0, false, MOHU_ZRM_SLOT_CAPS,
            &mut dict_buf, &mut comp2_buf, &mut edges_by_start, &mut tail_edges_by_start,
        );
        // `genuine_ba[0..=62]` + `吧` = 64 genuine non-cruise `ba` chars; `genuine_ba[62]` (rank 64)
        // must survive the 64-entry slot cap and NONE of the 6 high-max-weight `cruise_chars` may enter.
        let last_genuine = genuine_ba[62];
        assert!(
            edges_by_start[0].iter().any(|e| e.raw_end == 2 && matches!(e.payload, EdgePayload::Zh { ch, .. } if ch == last_genuine)),
            "64th genuine active char must not be evicted by high-max-weight cruise_only_prefix secondary readings"
        );
        for &cc in &cruise_chars {
            assert!(
                !edges_by_start[0].iter().any(|e| e.raw_end == 2 && matches!(e.payload, EdgePayload::Zh { ch, .. } if ch == cc)),
                "non-habit cruise_only_prefix char '{cc}' should be partitioned after all 64 genuine chars"
            );
        }

        // 4. P1 #1: Direct `apply_fast_phrases` scheme mismatch guard prevents cross-scheme injection
        //    even if a caller passes a MohuZrm FastPhraseTable to a Tiger decode (or vice versa).
        let mohu_fp = FastPhraseTable::from_tsv_for_scheme("g\t感觉\t1\nnal\t哪里\t1\n", InputScheme::MohuZrm);
        let tiger_fp = FastPhraseTable::from_tsv_for_scheme("b\t如果\t1\n", InputScheme::Tiger);
        let mut cands_t = Vec::new();
        let mut preedit_t = Vec::new();
        apply_fast_phrases(
            &[dual("nal")], 3, InputScheme::Tiger, &DecodeConfig::default(), &mohu_fp,
            &mut cands_t, &mut preedit_t,
        );
        assert!(cands_t.is_empty(), "MohuZrm FastPhraseTable must be ignored when scheme == Tiger");
        apply_fast_phrases(
            &[dual("b")], 1, InputScheme::MohuZrm, &DecodeConfig::default(), &tiger_fp,
            &mut cands_t, &mut preedit_t,
        );
        assert!(cands_t.is_empty(), "Tiger FastPhraseTable must be ignored when scheme == MohuZrm");

        // 5. P1 #2: Pack `OverlayPhrase` under MohuZrm must skip phrases containing `cruise_only` steps.
        let pack_dict = TigerDict::from_yaml_for_scheme(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n合\t1085786\thejd\n合\t1\tgejd\n理\t500000\tlilw\n",
            InputScheme::MohuZrm,
        )
        .unwrap();
        let pack_lm = ZhLm::from_tsv("U\t合\t-4.5\nU\t理\t-4.8\nW\t合理\t2.4\n");
        let pack_mgr = crate::packs::PackManager::empty();
        pack_mgr
            .register_pack_from_tsv(
                r#"{"id":"test","name":"test","version":"1","description":"test"}"#,
                None,
                Some("合理\t2.4\n"),
                &pack_dict,
            )
            .unwrap();
        let (pack_overlay, _) = pack_mgr.resolve_overlay(&["test".to_string()], &pack_dict);
        let mut p_edges: Vec<Vec<CandidateEdge>> = vec![Vec::new(); 4];
        let mut p_tails: Vec<Vec<CandidateEdge>> = vec![Vec::new(); 4];
        let mut p_dict_buf = Vec::new();
        let mut p_comp2_buf = Vec::new();
        let p_env = DecodeEnv {
            config: &cfg_nolearn,
            dict: &pack_dict,
            lexicon: &lexicon,
            lm: &pack_lm,
            store: &store,
            pack_overlay: &pack_overlay,
            extras: &ExtraScoringContext::default(),
            reject_tail_max_len: None,
            scheme: InputScheme::MohuZrm,
            has_user_signals: false,
            has_custom_phrases: false,
            two_code_pass: true,
        };
        populate_dual_edges(
            &p_env, "geli", 0, 4, 0, false, MOHU_ZRM_SLOT_CAPS,
            &mut p_dict_buf, &mut p_comp2_buf, &mut p_edges, &mut p_tails,
        );
        assert!(
            !p_edges[0].iter().any(|e| e.surface == "合理"),
            "MohuZrm pack OverlayPhrase must not bypass cruise_only_prefix block on `geli`"
        );
    }

    #[test]
    fn test_habit_boost_omits_debug_comment_but_preserves_span_user_delta() {
        let yaml = "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n写\t10000\twf\n人\t10000\tjr\n仅\t5000\tjr\n";
        let dict = TigerDict::from_yaml(yaml).unwrap();
        let lm = ZhLm::from_tsv("U\t写\t-4.0\nU\t人\t-4.0\nU\t仅\t-5.0\n");
        let lexicon = EnglishLexicon::from_tsv("");
        let companion = CompanionAssets::empty();
        let store = UserStore::open_in_memory().unwrap();
        let undo_ops = store.record_commit(
            &[tiger_store::CommitSpanRecord {
                prev_char: Some('写'),
                raw_code: "jr".into(),
                surface: "仅".into(),
                beaten_top1_surface: Some("人".into()),
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: false,
                margin_jump_nats: Some(2.5),
            }],
            "写仅",
        );
        assert!(!undo_ops.is_empty(), "expected non-empty habit undo ops");
        let cfg = DecodeConfig { enable_user_learning: true, ..DecodeConfig::default() };
        let out = decode_lattice_with_extras(
            &[dual("jr")], "写", &cfg, &dict, &lexicon, &lm, &companion,
            &store, PackOverlay::empty_ref(), 0, 0, &ExtraScoringContext::default(), None,
        );
        let jin = out.candidates.iter().find(|c| c.text == "仅").expect("仅 present");
        let sum_user_delta: f64 = jin.spans.iter().map(|sp| sp.user_delta).sum();
        assert!(sum_user_delta >= 0.45, "expected habit boost >= 0.45, got {sum_user_delta}");
        assert!(
            jin.comment.is_none(),
            "habit-boosted candidates must not expose internal debug comment, got {:?}",
            jin.comment
        );

        // Explicit CustomPhrase annotations must remain visible even when habits are active.
        store
            .upsert_phrase(tiger_types::UpsertPhraseRequest {
                id: None,
                code: "jr".into(),
                content: "仅此".into(),
                comment: "自定义备注".into(),
                sort_order: 1,
                enabled: true,
                input_scheme: None,
            })
            .unwrap();
        let out_custom = decode_lattice_with_extras(
            &[dual("jr")], "写", &cfg, &dict, &lexicon, &lm, &companion,
            &store, PackOverlay::empty_ref(), 0, 0, &ExtraScoringContext::default(), None,
        );
        let custom = out_custom.candidates.iter().find(|c| c.text == "仅此").expect("仅此 present");
        assert_eq!(custom.comment.as_deref(), Some("自定义备注"));
        let jin_after = out_custom.candidates.iter().find(|c| c.text == "仅").expect("仅 present");
        assert!(jin_after.comment.is_none());
    }

    #[test]
    fn test_p1_4a_zero_latency_tax_gate_and_top0_isolated_2char_w_exemption() {
        // 1. Zero-latency-tax gate: when #1 is a full confirmed personal entity with user_score > 0,
        //    leading #2 by > 4.0 nats, and no competitor has user_score >= 1.0, Stage-2 MUST be skipped.
        let yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "请\t900000\tqyyc\n晴\t200000\tqyoq\n跟\t800000\tgfzg\n打\t900000\tdasd\n",
            "清\t400000\tqysd\n"
        );
        let lm_tsv = concat!(
            "U\t请\t-3.2\nU\t晴\t-5.8\nU\t清\t-4.8\nU\t跟\t-3.8\nU\t打\t-3.5\n",
            "B\t请跟\t-2.2\nB\t跟打\t-1.8\nW\t跟打\t2.0\n"
        );
        let dict = TigerDict::from_yaml_for_scheme(yaml, InputScheme::MohuZrm).unwrap();
        let mut lm = ZhLm::from_tsv(lm_tsv);
        let comp2 = lm.make_mohu_zrm_compound2_index(&dict);
        let nn_cfg = SyntheticConfig {
            alpha_3g: 1.0,
            eos_w_3g: 0.0,
            gate_tau_3g: 50.0,
            ..SyntheticConfig::default()
        };
        lm.set_neural(
            TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(
                &nn_cfg,
                &['请', '晴', '清', '跟', '打'],
                &[(6, 8.0), (7, -8.0), (8, 0.0), (9, 0.0), (10, 0.0)],
                true,
            ))
            .unwrap(),
        );
        let lexicon = EnglishLexicon::from_tsv("");
        let companion = CompanionAssets::empty();
        let store = UserStore::open_in_memory().unwrap();
        let cfg = DecodeConfig {
            input_scheme: InputScheme::MohuZrm,
            enable_user_learning: true,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        };

        // Seed confirmed personal entity "晴跟打" with strong standalone jump so #1 leads #2 by > 4.0 nats.
        let key = scheme_code_key(InputScheme::MohuZrm, "qygfda");
        store.record_personal_entity(&key, "晴跟打", Some(8.5));
        store.record_personal_entity(&key, "晴跟打", Some(8.5));

        let mut cache_skip = IncrementalDecodeCache::new();
        let out_skip = decode_lattice_with_extras(
            &[dual("qygfda")], "", &cfg, &dict, &lexicon, &lm, &companion,
            &store, PackOverlay::empty_ref(), 0, 0,
            &ExtraScoringContext { compound2_override: Some(&comp2), ..ExtraScoringContext::default() },
            Some(&mut cache_skip),
        );
        assert_eq!(out_skip.candidates[0].text, "晴跟打");
        assert!(
            !out_skip.telemetry.neural_escalated,
            "P1-4a zero-latency-tax gate must skip Stage-2 when confirmed #1 entity leads by > 4.0 with no high-user competitor"
        );
        assert!(cache_skip.neural_scratch.is_none());

        // Under NOLEARN, zero-latency-tax gate MUST NOT fire (Stage-2 runs normally for "请跟打").
        let cfg_nolearn = DecodeConfig { enable_user_learning: false, ..cfg.clone() };
        let out_nolearn = decode_lattice_with_extras(
            &[dual("qygfda")], "", &cfg_nolearn, &dict, &lexicon, &lm, &companion,
            &store, PackOverlay::empty_ref(), 0, 0,
            &ExtraScoringContext { compound2_override: Some(&comp2), ..ExtraScoringContext::default() },
            None,
        );
        assert_eq!(out_nolearn.candidates[0].text, "请跟打");
        assert!(out_nolearn.telemetry.neural_escalated);

        // When a competitor ALSO has user_score >= 1.0, Stage-2 MUST NOT be skipped.
        store.record_personal_entity(&key, "清跟打", Some(2.0));
        store.record_personal_entity(&key, "清跟打", Some(2.0));
        let out_comp = decode_lattice_with_extras(
            &[dual("qygfda")], "", &cfg, &dict, &lexicon, &lm, &companion,
            &store, PackOverlay::empty_ref(), 0, 0,
            &ExtraScoringContext { compound2_override: Some(&comp2), ..ExtraScoringContext::default() },
            None,
        );
        assert!(
            out_comp.telemetry.neural_escalated,
            "when a competitor has user_score >= 1.0, Stage-2 must still run to arbitrate"
        );

        // 2. top0_isolated_2char_w exemption: isolated 2-char high-W #1 ("码表", W=2.8) under 5-gram
        //    vs #2 ("马标", W=0.0). Under NOLEARN (user_score == 0), top0_isolated_2char_w prunes "马标"
        //    so #1 stays "码表"; with P1-4a exemption (user_score > 0), #2 enters Stage-2 and flips!
        let yaml2 = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "码\t900000\tmass\n表\t900000\tbcfe\n马\t800000\tmaaa\n标\t800000\tbcms\n"
        );
        let lm2_tsv = "U\t码\t-3.5\nU\t表\t-3.5\nU\t马\t-4.2\nU\t标\t-4.2\nW\t码表\t2.8\n";
        let fg2 = build_test_tcsknm03(
            &[("<unk>", 10), ("<s>", 20), ("</s>", 20), ("码", 200), ("表", 200), ("马", 195), ("标", 195)],
            [&[(&[3], 0, &[(4, 220)]), (&[5], 0, &[(6, 200)])], &[], &[], &[]],
        );
        let dict2 = TigerDict::from_yaml_for_scheme(yaml2, InputScheme::MohuZrm).unwrap();
        let mut lm2 = ZhLm::from_tsv(lm2_tsv);
        lm2.set_fivegram(FivegramLm::from_bytes(fg2).unwrap());
        let comp2_b = lm2.make_mohu_zrm_compound2_index(&dict2);
        // Neural strongly favors "马标" over "码表" if "马标" is allowed into the Stage-2 pool.
        let mut nn2 = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(
            &SyntheticConfig { alpha_5g: 1.0, eos_w_5g: 0.0, gate_tau_5g: 50.0, ..SyntheticConfig::default() },
            &['码', '表', '马', '标'],
            &[(6, -6.0), (7, -6.0), (8, 8.0), (9, 8.0)],
            true,
        ))
        .unwrap();
        nn2.override_fusion_params(Some(0.0), Some(0.0), Some(0.0));
        lm2.set_neural(nn2);

        let store2 = UserStore::open_in_memory().unwrap();
        let key2 = scheme_code_key(InputScheme::MohuZrm, "mabc");
        // Mild user_score > 0 on "马标" so Stage-1 still ranks "码表" #1 and "马标" #2.
        store2.record_personal_entity(&key2, "马标", Some(0.5));

        // Control (NOLEARN): top0_isolated_2char_w blocks #2 "马标" (W=0.0 < 0.72) -> stays "码表".
        let out_iso_nolearn = decode_lattice_with_extras(
            &[dual("mabc")], "", &cfg_nolearn, &dict2, &lexicon, &lm2, &companion,
            &store2, PackOverlay::empty_ref(), 0, 0,
            &ExtraScoringContext { compound2_override: Some(&comp2_b), ..ExtraScoringContext::default() },
            None,
        );
        assert!(out_iso_nolearn.telemetry.stage2_top0_isolated_2char_w.is_some());
        assert_eq!(out_iso_nolearn.candidates[0].text, "码表", "NOLEARN control must preserve top0_isolated_2char_w anti-flip guard");

        // With learning enabled: #2 "马标" has user_score > 0 -> exempt from top0_isolated_2char_w -> flips to "马标"!
        let out_iso = decode_lattice_with_extras(
            &[dual("mabc")], "", &cfg, &dict2, &lexicon, &lm2, &companion,
            &store2, PackOverlay::empty_ref(), 0, 0,
            &ExtraScoringContext { compound2_override: Some(&comp2_b), ..ExtraScoringContext::default() },
            None,
        );
        assert!(out_iso.telemetry.stage2_top0_isolated_2char_w.is_some());
        assert_eq!(out_iso.telemetry.stage1_top1_text.as_deref(), Some("码表"));
        assert!(out_iso.telemetry.neural_escalated);
        assert_eq!(
            out_iso.candidates[0].text, "马标",
            "P1-4a: #2 candidate with user_score > 0 must be exempt from top0_isolated_2char_w pruning and enter Stage-2"
        );
    }

    #[test]
    fn test_p1_4b_confirmed2_entity_unk_exemption_and_symmetric_unk_guard() {
        // Synthetic neural vocab contains '我', '请', '跟', '打', but OMITS '晴' (so '晴' is UNK CJK).
        // Embed inside sentence "我请跟打" vs "我晴跟打" so standalone_topup does not mask the Stage-1 #2 check.
        let yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "我\t950000\twopd\n请\t900000\tqyyc\n晴\t200000\tqyoq\n跟\t800000\tgfzg\n打\t900000\tdasd\n"
        );
        let lm_tsv = concat!(
            "U\t我\t-2.5\nU\t请\t-2.5\nU\t晴\t-7.5\nU\t跟\t-3.5\nU\t打\t-3.5\n",
            "B\t我请\t-0.8\nB\t请跟\t-0.6\nB\t跟打\t-0.8\nT\t请跟打\t-0.8\nW\t请跟\t2.6\nW\t跟打\t2.4\n"
        );
        let dict = TigerDict::from_yaml_for_scheme(yaml, InputScheme::MohuZrm).unwrap();
        let mut lm = ZhLm::from_tsv(lm_tsv);
        let comp2 = lm.make_mohu_zrm_compound2_index(&dict);
        // Neural heavily penalizes '请' (id 7) and favors UNK (id 3) so if #2 "我晴跟打" is NOT dropped
        // by the UNK CJK guard, it flips cleanly to #1!
        let nn_cfg = SyntheticConfig {
            alpha_3g: 1.0,
            eos_w_3g: 0.0,
            gate_tau_3g: 50.0,
            ..SyntheticConfig::default()
        };
        let mut nn = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(
            &nn_cfg,
            &['我', '请', '跟', '打'],
            &[(3, 10.0), (6, 0.0), (7, -10.0), (8, 0.0), (9, 0.0)],
            true,
        ))
        .unwrap();
        nn.override_fusion_params(Some(0.0), Some(0.0), Some(0.0));
        lm.set_neural(nn);
        assert!(lm.neural.as_ref().unwrap().contains_unk_cjk("我晴跟打"));
        assert!(!lm.neural.as_ref().unwrap().contains_unk_cjk("我请跟打"));

        let lexicon = EnglishLexicon::from_tsv("");
        let companion = CompanionAssets::empty();
        let cfg = DecodeConfig {
            input_scheme: InputScheme::MohuZrm,
            enable_user_learning: true,
            enable_fast_phrases: false,
            ..DecodeConfig::default()
        };
        let key = scheme_code_key(InputScheme::MohuZrm, "qygfda");

        // Case A: confirmations == 1 (Stage-1 ranks "我请跟打" #1, "我晴跟打" #2).
        // Because confirmations < 2, UNK guard MUST still drop #2 "我晴跟打" from Stage-2 reranking.
        let store1 = UserStore::open_in_memory().unwrap();
        store1.record_personal_entity(&key, "晴跟打", Some(1.0));
        let out1 = decode_lattice_with_extras(
            &[dual("woqygfda")], "", &cfg, &dict, &lexicon, &lm, &companion,
            &store1, PackOverlay::empty_ref(), 0, 0,
            &ExtraScoringContext { compound2_override: Some(&comp2), ..ExtraScoringContext::default() },
            None,
        );
        assert_eq!(out1.telemetry.stage1_top1_text.as_deref(), Some("我请跟打"));
        assert_eq!(
            out1.candidates[0].text, "我请跟打",
            "confirmations == 1 entity containing UNK CJK must NOT bypass #2 UNK guard"
        );

        // Case B: confirmations == 2 (Stage-1 still ranks "我请跟打" #1, "我晴跟打" #2).
        // P1-4b exempts confirmed >= 2 entity from #2 UNK CJK drop, so Stage-2 evaluates & flips it!
        let store2 = UserStore::open_in_memory().unwrap();
        store2.record_personal_entity(&key, "晴跟打", Some(0.5));
        store2.record_personal_entity(&key, "晴跟打", Some(0.5));
        let out2 = decode_lattice_with_extras(
            &[dual("woqygfda")], "", &cfg, &dict, &lexicon, &lm, &companion,
            &store2, PackOverlay::empty_ref(), 0, 0,
            &ExtraScoringContext { compound2_override: Some(&comp2), ..ExtraScoringContext::default() },
            None,
        );
        assert_eq!(out2.telemetry.stage1_top1_text.as_deref(), Some("我请跟打"));
        assert_eq!(
            out2.candidates[0].text, "我晴跟打",
            "P1-4b: confirmed >= 2 entity containing UNK CJK must be exempt from #2 UNK drop"
        );
    }

}
