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
    pure_lm1_score: f64,
    user_score: f64,
    rendered: String,
    spans: Vec<SpanDebug>,
    span_meta: Vec<SpanMeta>,
    /// True iff this hypothesis is a single full-span confirmed (`!is_draft`) personal entity.
    is_full_confirmed_personal_entity: bool,
    /// True iff this hypothesis is a cross-regime or 1-hit draft fallback.
    is_regime_fallback: bool,
    /// Pre-clamping score for presentation-clamped candidates (e.g. 1-hit drafts).
    genuine_score: Option<f64>,
    /// Span index ranges `(start, end, is_oov_cjk)` belonging to confirmed (`confirmations >= 2`)
    /// personal entities: all ranges exempt `#2` UNK CJK in Stage-2; `is_oov_cjk` enables BPE floor.
    confirmed2_entity_spans: Vec<(usize, usize, bool)>,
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
    /// Exact `decoder.rs` Stage-2 backoff gate multiplier (`0.0`, `0.5`, or `1.0`) on Stage-1 Top-1.
    pub stage2_bo_boost_mult: f64,
    /// Exact `decoder.rs` Stage-2 isolated 2-char compound `W >= 0.72` predicate on Stage-1 Top-1.
    pub stage2_top0_isolated_2char_w: Option<f64>,
    /// Per-full-candidate Stage-2 gate metadata aligned 1:1 with full candidates.
    pub candidate_gate_meta: Vec<CandidateGateMeta>,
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
    HomocodeSymmetryTie,
    ModelRankMiss,
}

impl WaterfallStage {
    pub const ALL: [Self; 9] = [
        Self::DictOrGateMiss, Self::SlotCapMiss, Self::BeamPruneMiss,
        Self::RerankPoolTruncMiss, Self::NeuralFlipRegression, Self::NeuralGateBlock,
        Self::NeuralGuardBlock, Self::HomocodeSymmetryTie, Self::ModelRankMiss,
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
fn mohu_is_splittable_4code(dict: &TigerDict, code: &str) -> bool {
    let b = code.as_bytes();
    if b.len() != 4 || !b.iter().all(u8::is_ascii_lowercase) {
        return false;
    }
    let valid2 = |k0: u8, k1: u8| (dict.mohu_valid_y2_mask(k0) & (1u32 << (k1 - b'a'))) != 0;
    valid2(b[0], b[1]) && valid2(b[2], b[3])
}

#[inline]
const fn mohu_p34_base_tier_bonus(kind: SpanKind, has_fivegram: bool, splittable_p4: bool) -> f64 {
    match kind {
        SpanKind::Primary3 => if has_fivegram { 0.0 } else { 0.25 },
        SpanKind::Primary4 => {
            if splittable_p4 {
                if has_fivegram { -0.55 } else { -0.80 }
            } else if has_fivegram {
                0.35
            } else {
                0.95
            }
        }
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
        let base = fx_step(self.entities_fingerprint(), u64::from(self.fast_preedit));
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
pub(crate) struct BeamHasher(u64);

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

trait GenKey: Copy + Eq + Default {
    fn hash_key(self) -> u64;
}

impl GenKey for (u64, u64) {
    #[inline]
    fn hash_key(self) -> u64 { fx_step(fx_step(0, self.0), self.1) }
}
impl GenKey for u64 {
    #[inline]
    fn hash_key(self) -> u64 { self }
}
impl GenKey for u32 {
    #[inline]
    fn hash_key(self) -> u64 { fx_step(0, u64::from(self)) }
}

#[derive(Debug, Clone, Copy, Default)]
struct GenSlot<K, V> {
    key: K,
    gen: u32,
    val: V,
}

#[derive(Debug, Clone)]
struct GenHashTable<K, V, const INIT_CAP: usize, const MAX_CAP: usize> {
    slots: Vec<GenSlot<K, V>>,
    mask: usize,
    gen: u32,
    used: usize,
}

impl<K: GenKey, V: Copy + Default, const INIT_CAP: usize, const MAX_CAP: usize> Default
    for GenHashTable<K, V, INIT_CAP, MAX_CAP>
{
    fn default() -> Self {
        Self { slots: Vec::new(), mask: 0, gen: 1, used: 0 }
    }
}

impl<K: GenKey, V: Copy + Default, const INIT_CAP: usize, const MAX_CAP: usize>
    GenHashTable<K, V, INIT_CAP, MAX_CAP>
{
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
        let new_cap = if self.slots.is_empty() { INIT_CAP } else { self.slots.len() * 2 };
        let new_mask = new_cap - 1;
        let mut next = vec![GenSlot::default(); new_cap];
        let g = self.gen;
        for &s in &self.slots {
            if s.gen == g {
                let h = s.key.hash_key();
                let mut idx = ((h ^ (h >> 32)) as usize) & new_mask;
                while next[idx].gen == g {
                    idx = (idx + 1) & new_mask;
                }
                next[idx] = s;
            }
        }
        self.slots = next;
        self.mask = new_mask;
    }

    #[inline]
    fn get(&self, key: K) -> Option<V> {
        if self.slots.is_empty() {
            return None;
        }
        let h = key.hash_key();
        let mut idx = ((h ^ (h >> 32)) as usize) & self.mask;
        let g = self.gen;
        loop {
            let s = self.slots[idx];
            if s.gen != g {
                return None;
            }
            if s.key == key {
                return Some(s.val);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn upsert(&mut self, key: K, init: V, update: impl FnOnce(&mut V)) -> bool {
        if (self.used + 1) * 2 >= self.slots.len() {
            self.grow();
        }
        let h = key.hash_key();
        let mut idx = ((h ^ (h >> 32)) as usize) & self.mask;
        let g = self.gen;
        loop {
            let s = self.slots[idx];
            if s.gen != g {
                self.slots[idx] = GenSlot { key, gen: g, val: init };
                self.used += 1;
                return true;
            }
            if s.key == key {
                update(&mut self.slots[idx].val);
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn trim(&mut self) {
        self.clear();
        if self.slots.len() > MAX_CAP {
            *self = Self::default();
        }
    }
}

type StateCountTable = GenHashTable<(u64, u64), u8, 512, 2048>;
type SeenHashTable = GenHashTable<u64, (), 512, 2048>;
type LookaheadTable = GenHashTable<u32, f64, 256, 1024>;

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
    exact: ExactDecodeCache,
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

    pub fn snapshot_exact(&self) -> ExactDecodeCache { self.exact.clone() }

    fn clear_preedit_state(&mut self) {
        self.exact = ExactDecodeCache::default();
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
    pub(crate) fn last_output_ref(&self) -> Option<&DecodeOutput> { self.exact.last_output_ref() }

    #[allow(clippy::too_many_arguments)]
    pub fn lookup_exact_full(
        &self, segments: &[LatticeSegment], committed_history: &str, config: &DecodeConfig,
        store: &UserStore, pack_revision: u64, engine_revision: u64, extras: &ExtraScoringContext<'_>,
    ) -> Option<DecodeOutput> {
        self.exact.lookup_exact_full(segments, committed_history, config, store, pack_revision, engine_revision, extras)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lookup_exact_full_paged(
        &self, segments: &[LatticeSegment], committed_history: &str, config: &DecodeConfig,
        store: &UserStore, pack_revision: u64, engine_revision: u64, extras: &ExtraScoringContext<'_>,
        page_index: usize,
    ) -> Option<(usize, usize, DecodeOutput)> {
        self.exact.lookup_exact_full_paged(segments, committed_history, config, store, pack_revision, engine_revision, extras, page_index)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn take_exact_full(
        &mut self, segments: &[LatticeSegment], committed_history: &str, config: &DecodeConfig,
        store: &UserStore, pack_revision: u64, engine_revision: u64, extras: &ExtraScoringContext<'_>,
    ) -> Option<DecodeOutput> {
        let out = self.exact.take_exact_full(segments, committed_history, config, store, pack_revision, engine_revision, extras)?;
        self.last_prefix_reused_keys = out.active_key_count;
        Some(out)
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

fn mohu_regime_score(hyp: &BeamHyp, dict: &TigerDict, total_keys: usize, has_fivegram: bool) -> f64 {
    let delta_rew = if has_fivegram {
        1.45
    } else if total_keys >= 6 {
        2.00
    } else {
        0.85
    };
    let mut cjk_chars = 0usize;
    let mut en_keys = 0usize;
    let mut p34_bonus = 0.0_f64;
    for (sp, sm) in hyp.spans.iter().zip(hyp.span_meta.iter()) {
        if is_zh_span_kind(sp.kind) {
            cjk_chars += sp.surface.chars().filter(|&c| is_cjk_char(c)).count();
            let splittable_p4 = sp.kind == SpanKind::Primary4
                && total_keys >= 6
                && mohu_is_splittable_4code(dict, &sp.raw_code);
            p34_bonus += mohu_p34_base_tier_bonus(sp.kind, has_fivegram, splittable_p4).max(0.0);
        } else if matches!(sp.kind, SpanKind::EngAuto | SpanKind::EngCap | SpanKind::EngVerbatim) {
            en_keys += sm.raw_end.saturating_sub(sm.raw_start);
        }
    }
    hyp.score - p34_bonus + delta_rew * (cjk_chars as f64 + (en_keys as f64) * 0.5)
}

fn is_neural_2code_regime(
    scheme: InputScheme,
    two_code_pass: bool,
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
        two_code_pass || (top0.spans.len() >= 3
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
            display: "'".into(), raw: "'".into(), surface: String::new(), style: "en_verbatim".into(),
            badge: Some("EN".into()), suspect_level: 0, focus_kind: PreeditFocusKind::None, span_index: None,
        });
    }
    if trailing_pinyin {
        preedit.push(PreeditSegment {
            display: "`".into(), raw: "`".into(), surface: String::new(), style: "py_lookup".into(),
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
fn run_lattice_pass(
    env: &DecodeEnv<'_>,
    segments: &[LatticeSegment],
    cur_cached_segs: &[LatticeSegment],
    total_keys: usize,
    full_dual_code: Option<&str>,
    model_history: &str,
    allow_single1: bool,
    slot_caps: (usize, usize, usize),
    can_cache_prefix: bool,
    max_returned_cands: usize,
    fp_key: (u64, u64, u64, u64, u64, (u64, u64), u64, u64),
    mut previous_prefix: Option<PrefixBeamState>,
    prob_cache_opt: &mut Option<FivegramProbCache>,
    beam_scratch: &mut BeamScratch,
) -> (Vec<BeamHyp>, Vec<Vec<CandidateEdge>>, Option<DpSnapshot>, usize) {
    let (config_fp, history_tail_fp, extras_fp, entities_fp, amend_fp, store_revision, pack_revision, engine_revision) = fp_key;
    let check_len2 = !env.two_code_pass && !env.lm.has_fivegram();
    let edge_common_opt = previous_prefix.as_ref().filter(|_| total_keys >= 2).and_then(|ps| {
        if ps.total_keys >= 2
            && ps.config_fp == config_fp
            && ps.history_tail_fp == history_tail_fp
            && ps.entities_fp == entities_fp
            && ps.amend_fp == amend_fp
            && ps.store_revision == store_revision
            && ps.pack_revision == pack_revision
            && ps.engine_revision == engine_revision
            && (check_len2 || (ps.total_keys == 2) == (total_keys == 2))
            && (!env.is_mohu_zrm() || env.two_code_pass || (ps.total_keys >= 6) == (total_keys >= 6))
        {
            let ck = compute_common_prefix_keys(&ps.segments, ps.total_keys, cur_cached_segs, total_keys);
            (ck > 0 && ck < ps.dp_ranges.len()).then_some(ck)
        } else {
            None
        }
    });
    let dp_common_opt = edge_common_opt.filter(|_| previous_prefix.as_ref().is_some_and(|ps| ps.extras_fp == extras_fp));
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
    let mut tail_edges_by_start = std::mem::take(&mut beam_scratch.tail_edges_buf);
    prepare_tail_edges_buf(&mut tail_edges_by_start, total_keys);
    populate_lattice_edges(
        env, segments, total_keys, reused_edge_keys, allow_single1, slot_caps,
        &mut beam_scratch.dict_entries_buf, &mut beam_scratch.compound2_buf,
        &mut edges_by_start, &mut tail_edges_by_start,
    );
    let (hyps, dp_snapshot) = run_beam_dp(
        env, total_keys, full_dual_code, model_history, &edges_by_start, &tail_edges_by_start,
        reused_prefix, can_cache_prefix, max_returned_cands, false, prob_cache_opt.as_mut(), beam_scratch,
    );
    beam_scratch.tail_edges_buf = tail_edges_by_start;
    (hyps, edges_by_start, dp_snapshot, reused_edge_keys)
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
        if c.exact.last_full_key.as_ref() == Some(&full_key) {
            if let Some(ref cached_out) = c.exact.last_output {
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
                c.exact.last_full_key = Some(full_key);
                c.prefix_state = None;
                if paged_return {
                    let res = slice_cached_page(&output, config.page_size, page_index);
                    c.exact.last_output = Some(output);
                    return res;
                }
                c.exact.last_output = Some(output.clone());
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
    let full_dual_code = match segments {
        [LatticeSegment::Dual { keys }] if keys.len() == total_keys => Some(keys.as_str()),
        _ => None,
    };
    let fp_key = (
        config_fp, history_tail_fp, extras_fp, entities_fp, amend_fp,
        store_revision, pack_revision, engine_revision,
    );
    let mut beam_scratch = cache.as_deref_mut().map(|c| std::mem::take(&mut c.beam_scratch)).unwrap_or_default();
    let prev_p1 = cache.as_deref_mut().and_then(|c| c.prefix_state.take());
    let max_returned_cands = max_returned_cands_for(segments, config, lm, active_scheme, false, extras.fast_preedit);
    let (mut unique_hyps, edges_by_start, dp_snapshot, reused_edge_keys) = run_lattice_pass(
        &env, segments, &cur_cached_segs, total_keys, full_dual_code, model_history,
        scan.allow_single1, slot_caps, can_cache_prefix, max_returned_cands, fp_key,
        prev_p1, &mut prob_cache_opt, &mut beam_scratch,
    );

    // LIFO fallback if active `amend_constraints` yield an unsatisfiable lattice (never return empty).
    if unique_hyps.is_empty() && !extras.amend_constraints.is_empty() {
        let fallback_extras = ExtraScoringContext {
            live_entities: extras.live_entities,
            cancel_token: extras.cancel_token,
            fast_preedit: extras.fast_preedit,
            fast_phrases: extras.fast_phrases,
            compound2_override: extras.compound2_override,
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

    let mut used_two_code_pass = false;
    let mut effective_reused_keys = reused_edge_keys;
    let mut mohu_pass1_fallbacks: Vec<BeamHyp> = Vec::new();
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
    let all_dual_or_en = segments.iter().all(|s| matches!(
        s,
        LatticeSegment::Dual { .. } | LatticeSegment::Cap { .. } | LatticeSegment::Verbatim { .. }
    ));
    let mohu_two_eligible = is_mohu_zrm && mohu_non_en_keys >= 4 && all_dual_or_en;
    let amend_preserves_two_code = extras
        .amend_constraints
        .iter()
        .any(|c| c.preserve_two_code_regime && c.raw_end.saturating_sub(c.raw_start) == 2)
        && total_keys >= 4
        && all_dual_or_en;
    let two_sig = if is_mohu_zrm {
        TwoCodeSig { eligible: mohu_two_eligible || amend_preserves_two_code, all_explicit_std: false }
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
    let has_active_full_draft = extras.amend_constraints.is_empty()
        && !extras.fast_preedit
        && full_dual_keys.is_some_and(|keys| {
            store.has_any_active_draft_for_code(&scheme_code_key(active_scheme, keys))
        });
    let entity_triggers_two_code = !is_mohu_zrm && !two_sig.eligible && has_active_full_confirmed_entity;
    if two_sig.eligible || entity_triggers_two_code {
        let two_env = DecodeEnv { two_code_pass: true, ..env };
        let prev_p2 = cache.as_deref_mut().and_then(|c| c.two_code_prefix_state.take());
        let two_pool = max_returned_cands_for(segments, config, lm, active_scheme, true, extras.fast_preedit);
        let (two_hyps, two_edges, two_snapshot, two_edge_reused) = run_lattice_pass(
            &two_env, segments, &cur_cached_segs, total_keys, full_dual_code, model_history,
            scan.allow_single1, default_slot_caps_for(active_scheme, true), can_cache_prefix,
            two_pool, fp_key, prev_p2, &mut prob_cache_opt, &mut beam_scratch,
        );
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
                    } else if amend_preserves_two_code
                        && extras.amend_constraints.iter().all(|c| c.raw_end.saturating_sub(c.raw_start) == 2)
                    {
                        true
                    } else if !mix_has_p34 {
                        two.score >= mix.score - 1e-6
                    } else {
                        mohu_regime_score(two, dict, total_keys, lm.has_fivegram())
                            >= mohu_regime_score(mix, dict, total_keys, lm.has_fivegram())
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
                for h in unique_hyps.iter().filter(|h| h.spans.len() == 1 && h.spans[0].kind == SpanKind::Primary4) {
                    if !mohu_pass1_fallbacks.iter().any(|x| x.rendered == h.rendered) {
                        mohu_pass1_fallbacks.push(h.clone());
                    }
                }
                if total_keys == 4 && matches!(segments, [LatticeSegment::Dual { keys }] if keys.len() == 4) {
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
                                    pure_lm1_score: lm_score,
                                    user_score: user_delta,
                                    rendered: surface.to_string(),
                                    spans: vec![SpanDebug {
                                        raw_code: edge.raw_code.to_string(), surface: surface.to_string(),
                                        kind: SpanKind::Primary4, dict_rank: edge.dict_rank, lm_score,
                                        tier_delta, rank_penalty, cs_delta: 0.0, user_delta,
                                        annotation: None, total_span_score,
                                    }],
                                    span_meta: vec![SpanMeta {
                                        raw_start: 0, raw_end: 4, matched_word_w: 0.0,
                                        matched_order: 1, hist_depth: 0, is_explicit_short,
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
                    if mohu_pass1_fallbacks.len() >= 8 { break; }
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

    if store.has_candidate_overrides() {
        let is_hidden = |h: &BeamHyp| {
            is_spans_hidden_canon(store, active_scheme, full_dual_code, &h.rendered, &h.spans, config.pangu_spacing)
        };
        unique_hyps.retain(|h| !is_hidden(h));
        mohu_pass1_fallbacks.retain(|h| !is_hidden(h));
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
            if to_insert.len() >= 8 { break; }
        }
        if !to_insert.is_empty() {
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

    // B9: presentation-only post-Stage-2 surfacing of up to 2 active standalone 1-hit drafts
    // into Top-5 (strictly below `#1`); drafts never enter DP or Stage-2 inputs.
    if has_active_full_draft && !unique_hyps.is_empty() {
        if let Some(keys) = full_dual_keys {
            let mut drafts = collect_standalone_draft_hyps(&env, keys, total_keys, model_history, prob_cache_opt.as_mut());
            drafts.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.rendered.cmp(&b.rendered)));
            let is_clean = |h: &BeamHyp| !h.spans.iter().any(|sp| sp.kind == SpanKind::IncompleteTail);
            let mut target_drafts: Vec<BeamHyp> = Vec::with_capacity(2);
            for fb in drafts {
                if (unique_hyps[0].rendered == fb.rendered && is_clean(&unique_hyps[0]))
                    || target_drafts.iter().any(|h| h.rendered == fb.rendered)
                {
                    continue;
                }
                target_drafts.push(fb);
                if target_drafts.len() >= 2 {
                    break;
                }
            }
            let clean_top5_idx = |rendered: &str, hyps: &[BeamHyp]| -> Option<usize> {
                hyps.iter().enumerate().take(5).skip(1).find_map(|(idx, h)| {
                    (h.rendered == rendered && is_clean(h)).then_some(idx)
                })
            };
            let n_missing = target_drafts
                .iter()
                .filter(|fb| clean_top5_idx(&fb.rendered, &unique_hyps).is_none())
                .count();
            if n_missing > 0 {
                let mut to_surface: Vec<BeamHyp> = Vec::with_capacity(target_drafts.len());
                for mut fb in target_drafts {
                    if let Some(existing_idx) = clean_top5_idx(&fb.rendered, &unique_hyps) {
                        if existing_idx + n_missing < 5 {
                            continue;
                        }
                        let mut existing = unique_hyps.remove(existing_idx);
                        existing.genuine_score.get_or_insert(existing.score);
                        existing.is_regime_fallback = true;
                        to_surface.push(existing);
                    } else {
                        if let Some(dup_idx) = unique_hyps.iter().position(|h| h.rendered == fb.rendered) {
                            if dup_idx == 0 {
                                continue;
                            }
                            let existing = unique_hyps.remove(dup_idx);
                            if is_clean(&existing) {
                                fb = existing;
                            }
                        }
                        fb.genuine_score.get_or_insert(fb.score);
                        fb.is_regime_fallback = true;
                        to_surface.push(fb);
                    }
                }
                if !to_surface.is_empty() {
                    to_surface.sort_by(|a, b| {
                        let ga = a.genuine_score.unwrap_or(a.score);
                        let gb = b.genuine_score.unwrap_or(b.score);
                        gb.total_cmp(&ga).then_with(|| a.rendered.cmp(&b.rendered))
                    });
                    let n = to_surface.len();
                    let top0_score = unique_hyps[0].score;
                    let max_insert = 5usize.saturating_sub(n).max(1).min(unique_hyps.len());
                    let mut insert_at = 1usize.min(unique_hyps.len());
                    while insert_at < max_insert && unique_hyps[insert_at].score >= top0_score {
                        insert_at += 1;
                    }
                    let hi = unique_hyps[insert_at - 1].score;
                    let lo = unique_hyps.get(insert_at).map(|h| h.score);
                    let eps = (top0_score.abs() * 1e-9).max(1e-6);
                    let mut prev = hi;
                    for (i, fb) in to_surface.iter_mut().enumerate() {
                        let s = match lo {
                            Some(lo) if hi > lo => {
                                let cand = lo + (hi - lo).min(0.10) * ((n - i) as f64 / (n + 1) as f64);
                                if cand < top0_score && cand < prev && cand >= lo { cand } else { top0_score.min(prev) - eps }
                            }
                            _ => top0_score.min(prev) - if lo.is_some() { eps } else { 0.01 },
                        };
                        fb.score = s;
                        prev = s;
                    }
                    for tail_h in unique_hyps.iter_mut().skip(insert_at) {
                        if tail_h.score > prev {
                            tail_h.genuine_score.get_or_insert(tail_h.score);
                            tail_h.score = prev;
                            tail_h.is_regime_fallback = true;
                        }
                    }
                    unique_hyps.splice(insert_at..insert_at, to_surface);
                }
            }
        }
    }

    let telemetry = DecodeStepTelemetry {
        neural_escalated,
        stage1_top1_text,
        stage1_top2_gap,
        candidate_orthogonal_scores: if extras.fast_preedit {
            Vec::new()
        } else {
            unique_hyps.iter().map(|h| (h.pure_lm1_score, h.user_score)).collect()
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
    };

    let max_score = unique_hyps.first().map_or(0.0, |h| h.score);
    let sum_exp = unique_hyps.iter().map(|h| (h.score - max_score).exp()).sum::<f64>().max(1e-12);
    let trailing_cap_active = unique_hyps
        .first()
        .and_then(|h| h.spans.last().zip(h.span_meta.last()))
        .is_some_and(|(sp, sm)| sp.kind == SpanKind::EngCap && sm.raw_end == total_keys);

    let mut preedit_segments = rebuild_preedit_segments_from_top1(
        unique_hyps.first().map_or(&[], |h| h.spans.as_slice()),
        scan.trailing_empty_verbatim,
        scan.trailing_empty_pinyin,
    );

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
                if partial_candidates.len() >= 3 { break; }
                let prefix_spans = &best.spans[..prefix_span_count];
                let prefix_meta = &best.span_meta[..prefix_span_count];
                if prefix_spans.last().is_some_and(|sp| sp.kind == SpanKind::IncompleteTail) {
                    continue;
                }
                let consumed_keys = prefix_meta.last().map_or(0, |sm| sm.raw_end);
                if consumed_keys == 0 || consumed_keys >= total_keys { continue; }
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
                    genuine_score: None,
                    is_synthetic_draft: false,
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
            genuine_score: h.genuine_score, is_synthetic_draft: false,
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
    let has_overrides = store.has_candidate_overrides();
    let prev_top0_before_overrides = has_overrides.then(|| candidates.first().map(|c| c.text.clone())).flatten();
    if has_overrides {
        apply_candidate_hides(
            full_dual_code, total_keys, active_scheme, config, store, &mut candidates,
        );
    }
    inject_embedded_draft_runner_up(
        &env,
        used_two_code_pass,
        full_dual_code,
        total_keys,
        &mut candidates,
    );
    if has_overrides {
        apply_candidate_pins_and_finalize(
            full_dual_code, total_keys, active_scheme, config, dict, lm, store,
            extras.amend_constraints.is_empty(), scan.trailing_empty_verbatim, scan.trailing_empty_pinyin,
            prev_top0_before_overrides.as_deref(),
            &mut candidates, &mut preedit_segments,
        );
    }
    let mut candidates = if config.enable_post_filters && config.traditional_output {
        crate::filter::apply_post_filters(candidates, config)
    } else {
        candidates
    };
    populate_candidate_diff_ranges(&mut candidates, total_keys);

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
            c.exact = ExactDecodeCache::default();
        } else {
            c.exact.last_full_key = Some(full_key);
            if paged_return {
                let page_res = slice_cached_page(&output, config.page_size, page_index);
                c.exact.last_output = Some(output);
                return page_res;
            }
            c.exact.last_output = Some(output.clone());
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
        genuine_score: None,
        is_synthetic_draft: false,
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
                surface: pin1_entries[0].to_string(),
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

    recompute_softmax_confidences(&mut merged);
    *candidates = merged;
}

pub(crate) fn recompute_softmax_confidences(cands: &mut [CandidateView]) {
    if cands.is_empty() {
        return;
    }
    let max_s = cands.iter().map(|c| c.score).fold(f64::NEG_INFINITY, f64::max);
    let sum_e: f64 = cands.iter().map(|c| (c.score - max_s).exp()).sum::<f64>().max(1e-12);
    for c in cands {
        c.confidence = ((c.score - max_s).exp() / sum_e).clamp(0.0, 1.0);
    }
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
    let span_refs: Vec<(&str, &str)> = canon_spans.iter().map(|(rc, sf)| (*rc, sf.as_ref())).collect();
    store.is_utterance_hidden(scheme, full_code, canon_full.as_ref(), &span_refs, pangu_spacing)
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
        let badge = match sp.kind {
            SpanKind::PinyinLookup => Some("拼".into()),
            SpanKind::EngVerbatim => Some("EN".into()),
            SpanKind::QuickSymbol => Some("符".into()),
            _ => None,
        };
        let display = if sp.kind == SpanKind::PinyinLookup {
            format!("`{}", sp.raw_code)
        } else {
            sp.raw_code.clone()
        };
        segs.push(PreeditSegment {
            display, raw: sp.raw_code.clone(), surface: sp.surface.clone(),
            style: style.into(), badge, suspect_level: 0,
            focus_kind: PreeditFocusKind::None, span_index: Some(span_idx),
        });
    }
    push_trailing_mode_badges(&mut segs, trailing_empty_verbatim, trailing_empty_pinyin);
    segs
}

fn synthesize_pinned_candidate(
    keys: &str,
    surface: &str,
    total_keys: usize,
    dict: &TigerDict,
    lm: &ZhLm,
    base_score: f64,
) -> CandidateView {
    let (kind, dict_rank, lm_s) = match crate::learning::single_cjk_char(surface) {
        Some(ch) if (1..=4).contains(&keys.len()) => {
            let (k, r) = dict
                .active_entries(keys, keys.len() == 1)
                .find(|(_, e)| e.ch == ch)
                .map_or_else(
                    || (match keys.len() { 1 => SpanKind::Single1, 2 => SpanKind::Primary2, 3 => SpanKind::Primary3, _ => SpanKind::Primary4 }, 1),
                    |(r, e)| (e.kind, r),
                );
            (k, r, lm.unigram_ln_prob(ch, dict))
        }
        _ => {
            let k = if surface.is_ascii() && surface.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
                SpanKind::EngAuto
            } else {
                SpanKind::CustomPhrase
            };
            (k, 1, base_score)
        }
    };
    CandidateView {
        text: surface.to_string(),
        score: base_score,
        confidence: 0.0,
        comment: Some("📌".into()),
        spans: vec![SpanDebug {
            raw_code: keys.to_string(), surface: surface.to_string(), kind, dict_rank,
            lm_score: lm_s, tier_delta: 0.0, rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0,
            annotation: Some("📌".into()), total_span_score: lm_s,
        }],
        consumed_keys: total_keys,
        diff_ranges: Vec::new(),
        amend_span_index: None,
        is_regime_fallback: false,
        genuine_score: None,
        is_synthetic_draft: false,
    }
}

fn apply_candidate_hides(
    full_dual_code: Option<&str>,
    total_keys: usize,
    scheme: InputScheme,
    config: &DecodeConfig,
    store: &UserStore,
    candidates: &mut Vec<CandidateView>,
) {
    let len_before_hide = candidates.len();
    candidates.retain(|c| {
        !is_candidate_view_hidden_for_store(store, scheme, full_dual_code, total_keys, config.pangu_spacing, c)
    });
    if candidates.len() < len_before_hide {
        let full_len = candidates.iter().take_while(|c| c.consumed_keys == total_keys).count();
        recompute_softmax_confidences(&mut candidates[..full_len]);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_candidate_pins_and_finalize(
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
    prev_top0_text: Option<&str>,
    candidates: &mut Vec<CandidateView>,
    preedit_segments: &mut Vec<PreeditSegment>,
) {
    if let Some(keys) = full_dual_code.filter(|_| allow_pins) {
        let pins = store.active_pins_for_code(scheme, keys);
        if !pins.is_empty() {
            let (mut full_cands, partial_cands): (Vec<_>, Vec<_>) =
                std::mem::take(candidates).into_iter().partition(|c| c.consumed_keys == total_keys);
            let base_score = full_cands.first().map_or(0.0, |c| c.score);
            let to_trad = config.enable_post_filters && config.traditional_output;
            let disp_of = |text: &str| {
                if to_trad { crate::filter::simplified_to_traditional(text) } else { text.to_string() }
            };

            let mut extracted: Vec<(u8, CandidateView)> = Vec::with_capacity(pins.len());
            let mut seen_disp: HashSet<String> = HashSet::with_capacity(pins.len() + full_cands.len());
            for (pin_slot, surface) in pins {
                let pin_disp = disp_of(&surface);
                if !seen_disp.insert(pin_disp.clone()) {
                    continue;
                }
                let mut matched: Option<CandidateView> = None;
                let mut i = 0;
                while i < full_cands.len() {
                    let is_exact = full_cands[i].text == surface;
                    let is_equiv = is_exact
                        || crate::filter::traditional_to_simplified_cow(&full_cands[i].text).as_ref() == surface.as_str()
                        || (to_trad && disp_of(&full_cands[i].text) == pin_disp);
                    if is_equiv {
                        let rem = full_cands.remove(i);
                        if matched.is_none() || (is_exact && matched.as_ref().is_some_and(|m| m.text != surface)) {
                            matched = Some(rem);
                        }
                    } else {
                        i += 1;
                    }
                }
                let mut cand = match matched {
                    Some(mut c) => {
                        c.is_synthetic_draft = false;
                        if c.comment.is_none() { c.comment = Some("📌".into()); }
                        c
                    }
                    None => synthesize_pinned_candidate(keys, &surface, total_keys, dict, lm, base_score),
                };
                if cand.spans.is_empty() {
                    cand = synthesize_pinned_candidate(keys, &surface, total_keys, dict, lm, cand.score);
                }
                extracted.push((pin_slot, cand));
            }
            full_cands.retain(|c| seen_disp.insert(disp_of(&c.text)));

            let final_len = full_cands.len() + extracted.len();
            let mut placed: Vec<Option<CandidateView>> = vec![None; final_len];
            let mut is_pinned: Vec<bool> = vec![false; final_len];
            let mut displaced: Vec<(usize, CandidateView)> = Vec::new();
            for (pin_slot, cand) in extracted {
                let desired = (pin_slot.saturating_sub(1) as usize).min(final_len - 1);
                if placed[desired].is_none() {
                    placed[desired] = Some(cand);
                    is_pinned[desired] = true;
                } else {
                    displaced.push((desired, cand));
                }
            }
            for (desired, cand) in displaced {
                let target = ((desired + 1)..final_len)
                    .find(|&j| placed[j].is_none())
                    .or_else(|| (0..desired).rev().find(|&j| placed[j].is_none()))
                    .unwrap_or(desired);
                placed[target] = Some(cand);
                is_pinned[target] = true;
            }
            let mut rem_iter = full_cands.into_iter();
            for slot in &mut placed {
                if slot.is_none() {
                    *slot = rem_iter.next();
                }
            }
            let mut merged_full: Vec<CandidateView> = placed.into_iter().flatten().collect();
            for i in (0..merged_full.len()).rev() {
                if is_pinned[i] {
                    let above = i.checked_sub(1).and_then(|p| merged_full.get(p)).map(|c| c.score);
                    let below = merged_full.get(i + 1).map(|c| c.score);
                    merged_full[i].score = match (above, below) {
                        (None, Some(lo)) => merged_full[i].score.max(lo + 0.5),
                        (Some(hi), Some(lo)) => if hi > lo { 0.5 * (hi + lo) } else { lo },
                        (Some(hi), None) => merged_full[i].score.min(hi - 0.01),
                        (None, None) => merged_full[i].score,
                    };
                }
            }
            recompute_softmax_confidences(&mut merged_full);
            merged_full.extend(partial_cands);
            *candidates = merged_full;
        }
    }

    if candidates.first().map(|c| c.text.as_str()) != prev_top0_text {
        if let Some(top0) = candidates.first().filter(|c| !c.spans.is_empty()) {
            *preedit_segments = rebuild_preedit_segments_from_top1(
                &top0.spans, trailing_empty_verbatim, trailing_empty_pinyin,
            );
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
            genuine_score: None,
            is_synthetic_draft: false,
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
                    genuine_score: None,
                    is_synthetic_draft: false,
                }
            })
            .collect()
    };

    let candidates = crate::filter::apply_post_filters(raw_candidates, config);
    let top_surface = candidates.first().map(|c| c.text.clone()).unwrap_or_default();
    let display = format!("`{raw}");
    DecodeOutput {
        candidates,
        preedit_segments: vec![PreeditSegment {
            display, raw: raw.into(), surface: top_surface, style: "py_lookup".into(), badge: Some("拼".into()),
            suspect_level: 0, focus_kind: PreeditFocusKind::None, span_index: None,
        }],
        active_key_count: total_keys,
        trailing_cap_active: false,
        surviving_amend_constraints: 0,
        telemetry: DecodeStepTelemetry::default(),
    }
}

fn decode_symbol_trigger(trigger: &str, config: &DecodeConfig, companion: &CompanionAssets, store: &UserStore) -> DecodeOutput {
    let active_key_count = trigger.chars().count();
    let syms = companion.lookup_symbols(trigger, &store.list_custom_phrases(), 9);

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
            genuine_score: None,
            is_synthetic_draft: false,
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
                    genuine_score: None,
                    is_synthetic_draft: false,
                }
            })
            .collect()
    };

    let candidates = crate::filter::apply_post_filters(candidates, config);
    let top_surface = candidates.first().map(|c| c.text.clone()).unwrap_or_default();
    let preedit_segments = vec![PreeditSegment {
        display: trigger.into(), raw: trigger.into(), surface: top_surface, style: "quick_sym".into(),
        badge: Some("符".into()), suspect_level: 0, focus_kind: PreeditFocusKind::None, span_index: None,
    }];
    DecodeOutput {
        candidates,
        preedit_segments,
        active_key_count,
        trailing_cap_active: false,
        surviving_amend_constraints: 0,
        telemetry: DecodeStepTelemetry::default(),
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
    let has_personal_entities = env.config.enable_user_learning && env.store.has_any_personal_entities();
    let max_other_len = 4usize
        .max(if env.has_custom_phrases { 8 } else { 0 })
        .max(env.pack_overlay.max_phrase_code_len)
        .max(if has_personal_entities { 24 } else { 0 });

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
        let mut projected_entities: Vec<(String, String, usize, f64, u32)> = Vec::new();
        if !env.two_code_pass
            && has_personal_entities
            && start + 4 <= max_end
            && key_bytes[start].is_ascii_lowercase()
            && key_bytes[start + 1].is_ascii_lowercase()
        {
            // Query confirmed personal entities once per `start` using strictly `&keys[start..start+2]`
            // (never peeking past `start+2` so `PrefixReuse` stays 100% bit-exact).
            let first2 = &keys[start..start + 2];
            let prefix_key = scheme_code_key(env.scheme, first2);
            projected_entities = env
                .store
                .lookup_personal_entities_by_first2_prefix_with_half_life_ticks(
                    &prefix_key,
                    env.config.habit_half_life_ticks,
                )
                .into_iter()
                .filter_map(|(rc, surf, w, conf)| {
                    let plen = surf.chars().count();
                    (2..=6).contains(&plen).then_some((rc, surf, plen, w, conf))
                })
                .collect();
            if env.scheme == InputScheme::Tiger {
                let mut first_chars: Vec<char> = Vec::new();
                for (_, entry) in env.dict.active_entries(first2, false) {
                    if !first_chars.contains(&entry.ch) {
                        first_chars.push(entry.ch);
                    }
                }
                if !first_chars.is_empty() {
                    let mut extended = false;
                    for (rc, surf, w, conf) in env
                        .store
                        .lookup_personal_entities_by_first_chars_with_half_life_ticks(
                            InputScheme::Tiger,
                            &first_chars,
                            env.config.habit_half_life_ticks,
                        )
                    {
                        let plen = surf.chars().count();
                        if !(2..=6).contains(&plen) {
                            continue;
                        }
                        if !projected_entities
                            .iter()
                            .any(|(erc, esurf, _, _, _)| erc == &rc && esurf == &surf)
                        {
                            projected_entities.push((rc, surf, plen, w, conf));
                            extended = true;
                        }
                    }
                    if extended {
                        projected_entities.sort_by(|a, b| {
                            b.3.total_cmp(&a.3)
                                .then_with(|| b.4.cmp(&a.4))
                                .then_with(|| a.0.cmp(&b.0))
                                .then_with(|| a.1.cmp(&b.1))
                        });
                    }
                }
            }
        }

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

                    let splittable_p4 = env.is_mohu_zrm()
                        && slen == 4
                        && total_keys >= 6
                        && mohu_is_splittable_4code(env.dict, slice);
                    env.dict.active_entries_into(slice, allow_single1, dict_entries_buf);
                    let bucket_len = dict_entries_buf.len();
                    let limit = bucket_len.min(scan_limit);
                    let mut rescued_extra: Vec<(CandidateEdge, u64)> = Vec::new();
                    let scan_end = if rescued_chars.is_empty() { limit } else { bucket_len };
                    for (idx, entry) in dict_entries_buf[..scan_end].iter().enumerate() {
                        let beyond_limit = idx >= limit;
                        let is_rescued = !rescued_chars.is_empty() && rescued_chars.contains(&entry.ch);
                        let is_gate1_only = !beyond_limit && entry.cruise_only_prefix && (!env.two_code_pass || env.is_mohu_zrm());
                        if (beyond_limit || is_gate1_only) && !is_rescued {
                            continue;
                        }
                        let surface = MiniStr::from_char(entry.ch);
                        if has_overrides
                            && (beyond_limit || bucket_len > 1)
                            && is_edge_hidden_pre_dp(env, slice, surface.as_str(), g_start, g_end, total_keys)
                        {
                            continue;
                        }
                        let dict_rank = idx + 1;
                        let reading_prior = if env.is_mohu_zrm() { env.dict.reading_prior_ln(entry.ch, entry.weight) } else { 0.0 };
                        let (tier_delta, rank_penalty) = compute_zh_char_channel(
                            entry.ch, entry.kind, entry.is_explicit_short, entry.cruise_only_prefix,
                            dict_rank, slen, total_keys, has_fivegram, env.two_code_pass, env.scheme, reading_prior, splittable_p4, env.lm, env.config,
                        );
                        let user_total = if env.has_user_signals {
                            let cf_habit = env.habit_delta(None, slice, &surface);
                            let extra_bonus = env.extras.span_bonus(&surface);
                            if !beyond_limit && !is_gate1_only && (cf_habit.abs() > 1e-9 || extra_bonus.abs() > 1e-9) {
                                any_tiger_habit = true;
                            }
                            clamp_jx_user(env.scheme, entry.ch, slice, cf_habit + extra_bonus)
                        } else {
                            0.0
                        };
                        let edge = CandidateEdge::new(
                            g_start, g_end, slice, surface, entry.kind, dict_rank,
                            tier_delta + rank_penalty + char_rew + user_total, None,
                            EdgePayload::Zh {
                                ch: entry.ch, is_explicit_short: entry.is_explicit_short,
                                tier_delta, rank_penalty, is_amended: false, is_rescued,
                            },
                        );
                        if beyond_limit || is_gate1_only {
                            rescued_extra.push((edge, entry.weight));
                        } else {
                            if track_mohu_meta {
                                mohu_sort_meta.push((entry.weight, entry.cruise_only_prefix, user_total > 1e-9));
                            }
                            dst.push(edge);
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
                        let sub_len = (oc.code_end - oc.code_start) as usize;
                        let splittable_p4 = env.is_mohu_zrm()
                            && sub_len == 4
                            && total_keys >= 6
                            && mohu_is_splittable_4code(env.dict, sub_code);
                        let (td, rp) = compute_zh_char_channel(
                            oc.ch, oc.kind, oc.is_explicit_short, oc.cruise_only, oc.dict_rank as usize,
                            sub_len, total_keys, has_fivegram, env.two_code_pass, env.scheme, reading_prior, splittable_p4, env.lm, env.config,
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

            if has_personal_entities && (4..=24).contains(&slen) {
                // B9: inject ONLY confirmed `personal_entities` into DP (`edges_by_start`).
                // Unconfirmed 1-hit drafts NEVER enter DP or Stage-2 inputs; they are surfaced
                // presentation-only strictly below `#1` after Stage-2 via `collect_standalone_draft_hyps`
                // and `inject_embedded_draft_runner_up`.
                let ent_key = scheme_code_key(env.scheme, slice);
                let exact_hits = env
                    .store
                    .lookup_personal_entities_with_half_life_ticks(&ent_key, env.config.habit_half_life_ticks);
                let mut emitted_surfaces: Vec<String> = Vec::new();
                let mut emit_entity_edge = |surface: &str, weight: f64, confirmations: u32, require_dict_chars: bool| {
                    let mut chars_buf = ['\0'; 6];
                    let mut plen = 0usize;
                    for ch in surface.chars() {
                        if plen >= 6 {
                            return;
                        }
                        chars_buf[plen] = ch;
                        plen += 1;
                    }
                    if plen < 2 || slen < 2 * plen || slen > 4 * plen {
                        return;
                    }
                    if emitted_surfaces.iter().any(|s| s == surface) {
                        return;
                    }
                    if is_edge_hidden_pre_dp(env, slice, surface, g_start, g_end, total_keys) {
                        return;
                    }
                    let chars = &chars_buf[..plen];
                    if require_dict_chars && !chars.iter().all(|&c| env.dict.contains_char(c)) {
                        return;
                    }
                    // P1-4a Gate 1: confirmed (`!is_draft`) personal entities may align through
                    // `cruise_only_prefix` (preserving `Tiger jx:您` rejection).
                    let Some(steps) = align_personal_entity_steps(
                        slice, chars, env.dict, total_keys, env.two_code_pass, has_fivegram, env.lm, env.config, true,
                    ) else {
                        return;
                    };
                    if has_unlocked_nin_step(env.scheme, slice, &steps[..plen]) {
                        return;
                    }
                    let is_known_phrase = env.lm.is_partitionable_known_phrase(chars, Some(env.pack_overlay));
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
                    let owned_surface = surface.to_string();
                    emitted_surfaces.push(owned_surface.clone());
                    dst.push(CandidateEdge::new(
                        g_start, g_end, slice, owned_surface, steps[0].kind, steps[0].dict_rank as usize,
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
                };
                for (surface, weight, confirmations) in exact_hits {
                    emit_entity_edge(surface.as_str(), weight, confirmations, false);
                }
                if !env.two_code_pass && !projected_entities.is_empty() {
                    for (ent_raw_code, surface, plen, weight, confirmations) in &projected_entities {
                        if slen < 2 * *plen || slen > 4 * *plen || ent_raw_code == &ent_key {
                            continue;
                        }
                        emit_entity_edge(surface.as_str(), *weight, *confirmations, true);
                    }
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
pub(crate) fn push_ring<T: Copy, const N: usize>(buf: &[T; N], len: u8, val: T) -> ([T; N], u8) {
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
pub(crate) fn init_fivegram_hist_from_seed(
    seed_tokens: [ContextToken; 2],
    seed_tail: &[char; 5],
    seed_tail_len: u8,
) -> ([u32; 4], u8) {
    let mut fg = [0u32; 4];
    if seed_tail_len == 0 {
        fg[0] = BOS_CP;
        return (fg, 1);
    }
    let st = seed_tail_len as usize;
    let take = st.min(4);
    let start = st - take;
    let off = usize::from(take < 4 && seed_tokens[0] == ContextToken::Bos);
    if off == 1 {
        fg[0] = BOS_CP;
    }
    for i in 0..take {
        fg[off + i] = seed_tail[start + i] as u32;
    }
    (fg, (take + off) as u8)
}

#[inline]
fn build_root_node(committed_history: &str) -> (ArenaNode, Option<char>) {
    let (seed_tokens, seed_tail, seed_tail_len) = seed_context_from_history(committed_history);
    let history_last_cjk = trailing_clause_cjk(committed_history);
    let (init_fg, init_fg_len) = init_fivegram_hist_from_seed(seed_tokens, &seed_tail, seed_tail_len);
    (
        ArenaNode {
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
        },
        history_last_cjk,
    )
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

pub(crate) fn populate_context_cache_bigrams(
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

pub(crate) fn eval_cache_bonus_for_chars(
    chars: impl IntoIterator<Item = Option<char>>,
    ctx_bigrams: &HashSet<(char, char), BuildHasherDefault<BeamHasher>>,
) -> f64 {
    if ctx_bigrams.is_empty() {
        return 0.0;
    }
    let (mut prev_cjk, mut first_hit, mut hits) = (None, None, 0usize);
    for opt_ch in chars {
        if let Some(ch) = opt_ch.filter(|&c| is_cjk_char(c)) {
            if let Some(p) = prev_cjk {
                let pair = (p, ch);
                if ctx_bigrams.contains(&pair) {
                    match first_hit {
                        None => { first_hit = Some(pair); hits = 1; }
                        Some(prev) if prev != pair => { hits = 2; break; }
                        _ => {}
                    }
                }
            }
            prev_cjk = Some(ch);
        } else {
            prev_cjk = None;
        }
    }
    if hits > 0 { (1.05 * hits as f64).min(2.00) } else { 0.0 }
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
    splittable_p4: bool,
    lm: &ZhLm,
    config: &DecodeConfig,
) -> (f64, f64) {
    if scheme == InputScheme::MohuZrm {
        let (tier_delta, rp_scale) = match kind {
            SpanKind::Primary2 => (if cruise_only_prefix { -0.55 } else { 0.0 }, 1.0),
            SpanKind::Primary3 => (mohu_p34_base_tier_bonus(kind, has_fivegram, false), 0.5),
            SpanKind::Primary4 => (mohu_p34_base_tier_bonus(kind, has_fivegram, splittable_p4), 0.25),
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
    if !(2..=6).contains(&plen) || slice.len() < plen * 2 || slice.len() > plen * 4 || slice.len() > u8::MAX as usize {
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
        let sub_len = (ce - cs) as usize;
        let splittable_p4 = dict.scheme() == InputScheme::MohuZrm
            && sub_len == 4
            && total_keys >= 6
            && mohu_is_splittable_4code(dict, sub_code);
        let (td, rp) = compute_zh_char_channel(
            chars[i], kind, is_explicit_short, cruise_only, rank as usize,
            sub_len, total_keys, has_fivegram, two_code_pass, dict.scheme(), reading_prior, splittable_p4, lm, config,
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
    let (root_node, history_last_cjk) = build_root_node(committed_history);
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
        arena.push(root_node);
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
            let mut confirmed2_entity_spans: Vec<(usize, usize, bool)> = Vec::new();
            if env.config.enable_user_learning {
                let mut sp_cursor = 0usize;
                for n in chain_buf.iter() {
                    let edge = edge_for_node(n, edges_by_start, tail_edges_by_start);
                    match &edge.payload {
                        EdgePayload::ZhCompound2 { .. } => sp_cursor += 2,
                        EdgePayload::ZhPhrase {
                            steps, len, is_personal_entity, is_draft, is_known_phrase, confirmations, ..
                        } => {
                            let plen = *len as usize;
                            if *is_personal_entity
                                && !*is_draft
                                && *confirmations >= 2
                                && plen >= 2
                                && !has_unlocked_nin_step(env.scheme, &edge.raw_code, &steps[..plen])
                            {
                                let is_oov_cjk = !*is_known_phrase && steps[..plen].iter().all(|st| is_cjk_char(st.ch));
                                confirmed2_entity_spans.push((sp_cursor, sp_cursor + plen, is_oov_cjk));
                            }
                            sp_cursor += plen;
                        }
                        _ => sp_cursor += 1,
                    }
                }
            }
            unique_hyps.push(BeamHyp {
                score: sf.adj_score,
                pure_lm1_score,
                user_score: sf.user_score,
                rendered,
                spans,
                span_meta,
                is_full_confirmed_personal_entity,
                is_regime_fallback: false,
                genuine_score: None,
                confirmed2_entity_spans,
            });
            if unique_hyps.len() >= materialize_cap {
                break;
            }
        }
    }

    let dp_snapshot = capture_prefix_snapshot.then_some((arena, dp_ranges));
    (unique_hyps, dp_snapshot)
}

fn inject_embedded_draft_runner_up(
    env: &DecodeEnv<'_>,
    used_two_code_pass: bool,
    full_dual_code: Option<&str>,
    total_keys: usize,
    candidates: &mut Vec<CandidateView>,
) {
    if !env.config.enable_user_learning
        || !env.store.has_any_draft_phrases()
        || !env.extras.amend_constraints.is_empty()
        || env.extras.fast_preedit
        || candidates.is_empty()
    {
        return;
    }
    let top1 = &candidates[0];
    let n_spans = top1.spans.len();
    if n_spans < 4 || top1.consumed_keys != total_keys {
        return;
    }

    let has_fg = env.has_fg();
    let allow_tiger_cruise = env.scheme != InputScheme::MohuZrm;
    let mut span_key_starts: Vec<usize> = Vec::with_capacity(n_spans + 1);
    let mut acc_keys = 0usize;
    for sp in &top1.spans {
        span_key_starts.push(acc_keys);
        acc_keys += sp.raw_code.len();
    }
    span_key_starts.push(acc_keys);

    let mut canon_2code = String::with_capacity(12);
    let mut orig_sub_surface = String::with_capacity(18);
    let mut orig_sub_raw = String::with_capacity(24);
    let mut best: Option<(u32, String, Vec<SpanDebug>)> = None;

    for wlen in (3..=6).rev() {
        if wlen >= n_spans {
            continue;
        }
        for w_start in 0..=(n_spans - wlen) {
            let w_end = w_start + wlen;
            if crate::learning::fill_canonical_2code(
                &top1.spans[w_start..w_end],
                env.scheme,
                &mut canon_2code,
                &mut orig_sub_surface,
            )
            .is_none()
            {
                continue;
            }
            let ent_key = scheme_code_key(env.scheme, &canon_2code);
            let drafts = env.store.lookup_draft_phrases(&ent_key);
            if drafts.is_empty() {
                continue;
            }
            orig_sub_raw.clear();
            for sp in &top1.spans[w_start..w_end] {
                for b in sp.raw_code.bytes() {
                    orig_sub_raw.push(b.to_ascii_lowercase() as char);
                }
            }
            let g_start = span_key_starts[w_start];
            let g_end = span_key_starts[w_end];
            for draft in drafts {
                if draft.surface == orig_sub_surface {
                    continue;
                }
                let draft_chars: Vec<char> = draft.surface.chars().collect();
                let dlen = draft_chars.len();
                if !(3..=6).contains(&dlen) || dlen >= n_spans {
                    continue;
                }
                if !draft_chars.iter().all(|&c| env.dict.contains_char(c)) {
                    continue;
                }
                if env.lm.is_partitionable_known_phrase(&draft_chars, Some(env.pack_overlay)) {
                    continue;
                }
                if crate::learning::is_symmetry_only_diff(&orig_sub_surface, &draft.surface) {
                    continue;
                }
                if is_edge_hidden_pre_dp(env, &orig_sub_raw, &draft.surface, g_start, g_end, total_keys)
                    || (orig_sub_raw != canon_2code
                        && is_edge_hidden_pre_dp(env, &canon_2code, &draft.surface, g_start, g_end, total_keys))
                {
                    continue;
                }
                let Some(steps) = align_personal_entity_steps(
                    &orig_sub_raw,
                    &draft_chars,
                    env.dict,
                    total_keys,
                    used_two_code_pass,
                    has_fg,
                    env.lm,
                    env.config,
                    allow_tiger_cruise,
                ) else {
                    continue;
                };
                if has_unlocked_nin_step(env.scheme, &orig_sub_raw, &steps[..dlen]) {
                    continue;
                }
                let mut spliced_spans = Vec::with_capacity(n_spans - wlen + dlen);
                spliced_spans.extend_from_slice(&top1.spans[..w_start]);
                for st in &steps[..dlen] {
                    let sub_code = &orig_sub_raw[st.code_start as usize..st.code_end as usize];
                    spliced_spans.push(SpanDebug {
                        raw_code: sub_code.to_string(),
                        surface: st.ch.to_string(),
                        kind: st.kind,
                        dict_rank: st.dict_rank as usize,
                        lm_score: 0.0,
                        tier_delta: st.tier_delta,
                        rank_penalty: st.rank_penalty,
                        cs_delta: 0.0,
                        user_delta: 0.0,
                        annotation: None,
                        total_span_score: 0.0,
                    });
                }
                spliced_spans.extend_from_slice(&top1.spans[w_end..]);
                let spliced_text = render_spans_text(&spliced_spans, env.config.pangu_spacing);
                if spliced_text == top1.text {
                    continue;
                }
                if env.store.has_candidate_overrides()
                    && is_spans_hidden_canon(
                        env.store,
                        env.scheme,
                        full_dual_code,
                        &spliced_text,
                        &spliced_spans,
                        env.config.pangu_spacing,
                    )
                {
                    continue;
                }
                if best.as_ref().is_none_or(|(best_hits, _, _)| draft.confirmations > *best_hits) {
                    best = Some((draft.confirmations, spliced_text, spliced_spans));
                }
            }
        }
        if best.is_some() {
            break;
        }
    }

    let Some((_, spliced_text, spliced_spans)) = best else {
        return;
    };
    if candidates.get(1).is_some_and(|c| c.text == spliced_text) {
        return;
    }

    let top1_score = candidates[0].score;
    let top1_conf = candidates[0].confidence;
    let top1_consumed = candidates[0].consumed_keys;
    let existing_cand = candidates
        .iter()
        .enumerate()
        .skip(2)
        .find_map(|(idx, c)| (c.consumed_keys == top1_consumed && c.text == spliced_text).then_some(idx))
        .map(|idx| candidates.remove(idx));

    let eps = (top1_score.abs() * 1e-9).max(1e-6);
    let next_score = candidates.get(1).map(|c| c.score);
    let runner_up_score = match next_score {
        None => top1_score - 0.01,
        Some(s1) if s1 < top1_score => {
            let mid = ((top1_score + s1) * 0.5).min(top1_score - 0.01);
            if mid >= s1 {
                mid
            } else {
                let tight = (top1_score + s1) * 0.5;
                if tight < top1_score && tight >= s1 {
                    tight
                } else {
                    top1_score - eps
                }
            }
        }
        Some(_) => top1_score - eps,
    };
    for tail in candidates.iter_mut().skip(1) {
        if tail.score > runner_up_score {
            tail.genuine_score.get_or_insert(tail.score);
            tail.score = runner_up_score;
        }
    }

    let inserted = match existing_cand {
        Some(mut existing) => {
            existing.genuine_score.get_or_insert(existing.score);
            existing.score = runner_up_score;
            existing
        }
        None => CandidateView {
            text: spliced_text,
            score: runner_up_score,
            confidence: ((runner_up_score - top1_score).exp() * top1_conf).clamp(0.0, 1.0),
            comment: None,
            spans: spliced_spans,
            consumed_keys: top1_consumed,
            diff_ranges: Vec::new(),
            amend_span_index: None,
            is_regime_fallback: false,
            genuine_score: None,
            is_synthetic_draft: true,
        },
    };
    candidates.insert(1, inserted);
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
    let mut start_edges: Vec<CandidateEdge> = Vec::with_capacity(drafts.len());
    for entry in drafts {
        if is_edge_hidden_pre_dp(&draft_env, keys, &entry.surface, 0, total_keys, total_keys) {
            continue;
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
        let is_known_phrase = draft_env.lm.is_partitionable_known_phrase(&chars, Some(draft_env.pack_overlay));
        start_edges.push(CandidateEdge::new(
            0, total_keys, keys, entry.surface, steps[0].kind, steps[0].dict_rank as usize, 0.0, None,
            EdgePayload::ZhPhrase {
                steps: Box::new(steps), len: plen as u8, entity_user_boost: 0.0, standalone_topup: 0.0,
                is_personal_entity: true, is_draft: true, is_known_phrase, confirmations: 0,
            },
        ));
    }
    if start_edges.is_empty() {
        return Vec::new();
    }
    let draft_edges = [start_edges];
    let empty_tails: [Vec<CandidateEdge>; 1] = [Vec::new()];
    let (root, history_last_cjk) = build_root_node(committed_history);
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

    draft_edges[0]
        .iter()
        .enumerate()
        .map(|(edge_idx, edge)| {
            let node = extend_node(
                &draft_env, &arena[0], 0, 0, edge_idx as u16, false, edge,
                &arena, &draft_edges, &empty_tails,
                history_last_cjk, root_fg_ctx.as_ref(), root_zh_tail.as_ref(), prob_cache.as_deref_mut(),
            );
            let chain = [node];
            let eos_pure_lm = if has_fg && node.fg_hist_len() > 0 && (node.span_count >= 2 || !committed_history.is_empty()) {
                let h = &node.fg_hist[..node.fg_hist_len() as usize];
                0.65 * match prob_cache.as_deref_mut() {
                    Some(pc) => draft_env.lm.eos_ln_prob_5g_cached(h, pc),
                    None => draft_env.lm.eos_ln_prob_5g(h),
                }
            } else if !has_fg && node.span_count >= 2 {
                state_k0_last_zh_char(node.tokens_packed).map_or(0.0, |c| 0.45 * draft_env.lm.eos_ln_prob_3g(c, draft_env.dict))
            } else {
                0.0
            };
            let cache_bonus = match &edge.payload {
                EdgePayload::ZhPhrase { steps, len, .. } => eval_cache_bonus_for_chars(
                    steps[..(*len as usize)].iter().map(|st| Some(st.ch)), &ctx_bigrams,
                ),
                _ => 0.0,
            };
            let standalone_neg = draft_env
                .reject_tail_max_len
                .map_or(0.0, |tails| eval_terminal_standalone_multichar_reject(&draft_env, tails, &chain, &draft_edges, &empty_tails));
            let mut adj_score = node.score + eos_pure_lm;
            if let EdgePayload::ZhPhrase { steps, len, .. } = &edge.payload {
                let plen = *len as usize;
                let mut zh_run = Vec::with_capacity(if has_fg { 0 } else { plen });
                for k in 0..plen {
                    let ch = steps[k].ch;
                    if !has_fg {
                        zh_run.push(ch);
                    }
                    let l = (k > 0).then(|| steps[k - 1].ch);
                    let r = (k + 1 < plen).then(|| steps[k + 1].ch);
                    adj_score -= if has_fg {
                        draft_env.lm.char_isolation_penalty_5g(ch, l, r)
                    } else {
                        draft_env.lm.char_isolation_penalty_3g(l, ch, r, draft_env.dict)
                    };
                }
                if !has_fg && zh_run.len() >= 3 {
                    adj_score += 0.65 * draft_env.lm.nbest_partition_adjustment(&zh_run, Some(draft_env.pack_overlay));
                }
            }
            adj_score += cache_bonus + standalone_neg;
            let (spans, span_meta, pure_lm1_score) = materialize_spans(
                &draft_env, eos_pure_lm, &chain, &arena, &draft_edges, &empty_tails,
                history_last_cjk, prob_cache.as_deref_mut(), None,
            );
            BeamHyp {
                score: adj_score,
                pure_lm1_score,
                user_score: node.cum_user_score + cache_bonus + standalone_neg,
                rendered: edge.surface.as_str().to_string(),
                spans,
                span_meta,
                is_regime_fallback: true,
                genuine_score: Some(adj_score),
                ..BeamHyp::default()
            }
        })
        .collect()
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

#[inline]
fn extract_edge_cjk_steps<'a>(edge: &'a CandidateEdge, out: &mut [(char, &'a str); 6]) -> Option<usize> {
    match &edge.payload {
        EdgePayload::Zh { ch, .. } => {
            out[0] = (*ch, edge.raw_code.as_str());
            Some(1)
        }
        EdgePayload::ZhCompound2 { c1, c2, .. } => {
            out[0] = (*c1, &edge.raw_code[0..2]);
            out[1] = (*c2, &edge.raw_code[2..4]);
            Some(2)
        }
        EdgePayload::ZhPhrase { steps, len, .. } => {
            let plen = (*len as usize).min(6);
            for (i, st) in steps[..plen].iter().enumerate() {
                out[i] = (st.ch, &edge.raw_code[st.code_start as usize..st.code_end as usize]);
            }
            Some(plen)
        }
        _ => None,
    }
}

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
    let Some(max_len) = env.reject_tail_max_len.and_then(|t| t.get(&cur_ch)).map(|&m| (m as usize).clamp(2, 6)) else {
        return 0.0;
    };
    let (mut rev_chars, mut rev_codes, mut collected) = (['\0'; 6], [""; 6], 1usize);
    rev_chars[0] = cur_ch;
    rev_codes[0] = cur_code;
    for &(ch, code) in inline_prev.iter().rev() {
        if collected >= max_len { break; }
        rev_chars[collected] = ch;
        rev_codes[collected] = code;
        collected += 1;
    }
    let mut walk_idx = prev_node_idx;
    let mut step_buf = [('\0', ""); 6];
    while collected < max_len && walk_idx != NO_NODE {
        let node = &arena[walk_idx as usize];
        if node.edge_pos == NO_EDGE_POS { break; }
        let Some(k) = extract_edge_cjk_steps(edge_for_node(node, edges_by_start, tail_edges_by_start), &mut step_buf) else {
            break;
        };
        for &(ch, code) in step_buf[..k].iter().rev() {
            if collected >= max_len { break; }
            rev_chars[collected] = ch;
            rev_codes[collected] = code;
            collected += 1;
        }
        walk_idx = node.prev_node;
    }
    if collected < 2 {
        return 0.0;
    }
    let (mut fwd_chars, mut fwd_codes, mut best_pen) = (['\0'; 6], [""; 6], 0.0_f64);
    for len in 2..=collected {
        for i in 0..len {
            fwd_chars[i] = rev_chars[len - 1 - i];
            fwd_codes[i] = rev_codes[len - 1 - i];
        }
        if env.lm.is_partitionable_known_phrase(&fwd_chars[..len], Some(env.pack_overlay)) {
            continue;
        }
        let raw_pen = query_multichar_reject_penalty_buf(env, &fwd_chars[..len], &fwd_codes[..len]);
        if raw_pen < 0.0 {
            best_pen = best_pen.min((env.config.user_learning_scale * raw_pen).clamp(-1.8, 0.0));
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
    let (mut chars, mut codes, mut n) = (['\0'; 6], [""; 6], 0usize);
    let mut step_buf = [('\0', ""); 6];
    for node in chain {
        let Some(k) = extract_edge_cjk_steps(edge_for_node(node, edges_by_start, tail_edges_by_start), &mut step_buf) else {
            return 0.0;
        };
        if n + k > 6 { return 0.0; }
        for &(ch, code) in &step_buf[..k] {
            chars[n] = ch;
            codes[n] = code;
            n += 1;
        }
    }
    if n < 2 || tails.get(&chars[n - 1]).is_none_or(|&ml| (ml as usize) < n) {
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
        (full_pen - (env.config.user_learning_scale * raw_pen).clamp(-1.8, 0.0)).min(0.0)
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
    let mut ch_buf = [0u8; 4];
    let mut step_buf = [('\0', ""); 6];
    let mut cjk_u = |prev: Option<char>, code: &str, ch: char| -> f64 {
        let s = ch.encode_utf8(&mut ch_buf);
        clamp_jx_user(env.scheme, ch, code, (env.habit_delta(prev, code, s) + env.bigram_habit_delta(prev, ch)).min(1.0)).max(0.0)
    };
    for node in chain {
        let edge = edge_for_node(node, edges_by_start, tail_edges_by_start);
        let prev_cjk = resolve_prev_cjk(unpack_state_k0(arena[node.prev_node as usize].tokens_packed)[1], node.edge_pos as usize, history_last_cjk);
        if let Some(k) = extract_edge_cjk_steps(edge, &mut step_buf) {
            let mut skip_tail = false;
            if let EdgePayload::ZhPhrase { steps, len, entity_user_boost, is_personal_entity, is_draft, is_known_phrase, .. } = &edge.payload {
                if has_unlocked_nin_step(env.scheme, &edge.raw_code, &steps[..(*len as usize)]) {
                    continue;
                }
                if *is_personal_entity && (*is_draft || *is_known_phrase) && *entity_user_boost > 0.0 {
                    sum += *entity_user_boost;
                }
                skip_tail = *is_personal_entity;
            }
            let mut cur_prev = prev_cjk;
            for (idx, &(ch, code)) in step_buf[..k].iter().enumerate() {
                if !(skip_tail && idx > 0) {
                    sum += cjk_u(cur_prev, code, ch);
                }
                cur_prev = Some(ch);
            }
        } else if matches!(edge.payload, EdgePayload::En { .. } | EdgePayload::Phrase { .. }) {
            let mut u = env.habit_delta(prev_cjk, &edge.raw_code, &edge.surface);
            if matches!(edge.payload, EdgePayload::Phrase { .. }) && edge.surface.chars().count() == 1 {
                if let Some(c) = edge.surface.chars().next().filter(|&c| is_cjk_char(c)) {
                    u += env.bigram_habit_delta(prev_cjk, c);
                }
            }
            let u = u.min(1.0);
            if u > 0.0 { sum += u; }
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

#[inline]
fn eval_en_or_phrase_scores(
    env: &DecodeEnv<'_>,
    edge: &CandidateEdge,
    prev1: ContextToken,
    prev_cjk: Option<char>,
    lm_base: f64,
    cs_base_opt: Option<f64>,
    char_reward_equiv: f64,
) -> (f64, f64, f64) {
    let cs_delta = match cs_base_opt {
        Some(cs_base) => cs_base + env.lm.cross_left_bonus(prev1),
        None => match edge.surface.chars().next() {
            Some(c) if is_cjk_char(c) => env.lm.cross_right_bonus(prev1, c),
            Some(c) if c.is_ascii_alphanumeric() => env.lm.cross_left_bonus(prev1),
            _ => 0.0,
        },
    };
    let user_delta = if env.has_user_signals {
        let mut u = env.habit_delta(prev_cjk, &edge.raw_code, &edge.surface);
        if cs_base_opt.is_none() && edge.surface.chars().count() == 1 {
            if let Some(c) = edge.surface.chars().next().filter(|&c| is_cjk_char(c)) {
                u += env.bigram_habit_delta(prev_cjk, c);
            }
        }
        u.min(1.0) + env.extras.span_bonus(&edge.surface)
    } else {
        0.0
    };
    (cs_delta, user_delta, lm_base + cs_delta + char_reward_equiv + user_delta)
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
            let (_, user_delta, total_span_score) =
                eval_en_or_phrase_scores(env, edge, prev1, prev_cjk, *lm_base, Some(*cs_base), *char_reward_equiv);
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
            let (_, user_delta, total_span_score) =
                eval_en_or_phrase_scores(env, edge, prev1, prev_cjk, *lm_base, None, *char_reward_equiv);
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
            EdgePayload::En { lm_base, char_reward_equiv, .. }
            | EdgePayload::Phrase { lm_base, char_reward_equiv } => {
                let cs_base_opt = match edge.payload {
                    EdgePayload::En { cs_base, .. } => Some(cs_base),
                    _ => None,
                };
                let (cs_delta, user_delta, total_span_score) =
                    eval_en_or_phrase_scores(env, edge, prev1, prev_cjk, *lm_base, cs_base_opt, *char_reward_equiv);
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
        if !py_or_custom && state_counts.get((k0, k1)).unwrap_or(0) >= state_cap {
            return false;
        }
        if !seen_hashes.upsert(node.path_hash, (), |_| {}) {
            return false;
        }
        if !py_or_custom {
            state_counts.upsert((k0, k1), 1, |c| *c = c.saturating_add(1));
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
                    lookahead_bonus = match lookahead_scores.get(c1 as u32) {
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
                            lookahead_scores.upsert(c1 as u32, clamped, |v| *v = clamped);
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
    let mut span_ranges: Vec<(usize, usize)> = hyp
        .confirmed2_entity_spans
        .iter()
        .filter_map(|&(lo, hi, is_oov)| is_oov.then_some((lo, hi)))
        .collect();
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

    let is_2code = is_neural_2code_regime(scheme, two_code_pass, committed_history.is_empty(), &unique_hyps[0]);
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
    let prune_tail_gap = !opts.ignore_gate && !opts.relax_guards;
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
            || flips_ni_to_nin(hyp, &top0_ni_spans)
        {
            continue;
        }
        if !opts.relax_guards
            && top0_unk_cjk.is_empty()
            && hyp.spans.iter().enumerate().zip(hyp.span_meta.iter()).any(|((sp_idx, sp), sm)| {
                !overlaps_any_constraint(sm.raw_start, sm.raw_end, amend_constraints)
                    && !hyp.confirmed2_entity_spans.iter().any(|&(lo, hi, _)| sp_idx >= lo && sp_idx < hi)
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

    if eligible_indices.len() < 2 || cancel_token.is_some_and(|c| c.is_cancelled()) {
        return false;
    }

    let cand_texts: Vec<String> = eligible_indices
        .iter()
        .map(|&idx| unique_hyps[idx].rendered.clone())
        .collect();
    let check_pins = store.has_any_pins_for_scheme(scheme);
    let any_confirmed_oov = eligible_indices
        .iter()
        .any(|&idx| unique_hyps[idx].confirmed2_entity_spans.iter().any(|&(_, _, is_oov)| is_oov));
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
    let Some(nn_scores) = nn.score_candidates_shared_prefix_for_regime_with_protected_cancellable(
        committed_history, &cand_texts, protected_ranges.as_deref(), true, lm.has_fivegram(), scratch, cancel_token,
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
        } else {
            count_cjk_chars_and_ascii_words(&cand_texts[pos]) as f64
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
    diff.is_some_and(|(ca, cb)| crate::learning::same_symmetry_group(ca, cb))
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
            is_neural_2code_regime(active_scheme, used_two_code_pass, committed_history.is_empty(), h)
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

        for (opts, stage) in [
            (NeuralRerankOptions { ignore_gate: true, relax_guards: false }, WaterfallStage::NeuralGateBlock),
            (NeuralRerankOptions { ignore_gate: true, relax_guards: true }, WaterfallStage::NeuralGuardBlock),
        ] {
            let mut cf = base_s1_pool.clone();
            let _ = maybe_rerank_with_neural_with_opts(committed_history, used_two_code_pass, active_scheme, lm, store, segments, &mut cf, &mut nn_scratch, opts, None, &[]);
            if top1_matches(&cf) {
                return WaterfallCaseDiag { stage, stage1_rank: Some(s1_rank), score_deficit };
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
    use crate::fivegram::{build_custom_tgrlm06, build_sample_tgrlm06, FivegramLm};
    use crate::neural::test_helpers::{build_deterministic_tgrnn03, build_deterministic_tgrnn03_for_chars, fusion_params};
    use crate::neural::{NeuralFusionParams, TinyTransformerLm};

    const TEST_YAML: &str = "...\n人\t2289348\tjr\n仅\t92355\tjr\n写\t109315\twf\n个\t1485568\tjg\n服\t127960\tvz\n务\t178334\ths\n调\t121390\tsmg\n用\t607554\tty\n";
    const TEST_EN: &str = "rust\trust\t-7.6\t1\ncode\tcode\t-6.6\t1\ngithub\tGitHub\t-7.0\t1\n";
    const TEST_LM: &str = "U\t人\t-4.7\nU\t仅\t-6.0\nU\t写\t-7.3\nU\t个\t-5.1\nU\t服\t-7.1\nU\t务\t-6.9\nU\t调\t-7.2\nU\t用\t-5.9\nB\t写个\t-2.2\nB\t服务\t-1.0\nB\t调用\t-1.1\nW\t服务\t2.0\nW\t调用\t2.0\n";

    struct TestFixture {
        dict: TigerDict,
        lexicon: EnglishLexicon,
        lm: ZhLm,
        companion: CompanionAssets,
        store: UserStore,
        config: DecodeConfig,
        comp2: Option<HashMap<[u8; 4], Box<[crate::lm::Compound2Entry]>>>,
    }

    impl TestFixture {
        fn new() -> Self { Self::parts(TEST_YAML, TEST_EN, TEST_LM) }

        fn parts(yaml: &str, en: &str, lm: &str) -> Self {
            Self {
                dict: TigerDict::from_yaml(yaml).unwrap(), lexicon: EnglishLexicon::from_tsv(en),
                lm: ZhLm::from_tsv(lm), companion: CompanionAssets::empty(),
                store: UserStore::open_in_memory().unwrap(), config: DecodeConfig::default(), comp2: None,
            }
        }

        fn mohu(yaml: &str, en: &str, lm_tsv: &str) -> Self {
            let dict = TigerDict::from_yaml_for_scheme(yaml, InputScheme::MohuZrm).unwrap();
            let lm = ZhLm::from_tsv(lm_tsv);
            let comp2 = lm.make_mohu_zrm_compound2_index(&dict);
            Self {
                dict, lexicon: EnglishLexicon::from_tsv(en), lm, companion: CompanionAssets::empty(),
                store: UserStore::open_in_memory().unwrap(),
                config: DecodeConfig { input_scheme: InputScheme::MohuZrm, enable_user_learning: false, enable_fast_phrases: false, ..DecodeConfig::default() },
                comp2: Some(comp2),
            }
        }

        fn set_nn_chars(&mut self, regimes: [NeuralFusionParams; 4], chars: &[char], biases: &[(char, f32)]) {
            let bytes = build_deterministic_tgrnn03_for_chars(regimes, chars, biases);
            self.lm.set_neural(TinyTransformerLm::from_bytes(bytes).unwrap());
        }

        fn decode(&self, segments: &[LatticeSegment], cache: Option<&mut IncrementalDecodeCache>) -> DecodeOutput {
            let extras = ExtraScoringContext { compound2_override: self.comp2.as_ref(), ..Default::default() };
            self.decode_ext(segments, "", PackOverlay::empty_ref(), 0, &extras, cache)
        }

        fn decode_keys(&self, keys: &str) -> DecodeOutput { self.decode(&[dual(keys)], None) }

        fn decode_hist(&self, keys: &str, hist: &str) -> DecodeOutput {
            let extras = ExtraScoringContext { compound2_override: self.comp2.as_ref(), ..Default::default() };
            self.decode_ext(&[dual(keys)], hist, PackOverlay::empty_ref(), 0, &extras, None)
        }

        #[allow(clippy::too_many_arguments)]
        fn decode_ext(
            &self, segments: &[LatticeSegment], history: &str, overlay: &PackOverlay,
            pack_rev: u64, extras: &ExtraScoringContext<'_>, cache: Option<&mut IncrementalDecodeCache>,
        ) -> DecodeOutput {
            decode_lattice_with_extras(
                segments, history, &self.config, &self.dict, &self.lexicon,
                &self.lm, &self.companion, &self.store, overlay, pack_rev, 0, extras, cache,
            )
        }

        fn env<'a>(&'a self, overlay: &'a PackOverlay, extras: &'a ExtraScoringContext<'a>, two_code_pass: bool) -> DecodeEnv<'a> {
            DecodeEnv {
                config: &self.config, dict: &self.dict, lexicon: &self.lexicon, lm: &self.lm,
                store: &self.store, pack_overlay: overlay, extras, reject_tail_max_len: None,
                scheme: self.dict.scheme(), has_custom_phrases: !self.store.list_custom_phrases().is_empty(),
                has_user_signals: self.config.enable_user_learning || extras.live_entities.is_some_and(|m| !m.is_empty()),
                two_code_pass,
            }
        }
    }

    fn dual(keys: &str) -> LatticeSegment { LatticeSegment::Dual { keys: keys.to_string() } }

    fn mk_span(raw: &str, surf: &str, kind: SpanKind, td: f64) -> SpanDebug {
        SpanDebug {
            raw_code: raw.into(), surface: surf.into(), kind, dict_rank: 1,
            lm_score: 0.0, tier_delta: td, rank_penalty: 0.0, cs_delta: 0.0, user_delta: 0.0,
            annotation: None, total_span_score: 0.0,
        }
    }

    fn assert_candidates_eq(a: &[CandidateView], b: &[CandidateView]) {
        assert_eq!(a.len(), b.len(), "candidate count mismatch");
        for (i, (ca, cb)) in a.iter().zip(b).enumerate() {
            assert_eq!((&ca.text, ca.consumed_keys, &ca.comment), (&cb.text, cb.consumed_keys, &cb.comment), "cand #{i}");
            assert!((ca.score - cb.score).abs() < 1e-9, "cand #{i} score {} vs {}", ca.score, cb.score);
        }
    }

    fn check_inc_parity(fx: &TestFixture, keys: &str, lens: impl IntoIterator<Item = usize>) {
        let mut cache = IncrementalDecodeCache::new();
        for len in lens {
            let segs = [dual(&keys[..len])];
            assert_candidates_eq(&fx.decode(&segs, Some(&mut cache)).candidates, &fx.decode(&segs, None).candidates);
        }
    }

    #[test]
    fn test_incremental_cache_append_backspace_small_beam_and_multi_segment() {
        let fx = TestFixture::new();
        let mut cache = IncrementalDecodeCache::new();
        let mut prev_len = 0usize;
        for keys in ["wf", "wfj", "wfjg", "wfjgvz", "wfjgvzhs"] {
            let segs = [dual(keys)];
            assert_candidates_eq(&fx.decode(&segs, Some(&mut cache)).candidates, &fx.decode(&segs, None).candidates);
            if prev_len >= 2 { assert_eq!(cache.last_prefix_reused_keys(), prev_len); }
            assert!(cache.has_cached_prefix() && cache.last_cached_key_len() == keys.len());
            prev_len = keys.len();
        }
        for keys in ["wfjgvzh", "wfjgvz", "wfjg", "wfj", "wf"] {
            let segs = [dual(keys)];
            assert_candidates_eq(&fx.decode(&segs, Some(&mut cache)).candidates, &fx.decode(&segs, None).candidates);
            assert_eq!((cache.last_prefix_reused_keys(), cache.last_cached_key_len()), (keys.len(), keys.len()));
        }

        // Small beam backspace parity.
        let mut sfx = TestFixture::new();
        sfx.config.beam_width = 12;
        let mut sc = IncrementalDecodeCache::new();
        sfx.decode(&[dual("wfjgvzhs")], Some(&mut sc));
        assert_candidates_eq(&sfx.decode(&[dual("wfjgvz")], Some(&mut sc)).candidates, &sfx.decode(&[dual("wfjgvz")], None).candidates);
        assert_eq!(sc.last_prefix_reused_keys(), 6);

        // Multi-segment Verbatim & Cap buffers.
        let mut mc = IncrementalDecodeCache::new();
        let vgo = || LatticeSegment::Verbatim { raw: "go".into(), is_open: false };
        let cgh = || LatticeSegment::Cap { raw: "GitHub".into(), explicit_close: true };
        for (segs, exp_reused, exp_cached) in [
            (vec![vgo(), dual("wf")], None, Some(4)),
            (vec![vgo(), dual("wfjg")], Some(4), None),
            (vec![vgo(), dual("wfj")], Some(5), None),
            (vec![cgh(), dual("wf")], None, None),
            (vec![cgh(), dual("wfjg")], Some(8), None),
        ] {
            assert_candidates_eq(&fx.decode(&segs, Some(&mut mc)).candidates, &fx.decode(&segs, None).candidates);
            if let Some(r) = exp_reused { assert_eq!(mc.last_prefix_reused_keys(), r); }
            if let Some(c) = exp_cached { assert_eq!(mc.last_cached_key_len(), c); }
        }
    }

    #[test]
    fn test_partial_prefix_cap_overshoot_and_page_size_decomposition() {
        let fx = TestFixture::new();
        let out = fx.decode_keys("wfjgvzhs");
        assert_eq!((out.candidates[0].text.as_str(), out.candidates[0].consumed_keys), ("写个服务", 8));
        let p0 = out.candidates.iter().position(|c| c.consumed_keys < 8).unwrap();
        assert!(out.candidates[..p0].iter().all(|c| c.consumed_keys == 8));
        let partials: Vec<(&str, usize)> = out.candidates[p0..].iter().map(|c| {
            assert_eq!(c.comment.as_deref(), Some("前段上屏"));
            (c.text.as_str(), c.consumed_keys)
        }).collect();
        assert_eq!(partials, vec![("写", 2), ("写个", 4), ("写个服", 6)]);
        assert!(fx.decode_keys("wf").candidates.iter().all(|c| c.consumed_keys == 2));
        assert!(fx.decode(&[dual("wfjg"), LatticeSegment::Verbatim { raw: "go".into(), is_open: true }], None).candidates.iter().all(|c| c.consumed_keys == 6));

        // Cap overshoot guard.
        let cap = fx.decode(&[LatticeSegment::Cap { raw: "GitHubwf".into(), explicit_close: false }], None);
        assert_eq!((cap.candidates[0].text.as_str(), cap.candidates[0].spans.len(), cap.candidates[0].spans[0].kind, cap.candidates[0].spans[0].surface.as_str()),
            ("GitHub 写", 2, SpanKind::EngCap, "GitHub"));
        assert_eq!(fx.decode_keys("githubwfjgvzhs").candidates[0].spans[0].kind, SpanKind::EngAuto);

        // Page-size expansion & score decomposition identity.
        let mut pfx = TestFixture::parts("...\n人\t2289348\tjr\n仅\t92355\tjr\n仁\t51200\tjr\n仇\t31000\tjr\n", TEST_EN, TEST_LM);
        let segs = [dual("jrjrjr")];
        let mut cache = IncrementalDecodeCache::new();
        let out8 = pfx.decode(&segs, Some(&mut cache));
        let full8: Vec<_> = out8.candidates.iter().filter(|c| c.consumed_keys == out8.active_key_count).collect();
        assert_eq!(full8.len(), 8);
        pfx.config.page_size = 16;
        let out16 = pfx.decode(&segs, Some(&mut cache));
        let full16: Vec<_> = out16.candidates.iter().filter(|c| c.consumed_keys == out16.active_key_count).collect();
        assert_eq!(full16.len(), 16);
        for (a, b) in full8.iter().zip(full16.iter().take(8)) { assert!(a.text == b.text && (a.score - b.score).abs() < 1e-12); }
        for c in &full16 {
            let chan: f64 = c.spans.iter().map(|sp| sp.total_span_score - sp.lm_score).sum();
            assert!((((c.score - chan) + chan) - c.score).abs() < 1e-12);
        }
    }

    #[test]
    fn test_neural_rerank_margin_gate_flip_and_guard_block() {
        let mut fx = TestFixture::new();
        let base = fx.decode_keys("jr");
        assert_eq!((base.candidates[0].text.as_str(), base.candidates[1].text.as_str()), ("人", "仅"));
        let (s1_max, s1_gap) = (base.candidates[0].score, base.candidates[0].score - base.candidates[1].score);
        assert!(s1_gap > 0.1);

        fx.set_nn_chars([fusion_params(1.0, 0.0, (s1_gap * 0.5) as f32); 4], &['人', '仅'], &[('人', -8.0), ('仅', 8.0)]);
        let gated = fx.decode_keys("jr");
        assert!(gated.candidates[0].text == "人" && (gated.candidates[0].score - s1_max).abs() < 1e-12);

        let mut cache = IncrementalDecodeCache::new();
        fx.lm.neural.as_mut().unwrap().override_params(Some(1.0), Some(0.0), Some((s1_gap + 5.0) as f32));
        let flipped = fx.decode(&[dual("jr")], Some(&mut cache));
        assert!(flipped.candidates[0].text == "仅" && flipped.candidates[1].text == "人" && (flipped.candidates[0].score - s1_max).abs() < 1e-9 && cache.neural_scratch.is_some());

        // `jx:你` strictly outranks `您` even under strong neural bias, preserving `jxy`/`jxyh`.
        let mut hfx = TestFixture::parts(
            "...\n谢\t500000\tsz\n你\t1150732\tjx\n你\t256\tjxyx\n您\t70259\tjxy\n您\t397\tjxyh\n", "",
            "U\t谢\t-5.0\nU\t你\t-4.5\nU\t您\t-4.6\nB\t谢谢\t-0.8\nB\t谢你\t-2.4\nB\t谢您\t-1.2\nW\t谢谢\t1.8\n",
        );
        let segs_g = [dual("szszjx")];
        let pre = hfx.decode(&segs_g, None);
        assert!(pre.candidates[0].text == "谢谢你" && pre.candidates.iter().any(|c| c.text == "谢谢您"));
        hfx.set_nn_chars([fusion_params(1.0, 0.0, 50.0); 4], &['谢', '你', '您'], &[('你', -8.0), ('您', 20.0)]);
        let guarded = hfx.decode(&segs_g, None);
        assert_eq!((guarded.candidates[0].text.as_str(), hfx.decode_keys("jx").candidates[0].text.as_str(), hfx.decode_keys("szszjxy").candidates[0].text.as_str(), hfx.decode_keys("jxyh").candidates[0].text.as_str()),
            ("谢谢你", "你", "谢谢您", "您"));
        let diag = diagnose_waterfall_segments(&segs_g, "", &guarded.telemetry, &["谢谢您".into()], &hfx.config, &hfx.dict, &hfx.lexicon, &hfx.lm, &hfx.companion, &hfx.store, PackOverlay::empty_ref(), None);
        assert_eq!(diag.stage, WaterfallStage::NeuralGuardBlock);
    }

    #[test]
    fn test_2code_cruise_rare4_and_orthogonal_convex_fusion() {
        let fx = TestFixture::new();
        let mut cache_2c = IncrementalDecodeCache::new();
        fx.decode(&[dual("wfjgvzsmty")], Some(&mut cache_2c));
        assert!(cache_2c.used_two_code_pass);

        let mut rfx = TestFixture::parts("...\n𠭶\t50\tabcd\n我\t2000000\tabcd\n", "", "U\t我\t-4.5\n");
        rfx.config.rare4_protection_bonus = 0.6;
        assert!((rfx.decode_keys("abcd").candidates.iter().find(|c| c.text == "𠭶").unwrap().spans[0].tier_delta - 1.15).abs() < 1e-9);
        for (ch, rank, is_2c, exp) in [('𠭶', 2, false, 1.15), ('𠭶', 2, true, 0.55), ('我', 1, true, 1.15)] {
            let (td, _) = compute_zh_char_channel(ch, SpanKind::Primary4, false, false, rank, 4, 4, false, is_2c, InputScheme::Tiger, 0.0, false, &rfx.lm, &rfx.config);
            assert!((td - exp).abs() < 1e-9);
        }

        // Orthogonal convex fusion vs additive + user-delta isolation + UNK guard.
        let mut ofx = TestFixture::parts("...\n甲\t2000000\taa\n丙\t1000000\taa\n乙\t2000000\tbb\n丁\t1000000\tbb\n", "", "U\t甲\t-6.0\nU\t丙\t-5.0\nU\t乙\t-6.0\nU\t丁\t-5.0\nB\t甲乙\t-2.0\nB\t丙丁\t-1.2\nW\t甲乙\t3.0\n");
        let base = ofx.decode_keys("aabb");
        let gap = base.candidates[0].score - base.candidates[1].score;
        assert!(base.candidates[0].text == "甲乙" && gap > 1.5 && gap < 2.6);
        ofx.set_nn_chars([fusion_params(1.0, 0.0, 20.0); 4], &['甲', '乙', '丙', '丁'], &[('丙', 1.25), ('丁', 1.25)]);
        ofx.lm.neural.as_mut().unwrap().override_fusion_params(Some(0.0), Some(0.0), Some(0.0));
        let add = ofx.decode_keys("aabb");
        assert!(add.telemetry.neural_escalated && add.candidates[0].text == "丙丁");
        ofx.lm.neural.as_mut().unwrap().override_fusion_params(Some(0.5), Some(0.0), Some(0.0));
        let orth = ofx.decode_keys("aabb");
        assert!(orth.telemetry.neural_escalated && orth.candidates[0].text == "甲乙");

        let mut ufx = TestFixture::new();
        let bjr = ufx.decode_keys("jr");
        let m_gap = bjr.candidates[0].score - bjr.candidates[1].score;
        let r_u = [fusion_params(1.0, 0.0, (m_gap + 0.8) as f32); 4];
        ufx.set_nn_chars(r_u, &['人', '仅'], &[('仅', 3.0)]);
        let ents = HashMap::from([("人".to_string(), 4.0)]);
        let out_u = ufx.decode_ext(&[dual("jr")], "", PackOverlay::empty_ref(), 0, &ExtraScoringContext { live_entities: Some(&ents), ..Default::default() }, None);
        assert!(out_u.telemetry.neural_escalated && out_u.candidates[0].text == "人");
        ufx.set_nn_chars(r_u, &['仅'], &[('仅', 20.0)]);
        assert_eq!(ufx.decode_keys("jr").candidates[0].text, "人");
    }

    #[test]
    fn test_backoff_aware_gate_bos_initial_and_isolated_2char_anti_flip() {
        let yaml = "...\n我\t2000000\taa\n们\t2000000\tbb\n的\t2000000\tcc\n甲\t2000000\tdd\n乙\t1000000\tdd\n";
        let nn_b = build_deterministic_tgrnn03_for_chars([fusion_params(1.0, 0.0, 1.0); 4], &['我', '们', '的', '甲', '乙'], &[('甲', -8.0), ('乙', 8.0)]);
        let run_5g = |inc_4g: bool| {
            let tri: &[crate::fivegram::TestNgramBlock<'_>] = if inc_4g { &[(&[4, 5], 0, &[])] } else { &[] };
            let quad: &[crate::fivegram::TestNgramBlock<'_>] = if inc_4g { &[(&[3, 4, 5], 0, &[(6, 49)])] } else { &[] };
            let fg = build_custom_tgrlm06(&[("<unk>", 10), ("<s>", 20), ("</s>", 20), ("我", 220), ("们", 210), ("的", 240), ("甲", 180), ("乙", 180)],
                [&[(&[5], 0, &[(6, 57), (7, 49)])], tri, quad, &[]]);
            let mut fx = TestFixture::parts(yaml, "", "");
            fx.lm.set_fivegram(FivegramLm::from_bytes(fg).unwrap());
            let mut nn = TinyTransformerLm::from_bytes(nn_b.clone()).unwrap();
            nn.override_fusion_params(Some(0.0), Some(0.0), Some(1.60));
            fx.lm.set_neural(nn);
            fx.decode_keys("aabbccdd")
        };
        let (bo, obs) = (run_5g(false), run_5g(true));
        let (g_bo, g_obs) = (bo.telemetry.stage1_top2_gap.unwrap(), obs.telemetry.stage1_top2_gap.unwrap());
        assert!(g_bo > 1.0 && g_bo < 2.6 && (g_obs - g_bo).abs() < 1e-9);
        assert!(bo.telemetry.neural_escalated && bo.candidates[0].text == "我们的乙");
        assert!(!obs.telemetry.neural_escalated && obs.candidates[0].text == "我们的甲");

        // BOS initial backoff gate + isolated 2-char anti-flip guard.
        let bos_fg = build_custom_tgrlm06(
            &[("<unk>", 10), ("<s>", 20), ("</s>", 20), ("甲", 190), ("乙", 180), ("丙", 200), ("丁", 200), ("东", 200), ("欧", 190), ("区", 188)],
            [&[(&[1], 0, &[(3, 56), (4, 48)]), (&[7], 0, &[(8, 55), (9, 52)])], &[], &[], &[]],
        );
        let mut bfx = TestFixture::parts("...\n甲\t2000000\taax\n乙\t1000000\taaz\n丙\t2000000\tbb\n丁\t2000000\tcc\n东\t2000000\try\n欧\t2000000\tnbz\n区\t1500000\tnbw\n", "", "W\t东欧\t0.76\nW\t东区\t0.75\n");
        bfx.lm.set_fivegram(FivegramLm::from_bytes(bos_fg).unwrap());
        bfx.set_nn_chars([fusion_params(1.0, 0.0, 1.0); 4], &['甲', '乙', '丙', '丁', '东', '欧', '区'], &[('甲', -8.0), ('乙', 8.0), ('欧', -8.0), ('区', 8.0)]);
        bfx.lm.neural.as_mut().unwrap().override_fusion_params(Some(0.0), Some(0.0), Some(0.0));
        let out_bos = bfx.decode_keys("aabbcc");
        assert!(out_bos.telemetry.neural_escalated && out_bos.candidates[0].text == "乙丙丁" && !out_bos.telemetry.candidate_orthogonal_scores.is_empty());
        assert_eq!((bfx.decode_keys("rynb").candidates[0].text.as_str(), bfx.decode_hist("rynb", "欢迎来到").candidates[0].text.as_str()), ("东欧", "东区"));
    }

    #[test]
    fn test_astar_lookahead_2code_funnel_and_incremental_cache_parity() {
        let mk_node = |ch: char, score: f64, hash: u64| ArenaNode {
            score, path_hash: hash, tokens_packed: pack_state_k0([ContextToken::Bos, ContextToken::Zh(ch)]),
            cum_user_score: 0.0, zh_tail: [ch, '\0', '\0', '\0', '\0'], fg_hist: [BOS_CP, ch as u32, 0, 0],
            prev_node: 0, edge_pos: 0, edge_idx: 0, span_count: 1, zh_tail_len: 1, fg_flags: pack_fg_flags(2, false, false),
        };
        let (mut sc, mut sh, mut ph, mut la) = (StateCountTable::default(), SeenHashTable::default(), Vec::new(), LookaheadTable::default());

        // Direct A* compound lookahead rescue.
        let lm_d = ZhLm::from_tsv("W\t虎码\t2.6\n");
        let e_ma = CandidateEdge::new(2, 4, "mn", "码", SpanKind::Primary2, 1, 0.0, None,
            EdgePayload::Zh { ch: '码', is_explicit_short: true, tier_delta: 0.0, rank_penalty: 0.0, is_amended: false, is_rescued: false });
        let nodes = vec![mk_node('其', -3.0, 1), mk_node('期', -3.2, 2), mk_node('虎', -3.8, 3)];
        let (mut d0, mut d1) = (Vec::new(), Vec::new());
        prune_nodes_into(&nodes, 2, false, &[], &lm_d, PackOverlay::empty_ref(), true, false, false, &mut sc, &mut sh, &mut ph, &mut la, &mut d0);
        assert!(d0.iter().all(|n| state_k0_last_zh_char(n.tokens_packed) != Some('虎')));
        prune_nodes_into(&nodes, 2, false, std::slice::from_ref(&e_ma), &lm_d, PackOverlay::empty_ref(), true, false, false, &mut sc, &mut sh, &mut ph, &mut la, &mut d1);
        assert!((d1.iter().find(|n| state_k0_last_zh_char(n.tokens_packed) == Some('虎')).unwrap().score - (-3.8)).abs() < 1e-12);

        // Funnel widths & state-cap tiers.
        for (pos, base, is_2c, exp) in [(1, 64, true, 128), (10, 64, true, 128), (10, 96, true, 192), (10, 128, true, 192),
            (11, 64, true, 96), (16, 64, true, 96), (11, 96, true, 144), (16, 96, true, 144), (17, 64, true, 64), (17, 96, true, 96), (4, 64, false, 64)] {
            assert_eq!(funnel_beam_at(pos, base, is_2c), exp);
        }
        let lm_empty = ZhLm::from_tsv("");
        for (has_fg, ef, exp_len) in [(false, false, 3), (false, true, 5), (true, false, 5), (true, true, 7)] {
            let same: Vec<_> = (0..10u64).map(|i| mk_node('甲', -(i as f64) * 0.1, 100 + i)).collect();
            let mut dst = Vec::new();
            prune_nodes_into(&same, 16, has_fg, &[], &lm_empty, PackOverlay::empty_ref(), true, false, ef, &mut sc, &mut sh, &mut ph, &mut la, &mut dst);
            assert_eq!(dst.len(), exp_len);
        }

        // End-to-end A* lookahead + incremental cache parity.
        let (mut y1, mut l1) = (String::from("...\n"), String::new());
        let p0 = char::from_u32(0x5100).unwrap();
        let c7 = char::from_u32(0x5207).unwrap();
        for i in 0..9u32 {
            let ch = char::from_u32(0x5100 + i).unwrap();
            y1.push_str(&format!("{ch}\t{}\tcc\n", 2_000_000 - i * 40_000));
            l1.push_str(&format!("U\t{ch}\t{:.2}\n", -4.50 - (i as f64) * 0.05));
        }
        for i in 0..8u32 {
            let ch = char::from_u32(0x5200 + i).unwrap();
            y1.push_str(&format!("{ch}\t{}\taa\n", 2_000_000 - i * 40_000));
            l1.push_str(&format!("U\t{ch}\t{:.2}\n", if i == 7 { -5.35 } else { -4.50 - (i as f64) * 0.04 }));
        }
        y1.push_str("丁\t1000000\tbbz\n写\t1000000\twfz\n个\t1000000\tjg\n");
        l1.push_str(&format!("U\t丁\t-4.5\nU\t写\t-4.5\nU\t个\t-4.5\nB\t{c7}丁\t-0.5\nW\t{c7}丁\t2.6\nB\t写个\t-1.2\nW\t写个\t2.0\n"));
        let mut fx1 = TestFixture::parts(&y1, "", &l1);
        fx1.config.beam_width = 2;
        assert_eq!(fx1.decode_keys("ccaabb").candidates[0].text, format!("{p0}{c7}丁"));
        check_inc_parity(&fx1, "ccaabbwfjg", (2..=10).chain((4..=9).rev()));

        // Funnel incremental parity across pos 2..18.
        let (mut y2, mut l2, mut scs) = (String::from("...\n"), String::new(), Vec::new());
        for (si, code) in ["aazz", "bbzz", "cczz", "ddzz", "eezz", "ffzz", "ggzz", "hhzz", "iizz"].iter().enumerate() {
            let cs: Vec<_> = (0..6u32).map(|i| char::from_u32(0x5300 + (si as u32) * 16 + i).unwrap()).collect();
            for (i, &ch) in cs.iter().enumerate() {
                y2.push_str(&format!("{ch}\t{}\t{code}\n", 2_000_000 - i * 50_000));
                l2.push_str(&format!("U\t{ch}\t{:.2}\n", -4.60 - (i as f64) * 0.08));
            }
            scs.push(cs);
        }
        l2.push_str(&format!("W\t{}{}{}\t2.10\nB\t{}{}\t-0.90\nB\t{}{}\t-0.90\nW\t{}{}\t2.00\n",
            scs[2][4], scs[3][3], scs[4][2], scs[2][4], scs[3][3], scs[3][3], scs[4][2], scs[5][5], scs[6][1]));
        let mut fx2 = TestFixture::parts(&y2, "", &l2);
        fx2.config.beam_width = 64;
        check_inc_parity(&fx2, "aabbccddeeffgghhii", (2..=18).chain((2..=17).rev()).chain([2, 4, 6, 8, 10, 12, 14, 16, 18, 12, 10, 6, 2]));
    }

    #[test]
    fn test_left_context_cache_lm_prior_and_neural_cancel_token() {
        let yaml = "...\n甲\t2000000\taazz\n量\t1500000\taazz\n乙\t2000000\tbbzz\n子\t1500000\tbbzz\n丙\t2000000\tcczz\n纠\t1500000\tcczz\n丁\t2000000\tddzz\n缠\t1500000\tddzz\n我\t2000000\teezz\n的\t2000000\tffzz\n";
        let lm_tsv = "U\t甲\t-5.0\nU\t量\t-5.2\nU\t乙\t-5.0\nU\t子\t-5.2\nU\t丙\t-5.0\nU\t纠\t-5.2\nU\t丁\t-5.0\nU\t缠\t-5.2\nU\t我\t-4.0\nU\t的\t-4.0\nB\t甲乙\t-1.4\nB\t乙丙\t-1.4\nB\t丙丁\t-1.4\nB\t量子\t-1.5\nB\t子纠\t-1.5\nB\t纠缠\t-1.5\nB\t我的\t-1.0\n";
        let mut fx = TestFixture::parts(yaml, "", lm_tsv);
        let no_hist = fx.decode_keys("aabbccdd");
        assert!(no_hist.candidates[0].text == "甲乙丙丁" && no_hist.candidates[1].text == "量子纠缠");
        let with_hist = fx.decode_hist("aabbccdd", "刚才讨论了量子纠缠现象。");
        assert!(with_hist.candidates[0].text == "量子纠缠" && ((with_hist.candidates[0].score - no_hist.candidates[1].score) - 2.00).abs() < 1e-6);

        // Function-char bigrams (`我的`) excluded from Cache-LM.
        let (fn0, fn1) = (fx.decode_keys("eeff"), fx.decode_hist("eeff", "我的你的他的这里是的。"));
        assert!(fn0.candidates[0].text == "我的" && (fn1.candidates[0].score - fn0.candidates[0].score).abs() < 1e-9);

        // Cache-LM stays isolated in user_score so neural escalation still works.
        fx.set_nn_chars([fusion_params(0.4, 0.0, 0.2); 4], &['甲', '乙', '丙', '丁', '量', '子', '纠', '缠'], &[('甲', 0.1), ('乙', 0.1), ('丙', 0.1), ('丁', 0.1)]);
        fx.lm.neural.as_mut().unwrap().override_fusion_params(Some(0.5), Some(0.0), Some(0.0));
        let out_nn = fx.decode_hist("aabbccdd", "刚才讨论了量子纠缠现象。");
        assert!(out_nn.telemetry.neural_escalated && out_nn.candidates[0].text == "量子纠缠");

        // NeuralCancelToken preemption preserves uncorrupted Stage-1 candidates.
        use std::sync::atomic::{AtomicU64, Ordering};
        let mut fx_nn = TestFixture::new();
        let s1 = fx_nn.decode_keys("jr");
        fx_nn.set_nn_chars([fusion_params(1.0, 0.0, 20.0); 4], &['人', '仅'], &[('仅', 8.0)]);
        let latest = AtomicU64::new(42);
        let mut cache = IncrementalDecodeCache::new();
        let c1 = fx_nn.decode_ext(&[dual("jr")], "", PackOverlay::empty_ref(), 0, &ExtraScoringContext { cancel_token: Some(NeuralCancelToken::new(&latest, 41)), ..Default::default() }, Some(&mut cache));
        assert!(!c1.telemetry.neural_escalated);
        assert_candidates_eq(&c1.candidates, &s1.candidates);
        let tok = NeuralCancelToken::new(&latest, 42);
        let ok = fx_nn.decode_ext(&[dual("jr")], "", PackOverlay::empty_ref(), 0, &ExtraScoringContext { cancel_token: Some(tok), ..Default::default() }, Some(&mut cache));
        assert!(ok.telemetry.neural_escalated && ok.candidates[0].text == "仅");
        latest.store(43, Ordering::Relaxed);
        let c2 = fx_nn.decode_ext(&[dual("jr")], "", PackOverlay::empty_ref(), 0, &ExtraScoringContext { cancel_token: Some(tok), ..Default::default() }, None);
        assert!(!c2.telemetry.neural_escalated);
        assert_candidates_eq(&c2.candidates, &s1.candidates);
    }

    #[test]
    fn test_zh_compound2_zero_distortion_rescue_cache_parity_and_std_untouched() {
        let mut yaml = String::from("...\n甲\t2000000\taazz\n乙\t2000000\tbbzz\n");
        let mut lm_tsv = String::from("U\t甲\t-4.50\nU\t乙\t-4.50\n");
        let (c0, d0) = (char::from_u32(0x5600).unwrap(), char::from_u32(0x5610).unwrap());
        for (code, base, cnt, step, ustep) in [("cczz", 0x5600u32, 4, 20_000, 0.02), ("ddzz", 0x5610, 4, 20_000, 0.02), ("eezz", 0x5620, 14, 30_000, 0.02), ("ggzz", 0x5640, 3, 30_000, 0.03)] {
            for i in 0..cnt {
                let ch = char::from_u32(base + i).unwrap();
                yaml.push_str(&format!("{ch}\t{}\t{code}\n", 2_000_000 - (i as usize) * step));
                lm_tsv.push_str(&format!("U\t{ch}\t{:.2}\n", -4.50 - (i as f64) * ustep));
            }
        }
        yaml.push_str("仿\t50000\teezz\n射\t1500000\tffzz\n低\t120000\tggzz\n秩\t1200000\thhzz\n微\t1500000\tiizz\n调\t1500000\tjjzz\n");
        lm_tsv.push_str("U\t仿\t-10.20\nU\t射\t-10.00\nB\t仿射\t-0.10\nW\t仿射\t2.50\nU\t低\t-7.80\nU\t秩\t-8.50\nB\t低秩\t-0.30\nW\t低秩\t2.10\nU\t微\t-5.00\nU\t调\t-5.00\nB\t微调\t-0.80\nW\t微调\t2.12\n");

        let mut fx_no = TestFixture::parts(&yaml, "", &lm_tsv);
        let mut fx_br = TestFixture::parts(&yaml, "", &lm_tsv);
        fx_br.lm.build_compound2_index(&fx_br.dict);
        assert_eq!(fx_br.dict.active_rank_of("ee", '仿', SpanKind::Primary2), 15);
        assert!(fx_br.lm.lookup_compound2(*b"eeff").iter().any(|e| e.c1 == '仿' && e.c2 == '射' && e.dict_rank1 == 15 && e.dict_rank2 == 1));

        let exp12 = format!("甲乙{c0}{d0}仿射");
        fx_no.config.beam_width = 4;
        assert!(fx_no.decode_keys("aabbccddeeff").candidates.iter().all(|c| c.text != exp12));
        fx_no.config.beam_width = 512;
        let oracle = fx_no.decode_keys("aabbccddeeff");
        assert_eq!(oracle.candidates[0].text, exp12);

        fx_br.config.beam_width = 4;
        let rescued = fx_br.decode_keys("aabbccddeeff");
        assert!(rescued.candidates[0].text == exp12 && (rescued.candidates[0].score - oracle.candidates[0].score).abs() < 1e-12 && rescued.candidates[0].spans.len() == 6);
        for (r, o) in rescued.candidates[0].spans.iter().zip(&oracle.candidates[0].spans) {
            assert_eq!((&r.raw_code, &r.surface, r.kind, r.dict_rank), (&o.raw_code, &o.surface, o.kind, o.dict_rank));
            assert!((r.lm_score - o.lm_score).abs() < 1e-12 && (r.tier_delta - o.tier_delta).abs() < 1e-12 && (r.rank_penalty - o.rank_penalty).abs() < 1e-12 && (r.total_span_score - o.total_span_score).abs() < 1e-12);
        }
        assert_eq!((rescued.candidates[0].spans[4].raw_code.as_str(), rescued.candidates[0].spans[4].surface.as_str(), rescued.candidates[0].spans[4].dict_rank), ("ee", "仿", 15));
        assert_eq!((rescued.candidates[0].spans[5].raw_code.as_str(), rescued.candidates[0].spans[5].surface.as_str(), rescued.candidates[0].spans[5].dict_rank), ("ff", "射", 1));

        check_inc_parity(&fx_br, "aabbccddeeffgghhiijj", (1..=20).chain((1..=19).rev()).chain([4, 8, 12, 16, 20, 14, 10, 6]));

        // Standard pass stays untouched and emits zero ZhCompound2 edges.
        fx_no.config.beam_width = 48;
        fx_br.config.beam_width = 48;
        assert_candidates_eq(&fx_no.decode_keys("aazzbbzzeezzffzz").candidates, &fx_br.decode_keys("aazzbbzzeezzffzz").candidates);
        let std_keys = "aazzbbzzeezzffzzgghhzzii";
        let (mut se, mut st) = (vec![Vec::new(); std_keys.len()], vec![Vec::new(); std_keys.len()]);
        populate_lattice_edges(&fx_br.env(PackOverlay::empty_ref(), &ExtraScoringContext::default(), false), &[dual(std_keys)], std_keys.len(), 0, false, DEFAULT_SLOT_CAPS, &mut Vec::new(), &mut Vec::new(), &mut se, &mut st);
        assert!(se.iter().flatten().all(|e| !matches!(e.payload, EdgePayload::ZhCompound2 { .. })));
    }

    #[test]
    fn test_store_rev_stage2_resort_pack_phrase_5g_cache_and_ident_resolution() {
        // 1. Store revision invalidation & paired correction parity.
        let mut fx = TestFixture::new();
        fx.config.enable_user_learning = true;
        let mut cache = IncrementalDecodeCache::new();
        for (i, keys) in ["wf", "wfj", "wfjg", "wfjgvz", "wfjgvzhs", "wfjgvz", "wfjg"].into_iter().enumerate() {
            let segs = [dual(keys)];
            assert_candidates_eq(&fx.decode(&segs, Some(&mut cache)).candidates, &fx.decode(&segs, None).candidates);
            if i >= 1 { assert!(cache.last_prefix_reused_keys() >= 2); }
        }
        let rev0 = fx.store.revision();
        let pre_rust = fx.decode(&[dual("wfrust")], Some(&mut cache)).candidates.iter().find(|c| c.text == "写 rust").unwrap().score;
        fx.store.record_paired_correction("rust", "rust", "竹诉");
        assert!(fx.store.revision() > rev0);
        let post = fx.decode(&[dual("wfrust")], Some(&mut cache));
        assert_candidates_eq(&post.candidates, &fx.decode_keys("wfrust").candidates);
        assert_eq!(cache.last_prefix_reused_keys(), 0);
        if let Some(p) = post.candidates.iter().find(|c| c.text == "写 rust") { assert!(p.score < pre_rust - 0.5); }
        assert_candidates_eq(&fx.decode(&[dual("wfrustjg")], Some(&mut cache)).candidates, &fx.decode_keys("wfrustjg").candidates);
        assert_eq!(cache.last_prefix_reused_keys(), 6);

        // 2. Stage-2 resort monotonicity & user-promoted pool escalation.
        let mut fx_r = TestFixture::parts("...\n甲\t2000000\tab\n丙\t1500000\tab\n乙\t2000000\tef\n丁\t1500000\tef\n", "abef\tabef\t-4.2\t1\n", "U\t甲\t-4.5\nU\t乙\t-4.5\nU\t丙\t-4.8\nU\t丁\t-4.8\nB\t甲乙\t-1.0\nB\t丙丁\t-1.8\nB\t甲丁\t-2.4\nW\t甲乙\t1.8\n");
        fx_r.set_nn_chars([fusion_params(1.0, 0.0, 50.0); 4], &['甲', '乙', '丙', '丁'], &[('甲', 2.0), ('乙', 2.0), ('丙', -12.0), ('丁', -12.0)]);
        let out_r = fx_r.decode_keys("abef");
        assert!(out_r.telemetry.neural_escalated && out_r.candidates.iter().filter(|c| c.consumed_keys == 4).collect::<Vec<_>>().windows(2).all(|w| w[0].score >= w[1].score - 1e-12));

        let mut fx_u = TestFixture::parts("...\n甲\t2000000\taa\n丙\t500000\taa\n乙\t2000000\tbb\n丁\t1800000\tbb\n", "", "U\t甲\t-4.5\nU\t乙\t-4.5\nU\t丁\t-4.7\nU\t丙\t-9.5\nB\t甲乙\t-1.2\nB\t甲丁\t-1.5\nB\t丙丁\t-4.5\n");
        fx_u.set_nn_chars([fusion_params(0.5, 0.0, 1.2); 4], &['甲', '乙', '丙', '丁'], &[('丁', 2.0)]);
        let ents = HashMap::from([("丙丁".to_string(), 8.8)]);
        assert!(fx_u.decode_ext(&[dual("aabb")], "", PackOverlay::empty_ref(), 0, &ExtraScoringContext { live_entities: Some(&ents), ..Default::default() }, None).telemetry.neural_escalated);

        // 3. P0-3 pack ZhPhrase parity & no 2code leak in std; P2-2 Ident resolves pack surface while Verbatim stays literal.
        let fx_p = TestFixture::parts("...\n词\t50000\tsz\n库\t50000\txyc\n", "", "U\t词\t-5.0\nU\t库\t-5.2\nB\t词库\t-1.8\n");
        let mgr = crate::packs::PackManager::empty();
        mgr.register_pack_from_tsv(r#"{"id":"p03","name":"p03"}"#, Some("qwen3\tQwen3\t-5.0\t1\nnext.js\tNext.js\t-5.0\t1\n"), Some("词库\t1.80\n"), &fx_p.dict).unwrap();
        let (ov, ov_rev) = mgr.resolve_overlay(&["p03".into()], &fx_p.dict);
        let ex = ExtraScoringContext::default();
        let (mut se, mut st) = (vec![Vec::new(); 4], vec![Vec::new(); 4]);
        populate_lattice_edges(&fx_p.env(&ov, &ex, false), &[dual("szxy")], 4, 0, false, DEFAULT_SLOT_CAPS, &mut Vec::new(), &mut Vec::new(), &mut se, &mut st);
        assert!(se[0].iter().all(|e| !matches!(e.payload, EdgePayload::ZhPhrase { .. })));
        let o_ov = fx_p.decode_ext(&[dual("szxyc")], "", &ov, ov_rev, &ex, None);
        let mut lm_only = PackOverlay::default();
        lm_only.zh_phrases_short = ov.zh_phrases_short.clone();
        let o_ch = fx_p.decode_ext(&[dual("szxyc")], "", &lm_only, ov_rev + 1, &ex, None);
        assert!(o_ov.candidates[0].text == "词库" && o_ch.candidates[0].text == "词库" && (o_ov.candidates[0].score - o_ch.candidates[0].score).abs() < 1e-12);
        assert_eq!(fx_p.decode_ext(&[LatticeSegment::Ident { raw: "qwen3".into() }], "", &ov, ov_rev, &ex, None).candidates[0].text, "Qwen3");
        assert_eq!(fx_p.decode_ext(&[LatticeSegment::Ident { raw: "next.js".into() }], "", &ov, ov_rev, &ex, None).candidates[0].text, "Next.js");
        assert_eq!(fx_p.decode_ext(&[LatticeSegment::Verbatim { raw: "qwen3".into(), is_open: false }], "", &ov, ov_rev, &ex, None).candidates[0].text, "qwen3");

        // 4. P0-5 standard 5-gram total_keys=2 incremental cache parity.
        let mut fx_5 = TestFixture::parts("...\n甲\t2000000\taaac\n乙\t500000\taa\n丙\t1000000\tbb\n", "", "U\t甲\t-4.0\nU\t乙\t-5.5\nU\t丙\t-4.5\n");
        fx_5.lm.set_fivegram(FivegramLm::from_bytes(build_custom_tgrlm06(&[("<unk>", 10), ("<s>", 20), ("</s>", 20), ("甲", 200), ("乙", 180), ("丙", 190)], [&[], &[], &[], &[]])).unwrap());
        let mut c5 = IncrementalDecodeCache::new();
        fx_5.decode(&[dual("aa")], Some(&mut c5));
        assert_candidates_eq(&fx_5.decode(&[dual("aabb")], Some(&mut c5)).candidates, &fx_5.decode_keys("aabb").candidates);
    }

    #[test]
    fn test_personal_entity_guards_custom_phrase_invalidation_and_5g_rerank_trunc() {
        // 1. nin_demotion, user_score isolation, and align_personal_entity_steps guards.
        let mut fx = TestFixture::parts("...\n你\t1500000\tjx\n您\t70259\tjxy\n好\t1500000\tdd\n", "", "U\t你\t-4.5\nU\t您\t-4.8\nU\t好\t-4.5\nB\t你好\t-1.2\nB\t您好\t-1.2\n");
        fx.config.enable_user_learning = true;
        fx.store.record_personal_entity("jxdd", "您好", Some(5.0));
        assert_eq!(fx.decode_keys("jxdd").candidates[0].text, "你好");
        assert!(align_personal_entity_steps("ab", &['你', '好'], &fx.dict, 2, false, false, &fx.lm, &DecodeConfig::default(), false).is_none());
        let fb = align_personal_entity_steps("qqww", &['龍', '鳳'], &fx.dict, 4, false, false, &fx.lm, &DecodeConfig::default(), false).unwrap();
        assert_eq!((fb[0].dict_rank, fb[1].dict_rank), (64, 64));

        let mut fx_r = TestFixture::parts("...\n甲\t2000000\taa\n𠀀\t500\tbb\n乙\t2000000\tbb\n", "", "U\t甲\t-4.5\nU\t乙\t-4.5\nB\t甲乙\t-1.5\n");
        fx_r.config.enable_user_learning = false;
        let base_score = fx_r.decode_keys("aabb").candidates.iter().find(|c| c.text == "甲𠀀").unwrap().score;
        fx_r.config.enable_user_learning = true;
        fx_r.store.record_personal_entity("aabb", "甲𠀀", Some(3.0));
        let out_e = fx_r.decode_keys("aabb");
        let idx = out_e.candidates.iter().position(|c| c.text == "甲𠀀").unwrap();
        assert!(((out_e.candidates[idx].score - out_e.telemetry.candidate_orthogonal_scores[idx].1) - base_score).abs() < 1e-9);

        // 2. Unlocked jx:你 beats 您 under entity+neg feedback, cruise_only_prefix align guard.
        let mut yaml = String::from("...\n你\t500000\tjx\n您\t100000\tjxy\n好\t500000\taa\n甲\t500000\tbb\n");
        for i in 0..3505u32 {
            let ch = char::from_u32(0x4E00 + i).unwrap();
            if matches!(ch, '你' | '您' | '好' | '甲' | '僻') { continue; }
            yaml.push_str(&format!("{ch}\t{}\t{}{}{}\n", 400_000 - i, (b'g' + ((i / 196) % 14) as u8) as char, (b'g' + ((i / 14) % 14) as u8) as char, (b'g' + (i % 14) as u8) as char));
        }
        yaml.push_str("僻\t100\tbbcc\n");
        let mut fx_j = TestFixture::parts(&yaml, "", "U\t你\t-3.5\nU\t您\t-3.5\nU\t好\t-3.5\nB\t你\t好\t-1.5\nB\t您\t好\t-1.5\n");
        fx_j.config.enable_user_learning = true;
        for _ in 0..5 {
            fx_j.store.record_personal_entity_with_half_life_ticks("jxaa", "您好", Some(5.0), 10_000);
            fx_j.store.record_paired_correction_with_half_life_ticks("jx", "你", "您", 10_000);
        }
        assert_eq!(fx_j.decode_keys("jxaa").candidates[0].text, "你好");
        let cfg = DecodeConfig::default();
        assert!(align_personal_entity_steps("bbaa", &['僻', '好'], &fx_j.dict, 4, false, false, &fx_j.lm, &cfg, false).is_none());
        assert!(align_personal_entity_steps("bbaa", &['僻', '好'], &fx_j.dict, 4, true, false, &fx_j.lm, &cfg, false).is_some());
        assert!(align_personal_entity_steps("bbaa", &['僻', '好'], &fx_j.dict, 4, false, false, &fx_j.lm, &cfg, true).is_some());
        assert!(align_personal_entity_steps("jxaa", &['您', '好'], &fx_j.dict, 4, false, false, &fx_j.lm, &cfg, true).is_none());
        assert!(align_personal_entity_steps("jxaa", &['您', '好'], &fx_j.dict, 4, true, false, &fx_j.lm, &cfg, true).is_none());

        // 3. Custom phrase invalidates cache even when enable_user_learning = false.
        let mut fx_cp = TestFixture::parts("...\n写\t50000\twf\n个\t50000\tjg\n", "", "");
        fx_cp.config.enable_user_learning = false;
        let mut cache = IncrementalDecodeCache::new();
        let segs = [dual("wfjg")];
        assert_eq!(fx_cp.decode(&segs, Some(&mut cache)).candidates[0].text, "写个");
        fx_cp.store.upsert_phrase(tiger_types::UpsertPhraseRequest { id: None, code: "wfjg".into(), content: "自定义输出".into(), comment: String::new(), sort_order: 1, enabled: true, input_scheme: None }).unwrap();
        assert!(cache.lookup_exact_full(&segs, "", &fx_cp.config, &fx_cp.store, 0, 0, &ExtraScoringContext::default()).is_none());
        assert_eq!(fx_cp.decode(&segs, Some(&mut cache)).candidates[0].text, "自定义输出");

        // 4. Waterfall 5g neural rank 6..8 -> RerankPoolTruncMiss.
        let syms = ["一", "二", "三", "四", "五", "六", "七", "八"];
        let chars: Vec<char> = syms.iter().map(|s| s.chars().next().unwrap()).collect();
        let y_tr: String = std::iter::once("...\n".to_string()).chain(syms.iter().enumerate().map(|(i, s)| format!("{s}\t{}\taa\n", 1_000_000 - i * 50_000))).collect();
        let mut vocab = vec![("<unk>", 10u8), ("<s>", 20), ("</s>", 20)];
        vocab.extend(syms.iter().enumerate().map(|(i, &s)| (s, 240 - (i as u8) * 5)));
        let mut fx_tr = TestFixture::parts(&y_tr, "", "");
        fx_tr.lm.set_fivegram(FivegramLm::from_bytes(build_custom_tgrlm06(&vocab, [&[], &[], &[], &[]])).unwrap());
        fx_tr.set_nn_chars([fusion_params(1.0, 0.0, 20.0); 4], &chars, &[('六', 9.0)]);
        let out_tr = fx_tr.decode_keys("aa");
        let diag = diagnose_waterfall_segments(&[dual("aa")], "", &out_tr.telemetry, &["六".into()], &fx_tr.config, &fx_tr.dict, &fx_tr.lexicon, &fx_tr.lm, &fx_tr.companion, &fx_tr.store, PackOverlay::empty_ref(), None);
        assert_eq!((diag.stage, diag.stage1_rank), (WaterfallStage::RerankPoolTruncMiss, Some(6)));
    }

    #[test]
    fn test_fivegram_cache_rev_mode_free_stems_non_finite_and_waterfall_cruise() {
        // 1. Fivegram prob cache persists until engine_revision changes.
        let mk_fg = |p| FivegramLm::from_bytes(build_custom_tgrlm06(&[("<unk>", 10), ("<s>", 20), ("</s>", 20), ("甲", 180), ("乙", 170), ("丙", p)], [&[], &[], &[], &[]])).unwrap();
        let mut fx = TestFixture::parts("...\n甲\t1000000\taa\n乙\t1000000\tbb\n", "", "");
        fx.lm.set_fivegram(mk_fg(70));
        let other = mk_fg(230);
        let (hist, cp) = (['丙' as u32; 4], '丙' as u32);
        let (exp, marker) = (fx.lm.fivegram.as_ref().unwrap().step_ln_prob(&hist, cp), other.step_ln_prob(&hist, cp));
        assert!((exp - marker).abs() > 1.0);
        let mut cache = IncrementalDecodeCache::new();
        fx.decode(&[dual("aa")], Some(&mut cache));
        other.step_ln_prob_cached(&hist, cp, cache.prob_cache.as_mut().unwrap());
        fx.decode(&[dual("aabb")], Some(&mut cache));
        assert_eq!(fx.lm.step_ln_prob_cached(&hist, cp, cache.prob_cache.as_mut().unwrap()), marker);
        decode_lattice_with_extras(&[dual("aabb")], "", &fx.config, &fx.dict, &fx.lexicon, &fx.lm, &fx.companion, &fx.store, PackOverlay::empty_ref(), 0, 1, &ExtraScoringContext::default(), Some(&mut cache));
        assert_eq!((cache.prob_cache_revision, fx.lm.step_ln_prob_cached(&hist, cp, cache.prob_cache.as_mut().unwrap())), (Some(1), exp));
        assert!(cache.beam_scratch.buckets.iter().any(|b| b.capacity() > 0));
        other.step_ln_prob_cached(&hist, cp, cache.prob_cache.as_mut().unwrap());
        cache.clear();
        assert_eq!((cache.prob_cache_revision, fx.lm.step_ln_prob_cached(&hist, cp, cache.prob_cache.as_mut().unwrap())), (None, exp));

        // 2. Mode-free stems + cruise compounds + full codes + waterfall cruise-only prefix attribution.
        let mut y_mf = String::from("...\n我\t2000000\tt\ttu\n是\t2000000\to\tot\n的\t2000000\tu\tun\n你\t2000000\tjx\n您\t100000\tjxy\n坏\t20000\tab\n杂\t20000\tcd\n噪\t20000\tef\n声\t20000\tgh\n月\t1000002\tvv\n腰\t1000001\tvv\n友\t1000000\tuucd\n甲\t1000000\tabcd\n乙\t1000000\tefgh\n强\t9000000\tzzab\n辅\t8000000\tab\n朋\t10\tvvab\n");
        for i in 0..3505u32 {
            let ch = char::from_u32(0x3400 + i).unwrap();
            if i == 3504 { y_mf.push_str(&format!("{ch}\t5\tzzkk\n")); } else { y_mf.push_str(&format!("{ch}\t10000\tgggg\n")); }
        }
        let cruise_ch = char::from_u32(0x3400 + 3504).unwrap();
        let l_mf = format!("U\t我\t-4.0\nU\t是\t-4.0\nU\t你\t-4.0\nU\t您\t-5.0\nU\t的\t-4.0\nU\t朋\t-5.0\nU\t友\t-5.0\nU\t甲\t-4.0\nU\t乙\t-4.0\nU\t坏\t-10.0\nU\t杂\t-10.0\nU\t噪\t-10.0\nU\t声\t-10.0\nU\t强\t-1.0\nU\t{cruise_ch}\t-9.0\nU\t辅\t-9.0\nB\t我是\t-0.1\nB\t是你\t-0.1\nB\t你的\t-0.1\nB\t的朋\t-0.1\nB\t朋友\t-0.1\nW\t我是\t2.0\nW\t你的\t2.0\nW\t朋友\t2.0\nB\t甲乙\t-0.1\nW\t甲乙\t2.0\n");
        let mut fx_mf = TestFixture::parts(&y_mf, "", &l_mf);
        fx_mf.lm.build_compound2_index(&fx_mf.dict);
        assert!(fx_mf.dict.active_entries("vv", false).any(|(_, e)| e.ch == '朋' && e.cruise_only_prefix) && !fx_mf.lm.lookup_compound2(*b"vvuu").is_empty());
        for (raw, exp_t) in [("tuotjxunvvuu", "我是你的朋友"), ("abcd", "甲"), ("abcdefgh", "甲乙"), ("jx", "你"), ("zzab", "强")] {
            assert_eq!(fx_mf.decode_keys(raw).candidates[0].text, exp_t);
        }
        check_inc_parity(&fx_mf, "tuotjxunvvuu", (1..=12).chain((1..12).rev()));
        let out_cr = fx_mf.decode_keys("zzab");
        assert_eq!(diagnose_waterfall_segments(&[dual("zzab")], "", &out_cr.telemetry, &[format!("{cruise_ch}辅")], &fx_mf.config, &fx_mf.dict, &fx_mf.lexicon, &fx_mf.lm, &fx_mf.companion, &fx_mf.store, PackOverlay::empty_ref(), None).stage, WaterfallStage::ModelRankMiss);

        // 3. Non-finite fusion score aborts cleanly.
        let mut fx_nf = TestFixture::parts("...\n人\t2289348\tjr\n仅\t92355\tjr\n", "", "");
        fx_nf.set_nn_chars([fusion_params(1.0, 0.0, 50.0); 4], &['人', '仅'], &[('人', -2.0), ('仅', 2.0)]);
        let mut hyps = vec![
            BeamHyp { score: f64::INFINITY, pure_lm1_score: -1.0, user_score: 0.0, rendered: "人".into(), ..BeamHyp::default() },
            BeamHyp { score: f64::INFINITY, pure_lm1_score: -2.0, user_score: 0.0, rendered: "仅".into(), ..BeamHyp::default() },
        ];
        assert!(!maybe_rerank_with_neural_with_opts("", false, InputScheme::Tiger, &fx_nf.lm, &fx_nf.store, &[dual("jr")], &mut hyps, &mut None, NeuralRerankOptions::default(), None, &[]));
        assert_eq!(hyps[0].rendered, "人");
    }

    #[test]
    fn test_hoisted_resolve_ctx_parity_and_compound2_tgrlm06() {
        let mut fx = TestFixture::parts(
            "...\n我\t2000000\tt\ttu\n们\t2000000\tjm\n的\t2000000\tu\tun\n月\t1500000\tvv\n腰\t1400000\tvv\n肚\t1300000\tvv\n朋\t120000\tvvab\n友\t1500000\tuu\n家\t1500000\twd\n国\t1500000\tkg\n", "",
            "U\t我\t-4.0\nU\t们\t-4.2\nU\t的\t-3.5\nU\t朋\t-5.2\nU\t友\t-5.0\nU\t家\t-4.8\nU\t国\t-4.8\nW\t我们\t1.95\nW\t朋友\t2.10\nW\t国家\t1.80\n",
        );
        fx.lm.set_fivegram(FivegramLm::from_bytes(build_sample_tgrlm06()).unwrap());
        fx.lm.build_compound2_index(&fx.dict);
        fx.config.enable_user_learning = false;
        assert!(!fx.lm.lookup_compound2(*b"vvuu").is_empty());

        let ex = ExtraScoringContext::default();
        let env = fx.env(PackOverlay::empty_ref(), &ex, true);
        let prev = ArenaNode {
            score: -10.0, path_hash: 0x1234, tokens_packed: pack_state_k0([ContextToken::Zh('们'), ContextToken::Zh('的')]),
            cum_user_score: 0.0, zh_tail: ['我', '们', '的', '\0', '\0'], fg_hist: [BOS_CP, '我' as u32, '们' as u32, '的' as u32],
            prev_node: NO_NODE, edge_pos: 4, edge_idx: 0, span_count: 3, zh_tail_len: 3, fg_flags: pack_fg_flags(4, false, false),
        };
        let h_ctx = fx.lm.resolve_fivegram_ctx(&prev.fg_hist[..prev.fg_hist_len() as usize]).unwrap();
        let h_tail = fx.lm.resolve_zh_tail(&prev.zh_tail[..prev.zh_tail_len as usize]);
        let (c2_h1, c2_h2) = eval_compound2_steps(&env, "vvuu", '朋', -0.55, -0.1, '友', 0.0, 0.0, &prev, 6, None, Some(&h_ctx), Some(&h_tail), None);
        let (c2_u1, c2_u2) = eval_compound2_steps(&env, "vvuu", '朋', -0.55, -0.1, '友', 0.0, 0.0, &prev, 6, None, None, None, None);
        let mut pcache = FivegramProbCache::new();
        let (c2_c1, c2_c2) = eval_compound2_steps(&env, "vvuu", '朋', -0.55, -0.1, '友', 0.0, 0.0, &prev, 6, None, Some(&h_ctx), Some(&h_tail), Some(&mut pcache));
        let zh1 = eval_zh_step(&env, '朋', "vv", "朋", -0.55, -0.1, unpack_state_k0(prev.tokens_packed), &prev.zh_tail, prev.zh_tail_len, &prev.fg_hist, prev.fg_hist_len(), Some('的'), None, None, None);
        let ctx1 = fx.lm.resolve_fivegram_ctx(&zh1.next_fg[..zh1.next_fg_len as usize]).unwrap();
        let tail1 = fx.lm.resolve_zh_tail(&zh1.next_tail[..zh1.next_tail_len as usize]);
        let zh2 = eval_zh_step(&env, '友', "uu", "友", 0.0, 0.0, zh1.next_tokens, &zh1.next_tail, zh1.next_tail_len, &zh1.next_fg, zh1.next_fg_len, Some('朋'), Some(&ctx1), Some(&tail1), None);
        for (a1, a2) in [(&c2_u1, &c2_u2), (&c2_c1, &c2_c2), (&zh1, &zh2)] {
            assert!((c2_h1.total_span_score - a1.total_span_score).abs() < 1e-12 && (c2_h2.total_span_score - a2.total_span_score).abs() < 1e-12);
            assert_eq!((c2_h1.matched_order, c2_h2.matched_order), (a1.matched_order, a2.matched_order));
        }

        assert_eq!(fx.decode_keys("tujmunvvuu").candidates[0].text, "我们的朋友");
        check_inc_parity(&fx, "tujmunvvuu", (1..=10).chain((1..10).rev()));
    }

    #[test]
    fn test_tgrnn03_4regime_fusion_char_gamma_bos_scaling_and_dynamic_gates() {
        let (bj, by, bb, bd, bjy) = ("甲".as_bytes(), "乙".as_bytes(), "丙".as_bytes(), "丁".as_bytes(), "甲乙".as_bytes());
        let extra: [&[u8]; 8] = [&bj[..2], bj, &by[..2], by, &bb[..2], bb, bd, bjy];
        let merges = [
            (u16::from(bj[0]), u16::from(bj[1]), 258), (258, u16::from(bj[2]), 259),
            (u16::from(by[0]), u16::from(by[1]), 260), (260, u16::from(by[2]), 261),
            (u16::from(bb[0]), u16::from(bb[1]), 262), (262, u16::from(bb[2]), 263),
            (262, u16::from(bd[2]), 264), (259, 261, 265),
        ];
        let fg_bytes = build_custom_tgrlm06(&[("<unk>", 10), ("<s>", 20), ("</s>", 20), ("甲", 200), ("乙", 160), ("丙", 190), ("丁", 190)], [&[], &[], &[], &[]]);
        let (closed, open) = (fusion_params(1.0, 0.0, 0.01), fusion_params(1.0, 0.0, 50.0));

        // 1. 4-regime independent selection.
        for with_fg in [false, true] {
            for (regs, exp_std, esc_std, exp_2c, esc_2c) in [
                ([closed, open, closed, open], "甲", false, "乙丙丁", true),
                ([open, closed, open, closed], "乙", true, "甲丙丁", false),
            ] {
                let mut fx = TestFixture::parts("...\n甲\t2000000\taabb\n乙\t800000\taabb\n丙\t2000000\tcc\n丁\t2000000\tdd\n", "", "U\t甲\t-4.0\nU\t乙\t-5.5\nU\t丙\t-4.2\nU\t丁\t-4.2\n");
                if with_fg { fx.lm.set_fivegram(FivegramLm::from_bytes(fg_bytes.clone()).unwrap()); }
                fx.lm.set_neural(TinyTransformerLm::from_bytes(build_deterministic_tgrnn03(regs, 1.0, 1.0, &extra, &merges, &[(261, 0.05)])).unwrap());
                fx.config.enable_user_learning = false;
                let (o_s, o_2) = (fx.decode_keys("aabb"), fx.decode_keys("aaccdd"));
                assert_eq!((o_s.candidates[0].text.as_str(), o_s.telemetry.neural_escalated, o_2.candidates[0].text.as_str(), o_2.telemetry.neural_escalated), (exp_std, esc_std, exp_2c, esc_2c));
            }
        }

        // 2. TGRNN03 forces header char_gamma=0.0; explicit override uses CJK-char + ASCII-word units.
        let r0 = NeuralFusionParams { alpha: 0.60, lambda_s1: 0.25, char_gamma: 0.0, eos_w: 0.15, gate_tau: 50.0, backoff_gate_boost: 0.0 };
        let nn0 = TinyTransformerLm::from_bytes(build_deterministic_tgrnn03([r0; 4], 1.0, 1.0, &extra, &merges, &[(265, 0.04), (263, 0.02), (264, 0.02)])).unwrap();
        let mut nn_hdr = TinyTransformerLm::from_bytes(build_deterministic_tgrnn03([NeuralFusionParams { char_gamma: 0.50, ..r0 }; 4], 1.0, 1.0, &extra, &merges, &[(265, 0.04), (263, 0.02), (264, 0.02)])).unwrap();
        assert_eq!(nn_hdr.active_fusion_params(false, false).char_gamma, 0.0);
        let raw = nn0.score_candidates_shared_prefix_for_regime_cancellable("", &["甲乙", "丙丁"], true, true, &mut NeuralScratch::new(), None).unwrap();
        let store = UserStore::open_in_memory().unwrap();
        let mk_h = || vec![
            BeamHyp { score: -5.0, pure_lm1_score: -6.0, user_score: 0.4, rendered: "甲乙".into(), ..BeamHyp::default() },
            BeamHyp { score: -5.2, pure_lm1_score: -6.5, user_score: 0.1, rendered: "丙丁".into(), ..BeamHyp::default() },
        ];
        let (mut lm0, mut lm1) = (ZhLm::from_tsv(""), ZhLm::from_tsv(""));
        lm0.set_neural(nn0);
        nn_hdr.override_fusion_params(None, Some(0.50), None);
        lm1.set_neural(nn_hdr);
        let (mut h0, mut h1) = (mk_h(), mk_h());
        assert!(maybe_rerank_with_neural_with_opts("", false, InputScheme::Tiger, &lm0, &store, &[dual("aabb")], &mut h0, &mut None, NeuralRerankOptions::default(), None, &[]));
        assert!(maybe_rerank_with_neural_with_opts("", false, InputScheme::Tiger, &lm1, &store, &[dual("aabb")], &mut h1, &mut None, NeuralRerankOptions::default(), None, &[]));
        let gap_of = |hs: &[BeamHyp]| hs.iter().find(|h| h.rendered == "甲乙").unwrap().score - hs.iter().find(|h| h.rendered == "丙丁").unwrap().score;
        let eval_f = |h: &BeamHyp, (ll, eos): (f64, f64), g: f32, u: f64| ((h.score - h.user_score) - h.pure_lm1_score) + (1.0 - f64::from(r0.lambda_s1)) * (h.pure_lm1_score + f64::from(r0.alpha) * ll) + f64::from(g) * u + f64::from(r0.eos_w) * eos + h.user_score;
        let orig = mk_h();
        assert!((gap_of(&h0) - (eval_f(&orig[0], raw[0], 0.0, 0.0) - eval_f(&orig[1], raw[1], 0.0, 0.0))).abs() < 1e-12);
        assert!((gap_of(&h1) - gap_of(&h0)).abs() < 1e-12 && count_cjk_chars_and_ascii_words("甲乙rust代码42") == 6);

        // 3. bos_char_scale_3g (0.25) vs bos_char_scale_5g (1.0).
        let nn_bos = build_deterministic_tgrnn03([open; 4], 0.25, 1.0, &extra, &merges, &[(261, 0.05)]);
        for (with_fg, exp_top, exp_gap) in [(false, "甲", 3.0 - 0.25 * 6.4), (true, "乙", 6.4 - 3.0)] {
            let mut lm = ZhLm::from_tsv("");
            if with_fg { lm.set_fivegram(FivegramLm::from_bytes(fg_bytes.clone()).unwrap()); }
            lm.set_neural(TinyTransformerLm::from_bytes(nn_bos.clone()).unwrap());
            let mut hs = vec![
                BeamHyp { score: -1.0, pure_lm1_score: -1.0, rendered: "甲".into(), ..BeamHyp::default() },
                BeamHyp { score: -4.0, pure_lm1_score: -4.0, rendered: "乙".into(), ..BeamHyp::default() },
            ];
            assert!(maybe_rerank_with_neural_with_opts("", false, InputScheme::Tiger, &lm, &store, &[dual("aa")], &mut hs, &mut None, NeuralRerankOptions::default(), None, &[]));
            assert!(hs[0].rendered == exp_top && ((hs[0].score - hs[1].score) - exp_gap).abs() < 1e-2);
        }

        // 4. MohuZrm Stage-2 preserves reading_prior at 1.0x (matches Tiger gap).
        let r_rp = NeuralFusionParams { alpha: 1.5, lambda_s1: 0.2, char_gamma: 0.0, eos_w: 0.0, gate_tau: 50.0, backoff_gate_boost: 0.0 };
        let mut lm_rp = ZhLm::from_tsv("");
        lm_rp.set_neural(TinyTransformerLm::from_bytes(build_deterministic_tgrnn03([r_rp; 4], 1.0, 1.0, &extra, &merges, &[(261, 0.05)])).unwrap());
        let sm = SpanMeta { raw_start: 0, raw_end: 2, matched_word_w: 0.0, matched_order: 1, hist_depth: 0, is_explicit_short: true };
        let mk_rp = || vec![
            BeamHyp { score: -5.0, pure_lm1_score: -5.0, rendered: "甲".into(), spans: vec![mk_span("aa", "甲", SpanKind::Primary2, 0.0)], span_meta: vec![sm], ..BeamHyp::default() },
            BeamHyp { score: -5.1, pure_lm1_score: -2.1, rendered: "乙".into(), spans: vec![mk_span("aa", "乙", SpanKind::Primary2, -3.0)], span_meta: vec![sm], ..BeamHyp::default() },
        ];
        let (mut hm, mut ht) = (mk_rp(), mk_rp());
        assert!(maybe_rerank_with_neural_with_opts("", true, InputScheme::MohuZrm, &lm_rp, &store, &[dual("aabb")], &mut hm, &mut None, NeuralRerankOptions::default(), None, &[]));
        assert!(maybe_rerank_with_neural_with_opts("", true, InputScheme::Tiger, &lm_rp, &store, &[dual("aabb")], &mut ht, &mut None, NeuralRerankOptions::default(), None, &[]));
        let diff_of = |hs: &[BeamHyp]| hs.iter().find(|h| h.rendered == "甲").unwrap().score - hs.iter().find(|h| h.rendered == "乙").unwrap().score;
        assert!((diff_of(&hm) - diff_of(&ht)).abs() < 1e-6);

        // 5. Dynamic gate helpers (severe=1.0, mild=0.5, high-W=0.0, isolated 2-char W).
        let mk_pair = |s, e, surf: &str, ord, depth, w| (mk_span("ab", surf, SpanKind::Primary2, 0.0), SpanMeta { raw_start: s, raw_end: e, matched_order: ord, hist_depth: depth, matched_word_w: w, is_explicit_short: true });
        let mk_bh = |r: &str, ps: Vec<(SpanDebug, SpanMeta)>| { let (spans, span_meta) = ps.into_iter().unzip(); BeamHyp { score: -4.0, pure_lm1_score: -4.0, rendered: r.into(), spans, span_meta, ..BeamHyp::default() } };
        let h_sev = vec![mk_bh("甲乙", vec![mk_pair(0, 2, "甲", 4, 2, 0.0), mk_pair(2, 4, "乙", 2, 2, 0.5)]), mk_bh("甲丙", vec![mk_pair(0, 2, "甲", 4, 2, 0.0), mk_pair(2, 4, "丙", 4, 2, 0.5)])];
        let h_mild = vec![mk_bh("甲乙丙", vec![mk_pair(0, 2, "甲", 4, 2, 0.0), mk_pair(2, 4, "乙", 4, 2, 0.0), mk_pair(4, 6, "丙", 3, 3, 0.4)]), mk_bh("甲乙丁", vec![mk_pair(0, 2, "甲", 4, 2, 0.0), mk_pair(2, 4, "乙", 4, 2, 0.0), mk_pair(4, 6, "丁", 4, 3, 0.4)])];
        let h_none = vec![mk_bh("甲乙", vec![mk_pair(0, 2, "甲", 4, 2, 0.0), mk_pair(2, 4, "乙", 2, 2, 1.5)]), mk_bh("甲丙", vec![mk_pair(0, 2, "甲", 4, 2, 0.0), mk_pair(2, 4, "丙", 4, 2, 0.5)])];
        assert_eq!((compute_stage2_bo_boost_mult(&h_sev, true), compute_stage2_bo_boost_mult(&h_sev, false), compute_stage2_bo_boost_mult(&h_mild, true), compute_stage2_bo_boost_mult(&h_none, true)), (1.0, 0.0, 0.5, 0.0));
        assert_eq!((compute_top0_isolated_2char_w(&h_none, true, ""), compute_top0_isolated_2char_w(&h_none, true, "前文"), compute_top0_isolated_2char_w(&h_none, false, ""), compute_top0_isolated_2char_w(&h_sev, true, "")), (Some(1.5), None, None, None));
    }

    #[test]
    fn test_mohu_zrm_reading_prior_compound2_parity_regime_and_align_isolation() {
        let yaml = "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n周\t1000000\tvbkj\n末\t500000\tmomh\n没\t7560391\tmzss\n没\t99019\tmoss\n收\t800000\tubsz\n墨\t1500000\tmoht\n水\t1200000\tubss\n守\t700000\tubbc\n八\t1000000\tbaab\n点\t1000000\tdmzs\n吧\t2403165\tbadm\n㖠\t0\tbadm\n错\t839927\tcozl\n在\t5000000\tzlng\n您\t500000\tnnrx\n入\t900000\trurh\n室\t900000\tuibc\n";
        let lm_tsv = "U\t周\t-5.0\nU\t末\t-6.2\nU\t没\t-4.2\nU\t收\t-5.8\nU\t墨\t-6.1\nU\t水\t-5.2\nU\t守\t-5.9\nU\t八\t-5.4\nU\t点\t-5.0\nU\t吧\t-5.1\nU\t㖠\t-15.0\nU\t错\t-5.6\nU\t在\t-4.0\nU\t您\t-5.2\nU\t入\t-5.5\nU\t室\t-5.7\nB\t周末\t-1.4\nW\t周末\t2.2\nB\t周没\t-3.0\nB\t没收\t-0.6\nW\t没收\t2.4\nB\t末收\t-8.5\nB\t八点\t-1.0\nW\t八点\t2.2\nB\t错在\t-5.5\n";
        let mut fx = TestFixture::mohu(yaml, "rust\tRust\t-7.6\t1\n", lm_tsv);
        fx.companion = CompanionAssets::from_strs("吧\tdmba\tdm\t口(d)+巴(m)\tba\n", "", "ba\t吧\t5000\n");

        // 1. Reading prior & two-regime separation (`vbmo`, `moub`, `badm`, `cozl`, `bad`).
        for (k, exp) in [("vbmo", "周末"), ("moub", "没收"), ("badm", "八点"), ("cozl", "错"), ("bad", "吧")] {
            assert_eq!(fx.decode_keys(k).candidates[0].text, exp, "mohu `{k}`");
        }
        let badm = fx.decode_keys("badm");
        assert!(badm.candidates.iter().any(|c| c.text == "吧" && c.spans.len() == 1 && c.spans[0].kind == SpanKind::Primary4));
        assert!(badm.candidates.iter().any(|c| c.text == "㖠"));

        // 2. Tiger-only nin_demotion & clamp_jx_user do not apply to MohuZrm.
        let (td_nin, _) = compute_zh_char_channel('您', SpanKind::Primary2, true, false, 1, 2, 2, false, false, InputScheme::MohuZrm, 0.0, false, &fx.lm, &fx.config);
        assert_eq!((td_nin, clamp_jx_user(InputScheme::MohuZrm, '您', "jx", 2.0), clamp_jx_user(InputScheme::Tiger, '您', "jx", 2.0)), (0.0, 2.0, 0.0));

        // 3. ZhCompound2 < 1e-12 parity under MohuZrm with non-zero reading_prior_ln.
        assert!(fx.comp2.as_ref().unwrap().get(b"moub").is_some_and(|v| v.iter().any(|c| c.c1 == '没' && c.c2 == '收')) && fx.dict.reading_prior_ln_for_code("mo", '没') < -4.0);
        let empty = HashMap::new();
        let s_fused = fx.decode_keys("moub").candidates.iter().find(|c| c.text == "没收").unwrap().score;
        let s_seq = fx.decode_ext(&[dual("moub")], "", PackOverlay::empty_ref(), 0, &ExtraScoringContext { compound2_override: Some(&empty), ..Default::default() }, None).candidates.iter().find(|c| c.text == "没收").unwrap().score;
        assert!((s_fused - s_seq).abs() < 1e-12);

        // 4. Reverse lookup (`ba`) shows Mohu codes + Huma split, not Tiger code.
        let ba_c = fx.decode(&[LatticeSegment::Pinyin { raw: "ba".into(), is_open: true }], None).candidates[0].comment.clone().unwrap_or_default();
        assert!(ba_c.contains("ba/badm") && ba_c.contains("口(d)+巴(m)") && !ba_c.contains("dmba"));

        // 5. Regime & align guards.
        let sm0 = SpanMeta { raw_start: 0, raw_end: 2, matched_word_w: 0.0, matched_order: 1, hist_depth: 0, is_explicit_short: true };
        let s2_hyp = BeamHyp { score: -5.0, pure_lm1_score: -5.0, rendered: "八".into(), spans: vec![mk_span("ba", "八", SpanKind::Primary2, 0.0)], span_meta: vec![sm0], ..BeamHyp::default() };
        assert!(!is_neural_2code_regime(InputScheme::MohuZrm, false, true, &s2_hyp) && !is_neural_2code_regime(InputScheme::MohuZrm, false, false, &s2_hyp));

        let en_h = BeamHyp { score: -10.0, pure_lm1_score: -10.0, rendered: "Rust".into(), spans: vec![mk_span("rust", "Rust", SpanKind::EngAuto, 0.0)], span_meta: vec![SpanMeta { raw_start: 0, raw_end: 4, matched_word_w: 0.0, matched_order: 0, hist_depth: 0, is_explicit_short: false }], ..BeamHyp::default() };
        let cjk2_h = BeamHyp { score: -10.0, pure_lm1_score: -10.0, rendered: "入室".into(), spans: vec![mk_span("ru", "入", SpanKind::Primary2, 0.0), mk_span("st", "室", SpanKind::Primary2, 0.0)], span_meta: vec![sm0, SpanMeta { raw_start: 2, raw_end: 4, hist_depth: 1, ..sm0 }], ..BeamHyp::default() };
        let neg_p4 = BeamHyp { score: -8.0, pure_lm1_score: -8.0, rendered: "没".into(), spans: vec![mk_span("moss", "没", SpanKind::Primary4, -0.75)], span_meta: vec![SpanMeta { raw_start: 0, raw_end: 4, ..sm0 }], ..BeamHyp::default() };
        assert!((mohu_regime_score(&en_h, &fx.dict, 4, true) - mohu_regime_score(&cjk2_h, &fx.dict, 4, true)).abs() < 1e-12);
        assert!((mohu_regime_score(&neg_p4, &fx.dict, 4, true) - (-8.0 - 0.35 + 1.45)).abs() < 1e-12);
        assert!(align_personal_entity_steps("xxxx", &['八', '点'], &fx.dict, 4, true, false, &fx.lm, &fx.config, false).is_none());
        assert!(align_personal_entity_steps("badm", &['八', '点'], &fx.dict, 4, true, false, &fx.lm, &fx.config, false).is_some());
    }

    #[test]
    fn test_mohu_zrm_fallback_monotonicity_history_context_cruise_habit_and_pack_guard() {
        let mut yaml = String::from("---\ncolumns:\n  - text\n  - weight\n  - code\n...\n");
        let mut lm_tsv = String::new();
        let genuine_ba: Vec<char> = (0..64u32).map(|i| char::from_u32(0x4E00 + i).unwrap()).collect();
        for (i, &ch) in genuine_ba.iter().enumerate() {
            yaml.push_str(&format!("{ch}\t{}\tba{}{}\n", 5000 - i * 50, (b'a' + (i % 26) as u8) as char, (b'a' + ((i / 26) % 26) as u8) as char));
            lm_tsv.push_str(&format!("U\t{ch}\t{:.2}\n", -5.0 - 0.02 * (i as f64)));
        }
        let cruise_chars = ['的', '了', '在', '是', '我', '有'];
        for (i, &ch) in cruise_chars.iter().enumerate() {
            let c4 = (b'a' + i as u8) as char;
            yaml.push_str(&format!("{ch}\t2000000\tzzq{c4}\n{ch}\t1\tbaz{c4}\n"));
            lm_tsv.push_str(&format!("U\t{ch}\t-2.5\n"));
        }
        yaml.push_str("点\t300000\tdmdm\n电\t200000\tdmdd\n店\t150000\tdmdz\n吧\t4000\tbadm\n㖠\t0\tbadm\n好\t300000\thchc\n");
        lm_tsv.push_str("U\t点\t-4.5\nU\t电\t-4.8\nU\t店\t-5.0\nU\t吧\t-5.5\nU\t㖠\t-16.0\nU\t好\t-4.5\nB\t一点\t-1.0\nW\t一点\t2.4\n");

        let mut fx = TestFixture::mohu(&yaml, "rust\tRust\t-7.6\t1\n", &lm_tsv);
        fx.config.page_size = 20;

        // 1. Spliced Primary4 fallbacks maintain strictly non-increasing score & confidence.
        let out = fx.decode_keys("badm");
        assert!(out.candidates[0].text == "一点" && out.candidates.len() > 7 && out.candidates.iter().any(|c| c.text == "吧") && out.candidates.iter().any(|c| c.text == "㖠"));
        assert!(out.candidates.windows(2).all(|w| w[0].score >= w[1].score - 1e-12 && w[0].confidence >= w[1].confidence - 1e-12));

        // 2. Contextual habit on mohu_zrm:badm applied during total_keys==4 synthesis.
        fx.config.enable_user_learning = true;
        let rec = |prev, code: &str, surf: &str, beaten: &str| tiger_store::CommitSpanRecord {
            prev_char: prev, raw_code: code.into(), surface: surf.into(), beaten_top1_surface: Some(beaten.into()),
            is_active_override: true, is_modality_or_case_override: false, is_standalone_single_cjk: false, margin_jump_nats: None,
        };
        fx.store.record_commit(&[rec(Some('好'), "mohu_zrm:badm", "㖠", "吧")], "好㖠");
        assert!(fx.decode_hist("badm", "好").candidates.iter().find(|c| c.text == "㖠").unwrap().spans[0].user_delta > 0.0);

        // 3. Pass-2 habit re-sort guard: 64th genuine char not evicted by cruise_only_prefix chars.
        fx.store.record_commit(&[rec(None, "mohu_zrm:ba", &genuine_ba[0].to_string(), &genuine_ba[1].to_string())], &genuine_ba[0].to_string());
        let (mut eb, mut tb) = (vec![Vec::new(); 4], vec![Vec::new(); 4]);
        let ex = ExtraScoringContext { compound2_override: fx.comp2.as_ref(), ..Default::default() };
        populate_dual_edges(&fx.env(PackOverlay::empty_ref(), &ex, true), "badm", 0, 4, 0, false, MOHU_ZRM_SLOT_CAPS, &mut Vec::new(), &mut Vec::new(), &mut eb, &mut tb);
        assert!(eb[0].iter().any(|e| e.raw_end == 2 && matches!(e.payload, EdgePayload::Zh { ch, .. } if ch == genuine_ba[62])));
        assert!(cruise_chars.iter().all(|&cc| !eb[0].iter().any(|e| e.raw_end == 2 && matches!(e.payload, EdgePayload::Zh { ch, .. } if ch == cc))));

        // 4. apply_fast_phrases scheme mismatch guard.
        let (mut ct, mut pt) = (Vec::new(), Vec::new());
        apply_fast_phrases(&[dual("nal")], 3, InputScheme::Tiger, &DecodeConfig::default(), &FastPhraseTable::from_tsv_for_scheme("g\t感觉\t1\nnal\t哪里\t1\n", InputScheme::MohuZrm), &mut ct, &mut pt);
        apply_fast_phrases(&[dual("b")], 1, InputScheme::MohuZrm, &DecodeConfig::default(), &FastPhraseTable::from_tsv_for_scheme("b\t如果\t1\n", InputScheme::Tiger), &mut ct, &mut pt);
        assert!(ct.is_empty());

        // 5. MohuZrm pack OverlayPhrase skips phrases with cruise_only_prefix steps (`geli` !-> `合理`).
        let pfx = TestFixture::mohu("---\ncolumns:\n  - text\n  - weight\n  - code\n...\n合\t1085786\thejd\n合\t1\tgejd\n理\t500000\tlilw\n", "", "U\t合\t-4.5\nU\t理\t-4.8\nW\t合理\t2.4\n");
        let mgr = crate::packs::PackManager::empty();
        mgr.register_pack_from_tsv(r#"{"id":"test","name":"test"}"#, None, Some("合理\t2.4\n"), &pfx.dict).unwrap();
        let (pov, _) = mgr.resolve_overlay(&["test".into()], &pfx.dict);
        let (mut pe, mut pt2) = (vec![Vec::new(); 4], vec![Vec::new(); 4]);
        populate_dual_edges(&pfx.env(&pov, &ExtraScoringContext::default(), true), "geli", 0, 4, 0, false, MOHU_ZRM_SLOT_CAPS, &mut Vec::new(), &mut Vec::new(), &mut pe, &mut pt2);
        assert!(pe[0].iter().all(|e| e.surface != "合理"));
    }

    #[test]
    fn test_habit_comment_omission_and_p1_4a_4b_user_entity_stage2_gates() {
        // 1. Habit boost omits debug comment while preserving span user_delta & CustomPhrase comments.
        let mut hfx = TestFixture::parts("...\n写\t10000\twf\n人\t10000\tjr\n仅\t5000\tjr\n", "", "U\t写\t-4.0\nU\t人\t-4.0\nU\t仅\t-5.0\n");
        hfx.config.enable_user_learning = true;
        assert!(!hfx.store.record_commit(&[tiger_store::CommitSpanRecord {
            prev_char: Some('写'), raw_code: "jr".into(), surface: "仅".into(), beaten_top1_surface: Some("人".into()),
            is_active_override: true, is_modality_or_case_override: false, is_standalone_single_cjk: false, margin_jump_nats: Some(2.5),
        }], "写仅").is_empty());
        let o1 = hfx.decode_hist("jr", "写");
        let jin = o1.candidates.iter().find(|c| c.text == "仅").unwrap();
        assert!(jin.spans.iter().map(|s| s.user_delta).sum::<f64>() >= 0.45 && jin.comment.is_none());
        hfx.store.upsert_phrase(tiger_types::UpsertPhraseRequest { id: None, code: "jr".into(), content: "仅此".into(), comment: "自定义备注".into(), sort_order: 1, enabled: true, input_scheme: None }).unwrap();
        let o2 = hfx.decode_hist("jr", "写");
        assert_eq!(o2.candidates.iter().find(|c| c.text == "仅此").unwrap().comment.as_deref(), Some("自定义备注"));
        assert!(o2.candidates.iter().find(|c| c.text == "仅").unwrap().comment.is_none());

        // 2. P1-4a zero-latency-tax gate + competitor arbitration.
        let mut fx1 = TestFixture::mohu(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n请\t900000\tqyyc\n晴\t200000\tqyoq\n跟\t800000\tgfzg\n打\t900000\tdasd\n清\t400000\tqysd\n", "",
            "U\t请\t-3.2\nU\t晴\t-5.8\nU\t清\t-4.8\nU\t跟\t-3.8\nU\t打\t-3.5\nB\t请跟\t-2.2\nB\t跟打\t-1.8\nW\t跟打\t2.0\n",
        );
        fx1.set_nn_chars([fusion_params(1.0, 0.0, 50.0); 4], &['请', '晴', '清', '跟', '打'], &[('请', 8.0), ('晴', -8.0)]);
        let k1 = scheme_code_key(InputScheme::MohuZrm, "qygfda");
        for _ in 0..2 { fx1.store.record_personal_entity(&k1, "晴跟打", Some(8.5)); }
        fx1.config.enable_user_learning = true;
        let mut c_skip = IncrementalDecodeCache::new();
        let o_skip = fx1.decode(&[dual("qygfda")], Some(&mut c_skip));
        assert!(o_skip.candidates[0].text == "晴跟打" && !o_skip.telemetry.neural_escalated && c_skip.neural_scratch.is_none());
        fx1.config.enable_user_learning = false;
        let o_nl = fx1.decode_keys("qygfda");
        assert!(o_nl.candidates[0].text == "请跟打" && o_nl.telemetry.neural_escalated);
        fx1.config.enable_user_learning = true;
        for _ in 0..2 { fx1.store.record_personal_entity(&k1, "清跟打", Some(2.0)); }
        assert!(fx1.decode_keys("qygfda").telemetry.neural_escalated);

        // 3. P1-4a top0_isolated_2char_w exemption for user_score > 0.
        let mut fx2 = TestFixture::mohu(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n码\t900000\tmass\n表\t900000\tbcfe\n马\t800000\tmaaa\n标\t800000\tbcms\n", "",
            "U\t码\t-3.5\nU\t表\t-3.5\nU\t马\t-4.2\nU\t标\t-4.2\nW\t码表\t2.8\n",
        );
        fx2.lm.set_fivegram(FivegramLm::from_bytes(build_custom_tgrlm06(&[("<unk>", 10), ("<s>", 20), ("</s>", 20), ("码", 200), ("表", 200), ("马", 195), ("标", 195)], [&[(&[3], 0, &[(4, 55)]), (&[5], 0, &[(6, 50)])], &[], &[], &[]])).unwrap());
        fx2.set_nn_chars([fusion_params(1.0, 0.0, 50.0); 4], &['码', '表', '马', '标'], &[('码', -6.0), ('表', -6.0), ('马', 8.0), ('标', 8.0)]);
        fx2.lm.neural.as_mut().unwrap().override_fusion_params(Some(0.0), Some(0.0), Some(0.0));
        fx2.store.record_personal_entity(&scheme_code_key(InputScheme::MohuZrm, "mabc"), "马标", Some(0.5));
        let o_iso_nl = fx2.decode_keys("mabc");
        assert!(o_iso_nl.telemetry.stage2_top0_isolated_2char_w.is_some() && o_iso_nl.candidates[0].text == "码表");
        fx2.config.enable_user_learning = true;
        let o_iso = fx2.decode_keys("mabc");
        assert!(o_iso.telemetry.stage2_top0_isolated_2char_w.is_some() && o_iso.telemetry.stage1_top1_text.as_deref() == Some("码表") && o_iso.telemetry.neural_escalated && o_iso.candidates[0].text == "马标");

        // 4. P1-4b confirmed >= 2 entity UNK exemption vs confirmations == 1 drop.
        let mut fx3 = TestFixture::mohu(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n我\t950000\twopd\n请\t900000\tqyyc\n晴\t200000\tqyoq\n跟\t800000\tgfzg\n打\t900000\tdasd\n", "",
            "U\t我\t-2.5\nU\t请\t-2.5\nU\t晴\t-7.5\nU\t跟\t-3.5\nU\t打\t-3.5\nB\t我请\t-0.8\nB\t请跟\t-0.6\nB\t跟打\t-0.8\nT\t请跟打\t-0.8\nW\t请跟\t2.6\nW\t跟打\t2.4\n",
        );
        fx3.set_nn_chars([fusion_params(1.0, 0.0, 50.0); 4], &['我', '请', '跟', '打'], &[('请', -30.0)]);
        fx3.lm.neural.as_mut().unwrap().override_fusion_params(Some(0.0), Some(0.0), Some(0.0));
        assert!(fx3.lm.neural.as_ref().unwrap().contains_unk_cjk("我晴跟打") && !fx3.lm.neural.as_ref().unwrap().contains_unk_cjk("我请跟打"));
        fx3.config.enable_user_learning = true;
        fx3.store.record_personal_entity(&k1, "晴跟打", Some(1.0));
        let u1 = fx3.decode_keys("woqygfda");
        assert_eq!((u1.telemetry.stage1_top1_text.as_deref(), u1.candidates[0].text.as_str()), (Some("我请跟打"), "我请跟打"));
        fx3.store = UserStore::open_in_memory().unwrap();
        for _ in 0..2 { fx3.store.record_personal_entity(&k1, "晴跟打", Some(0.5)); }
        let u2 = fx3.decode_keys("woqygfda");
        assert_eq!((u2.telemetry.stage1_top1_text.as_deref(), u2.candidates[0].text.as_str()), (Some("我请跟打"), "我晴跟打"));
    }

    #[test]
    fn test_multicode_entity_projection_safety_and_prefix_reuse_parity() {
        // Tiger dictionary with `茶` (lje/ljeh, 2-prefix lj), `夹` (hhb, 2-prefix hh),
        // `心` (hx), `卷` (hh), competing `落` (ljz), `家` (hhb), `新` (hx), `倦` (hh),
        // `班` (np explicit short, pnnw full -> stem2 pn), and `您` (jxy/jxyh, never jx).
        let dict_yaml = concat!(
            "...\n",
            "茶\t10000\tljeh\n",
            "茶\t10000\tlje\n",
            "落\t50000\tljzh\n",
            "落\t50000\tljz\n",
            "草\t60000\tlje\n",
            "夹\t10000\thhbh\n",
            "夹\t10000\thhb\n",
            "家\t60000\thhb\n",
            "心\t30000\thx\n",
            "新\t60000\thx\n",
            "卷\t10000\thh\n",
            "倦\t60000\thh\n",
            "吃\t80000\tchi\n",
            "班\t40000\tnp\tpn\n",
            "班\t40000\tpnnw\n",
            "盘\t80000\tnp\n",
            "你\t90000\tjx\n",
            "您\t50000\tjxyh\n",
        );
        let lm_tsv = concat!(
            "U\t茶\t-4.2\nU\t落\t-3.5\nU\t草\t-3.5\nU\t夹\t-4.2\nU\t家\t-3.5\n",
            "U\t心\t-4.0\nU\t新\t-3.5\nU\t卷\t-4.2\nU\t倦\t-3.5\nU\t吃\t-3.0\n",
            "U\t班\t-4.5\nU\t盘\t-3.2\nU\t你\t-2.5\nU\t您\t-4.0\n",
            "B\t草家\t-2.8\nB\t家新\t-2.8\nB\t新倦\t-2.8\nB\t落家\t-2.8\nB\t吃草\t-2.8\nB\t盘心\t-2.8\n",
        );
        let mut fx = TestFixture::parts(dict_yaml, "", lm_tsv);

        // Store confirmed personal entity under canonical 2-code `ljhhhxhh -> 茶夹心卷`.
        fx.store.record_personal_entity("ljhhhxhh", "茶夹心卷", Some(4.5));
        // Store stem2-keyed entity `pnhx -> 班心` (entered via 4-code `pnnw` + `hx`, queried via `np` + `hx`).
        fx.store.record_personal_entity("pnhx", "班心", Some(4.5));

        // 1. NOLEARN baseline: `ljehhbhxhh` stays on static LM winner `草家新倦`.
        fx.config.enable_user_learning = false;
        let out_nl = fx.decode_keys("ljehhbhxhh");
        assert_eq!(out_nl.candidates[0].text, "草家新倦");

        // 2. Learning enabled: standard 3/4-code `ljehhbhxhh` projects to 2-code entity `茶夹心卷` -> `#1`!
        fx.config.enable_user_learning = true;
        let out_std = fx.decode_keys("ljehhbhxhh");
        assert_eq!(out_std.candidates[0].text, "茶夹心卷");

        // 3. Embedded inside a longer standard-code sentence `chiljehhbhxhh` -> `吃茶夹心卷`!
        let out_long = fx.decode_keys("chiljehhbhxhh");
        assert_eq!(out_long.candidates[0].text, "吃茶夹心卷");

        // 4. Explicit 3-code for a DIFFERENT char (`ljz` = `落`, not `茶`): MUST NOT match `茶夹心卷`!
        let out_diff = fx.decode_keys("ljzhhbhxhh");
        assert!(out_diff.candidates.iter().all(|c| c.text != "茶夹心卷"));
        assert_eq!(out_diff.candidates[0].text, "落家新倦");

        // 5. Tiger multi-prefix bidirectional projection (`班: np / pnnw`):
        //    - `pnhx -> 班心` hit by `nphx` (short 2-code)
        //    - `nphx -> 班心` hit by `pnnwhx` (4-code)
        let out_stem = fx.decode_keys("nphx");
        assert_eq!(out_stem.candidates[0].text, "班心");
        fx.store.forget_habit_for_scheme("班心", Some(InputScheme::Tiger)).unwrap();
        fx.store.record_personal_entity("nphx", "班心", Some(4.5));
        let out_full4 = fx.decode_keys("pnnwhx");
        assert_eq!(out_full4.candidates[0].text, "班心");

        // 6. M6 red line: 2-code negative_feedback on `ljhhhxhh` does NOT bleed into 3-code `ljehhbhxhh`.
        let score_before_neg = fx.decode_keys("ljehhbhxhh").candidates[0].score;
        fx.store.record_paired_correction("ljhhhxhh", "茶夹心卷", "草家新倦");
        let score_after_neg = fx.decode_keys("ljehhbhxhh").candidates[0].score;
        assert!((score_before_neg - score_after_neg).abs() < 1e-9);

        // 7. PrefixReuse incremental key-by-key parity with cold decode.
        let mut inc_cache = IncrementalDecodeCache::new();
        let full_keys = "chiljehhbhxhh";
        let mut inc_out = None;
        for len in 1..=full_keys.len() {
            inc_out = Some(fx.decode(&[dual(&full_keys[..len])], Some(&mut inc_cache)));
        }
        let inc_out = inc_out.unwrap();
        let cold_out = fx.decode_keys(full_keys);
        let inc_top: Vec<(&str, i64)> = inc_out.candidates.iter().take(5).map(|c| (c.text.as_str(), (c.score * 1e6).round() as i64)).collect();
        let cold_top: Vec<(&str, i64)> = cold_out.candidates.iter().take(5).map(|c| (c.text.as_str(), (c.score * 1e6).round() as i64)).collect();
        assert_eq!(inc_top, cold_top);
    }

    #[test]
    fn test_embedded_draft_runner_up_in_long_sentences_and_guards() {
        let dict_yaml = concat!(
            "...\n",
            "昨\t90000\tzf\n",
            "天\t90000\ttj\n",
            "看\t90000\tkj\n",
            "了\t90000\tle\n",
            "起\t80000\tmz\n",
            "起\t80000\tmza\n",
            "奇\t10000\tmz\n",
            "奇\t10000\tmza\n",
            "淡\t80000\ttc\n",
            "蛋\t10000\ttc\n",
            "无\t80000\tqn\n",
            "物\t10000\tqn\n",
            "语\t80000\tsw\n",
            "雨\t10000\tsw\n",
            "马\t20000\tma\n",
            "码\t80000\tma\n",
            "标\t20000\tbc\n",
            "表\t80000\tbc\n",
            "他\t90000\tta\n",
            "塔\t70000\tta\n",
            "她\t20000\tta\n",
        );
        let lm_tsv = concat!(
            "U\t昨\t-3.0\nU\t天\t-3.0\nU\t看\t-3.0\nU\t了\t-2.5\n",
            "U\t起\t-3.2\nU\t奇\t-6.5\nU\t淡\t-3.2\nU\t蛋\t-6.5\n",
            "U\t无\t-3.2\nU\t物\t-6.5\nU\t语\t-3.2\nU\t雨\t-6.5\n",
            "U\t马\t-6.0\nU\t码\t-3.0\nU\t标\t-6.0\nU\t表\t-3.0\n",
            "U\t他\t-2.8\nU\t塔\t-3.2\nU\t她\t-6.0\n",
            "B\t昨天\t-1.5\nB\t天看\t-2.0\nB\t看了\t-1.5\n",
            "B\t了起\t-2.0\nB\t起淡\t-2.0\nB\t淡无\t-2.0\nB\t无语\t-1.5\n",
            "B\t了码\t-2.0\nB\t码表\t-1.5\nB\t他看\t-2.0\n",
            "W\t昨天\t2.5\nW\t看了\t2.5\nW\t无语\t2.5\nW\t码表\t2.5\n",
        );
        let mut fx = TestFixture::parts(dict_yaml, "", lm_tsv);
        fx.config.enable_user_learning = true;

        // Stage a 1-hit 4-char OOV draft `mztcqnsw -> 奇蛋物语`.
        fx.store.record_draft_or_promote_with_half_life_ticks("mztcqnsw", "奇蛋物语", Some(2.5), tiger_store::DEFAULT_HABIT_HALF_LIFE_TICKS);
        assert!(fx.store.has_active_draft_phrase("mztcqnsw", "奇蛋物语"));

        // 1. Long sentence (2-code): `#1` stays `昨天看了起淡无语`, `#2` surfaces `昨天看了奇蛋物语` strictly `< #1`.
        let out_2c = fx.decode_keys("zftjkjlemztcqnsw");
        assert_eq!(out_2c.candidates[0].text, "昨天看了起淡无语");
        assert_eq!(out_2c.candidates[1].text, "昨天看了奇蛋物语");
        assert!(out_2c.candidates[1].score < out_2c.candidates[0].score);
        assert!(!out_2c.candidates[1].is_regime_fallback);
        assert!(!out_2c.candidates[1].diff_ranges.is_empty());
        for w in out_2c.candidates.windows(2) {
            assert!(w[0].score >= w[1].score, "scores must be monotonically non-increasing: {} < {}", w[0].score, w[1].score);
        }

        // 2. Mixed 3-code inside long sentence (`mza` for `起/奇` + `tcqnsw`): also surfaces at `#2` strictly `< #1`!
        let out_mix = fx.decode_keys("zftjkjlemzatcqnsw");
        assert_eq!(out_mix.candidates[0].text, "昨天看了起淡无语");
        assert_eq!(out_mix.candidates[1].text, "昨天看了奇蛋物语");
        assert!(out_mix.candidates[1].score < out_mix.candidates[0].score);

        // 3. PrefixReuse incremental key-by-key parity with cold decode.
        let mut inc_cache = IncrementalDecodeCache::new();
        let long_keys = "zftjkjlemztcqnsw";
        let mut inc_out = None;
        for len in 1..=long_keys.len() {
            inc_out = Some(fx.decode(&[dual(&long_keys[..len])], Some(&mut inc_cache)));
        }
        let inc_out = inc_out.unwrap();
        let inc_top: Vec<(&str, i64)> = inc_out.candidates.iter().take(5).map(|c| (c.text.as_str(), (c.score * 1e6).round() as i64)).collect();
        let cold_top: Vec<(&str, i64)> = out_2c.candidates.iter().take(5).map(|c| (c.text.as_str(), (c.score * 1e6).round() as i64)).collect();
        assert_eq!(inc_top, cold_top);

        // 4. NOLEARN disables embedded draft runner-up.
        fx.config.enable_user_learning = false;
        let out_nl = fx.decode_keys("zftjkjlemztcqnsw");
        assert!(out_nl.candidates.iter().all(|c| c.text != "昨天看了奇蛋物语"));
        fx.config.enable_user_learning = true;

        // 5. Guard: 2-char draft (`mabc -> 马标`) is NEVER surfaced in long sentences.
        fx.store.record_draft_or_promote_with_half_life_ticks("mabc", "马标", Some(2.5), tiger_store::DEFAULT_HABIT_HALF_LIFE_TICKS);
        let out_2char = fx.decode_keys("zftjkjlemabc");
        assert_eq!(out_2char.candidates[0].text, "昨天看了码表");
        assert!(out_2char.candidates.get(1).is_none_or(|c| c.text != "昨天看了马标"));

        // 6. Guard: symmetry-only diff (`他看了` -> `她看了`) is NOT promoted to `#2` over `昨塔看了`.
        fx.store.record_draft_or_promote_with_half_life_ticks("takjle", "她看了", Some(2.5), tiger_store::DEFAULT_HABIT_HALF_LIFE_TICKS);
        let out_sym = fx.decode_keys("zftakjle");
        assert_eq!(out_sym.candidates[0].text, "昨他看了");
        assert_eq!(out_sym.candidates[1].text, "昨塔看了");

        // 7. Guard: Hide suppresses the embedded draft cleanly.
        fx.store.hide_candidate(InputScheme::Tiger, Some("mztcqnsw"), "奇蛋物语").unwrap();
        let out_hidden = fx.decode_keys("zftjkjlemztcqnsw");
        assert!(out_hidden.candidates.iter().all(|c| c.text != "昨天看了奇蛋物语"));
        fx.store.unhide_candidate(InputScheme::Tiger, Some("mztcqnsw"), "奇蛋物语").unwrap();

        // 8. P1-1 Guard: Hiding original `#1` (`昨天看了起淡无语`) MUST NEVER allow the synthesized
        //    1-hit embedded draft (`is_synthetic_draft = true`) to slide into `#1`; a surviving
        //    non-hidden candidate takes `#1`, and `Pin` at `#2` strictly outranks the draft (`Pin > Draft`).
        // Re-stage draft after step 7's Hide (Hide purges matching drafts per never-resurrect).
        fx.store.record_draft_or_promote_with_half_life_ticks("mztcqnsw", "奇蛋物语", Some(2.5), tiger_store::DEFAULT_HABIT_HALF_LIFE_TICKS);
        fx.store.hide_candidate(InputScheme::Tiger, Some("zftjkjlemztcqnsw"), "昨天看了起淡无语").unwrap();
        let out_hide_top1 = fx.decode_keys("zftjkjlemztcqnsw");
        assert!(out_hide_top1.candidates.iter().all(|c| c.text != "昨天看了起淡无语"));
        assert!(!out_hide_top1.candidates.is_empty());
        assert_ne!(out_hide_top1.candidates[0].text, "昨天看了奇蛋物语");
        assert!(!out_hide_top1.candidates[0].is_synthetic_draft, "1-hit synthetic draft must never slide to #1 when #1 is hidden");
        assert_eq!(out_hide_top1.candidates[1].text, "昨天看了奇蛋物语");
        assert!(out_hide_top1.candidates[1].score < out_hide_top1.candidates[0].score);

        // Pin at slot #2 strictly preserves `Pin > Draft`.
        fx.store.pin_candidate_at(InputScheme::Tiger, "zftjkjlemztcqnsw", "昨天看了固顶词组", 2).unwrap();
        let out_pin2 = fx.decode_keys("zftjkjlemztcqnsw");
        assert!(!out_pin2.candidates[0].is_synthetic_draft);
        assert_eq!(out_pin2.candidates[1].text, "昨天看了固顶词组");
        assert_eq!(out_pin2.candidates[2].text, "昨天看了奇蛋物语");
    }

    #[test]
    fn test_mohu_splittable_p4_restraint_prefix_parity_and_amend_two_code_preservation() {
        let yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "我\t2000000\twotu\n",
            "要\t1500000\tykvb\n",
            "把\t1200000\tbaft\n",
            "八\t900000\tbahb\n",
            "候\t800000\thbjg\n",
            "个\t1400000\tgejm\n",
            "稀\t50000\txizx\n",
            "罕\t1\tzxaa\n",
            "罕\t500000\thjao\n",
        );
        let lm_tsv = concat!(
            "U\t我\t-4.5\nU\t要\t-5.0\nU\t把\t-5.2\nU\t八\t-5.4\n",
            "U\t候\t-6.0\nU\t个\t-4.8\nU\t稀\t-7.0\n",
            "B\t我要\t-1.8\nB\t要八\t-2.4\nB\t八个\t-1.5\nB\t要把\t-2.0\n",
            "B\t把候\t-4.2\nB\t候个\t-5.5\nB\t我把\t-2.5\nB\t候我\t-4.0\n",
            "W\t八个\t2.4\n",
        );
        let fx = TestFixture::mohu(yaml, "", lm_tsv);
        let tiger_fx = TestFixture::new();

        // 1. Splittable 4-code detection honors active non-cruise 2-code mask and is false on Tiger.
        assert!(mohu_is_splittable_4code(&fx.dict, "bahb"));
        assert!(!mohu_is_splittable_4code(&fx.dict, "xizx"), "zx is cruise_only_prefix only");
        assert!(!mohu_is_splittable_4code(&fx.dict, "baqq"));
        assert!(!mohu_is_splittable_4code(&tiger_fx.dict, "jrjr"));

        // 2. Channel tier delta: isolated 4-code keeps positive bonus; sentence-context splittable P4
        //    receives restrained penalty while unsplittable P4 keeps positive bonus.
        let (td_iso_3g, _) = compute_zh_char_channel('八', SpanKind::Primary4, true, false, 1, 4, 4, false, false, InputScheme::MohuZrm, 0.0, false, &fx.lm, &fx.config);
        let (td_iso_5g, _) = compute_zh_char_channel('八', SpanKind::Primary4, true, false, 1, 4, 4, true, false, InputScheme::MohuZrm, 0.0, false, &fx.lm, &fx.config);
        let (td_spl_3g, _) = compute_zh_char_channel('八', SpanKind::Primary4, true, false, 1, 4, 8, false, false, InputScheme::MohuZrm, 0.0, true, &fx.lm, &fx.config);
        let (td_spl_5g, _) = compute_zh_char_channel('八', SpanKind::Primary4, true, false, 1, 4, 8, true, false, InputScheme::MohuZrm, 0.0, true, &fx.lm, &fx.config);
        assert!((td_iso_3g - 0.95).abs() < 1e-12 && (td_iso_5g - 0.35).abs() < 1e-12);
        assert!((td_spl_3g - (-0.80)).abs() < 1e-12 && (td_spl_5g - (-0.55)).abs() < 1e-12);

        // 3. `mohu_regime_score` does not double-strip negative splittable P4, and aligns 3g delta_rew.
        let sm4 = SpanMeta { raw_start: 0, raw_end: 4, matched_word_w: 0.0, matched_order: 1, hist_depth: 0, is_explicit_short: true };
        let spl_h = BeamHyp {
            score: -10.0, pure_lm1_score: -10.0, rendered: "八".into(),
            spans: vec![mk_span("bahb", "八", SpanKind::Primary4, -0.55)],
            span_meta: vec![sm4], ..BeamHyp::default()
        };
        assert!((mohu_regime_score(&spl_h, &fx.dict, 8, true) - (-10.0 + 1.45)).abs() < 1e-12);
        assert!((mohu_regime_score(&spl_h, &fx.dict, 8, false) - (-10.0 + 2.00)).abs() < 1e-12);
        assert!((mohu_regime_score(&spl_h, &fx.dict, 4, true) - (-10.0 - 0.35 + 1.45)).abs() < 1e-12);
        assert!((mohu_regime_score(&spl_h, &fx.dict, 4, false) - (-10.0 - 0.95 + 0.85)).abs() < 1e-12);

        // 4. Isolated 4-code `bahb -> 八` and deliberate mid-sentence `woykbahbge -> 我要八个` remain intact.
        assert_eq!(fx.decode_keys("bahb").candidates[0].text, "八");
        assert_eq!(fx.decode_keys("woykbahbge").candidates[0].text, "我要八个");

        // 5. Incremental prefix cache parity across the `total_keys = 4 <-> 6` boundary (append & backspace).
        check_inc_parity(&fx, "bahbgewo", [2, 3, 4, 5, 6, 7, 8, 6, 5, 4, 5, 6]);

        // 6. Smart Amend `preserve_two_code_regime` on a pinned 2-code span keeps MohuZrm in 2-code regime
        //    instead of letting Pass 1 swallow `ba+hb` into `bahb(八)`.
        let c_pin = SpanAuxConstraint {
            raw_start: 0, raw_end: 2,
            kind: ConstraintKind::ExactSurface { surface: "我".into() },
            preserve_two_code_regime: true,
        };
        let extras = ExtraScoringContext {
            compound2_override: fx.comp2.as_ref(),
            amend_constraints: &[c_pin],
            ..Default::default()
        };
        let amended = fx.decode_ext(&[dual("wobahbge")], "", PackOverlay::empty_ref(), 0, &extras, None);
        assert_eq!(amended.candidates[0].text, "我把候个");
        assert_eq!(amended.candidates[0].spans.len(), 4);
    }
}
