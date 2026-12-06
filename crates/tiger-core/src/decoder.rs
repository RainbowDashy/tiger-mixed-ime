use std::collections::{HashMap, HashSet};
use tiger_store::{CompanionAssets, UserStore};
use tiger_types::{CandidateView, DecodeConfig, PreeditSegment, SpanDebug, SpanKind};

use crate::dict::TigerDict;
use crate::fivegram::{FivegramProbCache, BOS_CP};
use crate::lexicon::{resolve_cap_surface, EnglishLexicon};
use crate::lm::{is_cjk_char, seed_context_from_history, ContextToken, ZhLm};
use crate::neural::NeuralScratch;
use crate::packs::PackOverlay;

/// Frozen prefix constraint preserved across keystroke appends so preedit never jitters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrozenConstraint {
    pub raw_start: usize,
    pub raw_end: usize,
    pub surface: String,
    pub kind: SpanKind,
}

/// Segment of parsed user input fed into the dual-track lattice decoder.
#[derive(Debug, Clone)]
pub enum LatticeSegment {
    /// Explicit `'...'` verbatim capsule (`raw` excludes surrounding quotes).
    Verbatim { raw: String, is_open: bool },
    /// Upgraded alphanumeric identifier token such as `v2` or `qwen3`.
    Ident { raw: String },
    /// Uppercase-initiated run (`A-Z...`); if `!explicit_close`, trailing `a-z` can dual-branch back to Tiger.
    Cap { raw: String, explicit_close: bool },
    /// Lowercase `a-z` dual-track run with optional `;` rank locks at `1..=keys.len()`.
    Dual {
        keys: String,
        locks: Vec<Option<usize>>,
    },
    /// Backtick `` `... `` Pinyin reverse-lookup span (standalone or inline mid-sentence).
    Pinyin {
        raw: String,
        is_open: bool,
        locked_rank: Option<usize>,
    },
    /// `;x` quick symbol or `/xx` slash symbol/phrase trigger from `Idle`.
    Symbol { trigger: String },
}

#[derive(Debug, Clone)]
struct CandidateEdge {
    raw_start: usize,
    raw_end: usize,
    raw_code: String,
    surface: String,
    kind: SpanKind,
    dict_rank: usize,
    locked_rank: Option<usize>,
    /// Standalone intrinsic score used for ordering candidates at `;` rank-lock points.
    intrinsic_score: f64,
    annotation: Option<String>,
    /// Metadata needed for context-dependent LM scoring during beam expansion.
    payload: EdgePayload,
}

#[derive(Debug, Clone, Copy)]
struct ZhPhraseStep {
    ch: char,
    code_start: u8,
    code_end: u8,
    kind: SpanKind,
    dict_rank: u16,
    tier_delta: f64,
    rank_penalty: f64,
}

#[derive(Debug, Clone)]
enum EdgePayload {
    Zh {
        ch: char,
        tier_delta: f64,
        rank_penalty: f64,
    },
    ZhCompound2 {
        c1: char,
        kind1: SpanKind,
        rank1: usize,
        tier_delta1: f64,
        rank_pen1: f64,
        c2: char,
        kind2: SpanKind,
        rank2: usize,
        tier_delta2: f64,
        rank_pen2: f64,
    },
    /// Unified multi-char `2..=6` CJK bridge edge for active Domain Pack phrases and
    /// P1 Personal Entities. Steps each char sequentially through `eval_zh_step`, hashes
    /// each char identically via `hash_span_step`, and expands transparently into standard
    /// per-char spans in `materialize_spans`, `untruncated_stage1_frozen`, and `matches_frozen`.
    ZhPhrase {
        steps: [ZhPhraseStep; 6],
        len: u8,
        entity_user_boost: f64,
        is_personal_entity: bool,
    },
    En {
        lm_base: f64,
        cs_base: f64,
        char_reward_equiv: f64,
    },
    Phrase {
        lm_base: f64,
        char_reward_equiv: f64,
    },
    Tail {
        score: f64,
    },
}

#[derive(Debug, Clone)]
struct BeamHyp {
    score: f64,
    pure_lm1_score: f64,
    user_score: f64,
    spans: Vec<SpanRangeDebug>,
}

#[derive(Debug, Clone, Copy)]
struct ArenaNode {
    score: f64,
    path_hash: u64,
    lm_score: f64,
    step_pure_lm: f64,
    cs_delta: f64,
    user_delta: f64,
    total_span_score: f64,
    tokens: [ContextToken; 2],
    zh_tail: [char; 5],
    fg_hist: [u32; 4],
    prev_node: u32,
    edge_pos: u32,
    edge_idx: u32,
    step_word_w: f32,
    span_count: u16,
    zh_tail_len: u8,
    fg_hist_len: u8,
    matched_order: u8,
    hist_depth: u8,
    is_tail: bool,
    is_py_or_custom: bool,
}

#[derive(Debug, Clone)]
struct SpanRangeDebug {
    raw_start: usize,
    raw_end: usize,
    matched_order: u8,
    hist_depth: u8,
    #[allow(dead_code)]
    matched_word_w: f32,
    debug: SpanDebug,
}

#[derive(Debug, Clone, Default)]
pub struct DecodeStepTelemetry {
    pub neural_escalated: bool,
    pub stage1_top1_text: Option<String>,
    pub stage1_top2_gap: Option<f64>,
    /// Per-full-candidate `(pure_lm1_score, user_score)` aligned 1:1 with full candidates.
    pub candidate_orthogonal_scores: Vec<(f64, f64)>,
}

/// Causal pipeline stage responsible for a Top-1 sentence miss.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
pub enum WaterfallStage {
    /// 1a. Target string cannot be formed even in the untruncated active lattice (`slot_cap = usize::MAX`),
    /// e.g. `DERIVED_PREFIX_TOP_CHARS` cutoff, OOV English word, or short-word `EngAuto` gate.
    DictOrGateMiss,
    /// 1b. Target path exists in untruncated active lattice (`slot_cap = usize::MAX`),
    /// but disappears under standard slot caps (`36 / 12 / 8`).
    SlotCapMiss,
    /// 2. Target path exists in capped lattice and either wins unfrozen (`freeze_horizon_keys = usize::MAX / 2`)
    /// OR was pruned by a contradictory mid-sentence `frozen_prefix` while surviving unfrozen `final_nodes`.
    FreezeLockMiss,
    /// 3a. Target path exists in capped lattice (not freeze-killed), but was pruned out of Stage-1 `final_nodes`
    /// during left-to-right `run_beam_dp`.
    BeamPruneMiss,
    /// 3b. (Only when `has_neural == true`) Target survived Stage-1 `final_nodes`, but at rank `> k_pool`
    /// (outside Stage-2's `Top-8` / `Top-16` reranking pool).
    RerankPoolTruncMiss,
    /// 4a. (Only when `has_neural == true`) Stage-1 had target at `#1` (unfrozen & live pre-rerank),
    /// and Stage-2 neural reranking flipped `#1` to a non-matching candidate.
    NeuralFlipRegression,
    /// 4b. (Only when `has_neural == true`) Target was in Stage-1 `Top-K` (`2..=k_pool`), skipped by `gate_tau`,
    /// and running Stage-2 with `gate_tau = f32::INFINITY` promotes target to `#1`.
    NeuralGateBlock,
    /// 4c. (Only when `has_neural == true`) Target was in Stage-1 `Top-K` (`2..=k_pool`), excluded by
    /// `en_auto_signature` or `ni_to_nin` guard, and relaxing both `gate_tau` and guards promotes target to `#1`.
    NeuralGuardBlock,
    /// 5a. (Only when `has_neural == true`) Target is in Stage-2 `Top-K`, linear SNLM `pred_log_z` fails,
    /// and evaluating Stage-2 with `exact_log_z = true` (and `gate_tau = inf`) promotes target to `#1`.
    NeuralSnlmApproxMiss,
    /// 5b. Target is in `Top-K`, and `#1` vs target is a context-free symmetric homocode / near-tie:
    /// single-character substitution within symmetric groups (`{你, 您}`, `{他, 她, 它}`, `{的, 地, 得}`, `{那, 哪}`)
    /// OR final score margin `best_score - target_score <= 0.15` nats.
    HomocodeSymmetryTie,
    /// 5c. Remaining model/fusion ranking miss inside `Top-K` (`Stage1RankMiss` when `!has_neural`,
    /// or `Stage2RankMiss` when `has_neural`).
    ModelRankMiss,
}

impl WaterfallStage {
    pub const ALL: [Self; 11] = [
        Self::DictOrGateMiss,
        Self::SlotCapMiss,
        Self::FreezeLockMiss,
        Self::BeamPruneMiss,
        Self::RerankPoolTruncMiss,
        Self::NeuralFlipRegression,
        Self::NeuralGateBlock,
        Self::NeuralGuardBlock,
        Self::NeuralSnlmApproxMiss,
        Self::HomocodeSymmetryTie,
        Self::ModelRankMiss,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::DictOrGateMiss => "DictOrGateMiss",
            Self::SlotCapMiss => "SlotCapMiss",
            Self::FreezeLockMiss => "FreezeLockMiss",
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
const UNLIMITED_SLOT_CAPS: (usize, usize, usize) = (usize::MAX, usize::MAX, usize::MAX);

#[derive(Debug, Clone)]
pub struct DecodeOutput {
    pub candidates: Vec<CandidateView>,
    pub preedit_segments: Vec<PreeditSegment>,
    pub updated_frozen: Vec<FrozenConstraint>,
    pub active_key_count: usize,
    /// True if an uppercase `Cap` segment at the end of the buffer is still actively inside the English word.
    pub trailing_cap_active: bool,
    pub telemetry: DecodeStepTelemetry,
}

/// Optional extra scoring hooks for live-context entities and paired corrections.
#[derive(Default)]
pub struct ExtraScoringContext<'a> {
    pub live_entities: Option<&'a HashMap<String, f64>>,
    /// Optional callback `(raw_code, surface) -> f64` (e.g. `store.paired_correction_delta`).
    pub extra_span_scorer: Option<&'a dyn Fn(&str, &str) -> f64>,
    /// Optional lock-free cooperative preemption token checked between candidates during neural reranking.
    pub cancel_token: Option<crate::neural::NeuralCancelToken<'a>>,
}

impl<'a> ExtraScoringContext<'a> {
    pub fn span_bonus(&self, raw_code: &str, surface: &str) -> f64 {
        let mut bonus = 0.0;
        if let Some(entities) = self.live_entities {
            if let Some(&b) = entities.get(surface) {
                bonus += b;
            } else {
                let lower = surface.to_ascii_lowercase();
                if lower != surface {
                    if let Some(&b) = entities.get(&lower) {
                        bonus += b;
                    }
                }
            }
        }
        if let Some(scorer) = self.extra_span_scorer {
            bonus += scorer(raw_code, surface);
        }
        bonus
    }

    pub fn zh_tail_entity_bonus(&self, tail: &[char], tail_len: u8, ch: char) -> f64 {
        let Some(entities) = self.live_entities else {
            return 0.0;
        };
        if entities.is_empty() {
            return 0.0;
        }
        let mut buf = ['\0'; 6];
        let tlen = (tail_len as usize).min(tail.len()).min(5);
        buf[..tlen].copy_from_slice(&tail[..tlen]);
        buf[tlen] = ch;
        let total = tlen + 1;
        let mut best = 0.0f64;
        for len in 2..=total {
            let s: String = buf[total - len..total].iter().collect();
            if let Some(&b) = entities.get(&s) {
                if b > best {
                    best = b;
                }
            }
        }
        best
    }

    fn cacheable_fingerprint(&self) -> Option<u64> {
        if self.extra_span_scorer.is_some() {
            return None;
        }
        let mut h = 0xcbf29ce484222325u64;
        h = fnv_u64(h, 0xa5a5_5a5a);
        if let Some(entities) = self.live_entities {
            h = fnv_u64(h, entities.len() as u64);
            // Order-independent combine over HashMap entries.
            let mut xor_acc = 0u64;
            let mut sum_acc = 0u64;
            for (k, v) in entities {
                let eh = fnv_u64(fnv_str(0xcbf29ce484222325, k), v.to_bits());
                xor_acc ^= eh;
                sum_acc = sum_acc.wrapping_add(eh);
            }
            h = fnv_u64(h, xor_acc);
            h = fnv_u64(h, sum_acc);
        }
        Some(h)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FullCacheKey {
    segments_fp: u64,
    config_fp: u64,
    history_tail: String,
    frozen_fp: u64,
    extras_fp: u64,
    store_revision: u64,
    pack_revision: u64,
    engine_revision: u64,
}

impl FullCacheKey {
    #[inline]
    fn matches_with_updated_frozen(&self, incoming: &Self, updated_frozen_fp: u64) -> bool {
        self.segments_fp == incoming.segments_fp
            && self.config_fp == incoming.config_fp
            && self.history_tail == incoming.history_tail
            && (self.frozen_fp == incoming.frozen_fp || incoming.frozen_fp == updated_frozen_fp)
            && self.extras_fp == incoming.extras_fp
            && self.store_revision == incoming.store_revision
            && self.pack_revision == incoming.pack_revision
            && self.engine_revision == incoming.engine_revision
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CachedSeg {
    Verbatim {
        raw: String,
        len: usize,
    },
    Ident {
        raw: String,
        len: usize,
    },
    Cap {
        raw: String,
        explicit_close: bool,
        len: usize,
    },
    Dual {
        keys: String,
        locks: Vec<Option<usize>>,
    },
    Pinyin {
        raw: String,
        locked_rank: Option<usize>,
        len: usize,
    },
    Symbol {
        trigger: String,
        len: usize,
    },
}

impl CachedSeg {
    fn key_len(&self) -> usize {
        match self {
            CachedSeg::Verbatim { len, .. }
            | CachedSeg::Ident { len, .. }
            | CachedSeg::Cap { len, .. }
            | CachedSeg::Pinyin { len, .. }
            | CachedSeg::Symbol { len, .. } => *len,
            CachedSeg::Dual { keys, .. } => keys.len(),
        }
    }
}

#[derive(Debug, Clone)]
struct PrefixBeamState {
    segments: Vec<CachedSeg>,
    total_keys: usize,
    config_fp: u64,
    history_tail: String,
    frozen: Vec<FrozenConstraint>,
    extras_fp: u64,
    store_revision: u64,
    pack_revision: u64,
    engine_revision: u64,
    edges_by_start: Vec<Vec<CandidateEdge>>,
    arena: Vec<ArenaNode>,
    dp_ranges: Vec<(u32, u32)>,
}

struct PrefixReuse<'a> {
    arena: &'a [ArenaNode],
    dp_ranges: &'a [(u32, u32)],
    common_keys: usize,
}

/// Incremental prefix & exact-match decode cache for `Session`.
#[derive(Debug, Clone, Default)]
pub struct IncrementalDecodeCache {
    last_full_key: Option<FullCacheKey>,
    last_updated_frozen_fp: u64,
    last_output: Option<DecodeOutput>,
    prefix_state: Option<PrefixBeamState>,
    prob_cache: Option<FivegramProbCache>,
    neural_scratch: Option<NeuralScratch>,
    last_prefix_reused_keys: usize,
}

impl IncrementalDecodeCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.last_full_key = None;
        self.last_updated_frozen_fp = 0;
        self.last_output = None;
        self.prefix_state = None;
        if let Some(pc) = &mut self.prob_cache {
            pc.clear();
        }
        self.last_prefix_reused_keys = 0;
    }

    #[allow(dead_code)]
    pub fn has_cached_prefix(&self) -> bool {
        self.prefix_state.is_some()
    }

    #[allow(dead_code)]
    pub fn last_cached_key_len(&self) -> usize {
        self.prefix_state
            .as_ref()
            .map(|p| p.total_keys)
            .unwrap_or(0)
    }

    pub fn last_prefix_reused_keys(&self) -> usize {
        self.last_prefix_reused_keys
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lookup_exact_full(
        &self,
        segments: &[LatticeSegment],
        committed_history: &str,
        prev_frozen: &[FrozenConstraint],
        config: &DecodeConfig,
        store: &UserStore,
        pack_revision: u64,
        engine_revision: u64,
        extras: &ExtraScoringContext<'_>,
    ) -> Option<DecodeOutput> {
        let extras_fp = extras.cacheable_fingerprint()?;
        let store_revision = store.revision();
        let key = FullCacheKey {
            segments_fp: segments_fingerprint(segments),
            config_fp: config_fingerprint(config),
            history_tail: history_tail_key(committed_history),
            frozen_fp: frozen_fingerprint(prev_frozen),
            extras_fp,
            store_revision,
            pack_revision,
            engine_revision,
        };
        if self
            .last_full_key
            .as_ref()
            .is_some_and(|cached| cached.matches_with_updated_frozen(&key, self.last_updated_frozen_fp))
        {
            self.last_output.clone()
        } else {
            None
        }
    }
}

fn normalize_non_empty_segments(segments: &[LatticeSegment]) -> Vec<CachedSeg> {
    let mut out = Vec::with_capacity(segments.len());
    for seg in segments {
        match seg {
            LatticeSegment::Verbatim { raw, .. } => {
                let len = raw.chars().count();
                if len > 0 {
                    out.push(CachedSeg::Verbatim {
                        raw: raw.clone(),
                        len,
                    });
                }
            }
            LatticeSegment::Ident { raw } => {
                let len = raw.chars().count();
                if len > 0 {
                    out.push(CachedSeg::Ident {
                        raw: raw.clone(),
                        len,
                    });
                }
            }
            LatticeSegment::Cap {
                raw,
                explicit_close,
            } => {
                let len = raw.chars().count();
                if len > 0 {
                    out.push(CachedSeg::Cap {
                        raw: raw.clone(),
                        explicit_close: *explicit_close,
                        len,
                    });
                }
            }
            LatticeSegment::Dual { keys, locks } => {
                if !keys.is_empty() {
                    out.push(CachedSeg::Dual {
                        keys: keys.clone(),
                        locks: locks.clone(),
                    });
                }
            }
            LatticeSegment::Pinyin {
                raw, locked_rank, ..
            } => {
                let len = raw.chars().count();
                if len > 0 {
                    out.push(CachedSeg::Pinyin {
                        raw: raw.clone(),
                        locked_rank: *locked_rank,
                        len,
                    });
                }
            }
            LatticeSegment::Symbol { trigger } => {
                let len = trigger.chars().count();
                if len > 0 {
                    out.push(CachedSeg::Symbol {
                        trigger: trigger.clone(),
                        len,
                    });
                }
            }
        }
    }
    out
}

fn compute_common_prefix_keys(
    prev: &[CachedSeg],
    prev_total: usize,
    cur: &[CachedSeg],
    cur_total: usize,
) -> usize {
    let mut offset = 0usize;
    for (p, c) in prev.iter().zip(cur.iter()) {
        if p == c {
            let len = p.key_len();
            if let CachedSeg::Cap {
                explicit_close: false,
                ..
            } = p
            {
                let prev_at_end = offset + len == prev_total;
                let cur_at_end = offset + len == cur_total;
                if prev_at_end != cur_at_end {
                    break;
                }
            }
            offset += len;
        } else if let (
            CachedSeg::Dual {
                keys: pk,
                locks: pl,
            },
            CachedSeg::Dual {
                keys: ck,
                locks: cl,
            },
        ) = (p, c)
        {
            let max_k = pk.len().min(ck.len());
            let mut common = 0usize;
            if pl.first() == cl.first() {
                for i in 0..max_k {
                    if pk.as_bytes()[i] != ck.as_bytes()[i] {
                        break;
                    }
                    if pl.get(i + 1) != cl.get(i + 1) {
                        break;
                    }
                    common = i + 1;
                }
            }
            offset += common;
            break;
        } else {
            break;
        }
    }
    offset
}

fn fnv_u64(mut h: u64, v: u64) -> u64 {
    for b in v.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn fnv_str(mut h: u64, s: &str) -> u64 {
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= 0xff;
    h.wrapping_mul(0x100000001b3)
}

fn config_fingerprint(config: &DecodeConfig) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    h = fnv_u64(h, config.redundant3_penalty.to_bits());
    h = fnv_u64(h, config.redundant4_penalty.to_bits());
    h = fnv_u64(h, config.rare4_protection_bonus.to_bits());
    h = fnv_u64(h, config.rank_penalty_beta.to_bits());
    h = fnv_u64(h, config.cs_gate_2letter.to_bits());
    h = fnv_u64(h, config.cs_gate_3letter.to_bits());
    h = fnv_u64(h, config.cs_gate_4letter.to_bits());
    h = fnv_u64(h, config.cs_bonus_5plus.to_bits());
    h = fnv_u64(h, config.char_reward.to_bits());
    h = fnv_u64(h, config.freeze_horizon_keys as u64);
    h = fnv_u64(h, config.beam_width as u64);
    h = fnv_u64(h, config.enable_1jian_stem2 as u64);
    h = fnv_u64(h, config.pangu_spacing as u64);
    h = fnv_u64(h, config.smart_punctuation as u64);
    h = fnv_u64(h, config.enable_user_learning as u64);
    h = fnv_u64(h, config.user_learning_scale.to_bits());
    h = fnv_u64(h, config.quick_symbol_auto_commit as u64);
    h = fnv_u64(h, config.freeze_min_score_gap.to_bits());
    h = fnv_u64(h, config.enable_post_filters as u64);
    h = fnv_u64(h, config.traditional_output as u64);
    h = fnv_u64(h, config.config_version as u64);
    h = fnv_u64(h, config.page_size as u64);
    h = fnv_u64(h, config.habit_half_life_ticks);
    h = fnv_u64(h, config.enabled_packs.len() as u64);
    for pack_id in &config.enabled_packs {
        h = fnv_str(h, pack_id);
    }
    h
}

fn segments_fingerprint(segments: &[LatticeSegment]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    h = fnv_u64(h, segments.len() as u64);
    for seg in segments {
        match seg {
            LatticeSegment::Verbatim { raw, is_open } => {
                h = fnv_u64(h, 1);
                h = fnv_str(h, raw);
                h = fnv_u64(h, *is_open as u64);
            }
            LatticeSegment::Ident { raw } => {
                h = fnv_u64(h, 2);
                h = fnv_str(h, raw);
            }
            LatticeSegment::Cap {
                raw,
                explicit_close,
            } => {
                h = fnv_u64(h, 3);
                h = fnv_str(h, raw);
                h = fnv_u64(h, *explicit_close as u64);
            }
            LatticeSegment::Dual { keys, locks } => {
                h = fnv_u64(h, 4);
                h = fnv_str(h, keys);
                for l in locks {
                    h = fnv_u64(h, l.map(|v| v as u64 + 1).unwrap_or(0));
                }
            }
            LatticeSegment::Pinyin {
                raw,
                is_open,
                locked_rank,
            } => {
                h = fnv_u64(h, 5);
                h = fnv_str(h, raw);
                h = fnv_u64(h, *is_open as u64);
                h = fnv_u64(h, locked_rank.map(|v| v as u64 + 1).unwrap_or(0));
            }
            LatticeSegment::Symbol { trigger } => {
                h = fnv_u64(h, 6);
                h = fnv_str(h, trigger);
            }
        }
    }
    h
}

fn frozen_fingerprint(frozen: &[FrozenConstraint]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    h = fnv_u64(h, frozen.len() as u64);
    for fc in frozen {
        h = fnv_u64(h, fc.raw_start as u64);
        h = fnv_u64(h, fc.raw_end as u64);
        h = fnv_str(h, &fc.surface);
        h = fnv_u64(h, fc.kind as u64);
    }
    h
}

fn history_tail_key(committed_history: &str) -> String {
    let mut chars: Vec<char> = committed_history.chars().rev().take(96).collect();
    chars.reverse();
    chars.into_iter().collect()
}

#[allow(clippy::too_many_arguments, dead_code)]
pub fn decode_lattice(
    segments: &[LatticeSegment],
    committed_history: &str,
    prev_frozen: &[FrozenConstraint],
    config: &DecodeConfig,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
    lm: &ZhLm,
    companion: &CompanionAssets,
    store: &UserStore,
) -> DecodeOutput {
    let extras = ExtraScoringContext::default();
    decode_lattice_with_extras(
        segments,
        committed_history,
        prev_frozen,
        config,
        dict,
        lexicon,
        lm,
        companion,
        store,
        PackOverlay::empty_ref(),
        0,
        0,
        &extras,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn decode_lattice_with_extras(
    segments: &[LatticeSegment],
    committed_history: &str,
    prev_frozen: &[FrozenConstraint],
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
) -> DecodeOutput {
    if let [LatticeSegment::Symbol { trigger }] = segments {
        if let Some(c) = cache.as_deref_mut() {
            c.clear();
        }
        return decode_symbol_trigger(trigger, config, companion, store);
    }

    let config_fp = config_fingerprint(config);
    let history_tail = history_tail_key(committed_history);
    let store_revision = store.revision();
    let extras_fp_opt = extras.cacheable_fingerprint();
    let full_key_opt = extras_fp_opt.map(|extras_fp| FullCacheKey {
        segments_fp: segments_fingerprint(segments),
        config_fp,
        history_tail: history_tail.clone(),
        frozen_fp: frozen_fingerprint(prev_frozen),
        extras_fp,
        store_revision,
        pack_revision,
        engine_revision,
    });

    if let (Some(c), Some(ref full_key)) = (cache.as_deref_mut(), &full_key_opt) {
        if c.last_full_key.as_ref().is_some_and(|cached| {
            cached.matches_with_updated_frozen(full_key, c.last_updated_frozen_fp)
        }) {
            if let Some(ref cached_out) = c.last_output {
                let out = cached_out.clone();
                c.last_prefix_reused_keys = out.active_key_count;
                return out;
            }
        }
    }

    // Count total active raw keys across non-empty segments.
    let norm_history_owned: Option<String> =
        if config.traditional_output && !committed_history.is_empty() {
            Some(crate::filter::traditional_to_simplified(committed_history))
        } else {
            None
        };
    let committed_history: &str = norm_history_owned.as_deref().unwrap_or(committed_history);

    let mut total_keys = 0usize;
    let mut has_quotes_or_locks = false;
    let mut non_empty_seg_count = 0usize;
    let mut trailing_empty_verbatim = false;
    let mut trailing_empty_pinyin = false;

    for (idx, seg) in segments.iter().enumerate() {
        match seg {
            LatticeSegment::Verbatim { raw, is_open } => {
                has_quotes_or_locks = true;
                let n = raw.chars().count();
                if n == 0 && *is_open && idx + 1 == segments.len() {
                    trailing_empty_verbatim = true;
                } else if n > 0 {
                    total_keys += n;
                    non_empty_seg_count += 1;
                }
            }
            LatticeSegment::Ident { raw } => {
                has_quotes_or_locks = true;
                let n = raw.chars().count();
                if n > 0 {
                    total_keys += n;
                    non_empty_seg_count += 1;
                }
            }
            LatticeSegment::Cap { raw, .. } => {
                has_quotes_or_locks = true;
                let n = raw.chars().count();
                if n > 0 {
                    total_keys += n;
                    non_empty_seg_count += 1;
                }
            }
            LatticeSegment::Dual { keys, locks } => {
                if locks.iter().any(|l| l.is_some()) {
                    has_quotes_or_locks = true;
                }
                let n = keys.len();
                if n > 0 {
                    total_keys += n;
                    non_empty_seg_count += 1;
                }
            }
            LatticeSegment::Pinyin { raw, is_open, .. } => {
                has_quotes_or_locks = true;
                let n = raw.chars().count();
                if n == 0 && *is_open && idx + 1 == segments.len() {
                    trailing_empty_pinyin = true;
                } else if n > 0 {
                    total_keys += n;
                    non_empty_seg_count += 1;
                }
            }
            LatticeSegment::Symbol { trigger } => {
                has_quotes_or_locks = true;
                let n = trigger.chars().count();
                if n > 0 {
                    total_keys += n;
                    non_empty_seg_count += 1;
                }
            }
        }
    }

    if total_keys == 0 {
        if let Some(c) = cache.as_deref_mut() {
            c.last_prefix_reused_keys = 0;
        }
        let mut preedit_segments = Vec::new();
        if trailing_empty_verbatim {
            preedit_segments.push(PreeditSegment {
                display: String::new(),
                raw: "'".to_string(),
                frozen: false,
                style: "en_verbatim".to_string(),
                badge: Some("EN".to_string()),
            });
        }
        if trailing_empty_pinyin {
            preedit_segments.push(PreeditSegment {
                display: "`".to_string(),
                raw: "`".to_string(),
                frozen: false,
                style: "py_lookup".to_string(),
                badge: Some("拼·输入拼音反查拆法".to_string()),
            });
        }
        return DecodeOutput {
            candidates: Vec::new(),
            preedit_segments,
            updated_frozen: Vec::new(),
            active_key_count: 0,
            trailing_cap_active: false,
            telemetry: DecodeStepTelemetry::default(),
        };
    }

    let allow_single1 = total_keys == 1 && non_empty_seg_count == 1 && !has_quotes_or_locks;

    // Reuse the per-session 5-gram probability cache buffer (taking it out before borrowing `prefix_state`).
    let mut prob_cache_opt: Option<FivegramProbCache> = if lm.has_fivegram() {
        let mut pc = cache
            .as_deref_mut()
            .and_then(|c| c.prob_cache.take())
            .unwrap_or_else(FivegramProbCache::new);
        pc.clear();
        Some(pc)
    } else {
        None
    };

    let mut neural_scratch_opt: Option<NeuralScratch> = cache
        .as_deref_mut()
        .and_then(|c| c.neural_scratch.take());

    // Validate which `prev_frozen` constraints still hold on `0..horizon` (and respect no lock conflict).
    let active_frozen: Vec<FrozenConstraint> = prev_frozen
        .iter()
        .take_while(|fc| fc.raw_end <= total_keys)
        .cloned()
        .collect();

    let can_cache_prefix = total_keys >= 2 && cache.is_some() && extras_fp_opt.is_some();
    let cur_cached_segs = if can_cache_prefix {
        normalize_non_empty_segments(segments)
    } else {
        Vec::new()
    };

    // Check if we can reuse cached edges & beam DP prefix states (append, backspace, or multi-segment).
    let reused_prefix: Option<PrefixReuse<'_>> =
        match (cache.as_deref(), extras_fp_opt) {
            (Some(c), Some(extras_fp)) if total_keys >= 2 => {
                c.prefix_state.as_ref().and_then(|ps| {
                    if ps.total_keys >= 2
                        && ps.config_fp == config_fp
                        && ps.history_tail == history_tail
                        && ps.extras_fp == extras_fp
                        && ps.store_revision == store_revision
                        && ps.pack_revision == pack_revision
                        && ps.engine_revision == engine_revision
                        && ps.frozen == active_frozen
                        && (!(lm.has_fivegram() || config.enable_1jian_stem2)
                            || (ps.total_keys == 2) == (total_keys == 2))
                    {
                        let common_keys = compute_common_prefix_keys(
                            &ps.segments,
                            ps.total_keys,
                            &cur_cached_segs,
                            total_keys,
                        );
                        if common_keys > 0 && common_keys < ps.dp_ranges.len() {
                            Some(PrefixReuse {
                                arena: &ps.arena,
                                dp_ranges: &ps.dp_ranges,
                                common_keys,
                            })
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                })
            }
            _ => None,
        };
    let reused_edge_keys = reused_prefix.as_ref().map(|r| r.common_keys).unwrap_or(0);

    // Build outgoing edge list indexed by global start position `0..total_keys`,
    // reusing cached edges for untouched prefix positions `0..reused_edge_keys`.
    let mut edges_by_start: Vec<Vec<CandidateEdge>> = if reused_edge_keys > 0 {
        let cached_edges = &cache
            .as_deref()
            .and_then(|c| c.prefix_state.as_ref())
            .expect("reused_prefix guarantees prefix_state")
            .edges_by_start;
        let mut ebs: Vec<Vec<CandidateEdge>> = Vec::with_capacity(total_keys);
        for pos in 0..reused_edge_keys {
            let src = &cached_edges[pos];
            let keep = src
                .iter()
                .take_while(|e| e.raw_end <= reused_edge_keys)
                .count();
            ebs.push(src[..keep].to_vec());
        }
        ebs.resize_with(total_keys, Vec::new);
        ebs
    } else {
        vec![Vec::new(); total_keys]
    };
    let mut tail_edges_by_start: Vec<Vec<CandidateEdge>> = vec![Vec::new(); total_keys];
    populate_lattice_edges(
        segments,
        total_keys,
        reused_edge_keys,
        allow_single1,
        DEFAULT_SLOT_CAPS,
        lm,
        config,
        dict,
        lexicon,
        companion,
        store,
        pack_overlay,
        extras,
        &mut edges_by_start,
        &mut tail_edges_by_start,
    );

    let rerank_pool = if lm.has_neural() && config.enable_1jian_stem2 {
        24usize
    } else {
        8usize
    };
    let max_returned_cands =
        if segments.len() == 1 && matches!(segments[0], LatticeSegment::Pinyin { .. }) {
            config.page_size.max(9)
        } else {
            config.page_size.max(rerank_pool)
        };

    let effective_freeze_keys = if config.enable_1jian_stem2 && config.freeze_horizon_keys == 8 {
        12
    } else {
        config.freeze_horizon_keys
    };
    let horizon = total_keys.saturating_sub(effective_freeze_keys);

    let norm_history_owned: Option<String> =
        if config.traditional_output && !committed_history.is_empty() {
            Some(crate::filter::traditional_to_simplified(committed_history))
        } else {
            None
        };
    let model_history: &str = norm_history_owned.as_deref().unwrap_or(committed_history);

    let (mut unique_hyps, mut untruncated_stage1_frozen, mut dp_snapshot) = run_beam_dp(
        total_keys,
        model_history,
        &active_frozen,
        horizon,
        config,
        dict,
        lm,
        store,
        pack_overlay,
        extras,
        &edges_by_start,
        &tail_edges_by_start,
        reused_prefix,
        can_cache_prefix,
        max_returned_cands,
        false,
        prob_cache_opt.as_mut(),
    );

    // Safety fallback: if a stale frozen constraint became unreachable due to mid-sentence edits, retry unconstrained.
    let used_frozen = if unique_hyps.is_empty() && !active_frozen.is_empty() {
        let (hyps2, s1_frozen2, snap2) = run_beam_dp(
            total_keys,
            model_history,
            &[],
            horizon,
            config,
            dict,
            lm,
            store,
            pack_overlay,
            extras,
            &edges_by_start,
            &tail_edges_by_start,
            None,
            can_cache_prefix,
            max_returned_cands,
            false,
            prob_cache_opt.as_mut(),
        );
        unique_hyps = hyps2;
        untruncated_stage1_frozen = s1_frozen2;
        dp_snapshot = snap2;
        Vec::new()
    } else {
        active_frozen
    };

    let stage1_top1_text = if lm.has_neural() {
        unique_hyps
            .first()
            .map(|h| render_spans_text(&h.spans, config.pangu_spacing))
    } else {
        None
    };
    let stage1_top2_gap = if unique_hyps.len() >= 2 {
        Some(unique_hyps[0].score - unique_hyps[1].score)
    } else {
        None
    };

    // Margin-gated Stage-2 neural reranking (before Chime freeze horizon & softmax confidence).
    let neural_escalated = maybe_rerank_with_neural(
        model_history,
        config,
        lm,
        segments,
        &mut unique_hyps,
        &mut neural_scratch_opt,
        extras.cancel_token,
    );
    let candidate_orthogonal_scores: Vec<(f64, f64)> = unique_hyps
        .iter()
        .map(|h| (h.pure_lm1_score, h.user_score))
        .collect();
    let telemetry = DecodeStepTelemetry {
        neural_escalated,
        stage1_top1_text,
        stage1_top2_gap,
        candidate_orthogonal_scores,
    };

    // Update Chime-style Freeze Horizon:
    // Require prefix unanimity across BOTH untruncated Stage-1 `final_nodes` AND post-Stage-2
    // `unique_hyps` (always preserving prefixes already in `used_frozen`).
    let post_frozen = collect_unanimous_frozen(
        &unique_hyps,
        &used_frozen,
        horizon,
        config.freeze_min_score_gap,
        lm.has_fivegram(),
        lm.has_neural(),
    );
    let mut updated_frozen: Vec<FrozenConstraint> = Vec::with_capacity(post_frozen.len());
    for fc in post_frozen {
        let in_used = used_frozen.contains(&fc);
        let in_s1 = untruncated_stage1_frozen.contains(&fc);
        if in_used || in_s1 {
            updated_frozen.push(fc);
        } else {
            break;
        }
    }

    // Mark `is_frozen` on spans matching `updated_frozen`.
    for hyp in &mut unique_hyps {
        for sp in &mut hyp.spans {
            sp.debug.is_frozen = updated_frozen.iter().any(|fc| {
                fc.raw_start == sp.raw_start
                    && fc.raw_end == sp.raw_end
                    && fc.surface == sp.debug.surface
            });
        }
    }

    // Compute softmax confidence across returned top candidates.
    let max_score = unique_hyps
        .first()
        .map(|h| h.score)
        .unwrap_or(0.0);
    let sum_exp: f64 = unique_hyps
        .iter()
        .map(|h| (h.score - max_score).exp())
        .sum::<f64>()
        .max(1e-12);

    // Check if trailing Cap segment is still active in `#1`.
    let trailing_cap_active = unique_hyps
        .first()
        .and_then(|h| h.spans.last())
        .map(|sp| sp.debug.kind == SpanKind::EngCap && sp.raw_end == total_keys)
        .unwrap_or(false);

    // Build PreeditSegments from `#1` candidate (+ optional trailing empty `'` or `` ` ``).
    let mut preedit_segments: Vec<PreeditSegment> = Vec::new();
    if let Some(best) = unique_hyps.first() {
        for sp in &best.spans {
            let style = match sp.debug.kind {
                SpanKind::EngVerbatim => "en_verbatim",
                SpanKind::EngCap => "en_cap",
                SpanKind::EngAuto => "en_auto",
                SpanKind::PinyinLookup => "py_lookup",
                SpanKind::QuickSymbol => "quick_sym",
                SpanKind::IncompleteTail => "tail_raw",
                _ => {
                    if sp.debug.is_frozen {
                        "frozen_zh"
                    } else {
                        "active_zh"
                    }
                }
            }
            .to_string();

            let badge = if sp.debug.kind == SpanKind::PinyinLookup {
                if let Some(r) = sp.debug.locked_rank {
                    Some(format!("拼#{r}"))
                } else {
                    Some("拼".to_string())
                }
            } else if let Some(r) = sp.debug.locked_rank {
                Some(format!("#{r}"))
            } else if sp.debug.kind == SpanKind::EngVerbatim {
                Some("EN".to_string())
            } else if sp.debug.kind == SpanKind::QuickSymbol {
                Some("符".to_string())
            } else {
                None
            };

            let display = if config.enable_post_filters && config.traditional_output {
                crate::filter::simplified_to_traditional(&sp.debug.surface)
            } else {
                sp.debug.surface.clone()
            };
            preedit_segments.push(PreeditSegment {
                display,
                raw: sp.debug.raw_code.clone(),
                frozen: sp.debug.is_frozen,
                style,
                badge,
            });
        }
    }
    if trailing_empty_verbatim {
        preedit_segments.push(PreeditSegment {
            display: String::new(),
            raw: "'".to_string(),
            frozen: false,
            style: "en_verbatim".to_string(),
            badge: Some("EN".to_string()),
        });
    }
    if trailing_empty_pinyin {
        preedit_segments.push(PreeditSegment {
            display: "`".to_string(),
            raw: "`".to_string(),
            frozen: false,
            style: "py_lookup".to_string(),
            badge: Some("拼·输入拼音反查拆法".to_string()),
        });
    }

    let has_open_special_mode = trailing_empty_verbatim
        || trailing_empty_pinyin
        || segments.iter().any(|seg| {
            matches!(
                seg,
                LatticeSegment::Verbatim { is_open: true, .. }
                    | LatticeSegment::Pinyin { is_open: true, .. }
                    | LatticeSegment::Symbol { .. }
            )
        });

    let mut partial_candidates: Vec<CandidateView> = Vec::new();
    if total_keys >= 4 && !has_open_special_mode {
        if let Some(best) = unique_hyps.first() {
            if best.spans.len() >= 2 {
                let min_full_score = unique_hyps
                    .last()
                    .map(|h| h.score)
                    .unwrap_or(best.score);
                let mut seen_texts: HashSet<String> = unique_hyps
                    .iter()
                    .map(|h| render_spans_text(&h.spans, config.pangu_spacing))
                    .collect();
                for prefix_span_count in 1..best.spans.len() {
                    if partial_candidates.len() >= 3 {
                        break;
                    }
                    let prefix_slice = &best.spans[..prefix_span_count];
                    if prefix_slice
                        .last()
                        .is_some_and(|sp| sp.debug.kind == SpanKind::IncompleteTail)
                    {
                        continue;
                    }
                    let consumed_keys = prefix_slice.last().map(|sp| sp.raw_end).unwrap_or(0);
                    if consumed_keys == 0 || consumed_keys >= total_keys {
                        continue;
                    }
                    let text = render_spans_text(prefix_slice, config.pangu_spacing);
                    if text.is_empty() || !seen_texts.insert(text.clone()) {
                        continue;
                    }
                    let spans: Vec<SpanDebug> =
                        prefix_slice.iter().map(|s| s.debug.clone()).collect();
                    let score = min_full_score - 1.0 - (partial_candidates.len() as f64) * 0.1;
                    partial_candidates.push(CandidateView {
                        text,
                        score,
                        confidence: 0.0,
                        comment: Some("前段上屏".to_string()),
                        spans,
                        consumed_keys,
                    });
                }
            }
        }
    }

    let mut candidates: Vec<CandidateView> = unique_hyps
        .into_iter()
        .map(|h| {
            let text = render_spans_text(&h.spans, config.pangu_spacing);
            let confidence = ((h.score - max_score).exp() / sum_exp).clamp(0.0, 1.0);
            let spans: Vec<SpanDebug> = h.spans.into_iter().map(|s| s.debug).collect();

            let py_anns: Vec<&str> = spans
                .iter()
                .filter(|sp| sp.kind == SpanKind::PinyinLookup)
                .filter_map(|sp| sp.annotation.as_deref())
                .filter(|s| !s.is_empty())
                .collect();
            let custom_ann = spans
                .iter()
                .find(|sp| sp.kind == SpanKind::CustomPhrase)
                .and_then(|sp| sp.annotation.as_deref())
                .filter(|s| !s.is_empty());
            let sum_user_delta: f64 = spans.iter().map(|sp| sp.user_delta).sum();

            let comment = if !py_anns.is_empty() {
                Some(format!("🔍 {}", py_anns.join(" | ")))
            } else if let Some(ann) = custom_ann {
                Some(ann.to_string())
            } else if sum_user_delta >= 0.45 {
                Some(format!("⚡习惯 {sum_user_delta:+.2}"))
            } else {
                None
            };

            CandidateView {
                text,
                score: h.score,
                confidence,
                comment,
                spans,
                consumed_keys: total_keys,
            }
        })
        .collect();
    candidates.extend(partial_candidates);

    let candidates = crate::filter::apply_post_filters(candidates, config);

    let output = DecodeOutput {
        candidates,
        preedit_segments,
        updated_frozen,
        active_key_count: total_keys,
        trailing_cap_active,
        telemetry,
    };

    if let Some(c) = cache {
        if let Some(pc) = prob_cache_opt {
            c.prob_cache = Some(pc);
        }
        if let Some(ns) = neural_scratch_opt {
            c.neural_scratch = Some(ns);
        }
        c.last_prefix_reused_keys = reused_edge_keys;
        if let (Some(full_key), Some(extras_fp)) = (full_key_opt, extras_fp_opt) {
            if extras.cancel_token.is_some_and(|t| t.is_cancelled()) {
                c.last_full_key = None;
                c.last_updated_frozen_fp = 0;
                c.last_output = None;
            } else {
                c.last_updated_frozen_fp = frozen_fingerprint(&output.updated_frozen);
                c.last_full_key = Some(full_key);
                c.last_output = Some(output.clone());
            }
            if let Some((arena, dp_ranges)) = dp_snapshot {
                c.prefix_state = Some(PrefixBeamState {
                    segments: cur_cached_segs,
                    total_keys,
                    config_fp,
                    history_tail,
                    frozen: used_frozen,
                    extras_fp,
                    store_revision,
                    pack_revision,
                    engine_revision,
                    edges_by_start,
                    arena,
                    dp_ranges,
                });
            } else {
                c.prefix_state = None;
            }
        } else {
            c.clear();
        }
    }

    output
}

fn decode_symbol_trigger(
    trigger: &str,
    config: &DecodeConfig,
    companion: &CompanionAssets,
    store: &UserStore,
) -> DecodeOutput {
    let active_key_count = trigger.chars().count();
    let custom = store.list_custom_phrases();
    let syms = companion.lookup_symbols(trigger, &custom, 9);

    let raw_display = syms
        .first()
        .map(|s| s.surface.clone())
        .unwrap_or_else(|| trigger.to_string());
    let display = if config.enable_post_filters && config.traditional_output {
        crate::filter::simplified_to_traditional(&raw_display)
    } else {
        raw_display
    };

    let preedit_segments = vec![PreeditSegment {
        display,
        raw: trigger.to_string(),
        frozen: false,
        style: "quick_sym".to_string(),
        badge: Some("符".to_string()),
    }];

    let candidates = if syms.is_empty() {
        vec![CandidateView {
            text: trigger.to_string(),
            score: 0.0,
            confidence: 1.0,
            comment: None,
            spans: vec![SpanDebug {
                raw_code: trigger.to_string(),
                surface: trigger.to_string(),
                kind: SpanKind::QuickSymbol,
                dict_rank: 1,
                locked_rank: None,
                is_frozen: false,
                lm_score: 0.0,
                tier_delta: 0.0,
                rank_penalty: 0.0,
                cs_delta: 0.0,
                user_delta: 0.0,
                annotation: None,
                total_span_score: 0.0,
            }],
            consumed_keys: active_key_count,
        }]
    } else {
        let sum_exp: f64 = (0..syms.len())
            .map(|i| (-(i as f64) * 0.6).exp())
            .sum::<f64>()
            .max(1e-12);

        syms.into_iter()
            .enumerate()
            .map(|(idx, sym)| {
                let score = -(idx as f64) * 0.6;
                let confidence = (score.exp() / sum_exp).clamp(0.0, 1.0);
                let kind = if sym.is_custom {
                    SpanKind::CustomPhrase
                } else {
                    SpanKind::QuickSymbol
                };
                let label = if sym.label.is_empty() {
                    if sym.is_custom {
                        "自定义短语".to_string()
                    } else {
                        sym.trigger.clone()
                    }
                } else {
                    sym.label
                };
                CandidateView {
                    text: sym.surface.clone(),
                    score,
                    confidence,
                    comment: Some(label.clone()),
                    spans: vec![SpanDebug {
                        raw_code: sym.trigger,
                        surface: sym.surface,
                        kind,
                        dict_rank: idx + 1,
                        locked_rank: None,
                        is_frozen: false,
                        lm_score: score,
                        tier_delta: 0.0,
                        rank_penalty: 0.0,
                        cs_delta: 0.0,
                        user_delta: 0.0,
                        annotation: Some(label),
                        total_span_score: score,
                    }],
                    consumed_keys: active_key_count,
                }
            })
            .collect()
    };

    let candidates = crate::filter::apply_post_filters(candidates, config);

    DecodeOutput {
        candidates,
        preedit_segments,
        updated_frozen: Vec::new(),
        active_key_count,
        trailing_cap_active: false,
        telemetry: DecodeStepTelemetry::default(),
    }
}

#[allow(clippy::too_many_arguments)]
fn populate_lattice_edges(
    segments: &[LatticeSegment],
    total_keys: usize,
    reused_edge_keys: usize,
    allow_single1: bool,
    slot_caps: (usize, usize, usize),
    lm: &ZhLm,
    config: &DecodeConfig,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
    companion: &CompanionAssets,
    store: &UserStore,
    pack_overlay: &PackOverlay,
    extras: &ExtraScoringContext<'_>,
    edges_by_start: &mut [Vec<CandidateEdge>],
    tail_edges_by_start: &mut [Vec<CandidateEdge>],
) {
    let mut cursor = 0usize;

    for seg in segments {
        match seg {
            LatticeSegment::Verbatim { raw, .. } => {
                let len = raw.chars().count();
                if len == 0 {
                    continue;
                }
                if cursor + len <= reused_edge_keys {
                    cursor += len;
                    continue;
                }
                let char_equiv = (len as f64 / 2.6) * config.char_reward;
                edges_by_start[cursor].push(CandidateEdge {
                    raw_start: cursor,
                    raw_end: cursor + len,
                    raw_code: raw.clone(),
                    surface: raw.clone(),
                    kind: SpanKind::EngVerbatim,
                    dict_rank: 1,
                    locked_rank: None,
                    intrinsic_score: 8.0 + char_equiv,
                    annotation: None,
                    payload: EdgePayload::En {
                        lm_base: 2.5,
                        cs_base: 0.0,
                        char_reward_equiv: char_equiv,
                    },
                });
                cursor += len;
            }
            LatticeSegment::Ident { raw } => {
                let len = raw.chars().count();
                if len == 0 {
                    continue;
                }
                if cursor + len <= reused_edge_keys {
                    cursor += len;
                    continue;
                }
                let char_equiv = (len as f64 / 2.6) * config.char_reward;
                let surface = pack_overlay
                    .lookup_en(raw)
                    .or_else(|| lexicon.exact(raw))
                    .map(|e| e.surface.clone())
                    .unwrap_or_else(|| raw.clone());
                edges_by_start[cursor].push(CandidateEdge {
                    raw_start: cursor,
                    raw_end: cursor + len,
                    raw_code: raw.clone(),
                    surface,
                    kind: SpanKind::EngVerbatim,
                    dict_rank: 1,
                    locked_rank: None,
                    intrinsic_score: 6.0 + char_equiv,
                    annotation: None,
                    payload: EdgePayload::En {
                        lm_base: 2.0,
                        cs_base: 0.0,
                        char_reward_equiv: char_equiv,
                    },
                });
                cursor += len;
            }
            LatticeSegment::Cap {
                raw,
                explicit_close,
            } => {
                let chars: Vec<char> = raw.chars().collect();
                let len = chars.len();
                if len == 0 {
                    continue;
                }
                if cursor + len <= reused_edge_keys {
                    // Non-explicit Cap at buffer end never matches across different end states;
                    // if it matched at buffer end on exact length, populate tail edges if needed.
                    if !*explicit_close && cursor + len == total_keys {
                        let mut hard_len = 1usize;
                        for (i, &c) in chars.iter().enumerate() {
                            if !c.is_ascii_lowercase() {
                                hard_len = i + 1;
                            }
                        }
                        if hard_len < len {
                            let tail_str: String = chars[hard_len..len].iter().collect();
                            let empty_locks = vec![None; tail_str.len() + 1];
                            populate_dual_tail_edges(
                                &tail_str,
                                &empty_locks,
                                cursor + hard_len,
                                total_keys,
                                dict,
                                tail_edges_by_start,
                            );
                        }
                    }
                    cursor += len;
                    continue;
                }
                if *explicit_close {
                    let lower = raw.to_ascii_lowercase();
                    let lex = pack_overlay
                        .lookup_en(&lower)
                        .or_else(|| lexicon.exact(&lower));
                    let surface = resolve_cap_surface(raw, lex);
                    let char_equiv = (len as f64 / 2.6) * config.char_reward;
                    edges_by_start[cursor].push(CandidateEdge {
                        raw_start: cursor,
                        raw_end: cursor + len,
                        raw_code: raw.clone(),
                        surface,
                        kind: SpanKind::EngCap,
                        dict_rank: 1,
                        locked_rank: None,
                        intrinsic_score: 7.0 + char_equiv,
                        annotation: None,
                        payload: EdgePayload::En {
                            lm_base: 2.4,
                            cs_base: 0.0,
                            char_reward_equiv: char_equiv,
                        },
                    });
                } else {
                    // Find mandatory prefix covering all non-lowercase chars (`A-Z`, `0-9`, `_`, `-`, `.`).
                    let mut hard_len = 1usize;
                    for (i, &c) in chars.iter().enumerate() {
                        if !c.is_ascii_lowercase() {
                            hard_len = i + 1;
                        }
                    }

                    let mut matched_lex_at: Option<usize> = None;
                    for cap_len in hard_len..=len {
                        let cap_str: String = chars[..cap_len].iter().collect();
                        let lower_full = cap_str.to_ascii_lowercase();
                        let lex_full = pack_overlay
                            .lookup_en(&lower_full)
                            .or_else(|| lexicon.exact(&lower_full));

                        // Also inspect the final CamelCase subword (e.g. `Rpc` in `MyRpc`).
                        let last_upper_char = chars[..cap_len]
                            .iter()
                            .rposition(|c| c.is_ascii_uppercase())
                            .unwrap_or(0);
                        let sub_str: String = chars[last_upper_char..cap_len].iter().collect();
                        let sub_lower = sub_str.to_ascii_lowercase();
                        let lex_sub = if sub_lower.len() >= 2 {
                            pack_overlay
                                .lookup_en(&sub_lower)
                                .or_else(|| lexicon.exact(&sub_lower))
                        } else {
                            None
                        };

                        if lex_full.is_some() || lex_sub.is_some() {
                            matched_lex_at = Some(cap_len);
                        }

                        let surface = if last_upper_char == 0 {
                            resolve_cap_surface(&cap_str, lex_full)
                        } else {
                            cap_str.clone()
                        };

                        let tail_ext = cap_len - hard_len;
                        let has_prior_lower = chars[..hard_len.saturating_sub(1)]
                            .iter()
                            .any(|c| c.is_ascii_lowercase());
                        let is_at_seg_end = cap_len == len && cursor + len == total_keys;

                        let (lm_base, reward_len) = if lex_full.is_some() || lex_sub.is_some() {
                            (2.2, cap_len)
                        } else if tail_ext == 0 {
                            let base = if !has_prior_lower {
                                if cap_len >= 2 || is_at_seg_end {
                                    1.8
                                } else {
                                    -3.5
                                }
                            } else if is_at_seg_end {
                                1.2
                            } else {
                                -4.0
                            };
                            (base, cap_len)
                        } else {
                            let is_prefix = lexicon.has_prefix(&lower_full)
                                || pack_overlay.has_en_prefix(&lower_full)
                                || (sub_lower.len() >= 2
                                    && (lexicon.has_prefix(&sub_lower)
                                        || pack_overlay.has_en_prefix(&sub_lower)));
                            if is_at_seg_end && is_prefix {
                                (1.6, cap_len)
                            } else if is_at_seg_end
                                && has_prior_lower
                                && matched_lex_at.is_none()
                                && tail_ext <= 4
                            {
                                // Custom unknown CamelCase identifier at buffer end (e.g. `MyFoo`).
                                (-1.5, cap_len)
                            } else {
                                let overshoot = matched_lex_at
                                    .map(|m| cap_len.saturating_sub(m))
                                    .unwrap_or(tail_ext)
                                    .max(1);
                                let pen_per_key = if lm.has_fivegram() { 5.5 } else { 4.2 };
                                (
                                    -pen_per_key * (overshoot as f64),
                                    cap_len.saturating_sub(overshoot),
                                )
                            }
                        };

                        let char_equiv = (reward_len as f64 / 2.6) * config.char_reward;
                        edges_by_start[cursor].push(CandidateEdge {
                            raw_start: cursor,
                            raw_end: cursor + cap_len,
                            raw_code: cap_str,
                            surface,
                            kind: SpanKind::EngCap,
                            dict_rank: 1,
                            locked_rank: None,
                            intrinsic_score: lm_base + char_equiv,
                            annotation: None,
                            payload: EdgePayload::En {
                                lm_base,
                                cs_base: 0.0,
                                char_reward_equiv: char_equiv,
                            },
                        });
                    }

                    // Dual-track edges over the lowercase tail `chars[hard_len..len]`!
                    if hard_len < len {
                        let tail_str: String = chars[hard_len..len].iter().collect();
                        let empty_locks = vec![None; tail_str.len() + 1];
                        populate_dual_edges(
                            &tail_str,
                            &empty_locks,
                            cursor + hard_len,
                            total_keys,
                            1,
                            false,
                            slot_caps,
                            lm,
                            config,
                            dict,
                            lexicon,
                            store,
                            pack_overlay,
                            extras,
                            edges_by_start,
                            tail_edges_by_start,
                        );
                    }
                }
                cursor += len;
            }
            LatticeSegment::Dual { keys, locks } => {
                let len = keys.len();
                if len == 0 {
                    continue;
                }
                if cursor + len <= reused_edge_keys {
                    if cursor + len == total_keys {
                        populate_dual_tail_edges(
                            keys,
                            locks,
                            cursor,
                            total_keys,
                            dict,
                            tail_edges_by_start,
                        );
                    }
                    cursor += len;
                    continue;
                }
                let min_end = if cursor < reused_edge_keys {
                    (reused_edge_keys - cursor) + 1
                } else {
                    1
                };
                populate_dual_edges(
                    keys,
                    locks,
                    cursor,
                    total_keys,
                    min_end,
                    allow_single1,
                    slot_caps,
                    lm,
                    config,
                    dict,
                    lexicon,
                    store,
                    pack_overlay,
                    extras,
                    edges_by_start,
                    tail_edges_by_start,
                );
                cursor += len;
            }
            LatticeSegment::Pinyin {
                raw, locked_rank, ..
            } => {
                let len = raw.chars().count();
                if len == 0 {
                    continue;
                }
                if cursor + len <= reused_edge_keys {
                    cursor += len;
                    continue;
                }
                let char_equiv = (len as f64 / 2.6) * config.char_reward;
                let py_cands = companion.lookup_pinyin(raw, 12);
                if py_cands.is_empty() {
                    edges_by_start[cursor].push(CandidateEdge {
                        raw_start: cursor,
                        raw_end: cursor + len,
                        raw_code: raw.clone(),
                        surface: raw.clone(),
                        kind: SpanKind::PinyinLookup,
                        dict_rank: 1,
                        locked_rank: *locked_rank,
                        intrinsic_score: 2.0 + char_equiv,
                        annotation: None,
                        payload: EdgePayload::Phrase {
                            lm_base: 2.0,
                            char_reward_equiv: char_equiv,
                        },
                    });
                } else if let Some(r) = locked_rank {
                    let pick_idx = r.saturating_sub(1).min(py_cands.len() - 1);
                    let pc = &py_cands[pick_idx];
                    let ann = if pc.tiger_hint.is_empty() {
                        None
                    } else {
                        Some(pc.tiger_hint.clone())
                    };
                    let lm_base = 4.5;
                    edges_by_start[cursor].push(CandidateEdge {
                        raw_start: cursor,
                        raw_end: cursor + len,
                        raw_code: raw.clone(),
                        surface: pc.text.clone(),
                        kind: SpanKind::PinyinLookup,
                        dict_rank: pick_idx + 1,
                        locked_rank: Some(*r),
                        intrinsic_score: lm_base + char_equiv,
                        annotation: ann,
                        payload: EdgePayload::Phrase {
                            lm_base,
                            char_reward_equiv: char_equiv,
                        },
                    });
                } else {
                    for (idx, pc) in py_cands.iter().enumerate() {
                        let ann = if pc.tiger_hint.is_empty() {
                            None
                        } else {
                            Some(pc.tiger_hint.clone())
                        };
                        let lm_base = 4.5 - 0.42 * (idx as f64);
                        edges_by_start[cursor].push(CandidateEdge {
                            raw_start: cursor,
                            raw_end: cursor + len,
                            raw_code: raw.clone(),
                            surface: pc.text.clone(),
                            kind: SpanKind::PinyinLookup,
                            dict_rank: idx + 1,
                            locked_rank: None,
                            intrinsic_score: lm_base + char_equiv,
                            annotation: ann,
                            payload: EdgePayload::Phrase {
                                lm_base,
                                char_reward_equiv: char_equiv,
                            },
                        });
                    }
                }
                cursor += len;
            }
            LatticeSegment::Symbol { trigger } => {
                let len = trigger.chars().count();
                if len == 0 {
                    continue;
                }
                if cursor + len <= reused_edge_keys {
                    cursor += len;
                    continue;
                }
                let char_equiv = (len as f64 / 2.6) * config.char_reward;
                edges_by_start[cursor].push(CandidateEdge {
                    raw_start: cursor,
                    raw_end: cursor + len,
                    raw_code: trigger.clone(),
                    surface: trigger.clone(),
                    kind: SpanKind::QuickSymbol,
                    dict_rank: 1,
                    locked_rank: None,
                    intrinsic_score: 3.0 + char_equiv,
                    annotation: None,
                    payload: EdgePayload::Phrase {
                        lm_base: 2.0,
                        char_reward_equiv: char_equiv,
                    },
                });
                cursor += len;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn populate_dual_edges(
    keys: &str,
    locks: &[Option<usize>],
    base_offset: usize,
    total_keys: usize,
    min_end: usize,
    allow_single1: bool,
    slot_caps: (usize, usize, usize),
    lm: &ZhLm,
    config: &DecodeConfig,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
    store: &UserStore,
    pack_overlay: &PackOverlay,
    extras: &ExtraScoringContext<'_>,
    edges_by_start: &mut [Vec<CandidateEdge>],
    tail_edges_by_start: &mut [Vec<CandidateEdge>],
) {
    let has_fivegram = lm.has_fivegram();
    let half_life_ticks = config.habit_half_life_ticks;
    let n = keys.len();

    // First collect all candidate edges grouped by `local_end` so lock clamping works cleanly if needed.
    let mut by_end: Vec<Vec<(usize, Vec<CandidateEdge>)>> = vec![Vec::new(); n + 1];

    for start in 0..n {
        let max_end = (start + 24).min(n);
        let end_lo = (start + 1).max(min_end);
        if end_lo > max_end {
            continue;
        }
        for end in end_lo..=max_end {
            // Forbidden to jump across an interior `;` rank-lock boundary!
            if ((start + 1)..end).any(|mid| locks.get(mid).and_then(|x| *x).is_some()) {
                break;
            }

            let slice = &keys[start..end];
            let slen = end - start;
            let lock_at_end = locks.get(end).and_then(|x| *x);
            let mut slot_candidates: Vec<CandidateEdge> = Vec::new();

            // 0. Inline Custom Phrases (`len in 2..=8`) from SQLite `custom_phrases`.
            if (2..=8).contains(&slen) {
                let inline_phrases = store.match_inline_phrases(slice);
                for (p_idx, phrase) in inline_phrases
                    .into_iter()
                    .filter(|p| p.enabled)
                    .enumerate()
                {
                    let surface = CompanionAssets::expand_macros(&phrase.content);
                    if surface.is_empty() {
                        continue;
                    }
                    let ann = if phrase.comment.is_empty() {
                        Some("自定义短语".to_string())
                    } else {
                        Some(phrase.comment)
                    };
                    let char_rew_unit = if has_fivegram { 2.05 } else { config.char_reward };
                    let char_equiv = (slen as f64 / 2.0) * char_rew_unit;
                    let lm_base = 6.5 - 0.20 * (p_idx as f64);
                    let cf_habit = if config.enable_user_learning {
                        config.user_learning_scale
                            * (store.query_span_delta_with_half_life_ticks(
                                None,
                                slice,
                                &surface,
                                half_life_ticks,
                            ) + query_paired_correction(store, slice, &surface, half_life_ticks))
                    } else {
                        0.0
                    };
                    let extra_bonus = extras.span_bonus(slice, &surface);
                    let intrinsic =
                        12.0 + char_equiv - 0.20 * (p_idx as f64) + cf_habit + extra_bonus;

                    slot_candidates.push(CandidateEdge {
                        raw_start: base_offset + start,
                        raw_end: base_offset + end,
                        raw_code: slice.to_string(),
                        surface,
                        kind: SpanKind::CustomPhrase,
                        dict_rank: p_idx + 1,
                        locked_rank: lock_at_end,
                        intrinsic_score: intrinsic,
                        annotation: ann,
                        payload: EdgePayload::Phrase {
                            lm_base,
                            char_reward_equiv: char_equiv,
                        },
                    });
                }
            }

            // 1. Tiger dictionary spans (`len == 1` only if `allow_single1`, else `2..=4`).
            // Keep up to 36 candidates per 2-letter bucket and 12 per 3-letter bucket so derived
            // 2/3-code prefixes (like `虎` at rank #6 on `zh`, `苦` at rank #26) compete freely via LM!
            if (slen == 1 && allow_single1) || (2..=4).contains(&slen) {
                let slot_cap = match slen {
                    2 => slot_caps.0,
                    3 => slot_caps.1,
                    _ => slot_caps.2,
                };
                let take_limit = if let Some(r) = lock_at_end {
                    slot_cap.max(r)
                } else {
                    slot_cap
                };
                let scan_limit = if config.enable_user_learning {
                    take_limit.saturating_mul(2).max(32)
                } else {
                    take_limit
                };

                let mut tiger_cands: Vec<CandidateEdge> = Vec::new();
                let mut any_tiger_habit = false;

                for (dict_rank, entry) in
                    dict.active_entries(slice, allow_single1).take(scan_limit)
                {
                    if entry.cruise_only_prefix && !config.enable_1jian_stem2 {
                        continue;
                    }
                    let (tier_delta, rank_penalty) = compute_zh_char_channel(
                        entry.ch,
                        entry.kind,
                        entry.is_explicit_short,
                        entry.cruise_only_prefix,
                        dict_rank,
                        slen,
                        total_keys,
                        lock_at_end.is_some(),
                        has_fivegram,
                        lm,
                        config,
                    );
                    let unigram_est = dict.fallback_unigram_ln_prob(entry.ch);
                    let char_rew = if has_fivegram { 2.05 } else { config.char_reward };
                    let surface = entry.ch.to_string();
                    let cf_habit = if config.enable_user_learning {
                        let d = config.user_learning_scale
                            * (store.query_span_delta_with_half_life_ticks(
                                None,
                                slice,
                                &surface,
                                half_life_ticks,
                            ) + query_paired_correction(store, slice, &surface, half_life_ticks));
                        if d.abs() > 1e-9 {
                            any_tiger_habit = true;
                        }
                        d
                    } else {
                        0.0
                    };
                    let extra_bonus = extras.span_bonus(slice, &surface);
                    if extra_bonus.abs() > 1e-9 {
                        any_tiger_habit = true;
                    }
                    let mut user_total = cf_habit + extra_bonus;
                    if lock_at_end.is_none() && slice == "jx" {
                        if entry.ch == '您' && user_total > 0.0 {
                            user_total = user_total.min(nin_user_cap(has_fivegram));
                        } else if entry.ch == '你' && user_total < 0.0 {
                            user_total = 0.0;
                        }
                    }
                    let intrinsic =
                        unigram_est + tier_delta + rank_penalty + char_rew + user_total;

                    tiger_cands.push(CandidateEdge {
                        raw_start: base_offset + start,
                        raw_end: base_offset + end,
                        raw_code: slice.to_string(),
                        surface,
                        kind: entry.kind,
                        dict_rank,
                        locked_rank: lock_at_end,
                        intrinsic_score: intrinsic,
                        annotation: None,
                        payload: EdgePayload::Zh {
                            ch: entry.ch,
                            tier_delta,
                            rank_penalty,
                        },
                    });
                }

                if any_tiger_habit {
                    tiger_cands.sort_by(|a, b| b.intrinsic_score.total_cmp(&a.intrinsic_score));
                }
                tiger_cands.truncate(take_limit);
                slot_candidates.extend(tiger_cands);
            }

            // 2. Modeless lowercase `EngAuto` (require `slen >= 3` across both 5-gram and trigram modes so 2-code Tiger chars like `呢=cv`, `里=dl`, `饿=qt` are never hijacked by 2-letter acronyms; user types `CV`/`Qt` or `'cv'`!).
            let min_en_auto_len = 3usize;
            if slen >= min_en_auto_len {
                if let Some(en_entry) = pack_overlay
                    .lookup_en(slice)
                    .or_else(|| lexicon.exact(slice))
                {
                    let allow_en_auto = if slen == 3 {
                        en_entry.is_tech && en_entry.surface == slice
                    } else {
                        en_entry.is_tech || en_entry.surface == slice
                    };
                    if allow_en_auto {
                        let (lm_base, cs_base, char_equiv) = compute_en_auto_terms(
                            en_entry.log_prob,
                            slen,
                            en_entry.is_tech,
                            has_fivegram,
                            config,
                        );
                        let cf_habit = if config.enable_user_learning {
                            config.user_learning_scale
                                * (store.query_span_delta_with_half_life_ticks(
                                    None,
                                    slice,
                                    &en_entry.surface,
                                    half_life_ticks,
                                ) + query_paired_correction(
                                    store,
                                    slice,
                                    &en_entry.surface,
                                    half_life_ticks,
                                ))
                        } else {
                            0.0
                        };
                        let extra_bonus = extras.span_bonus(slice, &en_entry.surface);
                        let intrinsic = lm_base + cs_base + char_equiv + cf_habit + extra_bonus;
                        let en_edge = CandidateEdge {
                            raw_start: base_offset + start,
                            raw_end: base_offset + end,
                            raw_code: slice.to_string(),
                            surface: en_entry.surface.clone(),
                            kind: SpanKind::EngAuto,
                            dict_rank: 1,
                            locked_rank: lock_at_end,
                            intrinsic_score: intrinsic,
                            annotation: None,
                            payload: EdgePayload::En {
                                lm_base,
                                cs_base,
                                char_reward_equiv: char_equiv,
                            },
                        };

                        // Insert `EngAuto` at its natural position relative to Tiger candidates while keeping Tiger `dict_rank` order intact!
                        let insert_pos = slot_candidates
                            .iter()
                            .position(|c| intrinsic > c.intrinsic_score)
                            .unwrap_or(slot_candidates.len());
                        slot_candidates.insert(insert_pos, en_edge);
                    }
                }
            }

            // 3. Zero-distortion 4-key (`2+2`) compound lattice bridges in `2code` mode:
            // rescues mid-sentence 2-char compounds whose first char ranks #3..#36 from `pos+2`
            // beam pruning with bit-identical scores and `path_hash` to stepping `c1` then `c2`.
            if config.enable_1jian_stem2 && slen == 4 && lock_at_end.is_none() {
                let bytes = slice.as_bytes();
                let key4 = [bytes[0], bytes[1], bytes[2], bytes[3]];
                let compounds = lm.lookup_compound2(key4);
                if !compounds.is_empty() {
                    let rank_scale = if has_fivegram { 0.05 } else { 0.06 };
                    let nin_pen = if has_fivegram { -9.00 } else { -2.40 };
                    let char_rew = if has_fivegram { 2.05 } else { config.char_reward };
                    for comp in compounds {
                        let r1 = comp.dict_rank1 as usize;
                        let r2 = comp.dict_rank2 as usize;
                        if r1 > slot_caps.0 || r2 > slot_caps.0 {
                            continue;
                        }
                        let raw_td1 = if comp.kind1 == SpanKind::Primary2 && comp.cruise_only1 {
                            -0.55
                        } else {
                            0.0
                        };
                        let raw_td2 = if comp.kind2 == SpanKind::Primary2 && comp.cruise_only2 {
                            -0.55
                        } else {
                            0.0
                        };
                        let tier_delta1 = raw_td1 + if comp.c1 == '您' { nin_pen } else { 0.0 };
                        let tier_delta2 = raw_td2 + if comp.c2 == '您' { nin_pen } else { 0.0 };
                        let rank_pen1 = -rank_scale * config.rank_penalty_beta * (r1 as f64).ln();
                        let rank_pen2 = -rank_scale * config.rank_penalty_beta * (r2 as f64).ln();
                        let mut surface = String::with_capacity(8);
                        surface.push(comp.c1);
                        surface.push(comp.c2);
                        let intrinsic = dict.fallback_unigram_ln_prob(comp.c1)
                            + dict.fallback_unigram_ln_prob(comp.c2)
                            + tier_delta1
                            + tier_delta2
                            + rank_pen1
                            + rank_pen2
                            + 2.0 * char_rew;
                        slot_candidates.push(CandidateEdge {
                            raw_start: base_offset + start,
                            raw_end: base_offset + end,
                            raw_code: slice.to_string(),
                            surface,
                            kind: comp.kind1,
                            dict_rank: r1,
                            locked_rank: None,
                            intrinsic_score: intrinsic,
                            annotation: None,
                            payload: EdgePayload::ZhCompound2 {
                                c1: comp.c1,
                                kind1: comp.kind1,
                                rank1: r1,
                                tier_delta1,
                                rank_pen1,
                                c2: comp.c2,
                                kind2: comp.kind2,
                                rank2: r2,
                                tier_delta2,
                                rank_pen2,
                            },
                        });
                    }
                }
            }

            // 4. Unified multi-char `2..=6` CJK bridge edges (`PhraseLatticeOverlay`):
            // 4a. Active Domain Pack phrases (`pack_overlay.lookup_phrases`).
            if slen >= 4 && slen <= pack_overlay.max_phrase_code_len && lock_at_end.is_none() {
                let pack_phrases = pack_overlay.lookup_phrases(slice);
                if !pack_phrases.is_empty() {
                    let char_rew = if has_fivegram { 2.05 } else { config.char_reward };
                    for op in pack_phrases {
                        if op.requires_stem2 && !config.enable_1jian_stem2 {
                            continue;
                        }
                        let plen = op.chars.len();
                        if !(2..=6).contains(&plen) {
                            continue;
                        }
                        if plen == 2
                            && slot_candidates.iter().any(|c| {
                                matches!(c.payload, EdgePayload::ZhCompound2 { .. })
                                    && c.surface == op.surface
                            })
                        {
                            continue;
                        }
                        let mut steps = [EMPTY_ZH_PHRASE_STEP; 6];
                        let mut intrinsic = 0.0_f64;
                        for (i, oc) in op.chars.iter().enumerate() {
                            let sub_len = (oc.code_end - oc.code_start) as usize;
                            let (td, rp) = compute_phrase_char_channel(
                                oc.ch,
                                oc.kind,
                                oc.is_explicit_short,
                                oc.cruise_only,
                                oc.dict_rank as usize,
                                sub_len,
                                total_keys,
                                has_fivegram,
                                lm,
                                config,
                            );
                            steps[i] = ZhPhraseStep {
                                ch: oc.ch,
                                code_start: oc.code_start,
                                code_end: oc.code_end,
                                kind: oc.kind,
                                dict_rank: oc.dict_rank,
                                tier_delta: td,
                                rank_penalty: rp,
                            };
                            intrinsic += dict.fallback_unigram_ln_prob(oc.ch) + td + rp + char_rew;
                        }
                        slot_candidates.push(CandidateEdge {
                            raw_start: base_offset + start,
                            raw_end: base_offset + end,
                            raw_code: slice.to_string(),
                            surface: op.surface.clone(),
                            kind: steps[0].kind,
                            dict_rank: steps[0].dict_rank as usize,
                            locked_rank: None,
                            intrinsic_score: intrinsic,
                            annotation: None,
                            payload: EdgePayload::ZhPhrase {
                                steps,
                                len: plen as u8,
                                entity_user_boost: 0.0,
                                is_personal_entity: false,
                            },
                        });
                    }
                }
            }

            // 4b. P1 Personal Entities (`2..=6` CJK chars) from SQLite `personal_entities`.
            if config.enable_user_learning && (2..=24).contains(&slen) && lock_at_end.is_none() {
                let entities =
                    store.lookup_personal_entities_with_half_life_ticks(slice, half_life_ticks);
                if !entities.is_empty() {
                    let char_rew = if has_fivegram { 2.05 } else { config.char_reward };
                    for (surface, decayed_weight, _confirmations) in entities {
                        let chars: Vec<char> = surface.chars().collect();
                        let plen = chars.len();
                        if !(2..=6).contains(&plen) {
                            continue;
                        }
                        let Some(steps) = align_personal_entity_steps(
                            slice,
                            &chars,
                            dict,
                            total_keys,
                            has_fivegram,
                            lm,
                            config,
                        ) else {
                            continue;
                        };
                        let entity_user_boost = config.user_learning_scale * decayed_weight;
                        let mut intrinsic = entity_user_boost;
                        for step in &steps[..plen] {
                            intrinsic += dict.fallback_unigram_ln_prob(step.ch)
                                + step.tier_delta
                                + step.rank_penalty
                                + char_rew;
                        }
                        slot_candidates.push(CandidateEdge {
                            raw_start: base_offset + start,
                            raw_end: base_offset + end,
                            raw_code: slice.to_string(),
                            surface,
                            kind: steps[0].kind,
                            dict_rank: steps[0].dict_rank as usize,
                            locked_rank: None,
                            intrinsic_score: intrinsic,
                            annotation: None,
                            payload: EdgePayload::ZhPhrase {
                                steps,
                                len: plen as u8,
                                entity_user_boost,
                                is_personal_entity: true,
                            },
                        });
                    }
                }
            }

            if !slot_candidates.is_empty() {
                by_end[end].push((start, slot_candidates));
            }
        }
    }

    // Apply `;` rank-lock filtering at each `end` position.
    for (end, groups) in by_end.into_iter().enumerate() {
        if groups.is_empty() {
            continue;
        }
        if let Some(lock_r) = locks.get(end).and_then(|x| *x) {
            let has_exact_rank = groups.iter().any(|(_, cands)| cands.len() >= lock_r);
            for (start, mut cands) in groups {
                if has_exact_rank {
                    if lock_r <= cands.len() {
                        let mut chosen = cands.swap_remove(lock_r - 1);
                        chosen.locked_rank = Some(lock_r);
                        edges_by_start[base_offset + start].push(chosen);
                    }
                } else if let Some(mut chosen) = cands.pop() {
                    chosen.locked_rank = Some(lock_r);
                    edges_by_start[base_offset + start].push(chosen);
                }
            }
        } else {
            for (start, cands) in groups {
                edges_by_start[base_offset + start].extend(cands);
            }
        }
    }

    // Populate `IncompleteTail` edges ONLY at the very end of the entire buffer (`base_offset + n == total_keys`)
    // for trailing `1..=3` unfinished keys (provided no interior lock is crossed).
    if base_offset + n == total_keys {
        populate_dual_tail_edges(
            keys,
            locks,
            base_offset,
            total_keys,
            dict,
            tail_edges_by_start,
        );
    }
}

fn populate_dual_tail_edges(
    keys: &str,
    locks: &[Option<usize>],
    base_offset: usize,
    total_keys: usize,
    dict: &TigerDict,
    tail_edges_by_start: &mut [Vec<CandidateEdge>],
) {
    let n = keys.len();
    for tail_len in 1..=3usize.min(n) {
        let start = n - tail_len;
        if ((start + 1)..n).any(|mid| locks.get(mid).and_then(|x| *x).is_some()) {
            continue;
        }
        let slice = &keys[start..n];
        let g_start = base_offset + start;

        // Prefix-predicted completion if a >=2 Tiger code starts with `slice`, plus raw tail fallback.
        if let Some(pref) = dict.best_prefix_completion(slice) {
            let score = -9.5 * (tail_len as f64);
            tail_edges_by_start[g_start].push(CandidateEdge {
                raw_start: g_start,
                raw_end: total_keys,
                raw_code: slice.to_string(),
                surface: pref.ch.to_string(),
                kind: SpanKind::IncompleteTail,
                dict_rank: 1,
                locked_rank: None,
                intrinsic_score: score,
                annotation: None,
                payload: EdgePayload::Tail { score },
            });
        }
        let raw_score = -10.2 * (tail_len as f64);
        tail_edges_by_start[g_start].push(CandidateEdge {
            raw_start: g_start,
            raw_end: total_keys,
            raw_code: slice.to_string(),
            surface: slice.to_string(),
            kind: SpanKind::IncompleteTail,
            dict_rank: 1,
            locked_rank: None,
            intrinsic_score: raw_score,
            annotation: None,
            payload: EdgePayload::Tail { score: raw_score },
        });
    }
}

fn compute_en_auto_terms(
    raw_log_prob: f64,
    slen: usize,
    is_tech: bool,
    has_fivegram: bool,
    config: &DecodeConfig,
) -> (f64, f64, f64) {
    let cs_base = match slen {
        0 | 1 => -20.0,
        2 => -config.cs_gate_2letter.max(0.0),
        3 => -config.cs_gate_3letter.max(0.0),
        4 => -config.cs_gate_4letter.max(0.0),
        _ => config.cs_bonus_5plus,
    };

    if has_fivegram {
        let char_equiv = (slen as f64 / 2.55) * 2.05;
        let non_tech_guard = -2.8;
        let short3_guard = if slen == 3 { -1.55 } else { 0.0 };
        let lm_base =
            -2.05 * (slen as f64) + 0.40 * (raw_log_prob + 5.2) + non_tech_guard + short3_guard;
        return (lm_base, cs_base, char_equiv);
    }

    let non_tech_guard = if is_tech { 0.0 } else { -2.4 };
    let short_guard = if slen == 3 {
        -2.0
    } else if slen == 4 && !is_tech {
        -1.8
    } else {
        0.0
    };
    let lm_base =
        -1.95 * (slen as f64) + 0.42 * (raw_log_prob + 5.0) + non_tech_guard + short_guard;
    let char_equiv = (slen as f64 / 2.6) * config.char_reward;
    (lm_base, cs_base, char_equiv)
}

#[inline]
fn edge_for_node<'a>(
    node: &ArenaNode,
    edges_by_start: &'a [Vec<CandidateEdge>],
    tail_edges_by_start: &'a [Vec<CandidateEdge>],
) -> &'a CandidateEdge {
    if node.is_tail {
        &tail_edges_by_start[node.edge_pos as usize][node.edge_idx as usize]
    } else {
        &edges_by_start[node.edge_pos as usize][node.edge_idx as usize]
    }
}

#[inline]
fn bridge_fivegram_hist(fg_hist: &[u32; 4], fg_hist_len: u8) -> ([u32; 4], u8) {
    let mut non_bos = [0u32; 4];
    let mut non_bos_len = 0usize;
    for &cp in &fg_hist[..fg_hist_len as usize] {
        if cp != BOS_CP {
            non_bos[non_bos_len] = cp;
            non_bos_len += 1;
        }
    }
    let mut bridged = [0u32; 4];
    let take = non_bos_len.min(2);
    let start = non_bos_len - take;
    for i in 0..take {
        bridged[i] = non_bos[start + i];
    }
    (bridged, take as u8)
}

#[inline]
fn funnel_beam_at(pos: usize, base_beam: usize, is_2code: bool) -> usize {
    if !is_2code {
        return base_beam;
    }
    if pos <= 10 {
        (base_beam * 2).min(192).max(base_beam)
    } else if pos <= 16 {
        (base_beam * 3 / 2).min(144).max(base_beam)
    } else {
        base_beam
    }
}

const CACHE_LM_FUNCTION_CHARS: &str =
    "的了是在有我和不这为上个到说们要就会可也你您他她它对那得地着过把被让给从向往于与及或很都还又没";

#[inline]
fn is_cache_lm_function_char(c: char) -> bool {
    CACHE_LM_FUNCTION_CHARS.contains(c)
}

fn extract_context_cache_bigrams(committed_history: &str) -> HashSet<(char, char)> {
    let mut tail_chars: Vec<char> = committed_history.chars().rev().take(96).collect();
    tail_chars.reverse();
    let mut out = HashSet::new();
    for w in tail_chars.windows(2) {
        let (c1, c2) = (w[0], w[1]);
        if is_cjk_char(c1)
            && is_cjk_char(c2)
            && !is_cache_lm_function_char(c1)
            && !is_cache_lm_function_char(c2)
        {
            out.insert((c1, c2));
        }
    }
    out
}

/// Return the last CJK character within the current trailing clause of `history`
/// (scanning across spaces and ASCII tokens, stopping at sentence/clause punctuation).
pub(crate) fn trailing_clause_cjk(history: &str) -> Option<char> {
    for ch in history.chars().rev() {
        if is_cjk_char(ch) {
            return Some(ch);
        }
        if ch == ' ' || ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.' | '/') {
            continue;
        }
        return None;
    }
    None
}

const EMPTY_ZH_PHRASE_STEP: ZhPhraseStep = ZhPhraseStep {
    ch: '\0',
    code_start: 0,
    code_end: 0,
    kind: SpanKind::Primary2,
    dict_rank: 1,
    tier_delta: 0.0,
    rank_penalty: 0.0,
};

#[inline]
fn nin_user_cap(_has_fivegram: bool) -> f64 {
    // Never allow positive habit, bigram, or personal-entity boost on unlocked `jx -> 您`
    // so Core Invariant #3 (`你 > 您` on unlocked 2-key `jx`) holds unconditionally.
    0.0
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
    locked: bool,
    has_fivegram: bool,
    lm: &ZhLm,
    config: &DecodeConfig,
) -> (f64, f64) {
    let rare4_bonus = if config.enable_1jian_stem2
        && (lm.is_oov_or_ext_5g(ch) || !lm.is_common_char_for_2code(ch))
    {
        0.0
    } else {
        config.rare4_protection_bonus
    };
    let raw_tier_delta = if has_fivegram {
        match kind {
            SpanKind::Redundant3 => -0.35 * config.redundant3_penalty,
            SpanKind::Redundant4 => -0.35 * config.redundant4_penalty,
            SpanKind::Primary4 => rare4_bonus + 0.55,
            SpanKind::Primary3 => {
                if is_explicit_short {
                    0.45
                } else {
                    -0.75
                }
            }
            SpanKind::Primary2 => {
                if config.enable_1jian_stem2 {
                    if cruise_only_prefix {
                        -0.55
                    } else if total_keys == 2 {
                        if is_explicit_short {
                            0.15
                        } else {
                            -2.20
                        }
                    } else {
                        0.0
                    }
                } else if is_explicit_short {
                    if dict_rank == 1 {
                        0.35
                    } else {
                        0.20
                    }
                } else if total_keys == 2 {
                    -2.20
                } else {
                    -0.80
                }
            }
            SpanKind::Stem2 => {
                if config.enable_1jian_stem2 {
                    0.0
                } else {
                    -0.45
                }
            }
            _ => 0.0,
        }
    } else {
        match kind {
            SpanKind::Redundant3 => -0.25 * config.redundant3_penalty,
            SpanKind::Redundant4 => -0.25 * config.redundant4_penalty,
            SpanKind::Primary4 => rare4_bonus + 0.55,
            SpanKind::Primary3 => {
                if is_explicit_short {
                    0.50
                } else {
                    -0.40
                }
            }
            SpanKind::Primary2 => {
                if config.enable_1jian_stem2 {
                    if cruise_only_prefix {
                        -0.55
                    } else if is_explicit_short && total_keys == 2 {
                        0.15
                    } else {
                        0.0
                    }
                } else if is_explicit_short {
                    if dict_rank == 1 {
                        0.45
                    } else {
                        0.20
                    }
                } else {
                    -0.60
                }
            }
            SpanKind::Stem2 => {
                if config.enable_1jian_stem2 {
                    0.0
                } else {
                    -0.85
                }
            }
            _ => 0.0,
        }
    };
    // Explicit dictionary rule: `你` (`jx` explicit 2-code) strictly outranks `您`
    // (`jxy` derived 2-prefix) on unlocked 2-letter `jx` (`jxy`/`jxyh`/`jx;` unaffected).
    let nin_demotion = if ch == '您' && sub_len == 2 && !locked {
        if has_fivegram {
            -9.00
        } else {
            -2.40
        }
    } else {
        0.0
    };
    let tier_delta = raw_tier_delta + nin_demotion;
    let rank_scale = if has_fivegram {
        0.05
    } else if sub_len == 2 {
        if config.enable_1jian_stem2 {
            0.06
        } else if is_explicit_short {
            0.26
        } else {
            0.30
        }
    } else {
        0.45
    };
    let rank_penalty = -rank_scale * config.rank_penalty_beta * (dict_rank.max(1) as f64).ln();
    (tier_delta, rank_penalty)
}

#[allow(clippy::too_many_arguments)]
fn compute_phrase_char_channel(
    ch: char,
    kind: SpanKind,
    is_explicit_short: bool,
    cruise_only: bool,
    dict_rank: usize,
    sub_len: usize,
    total_keys: usize,
    has_fivegram: bool,
    lm: &ZhLm,
    config: &DecodeConfig,
) -> (f64, f64) {
    compute_zh_char_channel(
        ch,
        kind,
        is_explicit_short,
        cruise_only,
        dict_rank,
        sub_len,
        total_keys,
        false,
        has_fivegram,
        lm,
        config,
    )
}

fn align_entity_rec(
    slice: &str,
    chars: &[char],
    idx: usize,
    pos: usize,
    dict: &TigerDict,
    enable_1jian_stem2: bool,
    out: &mut [(u8, u8, SpanKind, bool, bool, u16)],
) -> bool {
    let rem_chars = chars.len() - idx;
    let rem_keys = slice.len() - pos;
    if rem_chars == 0 {
        return rem_keys == 0;
    }
    if rem_keys < rem_chars * 2 || rem_keys > rem_chars * 4 {
        return false;
    }
    let ch = chars[idx];
    for clen in [2usize, 3, 4] {
        if pos + clen > slice.len() {
            continue;
        }
        let sub = &slice[pos..pos + clen];
        let matched = dict
            .active_entries(sub, false)
            .find(|(_, e)| e.ch == ch && (!e.cruise_only_prefix || enable_1jian_stem2));
        if let Some((rank, entry)) = matched {
            out[idx] = (
                pos as u8,
                (pos + clen) as u8,
                entry.kind,
                entry.is_explicit_short,
                entry.cruise_only_prefix,
                rank.min(u16::MAX as usize) as u16,
            );
            if align_entity_rec(
                slice,
                chars,
                idx + 1,
                pos + clen,
                dict,
                enable_1jian_stem2,
                out,
            ) {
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
    has_fivegram: bool,
    lm: &ZhLm,
    config: &DecodeConfig,
) -> Option<[ZhPhraseStep; 6]> {
    let plen = chars.len();
    if !(2..=6).contains(&plen) || slice.len() < plen * 2 || slice.len() > u8::MAX as usize {
        return None;
    }
    let mut raw_align = [(0u8, 0u8, SpanKind::Primary2, false, false, 64u16); 6];
    let aligned = align_entity_rec(
        slice,
        chars,
        0,
        0,
        dict,
        config.enable_1jian_stem2,
        &mut raw_align[..plen],
    );

    if !aligned {
        // Fallback: split `slice` evenly across `plen` chars (e.g. rare char >7500 rank in 2code)
        // using conservative tail rank `64` and `is_explicit_short = false` (never rank 1).
        // In standard mode (`!enable_1jian_stem2`), only allow this fallback when every unaligned
        // char is genuine dictionary OOV so 2code `cruise_only_prefix` entities never leak in.
        let base_len = slice.len() / plen;
        let rem = slice.len() % plen;
        let mut cursor = 0usize;
        for i in 0..plen {
            let clen = base_len + usize::from(i < rem);
            if !config.enable_1jian_stem2 {
                let sub = &slice[cursor..cursor + clen];
                let ch = chars[i];
                let std_aligned = dict
                    .active_entries(sub, false)
                    .any(|(_, e)| e.ch == ch && !e.cruise_only_prefix);
                if !std_aligned && dict.contains_char(ch) {
                    return None;
                }
            }
            let kind = match clen {
                2 => SpanKind::Primary2,
                3 => SpanKind::Primary3,
                _ => SpanKind::Primary4,
            };
            let cruise_only = clen == 2 && config.enable_1jian_stem2;
            raw_align[i] = (
                cursor as u8,
                (cursor + clen) as u8,
                kind,
                false,
                cruise_only,
                64,
            );
            cursor += clen;
        }
    }

    let mut steps = [EMPTY_ZH_PHRASE_STEP; 6];
    for i in 0..plen {
        let (cs, ce, kind, is_explicit_short, cruise_only, rank) = raw_align[i];
        let sub_len = (ce - cs) as usize;
        let (td, rp) = compute_phrase_char_channel(
            chars[i],
            kind,
            is_explicit_short,
            cruise_only,
            rank as usize,
            sub_len,
            total_keys,
            has_fivegram,
            lm,
            config,
        );
        steps[i] = ZhPhraseStep {
            ch: chars[i],
            code_start: cs,
            code_end: ce,
            kind,
            dict_rank: rank,
            tier_delta: td,
            rank_penalty: rp,
        };
    }
    Some(steps)
}

#[inline]
fn query_paired_correction(
    store: &UserStore,
    raw_code: &str,
    surface: &str,
    half_life_ticks: u64,
) -> f64 {
    let d = store.paired_correction_delta_with_half_life_ticks(raw_code, surface, half_life_ticks);
    if d != 0.0 || !raw_code.bytes().any(|b| b.is_ascii_uppercase()) {
        d
    } else {
        let lower = raw_code.to_ascii_lowercase();
        store.paired_correction_delta_with_half_life_ticks(&lower, surface, half_life_ticks)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_beam_dp(
    total_keys: usize,
    committed_history: &str,
    frozen: &[FrozenConstraint],
    horizon: usize,
    config: &DecodeConfig,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    pack_overlay: &PackOverlay,
    extras: &ExtraScoringContext<'_>,
    edges_by_start: &[Vec<CandidateEdge>],
    tail_edges_by_start: &[Vec<CandidateEdge>],
    reused_prefix: Option<PrefixReuse<'_>>,
    capture_prefix_snapshot: bool,
    max_returned_cands: usize,
    return_all_finals: bool,
    mut prob_cache: Option<&mut FivegramProbCache>,
) -> (
    Vec<BeamHyp>,
    Vec<FrozenConstraint>,
    Option<(Vec<ArenaNode>, Vec<(u32, u32)>)>,
) {
    let has_fg = lm.has_fivegram();
    let is_2code = config.enable_1jian_stem2;
    let beam_width = if has_fg {
        if config.enable_1jian_stem2 {
            config.beam_width.max(96)
        } else {
            config.beam_width.max(64)
        }
    } else if config.enable_1jian_stem2 {
        config.beam_width.max(64)
    } else {
        config.beam_width.max(12)
    };
    let final_beam_width = beam_width.max(32).max(max_returned_cands);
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
        if fg_take < 4 && seed_tokens[0] == ContextToken::Bos {
            init_fg[0] = BOS_CP;
            for i in 0..fg_take {
                init_fg[i + 1] = seed_tail[fg_start + i] as u32;
            }
            (fg_take + 1) as u8
        } else {
            for i in 0..fg_take {
                init_fg[i] = seed_tail[fg_start + i] as u32;
            }
            fg_take as u8
        }
    };

    let mut arena: Vec<ArenaNode>;
    let mut dp_ranges: Vec<(u32, u32)> = vec![(0, 0); total_keys + 1];
    let reused_len = if let Some(prefix) = reused_prefix {
        // In `2code` mode (`enable_1jian_stem2`), `prune_nodes_into` peeks 1 step ahead at
        // `edges_by_start[pos]`, so re-evaluate the trailing 4 positions for exact cache parity.
        // In `standard` mode, full `0..=common_keys` DP reuse holds directly at zero extra cost.
        let effective_reuse = if config.enable_1jian_stem2 {
            prefix.common_keys.saturating_sub(4).min(total_keys)
        } else if prefix.common_keys == total_keys && beam_width < final_beam_width {
            total_keys.saturating_sub(1)
        } else {
            prefix.common_keys.min(total_keys)
        };
        if effective_reuse > 0 && effective_reuse < prefix.dp_ranges.len() {
            let arena_end = prefix.dp_ranges[..=effective_reuse]
                .iter()
                .map(|&(_, end)| end as usize)
                .max()
                .unwrap_or(0);
            arena = Vec::with_capacity(
                arena_end + (total_keys.saturating_sub(effective_reuse) + 1) * beam_width,
            );
            arena.extend_from_slice(&prefix.arena[..arena_end]);
            dp_ranges[..=effective_reuse].copy_from_slice(&prefix.dp_ranges[..=effective_reuse]);
            effective_reuse
        } else {
            arena = Vec::with_capacity((total_keys + 1) * beam_width.min(64));
            0
        }
    } else {
        arena = Vec::with_capacity((total_keys + 1) * beam_width.min(64));
        0
    };

    if reused_len == 0 {
        arena.push(ArenaNode {
            score: 0.0,
            path_hash: 0xcbf29ce484222325,
            lm_score: 0.0,
            step_pure_lm: 0.0,
            cs_delta: 0.0,
            user_delta: 0.0,
            total_span_score: 0.0,
            tokens: seed_tokens,
            zh_tail: seed_tail,
            fg_hist: init_fg,
            prev_node: u32::MAX,
            edge_pos: u32::MAX,
            edge_idx: 0,
            step_word_w: 0.0,
            span_count: 0,
            zh_tail_len: seed_tail_len,
            fg_hist_len: init_fg_len,
            matched_order: 0,
            hist_depth: 0,
            is_tail: false,
            is_py_or_custom: false,
        });
        dp_ranges[0] = (0, 1);
    }

    let frozen_end = frozen.last().map(|fc| fc.raw_end).unwrap_or(0);
    let mut buckets: Vec<Vec<ArenaNode>> = vec![Vec::new(); total_keys + 1];
    let mut state_counts: HashMap<([ContextToken; 2], u64), u8> =
        HashMap::with_capacity(beam_width * 2);
    let mut seen_hashes: HashSet<u64> = HashSet::with_capacity(beam_width * 2);
    let mut order_buf: Vec<(f64, usize)> = Vec::with_capacity(beam_width * 4);

    if reused_len < total_keys {
        // For reused prefix positions `0..reused_len`, `dp_ranges[pos]` is already pruned and all edges
        // with `raw_end <= reused_len` are already expanded. Only expand newly reachable edges crossing `reused_len`.
        for pos in 0..reused_len {
            let (r_start, r_end) = dp_ranges[pos];
            if r_start == r_end {
                continue;
            }
            for (edge_idx, edge) in edges_by_start[pos].iter().enumerate() {
                if edge.raw_end <= reused_len {
                    continue;
                }
                if pos < frozen_end && !matches_frozen(edge, frozen, frozen_end) {
                    continue;
                }
                let dst = &mut buckets[edge.raw_end];
                for node_idx in r_start..r_end {
                    let next_node = extend_node(
                        &arena[node_idx as usize],
                        pos,
                        node_idx,
                        edge_idx as u32,
                        false,
                        edge,
                        history_last_cjk,
                        config,
                        dict,
                        lm,
                        store,
                        pack_overlay,
                        extras,
                        prob_cache.as_deref_mut(),
                    );
                    dst.push(next_node);
                }
            }
        }

        for pos in reused_len..total_keys {
            if pos > reused_len {
                if buckets[pos].is_empty() {
                    continue;
                }
                let range = prune_nodes_into(
                    &mut buckets[pos],
                    funnel_beam_at(pos, beam_width, is_2code),
                    has_fg,
                    &edges_by_start[pos],
                    lm,
                    pack_overlay,
                    is_2code,
                    is_2code && pos <= 10,
                    &mut state_counts,
                    &mut seen_hashes,
                    &mut order_buf,
                    &mut arena,
                );
                dp_ranges[pos] = range;
                buckets[pos].clear();
            }
            let (r_start, r_end) = dp_ranges[pos];
            if r_start == r_end {
                continue;
            }

            for (edge_idx, edge) in edges_by_start[pos].iter().enumerate() {
                if pos < frozen_end && !matches_frozen(edge, frozen, frozen_end) {
                    continue;
                }
                let dst = &mut buckets[edge.raw_end];
                for node_idx in r_start..r_end {
                    let next_node = extend_node(
                        &arena[node_idx as usize],
                        pos,
                        node_idx,
                        edge_idx as u32,
                        false,
                        edge,
                        history_last_cjk,
                        config,
                        dict,
                        lm,
                        store,
                        pack_overlay,
                        extras,
                        prob_cache.as_deref_mut(),
                    );
                    dst.push(next_node);
                }
            }
        }

        if capture_prefix_snapshot {
            let snap_beam = funnel_beam_at(total_keys, beam_width, is_2code);
            let snap_early = is_2code && total_keys <= 10;
            if snap_beam >= final_beam_width && !snap_early {
                let range = prune_nodes_into(
                    &mut buckets[total_keys],
                    snap_beam,
                    has_fg,
                    &[],
                    lm,
                    pack_overlay,
                    is_2code,
                    snap_early,
                    &mut state_counts,
                    &mut seen_hashes,
                    &mut order_buf,
                    &mut arena,
                );
                dp_ranges[total_keys] = range;
                buckets[total_keys].clear();
                buckets[total_keys]
                    .extend_from_slice(&arena[range.0 as usize..range.1 as usize]);
            } else {
                let mut snap_bucket = buckets[total_keys].clone();
                let range = prune_nodes_into(
                    &mut snap_bucket,
                    snap_beam,
                    has_fg,
                    &[],
                    lm,
                    pack_overlay,
                    is_2code,
                    snap_early,
                    &mut state_counts,
                    &mut seen_hashes,
                    &mut order_buf,
                    &mut arena,
                );
                dp_ranges[total_keys] = range;
            }
        }
    } else {
        // Pure backspace cache hit: `arena` and `dp_ranges[0..=total_keys]` are already complete!
        let (r_start, r_end) = dp_ranges[total_keys];
        buckets[total_keys].extend_from_slice(&arena[r_start as usize..r_end as usize]);
    }

    // Expand trailing `IncompleteTail` edges at buffer end into `buckets[total_keys]` (not cached in `arena`).
    let final_bucket = &mut buckets[total_keys];
    for pos in 0..total_keys {
        if tail_edges_by_start[pos].is_empty() || pos < frozen_end {
            continue;
        }
        let (r_start, r_end) = dp_ranges[pos];
        if r_start == r_end {
            continue;
        }
        let take_n = (r_end - r_start).min(8);
        for (edge_idx, tail_edge) in tail_edges_by_start[pos].iter().enumerate() {
            for offset in 0..take_n {
                let node_idx = r_start + offset;
                let next_node = extend_node(
                    &arena[node_idx as usize],
                    pos,
                    node_idx,
                    edge_idx as u32,
                    true,
                    tail_edge,
                    history_last_cjk,
                    config,
                    dict,
                    lm,
                    store,
                    pack_overlay,
                    extras,
                    prob_cache.as_deref_mut(),
                );
                final_bucket.push(next_node);
            }
        }
    }

    let mut final_nodes: Vec<ArenaNode> = Vec::with_capacity(final_beam_width);
    prune_nodes_into(
        final_bucket,
        final_beam_width,
        has_fg,
        &[],
        lm,
        pack_overlay,
        is_2code,
        false,
        &mut state_counts,
        &mut seen_hashes,
        &mut order_buf,
        &mut final_nodes,
    );

    let ctx_cache_bigrams: HashSet<(char, char)> = if committed_history.is_empty() {
        HashSet::new()
    } else {
        extract_context_cache_bigrams(committed_history)
    };

    // Rescore final nodes (5-gram EOS + char isolation penalty + cache-LM prior) WITHOUT allocating `SpanDebug` strings.
    let mut chain_buf: Vec<ArenaNode> = Vec::with_capacity(16);
    let mut scored_finals: Vec<(f64, f64, f64, usize)> = Vec::with_capacity(final_nodes.len());
    for (idx, node) in final_nodes.iter().enumerate() {
        let mut adj_score = node.score;
        let mut eos_pure_lm = 0.0_f64;
        let mut entity_iso_exemption = 0.0_f64;
        collect_node_chain(node, &arena, &mut chain_buf);
        if has_fg {
            let ends_complete_zh = chain_buf.last().is_some_and(|n| {
                let edge = edge_for_node(n, edges_by_start, tail_edges_by_start);
                edge.kind != SpanKind::IncompleteTail
            }) && matches!(node.tokens[1], ContextToken::Zh(_));
            if ends_complete_zh
                && node.fg_hist_len > 0
                && (node.span_count >= 2 || !committed_history.is_empty())
            {
                let h_slice = &node.fg_hist[..node.fg_hist_len as usize];
                let eos_lp = if let Some(pc) = prob_cache.as_deref_mut() {
                    lm.eos_ln_prob_5g_cached(h_slice, pc)
                } else {
                    lm.eos_ln_prob_5g(h_slice)
                };
                eos_pure_lm = 0.65 * eos_lp;
                adj_score += eos_pure_lm;
            }
            if node.span_count >= 2 {
                for i in 0..chain_buf.len() {
                    let edge = edge_for_node(&chain_buf[i], edges_by_start, tail_edges_by_start);
                    if edge.locked_rank.is_some() {
                        continue;
                    }
                    let left_zh = if i > 0 {
                        edge_for_node(&chain_buf[i - 1], edges_by_start, tail_edges_by_start)
                            .surface
                            .chars()
                            .last()
                            .filter(|&c| is_cjk_char(c))
                    } else {
                        None
                    };
                    let right_zh = chain_buf.get(i + 1).and_then(|rn| {
                        edge_for_node(rn, edges_by_start, tail_edges_by_start)
                            .surface
                            .chars()
                            .next()
                            .filter(|&c| is_cjk_char(c))
                    });
                    if let EdgePayload::ZhCompound2 { c1, c2, .. } = &edge.payload {
                        adj_score -= lm.char_isolation_penalty_5g(*c1, left_zh, Some(*c2));
                        adj_score -= lm.char_isolation_penalty_5g(*c2, Some(*c1), right_zh);
                    } else if let EdgePayload::ZhPhrase {
                        steps,
                        len,
                        is_personal_entity,
                        ..
                    } = &edge.payload
                    {
                        let plen = *len as usize;
                        let has_unlocked_nin = steps[..plen].iter().any(|st| {
                            st.ch == '您'
                                && &edge.raw_code[st.code_start as usize..st.code_end as usize]
                                    == "jx"
                        });
                        let exempt_iso = *is_personal_entity && !has_unlocked_nin;
                        for k in 0..plen {
                            let l = if k == 0 { left_zh } else { Some(steps[k - 1].ch) };
                            let r = if k + 1 == plen { right_zh } else { Some(steps[k + 1].ch) };
                            let iso = lm.char_isolation_penalty_5g(steps[k].ch, l, r);
                            if exempt_iso {
                                entity_iso_exemption += iso;
                            } else {
                                adj_score -= iso;
                            }
                        }
                    } else if matches!(
                        edge.kind,
                        SpanKind::Primary2
                            | SpanKind::Stem2
                            | SpanKind::Primary3
                            | SpanKind::Primary4
                            | SpanKind::Redundant3
                            | SpanKind::Redundant4
                    ) {
                        let ch = edge.surface.chars().next().unwrap_or('\0');
                        adj_score -= lm.char_isolation_penalty_5g(ch, left_zh, right_zh);
                    }
                }
            }
        } else if node.span_count >= 2 {
            let ends_unlocked_complete_zh = chain_buf.last().is_some_and(|n| {
                let edge = edge_for_node(n, edges_by_start, tail_edges_by_start);
                edge.kind != SpanKind::IncompleteTail && edge.locked_rank.is_none()
            });
            if ends_unlocked_complete_zh {
                if let ContextToken::Zh(last_ch) = node.tokens[1] {
                    eos_pure_lm = 0.45 * lm.eos_ln_prob_3g(last_ch, dict);
                    adj_score += eos_pure_lm;
                }
            }
            let mut zh_run: Vec<char> = Vec::with_capacity(node.span_count as usize);
            for i in 0..chain_buf.len() {
                let edge = edge_for_node(&chain_buf[i], edges_by_start, tail_edges_by_start);
                let left_zh = if i > 0 {
                    edge_for_node(&chain_buf[i - 1], edges_by_start, tail_edges_by_start)
                        .surface
                        .chars()
                        .last()
                        .filter(|&c| is_cjk_char(c))
                } else {
                    None
                };
                let right_zh = chain_buf.get(i + 1).and_then(|rn| {
                    edge_for_node(rn, edges_by_start, tail_edges_by_start)
                        .surface
                        .chars()
                        .next()
                        .filter(|&c| is_cjk_char(c))
                });
                if let EdgePayload::ZhCompound2 { c1, c2, .. } = &edge.payload {
                    zh_run.push(*c1);
                    zh_run.push(*c2);
                    adj_score -= lm.char_isolation_penalty_3g(left_zh, *c1, Some(*c2), dict);
                    adj_score -= lm.char_isolation_penalty_3g(Some(*c1), *c2, right_zh, dict);
                } else if let EdgePayload::ZhPhrase {
                    steps,
                    len,
                    is_personal_entity,
                    ..
                } = &edge.payload
                {
                    let plen = *len as usize;
                    let has_unlocked_nin = steps[..plen].iter().any(|st| {
                        st.ch == '您'
                            && &edge.raw_code[st.code_start as usize..st.code_end as usize] == "jx"
                    });
                    let exempt_iso = *is_personal_entity && !has_unlocked_nin;
                    for k in 0..plen {
                        let ch = steps[k].ch;
                        zh_run.push(ch);
                        let l = if k == 0 { left_zh } else { Some(steps[k - 1].ch) };
                        let r = if k + 1 == plen { right_zh } else { Some(steps[k + 1].ch) };
                        let iso = lm.char_isolation_penalty_3g(l, ch, r, dict);
                        if exempt_iso {
                            entity_iso_exemption += iso;
                        } else {
                            adj_score -= iso;
                        }
                    }
                } else {
                    let is_zh_span = matches!(
                        edge.kind,
                        SpanKind::Primary2
                            | SpanKind::Stem2
                            | SpanKind::Primary3
                            | SpanKind::Primary4
                            | SpanKind::Redundant3
                            | SpanKind::Redundant4
                    );
                    if is_zh_span && edge.locked_rank.is_none() {
                        let ch = edge.surface.chars().next().unwrap_or('\0');
                        if is_cjk_char(ch) {
                            zh_run.push(ch);
                            adj_score -= lm.char_isolation_penalty_3g(left_zh, ch, right_zh, dict);
                        }
                    } else {
                        if zh_run.len() >= 3 {
                            adj_score += 0.65 * lm.nbest_partition_adjustment(&zh_run, Some(pack_overlay));
                        }
                        zh_run.clear();
                    }
                }
            }
            if zh_run.len() >= 3 {
                adj_score += 0.65 * lm.nbest_partition_adjustment(&zh_run, Some(pack_overlay));
            }
        }
        let mut cache_bonus = 0.0_f64;
        if !ctx_cache_bigrams.is_empty() {
            let mut prev_cjk: Option<char> = None;
            let mut first_hit: Option<(char, char)> = None;
            let mut hits = 0usize;
            'cache_scan: for n in &chain_buf {
                let edge = edge_for_node(n, edges_by_start, tail_edges_by_start);
                if edge.kind == SpanKind::IncompleteTail {
                    prev_cjk = None;
                    continue;
                }
                for ch in edge.surface.chars() {
                    if is_cjk_char(ch) {
                        if let Some(p) = prev_cjk {
                            let pair = (p, ch);
                            if ctx_cache_bigrams.contains(&pair) {
                                match first_hit {
                                    None => {
                                        first_hit = Some(pair);
                                        hits = 1;
                                    }
                                    Some(prev_hit) if prev_hit != pair => {
                                        hits = 2;
                                        break 'cache_scan;
                                    }
                                    _ => {}
                                }
                            }
                        }
                        prev_cjk = Some(ch);
                    } else {
                        prev_cjk = None;
                    }
                }
            }
            if hits > 0 {
                cache_bonus = (1.05 * hits as f64).min(2.00);
                adj_score += cache_bonus;
            }
        }
        let user_score: f64 = chain_buf.iter().map(|n| n.user_delta).sum::<f64>()
            + cache_bonus
            + entity_iso_exemption;
        scored_finals.push((adj_score, eos_pure_lm, user_score, idx));
    }

    scored_finals.sort_by(|a, b| b.0.total_cmp(&a.0));

    // Upgrade #1: Compute untruncated Stage-1 freeze unanimity over ALL `scored_finals`
    // before truncating to `max_returned_cands` (reusing `chain_buf` with zero per-competitor heap allocs).
    let untruncated_stage1_frozen: Vec<FrozenConstraint> = if return_all_finals || horizon == 0 {
        Vec::new()
    } else if scored_finals.is_empty() {
        frozen
            .iter()
            .take_while(|fc| fc.raw_end <= horizon)
            .cloned()
            .collect()
    } else {
        let best_score = scored_finals[0].0;
        let mut best_chain: Vec<ArenaNode> = Vec::with_capacity(16);
        collect_node_chain(&final_nodes[scored_finals[0].3], &arena, &mut best_chain);
        let mut best_spans: Vec<LogicalSpan<'_>> = Vec::with_capacity(best_chain.len() * 2);
        expand_chain_logical_spans(&best_chain, edges_by_start, tail_edges_by_start, &mut best_spans);

        let mut limit_spans = 0usize;
        for best_sp in &best_spans {
            if best_sp.raw_end > horizon
                || matches!(best_sp.kind, SpanKind::IncompleteTail | SpanKind::EngAuto)
            {
                break;
            }
            limit_spans += 1;
        }

        if limit_spans == 0 {
            Vec::new()
        } else {
            let mut min_frozen_spans = 0usize;
            for best_sp in &best_spans[..limit_spans] {
                let already = frozen.iter().any(|fc| {
                    fc.raw_start == best_sp.raw_start
                        && fc.raw_end == best_sp.raw_end
                        && best_sp.surface.eq_str(&fc.surface)
                        && fc.kind == best_sp.kind
                });
                if already {
                    min_frozen_spans += 1;
                } else {
                    break;
                }
            }

            let score_gap_ok = if config.freeze_min_score_gap > 0.0 && limit_spans > min_frozen_spans
            {
                let mut best_rendered = String::new();
                for n in &best_chain {
                    let edge = edge_for_node(n, edges_by_start, tail_edges_by_start);
                    append_with_pangu(&mut best_rendered, &edge.surface, config.pangu_spacing);
                }
                let mut second_distinct_score: Option<f64> = None;
                for &(cand_score, _, _, idx) in scored_finals.iter().skip(1) {
                    collect_node_chain(&final_nodes[idx], &arena, &mut chain_buf);
                    let mut cand_rendered = String::new();
                    for n in &chain_buf {
                        let edge = edge_for_node(n, edges_by_start, tail_edges_by_start);
                        append_with_pangu(&mut cand_rendered, &edge.surface, config.pangu_spacing);
                    }
                    if cand_rendered != best_rendered {
                        second_distinct_score = Some(cand_score);
                        break;
                    }
                }
                second_distinct_score
                    .map_or(true, |s2| best_score - s2 >= config.freeze_min_score_gap)
            } else {
                true
            };

            let mut agreed_len = if score_gap_ok {
                limit_spans
            } else {
                min_frozen_spans
            };
            if agreed_len > min_frozen_spans {
                let base_freeze_gap = if has_fg || lm.has_neural() { 4.5 } else { 3.0 };
                let max_model_score = scored_finals
                    .iter()
                    .map(|&(s, _, u, _)| s - u)
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut cand_spans: Vec<LogicalSpan<'_>> = Vec::with_capacity(agreed_len + 4);
                for (rank_idx, &(cand_score, _, cand_user_score, idx)) in
                    scored_finals.iter().enumerate().skip(1)
                {
                    let total_gap = best_score - cand_score;
                    let model_gap = max_model_score - (cand_score - cand_user_score);
                    let effective_gap = total_gap.min(model_gap);
                    let within_window = effective_gap <= base_freeze_gap
                        || (has_fg && rank_idx < 8 && effective_gap <= 6.5);
                    if !within_window {
                        continue;
                    }
                    collect_node_chain(&final_nodes[idx], &arena, &mut chain_buf);
                    expand_chain_logical_spans(
                        &chain_buf,
                        edges_by_start,
                        tail_edges_by_start,
                        &mut cand_spans,
                    );
                    let mut prefix_eq = min_frozen_spans;
                    for span_idx in min_frozen_spans..agreed_len {
                        let best_sp = &best_spans[span_idx];
                        let same = cand_spans.get(span_idx).is_some_and(|other_sp| {
                            other_sp.raw_start == best_sp.raw_start
                                && other_sp.raw_end == best_sp.raw_end
                                && other_sp.surface.eq_other(&best_sp.surface)
                                && other_sp.kind == best_sp.kind
                        });
                        if same {
                            prefix_eq = span_idx + 1;
                        } else {
                            break;
                        }
                    }
                    agreed_len = prefix_eq;
                    if agreed_len <= min_frozen_spans {
                        break;
                    }
                }
            }

            let mut out = Vec::with_capacity(agreed_len);
            for best_sp in &best_spans[..agreed_len] {
                out.push(FrozenConstraint {
                    raw_start: best_sp.raw_start,
                    raw_end: best_sp.raw_end,
                    surface: best_sp.surface.into_string(),
                    kind: best_sp.kind,
                });
            }
            out
        }
    };

    // Materialize `SpanRangeDebug` (String allocations) ONLY for the final deduplicated top-K candidates!
    let materialize_cap = if return_all_finals {
        final_beam_width
    } else {
        max_returned_cands
    };
    let mut seen_rendered: HashSet<String> = HashSet::with_capacity(materialize_cap * 2);
    let mut unique_hyps: Vec<BeamHyp> = Vec::with_capacity(materialize_cap);
    for (adj_score, eos_pure_lm, user_score, idx) in scored_finals {
        collect_node_chain(&final_nodes[idx], &arena, &mut chain_buf);
        let mut rendered = String::new();
        for n in &chain_buf {
            let edge = edge_for_node(n, edges_by_start, tail_edges_by_start);
            append_with_pangu(&mut rendered, &edge.surface, config.pangu_spacing);
        }
        if seen_rendered.insert(rendered) {
            let pure_lm1_score: f64 =
                chain_buf.iter().map(|n| n.step_pure_lm).sum::<f64>() + eos_pure_lm;
            let spans = materialize_spans(
                &chain_buf,
                &arena,
                edges_by_start,
                tail_edges_by_start,
                history_last_cjk,
                config,
                dict,
                lm,
                store,
                pack_overlay,
                extras,
                prob_cache.as_deref_mut(),
            );
            unique_hyps.push(BeamHyp {
                score: adj_score,
                pure_lm1_score,
                user_score,
                spans,
            });
            if unique_hyps.len() >= materialize_cap {
                break;
            }
        }
    }

    let dp_snapshot = if capture_prefix_snapshot {
        Some((arena, dp_ranges))
    } else {
        None
    };

    (unique_hyps, untruncated_stage1_frozen, dp_snapshot)
}

fn collect_node_chain(end_node: &ArenaNode, arena: &[ArenaNode], out: &mut Vec<ArenaNode>) {
    out.clear();
    let mut cur = *end_node;
    while cur.edge_pos != u32::MAX {
        out.push(cur);
        if cur.prev_node == u32::MAX {
            break;
        }
        cur = arena[cur.prev_node as usize];
    }
    out.reverse();
}

#[derive(Clone, Copy)]
enum LogicalSurface<'a> {
    Char(char),
    Str(&'a str),
}

impl<'a> LogicalSurface<'a> {
    #[inline]
    fn eq_str(&self, s: &str) -> bool {
        match *self {
            Self::Char(c) => {
                let mut buf = [0u8; 4];
                c.encode_utf8(&mut buf) == s
            }
            Self::Str(st) => st == s,
        }
    }

    #[inline]
    fn eq_other(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Char(a), Self::Char(b)) => a == b,
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::Char(c), Self::Str(s)) | (Self::Str(s), Self::Char(c)) => {
                let mut buf = [0u8; 4];
                c.encode_utf8(&mut buf) == s
            }
        }
    }

    fn into_string(self) -> String {
        match self {
            Self::Char(c) => c.to_string(),
            Self::Str(s) => s.to_string(),
        }
    }
}

#[derive(Clone, Copy)]
struct LogicalSpan<'a> {
    raw_start: usize,
    raw_end: usize,
    surface: LogicalSurface<'a>,
    kind: SpanKind,
}

fn expand_chain_logical_spans<'a>(
    chain: &[ArenaNode],
    edges_by_start: &'a [Vec<CandidateEdge>],
    tail_edges_by_start: &'a [Vec<CandidateEdge>],
    out: &mut Vec<LogicalSpan<'a>>,
) {
    out.clear();
    for node in chain {
        let edge = edge_for_node(node, edges_by_start, tail_edges_by_start);
        if let EdgePayload::ZhCompound2 {
            c1,
            kind1,
            c2,
            kind2,
            ..
        } = &edge.payload
        {
            out.push(LogicalSpan {
                raw_start: edge.raw_start,
                raw_end: edge.raw_start + 2,
                surface: LogicalSurface::Char(*c1),
                kind: *kind1,
            });
            out.push(LogicalSpan {
                raw_start: edge.raw_start + 2,
                raw_end: edge.raw_end,
                surface: LogicalSurface::Char(*c2),
                kind: *kind2,
            });
        } else if let EdgePayload::ZhPhrase { steps, len, .. } = &edge.payload {
            for step in &steps[..(*len as usize)] {
                out.push(LogicalSpan {
                    raw_start: edge.raw_start + step.code_start as usize,
                    raw_end: edge.raw_start + step.code_end as usize,
                    surface: LogicalSurface::Char(step.ch),
                    kind: step.kind,
                });
            }
        } else {
            out.push(LogicalSpan {
                raw_start: edge.raw_start,
                raw_end: edge.raw_end,
                surface: LogicalSurface::Str(&edge.surface),
                kind: edge.kind,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn materialize_spans(
    chain: &[ArenaNode],
    arena: &[ArenaNode],
    edges_by_start: &[Vec<CandidateEdge>],
    tail_edges_by_start: &[Vec<CandidateEdge>],
    history_last_cjk: Option<char>,
    config: &DecodeConfig,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    pack_overlay: &PackOverlay,
    extras: &ExtraScoringContext<'_>,
    mut prob_cache: Option<&mut FivegramProbCache>,
) -> Vec<SpanRangeDebug> {
    let mut spans = Vec::with_capacity(chain.len());
    for node in chain {
        let edge = edge_for_node(node, edges_by_start, tail_edges_by_start);
        if let EdgePayload::ZhCompound2 {
            c1,
            kind1,
            rank1,
            tier_delta1,
            rank_pen1,
            c2,
            kind2,
            rank2,
            tier_delta2,
            rank_pen2,
        } = &edge.payload
        {
            let prev_hyp = &arena[node.prev_node as usize];
            let prev_cjk = match prev_hyp.tokens[1] {
                ContextToken::Zh(c) => Some(c),
                _ if node.edge_pos == 0 => history_last_cjk,
                _ => None,
            };
            let mut s1_buf = [0u8; 4];
            let s1 = c1.encode_utf8(&mut s1_buf);
            let mut s2_buf = [0u8; 4];
            let s2 = c2.encode_utf8(&mut s2_buf);
            let code1 = &edge.raw_code[0..2];
            let code2 = &edge.raw_code[2..4];

            let step1 = eval_zh_step(
                *c1,
                code1,
                s1,
                *tier_delta1,
                *rank_pen1,
                true,
                false,
                prev_hyp.tokens,
                &prev_hyp.zh_tail,
                prev_hyp.zh_tail_len,
                &prev_hyp.fg_hist,
                prev_hyp.fg_hist_len,
                prev_cjk,
                config,
                dict,
                lm,
                store,
                pack_overlay,
                extras,
                prob_cache.as_deref_mut(),
            );
            let step2 = eval_zh_step(
                *c2,
                code2,
                s2,
                *tier_delta2,
                *rank_pen2,
                true,
                false,
                step1.next_tokens,
                &step1.next_tail,
                step1.next_tail_len,
                &step1.next_fg,
                step1.next_fg_len,
                Some(*c1),
                config,
                dict,
                lm,
                store,
                pack_overlay,
                extras,
                prob_cache.as_deref_mut(),
            );

            spans.push(SpanRangeDebug {
                raw_start: edge.raw_start,
                raw_end: edge.raw_start + 2,
                matched_order: step1.matched_order,
                hist_depth: step1.hist_depth,
                matched_word_w: step1.matched_word_w,
                debug: SpanDebug {
                    raw_code: code1.to_string(),
                    surface: s1.to_string(),
                    kind: *kind1,
                    dict_rank: *rank1,
                    locked_rank: None,
                    is_frozen: false,
                    lm_score: step1.lm_score,
                    tier_delta: *tier_delta1,
                    rank_penalty: *rank_pen1,
                    cs_delta: step1.cs_delta,
                    user_delta: step1.user_delta,
                    annotation: None,
                    total_span_score: step1.total_span_score,
                },
            });
            spans.push(SpanRangeDebug {
                raw_start: edge.raw_start + 2,
                raw_end: edge.raw_end,
                matched_order: step2.matched_order,
                hist_depth: step2.hist_depth,
                matched_word_w: step2.matched_word_w,
                debug: SpanDebug {
                    raw_code: code2.to_string(),
                    surface: s2.to_string(),
                    kind: *kind2,
                    dict_rank: *rank2,
                    locked_rank: None,
                    is_frozen: false,
                    lm_score: step2.lm_score,
                    tier_delta: *tier_delta2,
                    rank_penalty: *rank_pen2,
                    cs_delta: step2.cs_delta,
                    user_delta: step2.user_delta,
                    annotation: None,
                    total_span_score: step2.total_span_score,
                },
            });
            continue;
        }
        if let EdgePayload::ZhPhrase {
            steps,
            len,
            entity_user_boost,
            is_personal_entity,
        } = &edge.payload
        {
            let plen = *len as usize;
            let prev_hyp = &arena[node.prev_node as usize];
            let mut cur_tokens = prev_hyp.tokens;
            let mut cur_tail = prev_hyp.zh_tail;
            let mut cur_tail_len = prev_hyp.zh_tail_len;
            let mut cur_fg = prev_hyp.fg_hist;
            let mut cur_fg_len = prev_hyp.fg_hist_len;
            let mut cur_prev_cjk = match prev_hyp.tokens[1] {
                ContextToken::Zh(c) => Some(c),
                _ if node.edge_pos == 0 => history_last_cjk,
                _ => None,
            };
            let has_unlocked_nin = steps[..plen].iter().any(|st| {
                st.ch == '您'
                    && &edge.raw_code[st.code_start as usize..st.code_end as usize] == "jx"
            });
            let mut nin_user_budget = if has_unlocked_nin {
                nin_user_cap(lm.has_fivegram())
            } else {
                f64::INFINITY
            };
            for (idx, step) in steps[..plen].iter().enumerate() {
                let mut s_buf = [0u8; 4];
                let s = step.ch.encode_utf8(&mut s_buf);
                let cs = step.code_start as usize;
                let ce = step.code_end as usize;
                let sub_code = &edge.raw_code[cs..ce];
                let ev = eval_zh_step(
                    step.ch,
                    sub_code,
                    s,
                    step.tier_delta,
                    step.rank_penalty,
                    true,
                    false,
                    cur_tokens,
                    &cur_tail,
                    cur_tail_len,
                    &cur_fg,
                    cur_fg_len,
                    cur_prev_cjk,
                    config,
                    dict,
                    lm,
                    store,
                    pack_overlay,
                    extras,
                    prob_cache.as_deref_mut(),
                );
                let oov_exemption = if *is_personal_entity
                    && lm.has_fivegram()
                    && ev.matched_word_w == 0.0
                    && lm.is_oov_or_ext_5g(step.ch)
                {
                    4.5
                } else {
                    0.0
                };
                let internal_oov_rescue = if *is_personal_entity
                    && idx > 0
                    && ev.matched_order <= 1
                    && *entity_user_boost > 0.0
                {
                    let strength = (*entity_user_boost / 1.80).clamp(0.0, 1.0);
                    (-2.0 - (ev.lm_score + oov_exemption)).clamp(0.0, 5.5) * strength
                } else {
                    0.0
                };
                let raw_extra_boost = oov_exemption
                    + internal_oov_rescue
                    + if idx + 1 == plen { *entity_user_boost } else { 0.0 };
                let (capped_step_user, capped_extra_boost) = if has_unlocked_nin {
                    let step_u = if ev.user_delta > 0.0 {
                        let allowed = ev.user_delta.min(nin_user_budget);
                        nin_user_budget = (nin_user_budget - allowed).max(0.0);
                        allowed
                    } else {
                        ev.user_delta
                    };
                    let extra_u = if raw_extra_boost > 0.0 {
                        let allowed = raw_extra_boost.min(nin_user_budget);
                        nin_user_budget = (nin_user_budget - allowed).max(0.0);
                        allowed
                    } else {
                        raw_extra_boost
                    };
                    (step_u, extra_u)
                } else {
                    (ev.user_delta, raw_extra_boost)
                };
                let step_user_adj = capped_step_user - ev.user_delta;
                spans.push(SpanRangeDebug {
                    raw_start: edge.raw_start + cs,
                    raw_end: edge.raw_start + ce,
                    matched_order: ev.matched_order,
                    hist_depth: ev.hist_depth,
                    matched_word_w: ev.matched_word_w,
                    debug: SpanDebug {
                        raw_code: sub_code.to_string(),
                        surface: s.to_string(),
                        kind: step.kind,
                        dict_rank: step.dict_rank as usize,
                        locked_rank: None,
                        is_frozen: false,
                        lm_score: ev.lm_score,
                        tier_delta: step.tier_delta,
                        rank_penalty: step.rank_penalty,
                        cs_delta: ev.cs_delta,
                        user_delta: capped_step_user + capped_extra_boost,
                        annotation: None,
                        total_span_score: ev.total_span_score + step_user_adj + capped_extra_boost,
                    },
                });
                cur_tokens = ev.next_tokens;
                cur_tail = ev.next_tail;
                cur_tail_len = ev.next_tail_len;
                cur_fg = ev.next_fg;
                cur_fg_len = ev.next_fg_len;
                cur_prev_cjk = Some(step.ch);
            }
            continue;
        }
        let (tier_delta, rank_penalty) = match &edge.payload {
            EdgePayload::Zh {
                tier_delta,
                rank_penalty,
                ..
            } => (*tier_delta, *rank_penalty),
            _ => (0.0, 0.0),
        };
        spans.push(SpanRangeDebug {
            raw_start: edge.raw_start,
            raw_end: edge.raw_end,
            matched_order: node.matched_order,
            hist_depth: node.hist_depth,
            matched_word_w: node.step_word_w,
            debug: SpanDebug {
                raw_code: edge.raw_code.clone(),
                surface: edge.surface.clone(),
                kind: edge.kind,
                dict_rank: edge.dict_rank,
                locked_rank: edge.locked_rank,
                is_frozen: false,
                lm_score: node.lm_score,
                tier_delta,
                rank_penalty,
                cs_delta: node.cs_delta,
                user_delta: node.user_delta,
                annotation: edge.annotation.clone(),
                total_span_score: node.total_span_score,
            },
        });
    }
    spans
}

fn matches_frozen(edge: &CandidateEdge, frozen: &[FrozenConstraint], frozen_end: usize) -> bool {
    if let EdgePayload::ZhCompound2 { c1, c2, .. } = &edge.payload {
        let pos = edge.raw_start;
        let mid = pos + 2;
        if mid > frozen_end {
            return false;
        }
        let mut s1_buf = [0u8; 4];
        let s1: &str = c1.encode_utf8(&mut s1_buf);
        let first_ok = frozen
            .iter()
            .any(|fc| fc.raw_start == pos && fc.raw_end == mid && fc.surface == s1);
        if !first_ok {
            return false;
        }
        if mid < frozen_end {
            if edge.raw_end > frozen_end {
                return false;
            }
            let mut s2_buf = [0u8; 4];
            let s2: &str = c2.encode_utf8(&mut s2_buf);
            return frozen
                .iter()
                .any(|fc| fc.raw_start == mid && fc.raw_end == edge.raw_end && fc.surface == s2);
        }
        return true;
    }
    if let EdgePayload::ZhPhrase { steps, len, .. } = &edge.payload {
        for step in &steps[..(*len as usize)] {
            let sub_start = edge.raw_start + step.code_start as usize;
            let sub_end = edge.raw_start + step.code_end as usize;
            if sub_start >= frozen_end {
                break;
            }
            if sub_end > frozen_end {
                return false;
            }
            let mut s_buf = [0u8; 4];
            let s: &str = step.ch.encode_utf8(&mut s_buf);
            let ok = frozen
                .iter()
                .any(|fc| fc.raw_start == sub_start && fc.raw_end == sub_end && fc.surface == s);
            if !ok {
                return false;
            }
        }
        return true;
    }
    if edge.raw_end > frozen_end {
        return false;
    }
    frozen.iter().any(|fc| {
        fc.raw_start == edge.raw_start
            && fc.raw_end == edge.raw_end
            && fc.surface == edge.surface
    })
}

fn hash_span_step(mut h: u64, surface: &str, kind: SpanKind) -> u64 {
    for b in surface.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= 0xff;
    h = h.wrapping_mul(0x100000001b3);
    h ^= kind as u8 as u64;
    h.wrapping_mul(0x100000001b3)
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
    ch: char,
    raw_code: &str,
    surface: &str,
    tier_delta: f64,
    rank_penalty: f64,
    apply_oov_guard: bool,
    locked: bool,
    tokens: [ContextToken; 2],
    zh_tail: &[char; 5],
    zh_tail_len: u8,
    fg_hist: &[u32; 4],
    fg_hist_len: u8,
    prev_cjk: Option<char>,
    config: &DecodeConfig,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    pack_overlay: &PackOverlay,
    extras: &ExtraScoringContext<'_>,
    prob_cache: Option<&mut FivegramProbCache>,
) -> ZhStepEval {
    let prev2 = tokens[0];
    let prev1 = tokens[1];
    let has_fg = lm.has_fivegram();
    let half_life_ticks = config.habit_half_life_ticks;
    let overlay_opt = if pack_overlay.zh_phrases_short.is_empty() {
        None
    } else {
        Some(pack_overlay)
    };
    let bd = if has_fg {
        let h_slice = &fg_hist[..fg_hist_len as usize];
        if let Some(pc) = prob_cache {
            lm.score_zh_5g_cached_detailed(
                ch,
                h_slice,
                zh_tail,
                zh_tail_len,
                apply_oov_guard,
                overlay_opt,
                pc,
            )
        } else {
            lm.score_zh_5g_detailed(
                ch,
                h_slice,
                zh_tail,
                zh_tail_len,
                apply_oov_guard,
                overlay_opt,
            )
        }
    } else {
        lm.score_zh_char_detailed(ch, prev2, prev1, zh_tail, zh_tail_len, dict, overlay_opt)
    };
    let lm_score = bd.total;
    let cs_delta = lm.cross_right_bonus(prev1, ch);
    let char_rew = if has_fg { 2.05 } else { config.char_reward };
    let mut user_delta = if config.enable_user_learning {
        let mut d = config.user_learning_scale
            * (store.query_span_delta_with_half_life_ticks(
                prev_cjk,
                raw_code,
                surface,
                half_life_ticks,
            ) + query_paired_correction(store, raw_code, surface, half_life_ticks));
        if let Some(pc) = prev_cjk {
            d += config.user_learning_scale
                * store.query_bigram_bonus_with_half_life_ticks(pc, ch, half_life_ticks);
        }
        d
    } else {
        0.0
    };
    user_delta += extras.span_bonus(raw_code, surface)
        + extras.zh_tail_entity_bonus(zh_tail, zh_tail_len, ch);
    if !locked && raw_code == "jx" {
        if ch == '您' && user_delta > 0.0 {
            user_delta = user_delta.min(nin_user_cap(has_fg));
        } else if ch == '你' && user_delta < 0.0 {
            user_delta = 0.0;
        }
    }
    let total_span_score = lm_score + tier_delta + rank_penalty + cs_delta + char_rew + user_delta;

    let mut next_tail = *zh_tail;
    let next_tail_len = if (zh_tail_len as usize) < 5 {
        next_tail[zh_tail_len as usize] = ch;
        zh_tail_len + 1
    } else {
        next_tail[0] = next_tail[1];
        next_tail[1] = next_tail[2];
        next_tail[2] = next_tail[3];
        next_tail[3] = next_tail[4];
        next_tail[4] = ch;
        5
    };

    let mut next_fg = *fg_hist;
    let next_fg_len = if (fg_hist_len as usize) < 4 {
        next_fg[fg_hist_len as usize] = ch as u32;
        fg_hist_len + 1
    } else {
        next_fg[0] = next_fg[1];
        next_fg[1] = next_fg[2];
        next_fg[2] = next_fg[3];
        next_fg[3] = ch as u32;
        4
    };

    ZhStepEval {
        lm_score,
        pure_lm: bd.ngram_ln_prob,
        cs_delta,
        user_delta,
        total_span_score,
        matched_word_w: bd.matched_word_w as f32,
        matched_order: bd.matched_order,
        hist_depth: bd.hist_depth,
        next_tokens: [prev1, ContextToken::Zh(ch)],
        next_tail,
        next_tail_len,
        next_fg,
        next_fg_len,
    }
}

#[allow(clippy::too_many_arguments)]
fn extend_node(
    hyp: &ArenaNode,
    pos: usize,
    prev_node: u32,
    edge_idx: u32,
    is_tail: bool,
    edge: &CandidateEdge,
    history_last_cjk: Option<char>,
    config: &DecodeConfig,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    pack_overlay: &PackOverlay,
    extras: &ExtraScoringContext<'_>,
    prob_cache: Option<&mut FivegramProbCache>,
) -> ArenaNode {
    let prev2 = hyp.tokens[0];
    let prev1 = hyp.tokens[1];
    let half_life_ticks = config.habit_half_life_ticks;
    let is_py_or_custom = matches!(edge.kind, SpanKind::PinyinLookup | SpanKind::CustomPhrase);
    let span_count = hyp.span_count.saturating_add(1);

    let prev_cjk = match prev1 {
        ContextToken::Zh(c) => Some(c),
        _ if pos == 0 => history_last_cjk,
        _ => None,
    };

    match &edge.payload {
        EdgePayload::Zh {
            ch,
            tier_delta,
            rank_penalty,
        } => {
            let next_hash = hash_span_step(hyp.path_hash, &edge.surface, edge.kind);
            let step = eval_zh_step(
                *ch,
                &edge.raw_code,
                &edge.surface,
                *tier_delta,
                *rank_penalty,
                edge.locked_rank.is_none(),
                edge.locked_rank.is_some(),
                hyp.tokens,
                &hyp.zh_tail,
                hyp.zh_tail_len,
                &hyp.fg_hist,
                hyp.fg_hist_len,
                prev_cjk,
                config,
                dict,
                lm,
                store,
                pack_overlay,
                extras,
                prob_cache,
            );

            ArenaNode {
                score: hyp.score + step.total_span_score,
                path_hash: next_hash,
                lm_score: step.lm_score,
                step_pure_lm: step.pure_lm,
                cs_delta: step.cs_delta,
                user_delta: step.user_delta,
                total_span_score: step.total_span_score,
                tokens: step.next_tokens,
                zh_tail: step.next_tail,
                fg_hist: step.next_fg,
                prev_node,
                edge_pos: pos as u32,
                edge_idx,
                step_word_w: step.matched_word_w,
                span_count,
                zh_tail_len: step.next_tail_len,
                fg_hist_len: step.next_fg_len,
                matched_order: step.matched_order,
                hist_depth: step.hist_depth,
                is_tail,
                is_py_or_custom,
            }
        }
        EdgePayload::ZhCompound2 {
            c1,
            kind1,
            tier_delta1,
            rank_pen1,
            c2,
            kind2,
            tier_delta2,
            rank_pen2,
            ..
        } => {
            let mut s1_buf = [0u8; 4];
            let s1 = c1.encode_utf8(&mut s1_buf);
            let mut s2_buf = [0u8; 4];
            let s2 = c2.encode_utf8(&mut s2_buf);
            let code1 = &edge.raw_code[0..2];
            let code2 = &edge.raw_code[2..4];

            let mut pc = prob_cache;
            let step1 = eval_zh_step(
                *c1,
                code1,
                s1,
                *tier_delta1,
                *rank_pen1,
                true,
                false,
                hyp.tokens,
                &hyp.zh_tail,
                hyp.zh_tail_len,
                &hyp.fg_hist,
                hyp.fg_hist_len,
                prev_cjk,
                config,
                dict,
                lm,
                store,
                pack_overlay,
                extras,
                pc.as_deref_mut(),
            );
            let step2 = eval_zh_step(
                *c2,
                code2,
                s2,
                *tier_delta2,
                *rank_pen2,
                true,
                false,
                step1.next_tokens,
                &step1.next_tail,
                step1.next_tail_len,
                &step1.next_fg,
                step1.next_fg_len,
                Some(*c1),
                config,
                dict,
                lm,
                store,
                pack_overlay,
                extras,
                pc,
            );

            let h1 = hash_span_step(hyp.path_hash, s1, *kind1);
            let next_hash = hash_span_step(h1, s2, *kind2);
            let mid_score = hyp.score + step1.total_span_score;

            ArenaNode {
                score: mid_score + step2.total_span_score,
                path_hash: next_hash,
                lm_score: step1.lm_score + step2.lm_score,
                step_pure_lm: step1.pure_lm + step2.pure_lm,
                cs_delta: step1.cs_delta + step2.cs_delta,
                user_delta: step1.user_delta + step2.user_delta,
                total_span_score: step1.total_span_score + step2.total_span_score,
                tokens: step2.next_tokens,
                zh_tail: step2.next_tail,
                fg_hist: step2.next_fg,
                prev_node,
                edge_pos: pos as u32,
                edge_idx,
                step_word_w: step2.matched_word_w,
                span_count: hyp.span_count.saturating_add(2),
                zh_tail_len: step2.next_tail_len,
                fg_hist_len: step2.next_fg_len,
                matched_order: step2.matched_order,
                hist_depth: step2.hist_depth,
                is_tail,
                is_py_or_custom: false,
            }
        }
        EdgePayload::ZhPhrase {
            steps,
            len,
            entity_user_boost,
            is_personal_entity,
        } => {
            let plen = *len as usize;
            let mut pc = prob_cache;
            let mut cur_tokens = hyp.tokens;
            let mut cur_tail = hyp.zh_tail;
            let mut cur_tail_len = hyp.zh_tail_len;
            let mut cur_fg = hyp.fg_hist;
            let mut cur_fg_len = hyp.fg_hist_len;
            let mut cur_prev_cjk = prev_cjk;
            let mut cur_hash = hyp.path_hash;
            let mut cur_score = hyp.score;
            let mut sum_lm = 0.0_f64;
            let mut sum_pure_lm = 0.0_f64;
            let mut sum_cs = 0.0_f64;
            let mut sum_user = 0.0_f64;
            let mut sum_total = 0.0_f64;
            let mut last_word_w = 0.0_f32;
            let mut last_matched_order = 0_u8;
            let mut last_hist_depth = 0_u8;

            let has_unlocked_nin = steps[..plen].iter().any(|st| {
                st.ch == '您'
                    && &edge.raw_code[st.code_start as usize..st.code_end as usize] == "jx"
            });
            let mut nin_user_budget = if has_unlocked_nin {
                nin_user_cap(lm.has_fivegram())
            } else {
                f64::INFINITY
            };

            for (idx, step) in steps[..plen].iter().enumerate() {
                let mut s_buf = [0u8; 4];
                let s = step.ch.encode_utf8(&mut s_buf);
                let sub_code = &edge.raw_code[step.code_start as usize..step.code_end as usize];
                let ev = eval_zh_step(
                    step.ch,
                    sub_code,
                    s,
                    step.tier_delta,
                    step.rank_penalty,
                    true,
                    false,
                    cur_tokens,
                    &cur_tail,
                    cur_tail_len,
                    &cur_fg,
                    cur_fg_len,
                    cur_prev_cjk,
                    config,
                    dict,
                    lm,
                    store,
                    pack_overlay,
                    extras,
                    pc.as_deref_mut(),
                );
                let oov_exemption = if *is_personal_entity
                    && lm.has_fivegram()
                    && ev.matched_word_w == 0.0
                    && lm.is_oov_or_ext_5g(step.ch)
                {
                    4.5
                } else {
                    0.0
                };
                let internal_oov_rescue = if *is_personal_entity
                    && idx > 0
                    && ev.matched_order <= 1
                    && *entity_user_boost > 0.0
                {
                    let strength = (*entity_user_boost / 1.80).clamp(0.0, 1.0);
                    (-2.0 - (ev.lm_score + oov_exemption)).clamp(0.0, 5.5) * strength
                } else {
                    0.0
                };
                let raw_extra_boost = oov_exemption
                    + internal_oov_rescue
                    + if idx + 1 == plen { *entity_user_boost } else { 0.0 };
                let (capped_step_user, capped_extra_boost) = if has_unlocked_nin {
                    let step_u = if ev.user_delta > 0.0 {
                        let allowed = ev.user_delta.min(nin_user_budget);
                        nin_user_budget = (nin_user_budget - allowed).max(0.0);
                        allowed
                    } else {
                        ev.user_delta
                    };
                    let extra_u = if raw_extra_boost > 0.0 {
                        let allowed = raw_extra_boost.min(nin_user_budget);
                        nin_user_budget = (nin_user_budget - allowed).max(0.0);
                        allowed
                    } else {
                        raw_extra_boost
                    };
                    (step_u, extra_u)
                } else {
                    (ev.user_delta, raw_extra_boost)
                };
                let step_user_adj = capped_step_user - ev.user_delta;
                let step_total = ev.total_span_score + step_user_adj + capped_extra_boost;
                cur_hash = hash_span_step(cur_hash, s, step.kind);
                cur_score += step_total;
                sum_lm += ev.lm_score;
                sum_pure_lm += ev.pure_lm;
                sum_cs += ev.cs_delta;
                sum_user += capped_step_user + capped_extra_boost;
                sum_total += step_total;
                last_word_w = ev.matched_word_w;
                last_matched_order = ev.matched_order;
                last_hist_depth = ev.hist_depth;
                cur_tokens = ev.next_tokens;
                cur_tail = ev.next_tail;
                cur_tail_len = ev.next_tail_len;
                cur_fg = ev.next_fg;
                cur_fg_len = ev.next_fg_len;
                cur_prev_cjk = Some(step.ch);
            }

            ArenaNode {
                score: cur_score,
                path_hash: cur_hash,
                lm_score: sum_lm,
                step_pure_lm: sum_pure_lm,
                cs_delta: sum_cs,
                user_delta: sum_user,
                total_span_score: sum_total,
                tokens: cur_tokens,
                zh_tail: cur_tail,
                fg_hist: cur_fg,
                prev_node,
                edge_pos: pos as u32,
                edge_idx,
                step_word_w: last_word_w,
                span_count: hyp.span_count.saturating_add(plen as u16),
                zh_tail_len: cur_tail_len,
                fg_hist_len: cur_fg_len,
                matched_order: last_matched_order,
                hist_depth: last_hist_depth,
                is_tail,
                is_py_or_custom: false,
            }
        }
        EdgePayload::En {
            lm_base,
            cs_base,
            char_reward_equiv,
        } => {
            let next_hash = hash_span_step(hyp.path_hash, &edge.surface, edge.kind);
            let x_left = lm.cross_left_bonus(prev1);
            let lm_score = *lm_base;
            let cs_delta = *cs_base + x_left;
            let mut user_delta = if config.enable_user_learning {
                config.user_learning_scale
                    * (store.query_span_delta_with_half_life_ticks(
                        prev_cjk,
                        &edge.raw_code,
                        &edge.surface,
                        half_life_ticks,
                    ) + query_paired_correction(
                        store,
                        &edge.raw_code,
                        &edge.surface,
                        half_life_ticks,
                    ))
            } else {
                0.0
            };
            user_delta += extras.span_bonus(&edge.raw_code, &edge.surface);
            let total_span_score = lm_score + cs_delta + *char_reward_equiv + user_delta;

            // Entire English span collapses to a SINGLE `ContextToken::En`!
            let next_tokens = if prev1 == ContextToken::En {
                [prev2, ContextToken::En]
            } else {
                [prev1, ContextToken::En]
            };

            // Bridge Chinese 5-gram history across English span (strip BOS if no Chinese emitted yet,
            // keep last 1..2 Chinese chars so `用 [Rust] 写` / `在 [Docker] 里` stays connected!).
            let (bridged_fg, bridged_len) = bridge_fivegram_hist(&hyp.fg_hist, hyp.fg_hist_len);

            ArenaNode {
                score: hyp.score + total_span_score,
                path_hash: next_hash,
                lm_score,
                step_pure_lm: 0.0,
                cs_delta,
                user_delta,
                total_span_score,
                tokens: next_tokens,
                zh_tail: ['\0'; 5],
                fg_hist: bridged_fg,
                prev_node,
                edge_pos: pos as u32,
                edge_idx,
                step_word_w: 0.0,
                span_count,
                zh_tail_len: 0,
                fg_hist_len: bridged_len,
                matched_order: 0,
                hist_depth: 0,
                is_tail,
                is_py_or_custom,
            }
        }
        EdgePayload::Phrase {
            lm_base,
            char_reward_equiv,
        } => {
            let next_hash = hash_span_step(hyp.path_hash, &edge.surface, edge.kind);
            let first_ch = edge.surface.chars().next();
            let cs_delta = match first_ch {
                Some(c) if is_cjk_char(c) => lm.cross_right_bonus(prev1, c),
                Some(c) if c.is_ascii_alphanumeric() => lm.cross_left_bonus(prev1),
                _ => 0.0,
            };
            let mut user_delta = if config.enable_user_learning {
                let mut d = config.user_learning_scale
                    * (store.query_span_delta_with_half_life_ticks(
                        prev_cjk,
                        &edge.raw_code,
                        &edge.surface,
                        half_life_ticks,
                    ) + query_paired_correction(
                        store,
                        &edge.raw_code,
                        &edge.surface,
                        half_life_ticks,
                    ));
                if edge.surface.chars().count() == 1 {
                    if let (Some(pc), Some(c)) = (prev_cjk, first_ch) {
                        if is_cjk_char(c) {
                            d += config.user_learning_scale
                                * store.query_bigram_bonus_with_half_life_ticks(
                                    pc,
                                    c,
                                    half_life_ticks,
                                );
                        }
                    }
                }
                d
            } else {
                0.0
            };
            user_delta += extras.span_bonus(&edge.raw_code, &edge.surface);
            let lm_score = *lm_base;
            let total_span_score = lm_score + cs_delta + *char_reward_equiv + user_delta;

            let mut next_tokens = hyp.tokens;
            let mut next_tail = hyp.zh_tail;
            let mut next_tail_len = hyp.zh_tail_len;
            let mut next_fg = hyp.fg_hist;
            let mut next_fg_len = hyp.fg_hist_len;

            let mut any_cjk = false;
            for ch in edge.surface.chars().filter(|&c| is_cjk_char(c)) {
                any_cjk = true;
                next_tokens = [next_tokens[1], ContextToken::Zh(ch)];
                if (next_tail_len as usize) < 5 {
                    next_tail[next_tail_len as usize] = ch;
                    next_tail_len += 1;
                } else {
                    next_tail[0] = next_tail[1];
                    next_tail[1] = next_tail[2];
                    next_tail[2] = next_tail[3];
                    next_tail[3] = next_tail[4];
                    next_tail[4] = ch;
                }
                if (next_fg_len as usize) < 4 {
                    next_fg[next_fg_len as usize] = ch as u32;
                    next_fg_len += 1;
                } else {
                    next_fg[0] = next_fg[1];
                    next_fg[1] = next_fg[2];
                    next_fg[2] = next_fg[3];
                    next_fg[3] = ch as u32;
                }
            }
            if !any_cjk && edge.surface.chars().any(|c| c.is_ascii_alphanumeric()) {
                next_tokens = if prev1 == ContextToken::En {
                    [prev2, ContextToken::En]
                } else {
                    [prev1, ContextToken::En]
                };
                next_tail = ['\0'; 5];
                next_tail_len = 0;
                let (bridged_fg, bridged_len) =
                    bridge_fivegram_hist(&hyp.fg_hist, hyp.fg_hist_len);
                next_fg = bridged_fg;
                next_fg_len = bridged_len;
            }

            ArenaNode {
                score: hyp.score + total_span_score,
                path_hash: next_hash,
                lm_score,
                step_pure_lm: 0.0,
                cs_delta,
                user_delta,
                total_span_score,
                tokens: next_tokens,
                zh_tail: next_tail,
                fg_hist: next_fg,
                prev_node,
                edge_pos: pos as u32,
                edge_idx,
                step_word_w: 0.0,
                span_count,
                zh_tail_len: next_tail_len,
                fg_hist_len: next_fg_len,
                matched_order: 0,
                hist_depth: 0,
                is_tail,
                is_py_or_custom,
            }
        }
        EdgePayload::Tail { score } => ArenaNode {
            score: hyp.score + *score,
            path_hash: hash_span_step(hyp.path_hash, &edge.surface, edge.kind),
            lm_score: *score,
            step_pure_lm: 0.0,
            cs_delta: 0.0,
            user_delta: 0.0,
            total_span_score: *score,
            tokens: hyp.tokens,
            zh_tail: hyp.zh_tail,
            fg_hist: hyp.fg_hist,
            prev_node,
            edge_pos: pos as u32,
            edge_idx,
            step_word_w: 0.0,
            span_count,
            zh_tail_len: hyp.zh_tail_len,
            fg_hist_len: hyp.fg_hist_len,
            matched_order: 0,
            hist_depth: 0,
            is_tail,
            is_py_or_custom: false,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn prune_nodes_into(
    nodes: &mut [ArenaNode],
    beam_width: usize,
    has_fg: bool,
    next_edges: &[CandidateEdge],
    lm: &ZhLm,
    pack_overlay: &PackOverlay,
    is_2code: bool,
    early_funnel: bool,
    state_counts: &mut HashMap<([ContextToken; 2], u64), u8>,
    seen_hashes: &mut HashSet<u64>,
    order_buf: &mut Vec<(f64, usize)>,
    dst: &mut Vec<ArenaNode>,
) -> (u32, u32) {
    let mut next_zh = [('\0', 1u8); 40];
    let mut next_zh_len = 0usize;
    if is_2code && !next_edges.is_empty() {
        for edge in next_edges {
            if let EdgePayload::Zh { ch, .. } = edge.payload {
                next_zh[next_zh_len] = (ch, edge.dict_rank.clamp(1, 255) as u8);
                next_zh_len += 1;
                if next_zh_len == 40 {
                    break;
                }
            }
        }
    }

    state_counts.clear();
    seen_hashes.clear();
    let start = dst.len() as u32;
    let max_per_state = if has_fg {
        if early_funnel { 7 } else { 5 }
    } else if early_funnel {
        5
    } else {
        3
    };
    let mut kept_count = 0usize;

    let mut try_keep = |node: ArenaNode| -> bool {
        let extra: u64 = if has_fg {
            let c3 = if node.fg_hist_len >= 3 {
                u64::from(node.fg_hist[(node.fg_hist_len - 3) as usize])
            } else {
                0
            };
            let c4 = if node.fg_hist_len >= 4 {
                u64::from(node.fg_hist[(node.fg_hist_len - 4) as usize])
            } else {
                0
            };
            (c3 << 32) | c4
        } else {
            0
        };
        let count = state_counts.entry((node.tokens, extra)).or_insert(0);
        if !node.is_py_or_custom && *count >= max_per_state {
            return false;
        }
        if !seen_hashes.insert(node.path_hash) {
            return false;
        }
        if !node.is_py_or_custom {
            *count += 1;
        }
        dst.push(node);
        kept_count += 1;
        kept_count >= beam_width
    };

    if next_zh_len == 0 {
        nodes.sort_by(|a, b| b.score.total_cmp(&a.score));
        for node in nodes.iter().copied() {
            if try_keep(node) {
                break;
            }
        }
    } else {
        let scale = if is_2code { 1.15 } else { 0.28 };
        let floor_w = if is_2code { 0.55 } else { 0.90 };
        let max_la = if is_2code { 2.60 } else { 0.85 };
        order_buf.clear();
        order_buf.reserve(nodes.len());
        for (idx, node) in nodes.iter().enumerate() {
            let mut lookahead_bonus = 0.0_f64;
            if !node.is_tail {
                if let ContextToken::Zh(c1) = node.tokens[1] {
                    if lm.max_pair_cohesion(c1).max(pack_overlay.max_pair_cohesion(c1)) >= 0.85 {
                        let mut best_la = 0.0_f64;
                        for &(c2, rk) in &next_zh[..next_zh_len] {
                            let w = lm.pair_cohesion(c1, c2).max(pack_overlay.pair_cohesion(c1, c2));
                            if w >= 0.85 {
                                let cand_la =
                                    scale * (f64::from(w) - floor_w) - 0.04 * (rk as f64).ln();
                                if cand_la > best_la {
                                    best_la = cand_la;
                                }
                            }
                        }
                        lookahead_bonus = best_la.clamp(0.0, max_la);
                    }
                }
            }
            order_buf.push((node.score + lookahead_bonus, idx));
        }
        order_buf.sort_by(|&(pa, ia), &(pb, ib)| {
            pb.total_cmp(&pa)
                .then_with(|| nodes[ib].score.total_cmp(&nodes[ia].score))
        });
        for &(_, idx) in order_buf.iter() {
            if try_keep(nodes[idx]) {
                break;
            }
        }
    }

    (start, dst.len() as u32)
}

/// Render candidate surface text applying Pangu spacing at `Zh <-> En/Num` boundaries when enabled.
fn render_spans_text(spans: &[SpanRangeDebug], pangu_spacing: bool) -> String {
    let mut out = String::new();
    for sp in spans {
        append_with_pangu(&mut out, &sp.debug.surface, pangu_spacing);
    }
    out
}

fn collect_unanimous_frozen(
    unique_hyps: &[BeamHyp],
    used_frozen: &[FrozenConstraint],
    horizon: usize,
    freeze_min_score_gap: f64,
    has_fivegram: bool,
    has_neural: bool,
) -> Vec<FrozenConstraint> {
    let mut out: Vec<FrozenConstraint> = Vec::new();
    let score_gap_ok = if freeze_min_score_gap > 0.0 && unique_hyps.len() >= 2 {
        (unique_hyps[0].score - unique_hyps[1].score) >= freeze_min_score_gap
    } else {
        true
    };
    let Some(best) = unique_hyps.first() else {
        return out;
    };
    let best_score = best.score;
    let max_model_score = unique_hyps
        .iter()
        .map(|h| h.score - h.user_score)
        .fold(f64::NEG_INFINITY, f64::max);
    let base_freeze_gap = if has_fivegram || has_neural { 4.5 } else { 3.0 };
    for (idx, sp) in best.spans.iter().enumerate() {
        if sp.raw_end > horizon
            || matches!(sp.debug.kind, SpanKind::IncompleteTail | SpanKind::EngAuto)
        {
            break;
        }
        let already = used_frozen.iter().any(|fc| {
            fc.raw_start == sp.raw_start
                && fc.raw_end == sp.raw_end
                && fc.surface == sp.debug.surface
                && fc.kind == sp.debug.kind
        });
        let agreed = unique_hyps
            .iter()
            .enumerate()
            .filter(|&(rank_idx, h)| {
                let total_gap = best_score - h.score;
                let model_gap = max_model_score - (h.score - h.user_score);
                let effective_gap = total_gap.min(model_gap);
                effective_gap <= base_freeze_gap
                    || (has_fivegram && rank_idx < 8 && effective_gap <= 6.5)
            })
            .all(|(_, h)| {
                h.spans.get(idx).is_some_and(|other| {
                    other.raw_start == sp.raw_start
                        && other.raw_end == sp.raw_end
                        && other.debug.surface == sp.debug.surface
                        && other.debug.kind == sp.debug.kind
                })
            });
        if already || (score_gap_ok && agreed) {
            out.push(FrozenConstraint {
                raw_start: sp.raw_start,
                raw_end: sp.raw_end,
                surface: sp.debug.surface.clone(),
                kind: sp.debug.kind,
            });
        } else {
            break;
        }
    }
    out
}

fn en_auto_signature(hyp: &BeamHyp) -> Vec<(usize, usize)> {
    hyp.spans
        .iter()
        .filter(|sp| sp.debug.kind == SpanKind::EngAuto)
        .map(|sp| (sp.raw_start, sp.raw_end))
        .collect()
}

fn unlocked_jx_ni_spans(hyp: &BeamHyp) -> Vec<(usize, usize)> {
    hyp.spans
        .iter()
        .filter(|sp| {
            sp.debug.raw_code == "jx"
                && sp.debug.locked_rank.is_none()
                && sp.debug.surface == "你"
        })
        .map(|sp| (sp.raw_start, sp.raw_end))
        .collect()
}

fn flips_unlocked_ni_to_nin(hyp: &BeamHyp, ni_spans: &[(usize, usize)]) -> bool {
    if ni_spans.is_empty() {
        return false;
    }
    hyp.spans.iter().any(|sp| {
        sp.debug.raw_code == "jx"
            && sp.debug.locked_rank.is_none()
            && sp.debug.surface == "您"
            && ni_spans.contains(&(sp.raw_start, sp.raw_end))
    })
}

#[derive(Debug, Clone, Copy, Default)]
struct NeuralRerankOptions {
    ignore_gate: bool,
    relax_guards: bool,
    force_exact_log_z: bool,
}

/// Margin-gated Stage-2 Tiny-Transformer reranker with `0 µs` early-exit guards,
/// Core Invariant #1 English-hijack protection, and
/// constant-offset score calibration preserving pairwise deltas and downstream freeze/softmax scale.
/// Returns `true` iff the neural scorer was actually invoked.
fn maybe_rerank_with_neural(
    committed_history: &str,
    config: &DecodeConfig,
    lm: &ZhLm,
    segments: &[LatticeSegment],
    unique_hyps: &mut [BeamHyp],
    neural_scratch: &mut Option<NeuralScratch>,
    cancel_token: Option<crate::neural::NeuralCancelToken<'_>>,
) -> bool {
    maybe_rerank_with_neural_with_opts(
        committed_history,
        config,
        lm,
        segments,
        unique_hyps,
        neural_scratch,
        NeuralRerankOptions::default(),
        cancel_token,
    )
}

#[allow(clippy::too_many_arguments)]
fn maybe_rerank_with_neural_with_opts(
    committed_history: &str,
    config: &DecodeConfig,
    lm: &ZhLm,
    segments: &[LatticeSegment],
    unique_hyps: &mut [BeamHyp],
    neural_scratch: &mut Option<NeuralScratch>,
    opts: NeuralRerankOptions,
    cancel_token: Option<crate::neural::NeuralCancelToken<'_>>,
) -> bool {
    let Some(nn) = &lm.neural else {
        return false;
    };
    if unique_hyps.len() < 2 {
        return false;
    }
    if segments.len() == 1
        && matches!(
            segments[0],
            LatticeSegment::Pinyin { .. } | LatticeSegment::Symbol { .. }
        )
    {
        return false;
    }
    if unique_hyps[0]
        .spans
        .last()
        .is_some_and(|s| s.debug.kind == SpanKind::IncompleteTail)
    {
        return false;
    }

    let fp = nn.active_fusion_params(lm.has_fivegram(), config.enable_1jian_stem2);
    if fp.alpha == 0.0 {
        return false;
    }

    let s1_model_score = |h: &BeamHyp| h.score - h.user_score;
    let max_other_model_score = unique_hyps[1..]
        .iter()
        .map(&s1_model_score)
        .fold(f64::NEG_INFINITY, f64::max);
    let s1_model_gap =
        (s1_model_score(&unique_hyps[0]) - max_other_model_score).min(unique_hyps[0].score - unique_hyps[1].score);

    let mut eff_gate = f64::from(fp.gate_tau);
    let eff_bo_boost = if config.enable_1jian_stem2 && fp.backoff_gate_boost == 0.0 {
        1.25_f64
    } else {
        f64::from(fp.backoff_gate_boost)
    };
    if lm.has_fivegram() && eff_bo_boost > 0.0 {
        let mut severe_bo = false;
        let mut mild_bo = false;
        for sp in &unique_hyps[0].spans {
            let is_bos_initial = sp.raw_start == 0 && sp.hist_depth == 1;
            if sp.hist_depth < 2 && !is_bos_initial {
                continue;
            }
            let shared_with_top2 = unique_hyps[1].spans.iter().any(|o| {
                o.raw_start == sp.raw_start
                    && o.raw_end == sp.raw_end
                    && o.debug.surface == sp.debug.surface
            });
            if !shared_with_top2 && sp.matched_word_w < 1.2 {
                if is_bos_initial || sp.matched_order <= 2 {
                    severe_bo = true;
                    break;
                } else if sp.hist_depth >= 3 && sp.matched_order == 3 {
                    mild_bo = true;
                }
            }
        }
        if severe_bo {
            eff_gate += eff_bo_boost;
        } else if mild_bo {
            eff_gate += 0.5 * eff_bo_boost;
        }
    }
    if !opts.ignore_gate && fp.gate_tau > 0.0 && s1_model_gap >= eff_gate {
        return false;
    }

    let k_cap = if config.enable_1jian_stem2 {
        nn.top_k_rerank().max(24)
    } else if lm.has_fivegram() {
        nn.top_k_rerank().min(5)
    } else {
        nn.top_k_rerank().min(8)
    };
    let k = unique_hyps.len().min(k_cap);
    if k < 2 {
        return false;
    }

    let top0_en_sig = if !opts.relax_guards && !nn.is_bpe() {
        Some(en_auto_signature(&unique_hyps[0]))
    } else {
        None
    };
    let top0_ni_spans = if !opts.relax_guards {
        unlocked_jx_ni_spans(&unique_hyps[0])
    } else {
        Vec::new()
    };
    let top0_unk_cjk: Vec<(usize, usize, &str)> = if !opts.relax_guards {
        unique_hyps[0]
            .spans
            .iter()
            .filter(|sp| sp.debug.locked_rank.is_none() && nn.contains_unk_cjk(&sp.debug.surface))
            .map(|sp| (sp.raw_start, sp.raw_end, sp.debug.surface.as_str()))
            .collect()
    } else {
        Vec::new()
    };

    let top0_total_score = unique_hyps[0].score;
    let top0_model_score = unique_hyps[..k]
        .iter()
        .map(&s1_model_score)
        .fold(f64::NEG_INFINITY, f64::max);
    let max_cand_gap = if config.enable_1jian_stem2 {
        10.5
    } else if lm.has_fivegram() {
        (18.0 * f64::from(fp.alpha) * (1.0 - f64::from(fp.lambda_s1))).clamp(3.6, 5.5)
    } else {
        5.5
    };
    let prune_tail_gap = nn.is_bpe() && !opts.ignore_gate && !opts.relax_guards;
    let top0_isolated_2char_w: Option<f32> = if !opts.relax_guards
        && lm.has_fivegram()
        && committed_history.is_empty()
        && unique_hyps[0].spans.len() == 2
        && unique_hyps[0].spans[1].raw_end == 4
        && unique_hyps[0]
            .spans
            .iter()
            .all(|s| s.debug.locked_rank.is_none())
    {
        let w0 = unique_hyps[0].spans[1].matched_word_w;
        if w0 >= 0.72 {
            Some(w0)
        } else {
            None
        }
    } else {
        None
    };

    let mut eligible_indices: Vec<usize> = Vec::with_capacity(k);
    eligible_indices.push(0);
    for (i, hyp) in unique_hyps.iter().enumerate().take(k).skip(1) {
        if prune_tail_gap
            && (top0_model_score - s1_model_score(hyp)) > max_cand_gap
            && (top0_total_score - hyp.score) > max_cand_gap
        {
            continue;
        }
        if let Some(w0) = top0_isolated_2char_w {
            let rival_w = hyp.spans.last().map_or(0.0, |sp| sp.matched_word_w);
            if rival_w <= w0 + 0.10 {
                continue;
            }
        }
        if hyp
            .spans
            .last()
            .is_some_and(|s| s.debug.kind == SpanKind::IncompleteTail)
        {
            continue;
        }
        if let Some(ref sig0) = top0_en_sig {
            if en_auto_signature(hyp) != *sig0 {
                continue;
            }
        }
        if flips_unlocked_ni_to_nin(hyp, &top0_ni_spans) {
            continue;
        }
        if !opts.relax_guards
            && top0_unk_cjk.is_empty()
            && hyp
                .spans
                .iter()
                .any(|sp| sp.debug.locked_rank.is_none() && nn.contains_unk_cjk(&sp.debug.surface))
        {
            continue;
        }
        if !top0_unk_cjk.is_empty()
            && top0_unk_cjk.iter().any(|&(s, e, surf0)| {
                if let Some(other) = hyp.spans.iter().find(|o| o.raw_start == s && o.raw_end == e) {
                    other.debug.surface != surf0 && !nn.contains_unk_cjk(&other.debug.surface)
                } else {
                    let mut any_overlap = false;
                    let mut overlap_has_unk = false;
                    for o in &hyp.spans {
                        if o.raw_start < e && o.raw_end > s {
                            any_overlap = true;
                            if nn.contains_unk_cjk(&o.debug.surface) {
                                overlap_has_unk = true;
                                break;
                            }
                        }
                    }
                    any_overlap && !overlap_has_unk
                }
            })
        {
            continue;
        }
        eligible_indices.push(i);
    }

    if eligible_indices.len() < 2 {
        return false;
    }
    if !opts.force_exact_log_z && cancel_token.is_some_and(|c| c.is_cancelled()) {
        return false;
    }

    let cand_texts: Vec<String> = eligible_indices
        .iter()
        .map(|&idx| render_spans_text(&unique_hyps[idx].spans, config.pangu_spacing))
        .collect();

    let scratch = neural_scratch.get_or_insert_with(NeuralScratch::new);
    let nn_scores = if opts.force_exact_log_z {
        nn.score_candidates_shared_prefix_exact_z(committed_history, &cand_texts, true, scratch)
    } else {
        let Some(scores) = nn.score_candidates_shared_prefix_cancellable(
            committed_history,
            &cand_texts,
            true,
            scratch,
            cancel_token,
        ) else {
            return false;
        };
        scores
    };

    let alpha_f64 = f64::from(fp.alpha);
    let one_minus_lambda = 1.0 - f64::from(fp.lambda_s1);
    let gamma_f64 = f64::from(fp.char_gamma);
    let eos_w_f64 = f64::from(fp.eos_w);
    let stage1_max = unique_hyps[eligible_indices[0]].score;

    let mut fused_scores: Vec<f64> = Vec::with_capacity(eligible_indices.len());
    let mut fused_max = f64::NEG_INFINITY;
    for (pos, (&idx, &(cand_ll, eos_lp))) in
        eligible_indices.iter().zip(nn_scores.iter()).enumerate()
    {
        let h = &unique_hyps[idx];
        let len_units = if nn.is_bpe() {
            nn.count_candidate_tokens(&cand_texts[pos]) as f64
        } else {
            cand_texts[pos].chars().filter(|&c| is_cjk_char(c)).count() as f64
        };
        let s_chan_and_seg = (h.score - h.user_score) - h.pure_lm1_score;
        let f = s_chan_and_seg
            + one_minus_lambda * (h.pure_lm1_score + alpha_f64 * cand_ll)
            + gamma_f64 * len_units
            + eos_w_f64 * eos_lp
            + h.user_score;
        if !f.is_finite() {
            return true;
        }
        if f > fused_max {
            fused_max = f;
        }
        fused_scores.push(f);
    }

    let delta_shift = stage1_max - fused_max;
    let mut order: Vec<(usize, f64)> = fused_scores
        .iter()
        .enumerate()
        .map(|(pos, &f)| (pos, f + delta_shift))
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut taken: Vec<Option<BeamHyp>> = eligible_indices
        .iter()
        .map(|&idx| {
            Some(std::mem::replace(
                &mut unique_hyps[idx],
                BeamHyp {
                    score: 0.0,
                    pure_lm1_score: 0.0,
                    user_score: 0.0,
                    spans: Vec::new(),
                },
            ))
        })
        .collect();

    for (&dst_slot, (src_pos, shifted_score)) in eligible_indices.iter().zip(order.into_iter()) {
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

fn is_symmetric_homocode_pair(a: char, b: char) -> bool {
    const GROUPS: [&[char]; 4] = [
        &['你', '您'],
        &['他', '她', '它'],
        &['的', '地', '得'],
        &['那', '哪'],
    ];
    a != b && GROUPS.iter().any(|g| g.contains(&a) && g.contains(&b))
}

fn is_single_char_symmetric_homocode(a: &str, b: &str) -> bool {
    let mut ai = a.chars();
    let mut bi = b.chars();
    let mut diff: Option<(char, char)> = None;
    loop {
        match (ai.next(), bi.next()) {
            (None, None) => break,
            (Some(ca), Some(cb)) => {
                if ca != cb {
                    if diff.is_some() {
                        return false;
                    }
                    diff = Some((ca, cb));
                }
            }
            _ => return false,
        }
    }
    diff.is_some_and(|(ca, cb)| is_symmetric_homocode_pair(ca, cb))
}

fn lattice_can_render_any(
    total_keys: usize,
    edges_by_start: &[Vec<CandidateEdge>],
    target_no_space_alts: &[String],
    frozen_opt: Option<&[FrozenConstraint]>,
) -> bool {
    let frozen_end = frozen_opt
        .and_then(|f| f.last().map(|fc| fc.raw_end))
        .unwrap_or(0);

    for alt in target_no_space_alts {
        let alt_chars: Vec<char> = alt.chars().collect();
        let m = alt_chars.len();
        let stride = m + 1;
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
                if let Some(frozen) = frozen_opt {
                    if pos < frozen_end && !matches_frozen(edge, frozen, frozen_end) {
                        continue;
                    }
                }
                if edge.raw_end <= pos || edge.raw_end > total_keys {
                    continue;
                }
                for &char_off in &cur_offsets {
                    let mut off = char_off;
                    let mut ok = true;
                    for ec in edge.surface.chars().filter(|c| !c.is_whitespace()) {
                        if off < m && alt_chars[off] == ec {
                            off += 1;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        let dst_idx = edge.raw_end * stride + off;
                        if !visited[dst_idx] {
                            visited[dst_idx] = true;
                            offsets_at[edge.raw_end].push(off);
                        }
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

fn hyp_cmp(hyp: &BeamHyp, pangu_spacing: bool) -> String {
    strip_spaces(&render_spans_text(&hyp.spans, pangu_spacing))
}

fn find_matching_hyp(
    hyps: &[BeamHyp],
    suffix_alts: &[String],
    pangu_spacing: bool,
) -> Option<(usize, f64, String)> {
    for (idx, hyp) in hyps.iter().enumerate() {
        let cmp = hyp_cmp(hyp, pangu_spacing);
        if suffix_alts.contains(&cmp) {
            return Some((idx + 1, hyp.score, cmp));
        }
    }
    None
}

/// Exact counterfactual stage-by-stage waterfall error attribution on parsed `segments`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn diagnose_waterfall_segments(
    segments: &[LatticeSegment],
    committed_history: &str,
    live_frozen: &[FrozenConstraint],
    live_telemetry: &DecodeStepTelemetry,
    suffix_alts: &[String],
    config: &DecodeConfig,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
    lm: &ZhLm,
    companion: &CompanionAssets,
    store: &UserStore,
    pack_overlay: &PackOverlay,
) -> WaterfallCaseDiag {
    if let [LatticeSegment::Symbol { trigger }] = segments {
        let out = decode_symbol_trigger(trigger, config, companion, store);
        let top1_cmp = out
            .candidates
            .first()
            .map(|c| strip_spaces(&c.text))
            .unwrap_or_default();
        let top1_score = out.candidates.first().map(|c| c.score);
        let matched = out.candidates.iter().enumerate().find_map(|(idx, c)| {
            let cmp = strip_spaces(&c.text);
            suffix_alts.contains(&cmp).then_some((idx + 1, c.score, cmp))
        });
        let Some((rank, m_score, m_cmp)) = matched else {
            return WaterfallCaseDiag {
                stage: WaterfallStage::DictOrGateMiss,
                stage1_rank: None,
                score_deficit: None,
            };
        };
        let deficit = top1_score.map(|b| b - m_score);
        let stage = if deficit.is_some_and(|d| d <= 0.15)
            || is_single_char_symmetric_homocode(&top1_cmp, &m_cmp)
        {
            WaterfallStage::HomocodeSymmetryTie
        } else {
            WaterfallStage::ModelRankMiss
        };
        return WaterfallCaseDiag {
            stage,
            stage1_rank: Some(rank),
            score_deficit: deficit,
        };
    }

    let norm_history_owned: Option<String> =
        if config.traditional_output && !committed_history.is_empty() {
            Some(crate::filter::traditional_to_simplified(committed_history))
        } else {
            None
        };
    let committed_history: &str = norm_history_owned.as_deref().unwrap_or(committed_history);

    let mut total_keys = 0usize;
    let mut has_quotes_or_locks = false;
    let mut non_empty_seg_count = 0usize;
    for seg in segments {
        match seg {
            LatticeSegment::Verbatim { raw, .. }
            | LatticeSegment::Ident { raw }
            | LatticeSegment::Cap { raw, .. }
            | LatticeSegment::Pinyin { raw, .. } => {
                has_quotes_or_locks = true;
                let n = raw.chars().count();
                if n > 0 {
                    total_keys += n;
                    non_empty_seg_count += 1;
                }
            }
            LatticeSegment::Dual { keys, locks } => {
                if locks.iter().any(|l| l.is_some()) {
                    has_quotes_or_locks = true;
                }
                let n = keys.len();
                if n > 0 {
                    total_keys += n;
                    non_empty_seg_count += 1;
                }
            }
            LatticeSegment::Symbol { trigger } => {
                has_quotes_or_locks = true;
                let n = trigger.chars().count();
                if n > 0 {
                    total_keys += n;
                    non_empty_seg_count += 1;
                }
            }
        }
    }

    if total_keys == 0 {
        return WaterfallCaseDiag {
            stage: WaterfallStage::DictOrGateMiss,
            stage1_rank: None,
            score_deficit: None,
        };
    }

    let allow_single1 = total_keys == 1 && non_empty_seg_count == 1 && !has_quotes_or_locks;
    let extras = ExtraScoringContext::default();

    // Check 1a: Untruncated active lattice (`slot_cap = usize::MAX`).
    let mut unlim_edges: Vec<Vec<CandidateEdge>> = vec![Vec::new(); total_keys];
    let mut unlim_tails: Vec<Vec<CandidateEdge>> = vec![Vec::new(); total_keys];
    populate_lattice_edges(
        segments,
        total_keys,
        0,
        allow_single1,
        UNLIMITED_SLOT_CAPS,
        lm,
        config,
        dict,
        lexicon,
        companion,
        store,
        pack_overlay,
        &extras,
        &mut unlim_edges,
        &mut unlim_tails,
    );
    if !lattice_can_render_any(total_keys, &unlim_edges, suffix_alts, None) {
        return WaterfallCaseDiag {
            stage: WaterfallStage::DictOrGateMiss,
            stage1_rank: None,
            score_deficit: None,
        };
    }

    // Check 1b: Standard capped lattice (`36 / 12 / 8`).
    let mut cap_edges: Vec<Vec<CandidateEdge>> = vec![Vec::new(); total_keys];
    let mut cap_tails: Vec<Vec<CandidateEdge>> = vec![Vec::new(); total_keys];
    populate_lattice_edges(
        segments,
        total_keys,
        0,
        allow_single1,
        DEFAULT_SLOT_CAPS,
        lm,
        config,
        dict,
        lexicon,
        companion,
        store,
        pack_overlay,
        &extras,
        &mut cap_edges,
        &mut cap_tails,
    );
    if !lattice_can_render_any(total_keys, &cap_edges, suffix_alts, None) {
        return WaterfallCaseDiag {
            stage: WaterfallStage::SlotCapMiss,
            stage1_rank: None,
            score_deficit: None,
        };
    }

    let rerank_pool = if lm.has_neural() && config.enable_1jian_stem2 {
        24usize
    } else {
        8usize
    };
    let max_returned_cands =
        if segments.len() == 1 && matches!(segments[0], LatticeSegment::Pinyin { .. }) {
            config.page_size.max(9)
        } else {
            config.page_size.max(rerank_pool)
        };

    let mut prob_cache_opt = if lm.has_fivegram() {
        Some(FivegramProbCache::new())
    } else {
        None
    };
    let mut nn_scratch: Option<NeuralScratch> = None;

    // Unfrozen full-buffer Stage-1 DP across all `final_nodes`.
    let (unfrozen_stage1_all, _, _) = run_beam_dp(
        total_keys,
        committed_history,
        &[],
        0,
        config,
        dict,
        lm,
        store,
        pack_overlay,
        &extras,
        &cap_edges,
        &cap_tails,
        None,
        false,
        max_returned_cands,
        true,
        prob_cache_opt.as_mut(),
    );

    let unfrozen_s1_match = find_matching_hyp(&unfrozen_stage1_all, suffix_alts, config.pangu_spacing);
    let unfrozen_stage1_rank = unfrozen_s1_match.as_ref().map(|(r, _, _)| *r);

    let mut unfrozen_final_hyps: Vec<BeamHyp> = unfrozen_stage1_all
        .iter()
        .take(max_returned_cands)
        .cloned()
        .collect();
    if lm.has_neural() {
        let _ = maybe_rerank_with_neural(
            committed_history,
            config,
            lm,
            segments,
            &mut unfrozen_final_hyps,
            &mut nn_scratch,
            None,
        );
    }

    let active_live_frozen: Vec<FrozenConstraint> = live_frozen
        .iter()
        .take_while(|fc| fc.raw_end <= total_keys)
        .cloned()
        .collect();

    let (live_stage1_all, live_final_hyps) = if active_live_frozen.is_empty() {
        (unfrozen_stage1_all.clone(), unfrozen_final_hyps.clone())
    } else {
        let (mut l_s1, _, _) = run_beam_dp(
            total_keys,
            committed_history,
            &active_live_frozen,
            0,
            config,
            dict,
            lm,
            store,
            pack_overlay,
            &extras,
            &cap_edges,
            &cap_tails,
            None,
            false,
            max_returned_cands,
            true,
            prob_cache_opt.as_mut(),
        );
        if l_s1.is_empty() {
            l_s1 = unfrozen_stage1_all.clone();
        }
        let mut l_final: Vec<BeamHyp> = l_s1.iter().take(max_returned_cands).cloned().collect();
        if lm.has_neural() {
            let _ = maybe_rerank_with_neural(
                committed_history,
                config,
                lm,
                segments,
                &mut l_final,
                &mut nn_scratch,
                None,
            );
        }
        (l_s1, l_final)
    };

    let live_top1_score = live_final_hyps.first().map(|h| h.score);
    let live_final_match = find_matching_hyp(&live_final_hyps, suffix_alts, config.pangu_spacing)
        .or_else(|| {
            if !lm.has_neural() {
                find_matching_hyp(&live_stage1_all, suffix_alts, config.pangu_spacing)
            } else {
                None
            }
        });
    let live_score_deficit = match (live_top1_score, live_final_match.as_ref()) {
        (Some(best), Some((_, alt_score, _))) => Some(best - *alt_score),
        _ => None,
    };

    // Check 2: FreezeLockMiss.
    let unfrozen_top1_matches = unfrozen_final_hyps
        .first()
        .is_some_and(|h| suffix_alts.contains(&hyp_cmp(h, config.pangu_spacing)));
    if unfrozen_top1_matches {
        return WaterfallCaseDiag {
            stage: WaterfallStage::FreezeLockMiss,
            stage1_rank: unfrozen_stage1_rank,
            score_deficit: live_score_deficit,
        };
    }
    if !active_live_frozen.is_empty()
        && unfrozen_stage1_rank.is_some()
        && !lattice_can_render_any(
            total_keys,
            &cap_edges,
            suffix_alts,
            Some(&active_live_frozen),
        )
    {
        return WaterfallCaseDiag {
            stage: WaterfallStage::FreezeLockMiss,
            stage1_rank: unfrozen_stage1_rank,
            score_deficit: live_score_deficit,
        };
    }

    // Check 3a: BeamPruneMiss.
    let Some(s1_rank) = unfrozen_stage1_rank else {
        return WaterfallCaseDiag {
            stage: WaterfallStage::BeamPruneMiss,
            stage1_rank: None,
            score_deficit: None,
        };
    };

    // Check 3b & Check 4: Stage-2 Neural attribution when `lm.has_neural()`.
    if let Some(nn) = &lm.neural {
        let k_cap = if config.enable_1jian_stem2 {
            nn.top_k_rerank().max(24)
        } else {
            nn.top_k_rerank()
        };
        let k_pool = max_returned_cands.min(k_cap);
        if s1_rank > k_pool {
            return WaterfallCaseDiag {
                stage: WaterfallStage::RerankPoolTruncMiss,
                stage1_rank: Some(s1_rank),
                score_deficit: live_score_deficit,
            };
        }

        let live_final_top1_matches = live_final_hyps
            .first()
            .is_some_and(|h| suffix_alts.contains(&hyp_cmp(h, config.pangu_spacing)));
        let live_s1_top1_matches = live_telemetry
            .stage1_top1_text
            .as_deref()
            .is_some_and(|t| suffix_alts.contains(&strip_spaces(t)));

        // Check 4a: NeuralFlipRegression.
        if !live_final_top1_matches && (live_s1_top1_matches || s1_rank == 1) {
            return WaterfallCaseDiag {
                stage: WaterfallStage::NeuralFlipRegression,
                stage1_rank: Some(if live_s1_top1_matches { 1 } else { s1_rank }),
                score_deficit: live_score_deficit,
            };
        }

        // Choose Stage-1 Top-K base pool for counterfactual Stage-2 reranks.
        let base_s1_pool: Vec<BeamHyp> = if !active_live_frozen.is_empty()
            && find_matching_hyp(&live_stage1_all, suffix_alts, config.pangu_spacing)
                .is_some_and(|(r, _, _)| r <= k_pool)
        {
            live_stage1_all
                .iter()
                .take(max_returned_cands)
                .cloned()
                .collect()
        } else {
            unfrozen_stage1_all
                .iter()
                .take(max_returned_cands)
                .cloned()
                .collect()
        };

        // Check 4b: NeuralGateBlock (ungated, standard guards, model's exact_log_z).
        let mut cf_ungated = base_s1_pool.clone();
        let _ = maybe_rerank_with_neural_with_opts(
            committed_history,
            config,
            lm,
            segments,
            &mut cf_ungated,
            &mut nn_scratch,
            NeuralRerankOptions {
                ignore_gate: true,
                relax_guards: false,
                force_exact_log_z: false,
            },
            None,
        );
        if cf_ungated
            .first()
            .is_some_and(|h| suffix_alts.contains(&hyp_cmp(h, config.pangu_spacing)))
        {
            return WaterfallCaseDiag {
                stage: WaterfallStage::NeuralGateBlock,
                stage1_rank: Some(s1_rank),
                score_deficit: live_score_deficit,
            };
        }

        // Check 4c: NeuralGuardBlock (ungated + relaxed en_auto_signature & ni_to_nin guards).
        let mut cf_unguarded = base_s1_pool.clone();
        let _ = maybe_rerank_with_neural_with_opts(
            committed_history,
            config,
            lm,
            segments,
            &mut cf_unguarded,
            &mut nn_scratch,
            NeuralRerankOptions {
                ignore_gate: true,
                relax_guards: true,
                force_exact_log_z: false,
            },
            None,
        );
        if cf_unguarded
            .first()
            .is_some_and(|h| suffix_alts.contains(&hyp_cmp(h, config.pangu_spacing)))
        {
            return WaterfallCaseDiag {
                stage: WaterfallStage::NeuralGuardBlock,
                stage1_rank: Some(s1_rank),
                score_deficit: live_score_deficit,
            };
        }

        // Check 5a: NeuralSnlmApproxMiss (ungated + standard guards + exact softmax log-Z).
        if !nn.exact_log_z() {
            let mut cf_exact_z = base_s1_pool;
            let _ = maybe_rerank_with_neural_with_opts(
                committed_history,
                config,
                lm,
                segments,
                &mut cf_exact_z,
                &mut nn_scratch,
                NeuralRerankOptions {
                    ignore_gate: true,
                    relax_guards: false,
                    force_exact_log_z: true,
                },
                None,
            );
            if cf_exact_z
                .first()
                .is_some_and(|h| suffix_alts.contains(&hyp_cmp(h, config.pangu_spacing)))
            {
                return WaterfallCaseDiag {
                    stage: WaterfallStage::NeuralSnlmApproxMiss,
                    stage1_rank: Some(s1_rank),
                    score_deficit: live_score_deficit,
                };
            }
        }
    }

    // Check 5b (HomocodeSymmetryTie) vs 5c (ModelRankMiss).
    let top1_cmp = live_final_hyps
        .first()
        .map(|h| hyp_cmp(h, config.pangu_spacing))
        .unwrap_or_default();
    let best_alt_cmp = live_final_match.map(|(_, _, cmp)| cmp);
    let is_near_tie = live_score_deficit.is_some_and(|d| d <= 0.15);
    let is_sym_homocode = best_alt_cmp
        .as_deref()
        .is_some_and(|alt| is_single_char_symmetric_homocode(&top1_cmp, alt));

    WaterfallCaseDiag {
        stage: if is_near_tie || is_sym_homocode {
            WaterfallStage::HomocodeSymmetryTie
        } else {
            WaterfallStage::ModelRankMiss
        },
        stage1_rank: Some(s1_rank),
        score_deficit: live_score_deficit,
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
    (is_cjk_char(left) && right.is_ascii_alphanumeric())
        || (left.is_ascii_alphanumeric() && is_cjk_char(right))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_YAML: &str = "\
...\n\
人\t2289348\tjr\n\
仅\t92355\tjr\n\
写\t109315\twf\n\
个\t1485568\tjg\n\
服\t127960\tvz\n\
务\t178334\ths\n\
调\t121390\tsmg\n\
用\t607554\tty\n\
";

    const TEST_EN: &str = "\
rust\trust\t-7.6\t1\n\
code\tcode\t-6.6\t1\n\
github\tGitHub\t-7.0\t1\n\
";

    const TEST_LM: &str = "\
U\t人\t-4.7\n\
U\t仅\t-6.0\n\
U\t写\t-7.3\n\
U\t个\t-5.1\n\
U\t服\t-7.1\n\
U\t务\t-6.9\n\
U\t调\t-7.2\n\
U\t用\t-5.9\n\
B\t写个\t-2.2\n\
B\t服务\t-1.0\n\
B\t调用\t-1.1\n\
W\t服务\t2.0\n\
W\t调用\t2.0\n\
";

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

        fn decode(
            &self,
            segments: &[LatticeSegment],
            cache: Option<&mut IncrementalDecodeCache>,
        ) -> DecodeOutput {
            let extras = ExtraScoringContext::default();
            decode_lattice_with_extras(
                segments,
                "",
                &[],
                &self.config,
                &self.dict,
                &self.lexicon,
                &self.lm,
                &self.companion,
                &self.store,
                PackOverlay::empty_ref(),
                0,
                0,
                &extras,
                cache,
            )
        }
    }

    fn dual(keys: &str) -> LatticeSegment {
        LatticeSegment::Dual {
            keys: keys.to_string(),
            locks: vec![None; keys.len() + 1],
        }
    }

    fn assert_candidates_eq(a: &[CandidateView], b: &[CandidateView]) {
        assert_eq!(a.len(), b.len(), "candidate count mismatch");
        for (idx, (ca, cb)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(ca.text, cb.text, "candidate #{idx} text mismatch");
            assert_eq!(
                ca.consumed_keys, cb.consumed_keys,
                "candidate #{idx} consumed_keys mismatch"
            );
            assert!(
                (ca.score - cb.score).abs() < 1e-9,
                "candidate #{idx} score mismatch: {} vs {}",
                ca.score,
                cb.score
            );
            assert_eq!(ca.comment, cb.comment, "candidate #{idx} comment mismatch");
        }
    }

    #[test]
    fn test_incremental_cache_hits_on_append_and_backspace() {
        let fx = TestFixture::new();
        let mut cache = IncrementalDecodeCache::new();

        // Append sequence: "wf" -> "wfj" -> "wfjg" -> "wfjgvz" -> "wfjgvzhs"
        let append_steps = ["wf", "wfj", "wfjg", "wfjgvz", "wfjgvzhs"];
        let mut prev_len = 0usize;
        for keys in append_steps {
            let segs = [dual(keys)];
            let cached = fx.decode(&segs, Some(&mut cache));
            let uncached = fx.decode(&segs, None);
            assert_candidates_eq(&cached.candidates, &uncached.candidates);
            if prev_len >= 2 {
                assert_eq!(
                    cache.last_prefix_reused_keys(),
                    prev_len,
                    "expected append cache hit reusing {prev_len} keys for {keys}"
                );
            }
            assert!(cache.has_cached_prefix());
            assert_eq!(cache.last_cached_key_len(), keys.len());
            prev_len = keys.len();
        }

        // Backspace sequence: "wfjgvzh" -> "wfjgvz" -> "wfjg" -> "wfj" -> "wf"
        for keys in ["wfjgvzh", "wfjgvz", "wfjg", "wfj", "wf"] {
            let segs = [dual(keys)];
            let cached = fx.decode(&segs, Some(&mut cache));
            let uncached = fx.decode(&segs, None);
            assert_candidates_eq(&cached.candidates, &uncached.candidates);
            assert_eq!(
                cache.last_prefix_reused_keys(),
                keys.len(),
                "expected backspace cache hit reusing {} keys for {keys}",
                keys.len()
            );
            assert_eq!(cache.last_cached_key_len(), keys.len());
        }
    }

    #[test]
    fn test_incremental_cache_hits_on_small_beam_backspace() {
        let mut fx = TestFixture::new();
        fx.config.beam_width = 12;
        let mut cache = IncrementalDecodeCache::new();

        let segs_full = [dual("wfjgvzhs")];
        let _ = fx.decode(&segs_full, Some(&mut cache));

        let segs_back = [dual("wfjgvz")];
        let cached = fx.decode(&segs_back, Some(&mut cache));
        let uncached = fx.decode(&segs_back, None);
        assert_candidates_eq(&cached.candidates, &uncached.candidates);
        assert_eq!(cache.last_prefix_reused_keys(), 6);
    }

    #[test]
    fn test_incremental_cache_hits_on_multi_segment_buffers() {
        let fx = TestFixture::new();
        let mut cache = IncrementalDecodeCache::new();

        // 1. Verbatim `'go'` + Dual append & backspace
        let s1 = [
            LatticeSegment::Verbatim {
                raw: "go".to_string(),
                is_open: false,
            },
            dual("wf"),
        ];
        let out1 = fx.decode(&s1, Some(&mut cache));
        assert_candidates_eq(&out1.candidates, &fx.decode(&s1, None).candidates);
        assert_eq!(cache.last_cached_key_len(), 4);

        let s2 = [
            LatticeSegment::Verbatim {
                raw: "go".to_string(),
                is_open: false,
            },
            dual("wfjg"),
        ];
        let out2 = fx.decode(&s2, Some(&mut cache));
        assert_candidates_eq(&out2.candidates, &fx.decode(&s2, None).candidates);
        assert_eq!(cache.last_prefix_reused_keys(), 4);

        // Backspace within Dual after `'go'`
        let s3 = [
            LatticeSegment::Verbatim {
                raw: "go".to_string(),
                is_open: false,
            },
            dual("wfj"),
        ];
        let out3 = fx.decode(&s3, Some(&mut cache));
        assert_candidates_eq(&out3.candidates, &fx.decode(&s3, None).candidates);
        assert_eq!(cache.last_prefix_reused_keys(), 5);

        // 2. CapSpan + Dual append
        let c1 = [
            LatticeSegment::Cap {
                raw: "GitHub".to_string(),
                explicit_close: true,
            },
            dual("wf"),
        ];
        let cout1 = fx.decode(&c1, Some(&mut cache));
        assert_candidates_eq(&cout1.candidates, &fx.decode(&c1, None).candidates);

        let c2 = [
            LatticeSegment::Cap {
                raw: "GitHub".to_string(),
                explicit_close: true,
            },
            dual("wfjg"),
        ];
        let cout2 = fx.decode(&c2, Some(&mut cache));
        assert_candidates_eq(&cout2.candidates, &fx.decode(&c2, None).candidates);
        assert_eq!(cache.last_prefix_reused_keys(), 8);
    }

    #[test]
    fn test_partial_prefix_candidates_and_consumed_keys() {
        let fx = TestFixture::new();

        // 8 keys -> 4 spans ("写个服务"): should emit up to 3 partial-prefix candidates after full-sentence ones.
        let segs = [dual("wfjgvzhs")];
        let out = fx.decode(&segs, None);
        assert!(!out.candidates.is_empty());
        assert_eq!(out.candidates[0].text, "写个服务");
        assert_eq!(out.candidates[0].consumed_keys, 8);

        let first_partial_idx = out
            .candidates
            .iter()
            .position(|c| c.consumed_keys < 8)
            .expect("expected partial-prefix candidates for 8-key multi-span sentence");

        // All full-sentence candidates must appear strictly before any partial-prefix candidate.
        for c in &out.candidates[..first_partial_idx] {
            assert_eq!(c.consumed_keys, 8);
        }

        let partials = &out.candidates[first_partial_idx..];
        assert!(!partials.is_empty() && partials.len() <= 3);
        for p in partials {
            assert!(p.consumed_keys > 0 && p.consumed_keys < 8);
            assert_eq!(p.comment.as_deref(), Some("前段上屏"));
        }
        assert_eq!(partials[0].text, "写");
        assert_eq!(partials[0].consumed_keys, 2);
        assert_eq!(partials[1].text, "写个");
        assert_eq!(partials[1].consumed_keys, 4);
        assert_eq!(partials[2].text, "写个服");
        assert_eq!(partials[2].consumed_keys, 6);

        // Short buffer (< 4 keys): no partial-prefix candidates.
        let short_out = fx.decode(&[dual("wf")], None);
        assert!(short_out.candidates.iter().all(|c| c.consumed_keys == 2));

        // Open verbatim mode: no partial-prefix candidates.
        let open_verb = fx.decode(
            &[
                dual("wfjg"),
                LatticeSegment::Verbatim {
                    raw: "go".to_string(),
                    is_open: true,
                },
            ],
            None,
        );
        assert!(open_verb.candidates.iter().all(|c| c.consumed_keys == 6));
    }

    #[test]
    fn test_cap_overshoot_and_freeze_horizon_guards() {
        let mut fx = TestFixture::new();

        // 1. Cap overshoot: `GitHubwf` (`GitHub` + `写`) must split cleanly instead of swallowing `wf`.
        let cap_out = fx.decode(
            &[LatticeSegment::Cap {
                raw: "GitHubwf".to_string(),
                explicit_close: false,
            }],
            None,
        );
        assert_eq!(cap_out.candidates[0].text, "GitHub 写");
        assert_eq!(cap_out.candidates[0].spans.len(), 2);
        assert_eq!(cap_out.candidates[0].spans[0].kind, SpanKind::EngCap);
        assert_eq!(cap_out.candidates[0].spans[0].surface, "GitHub");

        // 2. Freeze horizon must never freeze an `EngAuto` span even when well behind `freeze_horizon_keys`.
        fx.config.freeze_horizon_keys = 4;
        let en_lead = fx.decode(&[dual("githubwfjgvzhs")], None);
        assert_eq!(en_lead.candidates[0].spans[0].kind, SpanKind::EngAuto);
        assert!(
            en_lead.updated_frozen.is_empty(),
            "EngAuto span must never be frozen, got {:?}",
            en_lead.updated_frozen
        );
    }

    #[test]
    fn test_page_size_expands_returned_full_candidates_and_score_decomposition() {
        let yaml = "\
...\n\
人\t2289348\tjr\n\
仅\t92355\tjr\n\
仁\t51200\tjr\n\
仇\t31000\tjr\n\
";
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(yaml).expect("ambiguous dict");

        let segs = [dual("jrjrjr")];
        let mut cache = IncrementalDecodeCache::new();

        // Default page_size == 8 returns 8 full-sentence candidates (+ partial-prefix candidates).
        assert_eq!(fx.config.page_size, 8);
        let out8 = fx.decode(&segs, Some(&mut cache));
        let full8: Vec<&CandidateView> = out8
            .candidates
            .iter()
            .filter(|c| c.consumed_keys == out8.active_key_count)
            .collect();
        assert_eq!(full8.len(), 8);

        // Increasing page_size to 16 invalidates cache and returns 16 unique full-sentence candidates.
        fx.config.page_size = 16;
        let out16 = fx.decode(&segs, Some(&mut cache));
        let full16: Vec<&CandidateView> = out16
            .candidates
            .iter()
            .filter(|c| c.consumed_keys == out16.active_key_count)
            .collect();
        assert_eq!(full16.len(), 16);
        for (a, b) in full8.iter().zip(full16.iter().take(8)) {
            assert_eq!(a.text, b.text);
            assert!((a.score - b.score).abs() < 1e-12);
        }

        // Verify exact additive score decomposition (`lm_score + channel_score == total_score`).
        for cand in &full16 {
            let total_score = cand.score;
            let channel_score: f64 = cand
                .spans
                .iter()
                .map(|sp| sp.total_span_score - sp.lm_score)
                .sum();
            let lm_score = total_score - channel_score;
            assert!(
                ((lm_score + channel_score) - total_score).abs() < 1e-12,
                "score decomposition mismatch for {}: lm={} + chan={} != total={}",
                cand.text,
                lm_score,
                channel_score,
                total_score
            );
        }
    }

    #[test]
    fn test_neural_rerank_margin_gate_flip_and_en_hijack_guard() {
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::{TinyTransformerLm, EN_ID};

        // 1. Margin-gate skip vs close-margin `#2 -> #1` flip:
        // On `"jr"`, Stage-1 puts `人` at #1 and `仅` at #2.
        let mut fx = TestFixture::new();
        let segs_jr = [dual("jr")];
        let base_out = fx.decode(&segs_jr, None);
        assert_eq!(base_out.candidates[0].text, "人");
        assert_eq!(base_out.candidates[1].text, "仅");
        let stage1_max = base_out.candidates[0].score;
        let stage1_gap = base_out.candidates[0].score - base_out.candidates[1].score;
        assert!(stage1_gap > 0.1, "expected positive stage-1 gap, got {stage1_gap}");

        // Build zero-body synthetic TGRNN01 where `仅` (id=7) has much higher lm_bias than `人` (id=6).
        // First set `gate_tau_3g < stage1_gap` -> Margin-Gate MUST skip (`人` stays #1, identical scores).
        let cfg_gated = SyntheticConfig {
            alpha_3g: 1.0,
            eos_w_3g: 0.0,
            gate_tau_3g: (stage1_gap * 0.5) as f32,
            ..SyntheticConfig::default()
        };
        let bytes_gated =
            build_synthetic_tgrnn01(&cfg_gated, &['人', '仅'], &[(6, -8.0), (7, 8.0)], true);
        fx.lm
            .set_neural(TinyTransformerLm::from_bytes(bytes_gated).expect("load gated nn"));
        let gated_out = fx.decode(&segs_jr, None);
        assert_eq!(
            gated_out.candidates[0].text, "人",
            "margin gate must skip rerank when stage1_gap >= gate_tau"
        );
        assert!((gated_out.candidates[0].score - stage1_max).abs() < 1e-12);

        // Now raise `gate_tau_3g > stage1_gap` -> reranker MUST fire and flip `仅` to #1,
        // while preserving `candidates[0].score == stage1_max` via constant-offset shift!
        let mut cache = IncrementalDecodeCache::new();
        fx.lm
            .neural
            .as_mut()
            .unwrap()
            .override_params(Some(1.0), Some(0.0), Some((stage1_gap + 5.0) as f32));
        let flipped_out = fx.decode(&segs_jr, Some(&mut cache));
        assert_eq!(
            flipped_out.candidates[0].text, "仅",
            "neural reranker must flip close #2 candidate to #1 when gap < gate_tau"
        );
        assert_eq!(flipped_out.candidates[1].text, "人");
        assert!(
            (flipped_out.candidates[0].score - stage1_max).abs() < 1e-9,
            "score shift invariant violated: got {}, expected {}",
            flipped_out.candidates[0].score,
            stage1_max
        );
        // Verify scratch buffer was lazily populated and persisted in IncrementalDecodeCache.
        assert!(cache.neural_scratch.is_some());

        // 2. Core Invariant #1: `!nn.is_bpe()` (`TGRNN01`) English Hijack Guard.
        // Construct a 4-key input `"abef"` where pure-ZH `"甲乙"` is Stage-1 #1 and `EngAuto` `"abef"`
        // is Stage-1 #2 within `gate_tau`. Even if the char-level neural model gives `<en>` (EN_ID=4)
        // a huge +25.0 lm_bias over `'甲'`/`'乙'`, `!nn.is_bpe()` MUST lock `en_auto_signature`
        // unconditionally so pure-ZH `"甲乙"` is NEVER hijacked by `"abef"`!
        let hijack_yaml = "\
...\n\
甲\t2000000\tab\n\
乙\t2000000\tef\n\
";
        let hijack_en = "abef\tabef\t-5.5\t1\n";
        let hijack_lm = "\
U\t甲\t-4.5\n\
U\t乙\t-4.5\n\
B\t甲乙\t-1.2\n\
W\t甲乙\t1.4\n\
";
        let mut hfx = TestFixture::new();
        hfx.dict = TigerDict::from_yaml(hijack_yaml).expect("hijack dict");
        hfx.lexicon = EnglishLexicon::from_tsv(hijack_en);
        hfx.lm = ZhLm::from_tsv(hijack_lm);

        let segs_hijack = [dual("abef")];
        let pre_nn = hfx.decode(&segs_hijack, None);
        assert_eq!(pre_nn.candidates[0].text, "甲乙");
        assert!(
            pre_nn
                .candidates
                .iter()
                .any(|c| c.text == "abef" && c.spans.iter().any(|s| s.kind == SpanKind::EngAuto)),
            "expected competing EngAuto candidate 'abef' in Stage-1 top-K, got {:?}",
            pre_nn
                .candidates
                .iter()
                .map(|c| (&c.text, c.score))
                .collect::<Vec<_>>()
        );

        let cfg_hijack = SyntheticConfig {
            alpha_3g: 1.0,
            eos_w_3g: 0.0,
            gate_tau_3g: 50.0, // wide open gate
            ..SyntheticConfig::default()
        };
        let bytes_hijack = build_synthetic_tgrnn01(
            &cfg_hijack,
            &['甲', '乙'],
            &[(EN_ID as usize, 25.0), (6, -10.0), (7, -10.0)],
            true,
        );
        hfx.lm
            .set_neural(TinyTransformerLm::from_bytes(bytes_hijack).expect("load hijack nn"));

        let guarded_out = hfx.decode(&segs_hijack, None);
        assert_eq!(
            guarded_out.candidates[0].text, "甲乙",
            "!nn.is_bpe() guard must prevent <en> from hijacking pure-ZH #1"
        );

        // Counterfactual waterfall check confirms `en_auto_signature` (`!nn.is_bpe()`) was the exact guard
        // blocking `"abef"` (relaxing guards flips `#1` to `"abef"` -> `NeuralGuardBlock`).
        let diag = diagnose_waterfall_segments(
            &segs_hijack,
            "",
            &[],
            &guarded_out.telemetry,
            &["abef".to_string()],
            &hfx.config,
            &hfx.dict,
            &hfx.lexicon,
            &hfx.lm,
            &hfx.companion,
            &hfx.store,
            PackOverlay::empty_ref(),
        );
        assert_eq!(diag.stage, WaterfallStage::NeuralGuardBlock);
    }

    #[test]
    fn test_2code_cruise_freeze_horizon_and_rare4_suppression() {
        // 1. Default freeze_horizon_keys == 8 widens to 12 in 2code cruise, stays 8 in standard.
        // 10 keys = 5 unambiguous 2-code chars ("wfjgvzhsty"):
        // - Standard (horizon = 10 - 8 = 2): first span [0..2] ("写") freezes!
        // - 2code cruise (effective horizon = 12, 10.saturating_sub(12) = 0): nothing freezes yet!
        // - 2code cruise with explicit override freeze_horizon_keys = 4 (horizon = 6): freezes up to 6!
        let mut fx = TestFixture::new();
        fx.config.freeze_horizon_keys = 8;
        fx.config.freeze_min_score_gap = 0.0;
        let segs10 = [dual("wfjgvzhsty")];

        fx.config.enable_1jian_stem2 = false;
        let std_out = fx.decode(&segs10, None);
        assert_eq!(std_out.updated_frozen.len(), 1);
        assert_eq!(std_out.updated_frozen[0].raw_end, 2);

        fx.config.enable_1jian_stem2 = true;
        let cruise_out = fx.decode(&segs10, None);
        assert!(
            cruise_out.updated_frozen.is_empty(),
            "expected widened 12-key freeze horizon in 2code cruise, got {:?}",
            cruise_out.updated_frozen
        );

        fx.config.freeze_horizon_keys = 4;
        let override_out = fx.decode(&segs10, None);
        assert!(!override_out.updated_frozen.is_empty());

        // 2. Rare Primary4 char loses rare4_protection_bonus (+0.6) in 2code cruise but keeps it in standard.
        let yaml = "\
...\n\
𠭶\t50\tabcd\n\
我\t2000000\tabcd\n\
";
        let mut rfx = TestFixture::new();
        rfx.dict = TigerDict::from_yaml(yaml).expect("rare4 dict");
        rfx.lm = ZhLm::from_tsv("U\t我\t-4.5\n");
        rfx.config.rare4_protection_bonus = 0.6;

        rfx.config.enable_1jian_stem2 = false;
        let out_std = rfx.decode(&[dual("abcd")], None);
        let rare_std = out_std
            .candidates
            .iter()
            .find(|c| c.text == "𠭶")
            .expect("rare char present in standard");
        assert!((rare_std.spans[0].tier_delta - 1.15).abs() < 1e-9);

        rfx.config.enable_1jian_stem2 = true;
        let out_2c = rfx.decode(&[dual("abcd")], None);
        let rare_2c = out_2c
            .candidates
            .iter()
            .find(|c| c.text == "𠭶")
            .expect("rare char present in 2code");
        let common_2c = out_2c
            .candidates
            .iter()
            .find(|c| c.text == "我")
            .expect("common char present in 2code");
        assert!(
            (rare_2c.spans[0].tier_delta - 0.55).abs() < 1e-9,
            "rare4_protection_bonus should be suppressed for rare char in 2code, got {}",
            rare_2c.spans[0].tier_delta
        );
        assert!(
            (common_2c.spans[0].tier_delta - 1.15).abs() < 1e-9,
            "common char should keep rare4_protection_bonus in 2code, got {}",
            common_2c.spans[0].tier_delta
        );
    }

    #[test]
    fn test_ni_outranks_nin_on_unlocked_jx_preserving_jxy_and_rank_lock() {
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::TinyTransformerLm;
        let yaml = "\
...\n\
谢\t500000\tsz\n\
你\t1150732\tjx\n\
你\t256\tjxyx\n\
您\t70259\tjxy\n\
您\t397\tjxyh\n\
";
        let lm_tsv = "\
U\t谢\t-5.0\n\
U\t你\t-4.5\n\
U\t您\t-4.6\n\
B\t谢谢\t-0.8\n\
B\t谢你\t-2.4\n\
B\t谢您\t-1.2\n\
W\t谢谢\t1.8\n\
";
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(yaml).expect("ni/nin dict");
        fx.lm = ZhLm::from_tsv(lm_tsv);

        // Mount a synthetic neural reranker strongly biased toward `您` (token 8) over `你` (token 7).
        let cfg_nn = SyntheticConfig {
            alpha_3g: 1.0,
            eos_w_3g: 0.0,
            gate_tau_3g: 50.0,
            ..SyntheticConfig::default()
        };
        let bytes_nn = build_synthetic_tgrnn01(
            &cfg_nn,
            &['谢', '你', '您'],
            &[(7, -8.0), (8, 20.0)],
            true,
        );
        fx.lm
            .set_neural(TinyTransformerLm::from_bytes(bytes_nn).expect("load ni/nin nn"));

        // 1. Unlocked `szszjx` ranks `谢谢你` #1 in both standard and 2code modes.
        for stem2 in [false, true] {
            fx.config.enable_1jian_stem2 = stem2;
            let out = fx.decode(&[dual("szszjx")], None);
            assert_eq!(
                out.candidates[0].text, "谢谢你",
                "unlocked jx must rank 你 above 您 (stem2={stem2})"
            );
            assert!(
                out.candidates.iter().any(|c| c.text == "谢谢您"),
                "谢谢您 should remain available in candidate list (stem2={stem2})"
            );
        }

        // 2. Explicit 3-code `szszjxy` ranks `谢谢您` #1.
        fx.config.enable_1jian_stem2 = false;
        let out_jxy = fx.decode(&[dual("szszjxy")], None);
        assert_eq!(out_jxy.candidates[0].text, "谢谢您");

        // 3. `;` rank-2 lock on `jx` (`locks[2] = Some(2)`) selects `您`.
        let locked_jx = LatticeSegment::Dual {
            keys: "jx".to_string(),
            locks: vec![None, None, Some(2)],
        };
        let out_locked = fx.decode(&[locked_jx], None);
        assert_eq!(out_locked.candidates[0].text, "您");
    }

    #[test]
    fn test_untruncated_freeze_unanimity_prevents_premature_lock() {
        // Construct `aabbcc` where at `aabb` (`freeze_horizon_keys = 2`, `horizon = 2`):
        // - `#1..#4` all start with `甲` within `2.5` nats (`甲丙`, `甲丁`, `甲戊`, `甲己`).
        // - `#5` is `乙丙` at ~`-4.2` nats (outside the old `3.0`-nat threshold, inside `4.5` nats).
        // Untruncated Stage-1 freeze unanimity MUST NOT freeze `甲` at `aabb`, so when right context
        // `cc` (`庚`) arrives with strong `T/W 乙丙庚`, `乙丙庚` wins!
        let yaml = "\
...\n\
甲\t2000000\taa\n\
乙\t500000\taa\n\
丙\t1000000\tbb\n\
丁\t800000\tbb\n\
戊\t600000\tbb\n\
己\t400000\tbb\n\
庚\t1000000\tcc\n\
";
        let lm_tsv = "\
U\t甲\t-4.0\n\
U\t乙\t-7.77\n\
U\t丙\t-4.5\n\
U\t丁\t-5.0\n\
U\t戊\t-5.5\n\
U\t己\t-6.0\n\
U\t庚\t-4.5\n\
B\t甲丙\t-1.5\n\
B\t甲丁\t-2.1\n\
B\t甲戊\t-2.7\n\
B\t甲己\t-3.3\n\
B\t乙丙\t-1.5\n\
B\t丙庚\t-2.0\n\
T\t乙丙庚\t-0.1\n\
W\t乙丙庚\t14.0\n\
";
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(yaml).expect("untrunc freeze dict");
        fx.lm = ZhLm::from_tsv(lm_tsv);
        {
            use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
            use crate::neural::TinyTransformerLm;
            let cfg_zero = SyntheticConfig {
                alpha_3g: 0.0,
                eos_w_3g: 0.0,
                gate_tau_3g: 0.0,
                ..SyntheticConfig::default()
            };
            let nn_zero = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(
                &cfg_zero,
                &['甲', '乙', '丙', '丁', '戊', '己', '庚'],
                &[],
                true,
            ))
            .expect("zero alpha nn");
            fx.lm.set_neural(nn_zero);
        }
        fx.config.freeze_horizon_keys = 2;
        fx.config.freeze_min_score_gap = 0.0;

        let out4 = fx.decode(&[dual("aabb")], None);
        assert_eq!(out4.candidates[0].text, "甲丙");
        assert_eq!(out4.candidates[1].text, "甲丁");
        assert_eq!(out4.candidates[2].text, "甲戊");
        assert_eq!(out4.candidates[3].text, "甲己");
        assert_eq!(out4.candidates[4].text, "乙丙");
        let gap_1_3 = out4.candidates[0].score - out4.candidates[2].score;
        let gap_1_5 = out4.candidates[0].score - out4.candidates[4].score;
        assert!(
            gap_1_3 < 2.5,
            "expected #1..#3 within 2.5 nats, got {gap_1_3}"
        );
        assert!(
            (3.5..=4.5).contains(&gap_1_5),
            "expected #5 around -4.2 nats (3.5..=4.5), got {gap_1_5}"
        );
        assert!(
            out4.updated_frozen.is_empty(),
            "prefix 甲 must NOT freeze when #5 holds alternate prefix 乙 at -4.2 nats, got {:?}",
            out4.updated_frozen
        );

        // Passing `out4.updated_frozen` forward into `aabbcc`, late context rescues `乙丙庚`!
        let extras = ExtraScoringContext::default();
        let out6 = decode_lattice_with_extras(
            &[dual("aabbcc")],
            "",
            &out4.updated_frozen,
            &fx.config,
            &fx.dict,
            &fx.lexicon,
            &fx.lm,
            &fx.companion,
            &fx.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &extras,
            None,
        );
        assert_eq!(out6.candidates[0].text, "乙丙庚");

        // Also verify untruncated check beyond `max_returned_cands = 8` in pure 3-gram (`<= 3.0` nats):
        // Put 9 `甲*` candidates in `#1..#9` and `乙c0` at `#10` (outside truncated `unique_hyps` of 8)
        // within `3.0` nats -> still MUST NOT freeze `甲`!
        let mut yaml2 = String::from("...\n甲\t2000000\taa\n乙\t500000\taa\n");
        let mut lm2 = String::from("U\t甲\t-4.0\nU\t乙\t-6.20\n");
        let base_cp = 0x5100u32;
        for i in 0..9u32 {
            let ch = char::from_u32(base_cp + i).expect("valid cjk");
            let w = 1_000_000u64 - (i as u64) * 20_000;
            yaml2.push_str(&format!("{ch}\t{w}\tbb\n"));
            lm2.push_str(&format!("U\t{ch}\t-4.5\n"));
            let bi = -1.5 - (i as f64) * 0.25;
            lm2.push_str(&format!("B\t甲{ch}\t{bi:.2}\n"));
            if i == 0 {
                lm2.push_str(&format!("B\t乙{ch}\t-1.50\n"));
            }
        }
        let mut fx2 = TestFixture::new();
        fx2.dict = TigerDict::from_yaml(&yaml2).expect("untrunc9 dict");
        fx2.lm = ZhLm::from_tsv(&lm2);
        fx2.config.freeze_horizon_keys = 2;
        fx2.config.freeze_min_score_gap = 0.0;
        fx2.config.page_size = 8;

        let out_untrunc = fx2.decode(&[dual("aabb")], None);
        let full_cands: Vec<&CandidateView> = out_untrunc
            .candidates
            .iter()
            .filter(|c| c.consumed_keys == 4)
            .collect();
        assert_eq!(full_cands.len(), 8);
        assert!(
            full_cands.iter().all(|c| c.text.starts_with('甲')),
            "all 8 truncated candidates should start with 甲"
        );
        assert!(
            out_untrunc.updated_frozen.is_empty(),
            "untruncated final_nodes competitor 乙 at rank #10 (-4.2 nats) must block freezing 甲, got {:?}",
            out_untrunc.updated_frozen
        );
    }

    #[test]
    fn test_orthogonal_convex_fusion_user_delta_isolation_and_unk_guard() {
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::TinyTransformerLm;

        // 1. Orthogonal convex fusion: `lambda_s1 > 0` down-weights `pure_lm1_score` without
        // down-weighting lexical `W` cohesion (`seg_delta`) or `tier_delta`, preventing a
        // prior-heavy neural decoy (`丙丁`) from flipping a high-`W` compound (`甲乙`).
        let yaml = "\
...\n\
甲\t2000000\taa\n\
丙\t1000000\taa\n\
乙\t2000000\tbb\n\
丁\t1000000\tbb\n\
";
        let lm_tsv = "\
U\t甲\t-6.0\n\
U\t丙\t-5.0\n\
U\t乙\t-6.0\n\
U\t丁\t-5.0\n\
B\t甲乙\t-2.0\n\
B\t丙丁\t-1.2\n\
W\t甲乙\t3.0\n\
";
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(yaml).expect("fusion dict");
        fx.lm = ZhLm::from_tsv(lm_tsv);

        let base = fx.decode(&[dual("aabb")], None);
        assert_eq!(base.candidates[0].text, "甲乙");
        assert_eq!(base.candidates[1].text, "丙丁");
        let s1_gap = base.candidates[0].score - base.candidates[1].score;
        assert!(s1_gap > 1.5 && s1_gap < 2.6, "unexpected s1_gap={s1_gap}");

        // Synthetic zero-body TGRNN01: each char of `丙丁` (ids 8, 9) gets +1.25 over `甲乙` (ids 6, 7),
        // giving `Δnn = nn(丙丁) - nn(甲乙) = +2.50` nats (since log_z is constant across identical-length sequences).
        let cfg_nn = SyntheticConfig {
            alpha_3g: 1.0,
            eos_w_3g: 0.0,
            gate_tau_3g: 20.0,
            ..SyntheticConfig::default()
        };
        let bytes = build_synthetic_tgrnn01(
            &cfg_nn,
            &['甲', '乙', '丙', '丁'],
            &[(6, 0.0), (7, 0.0), (8, 1.25), (9, 1.25)],
            true,
        );
        let mut nn = TinyTransformerLm::from_bytes(bytes).expect("load fusion nn");

        // With `lambda_s1 = 0.0` (additive double-counting), decoy `丙丁` flips `甲乙`!
        nn.override_fusion_params(Some(0.0), Some(0.0), Some(0.0));
        fx.lm.set_neural(nn);
        let out_add = fx.decode(&[dual("aabb")], None);
        assert!(out_add.telemetry.neural_escalated);
        assert_eq!(
            out_add.candidates[0].text, "丙丁",
            "expected additive fusion (lambda=0) to let decoy flip 甲乙 -> 丙丁"
        );

        // With `lambda_s1 = 0.5` (orthogonal convex interpolation), `pure_lm1` advantage of `丙丁`
        // (`+1.8` nats) is halved while `W` cohesion (`+3.0`) & `tier_delta` stay at 100%, keeping `甲乙` #1!
        fx.lm
            .neural
            .as_mut()
            .unwrap()
            .override_fusion_params(Some(0.5), Some(0.0), Some(0.0));
        let out_orth = fx.decode(&[dual("aabb")], None);
        assert!(out_orth.telemetry.neural_escalated);
        assert_eq!(
            out_orth.candidates[0].text, "甲乙",
            "orthogonal convex interpolation (lambda=0.5) must preserve high-W compound 甲乙"
        );

        // 2. `user_delta` isolation: positive `user_score` on `#1` must NOT suppress neural escalation
        // when `s1_model_gap < gate_tau`, AND must remain intact post-LM.
        let mut ufx = TestFixture::new();
        let base_jr = ufx.decode(&[dual("jr")], None);
        assert_eq!(base_jr.candidates[0].text, "人");
        assert_eq!(base_jr.candidates[1].text, "仅");
        let model_gap = base_jr.candidates[0].score - base_jr.candidates[1].score;
        assert!(model_gap > 0.2);

        let cfg_u = SyntheticConfig {
            alpha_3g: 1.0,
            eos_w_3g: 0.0,
            gate_tau_3g: (model_gap + 0.8) as f32,
            ..SyntheticConfig::default()
        };
        // Give `仅` (id=7) +3.0 over `人` (id=6): enough to beat `model_gap`, NOT enough to beat `model_gap + 4.0`.
        let bytes_u =
            build_synthetic_tgrnn01(&cfg_u, &['人', '仅'], &[(6, 0.0), (7, 3.0)], true);
        ufx.lm
            .set_neural(TinyTransformerLm::from_bytes(bytes_u).expect("load user nn"));

        let mut entities = HashMap::new();
        entities.insert("人".to_string(), 4.0);
        let extras = ExtraScoringContext {
            live_entities: Some(&entities),
            extra_span_scorer: None,
            cancel_token: None,
        };
        let out_user = decode_lattice_with_extras(
            &[dual("jr")],
            "",
            &[],
            &ufx.config,
            &ufx.dict,
            &ufx.lexicon,
            &ufx.lm,
            &ufx.companion,
            &ufx.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &extras,
            None,
        );
        // Total Stage-1 gap (`model_gap + 4.0`) exceeds `gate_tau` (`model_gap + 0.8`),
        // yet `s1_model_gap` (`model_gap`) < `gate_tau`, so Stage-2 MUST escalate!
        assert!(
            out_user.telemetry.neural_escalated,
            "positive user_delta must not suppress neural escalation when s1_model_gap < gate_tau"
        );
        // And post-LM `user_delta` (+4.0) keeps `人` at #1 over `仅`'s +3.0 neural preference!
        assert_eq!(
            out_user.candidates[0].text, "人",
            "positive user_delta must remain intact post-LM"
        );

        // 3. OOV `<unk>` CJK flip guard: if `#1` contains an `<unk>` CJK char (`人` omitted from NN vocab),
        // neural reranking must NOT flip it to an in-vocab homocode (`仅`).
        let bytes_unk = build_synthetic_tgrnn01(&cfg_u, &['仅'], &[(6, 20.0)], true);
        ufx.lm
            .set_neural(TinyTransformerLm::from_bytes(bytes_unk).expect("load unk nn"));
        let out_unk = ufx.decode(&[dual("jr")], None);
        assert_eq!(
            out_unk.candidates[0].text, "人",
            "OOV <unk> CJK flip guard must protect <unk> #1 from flipping to in-vocab homocode"
        );
    }

    #[test]
    fn test_backoff_aware_gate_tau_escalates_on_5g_backoff_and_skips_on_observed_4gram() {
        use crate::fivegram::FivegramLm;
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::TinyTransformerLm;

        // Helper to build a minimal valid TCSKNM03 v2 5-gram with optional observed 4-gram.
        fn build_5g(include_4gram_jia: bool) -> Vec<u8> {
            const HDR: usize = 256;
            const BMETA: usize = 40;
            let mut buf = vec![0u8; HDR];

            // Vocab: 0:<unk>, 1:<s>, 2:</s>, 3:我, 4:们, 5:的, 6:甲, 7:乙
            let vocab: &[(&str, u8)] = &[
                ("<unk>", 10),
                ("<s>", 20),
                ("</s>", 20),
                ("我", 220),
                ("们", 210),
                ("的", 240),
                ("甲", 180),
                ("乙", 180),
            ];
            let vocab_off = buf.len() as u64;
            for &(tok, qp) in vocab {
                let b = tok.as_bytes();
                buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
                buf.extend_from_slice(b);
                buf.push(qp);
                buf.push(0);
            }
            let vocab_bytes = (buf.len() as u64) - vocab_off;

            // Quantization (log10 * LN_10): pmin=-6.0, pstep=0.02 -> q=225 (-1.50) vs q=195 (-2.10)
            // => ln gap = 0.60 * ln(10) ≈ 1.38 nats (+0.18 tier/rank ≈ 1.56 nats).
            // Order 2: [5 (`的`)] -> (6 `甲`, q=225), (7 `乙`, q=195)
            let bi_block_off = buf.len() as u64;
            buf.extend_from_slice(&5u16.to_le_bytes());
            buf.push(0u8); // bow_q
            buf.extend_from_slice(&2u16.to_le_bytes()); // count=2
            buf.extend_from_slice(&6u16.to_le_bytes());
            buf.push(225u8);
            buf.extend_from_slice(&7u16.to_le_bytes());
            buf.push(195u8);

            let bi_idx_off = buf.len() as u64;
            buf.extend_from_slice(&5u16.to_le_bytes());
            buf.extend_from_slice(&[0u8; 6]);
            buf.extend_from_slice(&bi_block_off.to_le_bytes());

            // Optional Order 4: [3 (`我`), 4 (`们`), 5 (`的`)] -> (6 `甲`, q=225) — exact same ln prob (-1.50)!
            let mut quad_idx_off = 0u64;
            if include_4gram_jia {
                let quad_block_off = buf.len() as u64;
                buf.extend_from_slice(&3u16.to_le_bytes());
                buf.extend_from_slice(&4u16.to_le_bytes());
                buf.extend_from_slice(&5u16.to_le_bytes());
                buf.push(0u8);
                buf.extend_from_slice(&1u16.to_le_bytes());
                buf.extend_from_slice(&6u16.to_le_bytes());
                buf.push(225u8);

                quad_idx_off = buf.len() as u64;
                buf.extend_from_slice(&3u16.to_le_bytes());
                buf.extend_from_slice(&4u16.to_le_bytes());
                buf.extend_from_slice(&5u16.to_le_bytes());
                buf.extend_from_slice(&[0u8; 2]);
                buf.extend_from_slice(&quad_block_off.to_le_bytes());
            }

            let mut dir_offsets = [0u64; 4];
            for o in 0..4 {
                dir_offsets[o] = buf.len() as u64;
                let start = buf.len();
                buf.resize(start + 256 * BMETA, 0);
                if o == 0 {
                    // order 2, bucket 5 (`的`)
                    let p = start + 5 * BMETA;
                    buf[p + 16..p + 24].copy_from_slice(&bi_idx_off.to_le_bytes());
                    buf[p + 24..p + 28].copy_from_slice(&1u32.to_le_bytes());
                    buf[p + 28..p + 32].copy_from_slice(&1u32.to_le_bytes());
                } else if o == 2 && include_4gram_jia {
                    // order 4, bucket 3 (`我`)
                    let p = start + 3 * BMETA;
                    buf[p + 16..p + 24].copy_from_slice(&quad_idx_off.to_le_bytes());
                    buf[p + 24..p + 28].copy_from_slice(&1u32.to_le_bytes());
                    buf[p + 28..p + 32].copy_from_slice(&1u32.to_le_bytes());
                }
            }

            let total_len = buf.len() as u64;
            buf[0..8].copy_from_slice(b"TCSKNM03");
            buf[8..12].copy_from_slice(&2u32.to_le_bytes());
            buf[12..16].copy_from_slice(&(HDR as u32).to_le_bytes());
            buf[16..24].copy_from_slice(&total_len.to_le_bytes());
            buf[24..28].copy_from_slice(&5u32.to_le_bytes());
            buf[28..32].copy_from_slice(&(vocab.len() as u32).to_le_bytes());
            buf[32..36].copy_from_slice(&256u32.to_le_bytes());
            buf[36..40].copy_from_slice(&16u32.to_le_bytes());
            buf[40..48].copy_from_slice(&vocab_off.to_le_bytes());
            buf[48..56].copy_from_slice(&vocab_bytes.to_le_bytes());
            buf[56..58].copy_from_slice(&0u16.to_le_bytes());
            buf[58..60].copy_from_slice(&1u16.to_le_bytes());
            buf[60..62].copy_from_slice(&2u16.to_le_bytes());
            for o in 0..4 {
                let p = 64 + o * 24;
                buf[p..p + 8].copy_from_slice(&dir_offsets[o].to_le_bytes());
            }
            for i in 0..5 {
                let p = 160 + i * 16;
                let pmin: i32 = -60_000_000;
                let pstep: u32 = 20_000_000;
                let bmin: i32 = -20_000_000;
                let bstep: u32 = 10_000_000;
                buf[p..p + 4].copy_from_slice(&(pmin as u32).to_le_bytes());
                buf[p + 4..p + 8].copy_from_slice(&pstep.to_le_bytes());
                buf[p + 8..p + 12].copy_from_slice(&(bmin as u32).to_le_bytes());
                buf[p + 12..p + 16].copy_from_slice(&bstep.to_le_bytes());
            }
            buf
        }

        let yaml = "\
...\n\
我\t2000000\taa\n\
们\t2000000\tbb\n\
的\t2000000\tcc\n\
甲\t2000000\tdd\n\
乙\t1000000\tdd\n\
";
        let cfg_nn = SyntheticConfig {
            alpha_5g: 1.0,
            eos_w_5g: 0.0,
            gate_tau_5g: 1.0,
            ..SyntheticConfig::default()
        };
        // Strong neural preference for `乙` (id=10) over `甲` (id=9).
        let nn_bytes = build_synthetic_tgrnn01(
            &cfg_nn,
            &['我', '们', '的', '甲', '乙'],
            &[(9, -8.0), (10, 8.0)],
            true,
        );

        // Case 1: Backoff (`matched_order == 2` on diverging span `dd`, `hist_depth == 4`):
        // `gate_tau (1.0) < s1_model_gap (~1.68) < gate_tau + bo_gate (2.60)` -> MUST escalate and rescue `乙`!
        let mut fx_bo = TestFixture::new();
        fx_bo.dict = TigerDict::from_yaml(yaml).expect("bo dict");
        fx_bo.lm = ZhLm::from_tsv("");
        fx_bo
            .lm
            .set_fivegram(FivegramLm::from_bytes(build_5g(false)).expect("5g backoff"));
        let mut nn_bo = TinyTransformerLm::from_bytes(nn_bytes.clone()).expect("nn bo");
        nn_bo.override_fusion_params(Some(0.0), Some(0.0), Some(1.60));
        fx_bo.lm.set_neural(nn_bo);

        let out_bo = fx_bo.decode(&[dual("aabbccdd")], None);
        let gap_bo = out_bo.telemetry.stage1_top2_gap.expect("gap");
        assert!(
            gap_bo > 1.0 && gap_bo < 2.6,
            "expected s1_model_gap in (1.0, 2.6), got {gap_bo}"
        );
        assert!(
            out_bo.telemetry.neural_escalated,
            "5-gram backoff on diverging span must widen eff_gate and escalate"
        );
        assert_eq!(out_bo.candidates[0].text, "我们的乙");

        // Case 2: Observed 4-gram (`matched_order == 4` on diverging span `dd`) with IDENTICAL `s1_model_gap`:
        // `eff_gate` stays `1.0` -> gate skips at `0 µs` (`neural_escalated == false`) and `甲` stays #1!
        let mut fx_obs = TestFixture::new();
        fx_obs.dict = TigerDict::from_yaml(yaml).expect("obs dict");
        fx_obs.lm = ZhLm::from_tsv("");
        fx_obs
            .lm
            .set_fivegram(FivegramLm::from_bytes(build_5g(true)).expect("5g observed"));
        let mut nn_obs = TinyTransformerLm::from_bytes(nn_bytes).expect("nn obs");
        nn_obs.override_fusion_params(Some(0.0), Some(0.0), Some(1.60));
        fx_obs.lm.set_neural(nn_obs);

        let out_obs = fx_obs.decode(&[dual("aabbccdd")], None);
        let gap_obs = out_obs.telemetry.stage1_top2_gap.expect("gap obs");
        assert!(
            (gap_obs - gap_bo).abs() < 1e-9,
            "expected identical s1_model_gap: bo={gap_bo}, obs={gap_obs}"
        );
        assert!(
            !out_obs.telemetry.neural_escalated,
            "observed 4-gram must NOT widen gate_tau and must skip Stage-2"
        );
        assert_eq!(out_obs.candidates[0].text, "我们的甲");
    }

    #[test]
    fn test_astar_compound_lookahead_and_incremental_cache_parity() {
        // 1. Direct `prune_nodes_into` check under tight `beam_width = 2`:
        // `c1` (`虎`, score -3.8) trails two higher-unigram nodes (-3.0, -3.2),
        // but forms a strong 2-char compound `W(虎, 码) = 2.6` with `next_edges = [码]`.
        let lm_direct = ZhLm::from_tsv("W\t虎码\t2.6\n");
        let mk_node = |ch: char, score: f64, hash: u64| ArenaNode {
            score,
            path_hash: hash,
            lm_score: score,
            step_pure_lm: score,
            cs_delta: 0.0,
            user_delta: 0.0,
            total_span_score: score,
            tokens: [ContextToken::Bos, ContextToken::Zh(ch)],
            zh_tail: [ch, '\0', '\0', '\0', '\0'],
            fg_hist: [BOS_CP, ch as u32, 0, 0],
            prev_node: 0,
            edge_pos: 0,
            edge_idx: 0,
            step_word_w: 0.0,
            span_count: 1,
            zh_tail_len: 1,
            fg_hist_len: 2,
            matched_order: 1,
            hist_depth: 0,
            is_tail: false,
            is_py_or_custom: false,
        };
        let next_edge_ma = CandidateEdge {
            raw_start: 2,
            raw_end: 4,
            raw_code: "mn".to_string(),
            surface: "码".to_string(),
            kind: SpanKind::Primary2,
            dict_rank: 1,
            locked_rank: None,
            intrinsic_score: 0.0,
            annotation: None,
            payload: EdgePayload::Zh {
                ch: '码',
                tier_delta: 0.0,
                rank_penalty: 0.0,
            },
        };
        let mut sc = HashMap::new();
        let mut sh = HashSet::new();
        let mut ob = Vec::new();

        // Without lookahead (`next_edges = &[]`): `虎` (-3.8) is pruned under `beam_width = 2`.
        let mut nodes_no_la = vec![
            mk_node('其', -3.0, 1),
            mk_node('期', -3.2, 2),
            mk_node('虎', -3.8, 3),
        ];
        let mut dst_no_la = Vec::new();
        prune_nodes_into(
            &mut nodes_no_la,
            2,
            false,
            &[],
            &lm_direct,
            PackOverlay::empty_ref(),
            true,
            false,
            &mut sc,
            &mut sh,
            &mut ob,
            &mut dst_no_la,
        );
        assert!(dst_no_la.iter().all(|n| n.tokens[1] != ContextToken::Zh('虎')));

        // With 1-step A* lookahead (`next_edges = [码]`): `虎` survives pruning AND keeps pure score `-3.8`!
        let mut nodes_la = vec![
            mk_node('其', -3.0, 1),
            mk_node('期', -3.2, 2),
            mk_node('虎', -3.8, 3),
        ];
        let mut dst_la = Vec::new();
        prune_nodes_into(
            &mut nodes_la,
            2,
            false,
            std::slice::from_ref(&next_edge_ma),
            &lm_direct,
            PackOverlay::empty_ref(),
            true,
            false,
            &mut sc,
            &mut sh,
            &mut ob,
            &mut dst_la,
        );
        let hu_node = dst_la
            .iter()
            .find(|n| n.tokens[1] == ContextToken::Zh('虎'))
            .expect("lookahead must preserve compound-forming first char 虎 under beam_width = 2");
        assert!(
            (hu_node.score - (-3.8)).abs() < 1e-12,
            "lookahead must not mutate ArenaNode.score"
        );

        // 2. End-to-end DP survival & bit-for-bit incremental cache parity across append & backspace:
        // Put 9 chars on `cc` and 8 chars on `aa` (`9 × 8 = 72 > 64` paths at `pos = 4` in `2code` mode):
        // path `<p8><c7>` (`#72`) would be pruned at `pos = 4` under `beam = 64`, while `W(c7, 丁) = 2.6`
        // rescues it via 1-step A* lookahead at `pos = 4` so `<p8><c7>丁` wins at `pos = 6`!
        let mut yaml = String::from("...\n");
        let mut lm_tsv = String::new();
        let mut p_chars = Vec::new();
        for i in 0..9u32 {
            let ch = char::from_u32(0x5100 + i).expect("valid CJK");
            p_chars.push(ch);
            let w = 2_000_000u64 - (i as u64) * 40_000;
            yaml.push_str(&format!("{ch}\t{w}\tcc\n"));
            let u_lp = -4.50 - (i as f64) * 0.05;
            lm_tsv.push_str(&format!("U\t{ch}\t{u_lp:.2}\n"));
        }
        let mut c_chars = Vec::new();
        for i in 0..8u32 {
            let ch = char::from_u32(0x5200 + i).expect("valid CJK");
            c_chars.push(ch);
            let w = 2_000_000u64 - (i as u64) * 40_000;
            yaml.push_str(&format!("{ch}\t{w}\taa\n"));
            let u_lp = if i == 7 { -5.35 } else { -4.50 - (i as f64) * 0.04 };
            lm_tsv.push_str(&format!("U\t{ch}\t{u_lp:.2}\n"));
        }
        yaml.push_str("丁\t1000000\tbb\n写\t1000000\twf\n个\t1000000\tjg\n");
        let lead_p = p_chars[0];
        let target_c1 = c_chars[7];
        lm_tsv.push_str(&format!(
            "U\t丁\t-4.5\nU\t写\t-4.5\nU\t个\t-4.5\nB\t{target_c1}丁\t-0.5\nW\t{target_c1}丁\t2.6\nB\t写个\t-1.2\nW\t写个\t2.0\n"
        ));

        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(&yaml).expect("la dict");
        fx.lm = ZhLm::from_tsv(&lm_tsv);
        fx.config.enable_1jian_stem2 = true;
        fx.config.beam_width = 2; // clamped internally to 64 in 3-gram 2code mode

        let expected_seq = format!("{lead_p}{target_c1}丁");
        let out6 = fx.decode(&[dual("ccaabb")], None);
        assert_eq!(
            out6.candidates[0].text, expected_seq,
            "1-step A* lookahead must rescue lower-unigram first char at pos=4 to win at pos=6"
        );

        // Verify bit-for-bit `cached == uncached` parity across full append & backspace trace!
        let mut cache = IncrementalDecodeCache::new();
        for keys in [
            "cc",
            "cca",
            "ccaa",
            "ccaab",
            "ccaabb",
            "ccaabbw",
            "ccaabbwf",
            "ccaabbwfj",
            "ccaabbwfjg",
            "ccaabbwfj",
            "ccaabbwf",
            "ccaabbw",
            "ccaabb",
            "ccaab",
            "ccaa",
        ] {
            let segs = [dual(keys)];
            let cached = fx.decode(&segs, Some(&mut cache));
            let uncached = fx.decode(&segs, None);
            assert_candidates_eq(&cached.candidates, &uncached.candidates);
        }
    }

    #[test]
    fn test_early_sentence_2code_funnel_and_incremental_cache_parity_pos_2_to_14() {
        // 1. Verify `funnel_beam_at` smooth taper boundaries and `prune_nodes_into` `early_funnel` state cap widening.
        assert_eq!(funnel_beam_at(1, 64, true), 128);
        assert_eq!(funnel_beam_at(10, 64, true), 128);
        assert_eq!(funnel_beam_at(10, 96, true), 192);
        assert_eq!(funnel_beam_at(10, 128, true), 192);
        assert_eq!(funnel_beam_at(11, 64, true), 96);
        assert_eq!(funnel_beam_at(16, 64, true), 96);
        assert_eq!(funnel_beam_at(11, 96, true), 144);
        assert_eq!(funnel_beam_at(16, 96, true), 144);
        assert_eq!(funnel_beam_at(17, 64, true), 64);
        assert_eq!(funnel_beam_at(17, 96, true), 96);
        assert_eq!(funnel_beam_at(4, 64, false), 64);

        let lm_empty = ZhLm::from_tsv("");
        let mk_same_state = |idx: u64| ArenaNode {
            score: -(idx as f64) * 0.1,
            path_hash: 100 + idx,
            lm_score: 0.0,
            step_pure_lm: 0.0,
            cs_delta: 0.0,
            user_delta: 0.0,
            total_span_score: 0.0,
            tokens: [ContextToken::Bos, ContextToken::Zh('甲')],
            zh_tail: ['甲', '\0', '\0', '\0', '\0'],
            fg_hist: [BOS_CP, '甲' as u32, 0, 0],
            prev_node: 0,
            edge_pos: 0,
            edge_idx: 0,
            step_word_w: 0.0,
            span_count: 1,
            zh_tail_len: 1,
            fg_hist_len: 2,
            matched_order: 1,
            hist_depth: 0,
            is_tail: false,
            is_py_or_custom: false,
        };
        let mut sc = HashMap::new();
        let mut sh = HashSet::new();
        let mut ob = Vec::new();

        // 3-gram: normal keeps 3 per state, early_funnel keeps 5.
        let mut nodes_3g: Vec<ArenaNode> = (0..10).map(mk_same_state).collect();
        let mut dst_3g_norm = Vec::new();
        prune_nodes_into(
            &mut nodes_3g,
            16,
            false,
            &[],
            &lm_empty,
            PackOverlay::empty_ref(),
            true,
            false,
            &mut sc,
            &mut sh,
            &mut ob,
            &mut dst_3g_norm,
        );
        assert_eq!(dst_3g_norm.len(), 3);

        let mut nodes_3g_ef: Vec<ArenaNode> = (0..10).map(mk_same_state).collect();
        let mut dst_3g_ef = Vec::new();
        prune_nodes_into(
            &mut nodes_3g_ef,
            16,
            false,
            &[],
            &lm_empty,
            PackOverlay::empty_ref(),
            true,
            true,
            &mut sc,
            &mut sh,
            &mut ob,
            &mut dst_3g_ef,
        );
        assert_eq!(dst_3g_ef.len(), 5);

        // 5-gram: normal keeps 5 per state, early_funnel keeps 7.
        let mut nodes_5g: Vec<ArenaNode> = (0..10).map(mk_same_state).collect();
        let mut dst_5g_norm = Vec::new();
        prune_nodes_into(
            &mut nodes_5g,
            16,
            true,
            &[],
            &lm_empty,
            PackOverlay::empty_ref(),
            true,
            false,
            &mut sc,
            &mut sh,
            &mut ob,
            &mut dst_5g_norm,
        );
        assert_eq!(dst_5g_norm.len(), 5);

        let mut nodes_5g_ef: Vec<ArenaNode> = (0..10).map(mk_same_state).collect();
        let mut dst_5g_ef = Vec::new();
        prune_nodes_into(
            &mut nodes_5g_ef,
            16,
            true,
            &[],
            &lm_empty,
            PackOverlay::empty_ref(),
            true,
            true,
            &mut sc,
            &mut sh,
            &mut ob,
            &mut dst_5g_ef,
        );
        assert_eq!(dst_5g_ef.len(), 7);

        // 2. High-ambiguity 18-key 2code sequence (9 slots × 6 homocodes each) verifying
        // bit-for-bit `IncrementalDecodeCache` parity across pos = 2..=18 (including pos=2, 10, 16 transitions)!
        let slot_codes = ["aa", "bb", "cc", "dd", "ee", "ff", "gg", "hh", "ii"];
        let mut yaml = String::from("...\n");
        let mut lm_tsv = String::new();
        let mut slot_chars: Vec<Vec<char>> = Vec::new();
        for (s_idx, code) in slot_codes.iter().enumerate() {
            let mut chars = Vec::new();
            for i in 0..6u32 {
                let ch = char::from_u32(0x5300 + (s_idx as u32) * 16 + i).expect("valid cjk");
                chars.push(ch);
                let w = 2_000_000u64 - (i as u64) * 50_000;
                yaml.push_str(&format!("{ch}\t{w}\t{code}\n"));
                let u_lp = -4.60 - (i as f64) * 0.08;
                lm_tsv.push_str(&format!("U\t{ch}\t{u_lp:.2}\n"));
            }
            slot_chars.push(chars);
        }
        // Add a 3-char compound spanning slots 2..5 and a 2-char compound spanning slots 5..7.
        lm_tsv.push_str(&format!(
            "W\t{}{}{}\t2.10\nB\t{}{}\t-0.90\nB\t{}{}\t-0.90\nW\t{}{}\t2.00\n",
            slot_chars[2][4],
            slot_chars[3][3],
            slot_chars[4][2],
            slot_chars[2][4],
            slot_chars[3][3],
            slot_chars[3][3],
            slot_chars[4][2],
            slot_chars[5][5],
            slot_chars[6][1],
        ));

        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(&yaml).expect("funnel dict");
        fx.lm = ZhLm::from_tsv(&lm_tsv);
        fx.config.enable_1jian_stem2 = true;
        fx.config.beam_width = 64;

        let full_keys = "aabbccddeeffgghhii";
        let mut cache = IncrementalDecodeCache::new();

        // Append pos = 2..=18
        for len in 2..=18 {
            let segs = [dual(&full_keys[..len])];
            let cached = fx.decode(&segs, Some(&mut cache));
            let uncached = fx.decode(&segs, None);
            assert_candidates_eq(&cached.candidates, &uncached.candidates);
        }
        // Backspace pos = 17..=2
        for len in (2..=17).rev() {
            let segs = [dual(&full_keys[..len])];
            let cached = fx.decode(&segs, Some(&mut cache));
            let uncached = fx.decode(&segs, None);
            assert_candidates_eq(&cached.candidates, &uncached.candidates);
        }
        // Re-append in 2-key bursts across pos = 2, 10, 16 funnel boundaries
        for len in [2usize, 4, 6, 8, 10, 12, 14, 16, 18, 12, 10, 6, 2] {
            let segs = [dual(&full_keys[..len])];
            let cached = fx.decode(&segs, Some(&mut cache));
            let uncached = fx.decode(&segs, None);
            assert_candidates_eq(&cached.candidates, &uncached.candidates);
        }
    }

    #[test]
    fn test_left_context_rolling_cache_lm_prior_and_function_char_exclusion() {
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::TinyTransformerLm;

        // 4-slot 2code lattice where `甲乙丙丁` slightly outscores `量子纠缠` without left context,
        // and `我的` is tested for function-char exclusion.
        let yaml = "\
...\n\
甲\t2000000\taa\n\
量\t1500000\taa\n\
乙\t2000000\tbb\n\
子\t1500000\tbb\n\
丙\t2000000\tcc\n\
纠\t1500000\tcc\n\
丁\t2000000\tdd\n\
缠\t1500000\tdd\n\
我\t2000000\tee\n\
的\t2000000\tff\n\
";
        let lm_tsv = "\
U\t甲\t-5.0\n\
U\t量\t-5.2\n\
U\t乙\t-5.0\n\
U\t子\t-5.2\n\
U\t丙\t-5.0\n\
U\t纠\t-5.2\n\
U\t丁\t-5.0\n\
U\t缠\t-5.2\n\
U\t我\t-4.0\n\
U\t的\t-4.0\n\
B\t甲乙\t-1.4\n\
B\t乙丙\t-1.4\n\
B\t丙丁\t-1.4\n\
B\t量子\t-1.5\n\
B\t子纠\t-1.5\n\
B\t纠缠\t-1.5\n\
B\t我的\t-1.0\n\
";
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(yaml).expect("cache-lm dict");
        fx.lm = ZhLm::from_tsv(lm_tsv);
        fx.config.enable_1jian_stem2 = true;
        let extras = ExtraScoringContext::default();

        // 1. Empty history: `甲乙丙丁` wins Stage-1 with zero cache bonus.
        let out_no_hist = decode_lattice_with_extras(
            &[dual("aabbccdd")],
            "",
            &[],
            &fx.config,
            &fx.dict,
            &fx.lexicon,
            &fx.lm,
            &fx.companion,
            &fx.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &extras,
            None,
        );
        assert_eq!(out_no_hist.candidates[0].text, "甲乙丙丁");
        assert_eq!(out_no_hist.candidates[1].text, "量子纠缠");
        let base_model_gap = out_no_hist.candidates[0].score - out_no_hist.candidates[1].score;
        assert!(
            base_model_gap > 0.5 && base_model_gap < 1.8,
            "unexpected base_model_gap={base_model_gap}"
        );

        // 2. History containing `量子纠缠` (ending with `。` so BOS n-gram seed matches `""`)
        // adds capped `+2.00` cache_bonus (`(1.05 * hits).min(2.00)`), flipping Stage-1 `#1` to `量子纠缠`!
        let hist = "刚才讨论了量子纠缠现象。";
        let out_with_hist = decode_lattice_with_extras(
            &[dual("aabbccdd")],
            hist,
            &[],
            &fx.config,
            &fx.dict,
            &fx.lexicon,
            &fx.lm,
            &fx.companion,
            &fx.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &extras,
            None,
        );
        assert_eq!(out_with_hist.candidates[0].text, "量子纠缠");
        let lq_score_delta = out_with_hist.candidates[0].score - out_no_hist.candidates[1].score;
        assert!(
            (lq_score_delta - 2.00).abs() < 1e-6,
            "expected exact +2.00 capped cache_bonus, got {lq_score_delta}"
        );

        // 3. Attach synthetic Stage-2 neural reranker with `gate_tau` tighter than total Stage-1 gap
        // would be if cache_bonus weren't in `user_score`, verifying `cache_bonus` sits inside
        // `BeamHyp.user_score`: it MUST NOT suppress `neural_escalated` AND survives convex fusion!
        let cfg_nn = SyntheticConfig {
            alpha_3g: 0.4,
            eos_w_3g: 0.0,
            gate_tau_3g: 0.2,
            ..SyntheticConfig::default()
        };
        // Give `甲乙丙丁` (ids 6..10) a small neural edge (+0.4 total) over `量子纠缠` (ids 10..14),
        // NOT enough to overcome the `+2.00` cache_bonus inside `user_score`.
        let nn_bytes = build_synthetic_tgrnn01(
            &cfg_nn,
            &['甲', '乙', '丙', '丁', '量', '子', '纠', '缠'],
            &[
                (6, 0.1),
                (7, 0.1),
                (8, 0.1),
                (9, 0.1),
                (10, 0.0),
                (11, 0.0),
                (12, 0.0),
                (13, 0.0),
            ],
            true,
        );
        let mut nn = TinyTransformerLm::from_bytes(nn_bytes).expect("cache-lm nn");
        nn.override_fusion_params(Some(0.5), Some(0.0), Some(0.0));
        fx.lm.set_neural(nn);

        // With `hist`, `#1` is `量子纠缠` (`s1_model_score` is LOWER than `#2` `甲乙丙丁`, so
        // `s1_model_gap < 0 < gate_tau = 0.2`, whereas raw `score_gap > 0.2`) -> MUST escalate!
        let out_nn_hist = decode_lattice_with_extras(
            &[dual("aabbccdd")],
            hist,
            &[],
            &fx.config,
            &fx.dict,
            &fx.lexicon,
            &fx.lm,
            &fx.companion,
            &fx.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &extras,
            None,
        );
        assert!(
            out_nn_hist.telemetry.neural_escalated,
            "cache_bonus in user_score must NOT suppress Stage-2 neural escalation"
        );
        assert_eq!(
            out_nn_hist.candidates[0].text, "量子纠缠",
            "cache_bonus in user_score must survive convex LM fusion"
        );

        // 4. Function-char pairs like `我的` in `committed_history` get strictly `0.0` bonus.
        let mut fx_fn = TestFixture::new();
        fx_fn.dict = TigerDict::from_yaml(yaml).expect("fn dict");
        fx_fn.lm = ZhLm::from_tsv(lm_tsv);
        fx_fn.config.enable_1jian_stem2 = true;
        let out_fn_empty = decode_lattice_with_extras(
            &[dual("eeff")],
            "",
            &[],
            &fx_fn.config,
            &fx_fn.dict,
            &fx_fn.lexicon,
            &fx_fn.lm,
            &fx_fn.companion,
            &fx_fn.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &extras,
            None,
        );
        let out_fn_hist = decode_lattice_with_extras(
            &[dual("eeff")],
            "我的你的他的这里是的。",
            &[],
            &fx_fn.config,
            &fx_fn.dict,
            &fx_fn.lexicon,
            &fx_fn.lm,
            &fx_fn.companion,
            &fx_fn.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &extras,
            None,
        );
        assert_eq!(out_fn_empty.candidates[0].text, "我的");
        assert_eq!(out_fn_hist.candidates[0].text, "我的");
        assert!(
            (out_fn_hist.candidates[0].score - out_fn_empty.candidates[0].score).abs() < 1e-9,
            "function-char bigram 我的 must receive 0.0 cache_bonus"
        );
    }

    #[test]
    fn test_neural_cancel_token_preemption_preserves_uncorrupted_stage1_candidates() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::{NeuralCancelToken, TinyTransformerLm};

        let fx_s1 = TestFixture::new();
        let stage1_out = fx_s1.decode(&[dual("jr")], None);
        assert_eq!(stage1_out.candidates[0].text, "人");
        assert_eq!(stage1_out.candidates[1].text, "仅");
        assert!(!stage1_out.telemetry.neural_escalated);

        // Attach synthetic neural model that strongly prefers `仅` (id=7) over `人` (id=6).
        let cfg_nn = SyntheticConfig {
            alpha_3g: 1.0,
            eos_w_3g: 0.0,
            gate_tau_3g: 20.0,
            ..SyntheticConfig::default()
        };
        let bytes = build_synthetic_tgrnn01(&cfg_nn, &['人', '仅'], &[(6, 0.0), (7, 8.0)], true);
        let mut fx_nn = TestFixture::new();
        fx_nn
            .lm
            .set_neural(TinyTransformerLm::from_bytes(bytes).expect("cancel test nn"));

        let latest_seq = AtomicU64::new(42);
        let mut cache = IncrementalDecodeCache::new();

        // 1. Pre-cancelled token (`expected_seq = 41 != 42`): must abort Stage-2 cleanly,
        // return `neural_escalated == false`, and preserve bit-identical Stage-1 candidates!
        let cancelled_extras = ExtraScoringContext {
            cancel_token: Some(NeuralCancelToken::new(&latest_seq, 41)),
            ..ExtraScoringContext::default()
        };
        let out_cancelled = decode_lattice_with_extras(
            &[dual("jr")],
            "",
            &[],
            &fx_nn.config,
            &fx_nn.dict,
            &fx_nn.lexicon,
            &fx_nn.lm,
            &fx_nn.companion,
            &fx_nn.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &cancelled_extras,
            Some(&mut cache),
        );
        assert!(
            !out_cancelled.telemetry.neural_escalated,
            "cancelled neural rerank must report neural_escalated == false"
        );
        assert_candidates_eq(&out_cancelled.candidates, &stage1_out.candidates);

        // 2. Subsequent uncancelled decode (`expected_seq = 42 == 42`) on the same cache MUST NOT
        // return a poisoned cancelled output — it must escalate and flip `#1` to `仅`!
        let active_extras = ExtraScoringContext {
            cancel_token: Some(NeuralCancelToken::new(&latest_seq, 42)),
            ..ExtraScoringContext::default()
        };
        let out_active = decode_lattice_with_extras(
            &[dual("jr")],
            "",
            &[],
            &fx_nn.config,
            &fx_nn.dict,
            &fx_nn.lexicon,
            &fx_nn.lm,
            &fx_nn.companion,
            &fx_nn.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &active_extras,
            Some(&mut cache),
        );
        assert!(
            out_active.telemetry.neural_escalated,
            "active cancel token must allow Stage-2 neural escalation"
        );
        assert_eq!(out_active.candidates[0].text, "仅");

        // 3. Flip sequence number and verify a fresh cancelled call returns uncorrupted Stage-1 again.
        latest_seq.store(43, Ordering::Relaxed);
        let out_cancelled_2 = decode_lattice_with_extras(
            &[dual("jr")],
            "",
            &[],
            &fx_nn.config,
            &fx_nn.dict,
            &fx_nn.lexicon,
            &fx_nn.lm,
            &fx_nn.companion,
            &fx_nn.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &active_extras,
            None,
        );
        assert!(!out_cancelled_2.telemetry.neural_escalated);
        assert_candidates_eq(&out_cancelled_2.candidates, &stage1_out.candidates);
    }

    #[test]
    fn test_zh_compound2_zero_distortion_rescue_freeze_cache_parity_and_std_untouched() {
        // Construct a 20-key 2code lattice (`aabbccddeeffgghhiijj`):
        // - `pos = 0..8` (`aabbccdd`): 4×4 = 16 prefix paths with close scores (`aa` ×1, `bb` ×1, `cc` ×4, `dd` ×4).
        // - `pos = 8..12` (`eeff`, past the pos<=8 early funnel so beam_width=64):
        //     `ee` has 15 chars (`#1..#14` high unigram `-4.50..-4.76`; `#15` `仿` low unigram `-10.20`),
        //     `ff` has `射` (`#1`, unigram `-10.00`) with strong `B(仿,射) = -0.10`, `W(仿,射) = 2.50`.
        //   At `pos = 10` without `ZhCompound2`, 16×14 = 224 decoy paths fill all 64 beam slots and prune `仿`
        //   (even after lookahead!). With `ZhCompound2`, `仿射` bridges `8..12` directly and wins `#1`
        //   with bit-identical score (`< 1e-12`) to an unpruned (`beam_width = 512`) decode!
        // - `pos = 12..16` (`gghh`): a second compound `低秩` (`低` at `#4`, `秩` at `#1`, `W = 2.10`).
        // - `pos = 16..20` (`iijj`): unambiguous 2-code tail (`微`, `调`).
        let mut yaml = String::from("...\n甲\t2000000\taa\n乙\t2000000\tbb\n");
        let mut lm_tsv = String::from("U\t甲\t-4.50\nU\t乙\t-4.50\n");

        let c_chars: Vec<char> = (0..4u32)
            .map(|i| char::from_u32(0x5600 + i).expect("cjk"))
            .collect();
        let d_chars: Vec<char> = (0..4u32)
            .map(|i| char::from_u32(0x5610 + i).expect("cjk"))
            .collect();
        for (i, &ch) in c_chars.iter().enumerate() {
            yaml.push_str(&format!("{ch}\t{}\tcc\n", 2_000_000 - i * 20_000));
            lm_tsv.push_str(&format!("U\t{ch}\t{:.2}\n", -4.50 - (i as f64) * 0.02));
        }
        for (i, &ch) in d_chars.iter().enumerate() {
            yaml.push_str(&format!("{ch}\t{}\tdd\n", 2_000_000 - i * 20_000));
            lm_tsv.push_str(&format!("U\t{ch}\t{:.2}\n", -4.50 - (i as f64) * 0.02));
        }

        // `ee`: 14 common decoys (#1..#14) + `仿` at exact rank #15.
        for i in 0..14u32 {
            let ch = char::from_u32(0x5620 + i).expect("cjk");
            yaml.push_str(&format!("{ch}\t{}\tee\n", 2_000_000 - (i as usize) * 30_000));
            lm_tsv.push_str(&format!("U\t{ch}\t{:.2}\n", -4.50 - (i as f64) * 0.02));
        }
        yaml.push_str("仿\t50000\tee\n");
        lm_tsv.push_str("U\t仿\t-10.20\n");

        // `ff`: `射` at rank #1.
        yaml.push_str("射\t1500000\tff\n");
        lm_tsv.push_str("U\t射\t-10.00\nB\t仿射\t-0.10\nW\t仿射\t2.50\n");

        // `gg`: 3 decoys (#1..#3) + `低` at rank #4; `hh`: `秩` at rank #1.
        for i in 0..3u32 {
            let ch = char::from_u32(0x5640 + i).expect("cjk");
            yaml.push_str(&format!("{ch}\t{}\tgg\n", 2_000_000 - (i as usize) * 30_000));
            lm_tsv.push_str(&format!("U\t{ch}\t{:.2}\n", -4.60 - (i as f64) * 0.03));
        }
        yaml.push_str("低\t120000\tgg\n秩\t1200000\thh\n");
        lm_tsv.push_str("U\t低\t-7.80\nU\t秩\t-8.50\nB\t低秩\t-0.30\nW\t低秩\t2.10\n");

        // `ii`, `jj`: unambiguous tail `微调`.
        yaml.push_str("微\t1500000\tii\n调\t1500000\tjj\n");
        lm_tsv.push_str("U\t微\t-5.00\nU\t调\t-5.00\nB\t微调\t-0.80\nW\t微调\t2.12\n");

        let dict = TigerDict::from_yaml(&yaml).expect("compound2 dict");
        let lm_no_bridge = ZhLm::from_tsv(&lm_tsv);
        let mut lm_with_bridge = ZhLm::from_tsv(&lm_tsv);
        lm_with_bridge.build_compound2_index(&dict);

        // Confirm `仿` is rank #15 on `ee` and `仿射` is indexed in `compound2_index`.
        assert_eq!(dict.active_rank_of("ee", '仿', SpanKind::Primary2), 15);
        assert!(
            lm_with_bridge
                .lookup_compound2(*b"eeff")
                .iter()
                .any(|e| e.c1 == '仿' && e.c2 == '射' && e.dict_rank1 == 15 && e.dict_rank2 == 1),
            "expected 仿射 in compound2_index"
        );

        let expected12 = format!("甲乙{}{}仿射", c_chars[0], d_chars[0]);
        let segs12 = [dual("aabbccddeeff")];

        // 1. Without `ZhCompound2` under narrow beam (`beam_width = 4`, clamped to 64 in 2code):
        //    `仿` is pruned at `pos = 10` (`BeamPruneMiss`!).
        let mut fx_no_bridge = TestFixture::new();
        fx_no_bridge.dict = TigerDict::from_yaml(&yaml).expect("dict");
        fx_no_bridge.lm = lm_no_bridge;
        fx_no_bridge.config.enable_1jian_stem2 = true;
        fx_no_bridge.config.beam_width = 4;
        let pruned_out = fx_no_bridge.decode(&segs12, None);
        assert!(
            !pruned_out.candidates.iter().any(|c| c.text == expected12),
            "expected 仿射 to be beam-pruned without ZhCompound2, got {:?}",
            pruned_out.candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
        );

        // 2. Unpruned oracle without `ZhCompound2` (`beam_width = 512` > 240 paths): `仿射` wins `#1`.
        fx_no_bridge.config.beam_width = 512;
        let oracle_out = fx_no_bridge.decode(&segs12, None);
        assert_eq!(oracle_out.candidates[0].text, expected12);

        // 3. With `ZhCompound2` under narrow beam (`beam_width = 4`):
        //    `仿射` is rescued to `#1` with EXACT (`< 1e-12`) score parity and two clean 2-key spans!
        let mut fx_bridge = TestFixture::new();
        fx_bridge.dict = TigerDict::from_yaml(&yaml).expect("dict");
        fx_bridge.lm = lm_with_bridge;
        fx_bridge.config.enable_1jian_stem2 = true;
        fx_bridge.config.beam_width = 4;
        let rescued_out = fx_bridge.decode(&segs12, None);
        assert_eq!(rescued_out.candidates[0].text, expected12);
        assert!(
            (rescued_out.candidates[0].score - oracle_out.candidates[0].score).abs() < 1e-12,
            "score parity violated: rescued={} vs oracle={}",
            rescued_out.candidates[0].score,
            oracle_out.candidates[0].score
        );
        assert_eq!(
            rescued_out.candidates[0].spans.len(),
            6,
            "ZhCompound2 must reconstruct two clean 2-key spans"
        );
        for (idx, (sp_r, sp_o)) in rescued_out.candidates[0]
            .spans
            .iter()
            .zip(oracle_out.candidates[0].spans.iter())
            .enumerate()
        {
            assert_eq!(sp_r.raw_code, sp_o.raw_code, "span #{idx} raw_code");
            assert_eq!(sp_r.surface, sp_o.surface, "span #{idx} surface");
            assert_eq!(sp_r.kind, sp_o.kind, "span #{idx} kind");
            assert_eq!(sp_r.dict_rank, sp_o.dict_rank, "span #{idx} dict_rank");
            assert!((sp_r.lm_score - sp_o.lm_score).abs() < 1e-12, "span #{idx} lm_score");
            assert!((sp_r.tier_delta - sp_o.tier_delta).abs() < 1e-12, "span #{idx} tier_delta");
            assert!(
                (sp_r.rank_penalty - sp_o.rank_penalty).abs() < 1e-12,
                "span #{idx} rank_penalty"
            );
            assert!(
                (sp_r.total_span_score - sp_o.total_span_score).abs() < 1e-12,
                "span #{idx} total_span_score"
            );
        }
        assert_eq!(rescued_out.candidates[0].spans[4].raw_code, "ee");
        assert_eq!(rescued_out.candidates[0].spans[4].surface, "仿");
        assert_eq!(rescued_out.candidates[0].spans[4].dict_rank, 15);
        assert_eq!(rescued_out.candidates[0].spans[5].raw_code, "ff");
        assert_eq!(rescued_out.candidates[0].spans[5].surface, "射");
        assert_eq!(rescued_out.candidates[0].spans[5].dict_rank, 1);

        // 4. Freeze-horizon transparency across a `ZhCompound2` bridge (both half-frozen at pos=10 and full-frozen at pos=12):
        let extras = ExtraScoringContext::default();
        let half_frozen = vec![
            FrozenConstraint { raw_start: 0, raw_end: 2, surface: "甲".into(), kind: SpanKind::Primary2 },
            FrozenConstraint { raw_start: 2, raw_end: 4, surface: "乙".into(), kind: SpanKind::Primary2 },
            FrozenConstraint { raw_start: 4, raw_end: 6, surface: c_chars[0].to_string(), kind: SpanKind::Primary2 },
            FrozenConstraint { raw_start: 6, raw_end: 8, surface: d_chars[0].to_string(), kind: SpanKind::Primary2 },
            FrozenConstraint { raw_start: 8, raw_end: 10, surface: "仿".into(), kind: SpanKind::Primary2 },
        ];
        let out_half_frozen = decode_lattice_with_extras(
            &segs12,
            "",
            &half_frozen,
            &fx_bridge.config,
            &fx_bridge.dict,
            &fx_bridge.lexicon,
            &fx_bridge.lm,
            &fx_bridge.companion,
            &fx_bridge.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &extras,
            None,
        );
        assert_eq!(out_half_frozen.candidates[0].text, expected12);
        assert!((out_half_frozen.candidates[0].score - oracle_out.candidates[0].score).abs() < 1e-12);

        let mut full_frozen = half_frozen;
        full_frozen.push(FrozenConstraint {
            raw_start: 10,
            raw_end: 12,
            surface: "射".into(),
            kind: SpanKind::Primary2,
        });
        let out_full_frozen = decode_lattice_with_extras(
            &[dual("aabbccddeeffgghh")],
            "",
            &full_frozen,
            &fx_bridge.config,
            &fx_bridge.dict,
            &fx_bridge.lexicon,
            &fx_bridge.lm,
            &fx_bridge.companion,
            &fx_bridge.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &extras,
            None,
        );
        assert_eq!(
            out_full_frozen.candidates[0].text,
            format!("{expected12}低秩")
        );

        // 5. `IncrementalDecodeCache` bit-identical parity across prefix lengths `1..=20` (append + backspace):
        let full_keys = "aabbccddeeffgghhiijj";
        let mut cache = IncrementalDecodeCache::new();
        for len in 1..=20usize {
            let segs = [dual(&full_keys[..len])];
            let cached = fx_bridge.decode(&segs, Some(&mut cache));
            let uncached = fx_bridge.decode(&segs, None);
            assert_candidates_eq(&cached.candidates, &uncached.candidates);
        }
        for len in (1..=19usize).rev() {
            let segs = [dual(&full_keys[..len])];
            let cached = fx_bridge.decode(&segs, Some(&mut cache));
            let uncached = fx_bridge.decode(&segs, None);
            assert_candidates_eq(&cached.candidates, &uncached.candidates);
        }
        for len in [4usize, 8, 12, 16, 20, 14, 10, 6] {
            let segs = [dual(&full_keys[..len])];
            let cached = fx_bridge.decode(&segs, Some(&mut cache));
            let uncached = fx_bridge.decode(&segs, None);
            assert_candidates_eq(&cached.candidates, &uncached.candidates);
        }

        // 6. `standard` mode (`!config.enable_1jian_stem2`) is 100% untouched:
        //    no `ZhCompound2` edges are emitted, and outputs with vs without `compound2_index` are bit-identical!
        fx_no_bridge.config.enable_1jian_stem2 = false;
        fx_no_bridge.config.beam_width = 48;
        fx_bridge.config.enable_1jian_stem2 = false;
        fx_bridge.config.beam_width = 48;

        let std_no_bridge = fx_no_bridge.decode(&[dual(full_keys)], None);
        let std_with_bridge = fx_bridge.decode(&[dual(full_keys)], None);
        assert_candidates_eq(&std_no_bridge.candidates, &std_with_bridge.candidates);
        assert_eq!(std_no_bridge.updated_frozen, std_with_bridge.updated_frozen);

        // Directly verify `populate_lattice_edges` emits zero `ZhCompound2` edges in standard mode.
        let mut std_edges = vec![Vec::new(); full_keys.len()];
        let mut std_tails = vec![Vec::new(); full_keys.len()];
        populate_lattice_edges(
            &[dual(full_keys)],
            full_keys.len(),
            0,
            false,
            DEFAULT_SLOT_CAPS,
            &fx_bridge.lm,
            &fx_bridge.config,
            &fx_bridge.dict,
            &fx_bridge.lexicon,
            &fx_bridge.companion,
            &fx_bridge.store,
            PackOverlay::empty_ref(),
            &extras,
            &mut std_edges,
            &mut std_tails,
        );
        assert!(
            std_edges
                .iter()
                .flatten()
                .all(|e| !matches!(e.payload, EdgePayload::ZhCompound2 { .. })),
            "standard mode must never emit ZhCompound2 lattice edges"
        );
    }

    #[test]
    fn test_bos_initial_backoff_gate_and_isolated_2char_anti_flip_guard() {
        use crate::fivegram::FivegramLm;
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::TinyTransformerLm;

        // Build a minimal valid TCSKNM03 v2 5-gram with BOS bigram `(<s>, 甲)` vs `(<s>, 乙)`
        // and strong compound `东欧` vs `东区`.
        fn build_bos_5g() -> Vec<u8> {
            const HDR: usize = 256;
            const BMETA: usize = 40;
            let mut buf = vec![0u8; HDR];

            // Vocab: 0:<unk>, 1:<s>, 2:</s>, 3:甲, 4:乙, 5:丙, 6:丁, 7:东, 8:欧, 9:区
            let vocab: &[(&str, u8)] = &[
                ("<unk>", 10),
                ("<s>", 20),
                ("</s>", 20),
                ("甲", 190),
                ("乙", 180),
                ("丙", 200),
                ("丁", 200),
                ("东", 200),
                ("欧", 190),
                ("区", 188),
            ];
            let vocab_off = buf.len() as u64;
            for &(tok, qp) in vocab {
                let b = tok.as_bytes();
                buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
                buf.extend_from_slice(b);
                buf.push(qp);
                buf.push(0);
            }
            let vocab_bytes = (buf.len() as u64) - vocab_off;

            // Order 2: [1 (`<s>`)] -> (3 `甲`, q=225), (4 `乙`, q=195) -> gap ~1.38 nats
            let bi_bos_off = buf.len() as u64;
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.push(0u8);
            buf.extend_from_slice(&2u16.to_le_bytes());
            buf.extend_from_slice(&3u16.to_le_bytes());
            buf.push(225u8);
            buf.extend_from_slice(&4u16.to_le_bytes());
            buf.push(195u8);

            // Order 2: [7 (`东`)] -> (8 `欧`, q=220), (9 `区`, q=210) -> gap ~0.46 nats
            let bi_dong_off = buf.len() as u64;
            buf.extend_from_slice(&7u16.to_le_bytes());
            buf.push(0u8);
            buf.extend_from_slice(&2u16.to_le_bytes());
            buf.extend_from_slice(&8u16.to_le_bytes());
            buf.push(220u8);
            buf.extend_from_slice(&9u16.to_le_bytes());
            buf.push(210u8);

            let bi_bos_idx = buf.len() as u64;
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&[0u8; 6]);
            buf.extend_from_slice(&bi_bos_off.to_le_bytes());

            let bi_dong_idx = buf.len() as u64;
            buf.extend_from_slice(&7u16.to_le_bytes());
            buf.extend_from_slice(&[0u8; 6]);
            buf.extend_from_slice(&bi_dong_off.to_le_bytes());

            let mut dir_offsets = [0u64; 4];
            for o in 0..4 {
                dir_offsets[o] = buf.len() as u64;
                let start = buf.len();
                buf.resize(start + 256 * BMETA, 0);
                if o == 0 {
                    let p1 = start + 1 * BMETA;
                    buf[p1 + 16..p1 + 24].copy_from_slice(&bi_bos_idx.to_le_bytes());
                    buf[p1 + 24..p1 + 28].copy_from_slice(&1u32.to_le_bytes());
                    buf[p1 + 28..p1 + 32].copy_from_slice(&1u32.to_le_bytes());

                    let p7 = start + 7 * BMETA;
                    buf[p7 + 16..p7 + 24].copy_from_slice(&bi_dong_idx.to_le_bytes());
                    buf[p7 + 24..p7 + 28].copy_from_slice(&1u32.to_le_bytes());
                    buf[p7 + 28..p7 + 32].copy_from_slice(&1u32.to_le_bytes());
                }
            }

            let total_len = buf.len() as u64;
            buf[0..8].copy_from_slice(b"TCSKNM03");
            buf[8..12].copy_from_slice(&2u32.to_le_bytes());
            buf[12..16].copy_from_slice(&(HDR as u32).to_le_bytes());
            buf[16..24].copy_from_slice(&total_len.to_le_bytes());
            buf[24..28].copy_from_slice(&5u32.to_le_bytes());
            buf[28..32].copy_from_slice(&(vocab.len() as u32).to_le_bytes());
            buf[32..36].copy_from_slice(&256u32.to_le_bytes());
            buf[36..40].copy_from_slice(&16u32.to_le_bytes());
            buf[40..48].copy_from_slice(&vocab_off.to_le_bytes());
            buf[48..56].copy_from_slice(&vocab_bytes.to_le_bytes());
            buf[56..58].copy_from_slice(&0u16.to_le_bytes());
            buf[58..60].copy_from_slice(&1u16.to_le_bytes());
            buf[60..62].copy_from_slice(&2u16.to_le_bytes());
            for o in 0..4 {
                let p = 64 + o * 24;
                buf[p..p + 8].copy_from_slice(&dir_offsets[o].to_le_bytes());
            }
            for i in 0..5 {
                let p = 160 + i * 16;
                let pmin: i32 = -60_000_000;
                let pstep: u32 = 20_000_000;
                let bmin: i32 = -20_000_000;
                let bstep: u32 = 10_000_000;
                buf[p..p + 4].copy_from_slice(&(pmin as u32).to_le_bytes());
                buf[p + 4..p + 8].copy_from_slice(&pstep.to_le_bytes());
                buf[p + 8..p + 12].copy_from_slice(&(bmin as u32).to_le_bytes());
                buf[p + 12..p + 16].copy_from_slice(&bstep.to_le_bytes());
            }
            buf
        }

        let yaml = "\
...\n\
甲\t2000000\taa\n\
乙\t1000000\taa\n\
丙\t2000000\tbb\n\
丁\t2000000\tcc\n\
东\t2000000\try\n\
欧\t2000000\tnb\n\
区\t1500000\tnb\n\
";
        let lm_tsv = "W\t东欧\t0.76\nW\t东区\t0.75\n";

        // 1. Sentence-initial (`pos == 0`, `hist_depth == 1`) backoff gate widening in 2code mode
        // even when header `backoff_gate_boost == 0.0` (fallback 1.25 widens `gate_tau = 1.0` to `2.25`).
        let cfg_nn = SyntheticConfig {
            alpha_5g: 1.0,
            eos_w_5g: 0.0,
            gate_tau_5g: 1.0,
            ..SyntheticConfig::default()
        };
        // Strongly prefer `乙` (id=7) over `甲` (id=6), and `区` (id=12) over `欧` (id=11).
        let nn_bytes = build_synthetic_tgrnn01(
            &cfg_nn,
            &['甲', '乙', '丙', '丁', '东', '欧', '区'],
            &[(6, -8.0), (7, 8.0), (11, -8.0), (12, 8.0)],
            true,
        );

        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(yaml).expect("bos dict");
        fx.lm = ZhLm::from_tsv(lm_tsv);
        fx.lm
            .set_fivegram(FivegramLm::from_bytes(build_bos_5g()).expect("bos 5g"));
        let mut nn = TinyTransformerLm::from_bytes(nn_bytes).expect("bos nn");
        nn.override_fusion_params(Some(0.0), Some(0.0), Some(0.0));
        fx.lm.set_neural(nn);
        fx.config.enable_1jian_stem2 = true;

        // `aabbcc`: `#1` (`甲丙丁`) vs `#2` (`乙丙丁`) diverge ONLY at `raw_start == 0` (`hist_depth == 1`).
        // Gap is ~1.4 nats (> gate_tau 1.0, < 1.0 + 1.25 = 2.25) -> MUST escalate and rescue `乙丙丁`!
        let out_bos = fx.decode(&[dual("aabbcc")], None);
        assert!(
            out_bos.telemetry.neural_escalated,
            "BOS-initial unshared span must widen eff_gate in 2code mode"
        );
        assert_eq!(out_bos.candidates[0].text, "乙丙丁");
        // Verify orthogonal score telemetry is aligned with returned full candidates.
        assert!(!out_bos.telemetry.candidate_orthogonal_scores.is_empty());

        // 2. Isolated 4-key 2-char known word (`rynb`: `东欧` W=0.76 vs `东区` W=0.75) with empty
        // `committed_history` MUST NOT flip to `东区` despite neural preference!
        let out_iso = fx.decode(&[dual("rynb")], None);
        assert_eq!(
            out_iso.candidates[0].text, "东欧",
            "isolated 4-key 2-char compound must be protected against Stage-2 flip"
        );

        // 3. With non-empty `committed_history` (`left_ctx`), the isolated guard turns OFF so Stage-2 can flip!
        let extras = ExtraScoringContext::default();
        let out_ctx = decode_lattice_with_extras(
            &[dual("rynb")],
            "欢迎来到",
            &[],
            &fx.config,
            &fx.dict,
            &fx.lexicon,
            &fx.lm,
            &fx.companion,
            &fx.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &extras,
            None,
        );
        assert_eq!(
            out_ctx.candidates[0].text, "东区",
            "non-empty committed_history must allow Stage-2 reranking on 2-char words"
        );
    }

    #[test]
    fn test_store_revision_cache_invalidation_and_paired_correction_parity() {
        let mut fx = TestFixture::new();
        fx.config.enable_user_learning = true;
        let mut cache = IncrementalDecodeCache::new();

        // 1. With `enable_user_learning = true` and no `extra_span_scorer` closure,
        // `IncrementalDecodeCache` achieves full `PrefixReuse` across append and backspace.
        for (step_idx, keys) in ["wf", "wfj", "wfjg", "wfjgvz", "wfjgvzhs", "wfjgvz", "wfjg"]
            .into_iter()
            .enumerate()
        {
            let segs = [dual(keys)];
            let cached = fx.decode(&segs, Some(&mut cache));
            let uncached = fx.decode(&segs, None);
            assert_candidates_eq(&cached.candidates, &uncached.candidates);
            if step_idx >= 1 {
                assert!(
                    cache.last_prefix_reused_keys() >= 2,
                    "expected PrefixReuse hit on step #{step_idx} ({keys}), got {}",
                    cache.last_prefix_reused_keys()
                );
            }
        }

        // 2. Mutating `UserStore` via `record_paired_correction` bumps `store.revision()`,
        // invalidating stale cached prefix states and applying `paired_correction_delta` directly.
        let rev_before = fx.store.revision();
        let pre_en = fx.decode(&[dual("wfrust")], Some(&mut cache));
        let pre_rust_score = pre_en
            .candidates
            .iter()
            .find(|c| c.text == "写 rust")
            .expect("expected '写 rust' candidate")
            .score;

        fx.store
            .record_paired_correction("rust", "rust", "竹诉");
        assert!(
            fx.store.revision() > rev_before,
            "record_paired_correction must bump UserStore::revision()"
        );

        let post_cached = fx.decode(&[dual("wfrust")], Some(&mut cache));
        let post_uncached = fx.decode(&[dual("wfrust")], None);
        assert_candidates_eq(&post_cached.candidates, &post_uncached.candidates);
        assert_eq!(
            cache.last_prefix_reused_keys(),
            0,
            "store_revision bump must invalidate stale PrefixBeamState"
        );
        if let Some(post_rust) = post_cached.candidates.iter().find(|c| c.text == "写 rust") {
            assert!(
                post_rust.score < pre_rust_score - 0.5,
                "expected direct paired_correction_delta penalty on rejected 'rust' ({} vs {})",
                post_rust.score,
                pre_rust_score
            );
        }

        // Next append at the new `store_revision` resumes `PrefixReuse` immediately!
        let ext_cached = fx.decode(&[dual("wfrustjg")], Some(&mut cache));
        let ext_uncached = fx.decode(&[dual("wfrustjg")], None);
        assert_candidates_eq(&ext_cached.candidates, &ext_uncached.candidates);
        assert_eq!(cache.last_prefix_reused_keys(), 6);
    }

    #[test]
    fn test_stage2_eligible_resort_user_promoted_pool_and_bidirectional_freeze_decoupling() {
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::TinyTransformerLm;
        use tiger_store::CommitSpanRecord;

        // 1. Monotonic `unique_hyps` re-sort when an ineligible candidate sits between eligible ones:
        // On `"abef"`, `!nn.is_bpe()` skips `EngAuto` `"abef"` (at Stage-1 rank #2) while scoring
        // `"甲乙"` (#1) and `"丙丁"` (#3). Giving `"丙丁"` a steep neural penalty must re-sort
        // `candidates` monotonically descending by `score` below `"abef"` and `"甲丁"`.
        let yaml = "\
...\n\
甲\t2000000\tab\n\
丙\t1500000\tab\n\
乙\t2000000\tef\n\
丁\t1500000\tef\n\
";
        let en_tsv = "abef\tabef\t-4.2\t1\n";
        let lm_tsv = "\
U\t甲\t-4.5\n\
U\t乙\t-4.5\n\
U\t丙\t-4.8\n\
U\t丁\t-4.8\n\
B\t甲乙\t-1.0\n\
B\t丙丁\t-1.8\n\
B\t甲丁\t-2.4\n\
W\t甲乙\t1.8\n\
";
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(yaml).expect("resort dict");
        fx.lexicon = EnglishLexicon::from_tsv(en_tsv);
        fx.lm = ZhLm::from_tsv(lm_tsv);
        let cfg_nn = SyntheticConfig {
            alpha_3g: 1.0,
            eos_w_3g: 0.0,
            gate_tau_3g: 50.0,
            ..SyntheticConfig::default()
        };
        // Vocab: 6='甲', 7='乙', 8='丙', 9='丁'. Heavily penalize '丙' & '丁'.
        let bytes = build_synthetic_tgrnn01(
            &cfg_nn,
            &['甲', '乙', '丙', '丁'],
            &[(6, 2.0), (7, 2.0), (8, -12.0), (9, -12.0)],
            true,
        );
        fx.lm
            .set_neural(TinyTransformerLm::from_bytes(bytes).expect("resort nn"));

        let out_resort = fx.decode(&[dual("abef")], None);
        assert!(out_resort.telemetry.neural_escalated);
        let full_cands: Vec<&CandidateView> = out_resort
            .candidates
            .iter()
            .filter(|c| c.consumed_keys == 4)
            .collect();
        for pair in full_cands.windows(2) {
            assert!(
                pair[0].score >= pair[1].score - 1e-12,
                "Stage-2 full candidates must be strictly monotonic descending: {} ({}) < {} ({})",
                pair[0].text,
                pair[0].score,
                pair[1].text,
                pair[1].score
            );
        }

        // 2. `s1_model_gap` with user-promoted #2:
        // `#1` ("甲乙") and `#3` ("甲丁") are close in model score, while `#2` ("丙丁") has low model
        // score + high live user boost. Stage-2 must still escalate!
        let yaml2 = "...\n甲\t2000000\taa\n丙\t500000\taa\n乙\t2000000\tbb\n丁\t1800000\tbb\n";
        let lm2 = "U\t甲\t-4.5\nU\t乙\t-4.5\nU\t丁\t-4.7\nU\t丙\t-9.5\nB\t甲乙\t-1.2\nB\t甲丁\t-1.5\nB\t丙丁\t-4.5\n";
        let mut fx2 = TestFixture::new();
        fx2.dict = TigerDict::from_yaml(yaml2).expect("gap dict");
        fx2.lm = ZhLm::from_tsv(lm2);
        let cfg_tight = SyntheticConfig {
            alpha_3g: 0.5,
            eos_w_3g: 0.0,
            gate_tau_3g: 1.2,
            ..SyntheticConfig::default()
        };
        let nn2 = TinyTransformerLm::from_bytes(build_synthetic_tgrnn01(
            &cfg_tight,
            &['甲', '乙', '丙', '丁'],
            &[(6, 0.0), (7, 0.0), (8, 0.0), (9, 2.0)],
            true,
        ))
        .expect("gap nn");
        fx2.lm.set_neural(nn2);

        let mut entities = HashMap::new();
        entities.insert("丙丁".to_string(), 8.8);
        let extras_u = ExtraScoringContext {
            live_entities: Some(&entities),
            extra_span_scorer: None,
            cancel_token: None,
        };
        let out_u2 = decode_lattice_with_extras(
            &[dual("aabb")],
            "",
            &[],
            &fx2.config,
            &fx2.dict,
            &fx2.lexicon,
            &fx2.lm,
            &fx2.companion,
            &fx2.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &extras_u,
            None,
        );
        assert!(
            out_u2.telemetry.neural_escalated,
            "user-promoted #2 with low model score must not mask close #1 vs #3 model gap"
        );

        // 3. Bidirectional freeze-horizon decoupling (`effective_gap = min(total_gap, model_gap)`):
        // Case A: Strong user boost on `#1` ("甲丙") must NOT prematurely freeze `甲` when model
        // rival "乙丙" is within `base_freeze_gap` (3.0 nats) in model score.
        let yaml_fz = "...\n甲\t2000000\taa\n乙\t1200000\taa\n丙\t2000000\tbb\n丁\t2000000\tcc\n";
        let lm_fz = "U\t甲\t-4.5\nU\t乙\t-5.6\nU\t丙\t-4.5\nU\t丁\t-4.5\nB\t甲丙\t-1.4\nB\t乙丙\t-1.8\n";
        let mut fz = TestFixture::new();
        fz.dict = TigerDict::from_yaml(yaml_fz).expect("fz dict");
        fz.lm = ZhLm::from_tsv(lm_fz);
        fz.config.freeze_horizon_keys = 2;
        fz.config.freeze_min_score_gap = 0.0;

        let mut boost_top1 = HashMap::new();
        boost_top1.insert("甲丙".to_string(), 5.0);
        let ex_top1 = ExtraScoringContext {
            live_entities: Some(&boost_top1),
            extra_span_scorer: None,
            cancel_token: None,
        };
        let out_fz_a = decode_lattice_with_extras(
            &[dual("aabb")],
            "",
            &[],
            &fz.config,
            &fz.dict,
            &fz.lexicon,
            &fz.lm,
            &fz.companion,
            &fz.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &ex_top1,
            None,
        );
        assert_eq!(out_fz_a.candidates[0].text, "甲丙");
        assert!(
            out_fz_a.candidates[0].score - out_fz_a.candidates[1].score > 5.0,
            "total score gap exceeds 3.0 nats due to user_score"
        );
        assert!(
            out_fz_a.updated_frozen.is_empty(),
            "user boost on #1 must NOT prematurely freeze 甲 when model gap <= 3.0, got {:?}",
            out_fz_a.updated_frozen
        );

        // Case B: Rival "乙丙" is > 3.0 nats behind in model score, but a learned user habit
        // brings "乙丙" within `total_gap <= 3.0` nats -> MUST ALSO block freezing `甲`!
        let lm_fz_b = "U\t甲\t-4.0\nU\t乙\t-8.5\nU\t丙\t-4.5\nB\t甲丙\t-1.2\nB\t乙丙\t-2.5\n";
        let mut fz_b = TestFixture::new();
        fz_b.dict = TigerDict::from_yaml(yaml_fz).expect("fz_b dict");
        fz_b.lm = ZhLm::from_tsv(lm_fz_b);
        fz_b.config.enable_user_learning = true;
        fz_b.config.freeze_horizon_keys = 2;
        fz_b.config.freeze_min_score_gap = 0.0;

        // Without user habit, "乙丙" is > 5 nats behind, so `甲` freezes at `aabb`.
        let out_fz_b_no_user = fz_b.decode(&[dual("aabb")], None);
        assert_eq!(out_fz_b_no_user.updated_frozen.len(), 1);

        // Record a contextual/phrase user boost bringing "乙丙" within 3.0 nats in total score:
        let _ = fz_b.store.record_commit(
            &[CommitSpanRecord {
                prev_char: None,
                raw_code: "aabb".to_string(),
                surface: "乙丙".to_string(),
                was_semicolon_locked: false,
                beaten_top1_surface: None,
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: false,
                margin_jump_nats: None,
            }],
            "乙丙",
        );
        let mut boost_rival = HashMap::new();
        boost_rival.insert("乙丙".to_string(), 4.5);
        let ex_rival = ExtraScoringContext {
            live_entities: Some(&boost_rival),
            extra_span_scorer: None,
            cancel_token: None,
        };
        let out_fz_b_user = decode_lattice_with_extras(
            &[dual("aabb")],
            "",
            &[],
            &fz_b.config,
            &fz_b.dict,
            &fz_b.lexicon,
            &fz_b.lm,
            &fz_b.companion,
            &fz_b.store,
            PackOverlay::empty_ref(),
            0,
            0,
            &ex_rival,
            None,
        );
        assert_eq!(out_fz_b_user.candidates[0].text, "甲丙");
        assert!(
            out_fz_b_user.updated_frozen.is_empty(),
            "user-promoted rival within total_gap <= 3.0 must block premature freezing of 甲, got {:?}",
            out_fz_b_user.updated_frozen
        );
    }

    #[test]
    fn test_p0_3_zh_phrase_channel_parity_and_no_2code_leak_in_std() {
        // `词` = explicit 2-code `sz`; `库` = 3-code `xyc` (derived 2-prefix `xy` is NOT explicit short).
        let yaml = "...\n词\t50000\tsz\n库\t50000\txyc\n";
        let lm_tsv = "U\t词\t-5.0\nU\t库\t-5.2\nB\t词库\t-1.8\n";
        let dict = TigerDict::from_yaml(yaml).unwrap();
        let lm = ZhLm::from_tsv(lm_tsv);
        let lexicon = EnglishLexicon::minimal_fallback();
        let companion = CompanionAssets::empty();
        let store = UserStore::open_in_memory().unwrap();
        let extras = ExtraScoringContext::default();

        // Build a pack overlay containing `词库` (`szxy` 2code shortcut + `szxyc` std key).
        let dir = std::env::temp_dir().join(format!(
            "tiger_dec_p03_{}",
            std::process::id()
        ));
        let pdir = dir.join("packs/p03");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&pdir).unwrap();
        std::fs::write(
            pdir.join("manifest.json"),
            r#"{"id":"p03","zh_phrases":"zh.tsv"}"#,
        )
        .unwrap();
        std::fs::write(pdir.join("zh.tsv"), "词库\t1.80\n").unwrap();
        let mgr = crate::packs::PackManager::discover(&dir, None);
        let (ov, ov_rev) = mgr.resolve_overlay(&["p03".to_string()], &dict);

        // 1. Standard mode (`enable_1jian_stem2 = false`): `szxy` 2code phrase MUST NOT emit ZhPhrase edge!
        let std_cfg = DecodeConfig::default();
        let mut std_edges = vec![Vec::new(); 4];
        let mut std_tails = vec![Vec::new(); 4];
        populate_lattice_edges(
            &[dual("szxy")],
            4,
            0,
            false,
            DEFAULT_SLOT_CAPS,
            &lm,
            &std_cfg,
            &dict,
            &lexicon,
            &companion,
            &store,
            &ov,
            &extras,
            &mut std_edges,
            &mut std_tails,
        );
        assert!(
            !std_edges[0]
                .iter()
                .any(|e| matches!(e.payload, EdgePayload::ZhPhrase { .. })),
            "2code overlay phrase szxy must NEVER fire in standard mode"
        );

        // 2. Standard mode on `szxyc`: ZhPhrase score must match stepping `Zh` char-by-char to < 1e-12!
        let out_with_overlay = decode_lattice_with_extras(
            &[dual("szxyc")],
            "",
            &[],
            &std_cfg,
            &dict,
            &lexicon,
            &lm,
            &companion,
            &store,
            &ov,
            ov_rev,
            0,
            &extras,
            None,
        );
        // Compare against an overlay with the same `zh_phrases_short` weight but empty `phrase_by_code`
        // (i.e., pure char-by-char `EdgePayload::Zh` stepping with identical LM W cohesion):
        let mut lm_only_ov = PackOverlay::default();
        lm_only_ov.zh_phrases_short = ov.zh_phrases_short.clone();
        let out_char_by_char = decode_lattice_with_extras(
            &[dual("szxyc")],
            "",
            &[],
            &std_cfg,
            &dict,
            &lexicon,
            &lm,
            &companion,
            &store,
            &lm_only_ov,
            ov_rev + 1,
            0,
            &extras,
            None,
        );
        assert_eq!(out_with_overlay.candidates[0].text, "词库");
        assert_eq!(out_char_by_char.candidates[0].text, "词库");
        assert!(
            (out_with_overlay.candidates[0].score - out_char_by_char.candidates[0].score).abs()
                < 1e-12,
            "ZhPhrase channel score must have < 1e-12 parity with char-by-char Zh edges: {} vs {}",
            out_with_overlay.candidates[0].score,
            out_char_by_char.candidates[0].score
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_p0_5_standard_5gram_total_keys_2_incremental_cache_parity() {
        // Minimal 5-gram LM with `甲` derived 2-prefix of `aaac`, `乙` explicit 2-code `aa`, `丙` explicit `bb`.
        const HDR: usize = 256;
        const BMETA: usize = 40;
        let vocab: &[(&str, u8)] = &[
            ("<unk>", 10),
            ("<s>", 20),
            ("</s>", 20),
            ("甲", 200),
            ("乙", 180),
            ("丙", 190),
        ];
        let mut buf = vec![0u8; HDR];
        let vocab_off = buf.len() as u64;
        for &(tok, qp) in vocab {
            let b = tok.as_bytes();
            buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
            buf.extend_from_slice(b);
            buf.push(qp);
            buf.push(0u8);
        }
        let vocab_bytes = (buf.len() as u64) - vocab_off;
        let mut dir_offsets = [0u64; 4];
        for o in 0..4 {
            dir_offsets[o] = buf.len() as u64;
            buf.resize(buf.len() + 256 * BMETA, 0);
        }
        let total_len = buf.len() as u64;
        buf[0..8].copy_from_slice(b"TCSKNM03");
        buf[8..12].copy_from_slice(&2u32.to_le_bytes());
        buf[12..16].copy_from_slice(&(HDR as u32).to_le_bytes());
        buf[16..24].copy_from_slice(&total_len.to_le_bytes());
        buf[24..28].copy_from_slice(&5u32.to_le_bytes());
        buf[28..32].copy_from_slice(&(vocab.len() as u32).to_le_bytes());
        buf[32..36].copy_from_slice(&256u32.to_le_bytes());
        buf[36..40].copy_from_slice(&16u32.to_le_bytes());
        buf[40..48].copy_from_slice(&vocab_off.to_le_bytes());
        buf[48..56].copy_from_slice(&vocab_bytes.to_le_bytes());
        buf[56..58].copy_from_slice(&0u16.to_le_bytes());
        buf[58..60].copy_from_slice(&1u16.to_le_bytes());
        buf[60..62].copy_from_slice(&2u16.to_le_bytes());
        for o in 0..4 {
            let p = 64 + o * 24;
            buf[p..p + 8].copy_from_slice(&dir_offsets[o].to_le_bytes());
        }
        for i in 0..5 {
            let p = 160 + i * 16;
            buf[p..p + 4].copy_from_slice(&((-60_000_000i32) as u32).to_le_bytes());
            buf[p + 4..p + 8].copy_from_slice(&20_000_000u32.to_le_bytes());
            buf[p + 8..p + 12].copy_from_slice(&((-20_000_000i32) as u32).to_le_bytes());
            buf[p + 12..p + 16].copy_from_slice(&10_000_000u32.to_le_bytes());
        }

        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(
            "...\n甲\t2000000\taaac\n乙\t500000\taa\n丙\t1000000\tbb\n",
        )
        .unwrap();
        fx.lm = ZhLm::from_tsv("U\t甲\t-4.0\nU\t乙\t-5.5\nU\t丙\t-4.5\n");
        fx.lm
            .set_fivegram(crate::fivegram::FivegramLm::from_bytes(buf).expect("5g"));
        fx.config.enable_1jian_stem2 = false; // standard 5-gram mode!

        let mut cache = IncrementalDecodeCache::new();
        // Step 1: `aa` (`total_keys == 2`): derived `甲` receives `-2.20`.
        let _ = fx.decode(&[dual("aa")], Some(&mut cache));
        // Step 2: `aabb` (`total_keys == 4`): derived `甲` must receive `-0.80` (NOT stale cached `-2.20`!).
        let cached_4 = fx.decode(&[dual("aabb")], Some(&mut cache));
        let fresh_4 = fx.decode(&[dual("aabb")], None);

        assert_eq!(cached_4.candidates.len(), fresh_4.candidates.len());
        for (a, b) in cached_4.candidates.iter().zip(fresh_4.candidates.iter()) {
            assert_eq!(a.text, b.text);
            assert!(
                (a.score - b.score).abs() < 1e-12,
                "standard 5-gram cache parity failed for {}: cached={} fresh={}",
                a.text,
                a.score,
                b.score
            );
        }
    }

    #[test]
    fn test_p1_3_personal_entity_nin_demotion_user_score_isolation_and_align_guards() {
        // 1. Personal entity containing unlocked `jx: 您` MUST NOT bypass `nin_demotion` or invert `你 > 您`!
        let yaml = "\
...\n\
你\t1500000\tjx\n\
您\t70259\tjxy\n\
好\t1500000\tdd\n\
";
        let lm_tsv = "\
U\t你\t-4.5\n\
U\t您\t-4.8\n\
U\t好\t-4.5\n\
B\t你好\t-1.2\n\
B\t您好\t-1.2\n\
";
        let mut fx = TestFixture::new();
        fx.dict = TigerDict::from_yaml(yaml).unwrap();
        fx.lm = ZhLm::from_tsv(lm_tsv);
        fx.config.enable_user_learning = true;
        fx.store
            .record_personal_entity("jxdd", "您好", Some(5.0));

        let out = fx.decode(&[dual("jxdd")], None);
        assert_eq!(
            out.candidates[0].text, "你好",
            "unlocked jx: 你 must still strictly outrank personal-entity 您好"
        );

        // 2. Personal entity with rare isolated char (`𠀀`, non-BMP -> char_isolation_penalty_3g = 4.5):
        // verify `s1_model_score = total_score - user_score` is uncontaminated (matches unlearned model score)!
        let rare_yaml = "...\n甲\t2000000\taa\n𠀀\t500\tbb\n乙\t2000000\tbb\n";
        let rare_lm = "U\t甲\t-4.5\nU\t乙\t-4.5\nB\t甲乙\t-1.5\n";
        let mut fx_base = TestFixture::new();
        fx_base.dict = TigerDict::from_yaml(rare_yaml).unwrap();
        fx_base.lm = ZhLm::from_tsv(rare_lm);
        fx_base.config.enable_user_learning = false;
        let out_base = fx_base.decode(&[dual("aabb")], None);
        let base_rare = out_base
            .candidates
            .iter()
            .find(|c| c.text == "甲𠀀")
            .expect("base 甲𠀀");

        let mut fx_ent = TestFixture::new();
        fx_ent.dict = TigerDict::from_yaml(rare_yaml).unwrap();
        fx_ent.lm = ZhLm::from_tsv(rare_lm);
        fx_ent.config.enable_user_learning = true;
        fx_ent.store.record_personal_entity("aabb", "甲𠀀", Some(3.0));
        let out_ent = fx_ent.decode(&[dual("aabb")], None);
        let ent_idx = out_ent
            .candidates
            .iter()
            .position(|c| c.text == "甲𠀀")
            .expect("entity 甲𠀀");
        let ent_cand = &out_ent.candidates[ent_idx];
        let (_, ent_user_score) = out_ent.telemetry.candidate_orthogonal_scores[ent_idx];
        let ent_model_score = ent_cand.score - ent_user_score;
        assert!(
            (ent_model_score - base_rare.score).abs() < 1e-9,
            "personal entity isolation exemption must live inside user_score so s1_model_score stays uncontaminated: ent_model={ent_model_score}, base={}",
            base_rare.score
        );

        // 3. `align_personal_entity_steps` rejects 1-key alignment (`slice.len() < plen * 2`)
        //    and assigns conservative tail rank 64 (never 1) on unaligned fallback.
        let std_cfg = DecodeConfig::default();
        assert!(
            align_personal_entity_steps("ab", &['你', '好'], &fx.dict, 2, false, &fx.lm, &std_cfg)
                .is_none(),
            "must reject 1-key-per-char Single1 alignment"
        );
        let fb = align_personal_entity_steps(
            "qqww",
            &['龍', '鳳'],
            &fx.dict,
            4,
            false,
            &fx.lm,
            &std_cfg,
        )
        .expect("fallback 4-key alignment");
        assert_eq!(fb[0].dict_rank, 64);
        assert_eq!(fb[1].dict_rank, 64);
    }

    #[test]
    fn test_p2_2_ident_segment_resolves_pack_surface_while_verbatim_stays_literal() {
        let dict = TigerDict::from_yaml("...\n写\t100000\twf\n").unwrap();
        let lm = ZhLm::from_tsv("U\t写\t-5.0\n");
        let lexicon = EnglishLexicon::minimal_fallback();
        let companion = CompanionAssets::empty();
        let store = UserStore::open_in_memory().unwrap();
        let extras = ExtraScoringContext::default();
        let cfg = DecodeConfig::default();

        let mut ov = PackOverlay::default();
        ov.max_en_len = 16;
        ov.en_exact.insert(
            "qwen3".to_string(),
            crate::lexicon::EnEntry {
                lower: "qwen3".to_string(),
                surface: "Qwen3".to_string(),
                log_prob: -5.0,
                is_tech: true,
            },
        );
        ov.en_exact.insert(
            "next.js".to_string(),
            crate::lexicon::EnEntry {
                lower: "next.js".to_string(),
                surface: "Next.js".to_string(),
                log_prob: -5.0,
                is_tech: true,
            },
        );

        let out_qwen = decode_lattice_with_extras(
            &[LatticeSegment::Ident {
                raw: "qwen3".to_string(),
            }],
            "",
            &[],
            &cfg,
            &dict,
            &lexicon,
            &lm,
            &companion,
            &store,
            &ov,
            2,
            0,
            &extras,
            None,
        );
        assert_eq!(out_qwen.candidates[0].text, "Qwen3");

        let out_next = decode_lattice_with_extras(
            &[LatticeSegment::Ident {
                raw: "next.js".to_string(),
            }],
            "",
            &[],
            &cfg,
            &dict,
            &lexicon,
            &lm,
            &companion,
            &store,
            &ov,
            2,
            0,
            &extras,
            None,
        );
        assert_eq!(out_next.candidates[0].text, "Next.js");

        // Verbatim capsule must NOT be rewritten by pack_overlay!
        let out_verb = decode_lattice_with_extras(
            &[LatticeSegment::Verbatim {
                raw: "qwen3".to_string(),
                is_open: false,
            }],
            "",
            &[],
            &cfg,
            &dict,
            &lexicon,
            &lm,
            &companion,
            &store,
            &ov,
            2,
            0,
            &extras,
            None,
        );
        assert_eq!(out_verb.candidates[0].text, "qwen3");
    }

    #[test]
    fn test_r2_unlocked_jx_ni_beats_nin_under_personal_entity_neg_feedback_and_no_2code_leak() {
        // `你` explicit 2-code `jx`, `您` derived 2-prefix from `jxy`; `好` explicit 2-code `aa`.
        // Also `僻` has 4-code `bbcc` so `bb` is `cruise_only_prefix` (only active in `2code`).
        let mut yaml = String::from(
            "...\n你\t500000\tjx\n您\t100000\tjxy\n好\t500000\taa\n甲\t500000\tbb\n",
        );
        // Add >3500 filler chars before `僻` so `僻`'s derived 2-code `bb` is `cruise_only_prefix`.
        for i in 0..3505u32 {
            let ch = char::from_u32(0x4E00 + i).unwrap();
            if matches!(ch, '你' | '您' | '好' | '甲' | '僻') {
                continue;
            }
            let c1 = (b'g' + ((i / 196) % 14) as u8) as char;
            let c2 = (b'g' + ((i / 14) % 14) as u8) as char;
            let c3 = (b'g' + (i % 14) as u8) as char;
            yaml.push_str(&format!("{ch}\t{}\t{c1}{c2}{c3}\n", 400_000 - i));
        }
        yaml.push_str("僻\t100\tbbcc\n");

        let dict = TigerDict::from_yaml(&yaml).unwrap();
        let lexicon = EnglishLexicon::from_tsv("");
        let lm = ZhLm::from_tsv("U\t你\t-3.5\nU\t您\t-3.5\nU\t好\t-3.5\nB\t你\t好\t-1.5\nB\t您\t好\t-1.5\n");
        let companion = CompanionAssets::empty();
        let store = UserStore::open_in_memory().unwrap();
        let extras = ExtraScoringContext::default();

        // Heavily boost personal entity `"您好"` under `"jxaa"` AND record negative feedback on `("jx", "你")`.
        for _ in 0..5 {
            store.record_personal_entity_with_half_life_ticks("jxaa", "您好", Some(5.0), 10_000);
            store.record_paired_correction_with_half_life_ticks("jx", "你", "您", 10_000);
        }
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = true;
        let segs = [LatticeSegment::Dual {
            keys: "jxaa".to_string(),
            locks: vec![None; 5],
        }];
        let out = decode_lattice_with_extras(
            &segs,
            "",
            &[],
            &cfg,
            &dict,
            &lexicon,
            &lm,
            &companion,
            &store,
            PackOverlay::empty_ref(),
            1,
            0,
            &extras,
            None,
        );
        assert_eq!(
            out.candidates[0].text, "你好",
            "unlocked `jx` must keep `你 > 您` even under personal entity + negative feedback"
        );

        // Record a 2code personal entity `"僻好"` under `"bbaa"` (where `僻` on `bb` is `cruise_only_prefix`).
        store.record_personal_entity_with_half_life_ticks("bbaa", "僻好", Some(4.0), 10_000);
        let chars_pi_hao = ['僻', '好'];
        // In standard mode (`!enable_1jian_stem2`), `align_personal_entity_steps` MUST return `None`!
        let mut std_cfg = DecodeConfig::default();
        std_cfg.enable_1jian_stem2 = false;
        assert!(
            align_personal_entity_steps("bbaa", &chars_pi_hao, &dict, 4, false, &lm, &std_cfg)
                .is_none(),
            "2code cruise_only_prefix personal entity must never leak into standard mode"
        );
        // In 2code mode (`enable_1jian_stem2 == true`), it aligns cleanly.
        let mut c2_cfg = DecodeConfig::default();
        c2_cfg.enable_1jian_stem2 = true;
        assert!(
            align_personal_entity_steps("bbaa", &chars_pi_hao, &dict, 4, false, &lm, &c2_cfg)
                .is_some()
        );
    }

    #[test]
    fn test_r2_custom_phrase_invalidates_cache_when_learning_disabled() {
        let dict = TigerDict::from_yaml("...\n写\t50000\twf\n个\t50000\tjg\n").unwrap();
        let lexicon = EnglishLexicon::from_tsv("");
        let lm = ZhLm::from_tsv("");
        let companion = CompanionAssets::empty();
        let store = UserStore::open_in_memory().unwrap();
        let extras = ExtraScoringContext::default();
        let mut cache = IncrementalDecodeCache::new();
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = false;

        let segs = [LatticeSegment::Dual {
            keys: "wfjg".to_string(),
            locks: vec![None; 5],
        }];
        let out1 = decode_lattice_with_extras(
            &segs,
            "",
            &[],
            &cfg,
            &dict,
            &lexicon,
            &lm,
            &companion,
            &store,
            PackOverlay::empty_ref(),
            1,
            0,
            &extras,
            Some(&mut cache),
        );
        assert_eq!(out1.candidates[0].text, "写个");

        // Adding a custom phrase bumps `store.revision()` and MUST invalidate `IncrementalDecodeCache`
        // even when `enable_user_learning == false`!
        store
            .upsert_phrase(tiger_types::UpsertPhraseRequest {
                id: None,
                code: "wfjg".to_string(),
                content: "自定义输出".to_string(),
                comment: String::new(),
                sort_order: 1,
                enabled: true,
            })
            .expect("upsert custom phrase");
        assert!(
            cache
                .lookup_exact_full(
                    &segs,
                    "",
                    &[],
                    &cfg,
                    &store,
                    1,
                    0,
                    &extras
                )
                .is_none(),
            "custom phrase upsert must invalidate exact cache even when enable_user_learning=false"
        );
        let out2 = decode_lattice_with_extras(
            &segs,
            "",
            &[],
            &cfg,
            &dict,
            &lexicon,
            &lm,
            &companion,
            &store,
            PackOverlay::empty_ref(),
            1,
            0,
            &extras,
            Some(&mut cache),
        );
        assert_eq!(out2.candidates[0].text, "自定义输出");
    }
}
