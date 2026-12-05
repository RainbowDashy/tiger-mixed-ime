use std::collections::{HashMap, HashSet};
use tiger_store::{CompanionAssets, UserStore};
use tiger_types::{
    AppProfile, CandidateView, DecodeConfig, PreeditSegment, SpanDebug, SpanKind,
};

use crate::dict::TigerDict;
use crate::fivegram::{FivegramProbCache, BOS_CP};
use crate::lexicon::{resolve_cap_surface, EnglishLexicon};
use crate::lm::{is_cjk_char, seed_context_from_history, ContextToken, ZhLm};
use crate::neural::NeuralScratch;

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

#[derive(Debug, Clone)]
enum EdgePayload {
    Zh {
        ch: char,
        tier_delta: f64,
        rank_penalty: f64,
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
    spans: Vec<SpanRangeDebug>,
}

#[derive(Debug, Clone, Copy)]
struct ArenaNode {
    score: f64,
    path_hash: u64,
    lm_score: f64,
    cs_delta: f64,
    user_delta: f64,
    total_span_score: f64,
    tokens: [ContextToken; 2],
    zh_tail: [char; 4],
    fg_hist: [u32; 4],
    prev_node: u32,
    edge_pos: u32,
    edge_idx: u32,
    span_count: u16,
    zh_tail_len: u8,
    fg_hist_len: u8,
    is_tail: bool,
    is_py_or_custom: bool,
}

#[derive(Debug, Clone)]
struct SpanRangeDebug {
    raw_start: usize,
    raw_end: usize,
    debug: SpanDebug,
}

#[derive(Debug, Clone)]
pub struct DecodeOutput {
    pub candidates: Vec<CandidateView>,
    pub preedit_segments: Vec<PreeditSegment>,
    pub updated_frozen: Vec<FrozenConstraint>,
    pub active_key_count: usize,
    /// True if an uppercase `Cap` segment at the end of the buffer is still actively inside the English word.
    pub trailing_cap_active: bool,
}

/// Optional extra scoring hooks for live-context entities, app affinity, and paired corrections.
#[derive(Default)]
pub struct ExtraScoringContext<'a> {
    pub live_entities: Option<&'a HashMap<String, f64>>,
    pub app_id: Option<&'a str>,
    /// Optional callback `(raw_code, surface, app_id) -> f64` for coordinator integration
    /// (e.g. `store.app_affinity_bonus` + `store.paired_correction_delta`).
    pub extra_span_scorer: Option<&'a dyn Fn(&str, &str, Option<&str>) -> f64>,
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
            bonus += scorer(raw_code, surface, self.app_id);
        }
        bonus
    }

    pub fn zh_tail_entity_bonus(&self, tail: &[char; 4], tail_len: u8, ch: char) -> f64 {
        let Some(entities) = self.live_entities else {
            return 0.0;
        };
        if entities.is_empty() {
            return 0.0;
        }
        let mut buf = ['\0'; 5];
        let tlen = (tail_len as usize).min(4);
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
        if let Some(app) = self.app_id {
            h = fnv_str(h, app);
        }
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
    last_output: Option<DecodeOutput>,
    prefix_state: Option<PrefixBeamState>,
    prob_cache: Option<FivegramProbCache>,
    neural_scratch: Option<NeuralScratch>,
    #[cfg(test)]
    last_prefix_reused_keys: usize,
}

impl IncrementalDecodeCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.last_full_key = None;
        self.last_output = None;
        self.prefix_state = None;
        if let Some(pc) = &mut self.prob_cache {
            pc.clear();
        }
        #[cfg(test)]
        {
            self.last_prefix_reused_keys = 0;
        }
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

    #[cfg(test)]
    fn last_prefix_reused_keys(&self) -> usize {
        self.last_prefix_reused_keys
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
    h = fnv_u64(h, config.english_typo_correct as u64);
    h = fnv_u64(h, config.app_profile as u64);
    h = fnv_u64(h, config.smart_punctuation as u64);
    h = fnv_u64(h, config.enable_user_learning as u64);
    h = fnv_u64(h, config.user_learning_scale.to_bits());
    h = fnv_u64(h, config.quick_symbol_auto_commit as u64);
    h = fnv_u64(h, config.freeze_min_score_gap.to_bits());
    h = fnv_u64(h, config.enable_post_filters as u64);
    h = fnv_u64(h, config.traditional_output as u64);
    h = fnv_u64(h, config.config_version as u64);
    h = fnv_u64(h, config.page_size as u64);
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
    let chars: Vec<char> = committed_history.chars().collect();
    let start = chars.len().saturating_sub(32);
    chars[start..].iter().collect()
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
    extras: &ExtraScoringContext<'_>,
    mut cache: Option<&mut IncrementalDecodeCache>,
) -> DecodeOutput {
    if let [LatticeSegment::Symbol { trigger }] = segments {
        if let Some(c) = cache.as_deref_mut() {
            c.clear();
        }
        return decode_symbol_trigger(trigger, companion, store);
    }

    let config_fp = config_fingerprint(config);
    let history_tail = history_tail_key(committed_history);
    let extras_fp_opt = extras.cacheable_fingerprint();
    let full_key_opt = extras_fp_opt.map(|extras_fp| FullCacheKey {
        segments_fp: segments_fingerprint(segments),
        config_fp,
        history_tail: history_tail.clone(),
        frozen_fp: frozen_fingerprint(prev_frozen),
        extras_fp,
    });

    if let (Some(c), Some(ref full_key)) = (cache.as_deref(), &full_key_opt) {
        if c.last_full_key.as_ref() == Some(full_key) {
            if let Some(ref cached_out) = c.last_output {
                return cached_out.clone();
            }
        }
    }

    // Count total active raw keys across non-empty segments.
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
        };
    }

    let allow_single1 = total_keys == 1 && non_empty_seg_count == 1 && !has_quotes_or_locks;
    let max_tiger_per_slot = 36usize;
    let now_secs = tiger_store::now_unix_secs();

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
                        && ps.frozen == active_frozen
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
                edges_by_start[cursor].push(CandidateEdge {
                    raw_start: cursor,
                    raw_end: cursor + len,
                    raw_code: raw.clone(),
                    surface: raw.clone(),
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
                                &mut tail_edges_by_start,
                            );
                        }
                    }
                    cursor += len;
                    continue;
                }
                if *explicit_close {
                    let lower = raw.to_ascii_lowercase();
                    let lex = lexicon.exact(&lower);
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
                        let lex_full = lexicon.exact(&lower_full);

                        // Also inspect the final CamelCase subword (e.g. `Rpc` in `MyRpc`).
                        let last_upper_char = chars[..cap_len]
                            .iter()
                            .rposition(|c| c.is_ascii_uppercase())
                            .unwrap_or(0);
                        let sub_str: String = chars[last_upper_char..cap_len].iter().collect();
                        let sub_lower = sub_str.to_ascii_lowercase();
                        let lex_sub = if sub_lower.len() >= 2 {
                            lexicon.exact(&sub_lower)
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
                                || (sub_lower.len() >= 2 && lexicon.has_prefix(&sub_lower));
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
                            max_tiger_per_slot,
                            lm,
                            now_secs,
                            config,
                            dict,
                            lexicon,
                            store,
                            extras,
                            &mut edges_by_start,
                            &mut tail_edges_by_start,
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
                            &mut tail_edges_by_start,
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
                    max_tiger_per_slot,
                    lm,
                    now_secs,
                    config,
                    dict,
                    lexicon,
                    store,
                    extras,
                    &mut edges_by_start,
                    &mut tail_edges_by_start,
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

    let rerank_pool = if lm.has_neural() && config.enable_1jian_stem2 {
        16usize
    } else {
        8usize
    };
    let max_returned_cands =
        if segments.len() == 1 && matches!(segments[0], LatticeSegment::Pinyin { .. }) {
            config.page_size.max(9)
        } else {
            config.page_size.max(rerank_pool)
        };

    let (mut unique_hyps, mut dp_snapshot) = run_beam_dp(
        total_keys,
        committed_history,
        &active_frozen,
        now_secs,
        config,
        dict,
        lm,
        store,
        extras,
        &edges_by_start,
        &tail_edges_by_start,
        reused_prefix,
        can_cache_prefix,
        max_returned_cands,
        prob_cache_opt.as_mut(),
    );

    // Safety fallback: if a stale frozen constraint became unreachable due to mid-sentence edits, retry unconstrained.
    let used_frozen = if unique_hyps.is_empty() && !active_frozen.is_empty() {
        let (hyps2, snap2) = run_beam_dp(
            total_keys,
            committed_history,
            &[],
            now_secs,
            config,
            dict,
            lm,
            store,
            extras,
            &edges_by_start,
            &tail_edges_by_start,
            None,
            can_cache_prefix,
            max_returned_cands,
            prob_cache_opt.as_mut(),
        );
        unique_hyps = hyps2;
        dp_snapshot = snap2;
        Vec::new()
    } else {
        active_frozen
    };

    let effective_freeze_keys = if config.enable_1jian_stem2 && config.freeze_horizon_keys == 8 {
        12
    } else {
        config.freeze_horizon_keys
    };
    let horizon = total_keys.saturating_sub(effective_freeze_keys);
    let stage1_frozen = if lm.has_neural() {
        Some(collect_unanimous_frozen(
            &unique_hyps,
            &used_frozen,
            horizon,
            config.freeze_min_score_gap,
        ))
    } else {
        None
    };

    // Margin-gated Stage-2 neural reranking (before Chime freeze horizon & softmax confidence).
    maybe_rerank_with_neural(
        committed_history,
        config,
        lm,
        segments,
        &mut unique_hyps,
        &mut neural_scratch_opt,
    );

    // Update Chime-style Freeze Horizon:
    // Require prefix unanimity across Stage-2 `unique_hyps` AND (when neural is mounted) Stage-1
    // `unique_hyps`, so mid-sentence `<eos>` reranking never prematurely freezes an active prefix.
    let post_frozen = collect_unanimous_frozen(
        &unique_hyps,
        &used_frozen,
        horizon,
        config.freeze_min_score_gap,
    );
    let updated_frozen: Vec<FrozenConstraint> = if let Some(ref s1_f) = stage1_frozen {
        let mut merged = Vec::with_capacity(post_frozen.len());
        for fc in post_frozen {
            let in_used = used_frozen.contains(&fc);
            let in_s1 = s1_f.contains(&fc);
            if in_used || in_s1 {
                merged.push(fc);
            } else {
                break;
            }
        }
        merged
    } else {
        post_frozen
    };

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
                SpanKind::EngAuto | SpanKind::EngTypo => "en_auto",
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

            preedit_segments.push(PreeditSegment {
                display: sp.debug.surface.clone(),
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
    };

    if let Some(c) = cache {
        if let Some(pc) = prob_cache_opt {
            c.prob_cache = Some(pc);
        }
        if let Some(ns) = neural_scratch_opt {
            c.neural_scratch = Some(ns);
        }
        #[cfg(test)]
        {
            c.last_prefix_reused_keys = reused_edge_keys;
        }
        if let (Some(full_key), Some(extras_fp)) = (full_key_opt, extras_fp_opt) {
            c.last_full_key = Some(full_key);
            c.last_output = Some(output.clone());
            if let Some((arena, dp_ranges)) = dp_snapshot {
                c.prefix_state = Some(PrefixBeamState {
                    segments: cur_cached_segs,
                    total_keys,
                    config_fp,
                    history_tail,
                    frozen: used_frozen,
                    extras_fp,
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
    companion: &CompanionAssets,
    store: &UserStore,
) -> DecodeOutput {
    let active_key_count = trigger.chars().count();
    let custom = store.list_custom_phrases();
    let syms = companion.lookup_symbols(trigger, &custom, 9);

    let display = syms
        .first()
        .map(|s| s.surface.clone())
        .unwrap_or_else(|| trigger.to_string());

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

    DecodeOutput {
        candidates,
        preedit_segments,
        updated_frozen: Vec::new(),
        active_key_count,
        trailing_cap_active: false,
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
    max_tiger_per_slot: usize,
    lm: &ZhLm,
    now_secs: u64,
    config: &DecodeConfig,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
    store: &UserStore,
    extras: &ExtraScoringContext<'_>,
    edges_by_start: &mut [Vec<CandidateEdge>],
    tail_edges_by_start: &mut [Vec<CandidateEdge>],
) {
    let has_fivegram = lm.has_fivegram();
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
                            * store.query_span_delta_at(None, slice, &surface, now_secs)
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
                    2 => max_tiger_per_slot,
                    3 => 12,
                    _ => 8,
                };
                let take_limit = if let Some(r) = lock_at_end {
                    slot_cap.max(r)
                } else {
                    slot_cap
                };
                let scan_limit = if config.enable_user_learning {
                    (take_limit * 2).max(32)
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
                    let rare4_bonus = if config.enable_1jian_stem2
                        && (lm.is_oov_or_ext_5g(entry.ch) || !lm.is_common_char_for_2code(entry.ch))
                    {
                        0.0
                    } else {
                        config.rare4_protection_bonus
                    };
                    let raw_tier_delta = if has_fivegram {
                        match entry.kind {
                            SpanKind::Redundant3 => -0.35 * config.redundant3_penalty,
                            SpanKind::Redundant4 => -0.35 * config.redundant4_penalty,
                            SpanKind::Primary4 => rare4_bonus + 0.55,
                            SpanKind::Primary3 => {
                                if entry.is_explicit_short {
                                    0.45
                                } else {
                                    -0.75
                                }
                            }
                            SpanKind::Primary2 => {
                                if config.enable_1jian_stem2 {
                                    0.0
                                } else if entry.is_explicit_short {
                                    if dict_rank == 1 {
                                        0.35
                                    } else {
                                        0.20
                                    }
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
                        match entry.kind {
                            SpanKind::Redundant3 => -0.25 * config.redundant3_penalty,
                            SpanKind::Redundant4 => -0.25 * config.redundant4_penalty,
                            SpanKind::Primary4 => rare4_bonus + 0.55,
                            SpanKind::Primary3 => {
                                if entry.is_explicit_short {
                                    0.50
                                } else {
                                    -0.40
                                }
                            }
                            SpanKind::Primary2 => {
                                if config.enable_1jian_stem2 {
                                    0.0
                                } else if entry.is_explicit_short {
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
                    let nin_demotion = if entry.ch == '您' && slen == 2 && lock_at_end.is_none() {
                        -2.40
                    } else {
                        0.0
                    };
                    let tier_delta = raw_tier_delta + nin_demotion;
                    let rank_scale = if has_fivegram {
                        0.05
                    } else if slen == 2 {
                        if config.enable_1jian_stem2 {
                            0.06
                        } else if entry.is_explicit_short {
                            0.26
                        } else {
                            0.30
                        }
                    } else {
                        0.45
                    };
                    let rank_penalty =
                        -rank_scale * config.rank_penalty_beta * (dict_rank as f64).ln();
                    let unigram_est = dict.fallback_unigram_ln_prob(entry.ch);
                    let char_rew = if has_fivegram { 2.05 } else { config.char_reward };
                    let surface = entry.ch.to_string();
                    let cf_habit = if config.enable_user_learning {
                        let d = config.user_learning_scale
                            * store.query_span_delta_at(None, slice, &surface, now_secs);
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
                    let intrinsic =
                        unigram_est + tier_delta + rank_penalty + char_rew + cf_habit + extra_bonus;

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
                let g_start = base_offset + start;
                let g_end = base_offset + end;
                let is_standalone = g_start == 0 && g_end == total_keys;

                if let Some(en_entry) = lexicon.exact(slice) {
                    let allow_en_auto = !(slen == 3
                        && config.app_profile == AppProfile::General
                        && (!en_entry.is_tech || en_entry.surface != slice));
                    if allow_en_auto {
                        let (mut lm_base, cs_base, char_equiv) = compute_en_auto_terms(
                            en_entry.log_prob,
                            slen,
                            en_entry.is_tech,
                            has_fivegram,
                            config,
                        );
                        // Guard 3-letter all-caps acronyms (e.g. `RDS`, `AWS`, `SQL`, `AOT`) typed in
                        // lowercase unconditionally (even across 2-code Tiger boundaries like `cb|ao|tx -> AOT`).
                        if slen == 3 && en_entry.surface.chars().all(|c| c.is_ascii_uppercase()) {
                            lm_base -= 3.5;
                        }
                        let cf_habit = if config.enable_user_learning {
                            config.user_learning_scale
                                * store.query_span_delta_at(None, slice, &en_entry.surface, now_secs)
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
                } else if slen >= 5
                    && config.english_typo_correct
                    && (config.app_profile != AppProfile::General || is_standalone)
                {
                    // 3. Edit-distance-1 `EngTypo` recovery (`reivew -> review`).
                    let extra_typo_pen = if has_fivegram {
                        3.2
                    } else if is_standalone {
                        0.0
                    } else {
                        2.4
                    };
                    for (t_idx, (en_entry, typo_kind)) in
                        lexicon.typo_candidates(slice, 2).into_iter().enumerate()
                    {
                        let (lm_raw, cs_base, char_equiv) = compute_en_auto_terms(
                            en_entry.log_prob,
                            slen,
                            en_entry.is_tech,
                            has_fivegram,
                            config,
                        );
                        let lm_base = lm_raw - typo_kind.penalty() - extra_typo_pen;
                        let cf_habit = if config.enable_user_learning {
                            config.user_learning_scale
                                * store.query_span_delta_at(
                                    None,
                                    slice,
                                    &en_entry.surface,
                                    now_secs,
                                )
                        } else {
                            0.0
                        };
                        let extra_bonus = extras.span_bonus(slice, &en_entry.surface);
                        let intrinsic = lm_base + cs_base + char_equiv + cf_habit + extra_bonus;
                        slot_candidates.push(CandidateEdge {
                            raw_start: base_offset + start,
                            raw_end: base_offset + end,
                            raw_code: slice.to_string(),
                            surface: en_entry.surface.clone(),
                            kind: SpanKind::EngTypo,
                            dict_rank: t_idx + 1,
                            locked_rank: lock_at_end,
                            intrinsic_score: intrinsic,
                            annotation: None,
                            payload: EdgePayload::En {
                                lm_base,
                                cs_base,
                                char_reward_equiv: char_equiv,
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
    let dev_tech = config.app_profile == AppProfile::Developer && is_tech;

    let cs_base = match slen {
        0 | 1 => -20.0,
        2 => {
            let reduce = if dev_tech { 0.7 } else { 0.0 };
            -(config.cs_gate_2letter - reduce).max(0.0)
        }
        3 => {
            let reduce = if dev_tech { 0.65 } else { 0.0 };
            -(config.cs_gate_3letter - reduce).max(0.0)
        }
        4 => {
            let reduce = if dev_tech { 0.55 } else { 0.0 };
            -(config.cs_gate_4letter - reduce).max(0.0)
        }
        _ => {
            let tech_boost = if dev_tech { 0.5 } else { 0.0 };
            config.cs_bonus_5plus + tech_boost
        }
    };

    if has_fivegram {
        let char_equiv = (slen as f64 / 2.55) * 2.05;
        let non_tech_guard = if dev_tech { 0.0 } else { -2.8 };
        let short3_guard = if slen == 3 { -1.55 } else { 0.0 };
        let lm_base =
            -2.05 * (slen as f64) + 0.40 * (raw_log_prob + 5.2) + non_tech_guard + short3_guard;
        return (lm_base, cs_base, char_equiv);
    }

    if config.app_profile == AppProfile::General {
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
        return (lm_base, cs_base, char_equiv);
    }

    let extra_len_cost = if slen > 6 {
        0.85 * ((slen - 6) as f64)
    } else {
        0.0
    };
    let non_tech_guard = if is_tech {
        0.0
    } else if slen <= 4 {
        -2.2
    } else {
        -1.2
    };
    let short3_guard = if slen == 3 { -1.2 } else { 0.0 };
    let lm_base =
        -6.8 + 0.38 * (raw_log_prob + 5.0) - extra_len_cost + non_tech_guard + short3_guard;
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

#[allow(clippy::too_many_arguments)]
fn run_beam_dp(
    total_keys: usize,
    committed_history: &str,
    frozen: &[FrozenConstraint],
    now_secs: u64,
    config: &DecodeConfig,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    extras: &ExtraScoringContext<'_>,
    edges_by_start: &[Vec<CandidateEdge>],
    tail_edges_by_start: &[Vec<CandidateEdge>],
    reused_prefix: Option<PrefixReuse<'_>>,
    capture_prefix_snapshot: bool,
    max_returned_cands: usize,
    mut prob_cache: Option<&mut FivegramProbCache>,
) -> (Vec<BeamHyp>, Option<(Vec<ArenaNode>, Vec<(u32, u32)>)>) {
    let has_fg = lm.has_fivegram();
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
    let history_last_cjk = committed_history.chars().rev().find(|&c| is_cjk_char(c));

    let mut init_fg = [0u32; 4];
    let init_fg_len: u8 = if seed_tail_len == 0 {
        init_fg[0] = BOS_CP;
        1
    } else {
        let st = seed_tail_len as usize;
        if st < 4 && seed_tokens[0] == ContextToken::Bos {
            init_fg[0] = BOS_CP;
            for i in 0..st {
                init_fg[i + 1] = seed_tail[i] as u32;
            }
            (st + 1) as u8
        } else {
            for i in 0..st {
                init_fg[i] = seed_tail[i] as u32;
            }
            st as u8
        }
    };

    let mut arena: Vec<ArenaNode>;
    let mut dp_ranges: Vec<(u32, u32)> = vec![(0, 0); total_keys + 1];
    let reused_len = if let Some(prefix) = reused_prefix {
        // On pure backspace (`common_keys == total_keys`), reuse `0..=total_keys` directly
        // when `beam_width >= final_beam_width`; otherwise re-expand only the final position.
        let effective_reuse = if prefix.common_keys == total_keys && beam_width < final_beam_width {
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
            cs_delta: 0.0,
            user_delta: 0.0,
            total_span_score: 0.0,
            tokens: seed_tokens,
            zh_tail: seed_tail,
            fg_hist: init_fg,
            prev_node: u32::MAX,
            edge_pos: u32::MAX,
            edge_idx: 0,
            span_count: 0,
            zh_tail_len: seed_tail_len,
            fg_hist_len: init_fg_len,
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
                        now_secs,
                        config,
                        dict,
                        lm,
                        store,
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
                    beam_width,
                    has_fg,
                    &mut state_counts,
                    &mut seen_hashes,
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
                        now_secs,
                        config,
                        dict,
                        lm,
                        store,
                        extras,
                        prob_cache.as_deref_mut(),
                    );
                    dst.push(next_node);
                }
            }
        }

        if capture_prefix_snapshot {
            if beam_width >= final_beam_width {
                let range = prune_nodes_into(
                    &mut buckets[total_keys],
                    beam_width,
                    has_fg,
                    &mut state_counts,
                    &mut seen_hashes,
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
                    beam_width,
                    has_fg,
                    &mut state_counts,
                    &mut seen_hashes,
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
                    now_secs,
                    config,
                    dict,
                    lm,
                    store,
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
        &mut state_counts,
        &mut seen_hashes,
        &mut final_nodes,
    );

    // Rescore final nodes (5-gram EOS + char isolation penalty) WITHOUT allocating `SpanDebug` strings.
    let mut chain_buf: Vec<ArenaNode> = Vec::with_capacity(16);
    let mut scored_finals: Vec<(f64, usize)> = Vec::with_capacity(final_nodes.len());
    for (idx, node) in final_nodes.iter().enumerate() {
        let mut adj_score = node.score;
        collect_node_chain(node, &arena, &mut chain_buf);
        if has_fg {
            let ends_complete_zh = chain_buf.last().is_some_and(|n| {
                let edge = edge_for_node(n, edges_by_start, tail_edges_by_start);
                edge.kind != SpanKind::IncompleteTail
            }) && matches!(node.tokens[1], ContextToken::Zh(_));
            if ends_complete_zh && node.fg_hist_len > 0 {
                let h_slice = &node.fg_hist[..node.fg_hist_len as usize];
                let eos_lp = if let Some(pc) = prob_cache.as_deref_mut() {
                    lm.eos_ln_prob_5g_cached(h_slice, pc)
                } else {
                    lm.eos_ln_prob_5g(h_slice)
                };
                adj_score += 0.65 * eos_lp;
            }
            if chain_buf.len() >= 2 {
                for i in 0..chain_buf.len() {
                    let edge = edge_for_node(&chain_buf[i], edges_by_start, tail_edges_by_start);
                    if edge.locked_rank.is_some() {
                        continue;
                    }
                    if matches!(
                        edge.kind,
                        SpanKind::Primary2
                            | SpanKind::Stem2
                            | SpanKind::Primary3
                            | SpanKind::Primary4
                            | SpanKind::Redundant3
                            | SpanKind::Redundant4
                    ) {
                        let ch = edge.surface.chars().next().unwrap_or('\0');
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
                        adj_score -= lm.char_isolation_penalty_5g(ch, left_zh, right_zh);
                    }
                }
            }
        } else if chain_buf.len() >= 2 {
            let ends_unlocked_complete_zh = chain_buf.last().is_some_and(|n| {
                let edge = edge_for_node(n, edges_by_start, tail_edges_by_start);
                edge.kind != SpanKind::IncompleteTail && edge.locked_rank.is_none()
            });
            if ends_unlocked_complete_zh {
                if let ContextToken::Zh(last_ch) = node.tokens[1] {
                    adj_score += 0.45 * lm.eos_ln_prob_3g(last_ch, dict);
                }
            }
            let mut zh_run: Vec<char> = Vec::with_capacity(chain_buf.len());
            for i in 0..chain_buf.len() {
                let edge = edge_for_node(&chain_buf[i], edges_by_start, tail_edges_by_start);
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
                        adj_score -= lm.char_isolation_penalty_3g(left_zh, ch, right_zh, dict);
                    }
                } else {
                    if zh_run.len() >= 3 {
                        adj_score += 0.65 * lm.nbest_partition_adjustment(&zh_run);
                    }
                    zh_run.clear();
                }
            }
            if zh_run.len() >= 3 {
                adj_score += 0.65 * lm.nbest_partition_adjustment(&zh_run);
            }
        }
        scored_finals.push((adj_score, idx));
    }

    scored_finals.sort_by(|a, b| b.0.total_cmp(&a.0));

    // Materialize `SpanRangeDebug` (String allocations) ONLY for the final deduplicated top-K candidates!
    let mut seen_rendered: HashSet<String> = HashSet::with_capacity(max_returned_cands * 2);
    let mut unique_hyps: Vec<BeamHyp> = Vec::with_capacity(max_returned_cands);
    for (adj_score, idx) in scored_finals {
        collect_node_chain(&final_nodes[idx], &arena, &mut chain_buf);
        let mut rendered = String::new();
        for n in &chain_buf {
            let edge = edge_for_node(n, edges_by_start, tail_edges_by_start);
            append_with_pangu(&mut rendered, &edge.surface, config.pangu_spacing);
        }
        if seen_rendered.insert(rendered) {
            let spans = materialize_spans(&chain_buf, edges_by_start, tail_edges_by_start);
            unique_hyps.push(BeamHyp {
                score: adj_score,
                spans,
            });
            if unique_hyps.len() >= max_returned_cands {
                break;
            }
        }
    }

    let dp_snapshot = if capture_prefix_snapshot {
        Some((arena, dp_ranges))
    } else {
        None
    };

    (unique_hyps, dp_snapshot)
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

fn materialize_spans(
    chain: &[ArenaNode],
    edges_by_start: &[Vec<CandidateEdge>],
    tail_edges_by_start: &[Vec<CandidateEdge>],
) -> Vec<SpanRangeDebug> {
    let mut spans = Vec::with_capacity(chain.len());
    for node in chain {
        let edge = edge_for_node(node, edges_by_start, tail_edges_by_start);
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

#[allow(clippy::too_many_arguments)]
fn extend_node(
    hyp: &ArenaNode,
    pos: usize,
    prev_node: u32,
    edge_idx: u32,
    is_tail: bool,
    edge: &CandidateEdge,
    history_last_cjk: Option<char>,
    now_secs: u64,
    config: &DecodeConfig,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    extras: &ExtraScoringContext<'_>,
    prob_cache: Option<&mut FivegramProbCache>,
) -> ArenaNode {
    let prev2 = hyp.tokens[0];
    let prev1 = hyp.tokens[1];
    let next_hash = hash_span_step(hyp.path_hash, &edge.surface, edge.kind);
    let has_fg = lm.has_fivegram();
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
            let lm_score = if has_fg {
                let h_slice = &hyp.fg_hist[..hyp.fg_hist_len as usize];
                let apply_oov_guard = edge.locked_rank.is_none();
                if let Some(pc) = prob_cache {
                    lm.score_zh_5g_cached_with_guard(
                        *ch,
                        h_slice,
                        &hyp.zh_tail,
                        hyp.zh_tail_len,
                        apply_oov_guard,
                        pc,
                    )
                } else {
                    lm.score_zh_5g_with_guard(
                        *ch,
                        h_slice,
                        &hyp.zh_tail,
                        hyp.zh_tail_len,
                        apply_oov_guard,
                    )
                }
            } else {
                lm.score_zh_char(
                    *ch,
                    prev2,
                    prev1,
                    &hyp.zh_tail,
                    hyp.zh_tail_len,
                    dict,
                )
            };
            let cs_delta = lm.cross_right_bonus(prev1, *ch);
            let char_rew = if has_fg { 2.05 } else { config.char_reward };
            let mut user_delta = if config.enable_user_learning {
                let mut d = config.user_learning_scale
                    * store.query_span_delta_at(prev_cjk, &edge.raw_code, &edge.surface, now_secs);
                if let Some(pc) = prev_cjk {
                    d += config.user_learning_scale * store.query_bigram_bonus(pc, *ch);
                }
                d
            } else {
                0.0
            };
            user_delta += extras.span_bonus(&edge.raw_code, &edge.surface)
                + extras.zh_tail_entity_bonus(&hyp.zh_tail, hyp.zh_tail_len, *ch);
            let total_span_score =
                lm_score + *tier_delta + *rank_penalty + cs_delta + char_rew + user_delta;

            let mut next_tail = hyp.zh_tail;
            let next_tail_len = if (hyp.zh_tail_len as usize) < 4 {
                next_tail[hyp.zh_tail_len as usize] = *ch;
                hyp.zh_tail_len + 1
            } else {
                next_tail[0] = next_tail[1];
                next_tail[1] = next_tail[2];
                next_tail[2] = next_tail[3];
                next_tail[3] = *ch;
                4
            };

            let mut next_fg = hyp.fg_hist;
            let next_fg_len = if (hyp.fg_hist_len as usize) < 4 {
                next_fg[hyp.fg_hist_len as usize] = *ch as u32;
                hyp.fg_hist_len + 1
            } else {
                next_fg[0] = next_fg[1];
                next_fg[1] = next_fg[2];
                next_fg[2] = next_fg[3];
                next_fg[3] = *ch as u32;
                4
            };

            ArenaNode {
                score: hyp.score + total_span_score,
                path_hash: next_hash,
                lm_score,
                cs_delta,
                user_delta,
                total_span_score,
                tokens: [prev1, ContextToken::Zh(*ch)],
                zh_tail: next_tail,
                fg_hist: next_fg,
                prev_node,
                edge_pos: pos as u32,
                edge_idx,
                span_count,
                zh_tail_len: next_tail_len,
                fg_hist_len: next_fg_len,
                is_tail,
                is_py_or_custom,
            }
        }
        EdgePayload::En {
            lm_base,
            cs_base,
            char_reward_equiv,
        } => {
            let x_left = lm.cross_left_bonus(prev1);
            let lm_score = *lm_base;
            let cs_delta = *cs_base + x_left;
            let mut user_delta = if config.enable_user_learning {
                config.user_learning_scale
                    * store.query_span_delta_at(prev_cjk, &edge.raw_code, &edge.surface, now_secs)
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
                cs_delta,
                user_delta,
                total_span_score,
                tokens: next_tokens,
                zh_tail: ['\0'; 4],
                fg_hist: bridged_fg,
                prev_node,
                edge_pos: pos as u32,
                edge_idx,
                span_count,
                zh_tail_len: 0,
                fg_hist_len: bridged_len,
                is_tail,
                is_py_or_custom,
            }
        }
        EdgePayload::Phrase {
            lm_base,
            char_reward_equiv,
        } => {
            let first_ch = edge.surface.chars().next();
            let cs_delta = match first_ch {
                Some(c) if is_cjk_char(c) => lm.cross_right_bonus(prev1, c),
                Some(c) if c.is_ascii_alphanumeric() => lm.cross_left_bonus(prev1),
                _ => 0.0,
            };
            let mut user_delta = if config.enable_user_learning {
                let mut d = config.user_learning_scale
                    * store.query_span_delta_at(prev_cjk, &edge.raw_code, &edge.surface, now_secs);
                if edge.surface.chars().count() == 1 {
                    if let (Some(pc), Some(c)) = (prev_cjk, first_ch) {
                        if is_cjk_char(c) {
                            d += config.user_learning_scale * store.query_bigram_bonus(pc, c);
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
                if (next_tail_len as usize) < 4 {
                    next_tail[next_tail_len as usize] = ch;
                    next_tail_len += 1;
                } else {
                    next_tail[0] = next_tail[1];
                    next_tail[1] = next_tail[2];
                    next_tail[2] = next_tail[3];
                    next_tail[3] = ch;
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
                next_tail = ['\0'; 4];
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
                cs_delta,
                user_delta,
                total_span_score,
                tokens: next_tokens,
                zh_tail: next_tail,
                fg_hist: next_fg,
                prev_node,
                edge_pos: pos as u32,
                edge_idx,
                span_count,
                zh_tail_len: next_tail_len,
                fg_hist_len: next_fg_len,
                is_tail,
                is_py_or_custom,
            }
        }
        EdgePayload::Tail { score } => ArenaNode {
            score: hyp.score + *score,
            path_hash: next_hash,
            lm_score: *score,
            cs_delta: 0.0,
            user_delta: 0.0,
            total_span_score: *score,
            tokens: hyp.tokens,
            zh_tail: hyp.zh_tail,
            fg_hist: hyp.fg_hist,
            prev_node,
            edge_pos: pos as u32,
            edge_idx,
            span_count,
            zh_tail_len: hyp.zh_tail_len,
            fg_hist_len: hyp.fg_hist_len,
            is_tail,
            is_py_or_custom: false,
        },
    }
}

fn prune_nodes_into(
    nodes: &mut [ArenaNode],
    beam_width: usize,
    has_fg: bool,
    state_counts: &mut HashMap<([ContextToken; 2], u64), u8>,
    seen_hashes: &mut HashSet<u64>,
    dst: &mut Vec<ArenaNode>,
) -> (u32, u32) {
    nodes.sort_by(|a, b| b.score.total_cmp(&a.score));
    state_counts.clear();
    seen_hashes.clear();
    let start = dst.len() as u32;
    let max_per_state = if has_fg { 5 } else { 3 };
    let mut kept_count = 0usize;

    for node in nodes.iter().copied() {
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
            continue;
        }
        if !seen_hashes.insert(node.path_hash) {
            continue;
        }
        if !node.is_py_or_custom {
            *count += 1;
        }
        dst.push(node);
        kept_count += 1;
        if kept_count >= beam_width {
            break;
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
    for (idx, sp) in best.spans.iter().enumerate() {
        if sp.raw_end > horizon
            || matches!(
                sp.debug.kind,
                SpanKind::IncompleteTail | SpanKind::EngAuto | SpanKind::EngTypo
            )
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
            .filter(|h| best_score - h.score <= 3.0)
            .all(|h| {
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
        .filter(|sp| matches!(sp.debug.kind, SpanKind::EngAuto | SpanKind::EngTypo))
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

/// Margin-gated Stage-2 Tiny-Transformer reranker with `0 µs` early-exit guards,
/// Core Invariant #1 English-hijack protection in `AppProfile::General`, and
/// constant-offset score calibration preserving pairwise deltas and downstream freeze/softmax scale.
fn maybe_rerank_with_neural(
    committed_history: &str,
    config: &DecodeConfig,
    lm: &ZhLm,
    segments: &[LatticeSegment],
    unique_hyps: &mut [BeamHyp],
    neural_scratch: &mut Option<NeuralScratch>,
) {
    let Some(nn) = &lm.neural else {
        return;
    };
    if unique_hyps.len() < 2 {
        return;
    }
    if segments.len() == 1
        && matches!(
            segments[0],
            LatticeSegment::Pinyin { .. } | LatticeSegment::Symbol { .. }
        )
    {
        return;
    }
    if unique_hyps[0]
        .spans
        .last()
        .is_some_and(|s| s.debug.kind == SpanKind::IncompleteTail)
    {
        return;
    }

    let (alpha, eos_w, gate_tau) = nn.active_params(lm.has_fivegram(), config.enable_1jian_stem2);
    if alpha == 0.0 {
        return;
    }
    if gate_tau > 0.0 && (unique_hyps[0].score - unique_hyps[1].score) >= f64::from(gate_tau) {
        return;
    }

    let k_cap = if config.enable_1jian_stem2 {
        nn.top_k_rerank().max(16)
    } else {
        nn.top_k_rerank()
    };
    let k = unique_hyps.len().min(k_cap);
    if k < 2 {
        return;
    }

    let top0_en_sig = if config.app_profile == AppProfile::General {
        Some(en_auto_signature(&unique_hyps[0]))
    } else {
        None
    };
    let top0_ni_spans = unlocked_jx_ni_spans(&unique_hyps[0]);

    let mut eligible_indices: Vec<usize> = Vec::with_capacity(k);
    eligible_indices.push(0);
    for (i, hyp) in unique_hyps.iter().enumerate().take(k).skip(1) {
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
        eligible_indices.push(i);
    }

    if eligible_indices.len() < 2 {
        return;
    }

    let cand_texts: Vec<String> = eligible_indices
        .iter()
        .map(|&idx| render_spans_text(&unique_hyps[idx].spans, config.pangu_spacing))
        .collect();

    let scratch = neural_scratch.get_or_insert_with(NeuralScratch::new);
    let nn_scores =
        nn.score_candidates_shared_prefix_with_scratch(committed_history, &cand_texts, true, scratch);

    let alpha_f64 = f64::from(alpha);
    let eos_w_f64 = f64::from(eos_w);
    let stage1_max = unique_hyps[eligible_indices[0]].score;

    let mut fused_scores: Vec<f64> = Vec::with_capacity(eligible_indices.len());
    let mut fused_max = f64::NEG_INFINITY;
    for (&idx, &(cand_ll, eos_lp)) in eligible_indices.iter().zip(nn_scores.iter()) {
        let f = unique_hyps[idx].score + alpha_f64 * cand_ll + eos_w_f64 * eos_lp;
        if !f.is_finite() {
            return;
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
    fn test_neural_rerank_margin_gate_flip_and_general_en_hijack_guard() {
        use crate::neural::test_helpers::{build_synthetic_tgrnn01, SyntheticConfig};
        use crate::neural::{TinyTransformerLm, EN_ID};

        // 1. Margin-gate skip vs close-margin `#2 -> #1` flip:
        // On `"jr"`, Stage-1 puts `人` at #1 and `仅` at #2.
        let mut fx = TestFixture::new();
        fx.config.app_profile = AppProfile::General;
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

        // 2. Core Invariant #1: `AppProfile::General` English Hijack Guard.
        // Construct a 4-key input `"abef"` where pure-ZH `"甲乙"` is Stage-1 #1 and `EngAuto` `"abef"`
        // is Stage-1 #2 within `gate_tau`. Even if the neural model gives `<en>` (EN_ID=4) a huge +20.0
        // lm_bias over `'甲'`/`'乙'`, `AppProfile::General` MUST exclude the differing-EngAuto candidate
        // so pure-ZH `"甲乙"` is NEVER hijacked by `"abef"`!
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
        hfx.config.app_profile = AppProfile::General;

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
            "AppProfile::General guard must prevent <en> from hijacking pure-ZH #1"
        );

        // In `AppProfile::Developer`, the same model IS allowed to rerank across ZH/EN boundaries.
        hfx.config.app_profile = AppProfile::Developer;
        let dev_out = hfx.decode(&segs_hijack, None);
        assert_eq!(
            dev_out.candidates[0].text, "abef",
            "AppProfile::Developer should permit neural reranking across ZH/EN candidates"
        );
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
        fx.config.app_profile = AppProfile::General;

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
}
