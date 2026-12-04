use std::collections::HashMap;
use tiger_store::{CompanionAssets, UserStore};
use tiger_types::{
    AppProfile, CandidateView, DecodeConfig, PreeditSegment, SpanDebug, SpanKind,
};

use crate::dict::TigerDict;
use crate::fivegram::BOS_CP;
use crate::lexicon::{resolve_cap_surface, EnglishLexicon};
use crate::lm::{is_cjk_char, seed_context_from_history, ContextToken, ZhLm};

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

#[derive(Debug, Clone)]
struct BeamNode {
    score: f64,
    tokens: [ContextToken; 2],
    zh_tail: [char; 4],
    zh_tail_len: u8,
    fg_hist: [u32; 4],
    fg_hist_len: u8,
    prev_pos: usize,
    prev_idx: usize,
    last_span: Option<SpanRangeDebug>,
    path_hash: u64,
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

#[derive(Debug, Clone)]
struct PrefixBeamState {
    raw_keys: String,
    locks: Vec<Option<usize>>,
    config_fp: u64,
    history_tail: String,
    frozen: Vec<FrozenConstraint>,
    extras_fp: u64,
    dp_prefix: Vec<Vec<BeamNode>>,
}

/// Incremental prefix & exact-match decode cache for `Session`.
#[derive(Debug, Clone, Default)]
pub struct IncrementalDecodeCache {
    last_full_key: Option<FullCacheKey>,
    last_output: Option<DecodeOutput>,
    prefix_state: Option<PrefixBeamState>,
}

impl IncrementalDecodeCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.last_full_key = None;
        self.last_output = None;
        self.prefix_state = None;
    }

    #[allow(dead_code)]
    pub fn has_cached_prefix(&self) -> bool {
        self.prefix_state.is_some()
    }

    #[allow(dead_code)]
    pub fn last_cached_key_len(&self) -> usize {
        self.prefix_state
            .as_ref()
            .map(|p| p.raw_keys.len())
            .unwrap_or(0)
    }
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
    let start = chars.len().saturating_sub(8);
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
    let max_tiger_per_slot = 20usize;

    // Build outgoing edge list indexed by global start position `0..total_keys`.
    let mut edges_by_start: Vec<Vec<CandidateEdge>> = vec![Vec::new(); total_keys];
    let mut tail_edges_by_start: Vec<Vec<CandidateEdge>> = vec![Vec::new(); total_keys];
    let mut cursor = 0usize;

    for seg in segments {
        match seg {
            LatticeSegment::Verbatim { raw, .. } => {
                let len = raw.chars().count();
                if len == 0 {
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

                        let lm_base = if lex_full.is_some() || lex_sub.is_some() {
                            2.2
                        } else if tail_ext == 0 {
                            if !has_prior_lower {
                                if cap_len >= 2 || is_at_seg_end {
                                    1.8
                                } else {
                                    -3.5
                                }
                            } else if is_at_seg_end {
                                1.2
                            } else {
                                -4.0
                            }
                        } else {
                            let is_prefix = lexicon.has_prefix(&lower_full)
                                || (sub_lower.len() >= 2 && lexicon.has_prefix(&sub_lower));
                            if is_at_seg_end && is_prefix {
                                1.6
                            } else if is_at_seg_end
                                && has_prior_lower
                                && matched_lex_at.is_none()
                                && tail_ext <= 4
                            {
                                // Custom unknown CamelCase identifier at buffer end (e.g. `MyFoo`).
                                -1.5
                            } else {
                                let overshoot = matched_lex_at
                                    .map(|m| cap_len.saturating_sub(m))
                                    .unwrap_or(tail_ext);
                                -2.8 * (overshoot.max(1) as f64)
                            }
                        };

                        let char_equiv = (cap_len as f64 / 2.6) * config.char_reward;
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
                            false,
                            max_tiger_per_slot,
                            lm.has_fivegram(),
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
                populate_dual_edges(
                    keys,
                    locks,
                    cursor,
                    total_keys,
                    allow_single1,
                    max_tiger_per_slot,
                    lm.has_fivegram(),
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

    // Validate which `prev_frozen` constraints still hold on `0..horizon` (and respect no lock conflict).
    let active_frozen: Vec<FrozenConstraint> = prev_frozen
        .iter()
        .take_while(|fc| fc.raw_end <= total_keys)
        .cloned()
        .collect();

    // Check if we can reuse cached beam DP prefix states for an incremental single-Dual append.
    let single_dual_info = match segments {
        [LatticeSegment::Dual { keys, locks }] if keys.len() >= 2 => Some((keys.as_str(), locks.as_slice())),
        _ => None,
    };
    let reused_prefix: Option<&[Vec<BeamNode>]> = match (cache.as_deref(), single_dual_info, extras_fp_opt) {
        (Some(c), Some((keys, locks)), Some(extras_fp)) => c.prefix_state.as_ref().and_then(|ps| {
            let prev_len = ps.raw_keys.len();
            if prev_len >= 2
                && keys.len() > prev_len
                && keys.starts_with(&ps.raw_keys)
                && locks.len() > prev_len
                && locks[..=prev_len] == ps.locks[..=prev_len]
                && ps.config_fp == config_fp
                && ps.history_tail == history_tail
                && ps.extras_fp == extras_fp
                && ps.frozen == active_frozen
            {
                Some(ps.dp_prefix.as_slice())
            } else {
                None
            }
        }),
        _ => None,
    };

    let (mut result_hyps, mut dp_snapshot) = run_beam_dp(
        total_keys,
        committed_history,
        &active_frozen,
        config,
        dict,
        lm,
        store,
        extras,
        &edges_by_start,
        &tail_edges_by_start,
        reused_prefix,
        single_dual_info.is_some() && cache.is_some() && extras_fp_opt.is_some(),
    );

    // Safety fallback: if a stale frozen constraint became unreachable due to mid-sentence edits, retry unconstrained.
    let used_frozen = if result_hyps.is_empty() && !active_frozen.is_empty() {
        let (hyps2, snap2) = run_beam_dp(
            total_keys,
            committed_history,
            &[],
            config,
            dict,
            lm,
            store,
            extras,
            &edges_by_start,
            &tail_edges_by_start,
            None,
            single_dual_info.is_some() && cache.is_some() && extras_fp_opt.is_some(),
        );
        result_hyps = hyps2;
        dp_snapshot = snap2;
        Vec::new()
    } else {
        active_frozen
    };

    let max_returned_cands =
        if segments.len() == 1 && matches!(segments[0], LatticeSegment::Pinyin { .. }) {
            9
        } else {
            8
        };

    // Deduplicate identical final surface strings while preserving highest-scoring path.
    let mut unique_hyps: Vec<BeamHyp> = Vec::new();
    for hyp in result_hyps {
        let rendered = render_spans_text(&hyp.spans, config.pangu_spacing);
        if !unique_hyps
            .iter()
            .any(|h| render_spans_text(&h.spans, config.pangu_spacing) == rendered)
        {
            unique_hyps.push(hyp);
            if unique_hyps.len() >= max_returned_cands {
                break;
            }
        }
    }

    // Update Chime-style Freeze Horizon:
    // Any prefix span on `unique_hyps[0]` ending at `<= total_keys.saturating_sub(config.freeze_horizon_keys)`
    // that is either already in `used_frozen`, deterministic (`EngVerbatim`/`EngCap`/locked), or agreed upon
    // by all beam candidates within 2.0 nats of `#1` becomes frozen — guarded by `freeze_min_score_gap`
    // so ambiguous prefixes are never locked prematurely.
    let horizon = total_keys.saturating_sub(config.freeze_horizon_keys);
    let mut updated_frozen: Vec<FrozenConstraint> = Vec::new();
    let score_gap_ok = if config.freeze_min_score_gap > 0.0 && unique_hyps.len() >= 2 {
        (unique_hyps[0].score - unique_hyps[1].score) >= config.freeze_min_score_gap
    } else {
        true
    };

    if let Some(best) = unique_hyps.first() {
        let best_score = best.score;
        for sp in &best.spans {
            if sp.raw_end > horizon || sp.debug.kind == SpanKind::IncompleteTail {
                break;
            }
            let already = used_frozen.iter().any(|fc| {
                fc.raw_start == sp.raw_start
                    && fc.raw_end == sp.raw_end
                    && fc.surface == sp.debug.surface
            });
            let deterministic = matches!(
                sp.debug.kind,
                SpanKind::EngVerbatim | SpanKind::EngCap | SpanKind::CustomPhrase
            ) || sp.debug.locked_rank.is_some();
            let agreed = unique_hyps
                .iter()
                .filter(|h| best_score - h.score <= 2.0)
                .all(|h| {
                    h.spans.iter().any(|other| {
                        other.raw_start == sp.raw_start
                            && other.raw_end == sp.raw_end
                            && other.debug.surface == sp.debug.surface
                    })
                });

            if already || (score_gap_ok && (deterministic || agreed)) {
                updated_frozen.push(FrozenConstraint {
                    raw_start: sp.raw_start,
                    raw_end: sp.raw_end,
                    surface: sp.debug.surface.clone(),
                    kind: sp.debug.kind,
                });
            } else {
                break;
            }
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

    let candidates: Vec<CandidateView> = unique_hyps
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
            }
        })
        .collect();

    let candidates = crate::filter::apply_post_filters(candidates, config);

    let output = DecodeOutput {
        candidates,
        preedit_segments,
        updated_frozen,
        active_key_count: total_keys,
        trailing_cap_active,
    };

    if let Some(c) = cache {
        if let (Some(full_key), Some(extras_fp)) = (full_key_opt, extras_fp_opt) {
            c.last_full_key = Some(full_key);
            c.last_output = Some(output.clone());
            if let (Some((keys, locks)), Some(dp_prefix)) = (single_dual_info, dp_snapshot) {
                c.prefix_state = Some(PrefixBeamState {
                    raw_keys: keys.to_string(),
                    locks: locks.to_vec(),
                    config_fp,
                    history_tail,
                    frozen: used_frozen,
                    extras_fp,
                    dp_prefix,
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
    allow_single1: bool,
    max_tiger_per_slot: usize,
    has_fivegram: bool,
    config: &DecodeConfig,
    dict: &TigerDict,
    lexicon: &EnglishLexicon,
    store: &UserStore,
    extras: &ExtraScoringContext<'_>,
    edges_by_start: &mut [Vec<CandidateEdge>],
    tail_edges_by_start: &mut [Vec<CandidateEdge>],
) {
    let n = keys.len();

    // First collect all candidate edges grouped by `local_end` so lock clamping works cleanly if needed.
    let mut by_end: Vec<Vec<(usize, Vec<CandidateEdge>)>> = vec![Vec::new(); n + 1];

    for start in 0..n {
        let max_end = (start + 24).min(n);
        for end in (start + 1)..=max_end {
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
                        config.user_learning_scale * store.query_span_delta(None, slice, &surface)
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
            // Keep up to 20 candidates per 2-letter bucket and 12 per 3-letter bucket so derived
            // 2/3-code prefixes (like `虎` at rank #6 on `zh`) compete freely via LM & Word Cohesion!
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
                    let tier_delta = if has_fivegram {
                        match entry.kind {
                            SpanKind::Redundant3 => -0.35 * config.redundant3_penalty,
                            SpanKind::Redundant4 => -0.35 * config.redundant4_penalty,
                            SpanKind::Primary4 => config.rare4_protection_bonus + 0.55,
                            SpanKind::Primary3 => {
                                if entry.is_explicit_short {
                                    0.45
                                } else {
                                    -0.75
                                }
                            }
                            SpanKind::Primary2 => {
                                if entry.is_explicit_short {
                                    if dict_rank == 1 {
                                        0.35
                                    } else {
                                        0.20
                                    }
                                } else {
                                    -0.80
                                }
                            }
                            SpanKind::Stem2 => 0.25,
                            _ => 0.0,
                        }
                    } else {
                        match entry.kind {
                            SpanKind::Redundant3 => -0.25 * config.redundant3_penalty,
                            SpanKind::Redundant4 => -0.25 * config.redundant4_penalty,
                            SpanKind::Primary4 => config.rare4_protection_bonus + 0.55,
                            SpanKind::Primary3 => 0.45,
                            SpanKind::Primary2 => {
                                if entry.is_explicit_short && dict_rank == 1 {
                                    0.35
                                } else {
                                    0.0
                                }
                            }
                            _ => 0.0,
                        }
                    };
                    let rank_scale = if has_fivegram {
                        0.05
                    } else if slen == 2 {
                        0.12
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
                            * store.query_span_delta(None, slice, &surface);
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

            // 2. Modeless lowercase `EngAuto` (when 5-gram is active, require `slen >= 3` so 2-code Tiger chars like `呢=cv` and `里=dl` are never hijacked by `CV`/`DL`; user types `CV` or `'cv'` for 2-letter acronyms!).
            let min_en_auto_len = if has_fivegram { 3 } else { 2 };
            if slen >= min_en_auto_len {
                if let Some(en_entry) = lexicon.exact(slice) {
                    let (lm_base, cs_base, char_equiv) = compute_en_auto_terms(
                        en_entry.log_prob,
                        slen,
                        en_entry.is_tech,
                        has_fivegram,
                        config,
                    );
                    let cf_habit = if config.enable_user_learning {
                        config.user_learning_scale
                            * store.query_span_delta(None, slice, &en_entry.surface)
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
                } else if slen >= 5 && config.english_typo_correct {
                    // 3. Edit-distance-1 `EngTypo` recovery (`reivew -> review`).
                    let extra_typo_pen = if has_fivegram { 3.2 } else { 0.0 };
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
                                * store.query_span_delta(None, slice, &en_entry.surface)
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
        let non_tech_guard = if is_tech { 0.0 } else { -2.8 };
        let short3_guard = if slen == 3 { -1.55 } else { 0.0 };
        let lm_base =
            -2.05 * (slen as f64) + 0.40 * (raw_log_prob + 5.2) + non_tech_guard + short3_guard;
        return (lm_base, cs_base, char_equiv);
    }

    let extra_len_cost = if slen > 6 {
        0.85 * ((slen - 6) as f64)
    } else {
        0.0
    };
    let lm_base = -6.8 + 0.38 * (raw_log_prob + 5.0) - extra_len_cost;
    let char_equiv = (slen as f64 / 2.6) * config.char_reward;
    (lm_base, cs_base, char_equiv)
}

#[allow(clippy::too_many_arguments)]
fn run_beam_dp(
    total_keys: usize,
    committed_history: &str,
    frozen: &[FrozenConstraint],
    config: &DecodeConfig,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    extras: &ExtraScoringContext<'_>,
    edges_by_start: &[Vec<CandidateEdge>],
    tail_edges_by_start: &[Vec<CandidateEdge>],
    reused_prefix: Option<&[Vec<BeamNode>]>,
    capture_prefix_snapshot: bool,
) -> (Vec<BeamHyp>, Option<Vec<Vec<BeamNode>>>) {
    let has_fg = lm.has_fivegram();
    let beam_width = if has_fg {
        config.beam_width.max(64)
    } else {
        config.beam_width.max(12)
    };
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

    let mut dp: Vec<Vec<BeamNode>> = vec![Vec::new(); total_keys + 1];
    let reused_len = if let Some(prefix_dp) = reused_prefix {
        let plen = prefix_dp.len().saturating_sub(1);
        if plen > 0 && plen < total_keys {
            for i in 0..=plen {
                dp[i] = prefix_dp[i].clone();
            }
            plen
        } else {
            0
        }
    } else {
        0
    };

    if reused_len == 0 {
        dp[0].push(BeamNode {
            score: 0.0,
            tokens: seed_tokens,
            zh_tail: seed_tail,
            zh_tail_len: seed_tail_len,
            fg_hist: init_fg,
            fg_hist_len: init_fg_len,
            prev_pos: 0,
            prev_idx: usize::MAX,
            last_span: None,
            path_hash: 0xcbf29ce484222325,
        });
    }

    let frozen_end = frozen.last().map(|fc| fc.raw_end).unwrap_or(0);

    // For reused prefix positions `0..reused_len`, `dp[pos]` is already pruned and all edges with
    // `raw_end <= reused_len` are already expanded. Only expand newly reachable edges crossing `reused_len`.
    for pos in 0..reused_len {
        if dp[pos].is_empty() {
            continue;
        }
        let cur_len = dp[pos].len();
        for edge in &edges_by_start[pos] {
            if edge.raw_end <= reused_len {
                continue;
            }
            if pos < frozen_end && !matches_frozen(edge, frozen, frozen_end) {
                continue;
            }
            for hyp_idx in 0..cur_len {
                let next_node = extend_node(
                    &dp[pos][hyp_idx],
                    pos,
                    hyp_idx,
                    edge,
                    history_last_cjk,
                    config,
                    dict,
                    lm,
                    store,
                    extras,
                );
                dp[edge.raw_end].push(next_node);
            }
        }
    }

    for pos in reused_len..total_keys {
        if dp[pos].is_empty() {
            continue;
        }
        if pos > 0 {
            let pruned = prune_nodes(std::mem::take(&mut dp[pos]), beam_width, has_fg);
            dp[pos] = pruned;
        }
        let cur_len = dp[pos].len();

        for edge in &edges_by_start[pos] {
            if pos < frozen_end && !matches_frozen(edge, frozen, frozen_end) {
                continue;
            }

            for hyp_idx in 0..cur_len {
                let next_node = extend_node(
                    &dp[pos][hyp_idx],
                    pos,
                    hyp_idx,
                    edge,
                    history_last_cjk,
                    config,
                    dict,
                    lm,
                    store,
                    extras,
                );
                dp[edge.raw_end].push(next_node);
            }
        }
    }

    let dp_snapshot = if capture_prefix_snapshot {
        Some(dp.clone())
    } else {
        None
    };

    for pos in 0..total_keys {
        if dp[pos].is_empty() || tail_edges_by_start[pos].is_empty() || pos < frozen_end {
            continue;
        }
        let take_n = dp[pos].len().min(8);
        for tail_edge in &tail_edges_by_start[pos] {
            for hyp_idx in 0..take_n {
                let next_node = extend_node(
                    &dp[pos][hyp_idx],
                    pos,
                    hyp_idx,
                    tail_edge,
                    history_last_cjk,
                    config,
                    dict,
                    lm,
                    store,
                    extras,
                );
                dp[total_keys].push(next_node);
            }
        }
    }

    let final_nodes = prune_nodes(std::mem::take(&mut dp[total_keys]), beam_width.max(24), has_fg);
    let mut hyps: Vec<BeamHyp> = final_nodes
        .iter()
        .map(|node| {
            let spans = reconstruct_spans(node, &dp);
            let mut adj_score = node.score;
            if has_fg {
                let ends_complete_zh = spans
                    .last()
                    .is_some_and(|sp| sp.debug.kind != SpanKind::IncompleteTail)
                    && matches!(node.tokens[1], ContextToken::Zh(_));
                if ends_complete_zh && node.fg_hist_len > 0 {
                    adj_score +=
                        0.65 * lm.eos_ln_prob_5g(&node.fg_hist[..node.fg_hist_len as usize]);
                }
                if spans.len() >= 2 {
                    for i in 0..spans.len() {
                        let sp = &spans[i];
                        if sp.debug.locked_rank.is_some() {
                            continue;
                        }
                        if matches!(
                            sp.debug.kind,
                            SpanKind::Primary2
                                | SpanKind::Stem2
                                | SpanKind::Primary3
                                | SpanKind::Primary4
                                | SpanKind::Redundant3
                                | SpanKind::Redundant4
                        ) {
                            let ch = sp.debug.surface.chars().next().unwrap_or('\0');
                            let left_zh = if i > 0 {
                                spans[i - 1]
                                    .debug
                                    .surface
                                    .chars()
                                    .last()
                                    .filter(|&c| is_cjk_char(c))
                            } else {
                                None
                            };
                            let right_zh = spans.get(i + 1).and_then(|rsp| {
                                rsp.debug
                                    .surface
                                    .chars()
                                    .next()
                                    .filter(|&c| is_cjk_char(c))
                            });
                            adj_score -= lm.char_isolation_penalty_5g(ch, left_zh, right_zh);
                        }
                    }
                }
            }
            BeamHyp {
                score: adj_score,
                spans,
            }
        })
        .collect();

    if has_fg {
        hyps.sort_by(|a, b| b.score.total_cmp(&a.score));
    }
    (hyps, dp_snapshot)
}

fn reconstruct_spans(end_node: &BeamNode, dp: &[Vec<BeamNode>]) -> Vec<SpanRangeDebug> {
    let mut rev_spans: Vec<SpanRangeDebug> = Vec::new();
    let mut cur = end_node;
    while let Some(sp) = &cur.last_span {
        rev_spans.push(sp.clone());
        if cur.prev_idx == usize::MAX {
            break;
        }
        cur = &dp[cur.prev_pos][cur.prev_idx];
    }
    rev_spans.reverse();
    rev_spans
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
    hyp: &BeamNode,
    pos: usize,
    hyp_idx: usize,
    edge: &CandidateEdge,
    history_last_cjk: Option<char>,
    config: &DecodeConfig,
    dict: &TigerDict,
    lm: &ZhLm,
    store: &UserStore,
    extras: &ExtraScoringContext<'_>,
) -> BeamNode {
    let prev2 = hyp.tokens[0];
    let prev1 = hyp.tokens[1];
    let next_hash = hash_span_step(hyp.path_hash, &edge.surface, edge.kind);
    let has_fg = lm.has_fivegram();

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
                lm.score_zh_5g(
                    *ch,
                    &hyp.fg_hist[..hyp.fg_hist_len as usize],
                    &hyp.zh_tail,
                    hyp.zh_tail_len,
                )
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
                    * store.query_span_delta(prev_cjk, &edge.raw_code, &edge.surface);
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

            BeamNode {
                score: hyp.score + total_span_score,
                tokens: [prev1, ContextToken::Zh(*ch)],
                zh_tail: next_tail,
                zh_tail_len: next_tail_len,
                fg_hist: next_fg,
                fg_hist_len: next_fg_len,
                prev_pos: pos,
                prev_idx: hyp_idx,
                last_span: Some(SpanRangeDebug {
                    raw_start: edge.raw_start,
                    raw_end: edge.raw_end,
                    debug: SpanDebug {
                        raw_code: edge.raw_code.clone(),
                        surface: edge.surface.clone(),
                        kind: edge.kind,
                        dict_rank: edge.dict_rank,
                        locked_rank: edge.locked_rank,
                        is_frozen: false,
                        lm_score,
                        tier_delta: *tier_delta,
                        rank_penalty: *rank_penalty,
                        cs_delta,
                        user_delta,
                        annotation: edge.annotation.clone(),
                        total_span_score,
                    },
                }),
                path_hash: next_hash,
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
                    * store.query_span_delta(prev_cjk, &edge.raw_code, &edge.surface)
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
            let mut bridged_fg = [0u32; 4];
            let mut bridged_len = 0u8;
            let cur_fg = &hyp.fg_hist[..hyp.fg_hist_len as usize];
            let non_bos: Vec<u32> = cur_fg.iter().copied().filter(|&x| x != BOS_CP).collect();
            let take = non_bos.len().min(2);
            for (i, &cp) in non_bos[non_bos.len() - take..].iter().enumerate() {
                bridged_fg[i] = cp;
                bridged_len += 1;
            }

            BeamNode {
                score: hyp.score + total_span_score,
                tokens: next_tokens,
                zh_tail: ['\0'; 4],
                zh_tail_len: 0,
                fg_hist: bridged_fg,
                fg_hist_len: bridged_len,
                prev_pos: pos,
                prev_idx: hyp_idx,
                last_span: Some(SpanRangeDebug {
                    raw_start: edge.raw_start,
                    raw_end: edge.raw_end,
                    debug: SpanDebug {
                        raw_code: edge.raw_code.clone(),
                        surface: edge.surface.clone(),
                        kind: edge.kind,
                        dict_rank: edge.dict_rank,
                        locked_rank: edge.locked_rank,
                        is_frozen: false,
                        lm_score,
                        tier_delta: 0.0,
                        rank_penalty: 0.0,
                        cs_delta,
                        user_delta,
                        annotation: edge.annotation.clone(),
                        total_span_score,
                    },
                }),
                path_hash: next_hash,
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
                    * store.query_span_delta(prev_cjk, &edge.raw_code, &edge.surface);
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

            let cjk_chars: Vec<char> = edge.surface.chars().filter(|&c| is_cjk_char(c)).collect();
            if !cjk_chars.is_empty() {
                for ch in cjk_chars {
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
            } else if edge.surface.chars().any(|c| c.is_ascii_alphanumeric()) {
                next_tokens = if prev1 == ContextToken::En {
                    [prev2, ContextToken::En]
                } else {
                    [prev1, ContextToken::En]
                };
                next_tail = ['\0'; 4];
                next_tail_len = 0;
                let mut bridged_fg = [0u32; 4];
                let mut bridged_len = 0u8;
                let cur_fg = &hyp.fg_hist[..hyp.fg_hist_len as usize];
                let non_bos: Vec<u32> = cur_fg.iter().copied().filter(|&x| x != BOS_CP).collect();
                let take = non_bos.len().min(2);
                for (i, &cp) in non_bos[non_bos.len() - take..].iter().enumerate() {
                    bridged_fg[i] = cp;
                    bridged_len += 1;
                }
                next_fg = bridged_fg;
                next_fg_len = bridged_len;
            }

            BeamNode {
                score: hyp.score + total_span_score,
                tokens: next_tokens,
                zh_tail: next_tail,
                zh_tail_len: next_tail_len,
                fg_hist: next_fg,
                fg_hist_len: next_fg_len,
                prev_pos: pos,
                prev_idx: hyp_idx,
                last_span: Some(SpanRangeDebug {
                    raw_start: edge.raw_start,
                    raw_end: edge.raw_end,
                    debug: SpanDebug {
                        raw_code: edge.raw_code.clone(),
                        surface: edge.surface.clone(),
                        kind: edge.kind,
                        dict_rank: edge.dict_rank,
                        locked_rank: edge.locked_rank,
                        is_frozen: false,
                        lm_score,
                        tier_delta: 0.0,
                        rank_penalty: 0.0,
                        cs_delta,
                        user_delta,
                        annotation: edge.annotation.clone(),
                        total_span_score,
                    },
                }),
                path_hash: next_hash,
            }
        }
        EdgePayload::Tail { score } => BeamNode {
            score: hyp.score + *score,
            tokens: hyp.tokens,
            zh_tail: hyp.zh_tail,
            zh_tail_len: hyp.zh_tail_len,
            fg_hist: hyp.fg_hist,
            fg_hist_len: hyp.fg_hist_len,
            prev_pos: pos,
            prev_idx: hyp_idx,
            last_span: Some(SpanRangeDebug {
                raw_start: edge.raw_start,
                raw_end: edge.raw_end,
                debug: SpanDebug {
                    raw_code: edge.raw_code.clone(),
                    surface: edge.surface.clone(),
                    kind: SpanKind::IncompleteTail,
                    dict_rank: 1,
                    locked_rank: None,
                    is_frozen: false,
                    lm_score: *score,
                    tier_delta: 0.0,
                    rank_penalty: 0.0,
                    cs_delta: 0.0,
                    user_delta: 0.0,
                    annotation: None,
                    total_span_score: *score,
                },
            }),
            path_hash: next_hash,
        },
    }
}

fn prune_nodes(mut nodes: Vec<BeamNode>, beam_width: usize, has_fg: bool) -> Vec<BeamNode> {
    nodes.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut state_counts: HashMap<([ContextToken; 2], u32), u8> = HashMap::new();
    let mut kept: Vec<BeamNode> = Vec::with_capacity(beam_width.min(nodes.len()));
    let max_per_state = if has_fg { 4 } else { 3 };

    for node in nodes {
        let is_py_or_custom = node.last_span.as_ref().is_some_and(|sp| {
            matches!(
                sp.debug.kind,
                SpanKind::PinyinLookup | SpanKind::CustomPhrase
            )
        });
        let extra = if has_fg && node.fg_hist_len >= 3 {
            node.fg_hist[(node.fg_hist_len - 3) as usize]
        } else {
            0
        };
        let count = state_counts.entry((node.tokens, extra)).or_insert(0);
        if !is_py_or_custom && *count >= max_per_state {
            continue;
        }
        if kept.iter().any(|k| k.path_hash == node.path_hash) {
            continue;
        }
        if !is_py_or_custom {
            *count += 1;
        }
        kept.push(node);
        if kept.len() >= beam_width {
            break;
        }
    }
    kept
}

/// Render candidate surface text applying Pangu spacing at `Zh <-> En/Num` boundaries when enabled.
fn render_spans_text(spans: &[SpanRangeDebug], pangu_spacing: bool) -> String {
    let mut out = String::new();
    for sp in spans {
        append_with_pangu(&mut out, &sp.debug.surface, pangu_spacing);
    }
    out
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
