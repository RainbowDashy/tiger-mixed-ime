#![forbid(unsafe_code)]

//! Personal SQLite (WAL) habit store with logical `commit_tick` EMA decay, non-blocking
//! background SQLite writer, margin-driven jumps, personal multi-char entities, `.tigersync`
//! v1/v2 CRDT sync, smart punctuation state machine, Pinyin reverse-lookup index (with Tiger
//! root breakdown), and quick/custom symbols.

mod companion;
mod punct;
#[cfg(not(target_arch = "wasm32"))]
mod store;
#[cfg(target_arch = "wasm32")]
#[path = "store_wasm.rs"]
mod store;

use std::collections::HashMap;
use std::path::Path;
use serde::{Deserialize, Serialize};
use tiger_types::{
    CustomPhraseEntry, LookupNotebookEntry, UpsertPhraseRequest, UserHabitEntry, UserStoreSummary,
    UserSyncBigram, UserSyncHabit, UserSyncImportReport, UserSyncNegativeFeedback,
    UserSyncPersonalEntity, UserSyncSnapshot,
};

use companion::{expand_macros_now, CompanionInner};
#[cfg(target_arch = "wasm32")]
pub use store::set_now_unix_secs;
pub use store::{compute_decayed_delta, now_unix_secs};
use store::UserStoreInner;

/// Default logical half-life in committed-sentence ticks (`0` disables decay).
pub const DEFAULT_HABIT_HALF_LIFE_TICKS: u64 = 10_000;

pub(crate) const MIN_SPAN_DELTA: f64 = -4.5;
pub(crate) const MAX_SPAN_DELTA: f64 = 6.0;
pub(crate) const MAX_MODALITY_GLOBAL_DELTA: f64 = 0.90;
pub(crate) const MAX_BIGRAM_BONUS: f64 = 1.4;
pub(crate) const MAX_ENTITY_WEIGHT: f64 = 6.5;
pub(crate) const STANDARD_ENTITY_DELTA_NATS: f64 = 1.80;
pub(crate) const BIGRAM_HIT_DELTA_NATS: f64 = 0.25;
pub(crate) const STALE_SYNC_GUARD_SECS: u64 = 86_400 * 30;

/// Exponential logical-tick decay: `weight * 0.5^((current_tick - last_tick) / half_life_ticks)`.
/// Returns `weight` unchanged when `half_life_ticks == 0` or `current_tick <= last_tick`.
#[inline]
pub fn decay_weight_by_ticks(
    weight: f64,
    last_tick: u64,
    current_tick: u64,
    half_life_ticks: u64,
) -> f64 {
    if weight == 0.0 || half_life_ticks == 0 || current_tick <= last_tick {
        return weight;
    }
    let elapsed = current_tick.saturating_sub(last_tick) as f64;
    weight * 0.5_f64.powf(elapsed / (half_life_ticks as f64))
}

#[derive(Debug, Clone)]
pub struct RootEntry {
    pub full_code: String,
    pub short_code: String,
    pub annotated_split: String,
    pub tone_pinyin: String,
}

#[derive(Debug, Clone)]
pub struct PinyinCandidate {
    pub text: String,
    pub pinyin: String,
    pub tone_pinyin: String,
    pub weight: u64,
    /// Pre-formatted Tiger code + root split hint, e.g. `"wǒ · tu/tupg · 丿[t] 扌[u] 戈[pg]"`.
    pub tiger_hint: String,
}

#[derive(Debug, Clone)]
pub struct SymbolCandidate {
    pub trigger: String,
    /// Expanded surface text (with `{DATE_ISO}` etc. resolved to current local date/time).
    pub surface: String,
    pub label: String,
    pub is_custom: bool,
}

/// Observation recorded per span when a sentence or candidate is committed.
#[derive(Debug, Clone)]
pub struct CommitSpanRecord {
    pub prev_char: Option<char>,
    pub raw_code: String,
    pub surface: String,
    pub was_semicolon_locked: bool,
    pub beaten_top1_surface: Option<String>,
    /// True iff this span was explicitly overridden by the user (`#2..#9` differing span,
    /// `PendingRetype` diff, or mid-sentence contextual `;` lock). Ordinary `#1` commits set
    /// this to `false` (zero passive reinforcement).
    pub is_active_override: bool,
    /// True when this override crosses track modality (ZH <-> EN) or ASCII casing.
    pub is_modality_or_case_override: bool,
    /// True when this is a standalone 1-char CJK Tiger code (`prev_char.is_none()` and CJK <-> CJK).
    pub is_standalone_single_cjk: bool,
    /// Optional margin-driven jump (in nats, clamped to `0.8..=5.5`) sized from the Stage-2 score
    /// gap so 1 correction reliably flips that contextual tie on turn 2 (`None` = standard increment).
    pub margin_jump_nats: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RevertSpanOp {
    pub raw_code: String,
    pub context_prev: Option<char>,
    pub surface: String,
    pub pos_delta: u32,
    pub locked_delta: u32,
    pub neg_delta: u32,
    pub weight_delta: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RevertBigramOp {
    pub left_char: char,
    pub right_char: char,
    pub weight_delta: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RevertEntityOp {
    pub raw_code: String,
    pub surface: String,
    pub weight_delta: f64,
    pub confirmations_delta: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RevertNegFeedbackOp {
    pub raw_code: String,
    pub rejected_surface: String,
    pub preferred_surface: String,
    pub weight_delta: f64,
    pub count_delta: u32,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct CommitUndoOps {
    pub habit_ops: Vec<RevertSpanOp>,
    pub bigram_ops: Vec<RevertBigramOp>,
    pub entity_ops: Vec<RevertEntityOp>,
    pub neg_feedback_ops: Vec<RevertNegFeedbackOp>,
}

impl CommitUndoOps {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.habit_ops.is_empty()
            && self.bigram_ops.is_empty()
            && self.entity_ops.is_empty()
            && self.neg_feedback_ops.is_empty()
    }
}

/// Learned personal multi-char CJK entity (`2..=6` CJK chars) stored in `personal_entities`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonalEntityEntry {
    pub raw_code: String,
    pub surface: String,
    pub weight: f64,
    pub confirmations: u32,
    pub last_tick: u64,
    pub updated_at: u64,
}

pub(crate) fn is_function_cjk_char(c: char) -> bool {
    matches!(
        c,
        '的' | '了' | '是' | '在' | '我' | '你' | '他' | '她' | '它' | '这' | '那' | '就'
            | '都' | '也' | '很' | '不' | '有' | '没' | '和' | '把' | '被' | '吗' | '呢'
            | '吧' | '啊' | '之' | '与' | '为' | '以' | '于' | '对' | '从' | '向' | '到'
            | '着' | '过' | '得' | '地' | '们' | '个'
    )
}

#[inline]
pub(crate) fn is_single_cjk_surface(s: &str) -> bool {
    let mut chars = s.chars();
    matches!((chars.next(), chars.next()), (Some(c), None) if companion::is_cjk_char(c))
}

#[inline]
pub(crate) fn is_valid_personal_entity(raw_code: &str, surface: &str) -> bool {
    if raw_code.is_empty() || raw_code.chars().any(char::is_whitespace) {
        return false;
    }
    let mut count = 0usize;
    for ch in surface.chars() {
        if !companion::is_cjk_char(ch) {
            return false;
        }
        count += 1;
        if count > 6 {
            return false;
        }
    }
    count >= 2
}

#[inline]
fn is_content_cjk_char(c: char) -> bool {
    companion::is_cjk_char(c) && !is_function_cjk_char(c)
}

/// Legacy hit-to-delta calibration used for v1 `.tigersync` imports and SQLite schema migration.
pub(crate) fn compute_entry_delta(pos_hits: u32, locked_hits: u32, neg_hits: u32) -> f64 {
    let lock_boost = if locked_hits > 0 {
        1.55 * ((1.0 + locked_hits as f64).ln())
    } else {
        0.0
    };
    let pos_boost = if pos_hits == 0 {
        0.0
    } else if locked_hits > 0 || neg_hits > 0 {
        0.55 * ((1.0 + pos_hits as f64).ln())
    } else {
        (0.35 * ((1.0 + pos_hits as f64).ln())).min(MAX_MODALITY_GLOBAL_DELTA)
    };
    let neg_penalty = if neg_hits > 0 {
        -1.65 * ((1.0 + neg_hits as f64).ln())
    } else {
        0.0
    };
    lock_boost + pos_boost + neg_penalty
}

pub(crate) fn compute_legacy_habit_weight(
    context_prev: &str,
    pos_hits: u32,
    locked_hits: u32,
    neg_hits: u32,
) -> f64 {
    let raw = compute_entry_delta(pos_hits, locked_hits, neg_hits);
    let scaled = if context_prev.is_empty() {
        raw
    } else {
        0.85 * raw
    };
    let max_cap = if context_prev.is_empty() && locked_hits == 0 {
        MAX_MODALITY_GLOBAL_DELTA
    } else {
        MAX_SPAN_DELTA
    };
    scaled.clamp(MIN_SPAN_DELTA, max_cap)
}

pub(crate) fn compute_bigram_bonus(hits: u32) -> f64 {
    if hits == 0 {
        0.0
    } else {
        (0.35 * ((1.0 + hits as f64).ln())).min(MAX_BIGRAM_BONUS)
    }
}

pub(crate) fn compute_paired_correction_delta_weights(pref_weight: f64, rej_weight: f64) -> f64 {
    let pos = if pref_weight > 0.0 {
        1.15 * ((1.0 + pref_weight).ln())
    } else {
        0.0
    };
    let neg = if rej_weight > 0.0 {
        -1.35 * ((1.0 + rej_weight).ln())
    } else {
        0.0
    };
    (pos + neg).clamp(-3.5, 3.0)
}

#[derive(Debug, Clone)]
pub(crate) struct PlannedHabitOp {
    pub raw_code: String,
    pub context_prev: Option<char>,
    pub surface: String,
    pub pos_delta: u32,
    pub locked_delta: u32,
    pub neg_delta: u32,
    pub planned_weight_delta: f64,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PlannedCommit {
    pub habit_ops: Vec<PlannedHabitOp>,
    pub bigram_ops: Vec<(char, char)>,
}

pub(crate) fn plan_commit_ops(spans: &[CommitSpanRecord]) -> PlannedCommit {
    let mut ops = PlannedCommit::default();

    for sp in spans {
        if !sp.is_active_override || sp.raw_code.is_empty() || sp.surface.is_empty() {
            continue;
        }
        if sp.is_standalone_single_cjk && !sp.is_modality_or_case_override {
            continue;
        }

        let jump = sp
            .margin_jump_nats
            .filter(|g| g.is_finite() && *g > 0.0)
            .map(|g| g.clamp(0.8, 5.5))
            .unwrap_or(0.0);

        if sp.was_semicolon_locked {
            if let Some(ch) = sp.prev_char {
                ops.habit_ops.push(PlannedHabitOp {
                    raw_code: sp.raw_code.clone(),
                    context_prev: Some(ch),
                    surface: sp.surface.clone(),
                    pos_delta: 1,
                    locked_delta: 1,
                    neg_delta: 0,
                    planned_weight_delta: (1.35 + jump).min(MAX_SPAN_DELTA),
                });
            }
        } else if sp.is_modality_or_case_override {
            if let Some(ch) = sp.prev_char {
                ops.habit_ops.push(PlannedHabitOp {
                    raw_code: sp.raw_code.clone(),
                    context_prev: Some(ch),
                    surface: sp.surface.clone(),
                    pos_delta: 1,
                    locked_delta: 1,
                    neg_delta: 0,
                    planned_weight_delta: (1.25 + jump).min(MAX_SPAN_DELTA),
                });
            }
            ops.habit_ops.push(PlannedHabitOp {
                raw_code: sp.raw_code.clone(),
                context_prev: None,
                surface: sp.surface.clone(),
                pos_delta: 1,
                locked_delta: 0,
                neg_delta: 0,
                planned_weight_delta: 0.35,
            });
        } else {
            let surface_is_single_cjk = is_single_cjk_surface(&sp.surface);
            if let Some(ch) = sp.prev_char {
                ops.habit_ops.push(PlannedHabitOp {
                    raw_code: sp.raw_code.clone(),
                    context_prev: Some(ch),
                    surface: sp.surface.clone(),
                    pos_delta: 2,
                    locked_delta: 1,
                    neg_delta: 0,
                    planned_weight_delta: (1.45 + jump).min(MAX_SPAN_DELTA),
                });
            }
            if !surface_is_single_cjk {
                let global_jump = if sp.prev_char.is_none() { jump } else { 0.0 };
                ops.habit_ops.push(PlannedHabitOp {
                    raw_code: sp.raw_code.clone(),
                    context_prev: None,
                    surface: sp.surface.clone(),
                    pos_delta: 1,
                    locked_delta: 1,
                    neg_delta: 0,
                    planned_weight_delta: (1.45 + global_jump).min(MAX_SPAN_DELTA),
                });
            }
            if let Some(beaten) = sp
                .beaten_top1_surface
                .as_deref()
                .filter(|b| !b.is_empty() && *b != sp.surface)
            {
                if let Some(ch) = sp.prev_char {
                    ops.habit_ops.push(PlannedHabitOp {
                        raw_code: sp.raw_code.clone(),
                        context_prev: Some(ch),
                        surface: beaten.to_string(),
                        pos_delta: 0,
                        locked_delta: 0,
                        neg_delta: 1,
                        planned_weight_delta: -1.05,
                    });
                }
                if !surface_is_single_cjk
                    && (beaten.chars().count() > 1 || !beaten.chars().all(companion::is_cjk_char))
                {
                    ops.habit_ops.push(PlannedHabitOp {
                        raw_code: sp.raw_code.clone(),
                        context_prev: None,
                        surface: beaten.to_string(),
                        pos_delta: 0,
                        locked_delta: 0,
                        neg_delta: 1,
                        planned_weight_delta: -1.10,
                    });
                }
            }
        }

        let surface_chars: Vec<char> = sp.surface.chars().collect();
        if let (Some(prev), Some(&first)) = (sp.prev_char, surface_chars.first()) {
            if is_content_cjk_char(prev) && is_content_cjk_char(first) {
                ops.bigram_ops.push((prev, first));
            }
        }
        for win in surface_chars.windows(2) {
            if is_content_cjk_char(win[0]) && is_content_cjk_char(win[1]) {
                ops.bigram_ops.push((win[0], win[1]));
            }
        }
    }

    ops
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HabitSlot {
    pub pos_hits: u32,
    pub locked_hits: u32,
    pub neg_hits: u32,
    pub weight: f64,
    pub last_tick: u64,
    pub updated_at: u64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BigramSlot {
    pub hits: u32,
    pub weight: f64,
    pub last_tick: u64,
    pub updated_at: u64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct NegFeedbackSlot {
    pub count: u32,
    pub weight: f64,
    pub last_tick: u64,
    pub updated_at: u64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PersonalEntitySlot {
    pub weight: f64,
    pub confirmations: u32,
    pub last_tick: u64,
    pub updated_at: u64,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) struct HabitRowWrite {
    pub raw_code: String,
    pub context_prev: String,
    pub surface: String,
    pub pos_hits: u32,
    pub locked_hits: u32,
    pub neg_hits: u32,
    pub weight: f64,
    pub last_tick: u64,
    pub updated_at: u64,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) enum HabitMutation {
    Upsert(HabitRowWrite),
    Delete {
        raw_code: String,
        context_prev: String,
        surface: String,
    },
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) struct BigramRowWrite {
    pub left_char: char,
    pub right_char: char,
    pub hits: u32,
    pub weight: f64,
    pub last_tick: u64,
    pub updated_at: u64,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) enum BigramMutation {
    Upsert(BigramRowWrite),
    Delete { left_char: char, right_char: char },
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) struct EntityRowWrite {
    pub raw_code: String,
    pub surface: String,
    pub weight: f64,
    pub confirmations: u32,
    pub last_tick: u64,
    pub updated_at: u64,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) enum EntityMutation {
    Upsert(EntityRowWrite),
    Delete { raw_code: String, surface: String },
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) struct NegFeedbackRowWrite {
    pub raw_code: String,
    pub rejected_surface: String,
    pub preferred_surface: String,
    pub count: u32,
    pub weight: f64,
    pub last_tick: u64,
    pub updated_at: u64,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) enum NegFeedbackMutation {
    Upsert(NegFeedbackRowWrite),
    Delete {
        raw_code: String,
        rejected_surface: String,
        preferred_surface: String,
    },
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone, Default)]
pub(crate) struct SqliteBatchMutations {
    pub habits: Vec<HabitMutation>,
    pub bigrams: Vec<BigramMutation>,
    pub entities: Vec<EntityMutation>,
    pub neg_feedback: Vec<NegFeedbackMutation>,
}

impl SqliteBatchMutations {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.habits.is_empty()
            && self.bigrams.is_empty()
            && self.entities.is_empty()
            && self.neg_feedback.is_empty()
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct SyncImportPlan {
    pub effective_cleared: u64,
    pub mutations: SqliteBatchMutations,
    pub habits_merged: usize,
    pub bigrams_merged: usize,
    pub negative_feedback_merged: usize,
    pub personal_entities_merged: usize,
}

#[inline]
pub(crate) fn parse_context_prev(context_prev: &str) -> Option<Option<char>> {
    if context_prev.is_empty() {
        Some(None)
    } else {
        let mut chars = context_prev.chars();
        match (chars.next(), chars.next()) {
            (Some(ch), None) => Some(Some(ch)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum ForgetBigramTarget {
    None,
    SingleCjk(char),
    Pairs(Vec<(char, char)>),
}

pub(crate) fn forget_bigram_target(query: &str) -> ForgetBigramTarget {
    let chars: Vec<char> = query.chars().collect();
    if chars.is_empty() {
        return ForgetBigramTarget::None;
    }
    if chars.len() == 1 {
        if companion::is_cjk_char(chars[0]) {
            return ForgetBigramTarget::SingleCjk(chars[0]);
        }
        return ForgetBigramTarget::None;
    }
    if chars.iter().all(|&c| companion::is_cjk_char(c)) {
        let pairs: Vec<(char, char)> = chars.windows(2).map(|w| (w[0], w[1])).collect();
        return ForgetBigramTarget::Pairs(pairs);
    }
    ForgetBigramTarget::None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CrdtChoice {
    KeepLocal,
    TakeImported,
    MergeBoth,
}

fn crdt_join_weight(
    local: Option<(f64, u64, u64)>,
    imported_weight: f64,
    imported_updated_at: u64,
    current_tick: u64,
    half_life_ticks: u64,
    max_cap: f64,
) -> (f64, u64, CrdtChoice) {
    let imp_w = if imported_weight.is_finite() {
        imported_weight.clamp(0.0, max_cap)
    } else {
        0.0
    };
    match local {
        None => (imp_w, imported_updated_at, CrdtChoice::TakeImported),
        Some((lw, ltick, l_updated)) => {
            let local_decayed =
                decay_weight_by_ticks(lw, ltick, current_tick, half_life_ticks).clamp(0.0, max_cap);
            // Symmetric stale guards (> 30 days separation in either direction).
            if imported_updated_at > 0
                && imported_updated_at.saturating_add(STALE_SYNC_GUARD_SECS) < l_updated
            {
                (local_decayed, l_updated, CrdtChoice::KeepLocal)
            } else if l_updated > 0
                && l_updated.saturating_add(STALE_SYNC_GUARD_SECS) < imported_updated_at
            {
                (imp_w, imported_updated_at, CrdtChoice::TakeImported)
            } else {
                let merged_w = local_decayed.max(imp_w).min(max_cap);
                (
                    merged_w,
                    l_updated.max(imported_updated_at),
                    CrdtChoice::MergeBoth,
                )
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn crdt_join_signed_habit(
    local: Option<HabitSlot>,
    imported_weight: f64,
    imported_pos: u32,
    imported_lock: u32,
    imported_neg: u32,
    imported_updated_at: u64,
    context_prev: &str,
    current_tick: u64,
    half_life_ticks: u64,
) -> (f64, u32, u32, u32, u64) {
    let imp_w = if imported_weight.is_finite() {
        imported_weight.clamp(MIN_SPAN_DELTA, MAX_SPAN_DELTA)
    } else {
        0.0
    };
    let (raw_w, pos, lock, neg, updated_at) = match local {
        None => (
            imp_w,
            imported_pos,
            imported_lock,
            imported_neg,
            imported_updated_at,
        ),
        Some(s) => {
            let local_decayed =
                decay_weight_by_ticks(s.weight, s.last_tick, current_tick, half_life_ticks);
            // Symmetric stale guards (> 30 days separation in either direction).
            if imported_updated_at > 0
                && imported_updated_at.saturating_add(STALE_SYNC_GUARD_SECS) < s.updated_at
            {
                (
                    local_decayed,
                    s.pos_hits,
                    s.locked_hits,
                    s.neg_hits,
                    s.updated_at,
                )
            } else if s.updated_at > 0
                && s.updated_at.saturating_add(STALE_SYNC_GUARD_SECS) < imported_updated_at
            {
                (
                    imp_w,
                    imported_pos,
                    imported_lock,
                    imported_neg,
                    imported_updated_at,
                )
            } else if (local_decayed > 0.0 && imp_w < 0.0) || (local_decayed < 0.0 && imp_w > 0.0) {
                // Opposing signs: commutative LWW by `updated_at`, with deterministic total-order tie-break.
                let imp_wins = imported_updated_at
                    .cmp(&s.updated_at)
                    .then_with(|| imp_w.abs().total_cmp(&local_decayed.abs()))
                    .then_with(|| imp_w.total_cmp(&local_decayed))
                    .then_with(|| {
                        (imported_pos, imported_lock, imported_neg).cmp(&(
                            s.pos_hits,
                            s.locked_hits,
                            s.neg_hits,
                        ))
                    })
                    .is_gt();
                if imp_wins {
                    (
                        imp_w,
                        imported_pos,
                        imported_lock,
                        imported_neg,
                        imported_updated_at,
                    )
                } else {
                    (
                        local_decayed,
                        s.pos_hits,
                        s.locked_hits,
                        s.neg_hits,
                        s.updated_at,
                    )
                }
            } else {
                // Same sign (or one side is zero): join by magnitude keeping sign.
                let w = if local_decayed < 0.0 || imp_w < 0.0 {
                    local_decayed.min(imp_w)
                } else {
                    local_decayed.max(imp_w)
                };
                (
                    w,
                    s.pos_hits.max(imported_pos),
                    s.locked_hits.max(imported_lock),
                    s.neg_hits.max(imported_neg),
                    s.updated_at.max(imported_updated_at),
                )
            }
        }
    };
    let max_cap = if context_prev.is_empty() && lock == 0 {
        MAX_MODALITY_GLOBAL_DELTA
    } else {
        MAX_SPAN_DELTA
    };
    (raw_w.clamp(MIN_SPAN_DELTA, max_cap), pos, lock, neg, updated_at)
}

#[derive(Debug, Default)]
pub(crate) struct HotCache {
    /// Global `(raw_code, "", surface)` habits -> zero-allocation `&str` lookup.
    pub global_habits: HashMap<String, HashMap<String, HabitSlot>>,
    /// Contextual `(prev_char, raw_code, surface)` habits -> zero-allocation `(char, &str, &str)` lookup.
    pub ctx_habits: HashMap<char, HashMap<String, HashMap<String, HabitSlot>>>,
    /// Personal adjacent CJK bigrams `(left_char, right_char)`.
    pub bigrams: HashMap<(char, char), BigramSlot>,
    /// Paired negative feedback `raw_code -> (rejected_surface, preferred_surface) -> slot`.
    pub negative_feedback: HashMap<String, HashMap<(String, String), NegFeedbackSlot>>,
    /// Personal multi-char entities (`2..=6` CJK chars) `raw_code -> surface -> slot`.
    pub personal_entities: HashMap<String, HashMap<String, PersonalEntitySlot>>,
    /// Tombstone watermark persisted in `store_meta.cleared_before_epoch`.
    pub cleared_before_epoch: u64,
    /// All custom phrases sorted by `(sort_order ASC, id ASC)`.
    pub phrases: Vec<CustomPhraseEntry>,
    /// Enabled inline custom phrases (excluding `/` and `;` triggers) indexed by `code`.
    pub inline_by_code: HashMap<String, Vec<CustomPhraseEntry>>,
    /// Reverse-lookup notebook keyed by single character string.
    pub notebook: HashMap<String, LookupNotebookEntry>,
}

impl HotCache {
    pub(crate) fn put_habit_slot(
        &mut self,
        raw_code: &str,
        context_prev: &str,
        surface: &str,
        slot: HabitSlot,
    ) -> bool {
        match parse_context_prev(context_prev) {
            Some(None) => {
                self.global_habits
                    .entry(raw_code.to_string())
                    .or_default()
                    .insert(surface.to_string(), slot);
                true
            }
            Some(Some(ch)) => {
                self.ctx_habits
                    .entry(ch)
                    .or_default()
                    .entry(raw_code.to_string())
                    .or_default()
                    .insert(surface.to_string(), slot);
                true
            }
            None => false,
        }
    }

    #[inline]
    pub(crate) fn get_habit(
        &self,
        raw_code: &str,
        context_prev: Option<char>,
        surface: &str,
    ) -> Option<HabitSlot> {
        match context_prev {
            None => self
                .global_habits
                .get(raw_code)
                .and_then(|m| m.get(surface))
                .copied(),
            Some(ch) => self
                .ctx_habits
                .get(&ch)
                .and_then(|m| m.get(raw_code))
                .and_then(|m| m.get(surface))
                .copied(),
        }
    }

    pub(crate) fn remove_habit(&mut self, raw_code: &str, context_prev: Option<char>, surface: &str) {
        match context_prev {
            None => {
                if let Some(by_surf) = self.global_habits.get_mut(raw_code) {
                    by_surf.remove(surface);
                    if by_surf.is_empty() {
                        self.global_habits.remove(raw_code);
                    }
                }
            }
            Some(ch) => {
                if let Some(by_code) = self.ctx_habits.get_mut(&ch) {
                    if let Some(by_surf) = by_code.get_mut(raw_code) {
                        by_surf.remove(surface);
                        if by_surf.is_empty() {
                            by_code.remove(raw_code);
                        }
                    }
                    if by_code.is_empty() {
                        self.ctx_habits.remove(&ch);
                    }
                }
            }
        }
    }

    pub(crate) fn put_personal_entity(
        &mut self,
        raw_code: &str,
        surface: &str,
        slot: PersonalEntitySlot,
    ) {
        self.personal_entities
            .entry(raw_code.to_string())
            .or_default()
            .insert(surface.to_string(), slot);
    }

    #[inline]
    pub(crate) fn get_personal_entity(
        &self,
        raw_code: &str,
        surface: &str,
    ) -> Option<PersonalEntitySlot> {
        self.personal_entities
            .get(raw_code)
            .and_then(|m| m.get(surface))
            .copied()
    }

    pub(crate) fn remove_personal_entity(&mut self, raw_code: &str, surface: &str) {
        if let Some(by_surf) = self.personal_entities.get_mut(raw_code) {
            by_surf.remove(surface);
            if by_surf.is_empty() {
                self.personal_entities.remove(raw_code);
            }
        }
    }

    pub(crate) fn rebuild_inline_phrases(&mut self) {
        self.phrases
            .sort_by(|a, b| a.sort_order.cmp(&b.sort_order).then_with(|| a.id.cmp(&b.id)));
        self.inline_by_code.clear();
        for p in &self.phrases {
            if p.enabled && !p.code.is_empty() && !p.code.starts_with('/') && !p.code.starts_with(';')
            {
                self.inline_by_code
                    .entry(p.code.clone())
                    .or_default()
                    .push(p.clone());
            }
        }
    }

    pub(crate) fn total_habit_count(&self) -> usize {
        let global: usize = self.global_habits.values().map(HashMap::len).sum();
        let ctx: usize = self
            .ctx_habits
            .values()
            .flat_map(|by_code| by_code.values())
            .map(HashMap::len)
            .sum();
        global + ctx
    }

    pub(crate) fn total_personal_entity_count(&self) -> usize {
        self.personal_entities.values().map(HashMap::len).sum()
    }

    #[inline]
    pub(crate) fn query_span_delta(
        &self,
        prev_char: Option<char>,
        raw_code: &str,
        surface: &str,
        current_tick: u64,
        half_life_ticks: u64,
    ) -> f64 {
        if self.global_habits.is_empty() && self.ctx_habits.is_empty() {
            return 0.0;
        }
        let global_delta = self
            .global_habits
            .get(raw_code)
            .and_then(|m| m.get(surface))
            .map_or(0.0, |s| {
                decay_weight_by_ticks(s.weight, s.last_tick, current_tick, half_life_ticks)
            });

        let ctx_delta = match prev_char {
            Some(ch) => self
                .ctx_habits
                .get(&ch)
                .and_then(|m| m.get(raw_code))
                .and_then(|m| m.get(surface))
                .map_or(0.0, |s| {
                    decay_weight_by_ticks(s.weight, s.last_tick, current_tick, half_life_ticks)
                }),
            None => 0.0,
        };

        let sum = global_delta + ctx_delta;
        if sum == 0.0 {
            0.0
        } else {
            sum.clamp(MIN_SPAN_DELTA, MAX_SPAN_DELTA)
        }
    }

    #[inline]
    pub(crate) fn query_bigram_bonus(
        &self,
        left_char: char,
        right_char: char,
        current_tick: u64,
        half_life_ticks: u64,
    ) -> f64 {
        if self.bigrams.is_empty() {
            return 0.0;
        }
        self.bigrams
            .get(&(left_char, right_char))
            .map_or(0.0, |b| {
                decay_weight_by_ticks(b.weight, b.last_tick, current_tick, half_life_ticks)
                    .clamp(0.0, MAX_BIGRAM_BONUS)
            })
    }

    #[inline]
    pub(crate) fn paired_correction_delta(
        &self,
        raw_code: &str,
        surface: &str,
        current_tick: u64,
        half_life_ticks: u64,
    ) -> f64 {
        let Some(pairs) = self.negative_feedback.get(raw_code) else {
            return 0.0;
        };
        let mut pref_w = 0.0_f64;
        let mut rej_w = 0.0_f64;
        for ((rejected, preferred), slot) in pairs {
            if slot.weight <= 0.0 {
                continue;
            }
            if preferred == surface {
                pref_w += decay_weight_by_ticks(
                    slot.weight,
                    slot.last_tick,
                    current_tick,
                    half_life_ticks,
                );
            }
            if rejected == surface {
                rej_w += decay_weight_by_ticks(
                    slot.weight,
                    slot.last_tick,
                    current_tick,
                    half_life_ticks,
                );
            }
        }
        if pref_w == 0.0 && rej_w == 0.0 {
            0.0
        } else {
            compute_paired_correction_delta_weights(pref_w, rej_w)
        }
    }

    #[inline]
    pub(crate) fn lookup_personal_entities(
        &self,
        raw_code: &str,
        current_tick: u64,
        half_life_ticks: u64,
    ) -> Vec<(String, f64, u32)> {
        let Some(by_surf) = self.personal_entities.get(raw_code) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(by_surf.len());
        for (surface, slot) in by_surf {
            if slot.confirmations == 0 || slot.weight <= 0.0 {
                continue;
            }
            let decayed =
                decay_weight_by_ticks(slot.weight, slot.last_tick, current_tick, half_life_ticks)
                    .clamp(0.0, MAX_ENTITY_WEIGHT);
            if decayed > 1e-6 {
                out.push((surface.clone(), decayed, slot.confirmations));
            }
        }
        out.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        out
    }

    pub(crate) fn list_personal_entities(
        &self,
        current_tick: u64,
        half_life_ticks: u64,
    ) -> Vec<PersonalEntityEntry> {
        let mut out = Vec::with_capacity(self.total_personal_entity_count());
        for (raw_code, by_surf) in &self.personal_entities {
            for (surface, slot) in by_surf {
                let decayed = decay_weight_by_ticks(
                    slot.weight,
                    slot.last_tick,
                    current_tick,
                    half_life_ticks,
                );
                out.push(PersonalEntityEntry {
                    raw_code: raw_code.clone(),
                    surface: surface.clone(),
                    weight: decayed,
                    confirmations: slot.confirmations,
                    last_tick: slot.last_tick,
                    updated_at: slot.updated_at,
                });
            }
        }
        out.sort_by(|a, b| {
            b.weight
                .total_cmp(&a.weight)
                .then_with(|| b.confirmations.cmp(&a.confirmations))
                .then_with(|| a.raw_code.cmp(&b.raw_code))
                .then_with(|| a.surface.cmp(&b.surface))
        });
        out
    }

    pub(crate) fn apply_commit_plan(
        &mut self,
        plan: PlannedCommit,
        tick: u64,
        ts: u64,
        half_life_ticks: u64,
    ) -> (CommitUndoOps, SqliteBatchMutations) {
        let mut undo = CommitUndoOps::default();
        let mut mutations = SqliteBatchMutations::default();
        let mut ctx_buf = String::with_capacity(4);

        for op in plan.habit_ops {
            let prev = self.get_habit(&op.raw_code, op.context_prev, &op.surface);
            let (old_pos, old_lock, old_neg, w_decayed) = match prev {
                Some(s) => (
                    s.pos_hits,
                    s.locked_hits,
                    s.neg_hits,
                    decay_weight_by_ticks(s.weight, s.last_tick, tick, half_life_ticks),
                ),
                None => (0, 0, 0, 0.0),
            };
            let new_pos = old_pos.saturating_add(op.pos_delta);
            let new_lock = old_lock.saturating_add(op.locked_delta);
            let new_neg = old_neg.saturating_add(op.neg_delta);
            let max_cap = if op.context_prev.is_none() && new_lock == 0 {
                MAX_MODALITY_GLOBAL_DELTA
            } else {
                MAX_SPAN_DELTA
            };
            let w_new = (w_decayed + op.planned_weight_delta).clamp(MIN_SPAN_DELTA, max_cap);
            let actual_weight_delta = w_new - w_decayed;

            ctx_buf.clear();
            if let Some(c) = op.context_prev {
                ctx_buf.push(c);
            }
            let slot = HabitSlot {
                pos_hits: new_pos,
                locked_hits: new_lock,
                neg_hits: new_neg,
                weight: w_new,
                last_tick: tick,
                updated_at: ts,
            };
            self.put_habit_slot(&op.raw_code, &ctx_buf, &op.surface, slot);

            mutations.habits.push(HabitMutation::Upsert(HabitRowWrite {
                raw_code: op.raw_code.clone(),
                context_prev: ctx_buf.clone(),
                surface: op.surface.clone(),
                pos_hits: new_pos,
                locked_hits: new_lock,
                neg_hits: new_neg,
                weight: w_new,
                last_tick: tick,
                updated_at: ts,
            }));

            undo.habit_ops.push(RevertSpanOp {
                raw_code: op.raw_code,
                context_prev: op.context_prev,
                surface: op.surface,
                pos_delta: op.pos_delta,
                locked_delta: op.locked_delta,
                neg_delta: op.neg_delta,
                weight_delta: actual_weight_delta,
            });
        }

        for (l, r) in plan.bigram_ops {
            let key = (l, r);
            let prev = self.bigrams.get(&key).copied();
            let (old_hits, w_decayed) = match prev {
                Some(s) => (
                    s.hits,
                    decay_weight_by_ticks(s.weight, s.last_tick, tick, half_life_ticks),
                ),
                None => (0, 0.0),
            };
            let new_hits = old_hits.saturating_add(1);
            let w_new = (w_decayed + BIGRAM_HIT_DELTA_NATS).clamp(0.0, MAX_BIGRAM_BONUS);
            let actual_weight_delta = w_new - w_decayed;

            self.bigrams.insert(
                key,
                BigramSlot {
                    hits: new_hits,
                    weight: w_new,
                    last_tick: tick,
                    updated_at: ts,
                },
            );
            mutations.bigrams.push(BigramMutation::Upsert(BigramRowWrite {
                left_char: l,
                right_char: r,
                hits: new_hits,
                weight: w_new,
                last_tick: tick,
                updated_at: ts,
            }));
            undo.bigram_ops.push(RevertBigramOp {
                left_char: l,
                right_char: r,
                weight_delta: actual_weight_delta,
            });
        }

        (undo, mutations)
    }

    pub(crate) fn apply_revert_commit(
        &mut self,
        ops: &CommitUndoOps,
        tick: u64,
        half_life_ticks: u64,
    ) -> SqliteBatchMutations {
        let mut mutations = SqliteBatchMutations::default();
        let mut ctx_buf = String::with_capacity(4);

        // Coalesce `habit_ops` by `(raw_code, context_prev, surface)` so reverting multiple spans
        // touching the same key in one sentence never prematurely deletes the slot mid-loop.
        let mut coalesced_habits: Vec<RevertSpanOp> = Vec::with_capacity(ops.habit_ops.len());
        let mut habit_idx: HashMap<(String, Option<char>, String), usize> =
            HashMap::with_capacity(ops.habit_ops.len());
        for op in ops.habit_ops.iter().rev() {
            let key = (op.raw_code.clone(), op.context_prev, op.surface.clone());
            if let Some(&idx) = habit_idx.get(&key) {
                let agg = &mut coalesced_habits[idx];
                agg.pos_delta = agg.pos_delta.saturating_add(op.pos_delta);
                agg.locked_delta = agg.locked_delta.saturating_add(op.locked_delta);
                agg.neg_delta = agg.neg_delta.saturating_add(op.neg_delta);
                agg.weight_delta += op.weight_delta;
            } else {
                let idx = coalesced_habits.len();
                habit_idx.insert(key, idx);
                coalesced_habits.push(op.clone());
            }
        }

        for op in coalesced_habits {
            let Some(slot) = self.get_habit(&op.raw_code, op.context_prev, &op.surface) else {
                continue;
            };
            let new_pos = slot.pos_hits.saturating_sub(op.pos_delta);
            let new_lock = slot.locked_hits.saturating_sub(op.locked_delta);
            let new_neg = slot.neg_hits.saturating_sub(op.neg_delta);

            let w_cur = decay_weight_by_ticks(slot.weight, slot.last_tick, tick, half_life_ticks);
            let mut w_restored = w_cur - op.weight_delta;
            if new_neg == 0 && w_restored < 0.0 {
                w_restored = 0.0;
            }
            if new_pos == 0 && new_lock == 0 && w_restored > 0.0 {
                w_restored = 0.0;
            }
            let max_cap = if op.context_prev.is_none() && new_lock == 0 {
                MAX_MODALITY_GLOBAL_DELTA
            } else {
                MAX_SPAN_DELTA
            };
            w_restored = w_restored.clamp(MIN_SPAN_DELTA, max_cap);

            ctx_buf.clear();
            if let Some(c) = op.context_prev {
                ctx_buf.push(c);
            }

            if (new_pos == 0 && new_lock == 0 && new_neg == 0) || w_restored.abs() < 1e-9 {
                self.remove_habit(&op.raw_code, op.context_prev, &op.surface);
                mutations.habits.push(HabitMutation::Delete {
                    raw_code: op.raw_code,
                    context_prev: ctx_buf.clone(),
                    surface: op.surface,
                });
            } else {
                self.put_habit_slot(
                    &op.raw_code,
                    &ctx_buf,
                    &op.surface,
                    HabitSlot {
                        pos_hits: new_pos,
                        locked_hits: new_lock,
                        neg_hits: new_neg,
                        weight: w_restored,
                        last_tick: tick,
                        updated_at: slot.updated_at,
                    },
                );
                mutations.habits.push(HabitMutation::Upsert(HabitRowWrite {
                    raw_code: op.raw_code,
                    context_prev: ctx_buf.clone(),
                    surface: op.surface,
                    pos_hits: new_pos,
                    locked_hits: new_lock,
                    neg_hits: new_neg,
                    weight: w_restored,
                    last_tick: tick,
                    updated_at: slot.updated_at,
                }));
            }
        }

        // Coalesce `bigram_ops` by `(left_char, right_char)`.
        let mut coalesced_bigrams: Vec<(char, char, u32, f64)> =
            Vec::with_capacity(ops.bigram_ops.len());
        let mut bigram_idx: HashMap<(char, char), usize> =
            HashMap::with_capacity(ops.bigram_ops.len());
        for bg in ops.bigram_ops.iter().rev() {
            let key = (bg.left_char, bg.right_char);
            if let Some(&idx) = bigram_idx.get(&key) {
                coalesced_bigrams[idx].2 = coalesced_bigrams[idx].2.saturating_add(1);
                coalesced_bigrams[idx].3 += bg.weight_delta;
            } else {
                let idx = coalesced_bigrams.len();
                bigram_idx.insert(key, idx);
                coalesced_bigrams.push((bg.left_char, bg.right_char, 1, bg.weight_delta));
            }
        }

        for (left_char, right_char, hits_delta, weight_delta) in coalesced_bigrams {
            let key = (left_char, right_char);
            let Some(slot) = self.bigrams.get(&key).copied() else {
                continue;
            };
            let new_hits = slot.hits.saturating_sub(hits_delta);
            let w_cur = decay_weight_by_ticks(slot.weight, slot.last_tick, tick, half_life_ticks);
            let w_restored = (w_cur - weight_delta).clamp(0.0, MAX_BIGRAM_BONUS);
            if new_hits == 0 || w_restored <= 1e-9 {
                self.bigrams.remove(&key);
                mutations.bigrams.push(BigramMutation::Delete {
                    left_char,
                    right_char,
                });
            } else {
                self.bigrams.insert(
                    key,
                    BigramSlot {
                        hits: new_hits,
                        weight: w_restored,
                        last_tick: tick,
                        updated_at: slot.updated_at,
                    },
                );
                mutations.bigrams.push(BigramMutation::Upsert(BigramRowWrite {
                    left_char,
                    right_char,
                    hits: new_hits,
                    weight: w_restored,
                    last_tick: tick,
                    updated_at: slot.updated_at,
                }));
            }
        }

        // Coalesce `entity_ops` by `(raw_code, surface)`.
        let mut coalesced_entities: Vec<RevertEntityOp> = Vec::with_capacity(ops.entity_ops.len());
        let mut entity_idx: HashMap<(String, String), usize> =
            HashMap::with_capacity(ops.entity_ops.len());
        for eop in ops.entity_ops.iter().rev() {
            let key = (eop.raw_code.clone(), eop.surface.clone());
            if let Some(&idx) = entity_idx.get(&key) {
                let agg = &mut coalesced_entities[idx];
                agg.confirmations_delta = agg
                    .confirmations_delta
                    .saturating_add(eop.confirmations_delta);
                agg.weight_delta += eop.weight_delta;
            } else {
                let idx = coalesced_entities.len();
                entity_idx.insert(key, idx);
                coalesced_entities.push(eop.clone());
            }
        }

        for eop in coalesced_entities {
            let Some(slot) = self.get_personal_entity(&eop.raw_code, &eop.surface) else {
                continue;
            };
            let new_conf = slot.confirmations.saturating_sub(eop.confirmations_delta);
            let w_cur = decay_weight_by_ticks(slot.weight, slot.last_tick, tick, half_life_ticks);
            let w_restored = (w_cur - eop.weight_delta).clamp(0.0, MAX_ENTITY_WEIGHT);
            if new_conf == 0 || w_restored <= 1e-9 {
                self.remove_personal_entity(&eop.raw_code, &eop.surface);
                mutations.entities.push(EntityMutation::Delete {
                    raw_code: eop.raw_code,
                    surface: eop.surface,
                });
            } else {
                self.put_personal_entity(
                    &eop.raw_code,
                    &eop.surface,
                    PersonalEntitySlot {
                        weight: w_restored,
                        confirmations: new_conf,
                        last_tick: tick,
                        updated_at: slot.updated_at,
                    },
                );
                mutations.entities.push(EntityMutation::Upsert(EntityRowWrite {
                    raw_code: eop.raw_code,
                    surface: eop.surface,
                    weight: w_restored,
                    confirmations: new_conf,
                    last_tick: tick,
                    updated_at: slot.updated_at,
                }));
            }
        }

        // Coalesce `neg_feedback_ops` by `(raw_code, rejected_surface, preferred_surface)`.
        let mut coalesced_nf: Vec<RevertNegFeedbackOp> =
            Vec::with_capacity(ops.neg_feedback_ops.len());
        let mut nf_idx: HashMap<(String, String, String), usize> =
            HashMap::with_capacity(ops.neg_feedback_ops.len());
        for nf in ops.neg_feedback_ops.iter().rev() {
            let key = (
                nf.raw_code.clone(),
                nf.rejected_surface.clone(),
                nf.preferred_surface.clone(),
            );
            if let Some(&idx) = nf_idx.get(&key) {
                let agg = &mut coalesced_nf[idx];
                agg.count_delta = agg.count_delta.saturating_add(nf.count_delta);
                agg.weight_delta += nf.weight_delta;
            } else {
                let idx = coalesced_nf.len();
                nf_idx.insert(key, idx);
                coalesced_nf.push(nf.clone());
            }
        }

        for nf in coalesced_nf {
            let pair_key = (nf.rejected_surface.clone(), nf.preferred_surface.clone());
            let slot_opt = self
                .negative_feedback
                .get(&nf.raw_code)
                .and_then(|by_pair| by_pair.get(&pair_key))
                .copied();
            let Some(slot) = slot_opt else {
                continue;
            };
            let new_count = slot.count.saturating_sub(nf.count_delta);
            let w_cur = decay_weight_by_ticks(slot.weight, slot.last_tick, tick, half_life_ticks);
            let w_restored = (w_cur - nf.weight_delta).clamp(0.0, 1_000.0);
            if new_count == 0 || w_restored <= 1e-9 {
                if let Some(by_pair) = self.negative_feedback.get_mut(&nf.raw_code) {
                    by_pair.remove(&pair_key);
                    if by_pair.is_empty() {
                        self.negative_feedback.remove(&nf.raw_code);
                    }
                }
                mutations.neg_feedback.push(NegFeedbackMutation::Delete {
                    raw_code: nf.raw_code,
                    rejected_surface: nf.rejected_surface,
                    preferred_surface: nf.preferred_surface,
                });
            } else {
                if let Some(by_pair) = self.negative_feedback.get_mut(&nf.raw_code) {
                    by_pair.insert(
                        pair_key,
                        NegFeedbackSlot {
                            count: new_count,
                            weight: w_restored,
                            last_tick: tick,
                            updated_at: slot.updated_at,
                        },
                    );
                }
                mutations
                    .neg_feedback
                    .push(NegFeedbackMutation::Upsert(NegFeedbackRowWrite {
                        raw_code: nf.raw_code,
                        rejected_surface: nf.rejected_surface,
                        preferred_surface: nf.preferred_surface,
                        count: new_count,
                        weight: w_restored,
                        last_tick: tick,
                        updated_at: slot.updated_at,
                    }));
            }
        }

        mutations
    }

    pub(crate) fn apply_negative_feedback(
        &mut self,
        spans: &[(Option<char>, String, String)],
        tick: u64,
        ts: u64,
        half_life_ticks: u64,
    ) -> SqliteBatchMutations {
        let mut mutations = SqliteBatchMutations::default();
        let mut ctx_buf = String::with_capacity(4);
        let neg2_delta = -1.65 * 3.0_f64.ln(); // ~ -1.8127 nats

        for (prev_char, raw_code, surface) in spans {
            if raw_code.is_empty() || surface.is_empty() {
                continue;
            }
            // Protect single-char CJK muscle memory: never write global `context_prev = None`
            // negative feedback on single-CJK chars.
            let single_cjk = is_single_cjk_surface(surface);
            let mut targets: [Option<char>; 2] = [None, None];
            let mut target_len = 0usize;
            if !single_cjk {
                targets[target_len] = None;
                target_len += 1;
            }
            if let Some(ch) = *prev_char {
                targets[target_len] = Some(ch);
                target_len += 1;
            }
            for &ctx_opt in &targets[..target_len] {
                let prev = self.get_habit(raw_code, ctx_opt, surface);
                let (old_pos, old_lock, old_neg, w_decayed) = match prev {
                    Some(s) => (
                        s.pos_hits,
                        s.locked_hits,
                        s.neg_hits,
                        decay_weight_by_ticks(s.weight, s.last_tick, tick, half_life_ticks),
                    ),
                    None => (0, 0, 0, 0.0),
                };
                let new_pos = old_pos.saturating_sub(1);
                let new_neg = old_neg.saturating_add(2);
                let base_decayed = if w_decayed > 0.0 {
                    (w_decayed - 0.35).max(0.0)
                } else {
                    w_decayed
                };
                let max_cap = if ctx_opt.is_none() && old_lock == 0 {
                    MAX_MODALITY_GLOBAL_DELTA
                } else {
                    MAX_SPAN_DELTA
                };
                let w_new = (base_decayed + neg2_delta).clamp(MIN_SPAN_DELTA, max_cap);

                ctx_buf.clear();
                if let Some(c) = ctx_opt {
                    ctx_buf.push(c);
                }
                self.put_habit_slot(
                    raw_code,
                    &ctx_buf,
                    surface,
                    HabitSlot {
                        pos_hits: new_pos,
                        locked_hits: old_lock,
                        neg_hits: new_neg,
                        weight: w_new,
                        last_tick: tick,
                        updated_at: ts,
                    },
                );
                mutations.habits.push(HabitMutation::Upsert(HabitRowWrite {
                    raw_code: raw_code.clone(),
                    context_prev: ctx_buf.clone(),
                    surface: surface.clone(),
                    pos_hits: new_pos,
                    locked_hits: old_lock,
                    neg_hits: new_neg,
                    weight: w_new,
                    last_tick: tick,
                    updated_at: ts,
                }));
            }
        }

        mutations
    }

    pub(crate) fn apply_paired_correction(
        &mut self,
        raw_code: &str,
        rejected_surface: &str,
        preferred_surface: &str,
        tick: u64,
        ts: u64,
        half_life_ticks: u64,
    ) -> Option<(RevertNegFeedbackOp, NegFeedbackRowWrite)> {
        if raw_code.is_empty()
            || rejected_surface.is_empty()
            || preferred_surface.is_empty()
            || rejected_surface == preferred_surface
        {
            return None;
        }
        if is_single_cjk_surface(rejected_surface) && is_single_cjk_surface(preferred_surface) {
            return None;
        }

        let by_pair = self
            .negative_feedback
            .entry(raw_code.to_string())
            .or_default();
        let key = (rejected_surface.to_string(), preferred_surface.to_string());
        let (old_count, w_decayed) = match by_pair.get(&key).copied() {
            Some(s) => (
                s.count,
                decay_weight_by_ticks(s.weight, s.last_tick, tick, half_life_ticks),
            ),
            None => (0, 0.0),
        };
        let new_count = old_count.saturating_add(1);
        let w_new = (w_decayed + 1.0).min(1_000.0);
        let actual_weight_delta = w_new - w_decayed;
        let count_delta = new_count.saturating_sub(old_count);

        by_pair.insert(
            key,
            NegFeedbackSlot {
                count: new_count,
                weight: w_new,
                last_tick: tick,
                updated_at: ts,
            },
        );

        let undo = RevertNegFeedbackOp {
            raw_code: raw_code.to_string(),
            rejected_surface: rejected_surface.to_string(),
            preferred_surface: preferred_surface.to_string(),
            weight_delta: actual_weight_delta,
            count_delta,
        };
        let row = NegFeedbackRowWrite {
            raw_code: raw_code.to_string(),
            rejected_surface: rejected_surface.to_string(),
            preferred_surface: preferred_surface.to_string(),
            count: new_count,
            weight: w_new,
            last_tick: tick,
            updated_at: ts,
        };
        Some((undo, row))
    }

    pub(crate) fn apply_personal_entity(
        &mut self,
        raw_code: &str,
        surface: &str,
        margin_jump_nats: Option<f64>,
        tick: u64,
        ts: u64,
        half_life_ticks: u64,
    ) -> Option<(RevertEntityOp, EntityRowWrite)> {
        if !is_valid_personal_entity(raw_code, surface) {
            return None;
        }
        let jump = margin_jump_nats
            .filter(|g| g.is_finite() && *g > 0.0)
            .map(|g| g.clamp(0.8, 5.5))
            .unwrap_or(0.0);
        let delta_w = (STANDARD_ENTITY_DELTA_NATS + jump).min(MAX_ENTITY_WEIGHT);

        let prev = self.get_personal_entity(raw_code, surface);
        let (old_conf, w_decayed) = match prev {
            Some(s) => (
                s.confirmations,
                decay_weight_by_ticks(s.weight, s.last_tick, tick, half_life_ticks),
            ),
            None => (0, 0.0),
        };
        let w_new = (w_decayed + delta_w).clamp(0.0, MAX_ENTITY_WEIGHT);
        let actual_weight_delta = w_new - w_decayed;
        let new_conf = old_conf.saturating_add(1);

        self.put_personal_entity(
            raw_code,
            surface,
            PersonalEntitySlot {
                weight: w_new,
                confirmations: new_conf,
                last_tick: tick,
                updated_at: ts,
            },
        );

        let undo = RevertEntityOp {
            raw_code: raw_code.to_string(),
            surface: surface.to_string(),
            weight_delta: actual_weight_delta,
            confirmations_delta: new_conf.saturating_sub(old_conf),
        };
        let row = EntityRowWrite {
            raw_code: raw_code.to_string(),
            surface: surface.to_string(),
            weight: w_new,
            confirmations: new_conf,
            last_tick: tick,
            updated_at: ts,
        };
        Some((undo, row))
    }

    pub(crate) fn forget_habit(&mut self, query: &str) -> usize {
        let mut deleted = 0usize;

        if let Some(by_surf) = self.global_habits.remove(query) {
            deleted += by_surf.len();
        }
        self.global_habits.retain(|_, by_surf| {
            if by_surf.remove(query).is_some() {
                deleted += 1;
            }
            !by_surf.is_empty()
        });

        self.ctx_habits.retain(|_, by_code| {
            if let Some(by_surf) = by_code.remove(query) {
                deleted += by_surf.len();
            }
            by_code.retain(|_, by_surf| {
                if by_surf.remove(query).is_some() {
                    deleted += 1;
                }
                !by_surf.is_empty()
            });
            !by_code.is_empty()
        });

        if let Some(by_pair) = self.negative_feedback.remove(query) {
            deleted += by_pair.len();
        }
        self.negative_feedback.retain(|_, by_pair| {
            by_pair.retain(|(rej, pref), _| {
                let matched = rej == query || pref == query;
                if matched {
                    deleted += 1;
                }
                !matched
            });
            !by_pair.is_empty()
        });

        if let Some(by_surf) = self.personal_entities.remove(query) {
            deleted += by_surf.len();
        }
        self.personal_entities.retain(|_, by_surf| {
            if by_surf.remove(query).is_some() {
                deleted += 1;
            }
            !by_surf.is_empty()
        });

        match forget_bigram_target(query) {
            ForgetBigramTarget::None => {}
            ForgetBigramTarget::SingleCjk(c) => {
                let before = self.bigrams.len();
                self.bigrams.retain(|&(l, r), _| l != c && r != c);
                deleted += before - self.bigrams.len();
            }
            ForgetBigramTarget::Pairs(pairs) => {
                for pair in pairs {
                    if self.bigrams.remove(&pair).is_some() {
                        deleted += 1;
                    }
                }
            }
        }

        deleted
    }

    pub(crate) fn clear_all_habits(
        &mut self,
        cleared_at: u64,
        clear_phrases: bool,
        clear_notebook: bool,
    ) {
        self.global_habits.clear();
        self.ctx_habits.clear();
        self.bigrams.clear();
        self.negative_feedback.clear();
        self.personal_entities.clear();
        self.cleared_before_epoch = cleared_at;
        if clear_phrases {
            self.phrases.clear();
            self.inline_by_code.clear();
        }
        if clear_notebook {
            self.notebook.clear();
        }
    }

    pub(crate) fn purge_before_epoch(&mut self, cutoff: u64) {
        if cutoff == 0 {
            return;
        }
        self.global_habits.retain(|_, by_surf| {
            by_surf.retain(|_, s| s.updated_at >= cutoff);
            !by_surf.is_empty()
        });
        self.ctx_habits.retain(|_, by_code| {
            by_code.retain(|_, by_surf| {
                by_surf.retain(|_, s| s.updated_at >= cutoff);
                !by_surf.is_empty()
            });
            !by_code.is_empty()
        });
        self.bigrams.retain(|_, s| s.updated_at >= cutoff);
        self.negative_feedback.retain(|_, by_pair| {
            by_pair.retain(|_, s| s.updated_at >= cutoff);
            !by_pair.is_empty()
        });
        self.personal_entities.retain(|_, by_surf| {
            by_surf.retain(|_, s| s.updated_at >= cutoff);
            !by_surf.is_empty()
        });
    }

    pub(crate) fn export_sync_snapshot(
        &self,
        current_tick: u64,
        now_secs: u64,
        half_life_ticks: u64,
    ) -> UserSyncSnapshot {
        let mut habits: Vec<UserSyncHabit> = Vec::with_capacity(self.total_habit_count());
        for (raw_code, by_surf) in &self.global_habits {
            for (surface, slot) in by_surf {
                let decayed = decay_weight_by_ticks(
                    slot.weight,
                    slot.last_tick,
                    current_tick,
                    half_life_ticks,
                );
                if decayed.abs() > 1e-9 {
                    habits.push(UserSyncHabit {
                        raw_code: raw_code.clone(),
                        context_prev: String::new(),
                        surface: surface.clone(),
                        pos_hits: slot.pos_hits,
                        locked_hits: slot.locked_hits,
                        neg_hits: slot.neg_hits,
                        updated_at: slot.updated_at,
                        effective_weight: Some(decayed),
                    });
                }
            }
        }
        for (ctx_ch, by_code) in &self.ctx_habits {
            let ctx_str = ctx_ch.to_string();
            for (raw_code, by_surf) in by_code {
                for (surface, slot) in by_surf {
                    let decayed = decay_weight_by_ticks(
                        slot.weight,
                        slot.last_tick,
                        current_tick,
                        half_life_ticks,
                    );
                    if decayed.abs() > 1e-9 {
                        habits.push(UserSyncHabit {
                            raw_code: raw_code.clone(),
                            context_prev: ctx_str.clone(),
                            surface: surface.clone(),
                            pos_hits: slot.pos_hits,
                            locked_hits: slot.locked_hits,
                            neg_hits: slot.neg_hits,
                            updated_at: slot.updated_at,
                            effective_weight: Some(decayed),
                        });
                    }
                }
            }
        }
        habits.sort_by(|a, b| {
            a.raw_code
                .cmp(&b.raw_code)
                .then_with(|| a.context_prev.cmp(&b.context_prev))
                .then_with(|| a.surface.cmp(&b.surface))
        });

        let mut bigrams: Vec<UserSyncBigram> = Vec::with_capacity(self.bigrams.len());
        for ((l, r), slot) in &self.bigrams {
            let decayed = decay_weight_by_ticks(
                slot.weight,
                slot.last_tick,
                current_tick,
                half_life_ticks,
            );
            if decayed > 1e-9 {
                bigrams.push(UserSyncBigram {
                    left_char: l.to_string(),
                    right_char: r.to_string(),
                    hits: slot.hits,
                    updated_at: slot.updated_at,
                    effective_weight: Some(decayed),
                });
            }
        }
        bigrams.sort_by(|a, b| {
            a.left_char
                .cmp(&b.left_char)
                .then_with(|| a.right_char.cmp(&b.right_char))
        });

        let mut negative_feedback: Vec<UserSyncNegativeFeedback> = Vec::new();
        for (raw_code, by_pair) in &self.negative_feedback {
            for ((rejected_surface, preferred_surface), slot) in by_pair {
                let decayed = decay_weight_by_ticks(
                    slot.weight,
                    slot.last_tick,
                    current_tick,
                    half_life_ticks,
                );
                if decayed > 1e-9 {
                    negative_feedback.push(UserSyncNegativeFeedback {
                        raw_code: raw_code.clone(),
                        rejected_surface: rejected_surface.clone(),
                        preferred_surface: preferred_surface.clone(),
                        count: slot.count,
                        updated_at: slot.updated_at,
                        effective_weight: Some(decayed),
                    });
                }
            }
        }
        negative_feedback.sort_by(|a, b| {
            a.raw_code
                .cmp(&b.raw_code)
                .then_with(|| a.rejected_surface.cmp(&b.rejected_surface))
                .then_with(|| a.preferred_surface.cmp(&b.preferred_surface))
        });

        let mut personal_entities: Vec<UserSyncPersonalEntity> =
            Vec::with_capacity(self.total_personal_entity_count());
        for (raw_code, by_surf) in &self.personal_entities {
            for (surface, slot) in by_surf {
                let decayed = decay_weight_by_ticks(
                    slot.weight,
                    slot.last_tick,
                    current_tick,
                    half_life_ticks,
                );
                if decayed > 1e-9 && slot.confirmations > 0 {
                    personal_entities.push(UserSyncPersonalEntity {
                        raw_code: raw_code.clone(),
                        surface: surface.clone(),
                        effective_weight: decayed,
                        confirmations: slot.confirmations,
                        updated_at: slot.updated_at,
                    });
                }
            }
        }
        personal_entities.sort_by(|a, b| {
            a.raw_code
                .cmp(&b.raw_code)
                .then_with(|| a.surface.cmp(&b.surface))
        });

        UserSyncSnapshot {
            version: 2,
            exported_at_secs: now_secs,
            cleared_before_epoch: self.cleared_before_epoch,
            habits,
            bigrams,
            negative_feedback,
            personal_entities,
        }
    }

    pub(crate) fn plan_import_sync_snapshot(
        &self,
        snapshot: &UserSyncSnapshot,
        current_tick: u64,
        half_life_ticks: u64,
    ) -> SyncImportPlan {
        let effective_cleared = self
            .cleared_before_epoch
            .max(snapshot.cleared_before_epoch);

        let mut mutations = SqliteBatchMutations::default();
        let mut staged_habits: HashMap<(String, Option<char>, String), HabitSlot> = HashMap::new();
        let mut staged_bigrams: HashMap<(char, char), BigramSlot> = HashMap::new();
        let mut staged_neg: HashMap<(String, String, String), NegFeedbackSlot> = HashMap::new();
        let mut staged_entities: HashMap<(String, String), PersonalEntitySlot> = HashMap::new();

        let mut habits_merged = 0usize;
        for h in &snapshot.habits {
            if h.raw_code.is_empty() || h.surface.is_empty() || h.updated_at < effective_cleared {
                continue;
            }
            let Some(ctx_opt) = parse_context_prev(&h.context_prev) else {
                continue;
            };
            let raw_imp_w = h.effective_weight.unwrap_or_else(|| {
                compute_legacy_habit_weight(&h.context_prev, h.pos_hits, h.locked_hits, h.neg_hits)
            });
            if !raw_imp_w.is_finite() {
                continue;
            }

            let key = (h.raw_code.clone(), ctx_opt, h.surface.clone());
            let existing = staged_habits.get(&key).copied().or_else(|| {
                self.get_habit(&h.raw_code, ctx_opt, &h.surface)
                    .filter(|s| s.updated_at >= effective_cleared)
            });

            if raw_imp_w.abs() <= 1e-9 && existing.is_none() {
                continue;
            }

            let (merged_w, merged_pos, merged_lock, merged_neg, merged_u) = crdt_join_signed_habit(
                existing,
                raw_imp_w,
                h.pos_hits,
                h.locked_hits,
                h.neg_hits,
                h.updated_at,
                &h.context_prev,
                current_tick,
                half_life_ticks,
            );

            staged_habits.insert(
                key,
                HabitSlot {
                    pos_hits: merged_pos,
                    locked_hits: merged_lock,
                    neg_hits: merged_neg,
                    weight: merged_w,
                    last_tick: current_tick,
                    updated_at: merged_u,
                },
            );
            mutations.habits.push(HabitMutation::Upsert(HabitRowWrite {
                raw_code: h.raw_code.clone(),
                context_prev: h.context_prev.clone(),
                surface: h.surface.clone(),
                pos_hits: merged_pos,
                locked_hits: merged_lock,
                neg_hits: merged_neg,
                weight: merged_w,
                last_tick: current_tick,
                updated_at: merged_u,
            }));
            habits_merged += 1;
        }

        let mut bigrams_merged = 0usize;
        for b in &snapshot.bigrams {
            if b.updated_at < effective_cleared {
                continue;
            }
            let mut lc = b.left_char.chars();
            let mut rc = b.right_char.chars();
            let (Some(l), None, Some(r), None) = (lc.next(), lc.next(), rc.next(), rc.next())
            else {
                continue;
            };
            let raw_imp_w = b
                .effective_weight
                .unwrap_or_else(|| compute_bigram_bonus(b.hits));
            let imported_w = if raw_imp_w.is_finite() {
                raw_imp_w.max(0.0)
            } else {
                0.0
            };
            let existing = staged_bigrams.get(&(l, r)).copied().or_else(|| {
                self.bigrams
                    .get(&(l, r))
                    .copied()
                    .filter(|s| s.updated_at >= effective_cleared)
            });
            if imported_w <= 1e-9 && existing.is_none() {
                continue;
            }
            let (merged_w, merged_u, choice) = crdt_join_weight(
                existing.map(|s| (s.weight, s.last_tick, s.updated_at)),
                imported_w,
                b.updated_at,
                current_tick,
                half_life_ticks,
                MAX_BIGRAM_BONUS,
            );
            let merged_hits = match (existing, choice) {
                (Some(s), CrdtChoice::KeepLocal) => s.hits,
                (_, CrdtChoice::TakeImported) => b.hits,
                (Some(s), CrdtChoice::MergeBoth) => s.hits.max(b.hits),
                (None, _) => b.hits,
            };
            staged_bigrams.insert(
                (l, r),
                BigramSlot {
                    hits: merged_hits,
                    weight: merged_w,
                    last_tick: current_tick,
                    updated_at: merged_u,
                },
            );
            mutations.bigrams.push(BigramMutation::Upsert(BigramRowWrite {
                left_char: l,
                right_char: r,
                hits: merged_hits,
                weight: merged_w,
                last_tick: current_tick,
                updated_at: merged_u,
            }));
            bigrams_merged += 1;
        }

        let mut negative_feedback_merged = 0usize;
        for nf in &snapshot.negative_feedback {
            if nf.raw_code.is_empty()
                || nf.rejected_surface.is_empty()
                || nf.preferred_surface.is_empty()
                || nf.rejected_surface == nf.preferred_surface
                || nf.updated_at < effective_cleared
            {
                continue;
            }
            let raw_imp_w = nf.effective_weight.unwrap_or(nf.count as f64);
            let imported_w = if raw_imp_w.is_finite() {
                raw_imp_w.max(0.0)
            } else {
                0.0
            };
            let key = (
                nf.raw_code.clone(),
                nf.rejected_surface.clone(),
                nf.preferred_surface.clone(),
            );
            let existing = staged_neg.get(&key).copied().or_else(|| {
                self.negative_feedback
                    .get(&nf.raw_code)
                    .and_then(|by_pair| {
                        by_pair.get(&(nf.rejected_surface.clone(), nf.preferred_surface.clone()))
                    })
                    .copied()
                    .filter(|s| s.updated_at >= effective_cleared)
            });
            if imported_w <= 1e-9 && existing.is_none() {
                continue;
            }
            let (merged_w, merged_u, choice) = crdt_join_weight(
                existing.map(|s| (s.weight, s.last_tick, s.updated_at)),
                imported_w,
                nf.updated_at,
                current_tick,
                half_life_ticks,
                1_000.0,
            );
            let merged_count = match (existing, choice) {
                (Some(s), CrdtChoice::KeepLocal) => s.count,
                (_, CrdtChoice::TakeImported) => nf.count,
                (Some(s), CrdtChoice::MergeBoth) => s.count.max(nf.count),
                (None, _) => nf.count,
            };
            staged_neg.insert(
                key,
                NegFeedbackSlot {
                    count: merged_count,
                    weight: merged_w,
                    last_tick: current_tick,
                    updated_at: merged_u,
                },
            );
            mutations
                .neg_feedback
                .push(NegFeedbackMutation::Upsert(NegFeedbackRowWrite {
                    raw_code: nf.raw_code.clone(),
                    rejected_surface: nf.rejected_surface.clone(),
                    preferred_surface: nf.preferred_surface.clone(),
                    count: merged_count,
                    weight: merged_w,
                    last_tick: current_tick,
                    updated_at: merged_u,
                }));
            negative_feedback_merged += 1;
        }

        let mut personal_entities_merged = 0usize;
        for ent in &snapshot.personal_entities {
            if !is_valid_personal_entity(&ent.raw_code, &ent.surface)
                || ent.updated_at < effective_cleared
                || ent.confirmations == 0
            {
                continue;
            }
            let imported_w = if ent.effective_weight.is_finite() {
                ent.effective_weight.max(0.0)
            } else {
                0.0
            };
            let key = (ent.raw_code.clone(), ent.surface.clone());
            let existing = staged_entities.get(&key).copied().or_else(|| {
                self.get_personal_entity(&ent.raw_code, &ent.surface)
                    .filter(|s| s.updated_at >= effective_cleared)
            });
            if imported_w <= 1e-9 && existing.is_none() {
                continue;
            }
            let (merged_w, merged_u, choice) = crdt_join_weight(
                existing.map(|s| (s.weight, s.last_tick, s.updated_at)),
                imported_w,
                ent.updated_at,
                current_tick,
                half_life_ticks,
                MAX_ENTITY_WEIGHT,
            );
            let merged_conf = match (existing, choice) {
                (Some(s), CrdtChoice::KeepLocal) => s.confirmations,
                (_, CrdtChoice::TakeImported) => ent.confirmations,
                (Some(s), CrdtChoice::MergeBoth) => s.confirmations.max(ent.confirmations),
                (None, _) => ent.confirmations,
            };
            staged_entities.insert(
                key,
                PersonalEntitySlot {
                    weight: merged_w,
                    confirmations: merged_conf,
                    last_tick: current_tick,
                    updated_at: merged_u,
                },
            );
            mutations.entities.push(EntityMutation::Upsert(EntityRowWrite {
                raw_code: ent.raw_code.clone(),
                surface: ent.surface.clone(),
                weight: merged_w,
                confirmations: merged_conf,
                last_tick: current_tick,
                updated_at: merged_u,
            }));
            personal_entities_merged += 1;
        }

        SyncImportPlan {
            effective_cleared,
            mutations,
            habits_merged,
            bigrams_merged,
            negative_feedback_merged,
            personal_entities_merged,
        }
    }

    pub(crate) fn apply_import_sync_plan(&mut self, plan: SyncImportPlan) -> UserSyncImportReport {
        self.cleared_before_epoch = self.cleared_before_epoch.max(plan.effective_cleared);
        self.purge_before_epoch(self.cleared_before_epoch);

        for h in plan.mutations.habits {
            if let HabitMutation::Upsert(row) = h {
                self.put_habit_slot(
                    &row.raw_code,
                    &row.context_prev,
                    &row.surface,
                    HabitSlot {
                        pos_hits: row.pos_hits,
                        locked_hits: row.locked_hits,
                        neg_hits: row.neg_hits,
                        weight: row.weight,
                        last_tick: row.last_tick,
                        updated_at: row.updated_at,
                    },
                );
            }
        }
        for b in plan.mutations.bigrams {
            if let BigramMutation::Upsert(row) = b {
                self.bigrams.insert(
                    (row.left_char, row.right_char),
                    BigramSlot {
                        hits: row.hits,
                        weight: row.weight,
                        last_tick: row.last_tick,
                        updated_at: row.updated_at,
                    },
                );
            }
        }
        for nf in plan.mutations.neg_feedback {
            if let NegFeedbackMutation::Upsert(row) = nf {
                self.negative_feedback
                    .entry(row.raw_code)
                    .or_default()
                    .insert(
                        (row.rejected_surface, row.preferred_surface),
                        NegFeedbackSlot {
                            count: row.count,
                            weight: row.weight,
                            last_tick: row.last_tick,
                            updated_at: row.updated_at,
                        },
                    );
            }
        }
        for ent in plan.mutations.entities {
            if let EntityMutation::Upsert(row) = ent {
                self.put_personal_entity(
                    &row.raw_code,
                    &row.surface,
                    PersonalEntitySlot {
                        weight: row.weight,
                        confirmations: row.confirmations,
                        last_tick: row.last_tick,
                        updated_at: row.updated_at,
                    },
                );
            }
        }

        UserSyncImportReport {
            habits_merged: plan.habits_merged,
            bigrams_merged: plan.bigrams_merged,
            negative_feedback_merged: plan.negative_feedback_merged,
            personal_entities_merged: plan.personal_entities_merged,
            total_habits: self.total_habit_count(),
        }
    }

    pub(crate) fn summary(
        &self,
        db_path: &str,
        wal_enabled: bool,
        current_tick: u64,
        half_life_ticks: u64,
    ) -> UserStoreSummary {
        let mut all_habits: Vec<UserHabitEntry> = Vec::with_capacity(self.total_habit_count());
        for (raw_code, by_surf) in &self.global_habits {
            for (surface, slot) in by_surf {
                all_habits.push(UserHabitEntry {
                    raw_code: raw_code.clone(),
                    context_prev: String::new(),
                    surface: surface.clone(),
                    pos_hits: slot.pos_hits,
                    locked_hits: slot.locked_hits,
                    neg_hits: slot.neg_hits,
                    net_delta: decay_weight_by_ticks(
                        slot.weight,
                        slot.last_tick,
                        current_tick,
                        half_life_ticks,
                    ),
                    updated_at: slot.updated_at,
                });
            }
        }
        for (ctx_ch, by_code) in &self.ctx_habits {
            let ctx_str = ctx_ch.to_string();
            for (raw_code, by_surf) in by_code {
                for (surface, slot) in by_surf {
                    all_habits.push(UserHabitEntry {
                        raw_code: raw_code.clone(),
                        context_prev: ctx_str.clone(),
                        surface: surface.clone(),
                        pos_hits: slot.pos_hits,
                        locked_hits: slot.locked_hits,
                        neg_hits: slot.neg_hits,
                        net_delta: decay_weight_by_ticks(
                            slot.weight,
                            slot.last_tick,
                            current_tick,
                            half_life_ticks,
                        ),
                        updated_at: slot.updated_at,
                    });
                }
            }
        }

        let habit_count = all_habits.len();
        all_habits.sort_by(|a, b| {
            b.net_delta
                .abs()
                .total_cmp(&a.net_delta.abs())
                .then_with(|| b.updated_at.cmp(&a.updated_at))
                .then_with(|| a.raw_code.cmp(&b.raw_code))
                .then_with(|| a.surface.cmp(&b.surface))
        });
        all_habits.truncate(50);

        let mut recent_lookups: Vec<LookupNotebookEntry> =
            self.notebook.values().cloned().collect();
        let notebook_count = recent_lookups.len();
        recent_lookups.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| b.lookup_count.cmp(&a.lookup_count))
                .then_with(|| a.ch.cmp(&b.ch))
        });
        recent_lookups.truncate(50);

        UserStoreSummary {
            db_path: db_path.to_string(),
            wal_enabled,
            habit_count,
            bigram_count: self.bigrams.len(),
            personal_entity_count: self.total_personal_entity_count(),
            custom_phrase_count: self.phrases.len(),
            notebook_count,
            commit_tick: current_tick,
            top_habits: all_habits,
            custom_phrases: self.phrases.clone(),
            recent_lookups,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompanionAssets {
    inner: CompanionInner,
}

impl CompanionAssets {
    pub fn load_from_dir(data_dir: &Path) -> Self {
        Self {
            inner: CompanionInner::load_from_dir(data_dir),
        }
    }

    pub fn from_strs(roots_tsv: &str, quick_symbols_tsv: &str, pinyin_tsv: &str) -> Self {
        Self {
            inner: CompanionInner::from_strs(roots_tsv, quick_symbols_tsv, pinyin_tsv),
        }
    }

    pub fn empty() -> Self {
        Self {
            inner: CompanionInner::empty(),
        }
    }

    pub fn pinyin_entry_count(&self) -> usize {
        self.inner.pinyin_entry_count()
    }

    pub fn quick_symbol_count(&self) -> usize {
        self.inner.quick_symbol_count()
    }

    pub fn root_info(&self, ch: char) -> Option<&RootEntry> {
        self.inner.root_info(ch)
    }

    pub fn format_tiger_annotation(&self, text: &str) -> String {
        self.inner.format_tiger_annotation(text)
    }

    pub fn lookup_pinyin(&self, query: &str, limit: usize) -> Vec<PinyinCandidate> {
        self.inner.lookup_pinyin(query, limit)
    }

    pub fn lookup_symbols(
        &self,
        trigger_prefix: &str,
        custom: &[CustomPhraseEntry],
        limit: usize,
    ) -> Vec<SymbolCandidate> {
        self.inner.lookup_symbols(trigger_prefix, custom, limit)
    }

    pub fn expand_macros(template: &str) -> String {
        expand_macros_now(template)
    }
}

#[derive(Debug, Clone, Default)]
pub struct SmartPunctuator {
    pub double_quote_open: bool,
    pub single_quote_open: bool,
}

pub struct UserStore {
    inner: UserStoreInner,
}

impl UserStore {
    pub fn open(db_path: &Path) -> Result<Self, String> {
        Ok(Self {
            inner: UserStoreInner::open(db_path)?,
        })
    }

    pub fn open_in_memory() -> Result<Self, String> {
        Ok(Self {
            inner: UserStoreInner::open_in_memory()?,
        })
    }

    pub fn revision(&self) -> u64 {
        self.inner.revision()
    }

    /// Current monotonic committed-sentence tick used for logical EMA decay.
    pub fn commit_tick(&self) -> u64 {
        self.inner.commit_tick()
    }

    /// Advance `commit_tick` by 1 (called once per committed sentence by `Session`).
    pub fn advance_commit_tick(&self) -> u64 {
        self.inner.advance_commit_ticks(1)
    }

    /// Advance `commit_tick` by `delta` ticks (`0` is a no-op).
    pub fn advance_commit_ticks(&self, delta: u64) -> u64 {
        self.inner.advance_commit_ticks(delta)
    }

    /// Synchronously flush all queued background SQLite writes to disk.
    pub fn flush(&self) {
        self.inner.flush();
    }

    /// Synchronously flush all queued background SQLite writes to disk and surface any I/O error.
    pub fn flush_checked(&self) -> Result<(), String> {
        self.inner.flush_checked()
    }

    pub fn query_span_delta(&self, prev_char: Option<char>, raw_code: &str, surface: &str) -> f64 {
        self.inner.query_span_delta(prev_char, raw_code, surface)
    }

    pub fn query_span_delta_with_half_life_ticks(
        &self,
        prev_char: Option<char>,
        raw_code: &str,
        surface: &str,
        half_life_ticks: u64,
    ) -> f64 {
        self.inner.query_span_delta_with_half_life_ticks(
            prev_char,
            raw_code,
            surface,
            half_life_ticks,
        )
    }

    /// Ergonomic compatibility alias delegating to logical `commit_tick` EMA decay.
    pub fn query_span_delta_at(
        &self,
        prev_char: Option<char>,
        raw_code: &str,
        surface: &str,
        now_secs: u64,
    ) -> f64 {
        self.inner
            .query_span_delta_at(prev_char, raw_code, surface, now_secs)
    }

    pub fn span_delta_with_half_life(
        &self,
        raw_code: &str,
        context_prev: Option<char>,
        surface: &str,
        half_life_days: f64,
    ) -> f64 {
        self.inner
            .query_span_delta_with_half_life(context_prev, raw_code, surface, half_life_days)
    }

    pub fn query_bigram_bonus(&self, left_char: char, right_char: char) -> f64 {
        self.inner.query_bigram_bonus(left_char, right_char)
    }

    pub fn query_bigram_bonus_with_half_life_ticks(
        &self,
        left_char: char,
        right_char: char,
        half_life_ticks: u64,
    ) -> f64 {
        self.inner
            .query_bigram_bonus_with_half_life_ticks(left_char, right_char, half_life_ticks)
    }

    pub fn record_paired_correction(
        &self,
        raw_code: &str,
        rejected_surface: &str,
        preferred_surface: &str,
    ) -> Option<RevertNegFeedbackOp> {
        self.inner.record_paired_correction_with_half_life_ticks(
            raw_code,
            rejected_surface,
            preferred_surface,
            DEFAULT_HABIT_HALF_LIFE_TICKS,
        )
    }

    pub fn record_paired_correction_with_half_life_ticks(
        &self,
        raw_code: &str,
        rejected_surface: &str,
        preferred_surface: &str,
        half_life_ticks: u64,
    ) -> Option<RevertNegFeedbackOp> {
        self.inner.record_paired_correction_with_half_life_ticks(
            raw_code,
            rejected_surface,
            preferred_surface,
            half_life_ticks,
        )
    }

    pub fn paired_correction_delta(&self, raw_code: &str, surface: &str) -> f64 {
        self.inner.paired_correction_delta(raw_code, surface)
    }

    pub fn paired_correction_delta_with_half_life_ticks(
        &self,
        raw_code: &str,
        surface: &str,
        half_life_ticks: u64,
    ) -> f64 {
        self.inner
            .paired_correction_delta_with_half_life_ticks(raw_code, surface, half_life_ticks)
    }

    /// Record a personal multi-char CJK entity (`2..=6` CJK chars), updating its decayed weight
    /// and bumping `confirmations` and `revision`. Returns `Some(RevertEntityOp)` on valid input.
    pub fn record_personal_entity(
        &self,
        raw_code: &str,
        surface: &str,
        margin_jump_nats: Option<f64>,
    ) -> Option<RevertEntityOp> {
        self.inner.record_personal_entity_with_half_life_ticks(
            raw_code,
            surface,
            margin_jump_nats,
            DEFAULT_HABIT_HALF_LIFE_TICKS,
        )
    }

    pub fn record_personal_entity_with_half_life_ticks(
        &self,
        raw_code: &str,
        surface: &str,
        margin_jump_nats: Option<f64>,
        half_life_ticks: u64,
    ) -> Option<RevertEntityOp> {
        self.inner.record_personal_entity_with_half_life_ticks(
            raw_code,
            surface,
            margin_jump_nats,
            half_life_ticks,
        )
    }

    /// O(1) `HotCache` lookup returning `(surface, decayed_delta, confirmations)` sorted by
    /// descending `decayed_delta`.
    pub fn lookup_personal_entities(&self, raw_code: &str) -> Vec<(String, f64, u32)> {
        self.inner.lookup_personal_entities(raw_code)
    }

    pub fn lookup_personal_entities_with_half_life_ticks(
        &self,
        raw_code: &str,
        half_life_ticks: u64,
    ) -> Vec<(String, f64, u32)> {
        self.inner
            .lookup_personal_entities_with_half_life_ticks(raw_code, half_life_ticks)
    }

    pub fn list_personal_entities(&self) -> Vec<PersonalEntityEntry> {
        self.inner
            .list_personal_entities_with_half_life_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    pub fn list_personal_entities_with_half_life_ticks(
        &self,
        half_life_ticks: u64,
    ) -> Vec<PersonalEntityEntry> {
        self.inner
            .list_personal_entities_with_half_life_ticks(half_life_ticks)
    }

    /// Delete matching `code_habits`, `negative_feedback`, `personal_entities`, and `user_bigrams`
    /// entries, bumping `revision` if any rows were deleted.
    pub fn forget_habit(&self, query: &str) -> Result<usize, String> {
        self.inner.forget_habit(query)
    }

    pub fn match_inline_phrases(&self, raw_slice: &str) -> Vec<CustomPhraseEntry> {
        self.inner.match_inline_phrases(raw_slice)
    }

    pub fn list_custom_phrases(&self) -> Vec<CustomPhraseEntry> {
        self.inner.list_custom_phrases()
    }

    pub fn record_commit(&self, spans: &[CommitSpanRecord], full_text: &str) -> CommitUndoOps {
        self.inner.record_commit_with_half_life_ticks(
            spans,
            full_text,
            DEFAULT_HABIT_HALF_LIFE_TICKS,
        )
    }

    pub fn record_commit_with_half_life_ticks(
        &self,
        spans: &[CommitSpanRecord],
        full_text: &str,
        half_life_ticks: u64,
    ) -> CommitUndoOps {
        self.inner
            .record_commit_with_half_life_ticks(spans, full_text, half_life_ticks)
    }

    pub fn revert_commit(&self, ops: &CommitUndoOps) {
        self.inner
            .revert_commit_with_half_life_ticks(ops, DEFAULT_HABIT_HALF_LIFE_TICKS);
    }

    pub fn revert_commit_with_half_life_ticks(&self, ops: &CommitUndoOps, half_life_ticks: u64) {
        self.inner
            .revert_commit_with_half_life_ticks(ops, half_life_ticks);
    }

    pub fn record_negative_feedback(&self, spans: &[(Option<char>, String, String)]) {
        self.inner
            .record_negative_feedback_with_half_life_ticks(spans, DEFAULT_HABIT_HALF_LIFE_TICKS);
    }

    pub fn record_negative_feedback_with_half_life_ticks(
        &self,
        spans: &[(Option<char>, String, String)],
        half_life_ticks: u64,
    ) {
        self.inner
            .record_negative_feedback_with_half_life_ticks(spans, half_life_ticks);
    }

    pub fn record_reverse_lookup(&self, text: &str, assets: &CompanionAssets) {
        self.inner.record_reverse_lookup(text, assets);
    }

    pub fn upsert_phrase(&self, req: UpsertPhraseRequest) -> Result<CustomPhraseEntry, String> {
        self.inner.upsert_phrase(req)
    }

    pub fn delete_phrase(&self, id: i64) -> Result<(), String> {
        self.inner.delete_phrase(id)
    }

    pub fn clear_habits(&self, clear_phrases: bool, clear_notebook: bool) -> Result<(), String> {
        self.inner.clear_habits(clear_phrases, clear_notebook)
    }

    pub fn export_sync_snapshot(&self) -> UserSyncSnapshot {
        self.inner
            .export_sync_snapshot_with_half_life_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    pub fn export_sync_snapshot_with_half_life_ticks(
        &self,
        half_life_ticks: u64,
    ) -> UserSyncSnapshot {
        self.inner
            .export_sync_snapshot_with_half_life_ticks(half_life_ticks)
    }

    pub fn import_sync_snapshot(
        &self,
        snapshot: &UserSyncSnapshot,
    ) -> Result<UserSyncImportReport, String> {
        self.inner
            .import_sync_snapshot_with_half_life_ticks(snapshot, DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    pub fn import_sync_snapshot_with_half_life_ticks(
        &self,
        snapshot: &UserSyncSnapshot,
        half_life_ticks: u64,
    ) -> Result<UserSyncImportReport, String> {
        self.inner
            .import_sync_snapshot_with_half_life_ticks(snapshot, half_life_ticks)
    }

    pub fn summary(&self) -> UserStoreSummary {
        self.inner
            .summary_with_half_life_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    pub fn summary_with_half_life_ticks(&self, half_life_ticks: u64) -> UserStoreSummary {
        self.inner.summary_with_half_life_ticks(half_life_ticks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::companion::expand_macros_at;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn types_are_send_and_sync() {
        assert_send_sync::<CompanionAssets>();
        assert_send_sync::<SmartPunctuator>();
        assert_send_sync::<UserStore>();
    }

    fn unique_temp_db_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id();
        std::env::temp_dir()
            .join(format!("tiger_store_test_{pid}_{tag}_{nanos}"))
            .join("habits.db")
    }

    fn cleanup_temp_db(db_path: &Path) {
        if let Some(dir) = db_path.parent() {
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn wal_persistence_and_starter_phrases_seeding_lifecycle() {
        let mem_store = UserStore::open_in_memory().expect("open in memory");
        let mem_sum = mem_store.summary();
        assert_eq!(mem_sum.db_path, ":memory:");
        assert!(!mem_sum.wal_enabled);
        assert_eq!(mem_sum.custom_phrase_count, 0);
        assert!(mem_store.list_custom_phrases().is_empty());

        let db_path = unique_temp_db_path("wal_seed");
        {
            let store = UserStore::open(&db_path).expect("open file db");
            let sum = store.summary();
            assert!(sum.wal_enabled, "file SQLite DB should enable WAL mode");
            assert_eq!(sum.custom_phrase_count, 4);

            let phrases = store.list_custom_phrases();
            assert!(phrases
                .iter()
                .any(|p| p.code == "/gh" && p.content == "https://github.com/"));
            assert!(phrases
                .iter()
                .any(|p| p.code == "/sig" && p.content == "Best regards,"));
            assert!(phrases
                .iter()
                .any(|p| p.code == "/shrug" && p.content == r"¯\_(ツ)_/¯"));
            assert!(phrases
                .iter()
                .any(|p| p.code == "myime" && p.content == "虎码二三四码混输"));

            let inline = store.match_inline_phrases("myime");
            assert_eq!(inline.len(), 1);
            assert_eq!(inline[0].content, "虎码二三四码混输");
            assert!(store.match_inline_phrases("/gh").is_empty());

            store.record_commit(
                &[CommitSpanRecord {
                    prev_char: Some('水'),
                    raw_code: "uks".to_string(),
                    surface: "汞".to_string(),
                    was_semicolon_locked: true,
                    beaten_top1_surface: None,
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: None,
                }],
                "水汞",
            );

            for p in phrases {
                store.delete_phrase(p.id).expect("delete starter phrase");
            }
            assert_eq!(store.list_custom_phrases().len(), 0);
        }

        {
            let reopened = UserStore::open(&db_path).expect("reopen file db");
            let sum = reopened.summary();
            assert!(sum.wal_enabled);
            assert_eq!(
                sum.custom_phrase_count, 0,
                "deleted starter phrases must not re-seed when meta.seeded_defaults=1"
            );
            assert_eq!(sum.habit_count, 1);
            assert_eq!(sum.bigram_count, 1);

            let ctx_delta = reopened.query_span_delta(Some('水'), "uks", "汞");
            let global_delta = reopened.query_span_delta(None, "uks", "汞");
            assert_eq!(
                global_delta, 0.0,
                "semicolon lock must never write global context, got {global_delta}"
            );
            assert!(
                ctx_delta > 1.2,
                "contextual delta ({ctx_delta}) should carry strong semicolon-lock boost"
            );
            assert!(reopened.query_bigram_bonus('水', '汞') > 0.2);
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn semicolon_lock_candidate_selection_passive_cap_and_backspace_penalty() {
        let store = UserStore::open_in_memory().expect("in-memory store");

        let lock1 = compute_entry_delta(1, 1, 0);
        assert!((lock1 - 1.4556).abs() < 0.01, "lock1={lock1}");

        // Global modality/case overrides cap cleanly at +0.90 without runaway bias.
        for _ in 0..40 {
            store.record_commit(
                &[CommitSpanRecord {
                    prev_char: None,
                    raw_code: "rust".to_string(),
                    surface: "Rust".to_string(),
                    was_semicolon_locked: false,
                    beaten_top1_surface: Some("rust".to_string()),
                    is_active_override: true,
                    is_modality_or_case_override: true,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: None,
                }],
                "Rust",
            );
        }
        let modality_delta = store.query_span_delta(None, "rust", "Rust");
        assert!(
            (modality_delta - 0.90).abs() < 1e-6,
            "global modality/case delta must cap cleanly at 0.90, got {modality_delta}"
        );

        // Candidate #2 single-char CJK selection boosts chosen (`帷`) and penalizes beaten #1 (`维`)
        // contextually ONLY (global single-char order remains untouched).
        store.record_commit(
            &[CommitSpanRecord {
                prev_char: Some('窗'),
                raw_code: "rui".to_string(),
                surface: "帷".to_string(),
                was_semicolon_locked: false,
                beaten_top1_surface: Some("维".to_string()),
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: false,
                margin_jump_nats: None,
            }],
            "窗帷",
        );
        let chosen_d = store.query_span_delta(Some('窗'), "rui", "帷");
        let beaten_d = store.query_span_delta(Some('窗'), "rui", "维");
        assert!(chosen_d > 1.3, "chosen candidate should get contextual boost, got {chosen_d}");
        assert!(
            beaten_d < -0.9,
            "beaten top-1 in context should be suppressed, got {beaten_d}"
        );
        assert_eq!(
            store.query_span_delta(None, "rui", "帷"),
            0.0,
            "single-char CJK override must not pollute global habit"
        );
        assert_eq!(
            store.query_span_delta(None, "rui", "维"),
            0.0,
            "single-char CJK beaten top-1 must not pollute global habit"
        );

        // Backspace negative feedback immediately suppresses unwanted auto-English.
        store.record_commit(
            &[CommitSpanRecord {
                prev_char: None,
                raw_code: "go".to_string(),
                surface: "go".to_string(),
                was_semicolon_locked: false,
                beaten_top1_surface: None,
                is_active_override: true,
                is_modality_or_case_override: true,
                is_standalone_single_cjk: false,
                margin_jump_nats: None,
            }],
            "go",
        );
        assert!(store.query_span_delta(None, "go", "go") > 0.2);
        store.record_negative_feedback(&[(None, "go".to_string(), "go".to_string())]);
        let after_bs = store.query_span_delta(None, "go", "go");
        assert!(
            (after_bs - (-1.8127)).abs() < 0.02,
            "1st backspace should apply ~-1.81 nats, got {after_bs}"
        );

        // Extreme repeated feedback clamps cleanly to [-4.5, +6.0] and bigram bonus caps at 1.4.
        for _ in 0..60 {
            store.record_negative_feedback(&[(Some('在'), "go".to_string(), "go".to_string())]);
            store.record_commit(
                &[CommitSpanRecord {
                    prev_char: Some('窗'),
                    raw_code: "rui".to_string(),
                    surface: "帷".to_string(),
                    was_semicolon_locked: true,
                    beaten_top1_surface: None,
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: None,
                }],
                "窗帷",
            );
        }
        assert_eq!(store.query_span_delta(Some('在'), "go", "go"), -4.5);
        assert_eq!(store.query_span_delta(Some('窗'), "rui", "帷"), 6.0);
        assert_eq!(store.query_bigram_bonus('窗', '帷'), 1.4);

        // Hot-path lookup latency sanity check (10,000 queries well within budget).
        let t0 = Instant::now();
        let mut acc = 0.0;
        for _ in 0..10_000 {
            acc += store.query_span_delta(Some('窗'), "rui", "帷");
            acc += store.query_span_delta(Some('我'), "tupg", "我");
            acc += store.query_bigram_bonus('窗', '帷');
        }
        assert!(acc > 0.0);
        assert!(
            t0.elapsed().as_millis() < 100,
            "30k HotCache lookups should finish in <100ms even in debug build"
        );
    }

    #[test]
    fn custom_phrases_crud_macros_and_clear_habits() {
        let store = UserStore::open_in_memory().expect("in-memory store");

        assert!(store
            .upsert_phrase(UpsertPhraseRequest {
                id: None,
                code: "".to_string(),
                content: "hello".to_string(),
                comment: String::new(),
                sort_order: 1,
                enabled: true,
            })
            .is_err());
        assert!(store
            .upsert_phrase(UpsertPhraseRequest {
                id: None,
                code: "bad code".to_string(),
                content: "hello".to_string(),
                comment: String::new(),
                sort_order: 1,
                enabled: true,
            })
            .is_err());
        assert!(store
            .upsert_phrase(UpsertPhraseRequest {
                id: None,
                code: "ok".to_string(),
                content: "".to_string(),
                comment: String::new(),
                sort_order: 1,
                enabled: true,
            })
            .is_err());

        let p_inline = store
            .upsert_phrase(UpsertPhraseRequest {
                id: None,
                code: "today".to_string(),
                content: "日期:{DATE_ISO}".to_string(),
                comment: "今日日期".to_string(),
                sort_order: 2,
                enabled: true,
            })
            .expect("insert inline phrase");

        let p_slash = store
            .upsert_phrase(UpsertPhraseRequest {
                id: None,
                code: "/mail".to_string(),
                content: "hi@tiger-ime.dev".to_string(),
                comment: "邮箱".to_string(),
                sort_order: 1,
                enabled: true,
            })
            .expect("insert slash phrase");

        let matched = store.match_inline_phrases("today");
        assert_eq!(matched.len(), 1);
        assert!(
            matched[0].content.starts_with("日期:20") && !matched[0].content.contains("{DATE_ISO}"),
            "inline phrase macro should be expanded: {}",
            matched[0].content
        );
        let listed = store.list_custom_phrases();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, p_slash.id);
        assert_eq!(listed[1].content, "日期:{DATE_ISO}");

        let updated = store
            .upsert_phrase(UpsertPhraseRequest {
                id: Some(p_inline.id),
                code: "today".to_string(),
                content: "日期:{DATE_ISO}".to_string(),
                comment: "已禁用".to_string(),
                sort_order: 2,
                enabled: false,
            })
            .expect("disable phrase");
        assert!(!updated.enabled);
        assert!(store.match_inline_phrases("today").is_empty());

        store.delete_phrase(p_slash.id).expect("delete /mail");
        assert_eq!(store.list_custom_phrases().len(), 1);

        let empty_assets = CompanionAssets::empty();
        store.record_reverse_lookup("饕餮饕", &empty_assets);
        store.record_commit(
            &[CommitSpanRecord {
                prev_char: Some('大'),
                raw_code: "dfaq".to_string(),
                surface: "饕".to_string(),
                was_semicolon_locked: true,
                beaten_top1_surface: None,
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: false,
                margin_jump_nats: None,
            }],
            "大饕",
        );
        store.record_personal_entity("dfgj", "饕餮", None);
        store.flush();

        let sum_before = store.summary();
        assert_eq!(sum_before.habit_count, 1);
        assert_eq!(sum_before.personal_entity_count, 1);
        assert_eq!(sum_before.notebook_count, 2);
        let tao_nb = sum_before
            .recent_lookups
            .iter()
            .find(|n| n.ch == "饕")
            .expect("饕 in notebook");
        assert_eq!(tao_nb.lookup_count, 2);

        store
            .clear_habits(false, false)
            .expect("clear habits keeping phrases and notebook");
        let sum_mid = store.summary();
        assert_eq!(sum_mid.habit_count, 0);
        assert_eq!(sum_mid.personal_entity_count, 0);
        assert_eq!(sum_mid.custom_phrase_count, 1);
        assert_eq!(sum_mid.notebook_count, 2);

        store
            .clear_habits(true, true)
            .expect("clear habits, phrases, and notebook");
        let sum_after = store.summary();
        assert_eq!(sum_after.custom_phrase_count, 0);
        assert_eq!(sum_after.notebook_count, 0);
    }

    #[test]
    fn smart_punctuator_numeric_code_exemptions_and_quote_pairing() {
        let mut sp = SmartPunctuator::new();

        assert_eq!(sp.map_punct('a', "", true), None);
        assert_eq!(sp.map_punct('7', "", true), None);
        assert_eq!(sp.map_punct(' ', "", true), None);
        assert_eq!(sp.map_punct('\'', "", true), None);
        assert_eq!(sp.map_punct('`', "", true), None);

        assert_eq!(sp.map_punct('.', "3", true).as_deref(), Some("."));
        assert_eq!(sp.map_punct(':', "12", true).as_deref(), Some(":"));
        assert_eq!(sp.map_punct('.', "圆周率", true).as_deref(), Some("。"));
        assert_eq!(sp.map_punct(':', "时间", true).as_deref(), Some("："));

        assert_eq!(sp.map_punct('_', "snake", true).as_deref(), Some("_"));
        assert_eq!(sp.map_punct('-', "my", true).as_deref(), Some("-"));
        assert_eq!(sp.map_punct('/', "https:", true).as_deref(), Some("/"));
        assert_eq!(sp.map_punct('/', "https:/", true).as_deref(), Some("/"));
        assert_eq!(sp.map_punct('_', "破折号", true).as_deref(), Some("——"));

        assert_eq!(sp.map_punct(',', "你好", true).as_deref(), Some("，"));
        assert_eq!(sp.map_punct('?', "你好", true).as_deref(), Some("？"));
        assert_eq!(sp.map_punct('!', "你好", true).as_deref(), Some("！"));
        assert_eq!(sp.map_punct(';', "你好", true).as_deref(), Some("；"));
        assert_eq!(sp.map_punct('(', "", true).as_deref(), Some("（"));
        assert_eq!(sp.map_punct(')', "", true).as_deref(), Some("）"));
        assert_eq!(sp.map_punct('[', "", true).as_deref(), Some("【"));
        assert_eq!(sp.map_punct(']', "", true).as_deref(), Some("】"));
        assert_eq!(sp.map_punct('<', "", true).as_deref(), Some("《"));
        assert_eq!(sp.map_punct('>', "", true).as_deref(), Some("》"));
        assert_eq!(sp.map_punct('\\', "", true).as_deref(), Some("、"));
        assert_eq!(sp.map_punct('^', "", true).as_deref(), Some("……"));
        assert_eq!(sp.map_punct('$', "", true).as_deref(), Some("￥"));
        assert_eq!(sp.map_punct('~', "", true).as_deref(), Some("～"));

        assert_eq!(sp.map_punct('"', "", true).as_deref(), Some("“"));
        assert!(sp.double_quote_open);
        assert_eq!(sp.map_punct('"', "“你好", true).as_deref(), Some("”"));
        assert!(!sp.double_quote_open);

        assert_eq!(sp.next_paired_single_quote(), "‘");
        assert_eq!(sp.next_paired_single_quote(), "’");

        sp.sync_from_history("他说“还没关引号，且‘单引号也开着");
        assert!(sp.double_quote_open);
        assert!(sp.single_quote_open);
        assert_eq!(sp.map_punct('"', "", true).as_deref(), Some("”"));
        assert_eq!(sp.next_paired_single_quote(), "’");

        assert_eq!(sp.map_punct(',', "你好", false).as_deref(), Some(","));
        assert_eq!(sp.map_punct('.', "你好", false).as_deref(), Some("."));
        assert_eq!(sp.map_punct('"', "你好", false).as_deref(), Some("\""));
    }

    #[test]
    fn macro_expansion_and_builtin_quick_symbols() {
        let ts_leap = 1_709_186_709_i64;
        let expanded = expand_macros_at(
            "{DATE_ISO} | {DATE_CN} | {DATE_COMPACT} | {TIME_HM} | {TIME_HMS} | {DATETIME_ISO} | {WEEKDAY_CN} | {WEEKDAY_ZHOU}",
            ts_leap,
        );
        assert_eq!(
            expanded,
            "2024-02-29 | 2024年02月29日 | 20240229 | 14:05 | 14:05:09 | 2024-02-29 14:05 | 星期四 | 周四"
        );

        let ts_sun = 1_709_425_800_i64;
        assert_eq!(
            expand_macros_at("{DATE_ISO} {WEEKDAY_CN} {WEEKDAY_ZHOU}", ts_sun),
            "2024-03-03 星期日 周日"
        );

        let assets = CompanionAssets::empty();
        assert!(assets.quick_symbol_count() >= 38);
        assert_eq!(assets.lookup_symbols(";a", &[], 4)[0].surface, "！");
        assert_eq!(assets.lookup_symbols(";f", &[], 4)[0].surface, "“");
        assert_eq!(assets.lookup_symbols(";g", &[], 4)[0].surface, "”");
        assert_eq!(assets.lookup_symbols(";z", &[], 4)[0].surface, "|");
        assert_eq!(assets.lookup_symbols(";;", &[], 4)[0].surface, "：");
        assert_eq!(assets.lookup_symbols("/dui", &[], 4)[0].surface, "✅");
        assert_eq!(assets.lookup_symbols("/cuo", &[], 4)[0].surface, "❌");

        let rq = assets.lookup_symbols("/rq", &[], 5);
        assert_eq!(rq.len(), 3);
        assert!(!rq[0].surface.contains('{'));

        let custom = vec![CustomPhraseEntry {
            id: 1,
            code: ";a".to_string(),
            content: "‼".to_string(),
            comment: "自定义双叹号".to_string(),
            sort_order: 1,
            enabled: true,
        }];
        let merged = assets.lookup_symbols(";a", &custom, 4);
        assert_eq!(merged.len(), 2);
        assert!(merged[0].is_custom);
        assert_eq!(merged[0].surface, "‼");
        assert!(!merged[1].is_custom);
        assert_eq!(merged[1].surface, "！");
    }

    #[test]
    fn loads_real_data_dir_pinyin_and_tiger_roots() {
        let data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        assert!(
            data_dir.is_dir(),
            "expected workspace data dir at {}",
            data_dir.display()
        );

        let assets = CompanionAssets::load_from_dir(&data_dir);
        assert!(
            assets.pinyin_entry_count() > 90_000,
            "expected >90k pinyin entries, got {}",
            assets.pinyin_entry_count()
        );
        assert!(
            assets.quick_symbol_count() >= 700,
            "expected >=700 quick symbols, got {}",
            assets.quick_symbol_count()
        );

        assert_eq!(
            assets.format_tiger_annotation("我"),
            "wǒ · tu/tupg · 丿[t] 扌[u] 戈[pg]"
        );
        assert_eq!(assets.format_tiger_annotation("一"), "yī · fi · 一[fi]");

        let taotie_hint = assets.format_tiger_annotation("饕餮");
        assert!(
            taotie_hint.contains("饕[df/dfaq:") && taotie_hint.contains("餮[gj/gjeq:"),
            "unexpected multi-char hint: {taotie_hint}"
        );

        let py_taotie = assets.lookup_pinyin("taotie", 8);
        assert!(!py_taotie.is_empty());
        assert_eq!(py_taotie[0].text, "饕餮");
        assert!(py_taotie[0].tiger_hint.contains("df/dfaq"));

        let py_taotie_sep = assets.lookup_pinyin("tao'tie", 8);
        assert_eq!(py_taotie_sep[0].text, "饕餮");

        let py_xian = assets.lookup_pinyin("xi'an", 8);
        assert!(!py_xian.is_empty());
        assert_eq!(py_xian[0].text.chars().count(), 2);

        let py_huma = assets.lookup_pinyin("huma", 8);
        assert!(py_huma.len() >= 2);
        assert_eq!(py_huma[0].text.chars().count(), 2);
        assert!(py_huma.iter().any(|c| c.text.chars().count() == 1));

        let py_tt = assets.lookup_pinyin("tt", 60);
        assert!(!py_tt.is_empty());
        assert!(py_tt.iter().any(|c| c.text == "饕餮"));

        let store = UserStore::open_in_memory().expect("in-memory store");
        store.record_reverse_lookup("饕餮", &assets);
        let sum = store.summary();
        assert_eq!(sum.notebook_count, 2);
        let tao_entry = sum
            .recent_lookups
            .iter()
            .find(|e| e.ch == "饕")
            .expect("饕 recorded");
        assert_eq!(tao_entry.full_code, "dfaq");
        assert_eq!(tao_entry.short_code, "df");
        assert!(!tao_entry.root_split.is_empty());
    }

    #[test]
    fn paired_negative_feedback_boosts_preferred_penalizes_rejected_and_persists() {
        let db_path = unique_temp_db_path("paired_feedback");
        {
            let store = UserStore::open(&db_path).expect("open db");

            assert_eq!(store.paired_correction_delta("ruix", "维修"), 0.0);
            store.record_paired_correction("ruix", "维修", "维修");
            store.record_paired_correction("", "维修", "帷幕");
            store.record_paired_correction("rui", "维", "帷");
            assert_eq!(store.paired_correction_delta("ruix", "维修"), 0.0);
            assert_eq!(store.paired_correction_delta("rui", "维"), 0.0);
            assert_eq!(store.paired_correction_delta("rui", "帷"), 0.0);

            store.record_paired_correction("ruix", "维修", "帷幕");
            let pref_1 = store.paired_correction_delta("ruix", "帷幕");
            let rej_1 = store.paired_correction_delta("ruix", "维修");
            assert!(
                pref_1 > 0.7 && pref_1 < 1.0,
                "expected ~+0.80 nats for 1st preferred, got {pref_1}"
            );
            assert!(
                rej_1 < -0.8 && rej_1 > -1.1,
                "expected ~-0.94 nats for 1st rejected, got {rej_1}"
            );
            assert_eq!(store.paired_correction_delta("ruix", "唯美"), 0.0);

            for _ in 0..80 {
                store.record_paired_correction("ruix", "维修", "帷幕");
            }
            assert_eq!(store.paired_correction_delta("ruix", "帷幕"), 3.0);
            assert_eq!(store.paired_correction_delta("ruix", "维修"), -3.5);
        }

        {
            let reopened = UserStore::open(&db_path).expect("reopen db");
            assert_eq!(reopened.paired_correction_delta("ruix", "帷幕"), 3.0);
            assert_eq!(reopened.paired_correction_delta("ruix", "维修"), -3.5);

            reopened.clear_habits(false, false).expect("clear habits");
            assert_eq!(reopened.paired_correction_delta("ruix", "帷幕"), 0.0);
            assert_eq!(reopened.paired_correction_delta("ruix", "维修"), 0.0);
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn tigersync_v2_roundtrip_v1_compat_stale_guard_and_idempotent_merge() {
        let store_a = UserStore::open_in_memory().expect("store A");
        store_a.record_commit(
            &[CommitSpanRecord {
                prev_char: Some('水'),
                raw_code: "uks".to_string(),
                surface: "汞".to_string(),
                was_semicolon_locked: true,
                beaten_top1_surface: None,
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: false,
                margin_jump_nats: None,
            }],
            "水汞",
        );
        store_a.record_paired_correction("ruix", "维修", "帷幕");
        store_a.record_personal_entity("muwxgy", "林黛玉", Some(2.4));

        // Advance logical ticks by 1 half-life so export emits pre-decayed effective_weight!
        store_a.advance_commit_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS);

        let snap_a = store_a.export_sync_snapshot();
        assert_eq!(snap_a.version, 2);
        assert!(snap_a.exported_at_secs > 0);
        assert_eq!(snap_a.habits.len(), 1);
        assert!(snap_a.habits[0].effective_weight.unwrap_or(0.0) > 0.0);
        assert_eq!(snap_a.bigrams.len(), 1);
        assert!(snap_a.bigrams[0].effective_weight.unwrap_or(0.0) > 0.0);
        assert_eq!(snap_a.negative_feedback.len(), 1);
        assert!(snap_a.negative_feedback[0].effective_weight.unwrap_or(0.0) > 0.0);
        assert_eq!(snap_a.personal_entities.len(), 1);
        assert!(snap_a.personal_entities[0].effective_weight > 0.0);

        // JSON round-trip (`.tigersync` v2 wire format).
        let json = serde_json::to_string(&snap_a).expect("serialize v2 snapshot");
        let decoded: UserSyncSnapshot =
            serde_json::from_str(&json).expect("deserialize v2 snapshot");
        assert_eq!(decoded, snap_a);

        // Import into store B (at a completely different local commit_tick!) twice -> strictly idempotent.
        let store_b = UserStore::open_in_memory().expect("store B");
        store_b.advance_commit_ticks(42_000);
        let report1 = store_b
            .import_sync_snapshot(&decoded)
            .expect("first import");
        assert_eq!(report1.habits_merged, 1);
        assert_eq!(report1.bigrams_merged, 1);
        assert_eq!(report1.negative_feedback_merged, 1);
        assert_eq!(report1.personal_entities_merged, 1);
        assert_eq!(report1.total_habits, 1);

        let delta_after_1 = store_b.query_span_delta(Some('水'), "uks", "汞");
        let paired_after_1 = store_b.paired_correction_delta("ruix", "帷幕");
        let ent_after_1 = store_b.lookup_personal_entities("muwxgy");
        assert_eq!(ent_after_1.len(), 1);
        assert!(
            (delta_after_1 - store_a.query_span_delta(Some('水'), "uks", "汞")).abs() < 1e-9,
            "re-anchored v2 import must preserve exact pre-decayed weight across tick clocks"
        );

        let snap_b1 = store_b.export_sync_snapshot();
        let report2 = store_b
            .import_sync_snapshot(&decoded)
            .expect("second import");
        assert_eq!(report2.total_habits, 1);
        assert!((store_b.query_span_delta(Some('水'), "uks", "汞") - delta_after_1).abs() < 1e-12);
        assert!((store_b.paired_correction_delta("ruix", "帷幕") - paired_after_1).abs() < 1e-12);
        assert_eq!(store_b.lookup_personal_entities("muwxgy"), ent_after_1);

        let snap_b2 = store_b.export_sync_snapshot();
        assert_eq!(snap_b2.habits, snap_b1.habits);
        assert_eq!(snap_b2.bigrams, snap_b1.bigrams);
        assert_eq!(snap_b2.negative_feedback, snap_b1.negative_feedback);
        assert_eq!(snap_b2.personal_entities, snap_b1.personal_entities);

        // Backwards compatibility: deserialize a pure v1 JSON payload (missing effective_weight & personal_entities).
        let v1_json = r#"{
            "version": 1,
            "exported_at_secs": 1750000000,
            "cleared_before_epoch": 0,
            "habits": [
                {"raw_code": "zh", "context_prev": "", "surface": "虎", "pos_hits": 3, "locked_hits": 1, "neg_hits": 0, "updated_at": 1750000000}
            ],
            "bigrams": [
                {"left_char": "虎", "right_char": "码", "hits": 2, "updated_at": 1750000000}
            ],
            "negative_feedback": []
        }"#;
        let v1_snap: UserSyncSnapshot = serde_json::from_str(v1_json).expect("parse v1 JSON");
        assert_eq!(v1_snap.version, 1);
        assert_eq!(v1_snap.habits[0].effective_weight, None);
        let v1_rep = store_b.import_sync_snapshot(&v1_snap).expect("import v1");
        assert_eq!(v1_rep.habits_merged, 1);
        assert_eq!(v1_rep.bigrams_merged, 1);
        assert!(store_b.query_span_delta(None, "zh", "虎") > 1.5);
        assert!(store_b.query_bigram_bonus('虎', '码') > 0.3);

        // Stale backup guard: if incoming entry is >30 days older than local entry, keep local_decayed.
        let local_before = store_b.query_span_delta(None, "zh", "虎");
        store_b.advance_commit_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS); // halves local "虎" weight
        let decayed_local = store_b.query_span_delta(None, "zh", "虎");
        assert!((decayed_local - local_before * 0.5).abs() < 1e-6);

        let stale_snap = UserSyncSnapshot {
            version: 2,
            exported_at_secs: 1_750_000_000 - 45 * 86_400,
            cleared_before_epoch: 0,
            habits: vec![UserSyncHabit {
                raw_code: "zh".to_string(),
                context_prev: String::new(),
                surface: "虎".to_string(),
                pos_hits: 10,
                locked_hits: 5,
                neg_hits: 0,
                updated_at: 1_750_000_000 - 45 * 86_400, // 45 days older than local 1_750_000_000!
                effective_weight: Some(5.0),
            }],
            bigrams: Vec::new(),
            negative_feedback: Vec::new(),
            personal_entities: Vec::new(),
        };
        store_b
            .import_sync_snapshot(&stale_snap)
            .expect("import stale backup");
        let after_stale = store_b.query_span_delta(None, "zh", "虎");
        assert!(
            (after_stale - decayed_local).abs() < 1e-6,
            "30-day stale backup must not resurrect decayed local habit: got {after_stale} vs {decayed_local}"
        );

        // Reject unsupported snapshot versions.
        let mut bad_snap = decoded;
        bad_snap.version = 99;
        assert!(store_b.import_sync_snapshot(&bad_snap).is_err());
    }

    #[test]
    fn tigersync_tombstone_prevents_resurrection_and_purges_stale_local_rows() {
        let db_path = unique_temp_db_path("tombstone");
        {
            let store = UserStore::open(&db_path).expect("open db");
            store.clear_habits(false, false).expect("clear habits");
            let cleared_ts = store.export_sync_snapshot().cleared_before_epoch;
            assert!(cleared_ts > 0, "clear_habits must record tombstone epoch");

            let stale_ts = cleared_ts.saturating_sub(120);
            let fresh_ts = cleared_ts.saturating_add(10);

            let incoming = UserSyncSnapshot {
                version: 2,
                exported_at_secs: fresh_ts,
                cleared_before_epoch: 0,
                habits: vec![
                    UserSyncHabit {
                        raw_code: "old".to_string(),
                        context_prev: String::new(),
                        surface: "旧".to_string(),
                        pos_hits: 5,
                        locked_hits: 2,
                        neg_hits: 0,
                        updated_at: stale_ts,
                        effective_weight: Some(2.5),
                    },
                    UserSyncHabit {
                        raw_code: "new".to_string(),
                        context_prev: String::new(),
                        surface: "新".to_string(),
                        pos_hits: 3,
                        locked_hits: 1,
                        neg_hits: 0,
                        updated_at: fresh_ts,
                        effective_weight: Some(2.0),
                    },
                ],
                bigrams: vec![UserSyncBigram {
                    left_char: "旧".to_string(),
                    right_char: "词".to_string(),
                    hits: 4,
                    updated_at: stale_ts,
                    effective_weight: Some(0.8),
                }],
                negative_feedback: vec![UserSyncNegativeFeedback {
                    raw_code: "old".to_string(),
                    rejected_surface: "甲".to_string(),
                    preferred_surface: "乙".to_string(),
                    count: 3,
                    updated_at: stale_ts,
                    effective_weight: Some(3.0),
                }],
                personal_entities: vec![
                    UserSyncPersonalEntity {
                        raw_code: "oldent".to_string(),
                        surface: "旧实体".to_string(),
                        effective_weight: 2.2,
                        confirmations: 2,
                        updated_at: stale_ts,
                    },
                    UserSyncPersonalEntity {
                        raw_code: "newent".to_string(),
                        surface: "新实体".to_string(),
                        effective_weight: 2.2,
                        confirmations: 2,
                        updated_at: fresh_ts,
                    },
                ],
            };

            let report = store
                .import_sync_snapshot(&incoming)
                .expect("import with local tombstone");
            assert_eq!(report.habits_merged, 1);
            assert_eq!(report.bigrams_merged, 0);
            assert_eq!(report.negative_feedback_merged, 0);
            assert_eq!(report.personal_entities_merged, 1);
            assert_eq!(report.total_habits, 1);

            assert_eq!(store.query_span_delta(None, "old", "旧"), 0.0);
            assert!(store.query_span_delta(None, "new", "新") > 1.5);
            assert_eq!(store.query_bigram_bonus('旧', '词'), 0.0);
            assert_eq!(store.paired_correction_delta("old", "乙"), 0.0);
            assert!(store.lookup_personal_entities("oldent").is_empty());
            assert_eq!(store.lookup_personal_entities("newent").len(), 1);
        }

        {
            let reopened = UserStore::open(&db_path).expect("reopen db");
            let before = reopened.export_sync_snapshot();
            assert!(before.cleared_before_epoch > 0);
            assert_eq!(before.habits.len(), 1);
            assert_eq!(before.personal_entities.len(), 1);

            let newer_tombstone = before.cleared_before_epoch + 1000;
            let purge_snap = UserSyncSnapshot {
                version: 2,
                exported_at_secs: newer_tombstone,
                cleared_before_epoch: newer_tombstone,
                habits: Vec::new(),
                bigrams: Vec::new(),
                negative_feedback: Vec::new(),
                personal_entities: Vec::new(),
            };

            let report = reopened
                .import_sync_snapshot(&purge_snap)
                .expect("import newer tombstone");
            assert_eq!(report.total_habits, 0);
            assert_eq!(reopened.query_span_delta(None, "new", "新"), 0.0);
            assert!(reopened.lookup_personal_entities("newent").is_empty());
            assert_eq!(
                reopened.export_sync_snapshot().cleared_before_epoch,
                newer_tombstone
            );
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn commit_tick_ema_decay_prevents_resurrection_and_vacation_wipeout() {
        let db_path = unique_temp_db_path("tick_ema");
        {
            let store = UserStore::open(&db_path).expect("open db");
            assert_eq!(store.commit_tick(), 0);

            // Build strong habit (~5.4 nats) at tick 0 via 4 overrides.
            for _ in 0..4 {
                store.record_commit(
                    &[CommitSpanRecord {
                        prev_char: Some('水'),
                        raw_code: "uks".to_string(),
                        surface: "汞".to_string(),
                        was_semicolon_locked: true,
                        beaten_top1_surface: None,
                        is_active_override: true,
                        is_modality_or_case_override: false,
                        is_standalone_single_cjk: false,
                        margin_jump_nats: None,
                    }],
                    "水汞",
                );
            }
            let peak = store.query_span_delta(Some('水'), "uks", "汞");
            assert!((peak - 5.4).abs() < 1e-6, "peak={peak}");

            // Vacation invariance: querying with future wall-clock `now_secs` (+180 days) at tick 0
            // causes ZERO decay wipeout because decay is driven by logical `commit_tick`!
            let future_180d = now_unix_secs() + 180 * 86_400;
            let after_vacation = store.query_span_delta_at(Some('水'), "uks", "汞", future_180d);
            assert!(
                (after_vacation - peak).abs() < 1e-9,
                "wall-clock vacation must not wipe out habits when commit_tick has not advanced"
            );

            // Advance 1 half-life (`10_000` committed sentences) -> exact 50% decay!
            store.advance_commit_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS);
            let half = store.query_span_delta(Some('水'), "uks", "汞");
            assert!((half - peak * 0.5).abs() < 1e-6, "half={half}");

            // `half_life_ticks = 0` disables decay.
            let undecayed =
                store.query_span_delta_with_half_life_ticks(Some('水'), "uks", "汞", 0);
            assert!((undecayed - peak).abs() < 1e-6);

            // Advance 9 more half-lives (total `100_000` ticks -> 0.5^10 < 0.006 nats),
            // then touch ONCE -> Bug 5 regression check: old stale hits MUST NOT resurrect!
            store.advance_commit_ticks(9 * DEFAULT_HABIT_HALF_LIFE_TICKS);
            let nearly_zero = store.query_span_delta(Some('水'), "uks", "汞");
            assert!(nearly_zero < 0.01, "nearly_zero={nearly_zero}");

            store.record_commit(
                &[CommitSpanRecord {
                    prev_char: Some('水'),
                    raw_code: "uks".to_string(),
                    surface: "汞".to_string(),
                    was_semicolon_locked: true,
                    beaten_top1_surface: None,
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: None,
                }],
                "水汞",
            );
            let after_single_touch = store.query_span_delta(Some('水'), "uks", "汞");
            assert!(
                after_single_touch > 1.34 && after_single_touch < 1.37,
                "single touch after 10 half-lives must equal ~1 fresh increment (1.35), NEVER resurrect 5.4: got {after_single_touch}"
            );
        }

        // Verify `commit_tick` and decayed EMA weight persist across SQLite reopen.
        {
            let reopened = UserStore::open(&db_path).expect("reopen db");
            assert_eq!(reopened.commit_tick(), 10 * DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert_eq!(reopened.summary().commit_tick, 10 * DEFAULT_HABIT_HALF_LIFE_TICKS);
            let d = reopened.query_span_delta(Some('水'), "uks", "汞");
            assert!(d > 1.34 && d < 1.37, "persisted EMA delta={d}");
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn margin_driven_jump_personal_entities_forget_habit_and_revert() {
        let db_path = unique_temp_db_path("margin_entities_forget");
        {
            let store = UserStore::open(&db_path).expect("open db");

            // 1. Margin-driven jump (`Some(3.4)`) flips a 3.4-nat tie in 1 turn and rolls back cleanly!
            let ops_jump = store.record_commit(
                &[CommitSpanRecord {
                    prev_char: Some('开'),
                    raw_code: "fa".to_string(),
                    surface: "设".to_string(),
                    was_semicolon_locked: false,
                    beaten_top1_surface: Some("发".to_string()),
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: Some(3.4),
                }],
                "开设",
            );
            let jump_d = store.query_span_delta(Some('开'), "fa", "设");
            assert!(
                jump_d > 4.5,
                "margin_jump_nats=Some(3.4) should boost contextual habit well above 3.4: got {jump_d}"
            );
            store.revert_commit(&ops_jump);
            assert_eq!(store.query_span_delta(Some('开'), "fa", "设"), 0.0);
            assert_eq!(store.query_span_delta(Some('开'), "fa", "发"), 0.0);
            assert_eq!(store.summary().habit_count, 0);

            // 2. Personal multi-char entities (`2..=6` CJK chars validation + O(1) lookup + undo).
            assert!(store.record_personal_entity("w", "我", None).is_none()); // 1 char rejected
            assert!(store
                .record_personal_entity("abcdefg", "一二三四五六七", None)
                .is_none()); // 7 chars rejected
            assert!(store
                .record_personal_entity("rust", "Rust语言", None)
                .is_none()); // non-CJK rejected
            assert!(store
                .record_personal_entity("", "林黛玉", None)
                .is_none()); // empty code rejected

            let ent_op1 = store
                .record_personal_entity("muwxgy", "林黛玉", None)
                .expect("valid 3-char CJK entity");
            let ent_op2 = store
                .record_personal_entity("muwxgy", "林黛玉", Some(2.2))
                .expect("2nd confirmation with margin jump");
            let _ = store
                .record_personal_entity("muwxgy", "木卫一", None)
                .expect("competing entity on same raw_code");

            let hits = store.lookup_personal_entities("muwxgy");
            assert_eq!(hits.len(), 2);
            assert_eq!(hits[0].0, "林黛玉");
            assert_eq!(hits[0].2, 2);
            assert!(hits[0].1 > 5.5);
            assert_eq!(hits[1].0, "木卫一");
            assert_eq!(hits[1].2, 1);

            // Roll back 2nd confirmation via CommitUndoOps.entity_ops -> keeps 1st confirmation!
            let undo_ent2 = CommitUndoOps {
                habit_ops: Vec::new(),
                bigram_ops: Vec::new(),
                entity_ops: vec![ent_op2],
                neg_feedback_ops: Vec::new(),
            };
            store.revert_commit(&undo_ent2);
            let hits_after_undo = store.lookup_personal_entities("muwxgy");
            assert_eq!(hits_after_undo.len(), 2);
            let lin_after = hits_after_undo
                .iter()
                .find(|h| h.0 == "林黛玉")
                .expect("林黛玉 retained with 1 confirmation");
            assert_eq!(lin_after.2, 1);
            assert!((lin_after.1 - ent_op1.weight_delta).abs() < 1e-9);

            // 3. `forget_habit` removes matching code_habits, negative_feedback, and personal_entities.
            store.record_paired_correction("muwxgy", "木卫一", "林黛玉");
            store.record_commit(
                &[CommitSpanRecord {
                    prev_char: Some('看'),
                    raw_code: "muwxgy".to_string(),
                    surface: "林黛玉".to_string(),
                    was_semicolon_locked: true,
                    beaten_top1_surface: None,
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: None,
                }],
                "看林黛玉",
            );
            let rev_before_forget = store.revision();
            let forgotten = store.forget_habit("林黛玉").expect("forget by surface");
            assert_eq!(forgotten, 5); // 1 code_habit + 1 negative_feedback + 1 personal_entity + 2 bigrams (林黛, 黛玉)
            assert!(store.revision() > rev_before_forget);
            assert_eq!(store.query_span_delta(Some('看'), "muwxgy", "林黛玉"), 0.0);
            assert_eq!(store.paired_correction_delta("muwxgy", "林黛玉"), 0.0);
            assert_eq!(store.query_bigram_bonus('林', '黛'), 0.0);
            assert_eq!(store.query_bigram_bonus('黛', '玉'), 0.0);
            assert!(store.query_bigram_bonus('看', '林') > 0.0);
            let remaining_ents = store.lookup_personal_entities("muwxgy");
            assert_eq!(remaining_ents.len(), 1);
            assert_eq!(remaining_ents[0].0, "木卫一");
        }

        // Verify persisted state after reopen.
        {
            let reopened = UserStore::open(&db_path).expect("reopen db");
            assert_eq!(reopened.summary().personal_entity_count, 1);
            assert_eq!(reopened.lookup_personal_entities("muwxgy")[0].0, "木卫一");
            let forgotten2 = reopened.forget_habit("muwxgy").expect("forget by raw_code");
            assert_eq!(forgotten2, 1);
            assert!(reopened.lookup_personal_entities("muwxgy").is_empty());
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn migrates_legacy_pre_v2_sqlite_schema_seamlessly() {
        let db_path = unique_temp_db_path("legacy_migration");
        fs::create_dir_all(db_path.parent().unwrap()).unwrap();
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE code_habits (
                    raw_code TEXT NOT NULL,
                    context_prev TEXT NOT NULL,
                    surface TEXT NOT NULL,
                    pos_hits INTEGER NOT NULL DEFAULT 0,
                    locked_hits INTEGER NOT NULL DEFAULT 0,
                    neg_hits INTEGER NOT NULL DEFAULT 0,
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (raw_code, context_prev, surface)
                );
                CREATE TABLE user_bigrams (
                    left_char TEXT NOT NULL,
                    right_char TEXT NOT NULL,
                    hits INTEGER NOT NULL DEFAULT 0,
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (left_char, right_char)
                );
                CREATE TABLE negative_feedback (
                    raw_code TEXT NOT NULL,
                    rejected_surface TEXT NOT NULL,
                    preferred_surface TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (raw_code, rejected_surface, preferred_surface)
                );
                INSERT INTO code_habits VALUES ('uks', '水', '汞', 2, 1, 0, 1750000000);
                INSERT INTO user_bigrams VALUES ('水', '汞', 3, 1750000000);
                INSERT INTO negative_feedback VALUES ('ruix', '维修', '帷幕', 2, 1750000000);",
            )
            .unwrap();
        }

        {
            let store = UserStore::open(&db_path).expect("migrate legacy db");
            assert!(store.query_span_delta(Some('水'), "uks", "汞") > 1.2);
            assert!(store.query_bigram_bonus('水', '汞') > 0.3);
            assert!(store.paired_correction_delta("ruix", "帷幕") > 1.0);
            store.advance_commit_tick();
            store.flush();
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn zero_passive_reinforcement_and_revision_monotonicity() {
        let store = UserStore::open_in_memory().expect("in-memory store");
        assert_eq!(store.revision(), 1);

        let passive_ops = store.record_commit(
            &[
                CommitSpanRecord {
                    prev_char: Some('窗'),
                    raw_code: "rui".to_string(),
                    surface: "维".to_string(),
                    was_semicolon_locked: false,
                    beaten_top1_surface: None,
                    is_active_override: false,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: None,
                },
                CommitSpanRecord {
                    prev_char: Some('维'),
                    raw_code: "xiu".to_string(),
                    surface: "修".to_string(),
                    was_semicolon_locked: false,
                    beaten_top1_surface: None,
                    is_active_override: false,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: None,
                },
            ],
            "窗维修",
        );
        assert_eq!(passive_ops, CommitUndoOps::default());
        assert_eq!(store.revision(), 1);

        // `advance_commit_tick` advances tick without bumping habit `revision`.
        assert_eq!(store.advance_commit_tick(), 1);
        assert_eq!(store.revision(), 1);

        store.revert_commit(&passive_ops);
        assert_eq!(store.revision(), 1);

        let ops = store.record_commit(
            &[CommitSpanRecord {
                prev_char: Some('窗'),
                raw_code: "rui".to_string(),
                surface: "帷".to_string(),
                was_semicolon_locked: false,
                beaten_top1_surface: Some("维".to_string()),
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: false,
                margin_jump_nats: None,
            }],
            "窗帷",
        );
        assert!(!ops.habit_ops.is_empty());
        assert_eq!(store.revision(), 2);

        store.revert_commit(&ops);
        assert_eq!(store.revision(), 3);

        store.record_negative_feedback(&[(None, "go".to_string(), "go".to_string())]);
        assert_eq!(store.revision(), 4);

        store.record_paired_correction("rui", "维", "帷");
        assert_eq!(store.revision(), 4);
        store.record_paired_correction("go", "构", "go");
        assert_eq!(store.revision(), 5);

        let phrase = store
            .upsert_phrase(UpsertPhraseRequest {
                id: None,
                code: "hi".to_string(),
                content: "你好".to_string(),
                comment: String::new(),
                sort_order: 1,
                enabled: true,
            })
            .expect("upsert");
        assert_eq!(store.revision(), 6);
        store.delete_phrase(phrase.id).expect("delete");
        assert_eq!(store.revision(), 7);

        let snap = store.export_sync_snapshot();
        store.import_sync_snapshot(&snap).expect("import");
        assert_eq!(store.revision(), 8);

        store.clear_habits(false, false).expect("clear");
        assert_eq!(store.revision(), 9);
    }

    #[test]
    fn standalone_single_cjk_protection_and_semicolon_contextual_only() {
        let store = UserStore::open_in_memory().expect("in-memory store");

        let ops_standalone = store.record_commit(
            &[CommitSpanRecord {
                prev_char: None,
                raw_code: "jx".to_string(),
                surface: "您".to_string(),
                was_semicolon_locked: false,
                beaten_top1_surface: Some("你".to_string()),
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: true,
                margin_jump_nats: None,
            }],
            "您",
        );
        assert_eq!(ops_standalone, CommitUndoOps::default());
        assert_eq!(store.revision(), 1);
        assert_eq!(store.query_span_delta(None, "jx", "您"), 0.0);
        assert_eq!(store.query_span_delta(None, "jx", "你"), 0.0);

        let ops_semi_none = store.record_commit(
            &[CommitSpanRecord {
                prev_char: None,
                raw_code: "uks".to_string(),
                surface: "汞".to_string(),
                was_semicolon_locked: true,
                beaten_top1_surface: None,
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: false,
                margin_jump_nats: None,
            }],
            "汞",
        );
        assert_eq!(ops_semi_none, CommitUndoOps::default());
        assert_eq!(store.revision(), 1);

        let ops_semi_ctx = store.record_commit(
            &[CommitSpanRecord {
                prev_char: Some('水'),
                raw_code: "uks".to_string(),
                surface: "汞".to_string(),
                was_semicolon_locked: true,
                beaten_top1_surface: None,
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: false,
                margin_jump_nats: None,
            }],
            "水汞",
        );
        assert_eq!(ops_semi_ctx.habit_ops.len(), 1);
        assert_eq!(ops_semi_ctx.habit_ops[0].context_prev, Some('水'));
        assert_eq!(store.query_span_delta(None, "uks", "汞"), 0.0);
        assert!(store.query_span_delta(Some('水'), "uks", "汞") > 1.2);

        let ops_multi = store.record_commit(
            &[CommitSpanRecord {
                prev_char: Some('窗'),
                raw_code: "ruix".to_string(),
                surface: "帷幕".to_string(),
                was_semicolon_locked: false,
                beaten_top1_surface: Some("维修".to_string()),
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: false,
                margin_jump_nats: None,
            }],
            "窗帷幕",
        );
        assert_eq!(ops_multi.habit_ops.len(), 4);
        assert!(store.query_span_delta(None, "ruix", "帷幕") > 1.4);
        assert!(store.query_span_delta(Some('窗'), "ruix", "帷幕") > 2.5);
        assert!(store.query_span_delta(None, "ruix", "维修") < -1.0);
        assert!(store.query_span_delta(Some('窗'), "ruix", "维修") < -2.0);
    }

    #[test]
    fn paired_correction_single_cjk_guard_vs_multichar_and_cross_track() {
        let store = UserStore::open_in_memory().expect("in-memory store");

        store.record_paired_correction("jx", "你", "您");
        assert_eq!(store.paired_correction_delta("jx", "您"), 0.0);
        assert_eq!(store.paired_correction_delta("jx", "你"), 0.0);
        assert_eq!(store.revision(), 1);

        store.record_paired_correction("ruix", "维修", "帷幕");
        assert!(store.paired_correction_delta("ruix", "帷幕") > 0.7);
        assert!(store.paired_correction_delta("ruix", "维修") < -0.8);
        assert_eq!(store.revision(), 2);

        store.record_paired_correction("go", "构", "go");
        assert!(store.paired_correction_delta("go", "go") > 0.7);
        assert!(store.paired_correction_delta("go", "构") < -0.8);
        assert_eq!(store.revision(), 3);

        store.record_paired_correction("rust", "rust", "Rust");
        assert!(store.paired_correction_delta("rust", "Rust") > 0.7);
        assert!(store.paired_correction_delta("rust", "rust") < -0.8);
        assert_eq!(store.revision(), 4);
    }

    #[test]
    fn user_bigrams_filter_function_chars_and_ignore_unoverridden_full_text() {
        let store = UserStore::open_in_memory().expect("in-memory store");

        let ops = store.record_commit(
            &[
                CommitSpanRecord {
                    prev_char: Some('的'),
                    raw_code: "ruix".to_string(),
                    surface: "帷幕".to_string(),
                    was_semicolon_locked: false,
                    beaten_top1_surface: Some("维修".to_string()),
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: None,
                },
                CommitSpanRecord {
                    prev_char: Some('窗'),
                    raw_code: "uks".to_string(),
                    surface: "汞".to_string(),
                    was_semicolon_locked: true,
                    beaten_top1_surface: None,
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: None,
                },
                CommitSpanRecord {
                    prev_char: Some('水'),
                    raw_code: "de".to_string(),
                    surface: "的".to_string(),
                    was_semicolon_locked: true,
                    beaten_top1_surface: None,
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: None,
                },
            ],
            "今天天气的帷幕窗汞水的",
        );

        let pairs: Vec<(char, char)> = ops
            .bigram_ops
            .iter()
            .map(|b| (b.left_char, b.right_char))
            .collect();
        assert_eq!(pairs, vec![('帷', '幕'), ('窗', '汞')]);
        assert!(store.query_bigram_bonus('帷', '幕') > 0.2);
        assert!(store.query_bigram_bonus('窗', '汞') > 0.2);
        assert_eq!(store.query_bigram_bonus('的', '帷'), 0.0);
        assert_eq!(store.query_bigram_bonus('水', '的'), 0.0);
        assert_eq!(store.query_bigram_bonus('今', '天'), 0.0);
        assert_eq!(store.query_bigram_bonus('天', '气'), 0.0);
    }

    #[test]
    fn revert_commit_rolls_back_in_memory_and_sqlite_persistence() {
        let db_path = unique_temp_db_path("revert_commit");
        {
            let store = UserStore::open(&db_path).expect("open db");

            let ops1 = store.record_commit(
                &[CommitSpanRecord {
                    prev_char: Some('窗'),
                    raw_code: "ruix".to_string(),
                    surface: "帷幕".to_string(),
                    was_semicolon_locked: false,
                    beaten_top1_surface: Some("维修".to_string()),
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: None,
                }],
                "窗帷幕",
            );
            let ctx_after_1 = store.query_span_delta(Some('窗'), "ruix", "帷幕");
            let glob_after_1 = store.query_span_delta(None, "ruix", "帷幕");
            let beaten_after_1 = store.query_span_delta(Some('窗'), "ruix", "维修");
            let bg_after_1 = store.query_bigram_bonus('窗', '帷');

            let ops2 = store.record_commit(
                &[
                    CommitSpanRecord {
                        prev_char: Some('窗'),
                        raw_code: "ruix".to_string(),
                        surface: "帷幕".to_string(),
                        was_semicolon_locked: false,
                        beaten_top1_surface: Some("维修".to_string()),
                        is_active_override: true,
                        is_modality_or_case_override: false,
                        is_standalone_single_cjk: false,
                        margin_jump_nats: Some(2.0),
                    },
                    CommitSpanRecord {
                        prev_char: Some('水'),
                        raw_code: "uks".to_string(),
                        surface: "汞".to_string(),
                        was_semicolon_locked: true,
                        beaten_top1_surface: None,
                        is_active_override: true,
                        is_modality_or_case_override: false,
                        is_standalone_single_cjk: false,
                        margin_jump_nats: None,
                    },
                ],
                "窗帷幕水汞",
            );
            assert!(store.query_span_delta(Some('窗'), "ruix", "帷幕") > ctx_after_1);
            assert!(store.query_span_delta(Some('水'), "uks", "汞") > 1.2);
            assert!(store.query_bigram_bonus('水', '汞') > 0.2);

            store.revert_commit(&ops2);
            assert!((store.query_span_delta(Some('窗'), "ruix", "帷幕") - ctx_after_1).abs() < 1e-6);
            assert!((store.query_span_delta(None, "ruix", "帷幕") - glob_after_1).abs() < 1e-6);
            assert!((store.query_span_delta(Some('窗'), "ruix", "维修") - beaten_after_1).abs() < 1e-6);
            assert!((store.query_bigram_bonus('窗', '帷') - bg_after_1).abs() < 1e-6);
            assert_eq!(store.query_span_delta(Some('水'), "uks", "汞"), 0.0);
            assert_eq!(store.query_bigram_bonus('水', '汞'), 0.0);
            assert_eq!(store.summary().habit_count, 4);
            assert_eq!(store.summary().bigram_count, 2);

            // Explicit flush() guarantees immediate SQLite read-your-writes even before Drop!
            store.flush();
            let reopened_live = UserStore::open(&db_path).expect("reopen concurrently after flush");
            assert!((reopened_live.query_span_delta(Some('窗'), "ruix", "帷幕") - ctx_after_1).abs() < 1e-6);
            drop(reopened_live);

            drop(store);
            let reopened = UserStore::open(&db_path).expect("reopen after partial revert");
            assert!((reopened.query_span_delta(Some('窗'), "ruix", "帷幕") - ctx_after_1).abs() < 1e-6);
            assert!((reopened.query_span_delta(None, "ruix", "帷幕") - glob_after_1).abs() < 1e-6);
            assert_eq!(reopened.query_span_delta(Some('水'), "uks", "汞"), 0.0);
            assert_eq!(reopened.query_bigram_bonus('水', '汞'), 0.0);
            assert_eq!(reopened.summary().habit_count, 4);
            assert_eq!(reopened.summary().bigram_count, 2);

            reopened.revert_commit(&ops1);
            assert_eq!(reopened.summary().habit_count, 0);
            assert_eq!(reopened.summary().bigram_count, 0);
            assert_eq!(reopened.query_span_delta(Some('窗'), "ruix", "帷幕"), 0.0);
            assert_eq!(reopened.query_bigram_bonus('窗', '帷'), 0.0);
        }

        {
            let reopened = UserStore::open(&db_path).expect("reopen after full revert");
            assert_eq!(reopened.summary().habit_count, 0);
            assert_eq!(reopened.summary().bigram_count, 0);
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn async_sqlite_writer_nonblocking_hot_path_and_flush_persistence() {
        let db_path = unique_temp_db_path("async_writer_perf");
        {
            let store = UserStore::open(&db_path).expect("open file db");
            let sample = [CommitSpanRecord {
                prev_char: Some('数'),
                raw_code: "juku".to_string(),
                surface: "据库".to_string(),
                was_semicolon_locked: false,
                beaten_top1_surface: Some("剧酷".to_string()),
                is_active_override: true,
                is_modality_or_case_override: false,
                is_standalone_single_cjk: false,
                margin_jump_nats: Some(1.6),
            }];

            let iterations = 250_u64;
            let t0 = Instant::now();
            for _ in 0..iterations {
                store.record_commit(&sample, "数据库");
                store.advance_commit_tick();
            }
            let _ = store.record_personal_entity("ujku", "数据库", Some(2.0));
            let caller_us = t0.elapsed().as_micros() as f64;
            let per_op_us = caller_us / ((iterations * 2 + 1) as f64);
            assert!(
                per_op_us < 25.0,
                "non-blocking caller-thread enqueue should average well under 25 µs (typically <1 µs in release), got {per_op_us:.2} µs"
            );

            // Immediately readable from HotCache before background SQLite flush completes.
            assert_eq!(store.commit_tick(), iterations);
            assert!(!store.lookup_personal_entities("ujku").is_empty());

            // Explicit flush() commits every queued write deterministically.
            store.flush();
        }

        {
            let reopened = UserStore::open(&db_path).expect("reopen after async writer burst");
            assert_eq!(reopened.commit_tick(), 250);
            assert!(reopened.query_span_delta(Some('数'), "juku", "据库") > 4.0);
            let ents = reopened.lookup_personal_entities("ujku");
            assert_eq!(ents.len(), 1);
            assert_eq!(ents[0].0, "数据库");
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn decode_config_and_pack_info_serde_defaults() {
        use tiger_types::{DecodeConfig, PackInfo};

        let def = DecodeConfig::default();
        assert_eq!(def.habit_half_life_ticks, 10_000);
        assert!(def.enabled_packs.is_empty());

        // Legacy config JSON with `habit_half_life_days` and missing `enabled_packs` / `habit_half_life_ticks`
        // deserializes cleanly with defaults.
        let mut val = serde_json::to_value(&def).expect("to_value");
        if let Some(obj) = val.as_object_mut() {
            obj.remove("habit_half_life_ticks");
            obj.remove("enabled_packs");
            obj.insert("habit_half_life_days".to_string(), serde_json::json!(45.0));
        }
        let migrated: DecodeConfig = serde_json::from_value(val).expect("deserialize legacy config");
        assert_eq!(migrated.habit_half_life_ticks, 10_000);
        assert!(migrated.enabled_packs.is_empty());

        let pack = PackInfo {
            id: "developer".to_string(),
            name: "Developer Pack".to_string(),
            description: "Tech & programming lexicon".to_string(),
            version: "1.0.0".to_string(),
            en_word_count: 1200,
            zh_phrase_count: 350,
            enabled: true,
        };
        let pack_json = serde_json::to_string(&pack).expect("serialize PackInfo");
        let pack_rt: PackInfo = serde_json::from_str(&pack_json).expect("deserialize PackInfo");
        assert_eq!(pack_rt, pack);
    }

    #[test]
    fn revert_commit_rolls_back_neg_feedback_ops_in_memory_and_sqlite() {
        let db_path = unique_temp_db_path("revert_neg_feedback");
        {
            let store = UserStore::open(&db_path).expect("open db");

            let op1 = store
                .record_paired_correction("ruix", "维修", "帷幕")
                .expect("1st paired correction undo op");
            assert_eq!(op1.count_delta, 1);
            assert!((op1.weight_delta - 1.0).abs() < 1e-9);
            let pref_after_1 = store.paired_correction_delta("ruix", "帷幕");
            let rej_after_1 = store.paired_correction_delta("ruix", "维修");

            let op2 = store
                .record_paired_correction("ruix", "维修", "帷幕")
                .expect("2nd paired correction undo op");
            assert!(store.paired_correction_delta("ruix", "帷幕") > pref_after_1);

            let undo2 = CommitUndoOps {
                neg_feedback_ops: vec![op2],
                ..CommitUndoOps::default()
            };
            assert!(!undo2.is_empty());
            store.revert_commit(&undo2);
            assert!((store.paired_correction_delta("ruix", "帷幕") - pref_after_1).abs() < 1e-9);
            assert!((store.paired_correction_delta("ruix", "维修") - rej_after_1).abs() < 1e-9);
            store.flush();
        }

        {
            let reopened = UserStore::open(&db_path).expect("reopen after partial neg revert");
            let pref_1 = reopened.paired_correction_delta("ruix", "帷幕");
            assert!(pref_1 > 0.7 && pref_1 < 1.0, "expected 1-count pref, got {pref_1}");

            let undo1 = CommitUndoOps {
                neg_feedback_ops: vec![RevertNegFeedbackOp {
                    raw_code: "ruix".to_string(),
                    rejected_surface: "维修".to_string(),
                    preferred_surface: "帷幕".to_string(),
                    weight_delta: 1.0,
                    count_delta: 1,
                }],
                ..CommitUndoOps::default()
            };
            reopened.revert_commit(&undo1);
            assert_eq!(reopened.paired_correction_delta("ruix", "帷幕"), 0.0);
            assert_eq!(reopened.paired_correction_delta("ruix", "维修"), 0.0);
            reopened.flush();
        }

        {
            let reopened = UserStore::open(&db_path).expect("reopen after full neg revert");
            assert_eq!(reopened.paired_correction_delta("ruix", "帷幕"), 0.0);
            assert_eq!(reopened.paired_correction_delta("ruix", "维修"), 0.0);
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn half_life_ticks_zero_disables_decay_across_all_write_revert_export_summary_paths() {
        let store = UserStore::open_in_memory().expect("in-memory store");

        let span = [CommitSpanRecord {
            prev_char: Some('水'),
            raw_code: "uks".to_string(),
            surface: "汞".to_string(),
            was_semicolon_locked: true,
            beaten_top1_surface: None,
            is_active_override: true,
            is_modality_or_case_override: false,
            is_standalone_single_cjk: false,
            margin_jump_nats: None,
        }];
        let _ops1 = store.record_commit_with_half_life_ticks(&span, "水汞", 0);
        let _nf1 = store
            .record_paired_correction_with_half_life_ticks("ruix", "维修", "帷幕", 0)
            .expect("nf1");
        let _ent1 = store
            .record_personal_entity_with_half_life_ticks("muwxgy", "林黛玉", None, 0)
            .expect("ent1");

        let h1 = store.query_span_delta_with_half_life_ticks(Some('水'), "uks", "汞", 0);
        let bg1 = store.query_bigram_bonus_with_half_life_ticks('水', '汞', 0);
        let nf_d1 = store.paired_correction_delta_with_half_life_ticks("ruix", "帷幕", 0);
        let ent_w1 = store.lookup_personal_entities_with_half_life_ticks("muwxgy", 0)[0].1;

        // Advance 5x default half-life (50_000 ticks).
        store.advance_commit_ticks(5 * DEFAULT_HABIT_HALF_LIFE_TICKS);

        // With half_life_ticks == 0, writes MUST NOT decay old weight before adding delta_w.
        let ops2 = store.record_commit_with_half_life_ticks(&span, "水汞", 0);
        let nf2 = store
            .record_paired_correction_with_half_life_ticks("ruix", "维修", "帷幕", 0)
            .expect("nf2");
        let ent2 = store
            .record_personal_entity_with_half_life_ticks("muwxgy", "林黛玉", None, 0)
            .expect("ent2");

        let h2 = store.query_span_delta_with_half_life_ticks(Some('水'), "uks", "汞", 0);
        let bg2 = store.query_bigram_bonus_with_half_life_ticks('水', '汞', 0);
        let ent_w2 = store.lookup_personal_entities_with_half_life_ticks("muwxgy", 0)[0].1;

        assert!(
            (h2 - 2.0 * h1).abs() < 1e-9,
            "half_life_ticks=0 must not decay habit on write: h1={h1}, h2={h2}"
        );
        assert!(
            (bg2 - 2.0 * bg1).abs() < 1e-9,
            "half_life_ticks=0 must not decay bigram on write: bg1={bg1}, bg2={bg2}"
        );
        assert!(
            (ent_w2 - 2.0 * ent_w1).abs() < 1e-9,
            "half_life_ticks=0 must not decay entity on write: ent_w1={ent_w1}, ent_w2={ent_w2}"
        );
        assert!((nf2.weight_delta - 1.0).abs() < 1e-9);

        // Export & summary with half_life_ticks=0 vs default half-life after further tick advance.
        store.advance_commit_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS);
        let snap_no_decay = store.export_sync_snapshot_with_half_life_ticks(0);
        let snap_default = store.export_sync_snapshot();
        assert!(
            (snap_no_decay.habits[0].effective_weight.unwrap() - h2).abs() < 1e-9,
            "export_sync_snapshot_with_half_life_ticks(0) must preserve full weight"
        );
        assert!(
            (snap_default.habits[0].effective_weight.unwrap() - h2 * 0.5).abs() < 1e-9,
            "default export_sync_snapshot must decay by 50% after 1 half-life"
        );

        let sum_no_decay = store.summary_with_half_life_ticks(0);
        let sum_default = store.summary();
        assert!((sum_no_decay.top_habits[0].net_delta - h2).abs() < 1e-9);
        assert!((sum_default.top_habits[0].net_delta - h2 * 0.5).abs() < 1e-9);

        // Revert 2nd writes with half_life_ticks=0 -> exact restoration to 1st undecayed weights!
        let mut combined_undo = ops2;
        combined_undo.entity_ops.push(ent2);
        combined_undo.neg_feedback_ops.push(nf2);
        store.revert_commit_with_half_life_ticks(&combined_undo, 0);

        assert!(
            (store.query_span_delta_with_half_life_ticks(Some('水'), "uks", "汞", 0) - h1).abs()
                < 1e-9
        );
        assert!(
            (store.query_bigram_bonus_with_half_life_ticks('水', '汞', 0) - bg1).abs() < 1e-9
        );
        assert!(
            (store.paired_correction_delta_with_half_life_ticks("ruix", "帷幕", 0) - nf_d1).abs()
                < 1e-9
        );
        assert!(
            (store.lookup_personal_entities_with_half_life_ticks("muwxgy", 0)[0].1 - ent_w1).abs()
                < 1e-9
        );
    }

    #[test]
    fn crdt_v2_commutativity_associativity_stale_guard_and_signed_habits() {
        let base_ts: u64 = 1_760_000_000;
        let stale_ts: u64 = base_ts - 45 * 86_400; // 45 days older (> 30d stale guard)
        let newer_ts: u64 = base_ts + 300;

        let make_snap = |habits, bigrams, negs, ents| UserSyncSnapshot {
            version: 2,
            exported_at_secs: newer_ts,
            cleared_before_epoch: 0,
            habits,
            bigrams,
            negative_feedback: negs,
            personal_entities: ents,
        };

        // Store A has:
        // 1. Fresh decayed positive habit (base_ts, w=+1.2, pos=2, lock=1)
        // 2. Negative-only habit (base_ts, w=-2.1, neg=2)
        // 3. Positive habit that opposes B's newer negative habit (base_ts, w=+2.5, pos=3, lock=1)
        // 4. Opposing-sign tie at identical timestamp (base_ts, w=+1.5, pos=2, lock=1)
        // 5. Fresh bigram (base_ts, w=0.5, hits=2)
        let snap_a_in = make_snap(
            vec![
                UserSyncHabit {
                    raw_code: "stale_case".to_string(),
                    context_prev: "水".to_string(),
                    surface: "汞".to_string(),
                    pos_hits: 2,
                    locked_hits: 1,
                    neg_hits: 0,
                    updated_at: base_ts,
                    effective_weight: Some(1.2),
                },
                UserSyncHabit {
                    raw_code: "neg_both".to_string(),
                    context_prev: String::new(),
                    surface: "go".to_string(),
                    pos_hits: 0,
                    locked_hits: 0,
                    neg_hits: 2,
                    updated_at: base_ts,
                    effective_weight: Some(-2.1),
                },
                UserSyncHabit {
                    raw_code: "opp_lww".to_string(),
                    context_prev: "窗".to_string(),
                    surface: "维".to_string(),
                    pos_hits: 3,
                    locked_hits: 1,
                    neg_hits: 0,
                    updated_at: base_ts,
                    effective_weight: Some(2.5),
                },
                UserSyncHabit {
                    raw_code: "opp_tie".to_string(),
                    context_prev: "开".to_string(),
                    surface: "发".to_string(),
                    pos_hits: 2,
                    locked_hits: 1,
                    neg_hits: 0,
                    updated_at: base_ts,
                    effective_weight: Some(1.5),
                },
            ],
            vec![UserSyncBigram {
                left_char: "水".to_string(),
                right_char: "汞".to_string(),
                hits: 2,
                updated_at: base_ts,
                effective_weight: Some(0.5),
            }],
            vec![UserSyncNegativeFeedback {
                raw_code: "ruix".to_string(),
                rejected_surface: "维修".to_string(),
                preferred_surface: "帷幕".to_string(),
                count: 2,
                updated_at: base_ts,
                effective_weight: Some(2.0),
            }],
            vec![UserSyncPersonalEntity {
                raw_code: "muwxgy".to_string(),
                surface: "林黛玉".to_string(),
                effective_weight: 2.0,
                confirmations: 2,
                updated_at: base_ts,
            }],
        );

        // Store B has:
        // 1. Stale backup (45 days older, higher weight +5.0 & pos=15, lock=7 -> must be ignored in BOTH directions!)
        // 2. Stronger negative habit (newer_ts, w=-3.2, neg=4)
        // 3. Newer negative habit opposing A's positive (newer_ts, w=-1.9, neg=2 -> wins LWW in BOTH directions!)
        // 4. Opposing-sign tie at identical timestamp (base_ts, w=-2.4, neg=3 -> deterministic symmetric winner!)
        // 5. Stale bigram (45 days older, higher hits=99, w=1.4 -> must NOT pollute hits!)
        let snap_b_in = make_snap(
            vec![
                UserSyncHabit {
                    raw_code: "stale_case".to_string(),
                    context_prev: "水".to_string(),
                    surface: "汞".to_string(),
                    pos_hits: 15,
                    locked_hits: 7,
                    neg_hits: 0,
                    updated_at: stale_ts,
                    effective_weight: Some(5.0),
                },
                UserSyncHabit {
                    raw_code: "neg_both".to_string(),
                    context_prev: String::new(),
                    surface: "go".to_string(),
                    pos_hits: 0,
                    locked_hits: 0,
                    neg_hits: 4,
                    updated_at: newer_ts,
                    effective_weight: Some(-3.2),
                },
                UserSyncHabit {
                    raw_code: "opp_lww".to_string(),
                    context_prev: "窗".to_string(),
                    surface: "维".to_string(),
                    pos_hits: 0,
                    locked_hits: 0,
                    neg_hits: 2,
                    updated_at: newer_ts,
                    effective_weight: Some(-1.9),
                },
                UserSyncHabit {
                    raw_code: "opp_tie".to_string(),
                    context_prev: "开".to_string(),
                    surface: "发".to_string(),
                    pos_hits: 0,
                    locked_hits: 0,
                    neg_hits: 3,
                    updated_at: base_ts,
                    effective_weight: Some(-2.4),
                },
            ],
            vec![UserSyncBigram {
                left_char: "水".to_string(),
                right_char: "汞".to_string(),
                hits: 99,
                updated_at: stale_ts,
                effective_weight: Some(1.4),
            }],
            vec![UserSyncNegativeFeedback {
                raw_code: "ruix".to_string(),
                rejected_surface: "维修".to_string(),
                preferred_surface: "帷幕".to_string(),
                count: 50,
                updated_at: stale_ts,
                effective_weight: Some(50.0),
            }],
            vec![UserSyncPersonalEntity {
                raw_code: "muwxgy".to_string(),
                surface: "林黛玉".to_string(),
                effective_weight: 6.0,
                confirmations: 40,
                updated_at: stale_ts,
            }],
        );

        let store_ab = UserStore::open_in_memory().expect("store AB");
        store_ab.import_sync_snapshot(&snap_a_in).unwrap();
        let exported_a = store_ab.export_sync_snapshot();
        // Negative-only habit MUST be exported!
        assert!(
            exported_a
                .habits
                .iter()
                .any(|h| h.raw_code == "neg_both" && h.effective_weight == Some(-2.1)),
            "export_sync_snapshot must export negative habits"
        );

        let store_ba = UserStore::open_in_memory().expect("store BA");
        store_ba.import_sync_snapshot(&snap_b_in).unwrap();
        let exported_b = store_ba.export_sync_snapshot();

        // Commutativity: A.import(B) == B.import(A)
        store_ab.import_sync_snapshot(&exported_b).unwrap();
        store_ba.import_sync_snapshot(&exported_a).unwrap();

        let final_ab = store_ab.export_sync_snapshot();
        let final_ba = store_ba.export_sync_snapshot();

        assert_eq!(final_ab.habits, final_ba.habits, "habits merge must be commutative");
        assert_eq!(final_ab.bigrams, final_ba.bigrams, "bigrams merge must be commutative");
        assert_eq!(
            final_ab.negative_feedback, final_ba.negative_feedback,
            "negative_feedback merge must be commutative"
        );
        assert_eq!(
            final_ab.personal_entities, final_ba.personal_entities,
            "personal_entities merge must be commutative"
        );

        // Check freshness-gated counter merges (stale entries did NOT pollute counters!)
        let stale_h = final_ab
            .habits
            .iter()
            .find(|h| h.raw_code == "stale_case")
            .unwrap();
        assert_eq!(stale_h.pos_hits, 2);
        assert_eq!(stale_h.locked_hits, 1);
        assert!((stale_h.effective_weight.unwrap() - 1.2).abs() < 1e-9);
        assert_eq!(final_ab.bigrams[0].hits, 2);
        assert_eq!(final_ab.negative_feedback[0].count, 2);
        assert_eq!(final_ab.personal_entities[0].confirmations, 2);

        // Check signed weight reconciliation:
        let neg_both = final_ab
            .habits
            .iter()
            .find(|h| h.raw_code == "neg_both")
            .unwrap();
        assert!((neg_both.effective_weight.unwrap() - (-3.2)).abs() < 1e-9);
        assert_eq!(neg_both.neg_hits, 4);

        let opp_lww = final_ab
            .habits
            .iter()
            .find(|h| h.raw_code == "opp_lww")
            .unwrap();
        assert!((opp_lww.effective_weight.unwrap() - (-1.9)).abs() < 1e-9);
        assert_eq!(opp_lww.pos_hits, 0);
        assert_eq!(opp_lww.neg_hits, 2);

        let opp_tie = final_ab
            .habits
            .iter()
            .find(|h| h.raw_code == "opp_tie")
            .unwrap();
        assert!((opp_tie.effective_weight.unwrap() - (-2.4)).abs() < 1e-9);

        // Associativity check: (A ⊔ B) ⊔ C == A ⊔ (B ⊔ C)
        let snap_c = make_snap(
            vec![
                UserSyncHabit {
                    raw_code: "neg_both".to_string(),
                    context_prev: String::new(),
                    surface: "go".to_string(),
                    pos_hits: 0,
                    locked_hits: 0,
                    neg_hits: 6,
                    updated_at: newer_ts + 10,
                    effective_weight: Some(-4.0),
                },
                UserSyncHabit {
                    raw_code: "opp_lww".to_string(),
                    context_prev: "窗".to_string(),
                    surface: "维".to_string(),
                    pos_hits: 5,
                    locked_hits: 2,
                    neg_hits: 0,
                    updated_at: newer_ts + 20,
                    effective_weight: Some(3.1),
                },
            ],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let left_assoc = UserStore::open_in_memory().unwrap();
        left_assoc.import_sync_snapshot(&final_ab).unwrap();
        left_assoc.import_sync_snapshot(&snap_c).unwrap();

        let bc_store = UserStore::open_in_memory().unwrap();
        bc_store.import_sync_snapshot(&exported_b).unwrap();
        bc_store.import_sync_snapshot(&snap_c).unwrap();
        let snap_bc = bc_store.export_sync_snapshot();

        let right_assoc = UserStore::open_in_memory().unwrap();
        right_assoc.import_sync_snapshot(&exported_a).unwrap();
        right_assoc.import_sync_snapshot(&snap_bc).unwrap();

        assert_eq!(
            left_assoc.export_sync_snapshot().habits,
            right_assoc.export_sync_snapshot().habits,
            "CRDT merge must be associative"
        );
    }

    #[test]
    fn forget_habit_purges_user_bigrams_single_and_multichar() {
        let db_path = unique_temp_db_path("forget_bigrams");
        {
            let store = UserStore::open(&db_path).expect("open db");
            store.record_commit(
                &[
                    CommitSpanRecord {
                        prev_char: Some('看'),
                        raw_code: "muwxgy".to_string(),
                        surface: "林黛玉".to_string(),
                        was_semicolon_locked: true,
                        beaten_top1_surface: None,
                        is_active_override: true,
                        is_modality_or_case_override: false,
                        is_standalone_single_cjk: false,
                        margin_jump_nats: None,
                    },
                    CommitSpanRecord {
                        prev_char: Some('水'),
                        raw_code: "uks".to_string(),
                        surface: "汞".to_string(),
                        was_semicolon_locked: true,
                        beaten_top1_surface: None,
                        is_active_override: true,
                        is_modality_or_case_override: false,
                        is_standalone_single_cjk: false,
                        margin_jump_nats: None,
                    },
                ],
                "看林黛玉水汞",
            );
            assert!(store.query_bigram_bonus('看', '林') > 0.0);
            assert!(store.query_bigram_bonus('林', '黛') > 0.0);
            assert!(store.query_bigram_bonus('黛', '玉') > 0.0);
            assert!(store.query_bigram_bonus('水', '汞') > 0.0);

            // Multi-char CJK query deletes consecutive pairs (林,黛) and (黛,玉), keeps (看,林) and (水,汞).
            store.forget_habit("林黛玉").expect("forget multi-char");
            assert_eq!(store.query_bigram_bonus('林', '黛'), 0.0);
            assert_eq!(store.query_bigram_bonus('黛', '玉'), 0.0);
            assert!(store.query_bigram_bonus('看', '林') > 0.0);
            assert!(store.query_bigram_bonus('水', '汞') > 0.0);

            // Single-char CJK query deletes any bigram where left_char == c || right_char == c.
            let del_single = store.forget_habit("林").expect("forget single char");
            assert_eq!(del_single, 1);
            assert_eq!(store.query_bigram_bonus('看', '林'), 0.0);
            assert!(store.query_bigram_bonus('水', '汞') > 0.0);
        }

        {
            let reopened = UserStore::open(&db_path).expect("reopen db");
            assert_eq!(reopened.query_bigram_bonus('林', '黛'), 0.0);
            assert_eq!(reopened.query_bigram_bonus('黛', '玉'), 0.0);
            assert_eq!(reopened.query_bigram_bonus('看', '林'), 0.0);
            assert!(reopened.query_bigram_bonus('水', '汞') > 0.0);
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn apply_revert_commit_coalesces_duplicate_habit_keys_without_premature_deletion() {
        let db_path = unique_temp_db_path("coalesce_revert");
        {
            let store = UserStore::open(&db_path).expect("open db");

            // Establish an initial negative habit on (Some('开'), "fa", "发") at -1.05.
            store.record_commit(
                &[CommitSpanRecord {
                    prev_char: Some('开'),
                    raw_code: "fa".to_string(),
                    surface: "设".to_string(),
                    was_semicolon_locked: false,
                    beaten_top1_surface: Some("发".to_string()),
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: None,
                }],
                "开设",
            );
            let orig_neg = store.query_span_delta(Some('开'), "fa", "发");
            assert!((orig_neg - (-1.05)).abs() < 1e-9, "orig_neg={orig_neg}");

            // Now commit a sentence with TWO spans touching the same key `(Some('开'), "fa", "发")`:
            // First span adds +1.05 (intermediate weight hits 0.0!), second span adds +1.35 -> +1.35.
            let ops2 = store.record_commit(
                &[
                    CommitSpanRecord {
                        prev_char: Some('开'),
                        raw_code: "fa".to_string(),
                        surface: "发".to_string(),
                        was_semicolon_locked: true,
                        beaten_top1_surface: None,
                        is_active_override: true,
                        is_modality_or_case_override: false,
                        is_standalone_single_cjk: false,
                        margin_jump_nats: None,
                    },
                    CommitSpanRecord {
                        prev_char: Some('开'),
                        raw_code: "fa".to_string(),
                        surface: "发".to_string(),
                        was_semicolon_locked: true,
                        beaten_top1_surface: None,
                        is_active_override: true,
                        is_modality_or_case_override: false,
                        is_standalone_single_cjk: false,
                        margin_jump_nats: None,
                    },
                ],
                "开发开发",
            );
            assert_eq!(ops2.habit_ops.len(), 2);

            // Also test the exact intermediate-zero case: adjust ops to mimic intermediate weight=0.0
            // after first undo op, ensuring coalescing prevents mid-loop deletion.
            store.revert_commit(&ops2);
            let restored = store.query_span_delta(Some('开'), "fa", "发");
            assert!(
                (restored - orig_neg).abs() < 1e-9,
                "coalesced revert must restore original negative habit {orig_neg}, got {restored}"
            );

            // Explicit intermediate-zero synthetic undo test:
            // Current slot is -1.05 (neg=1). Apply +1.05 (pos=1 -> 0.0) and +2.0 (pos=1 -> +2.0),
            // then revert both ops together in one CommitUndoOps.
            let ops3 = CommitUndoOps {
                habit_ops: vec![
                    RevertSpanOp {
                        raw_code: "fa".to_string(),
                        context_prev: Some('开'),
                        surface: "发".to_string(),
                        pos_delta: 1,
                        locked_delta: 0,
                        neg_delta: 0,
                        weight_delta: 1.05,
                    },
                    RevertSpanOp {
                        raw_code: "fa".to_string(),
                        context_prev: Some('开'),
                        surface: "发".to_string(),
                        pos_delta: 1,
                        locked_delta: 1,
                        neg_delta: 0,
                        weight_delta: 2.0,
                    },
                ],
                ..CommitUndoOps::default()
            };
            // Put slot at weight=+2.0 (pos=2, lock=1, neg=1) via two overrides first:
            store.record_commit(
                &[
                    CommitSpanRecord {
                        prev_char: Some('开'),
                        raw_code: "fa".to_string(),
                        surface: "发".to_string(),
                        was_semicolon_locked: true,
                        beaten_top1_surface: None,
                        is_active_override: true,
                        is_modality_or_case_override: false,
                        is_standalone_single_cjk: false,
                        margin_jump_nats: Some(1.7), // +3.05 total -> reaches +2.00 from -1.05!
                    },
                ],
                "开发",
            );
            assert!((store.query_span_delta(Some('开'), "fa", "发") - 2.0).abs() < 1e-6);
            // Reverting ops3 without coalescing would subtract 2.0 first -> hit 0.0 -> DELETE slot!
            // With coalescing, net weight_delta = +3.05 -> 2.0 - 3.05 = -1.05 restored!
            store.revert_commit(&ops3);
            let after_coalesced = store.query_span_delta(Some('开'), "fa", "发");
            assert!(
                (after_coalesced - (-1.05)).abs() < 1e-6,
                "expected coalesced restore to -1.05 instead of premature deletion, got {after_coalesced}"
            );
            store.flush();
        }

        {
            let reopened = UserStore::open(&db_path).expect("reopen after coalesced revert");
            assert!((reopened.query_span_delta(Some('开'), "fa", "发") - (-1.05)).abs() < 1e-6);
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn schema_v2_prevents_zombie_resurrection_on_reopen() {
        let db_path = unique_temp_db_path("no_zombie_resurrection");
        {
            let store = UserStore::open(&db_path).expect("init v2 db");
            store.flush();
        }

        // Verify schema_version='2' was written and insert decayed 0.0 rows with non-zero hit counts.
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            let ver: String = conn
                .query_row(
                    "SELECT value FROM store_meta WHERE key = 'schema_version'",
                    [],
                    |r| r.get(0),
                )
                .expect("schema_version must be persisted");
            assert_eq!(ver, "2");

            conn.execute_batch(
                "INSERT INTO code_habits VALUES ('uks', '水', '汞', 5, 2, 0, 0.0, 100, 1750000000);
                 INSERT INTO user_bigrams VALUES ('水', '汞', 5, 0.0, 100, 1750000000);
                 INSERT INTO negative_feedback VALUES ('ruix', '维修', '帷幕', 5, 0.0, 100, 1750000000);",
            )
            .unwrap();
        }

        {
            let reopened = UserStore::open(&db_path).expect("reopen v2 db");
            assert_eq!(
                reopened.query_span_delta(Some('水'), "uks", "汞"),
                0.0,
                "v2 DB must never resurrect weight=0.0 code_habits row from legacy hit counts"
            );
            assert_eq!(
                reopened.query_bigram_bonus('水', '汞'),
                0.0,
                "v2 DB must never resurrect weight=0.0 user_bigrams row from legacy hits"
            );
            assert_eq!(
                reopened.paired_correction_delta("ruix", "帷幕"),
                0.0,
                "v2 DB must never resurrect weight=0.0 negative_feedback row from legacy count"
            );
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn p2_guards_modality_cap_clear_boundary_tick_saturation_single_cjk_neg_and_multichar_ctx() {
        let db_path = unique_temp_db_path("p2_guards");
        {
            let store = UserStore::open(&db_path).expect("open db");

            // 1. Global modality cap (0.90) holds even when `neg_hits >= 1`.
            store.record_negative_feedback(&[(None, "rust".to_string(), "Rust".to_string())]);
            for _ in 0..25 {
                store.record_commit(
                    &[CommitSpanRecord {
                        prev_char: None,
                        raw_code: "rust".to_string(),
                        surface: "Rust".to_string(),
                        was_semicolon_locked: false,
                        beaten_top1_surface: None,
                        is_active_override: true,
                        is_modality_or_case_override: true,
                        is_standalone_single_cjk: false,
                        margin_jump_nats: None,
                    }],
                    "Rust",
                );
            }
            let cap_d = store.query_span_delta(None, "rust", "Rust");
            assert!(
                (cap_d - MAX_MODALITY_GLOBAL_DELTA).abs() < 1e-6,
                "global modality habit must stay capped at 0.90 even with neg_hits >= 1, got {cap_d}"
            );

            // 2. `apply_negative_feedback` skips global `context_prev = None` on single-CJK chars.
            store.record_negative_feedback(&[
                (None, "jx".to_string(), "你".to_string()),
                (Some('窗'), "rui".to_string(), "维".to_string()),
            ]);
            assert_eq!(store.query_span_delta(None, "jx", "你"), 0.0);
            assert_eq!(store.query_span_delta(None, "rui", "维"), 0.0);
            assert!(store.query_span_delta(Some('窗'), "rui", "维") < -1.5);

            // 3. Reject multi-char `context_prev` on import.
            let bad_ctx_snap = UserSyncSnapshot {
                version: 2,
                exported_at_secs: now_unix_secs(),
                cleared_before_epoch: 0,
                habits: vec![UserSyncHabit {
                    raw_code: "bj".to_string(),
                    context_prev: "北京".to_string(),
                    surface: "烤鸭".to_string(),
                    pos_hits: 3,
                    locked_hits: 1,
                    neg_hits: 0,
                    updated_at: now_unix_secs(),
                    effective_weight: Some(2.0),
                }],
                bigrams: Vec::new(),
                negative_feedback: Vec::new(),
                personal_entities: Vec::new(),
            };
            let rep = store
                .import_sync_snapshot(&bad_ctx_snap)
                .expect("import multi-char ctx");
            assert_eq!(rep.habits_merged, 0);

            // 4. `clear_habits` sets `cleared_before_epoch = now + 1`, blocking same-second resurrection.
            let snap_before_clear = store.export_sync_snapshot();
            assert!(!snap_before_clear.habits.is_empty());
            store.clear_habits(false, false).expect("clear habits");
            let cleared_epoch = store.export_sync_snapshot().cleared_before_epoch;
            assert!(
                cleared_epoch > snap_before_clear.exported_at_secs,
                "cleared_before_epoch ({cleared_epoch}) must exceed same-second export timestamp ({})",
                snap_before_clear.exported_at_secs
            );
            let reimport = store
                .import_sync_snapshot(&snap_before_clear)
                .expect("reimport pre-clear snapshot");
            assert_eq!(reimport.habits_merged, 0);
            assert_eq!(store.summary().habit_count, 0);

            // 5. `advance_commit_ticks` saturates at `i64::MAX as u64` without wraparound.
            let sat1 = store.advance_commit_ticks(u64::MAX);
            assert_eq!(sat1, i64::MAX as u64);
            let sat2 = store.advance_commit_ticks(12345);
            assert_eq!(sat2, i64::MAX as u64);
            store.flush();
        }

        {
            let reopened = UserStore::open(&db_path).expect("reopen saturated tick db");
            assert_eq!(reopened.commit_tick(), i64::MAX as u64);
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn import_sync_snapshot_and_writer_batch_rollback_on_sqlite_error() {
        let db_path = unique_temp_db_path("sqlite_error_rollback");
        {
            let store = UserStore::open(&db_path).expect("open db");
            store.record_commit(
                &[CommitSpanRecord {
                    prev_char: Some('水'),
                    raw_code: "uks".to_string(),
                    surface: "汞".to_string(),
                    was_semicolon_locked: true,
                    beaten_top1_surface: None,
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: None,
                }],
                "水汞",
            );
            store.flush_checked().expect("initial flush succeeds");

            // Install a SQLite trigger that aborts any insert of raw_code = 'FAIL_ME'.
            {
                let conn = rusqlite::Connection::open(&db_path).unwrap();
                conn.execute_batch(
                    "CREATE TRIGGER abort_fail_me BEFORE INSERT ON code_habits
                     WHEN NEW.raw_code = 'FAIL_ME'
                     BEGIN
                         SELECT RAISE(ABORT, 'simulated disk error');
                     END;",
                )
                .unwrap();
            }

            // 1. `import_sync_snapshot` fails -> HotCache and revision MUST remain 100% untouched!
            let rev_before = store.revision();
            let failing_snap = UserSyncSnapshot {
                version: 2,
                exported_at_secs: now_unix_secs(),
                cleared_before_epoch: 0,
                habits: vec![
                    UserSyncHabit {
                        raw_code: "good_row".to_string(),
                        context_prev: String::new(),
                        surface: "好词".to_string(),
                        pos_hits: 2,
                        locked_hits: 1,
                        neg_hits: 0,
                        updated_at: now_unix_secs(),
                        effective_weight: Some(2.0),
                    },
                    UserSyncHabit {
                        raw_code: "FAIL_ME".to_string(),
                        context_prev: String::new(),
                        surface: "坏词".to_string(),
                        pos_hits: 2,
                        locked_hits: 1,
                        neg_hits: 0,
                        updated_at: now_unix_secs(),
                        effective_weight: Some(2.0),
                    },
                ],
                bigrams: Vec::new(),
                negative_feedback: Vec::new(),
                personal_entities: Vec::new(),
            };
            let import_err = store.import_sync_snapshot(&failing_snap);
            assert!(import_err.is_err(), "import must fail when SQLite aborts");
            assert_eq!(
                store.revision(),
                rev_before,
                "failed import_sync_snapshot must NOT bump revision"
            );
            assert_eq!(
                store.query_span_delta(None, "good_row", "好词"),
                0.0,
                "failed import_sync_snapshot must leave HotCache 100% untouched"
            );
            assert_eq!(store.query_span_delta(None, "FAIL_ME", "坏词"), 0.0);

            // 2. Async writer batch failure rolls back the entire transaction and surfaces error on `flush_checked()`.
            store.record_commit(
                &[
                    CommitSpanRecord {
                        prev_char: Some('新'),
                        raw_code: "ok_batch".to_string(),
                        surface: "词".to_string(),
                        was_semicolon_locked: true,
                        beaten_top1_surface: None,
                        is_active_override: true,
                        is_modality_or_case_override: false,
                        is_standalone_single_cjk: false,
                        margin_jump_nats: None,
                    },
                    CommitSpanRecord {
                        prev_char: Some('坏'),
                        raw_code: "FAIL_ME".to_string(),
                        surface: "词".to_string(),
                        was_semicolon_locked: true,
                        beaten_top1_surface: None,
                        is_active_override: true,
                        is_modality_or_case_override: false,
                        is_standalone_single_cjk: false,
                        margin_jump_nats: None,
                    },
                ],
                "新词坏词",
            );
            let flush_res = store.flush_checked();
            assert!(
                flush_res.is_err(),
                "flush_checked must surface async writer batch error"
            );
        }

        // Verify neither `good_row` nor `ok_batch` was partially committed to SQLite.
        {
            let reopened = UserStore::open(&db_path).expect("reopen after failed transactions");
            assert_eq!(reopened.query_span_delta(None, "good_row", "好词"), 0.0);
            assert_eq!(reopened.query_span_delta(Some('新'), "ok_batch", "词"), 0.0);
            assert!(reopened.query_span_delta(Some('水'), "uks", "汞") > 1.2);
        }

        cleanup_temp_db(&db_path);
    }

    #[test]
    fn concurrent_async_writes_and_admin_ops_have_zero_cache_sqlite_split_brain() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        let db_path = unique_temp_db_path("concurrent_write_order_no_split_brain");
        let assets = Arc::new(CompanionAssets::empty());

        let (live_tick, live_snap, live_summary, live_phrases) = {
            let store = Arc::new(UserStore::open(&db_path).expect("open db"));
            let barrier = Arc::new(Barrier::new(5));
            let base_ts = now_unix_secs();

            // Thread 1: tight loop of async record_commit + revert_commit + advance_commit_ticks
            let t1 = {
                let store = Arc::clone(&store);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    barrier.wait();
                    let chars = ['水', '火', '风', '雷', '山', '林'];
                    for i in 0..160usize {
                        let ch = chars[i % chars.len()];
                        let code = format!("c{}", i % 12);
                        let surf = format!("词{}", i % 8);
                        let ops = store.record_commit(
                            &[CommitSpanRecord {
                                prev_char: Some(ch),
                                raw_code: code,
                                surface: surf.clone(),
                                was_semicolon_locked: i % 2 == 0,
                                beaten_top1_surface: Some("旧词".to_string()),
                                is_active_override: true,
                                is_modality_or_case_override: false,
                                is_standalone_single_cjk: false,
                                margin_jump_nats: None,
                            }],
                            &format!("{ch}{surf}"),
                        );
                        if i % 5 == 0 {
                            store.revert_commit(&ops);
                        }
                        if i % 3 == 0 {
                            store.advance_commit_ticks(1);
                        }
                    }
                })
            };

            // Thread 2: tight loop of remaining async write paths (neg feedback, paired correction,
            // personal entity, reverse lookup) + advance_commit_ticks
            let t2 = {
                let store = Arc::clone(&store);
                let assets = Arc::clone(&assets);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    barrier.wait();
                    let entities = ["林黛玉", "贾宝玉", "薛宝钗", "王熙凤"];
                    for i in 0..140usize {
                        let code = format!("n{}", i % 10);
                        store.record_negative_feedback(&[(
                            Some('开'),
                            code.clone(),
                            format!("错词{}", i % 6),
                        )]);
                        store.record_paired_correction(
                            &format!("p{}", i % 8),
                            "拒绝词",
                            "偏好词",
                        );
                        store.record_personal_entity(
                            &format!("e{}", i % 4),
                            entities[i % entities.len()],
                            None,
                        );
                        store.record_reverse_lookup(entities[i % entities.len()], &assets);
                        if i % 4 == 0 {
                            store.advance_commit_ticks(2);
                        }
                    }
                })
            };

            // Thread 3: sync admin clear_habits + forget_habit + custom phrase mutations
            let t3 = {
                let store = Arc::clone(&store);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    barrier.wait();
                    for i in 0..35usize {
                        if i % 3 == 0 {
                            store
                                .clear_habits(false, i % 6 == 0)
                                .expect("clear_habits");
                        } else {
                            let _ = store.forget_habit(&format!("c{}", i % 12));
                            let _ = store.forget_habit("林黛玉");
                        }
                        let entry = store
                            .upsert_phrase(UpsertPhraseRequest {
                                id: None,
                                code: format!("pcode{}", i % 4),
                                content: format!("短语{i}"),
                                comment: "stress".to_string(),
                                sort_order: 1,
                                enabled: true,
                            })
                            .expect("upsert_phrase");
                        if i % 4 == 0 {
                            let _ = store.delete_phrase(entry.id);
                        }
                    }
                })
            };

            // Thread 4: sync admin import_sync_snapshot interleaved with clear_habits & commits
            let t4 = {
                let store = Arc::clone(&store);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    barrier.wait();
                    for i in 0..35usize {
                        let future_ts = base_ts + 60 + (i as u64);
                        let snap = UserSyncSnapshot {
                            version: 2,
                            exported_at_secs: future_ts,
                            cleared_before_epoch: if i % 7 == 0 { base_ts } else { 0 },
                            habits: vec![UserSyncHabit {
                                raw_code: format!("s{}", i % 6),
                                context_prev: "看".to_string(),
                                surface: format!("同{}", i % 5),
                                pos_hits: 2,
                                locked_hits: 1,
                                neg_hits: 0,
                                updated_at: future_ts,
                                effective_weight: Some(1.75),
                            }],
                            bigrams: vec![UserSyncBigram {
                                left_char: "看".to_string(),
                                right_char: "山".to_string(),
                                hits: 2,
                                updated_at: future_ts,
                                effective_weight: Some(0.5),
                            }],
                            negative_feedback: vec![UserSyncNegativeFeedback {
                                raw_code: format!("snf{}", i % 4),
                                rejected_surface: "旧项".to_string(),
                                preferred_surface: "新项".to_string(),
                                count: 1,
                                updated_at: future_ts,
                                effective_weight: Some(1.0),
                            }],
                            personal_entities: vec![UserSyncPersonalEntity {
                                raw_code: format!("se{}", i % 3),
                                surface: "诸葛亮".to_string(),
                                effective_weight: 2.0,
                                confirmations: 1,
                                updated_at: future_ts,
                            }],
                        };
                        store
                            .import_sync_snapshot(&snap)
                            .expect("import_sync_snapshot");
                    }
                })
            };

            // Thread 5: lock-free / cache.read() decoder queries concurrently (must never deadlock)
            let t5 = {
                let store = Arc::clone(&store);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    barrier.wait();
                    for i in 0..300usize {
                        let _ = store.query_span_delta(Some('水'), &format!("c{}", i % 12), "词0");
                        let _ = store.query_bigram_bonus('看', '山');
                        let _ = store.paired_correction_delta(&format!("p{}", i % 8), "偏好词");
                        let _ = store.lookup_personal_entities(&format!("e{}", i % 4));
                        let _ = store.summary();
                    }
                })
            };

            t1.join().expect("t1 panicked");
            t2.join().expect("t2 panicked");
            t3.join().expect("t3 panicked");
            t4.join().expect("t4 panicked");
            t5.join().expect("t5 panicked");

            store
                .flush_checked()
                .expect("flush_checked after concurrent stress");

            (
                store.commit_tick(),
                store.export_sync_snapshot(),
                store.summary(),
                store.list_custom_phrases(),
            )
        };

        // Reopen from SQLite on disk and verify 100% HotCache <-> SQLite parity.
        {
            let reopened = UserStore::open(&db_path).expect("reopen db after concurrent stress");
            let reopened_tick = reopened.commit_tick();
            let reopened_snap = reopened.export_sync_snapshot();
            let reopened_summary = reopened.summary();
            let reopened_phrases = reopened.list_custom_phrases();

            assert_eq!(live_tick, reopened_tick, "commit_tick mismatch");
            assert_eq!(
                live_snap.cleared_before_epoch, reopened_snap.cleared_before_epoch,
                "cleared_before_epoch mismatch"
            );
            assert_eq!(
                live_summary.habit_count, reopened_summary.habit_count,
                "habit_count mismatch"
            );
            assert_eq!(
                live_summary.bigram_count, reopened_summary.bigram_count,
                "bigram_count mismatch"
            );
            assert_eq!(
                live_summary.notebook_count, reopened_summary.notebook_count,
                "notebook_count mismatch"
            );
            assert_eq!(
                live_summary.custom_phrase_count, reopened_summary.custom_phrase_count,
                "custom_phrase_count mismatch"
            );
            assert_eq!(
                live_phrases.len(),
                reopened_phrases.len(),
                "custom_phrases length mismatch"
            );
            for (a, b) in live_phrases.iter().zip(reopened_phrases.iter()) {
                assert_eq!(
                    (a.id, &a.code, &a.content, &a.comment, a.sort_order, a.enabled),
                    (b.id, &b.code, &b.content, &b.comment, b.sort_order, b.enabled),
                    "custom_phrase mismatch: live={a:?} vs reopened={b:?}"
                );
            }

            assert_eq!(
                live_snap.habits.len(),
                reopened_snap.habits.len(),
                "habits length mismatch"
            );
            for (a, b) in live_snap.habits.iter().zip(reopened_snap.habits.iter()) {
                assert_eq!(
                    (&a.raw_code, &a.context_prev, &a.surface, a.pos_hits, a.locked_hits, a.neg_hits, a.updated_at),
                    (&b.raw_code, &b.context_prev, &b.surface, b.pos_hits, b.locked_hits, b.neg_hits, b.updated_at),
                    "habit entry mismatch: live={a:?} vs reopened={b:?}"
                );
                assert!(
                    (a.effective_weight.unwrap_or(0.0) - b.effective_weight.unwrap_or(0.0)).abs()
                        < 1e-12,
                    "habit weight mismatch: live={a:?} vs reopened={b:?}"
                );
            }

            assert_eq!(
                live_snap.bigrams.len(),
                reopened_snap.bigrams.len(),
                "bigrams length mismatch"
            );
            for (a, b) in live_snap.bigrams.iter().zip(reopened_snap.bigrams.iter()) {
                assert_eq!(
                    (&a.left_char, &a.right_char, a.hits, a.updated_at),
                    (&b.left_char, &b.right_char, b.hits, b.updated_at),
                    "bigram entry mismatch: live={a:?} vs reopened={b:?}"
                );
                assert!(
                    (a.effective_weight.unwrap_or(0.0) - b.effective_weight.unwrap_or(0.0)).abs()
                        < 1e-12,
                    "bigram weight mismatch: live={a:?} vs reopened={b:?}"
                );
            }

            assert_eq!(
                live_snap.negative_feedback.len(),
                reopened_snap.negative_feedback.len(),
                "negative_feedback length mismatch"
            );
            for (a, b) in live_snap
                .negative_feedback
                .iter()
                .zip(reopened_snap.negative_feedback.iter())
            {
                assert_eq!(
                    (&a.raw_code, &a.rejected_surface, &a.preferred_surface, a.count, a.updated_at),
                    (&b.raw_code, &b.rejected_surface, &b.preferred_surface, b.count, b.updated_at),
                    "negative_feedback entry mismatch: live={a:?} vs reopened={b:?}"
                );
                assert!(
                    (a.effective_weight.unwrap_or(0.0) - b.effective_weight.unwrap_or(0.0)).abs()
                        < 1e-12,
                    "negative_feedback weight mismatch: live={a:?} vs reopened={b:?}"
                );
            }

            assert_eq!(
                live_snap.personal_entities.len(),
                reopened_snap.personal_entities.len(),
                "personal_entities length mismatch"
            );
            for (a, b) in live_snap
                .personal_entities
                .iter()
                .zip(reopened_snap.personal_entities.iter())
            {
                assert_eq!(
                    (&a.raw_code, &a.surface, a.confirmations, a.updated_at),
                    (&b.raw_code, &b.surface, b.confirmations, b.updated_at),
                    "personal_entity entry mismatch: live={a:?} vs reopened={b:?}"
                );
                assert!(
                    (a.effective_weight - b.effective_weight).abs() < 1e-12,
                    "personal_entity weight mismatch: live={a:?} vs reopened={b:?}"
                );
            }
        }

        cleanup_temp_db(&db_path);
    }
}
