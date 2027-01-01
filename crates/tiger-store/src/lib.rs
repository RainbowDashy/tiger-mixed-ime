#![forbid(unsafe_code)]

//! Personal habit store with logical `commit_tick` EMA decay, optional non-blocking SQLite (WAL)
//! background writer (in-memory on `wasm32`), margin-driven jumps, personal multi-char entities,
//! `.tigersync` v1/v2/v3/v4 CRDT sync, smart punctuation, Pinyin reverse-lookup, and quick symbols.

mod companion;
mod punct;
pub mod t2s;
#[cfg(not(target_arch = "wasm32"))]
mod store;

pub use t2s::{
    convert_char_s2t, convert_char_t2s, simplified_to_traditional, traditional_to_simplified,
    traditional_to_simplified_cow,
};

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};

use tiger_types::{
    CandidateOverrideEntry, CandidateOverrideKind, CustomPhraseEntry, InputScheme,
    LookupNotebookEntry, UpsertPhraseRequest, UserHabitEntry, UserStoreSummary, UserSyncBigram,
    UserSyncCandidateOverride, UserSyncForgetTombstone, UserSyncHabit, UserSyncImportReport,
    UserSyncNegativeFeedback, UserSyncPersonalEntity, UserSyncSchemeFloor, UserSyncSnapshot,
};

pub use companion::{CompanionAssets, SharedBytes};
use companion::{expand_macros_now, is_cjk_char};

pub const DEFAULT_HABIT_HALF_LIFE_TICKS: u64 = 10_000;
pub const DRAFT_TTL_TICKS: u64 = 1_500;
pub const CROSS_REGIME_JUMP_CAP_NATS: f64 = 2.20;
pub const MAX_DRAFT_FANOUT_PER_CODE: usize = 10;
pub const MAX_HABIT_FANOUT_PER_CTX: usize = 10;
pub const SYNC_SNAPSHOT_VERSION: u32 = 5;
pub const CANDIDATE_OVERRIDE_OP_TOMBSTONE: u8 = 0;
pub const CANDIDATE_OVERRIDE_OP_PIN: u8 = 1;
pub const CANDIDATE_OVERRIDE_OP_HIDE: u8 = 2;
pub const MAX_PIN_SLOT: u8 = 20;
pub const MOHU_ZRM_GLOBAL_HIDE_KEY: &str = "mohu_zrm:*";
/// Minimum `.tigersync` version with scheme-scoped bigrams and per-row causal `write_gen`.
const MIN_CAUSAL_SYNC_VERSION: u32 = 3;
/// Maximum persistent `u64` value representable losslessly in SQLite signed 64-bit `INTEGER`.
pub const MAX_PERSISTENT_U64: u64 = i64::MAX as u64;

/// Bitmask flags describing the decoding regime that produced a score gap (`draft_phrases` & `AmendCorrection`).
pub const REGIME_TWO_CODE: u8 = 1 << 0;
pub const REGIME_FIVEGRAM: u8 = 1 << 1;
pub const REGIME_NEURAL: u8 = 1 << 2;
pub const REGIME_NEURAL_TIER_SHIFT: u8 = 3;
pub const REGIME_NEURAL_TIER_MASK: u8 = 0b111 << REGIME_NEURAL_TIER_SHIFT;

#[inline]
pub const fn encode_regime_tag(is_two_code: bool, has_fivegram: bool, has_neural: bool, neural_tier: u8) -> u8 {
    (if is_two_code { REGIME_TWO_CODE } else { 0 })
        | (if has_fivegram { REGIME_FIVEGRAM } else { 0 })
        | (if has_neural { REGIME_NEURAL } else { 0 })
        | ((neural_tier & 0b111) << REGIME_NEURAL_TIER_SHIFT)
}

pub(crate) const MIN_SPAN_DELTA: f64 = -4.5;
pub(crate) const MAX_SPAN_DELTA: f64 = 6.0;
pub(crate) const MAX_MODALITY_GLOBAL_DELTA: f64 = 0.90;
pub(crate) const MAX_BIGRAM_BONUS: f64 = 1.4;
pub(crate) const MAX_ENTITY_WEIGHT: f64 = 6.5;
pub(crate) const STANDARD_ENTITY_DELTA_NATS: f64 = 1.80;
pub const DRAFT_ENTITY_WEIGHT_NATS: f64 = 1.20;
pub(crate) const DRAFT_PROMOTION_HITS: u32 = 2;
const MAX_DRAFT_PHRASES_PER_SCHEME: usize = 256;
pub(crate) const BIGRAM_HIT_DELTA_NATS: f64 = 0.25;

static CLOCK_OVERRIDE_SECS: AtomicU64 = AtomicU64::new(0);

pub fn set_now_unix_secs(secs: u64) { CLOCK_OVERRIDE_SECS.store(secs, Ordering::Relaxed); }

pub fn now_unix_secs() -> u64 {
    let ov = CLOCK_OVERRIDE_SECS.load(Ordering::Relaxed);
    if ov != 0 {
        return ov;
    }
    #[cfg(target_arch = "wasm32")]
    { 0 }
    #[cfg(not(target_arch = "wasm32"))]
    { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) }
}

#[inline]
pub fn decay_weight_by_ticks(weight: f64, last_tick: u64, current_tick: u64, half_life_ticks: u64) -> f64 {
    if weight == 0.0 || half_life_ticks == 0 || current_tick <= last_tick {
        weight
    } else {
        weight * 0.5_f64.powf((current_tick - last_tick) as f64 / (half_life_ticks as f64))
    }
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
    pub tiger_hint: String,
}

#[derive(Debug, Clone)]
pub struct SymbolCandidate {
    pub trigger: String,
    pub surface: String,
    pub label: String,
    pub is_custom: bool,
}

#[derive(Debug, Clone)]
pub struct CommitSpanRecord {
    pub prev_char: Option<char>,
    pub raw_code: String,
    pub surface: String,
    pub beaten_top1_surface: Option<String>,
    pub is_active_override: bool,
    pub is_modality_or_case_override: bool,
    pub is_standalone_single_cjk: bool,
    pub margin_jump_nats: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EntityLookupEntry {
    pub surface: String,
    pub weight: f64,
    pub confirmations: u32,
    pub is_draft: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HabitSlot {
    pub pos_hits: u32,
    pub locked_hits: u32,
    pub neg_hits: u32,
    pub weight: f64,
    pub last_tick: u64,
    pub updated_at: u64,
    pub write_gen: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BigramSlot {
    pub hits: u32,
    pub weight: f64,
    pub last_tick: u64,
    pub updated_at: u64,
    pub write_gen: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NegFeedbackSlot {
    pub count: u32,
    pub weight: f64,
    pub last_tick: u64,
    pub updated_at: u64,
    pub write_gen: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PersonalEntitySlot {
    pub weight: f64,
    pub confirmations: u32,
    pub last_tick: u64,
    pub updated_at: u64,
    pub write_gen: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftPhraseSlot {
    pub hits: u32,
    pub pending_jump: f64,
    pub regime_tag: u8,
    pub last_tick: u64,
    pub updated_at: u64,
    pub write_gen: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CandidateOverrideSlot {
    pub op_kind: u8,
    pub pin_slot: u8,
    pub updated_at: u64,
    pub write_gen: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum UndoEntry {
    Habit {
        raw_code: String,
        context_prev: Option<char>,
        surface: String,
        prev: Option<HabitSlot>,
        expected_ts: u64,
        expected_gen: u64,
    },
    Bigram {
        scheme: InputScheme,
        left_char: char,
        right_char: char,
        prev: Option<BigramSlot>,
        expected_ts: u64,
        expected_gen: u64,
    },
    Entity {
        raw_code: String,
        surface: String,
        prev: Option<PersonalEntitySlot>,
        displaced_draft: Option<DraftPhraseSlot>,
        expected_ts: u64,
        expected_gen: u64,
    },
    NegFeedback {
        raw_code: String,
        rejected_surface: String,
        preferred_surface: String,
        prev: Option<NegFeedbackSlot>,
        expected_ts: u64,
        expected_gen: u64,
    },
    Draft {
        raw_code: String,
        surface: String,
        prev: Option<DraftPhraseSlot>,
        expected_ts: u64,
        expected_gen: u64,
    },
}

/// Write semantics for [`LearningBatchAction::DraftOrPromote`] evaluated atomically under the store lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftWriteMode {
    /// Stage a fresh 1-hit draft if absent, or promote an active draft when hits reach `DRAFT_PROMOTION_HITS`.
    StageOrPromote,
    /// Only promote an existing non-expired draft (never stages a fresh draft if absent or expired).
    PromoteActiveOnly,
    /// Only stage a brand-new 1-hit draft when neither an active draft nor a permanent entity exists.
    StageOnly,
}

/// Ordered action executed atomically inside [`UserStore::apply_learning_commit_batch`].
#[derive(Debug, Clone)]
pub enum LearningBatchAction {
    SpanOverride(CommitSpanRecord),
    PairedCorrection { raw_code: String, rejected: String, preferred: String },
    PersonalEntity { raw_code: String, surface: String, jump_nats: Option<f64> },
    DraftOrPromote {
        raw_code: String,
        surface: String,
        jump_nats: Option<f64>,
        regime_tag: u8,
        mode: DraftWriteMode,
        /// Dependent `(rejected_surface, preferred_surface)` paired rejections executed
        /// atomically under the write lock ONLY if this action actually promotes the draft
        /// into a permanent personal entity.
        dependent_rejections: Vec<(String, String)>,
    },
    NegativeFeedback { prev_char: Option<char>, raw_code: String, surface: String },
}

/// Atomic commit mutation plan executed under one `write_order` lock, one `commit_tick`,
/// one wall-clock timestamp, and one SQLite transaction.
#[derive(Debug, Clone, Default)]
pub struct LearningCommitBatch {
    pub advance_tick: bool,
    pub actions: Vec<LearningBatchAction>,
}

/// Opaque, ordered CAS undo log produced by learning writes and unwound on immediate Backspace.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CommitUndoOps(Vec<UndoEntry>);

impl CommitUndoOps {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline]
    pub fn extend_from(&mut self, other: &mut CommitUndoOps) {
        self.0.append(&mut other.0);
    }

    #[inline]
    fn push(&mut self, entry: UndoEntry) {
        self.0.push(entry);
    }
}

#[derive(Debug, Clone, Default)]
pub struct SmartPunctuator {
    pub double_quote_open: bool,
    pub single_quote_open: bool,
}

pub fn is_function_cjk_char(c: char) -> bool {
    matches!(
        c,
        '的' | '了' | '是' | '在' | '我' | '你' | '他' | '她' | '它' | '这' | '那' | '就'
            | '都' | '也' | '很' | '不' | '有' | '没' | '和' | '把' | '被' | '吗' | '呢'
            | '吧' | '啊' | '之' | '与' | '为' | '以' | '于' | '对' | '从' | '向' | '到'
            | '着' | '过' | '得' | '地' | '们' | '个'
    )
}

#[inline]
fn is_single_cjk_surface(s: &str) -> bool {
    let mut chars = s.chars();
    matches!((chars.next(), chars.next()), (Some(c), None) if is_cjk_char(c))
}

#[inline]
pub fn is_valid_personal_entity(raw_code: &str, surface: &str) -> bool {
    if raw_code.is_empty() || raw_code.chars().any(char::is_whitespace) { return false; }
    let mut count = 0usize;
    for ch in surface.chars() {
        if !is_cjk_char(ch) { return false; }
        count += 1;
        if count > 6 { return false; }
    }
    count >= 2
}

#[inline]
fn is_content_cjk_char(c: char) -> bool { is_cjk_char(c) && !is_function_cjk_char(c) }

pub(crate) fn compute_entry_delta(pos_hits: u32, locked_hits: u32, neg_hits: u32) -> f64 {
    let lock = if locked_hits > 0 { 1.55 * (1.0 + locked_hits as f64).ln() } else { 0.0 };
    let pos = if pos_hits == 0 {
        0.0
    } else if locked_hits > 0 || neg_hits > 0 {
        0.55 * (1.0 + pos_hits as f64).ln()
    } else {
        (0.35 * (1.0 + pos_hits as f64).ln()).min(MAX_MODALITY_GLOBAL_DELTA)
    };
    let neg = if neg_hits > 0 { -1.65 * (1.0 + neg_hits as f64).ln() } else { 0.0 };
    lock + pos + neg
}

pub(crate) fn compute_legacy_habit_weight(context_prev: &str, pos_hits: u32, locked_hits: u32, neg_hits: u32) -> f64 {
    let raw = compute_entry_delta(pos_hits, locked_hits, neg_hits);
    let scaled = if context_prev.is_empty() { raw } else { 0.85 * raw };
    let cap = if context_prev.is_empty() && locked_hits == 0 { MAX_MODALITY_GLOBAL_DELTA } else { MAX_SPAN_DELTA };
    scaled.clamp(MIN_SPAN_DELTA, cap)
}

pub(crate) fn compute_bigram_bonus(hits: u32) -> f64 {
    if hits == 0 { 0.0 } else { (0.35 * (1.0 + hits as f64).ln()).min(MAX_BIGRAM_BONUS) }
}

fn compute_paired_correction_delta_weights(pref_w: f64, rej_w: f64) -> f64 {
    let pos = if pref_w > 0.0 { 1.15 * (1.0 + pref_w).ln() } else { 0.0 };
    let neg = if rej_w > 0.0 { -1.35 * (1.0 + rej_w).ln() } else { 0.0 };
    (pos + neg).clamp(-3.5, 3.0)
}

#[inline]
fn compute_paired_rejection_penalty_only(rej_w: f64) -> f64 {
    if rej_w > 0.0 {
        (-1.35 * (1.0 + rej_w).ln()).clamp(-3.5, 0.0)
    } else {
        0.0
    }
}

#[inline]
fn multichar_cjk_tail_and_len(s: &str) -> Option<(char, u8)> {
    let mut len = 0usize;
    let mut last = '\0';
    for ch in s.chars() {
        if !is_cjk_char(ch) {
            return None;
        }
        last = ch;
        len += 1;
        if len > 6 {
            return None;
        }
    }
    (len >= 2).then_some((last, len as u8))
}

#[inline]
fn scheme_of_raw_code(raw_code: &str) -> InputScheme {
    if raw_code.starts_with(MOHU_ZRM_CODE_PREFIX) {
        InputScheme::MohuZrm
    } else {
        InputScheme::Tiger
    }
}

#[derive(Debug, Clone)]
struct PlannedHabitOp {
    raw_code: String,
    context_prev: Option<char>,
    surface: String,
    pos_delta: u32,
    locked_delta: u32,
    neg_delta: u32,
    planned_weight_delta: f64,
}

#[derive(Debug, Clone, Default)]
struct PlannedCommit {
    habit_ops: Vec<PlannedHabitOp>,
    bigram_ops: Vec<(InputScheme, char, char)>,
}

fn plan_commit_ops(spans: &[CommitSpanRecord]) -> PlannedCommit {
    let mut ops = PlannedCommit::default();
    let mut push_h = |rc: &str, ctx: Option<char>, surf: &str, p: u32, l: u32, n: u32, w: f64| {
        ops.habit_ops.push(PlannedHabitOp {
            raw_code: rc.to_string(),
            context_prev: ctx,
            surface: surf.to_string(),
            pos_delta: p,
            locked_delta: l,
            neg_delta: n,
            planned_weight_delta: w,
        });
    };

    for sp in spans {
        if !sp.is_active_override || sp.raw_code.is_empty() || sp.surface.is_empty() { continue; }
        if sp.is_standalone_single_cjk && !sp.is_modality_or_case_override { continue; }
        let jump = sp.margin_jump_nats.filter(|g| g.is_finite() && *g > 0.0).map_or(0.0, |g| g.clamp(0.8, 5.5));
        let scheme = scheme_of_raw_code(&sp.raw_code);

        if sp.is_modality_or_case_override {
            if let Some(ch) = sp.prev_char {
                push_h(&sp.raw_code, Some(ch), &sp.surface, 1, 1, 0, (1.25 + jump).min(MAX_SPAN_DELTA));
            }
            push_h(&sp.raw_code, None, &sp.surface, 1, 0, 0, 0.35);
        } else {
            let single_cjk = is_single_cjk_surface(&sp.surface);
            if let Some(ch) = sp.prev_char {
                push_h(&sp.raw_code, Some(ch), &sp.surface, 2, 1, 0, (1.45 + jump).min(MAX_SPAN_DELTA));
            }
            if !single_cjk {
                let g_jump = if sp.prev_char.is_none() { jump } else { 0.0 };
                push_h(&sp.raw_code, None, &sp.surface, 1, 1, 0, (1.45 + g_jump).min(MAX_SPAN_DELTA));
            }
            if let Some(beaten) = sp.beaten_top1_surface.as_deref().filter(|b| !b.is_empty() && *b != sp.surface) {
                if let Some(ch) = sp.prev_char {
                    push_h(&sp.raw_code, Some(ch), beaten, 0, 0, 1, -1.05);
                }
                if !single_cjk && (beaten.chars().count() > 1 || !beaten.chars().all(is_cjk_char)) {
                    push_h(&sp.raw_code, None, beaten, 0, 0, 1, -1.10);
                }
            }
        }

        let chars: Vec<char> = sp.surface.chars().collect();
        if let (Some(prev), Some(&first)) = (sp.prev_char, chars.first()) {
            if is_content_cjk_char(prev) && is_content_cjk_char(first) { ops.bigram_ops.push((scheme, prev, first)); }
        }
        for win in chars.windows(2) {
            if is_content_cjk_char(win[0]) && is_content_cjk_char(win[1]) { ops.bigram_ops.push((scheme, win[0], win[1])); }
        }
    }
    ops
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) enum RowMutation<K, S> {
    Upsert(K, S),
    Delete(K),
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone, Default)]
pub(crate) struct SqliteBatchMutations {
    pub set_commit_tick: Option<u64>,
    pub hlc: Option<(u64, u64)>,
    pub habits: Vec<RowMutation<(String, String, String), HabitSlot>>,
    pub bigrams: Vec<RowMutation<(InputScheme, char, char), BigramSlot>>,
    pub entities: Vec<RowMutation<(String, String), PersonalEntitySlot>>,
    pub neg_feedback: Vec<RowMutation<(String, String, String), NegFeedbackSlot>>,
    pub drafts: Vec<RowMutation<(String, String), DraftPhraseSlot>>,
    pub overrides: Vec<RowMutation<(String, String), CandidateOverrideSlot>>,
    pub delete_phrase_ids: Vec<i64>,
    pub upsert_forget_tombstone: Option<UserSyncForgetTombstone>,
    pub upsert_scheme_floor: Option<UserSyncSchemeFloor>,
}

impl SqliteBatchMutations {
    #[inline]
    pub(crate) fn has_row_mutations(&self) -> bool {
        !self.habits.is_empty()
            || !self.bigrams.is_empty()
            || !self.entities.is_empty()
            || !self.neg_feedback.is_empty()
            || !self.drafts.is_empty()
            || !self.overrides.is_empty()
            || !self.delete_phrase_ids.is_empty()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.set_commit_tick.is_none()
            && self.hlc.is_none()
            && self.upsert_forget_tombstone.is_none()
            && self.upsert_scheme_floor.is_none()
            && !self.has_row_mutations()
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct SyncImportPlan {
    pub effective_cleared: u64,
    pub effective_reset_floor: u64,
    pub effective_hlc_ts: u64,
    pub effective_causal_gen: u64,
    pub merged_scheme_floors: Vec<UserSyncSchemeFloor>,
    pub merged_forget_tombstones: Vec<UserSyncForgetTombstone>,
    pub mutations: SqliteBatchMutations,
    pub habits_merged: usize,
    pub bigrams_merged: usize,
    pub negative_feedback_merged: usize,
    pub personal_entities_merged: usize,
    pub candidate_overrides_merged: usize,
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

#[inline]
fn ctx_str(ctx: Option<char>) -> String {
    ctx.map_or_else(String::new, |c| c.to_string())
}

#[derive(Debug, Clone)]
pub(crate) enum ForgetBigramTarget {
    None,
    SingleCjk(char),
    Pairs(Vec<(char, char)>),
}

pub(crate) fn forget_bigram_target(query: &str) -> ForgetBigramTarget {
    let chars: Vec<char> = query.chars().collect();
    match chars.as_slice() {
        [c] if is_cjk_char(*c) => ForgetBigramTarget::SingleCjk(*c),
        [_, _, ..] if chars.iter().all(|&c| is_cjk_char(c)) => {
            ForgetBigramTarget::Pairs(chars.windows(2).map(|w| (w[0], w[1])).collect())
        }
        _ => ForgetBigramTarget::None,
    }
}

/// LWW CRDT join for non-negative tables ordered by `(updated_at, write_gen)`,
/// breaking equal-timestamp ties by `(weight, count)`.
fn crdt_join_nonneg(
    local: Option<(f64, u32, u64, u64)>,
    imp_weight: f64,
    imp_count: u32,
    imp_ts: u64,
    imp_gen: u64,
    cap: f64,
) -> Option<(f64, u32, u64, u64)> {
    let imp_w = if imp_weight.is_finite() { imp_weight.clamp(0.0, cap) } else { 0.0 };
    match local {
        None => Some((imp_w, imp_count, imp_ts, imp_gen)),
        Some((lw, lcnt, l_up, l_gen)) => {
            let cmp = (imp_ts, imp_gen)
                .cmp(&(l_up, l_gen))
                .then_with(|| imp_w.total_cmp(&lw.clamp(0.0, cap)))
                .then_with(|| imp_count.cmp(&lcnt));
            cmp.is_gt().then_some((imp_w, imp_count, imp_ts, imp_gen))
        }
    }
}

/// LWW CRDT join for signed habit slots ordered by `(updated_at, write_gen)`,
/// breaking equal-timestamp ties by `(|weight|, weight, hits)`.
#[allow(clippy::too_many_arguments)]
fn crdt_join_signed_habit(
    local: Option<HabitSlot>,
    imp_weight: f64,
    imp_pos: u32,
    imp_lock: u32,
    imp_neg: u32,
    imp_ts: u64,
    imp_gen: u64,
    ctx: &str,
    tick: u64,
) -> Option<HabitSlot> {
    let imp_cap = if ctx.is_empty() && imp_lock == 0 { MAX_MODALITY_GLOBAL_DELTA } else { MAX_SPAN_DELTA };
    let imp_w = if imp_weight.is_finite() { imp_weight.clamp(MIN_SPAN_DELTA, imp_cap) } else { 0.0 };
    let incoming_wins = match local {
        None => true,
        Some(s) => {
            let l_cap = if ctx.is_empty() && s.locked_hits == 0 { MAX_MODALITY_GLOBAL_DELTA } else { MAX_SPAN_DELTA };
            let lw = s.weight.clamp(MIN_SPAN_DELTA, l_cap);
            (imp_ts, imp_gen)
                .cmp(&(s.updated_at, s.write_gen))
                .then_with(|| imp_w.abs().total_cmp(&lw.abs()))
                .then_with(|| imp_w.total_cmp(&lw))
                .then_with(|| (imp_pos, imp_lock, imp_neg).cmp(&(s.pos_hits, s.locked_hits, s.neg_hits)))
                .is_gt()
        }
    };
    incoming_wins.then_some(HabitSlot {
        pos_hits: imp_pos,
        locked_hits: imp_lock,
        neg_hits: imp_neg,
        weight: imp_w,
        last_tick: tick,
        updated_at: imp_ts,
        write_gen: imp_gen,
    })
}

/// Validate a sync snapshot before acquiring write locks or mutating cache/SQLite state.
fn validate_sync_snapshot(snapshot: &UserSyncSnapshot) -> Result<(), String> {
    if !(1..=SYNC_SNAPSHOT_VERSION).contains(&snapshot.version) {
        return Err(format!("Unsupported sync snapshot version: {}", snapshot.version));
    }
    let check_w = |name: &str, w: f64| -> Result<(), String> {
        if !w.is_finite() { Err(format!("Sync snapshot weight `{name}` is non-finite")) } else { Ok(()) }
    };
    for h in &snapshot.habits {
        if let Some(w) = h.effective_weight { check_w("habits.effective_weight", w)?; }
    }
    for b in &snapshot.bigrams {
        if snapshot.version < MIN_CAUSAL_SYNC_VERSION && b.scheme != InputScheme::Tiger {
            return Err(format!("Legacy sync snapshot v{} cannot carry non-Tiger bigram scheme `{}`", snapshot.version, b.scheme.as_str()));
        }
        if let Some(w) = b.effective_weight { check_w("bigrams.effective_weight", w)?; }
    }
    for nf in &snapshot.negative_feedback {
        if let Some(w) = nf.effective_weight { check_w("negative_feedback.effective_weight", w)?; }
    }
    for ent in &snapshot.personal_entities {
        check_w("personal_entities.effective_weight", ent.effective_weight)?;
    }
    for ov in &snapshot.candidate_overrides {
        if ov.scheme_code.is_empty() || ov.surface.is_empty() {
            return Err("Sync snapshot candidate_override has empty scheme_code or surface".to_string());
        }
        if ov.op_kind > CANDIDATE_OVERRIDE_OP_HIDE {
            return Err(format!("Sync snapshot candidate_override has invalid op_kind: {}", ov.op_kind));
        }
        if ov.op_kind == CANDIDATE_OVERRIDE_OP_PIN {
            if !(1..=MAX_PIN_SLOT).contains(&ov.pin_slot) {
                return Err(format!("Sync snapshot candidate_override pin_slot {} out of 1..={MAX_PIN_SLOT}", ov.pin_slot));
            }
            if ov.scheme_code == MOHU_ZRM_GLOBAL_HIDE_KEY || ov.scheme_code.ends_with('*') {
                return Err("Sync snapshot Pin override cannot use wildcard code".to_string());
            }
        }
        if ov.op_kind == CANDIDATE_OVERRIDE_OP_HIDE
            && (ov.scheme_code == "*" || ov.scheme_code == MOHU_ZRM_GLOBAL_HIDE_KEY)
            && (ov.scheme_code != MOHU_ZRM_GLOBAL_HIDE_KEY || ov.surface.chars().count() < 2)
        {
            return Err("Global wildcard Hide is only valid for MohuZrm multi-character phrases".to_string());
        }
    }
    Ok(())
}

fn normalize_override_scheme_code(
    scheme: InputScheme,
    raw_code: Option<&str>,
    allow_wildcard: bool,
) -> Result<(String, String, bool), String> {
    let raw = raw_code.map(str::trim).unwrap_or("");
    let stripped = raw.strip_prefix(MOHU_ZRM_CODE_PREFIX).unwrap_or(raw).trim();
    if stripped.is_empty() || stripped == "*" {
        if !allow_wildcard {
            return Err("Override code must not be empty or '*'".to_string());
        }
        if scheme != InputScheme::MohuZrm {
            return Err("Global wildcard Hide ('*') is only supported for MohuZrm multi-character phrases".to_string());
        }
        return Ok((MOHU_ZRM_GLOBAL_HIDE_KEY.to_string(), "*".to_string(), true));
    }
    if stripped.len() > 24 || !stripped.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Err(format!("Invalid override code '{stripped}': expected 1..=24 ASCII alphanumeric characters"));
    }
    let bare = stripped.to_ascii_lowercase();
    let scheme_code = match scheme {
        InputScheme::Tiger => bare.clone(),
        InputScheme::MohuZrm => format!("{MOHU_ZRM_CODE_PREFIX}{bare}"),
    };
    Ok((scheme_code, bare, false))
}

#[inline]
fn scheme_code_parts(scheme_code: &str) -> (InputScheme, &str) {
    if let Some(rest) = scheme_code.strip_prefix(MOHU_ZRM_CODE_PREFIX) {
        (InputScheme::MohuZrm, rest)
    } else {
        (InputScheme::Tiger, scheme_code)
    }
}

#[inline]
pub(crate) fn is_raw_code_surface_hidden_in_map(
    overrides: &HashMap<String, HashMap<String, CandidateOverrideSlot>>,
    raw_code: &str,
    surface: &str,
) -> bool {
    let canon = traditional_to_simplified_cow(surface);
    let surf = canon.as_ref();
    if !raw_code.is_empty() {
        if let Some(slot) = overrides.get(raw_code).and_then(|m| m.get(surf)) {
            if slot.op_kind == CANDIDATE_OVERRIDE_OP_PIN {
                return false;
            }
            if slot.op_kind == CANDIDATE_OVERRIDE_OP_HIDE {
                return true;
            }
        }
    }
    if raw_code.starts_with(MOHU_ZRM_CODE_PREFIX) && surf.chars().count() >= 2 {
        if let Some(slot) = overrides.get(MOHU_ZRM_GLOBAL_HIDE_KEY).and_then(|m| m.get(surf)) {
            if slot.op_kind == CANDIDATE_OVERRIDE_OP_HIDE {
                return true;
            }
        }
    }
    false
}

#[inline]
pub(crate) fn crdt_join_candidate_override(
    local: Option<CandidateOverrideSlot>,
    incoming: CandidateOverrideSlot,
) -> Option<CandidateOverrideSlot> {
    match local {
        None => Some(incoming),
        Some(cur) => {
            let cmp = (incoming.updated_at, incoming.write_gen)
                .cmp(&(cur.updated_at, cur.write_gen))
                .then_with(|| incoming.op_kind.cmp(&cur.op_kind))
                .then_with(|| incoming.pin_slot.cmp(&cur.pin_slot));
            cmp.is_gt().then_some(incoming)
        }
    }
}

pub const MOHU_ZRM_CODE_PREFIX: &str = "mohu_zrm:";

pub(crate) fn forget_scheme_raw_match(raw_code: &str, query: &str, scheme: Option<InputScheme>) -> bool {
    let is_mohu_key = raw_code.starts_with(MOHU_ZRM_CODE_PREFIX);
    match scheme {
        None => {
            raw_code == query
                || (!query.starts_with(MOHU_ZRM_CODE_PREFIX)
                    && !query.contains(':')
                    && query.is_ascii()
                    && raw_code.strip_prefix(MOHU_ZRM_CODE_PREFIX) == Some(query))
        }
        Some(InputScheme::Tiger) => !is_mohu_key && raw_code == query,
        Some(InputScheme::MohuZrm) => {
            if query.starts_with(MOHU_ZRM_CODE_PREFIX) {
                raw_code == query
            } else {
                raw_code.strip_prefix(MOHU_ZRM_CODE_PREFIX) == Some(query)
            }
        }
    }
}

pub(crate) fn forget_scheme_surface_scope(raw_code: &str, scheme: Option<InputScheme>) -> bool {
    let is_mohu_key = raw_code.starts_with(MOHU_ZRM_CODE_PREFIX);
    match scheme {
        None => true,
        Some(InputScheme::Tiger) => !is_mohu_key,
        Some(InputScheme::MohuZrm) => is_mohu_key,
    }
}

#[derive(Debug, Default)]
pub(crate) struct HotCache {
    pub global_habits: HashMap<String, HashMap<String, HabitSlot>>,
    pub ctx_habits: HashMap<char, HashMap<String, HashMap<String, HabitSlot>>>,
    pub bigrams: HashMap<(InputScheme, char, char), BigramSlot>,
    pub negative_feedback: HashMap<String, HashMap<(String, String), NegFeedbackSlot>>,
    pub reject_tail_max_len: HashMap<char, u8>,
    pub personal_entities: HashMap<String, HashMap<String, PersonalEntitySlot>>,
    pub draft_phrases: HashMap<String, HashMap<String, DraftPhraseSlot>>,
    /// Hard candidate controls (`Pin-at-N`, scoped `Hide`, and `op_kind == 0` deletion tombstones).
    pub candidate_overrides: HashMap<String, HashMap<String, CandidateOverrideSlot>>,
    /// Secondary O(1) index mapping `scheme_code -> set of prev_chars` present in `ctx_habits` (for Gate 2 rescue).
    pub ctx_prevs_by_code: HashMap<String, HashSet<char>>,
    /// Secondary O(1) index mapping `2..=4`-key prefix `scheme_code` -> `personal_entities` keys (for Gate 2 rescue).
    pub entity_codes_by_prefix: HashMap<String, HashSet<String>>,
    /// Secondary O(1) index mapping `(scheme, first_char)` -> `personal_entities` keys (for Tiger multi-prefix entity projection).
    pub entity_codes_by_first_char: HashMap<(InputScheme, char), HashSet<String>>,
    pub cleared_before_epoch: u64,
    /// Global clear causal generation (bumped ONLY by `clear_habits`, never by scheme clear or single-item forget).
    pub reset_floor: u64,
    pub hlc_ts: u64,
    pub causal_gen: u64,
    pub scheme_floors: HashMap<InputScheme, UserSyncSchemeFloor>,
    pub forget_tombstones: HashMap<(String, Option<InputScheme>), UserSyncForgetTombstone>,
    pub phrases: Vec<CustomPhraseEntry>,
    pub inline_by_code: HashMap<String, Vec<CustomPhraseEntry>>,
    pub notebook: HashMap<String, LookupNotebookEntry>,
}

/// Unified HLC floor comparison / suppression under the single lexicographic total order `(epoch, gen)` (B1).
/// - A floor `(floor_epoch, floor_reset_gen)` with `floor_reset_gen > 0` defines the downward-closed
///   interval `(-∞, (floor_epoch, floor_reset_gen)]`, suppressing any row with `(updated_at, write_gen) <= (floor_epoch, floor_reset_gen)`.
/// - A legacy wall-clock-only floor (`floor_reset_gen == 0, floor_epoch > 0`) defines `(-∞, (floor_epoch, 0))`,
///   suppressing any row with `updated_at < floor_epoch`.
#[inline]
fn row_suppressed_by_floor(write_gen: u64, updated_at: u64, floor_reset_gen: u64, floor_epoch: u64) -> bool {
    if floor_reset_gen == 0 && floor_epoch == 0 {
        return false;
    }
    if floor_reset_gen > 0 {
        (updated_at, write_gen) <= (floor_epoch, floor_reset_gen)
    } else {
        updated_at < floor_epoch
    }
}

/// Join two deletion floors in the unified `(epoch, gen)` total order (exact union of suppressed ideals).
#[inline]
fn floor_max(a_epoch: u64, a_gen: u64, b_epoch: u64, b_gen: u64) -> (u64, u64) {
    if (b_epoch, b_gen) > (a_epoch, a_gen) {
        (b_epoch, b_gen)
    } else {
        (a_epoch, a_gen)
    }
}

/// Returns `true` iff floor `a`'s suppressed ideal is a subset of floor `b`'s suppressed ideal.
#[inline]
fn floor_dominated_by(a_epoch: u64, a_gen: u64, b_epoch: u64, b_gen: u64) -> bool {
    (a_epoch, a_gen) <= (b_epoch, b_gen)
}

fn tombstone_matches_code_surface(
    t: &UserSyncForgetTombstone,
    raw_code: &str,
    surface_a: &str,
    surface_b: Option<&str>,
) -> bool {
    if forget_scheme_raw_match(raw_code, &t.query, t.scheme) {
        return true;
    }
    if forget_scheme_surface_scope(raw_code, t.scheme) {
        if surface_a == t.query || surface_b == Some(t.query.as_str()) {
            return true;
        }
    }
    false
}

fn tombstone_matches_draft(t: &UserSyncForgetTombstone, raw_code: &str, surface: &str) -> bool {
    if tombstone_matches_code_surface(t, raw_code, surface, None) {
        return true;
    }
    if forget_scheme_surface_scope(raw_code, t.scheme) {
        if let ForgetBigramTarget::SingleCjk(c) = forget_bigram_target(&t.query) {
            if surface.contains(c) {
                return true;
            }
        }
    }
    false
}

fn tombstone_matches_bigram(t: &UserSyncForgetTombstone, scheme: InputScheme, l: char, r: char) -> bool {
    if t.scheme.is_some_and(|s| s != scheme) {
        return false;
    }
    match forget_bigram_target(&t.query) {
        ForgetBigramTarget::None => false,
        ForgetBigramTarget::SingleCjk(c) => l == c || r == c,
        ForgetBigramTarget::Pairs(pairs) => pairs.contains(&(l, r)),
    }
}

#[allow(clippy::too_many_arguments)]
fn is_suppressed_by_tombstones(
    raw_code: &str,
    surface_a: &str,
    surface_b: Option<&str>,
    write_gen: u64,
    updated_at: u64,
    effective_cleared: u64,
    effective_reset_floor: u64,
    scheme_floors: &HashMap<InputScheme, UserSyncSchemeFloor>,
    forget_tombstones: &HashMap<(String, Option<InputScheme>), UserSyncForgetTombstone>,
) -> bool {
    if row_suppressed_by_floor(write_gen, updated_at, effective_reset_floor, effective_cleared) {
        return true;
    }
    let row_scheme = scheme_of_raw_code(raw_code);
    if scheme_floors.get(&row_scheme).is_some_and(|sf| {
        row_suppressed_by_floor(write_gen, updated_at, sf.reset_floor, sf.cleared_before_epoch)
    }) {
        return true;
    }
    forget_tombstones.values().any(|t| {
        row_suppressed_by_floor(write_gen, updated_at, t.reset_floor, t.forgotten_at_secs)
            && tombstone_matches_code_surface(t, raw_code, surface_a, surface_b)
    })
}

#[allow(clippy::too_many_arguments)]
fn is_bigram_suppressed_by_tombstones(
    scheme: InputScheme,
    l: char,
    r: char,
    write_gen: u64,
    updated_at: u64,
    effective_cleared: u64,
    effective_reset_floor: u64,
    scheme_floors: &HashMap<InputScheme, UserSyncSchemeFloor>,
    forget_tombstones: &HashMap<(String, Option<InputScheme>), UserSyncForgetTombstone>,
) -> bool {
    if row_suppressed_by_floor(write_gen, updated_at, effective_reset_floor, effective_cleared) {
        return true;
    }
    if scheme_floors.get(&scheme).is_some_and(|sf| {
        row_suppressed_by_floor(write_gen, updated_at, sf.reset_floor, sf.cleared_before_epoch)
    }) {
        return true;
    }
    forget_tombstones.values().any(|t| {
        row_suppressed_by_floor(write_gen, updated_at, t.reset_floor, t.forgotten_at_secs)
            && tombstone_matches_bigram(t, scheme, l, r)
    })
}

#[allow(clippy::too_many_arguments)]
fn is_draft_suppressed_by_tombstones(
    raw_code: &str,
    surface: &str,
    write_gen: u64,
    updated_at: u64,
    effective_cleared: u64,
    effective_reset_floor: u64,
    scheme_floors: &HashMap<InputScheme, UserSyncSchemeFloor>,
    forget_tombstones: &HashMap<(String, Option<InputScheme>), UserSyncForgetTombstone>,
) -> bool {
    if row_suppressed_by_floor(write_gen, updated_at, effective_reset_floor, effective_cleared) {
        return true;
    }
    let row_scheme = scheme_of_raw_code(raw_code);
    if scheme_floors.get(&row_scheme).is_some_and(|sf| {
        row_suppressed_by_floor(write_gen, updated_at, sf.reset_floor, sf.cleared_before_epoch)
    }) {
        return true;
    }
    forget_tombstones.values().any(|t| {
        row_suppressed_by_floor(write_gen, updated_at, t.reset_floor, t.forgotten_at_secs)
            && tombstone_matches_draft(t, raw_code, surface)
    })
}

impl HotCache {
    pub(crate) fn put_habit_slot(&mut self, raw_code: &str, context_prev: &str, surface: &str, slot: HabitSlot) -> bool {
        match parse_context_prev(context_prev) {
            Some(None) => {
                self.global_habits.entry(raw_code.to_string()).or_default().insert(surface.to_string(), slot);
                true
            }
            Some(Some(ch)) => {
                self.ctx_habits.entry(ch).or_default().entry(raw_code.to_string()).or_default().insert(surface.to_string(), slot);
                self.ctx_prevs_by_code.entry(raw_code.to_string()).or_default().insert(ch);
                true
            }
            None => false,
        }
    }

    #[inline]
    pub(crate) fn get_habit(&self, raw_code: &str, context_prev: Option<char>, surface: &str) -> Option<HabitSlot> {
        match context_prev {
            None => self.global_habits.get(raw_code).and_then(|m| m.get(surface)).copied(),
            Some(ch) => self.ctx_habits.get(&ch).and_then(|m| m.get(raw_code)).and_then(|m| m.get(surface)).copied(),
        }
    }

    pub(crate) fn remove_habit(&mut self, raw_code: &str, context_prev: Option<char>, surface: &str) {
        match context_prev {
            None => {
                if let Some(by_surf) = self.global_habits.get_mut(raw_code) {
                    by_surf.remove(surface);
                    if by_surf.is_empty() { self.global_habits.remove(raw_code); }
                }
            }
            Some(ch) => {
                let mut code_emptied = false;
                if let Some(by_code) = self.ctx_habits.get_mut(&ch) {
                    if let Some(by_surf) = by_code.get_mut(raw_code) {
                        by_surf.remove(surface);
                        if by_surf.is_empty() {
                            by_code.remove(raw_code);
                            code_emptied = true;
                        }
                    }
                    if by_code.is_empty() { self.ctx_habits.remove(&ch); }
                }
                if code_emptied {
                    if let Some(prevs) = self.ctx_prevs_by_code.get_mut(raw_code) {
                        prevs.remove(&ch);
                        if prevs.is_empty() {
                            self.ctx_prevs_by_code.remove(raw_code);
                        }
                    }
                }
            }
        }
    }

    fn index_entity_prefixes(&mut self, raw_code: &str) {
        let (scheme, bare) = scheme_code_parts(raw_code);
        let blen = bare.len();
        if blen < 2 || !bare.is_ascii() {
            return;
        }
        for plen in 2..=4usize.min(blen) {
            let pref = match scheme {
                InputScheme::Tiger => bare[..plen].to_string(),
                InputScheme::MohuZrm => format!("{MOHU_ZRM_CODE_PREFIX}{}", &bare[..plen]),
            };
            self.entity_codes_by_prefix.entry(pref).or_default().insert(raw_code.to_string());
        }
    }

    fn unindex_entity_prefixes(&mut self, raw_code: &str) {
        let (scheme, bare) = scheme_code_parts(raw_code);
        let blen = bare.len();
        if blen < 2 || !bare.is_ascii() {
            return;
        }
        for plen in 2..=4usize.min(blen) {
            let pref = match scheme {
                InputScheme::Tiger => bare[..plen].to_string(),
                InputScheme::MohuZrm => format!("{MOHU_ZRM_CODE_PREFIX}{}", &bare[..plen]),
            };
            if let Some(set) = self.entity_codes_by_prefix.get_mut(&pref) {
                set.remove(raw_code);
                if set.is_empty() {
                    self.entity_codes_by_prefix.remove(&pref);
                }
            }
        }
    }

    pub(crate) fn rebuild_rescue_indexes(&mut self) {
        self.ctx_prevs_by_code.clear();
        for (&ch, by_code) in &self.ctx_habits {
            for rc in by_code.keys() {
                self.ctx_prevs_by_code.entry(rc.clone()).or_default().insert(ch);
            }
        }
        self.entity_codes_by_prefix.clear();
        self.entity_codes_by_first_char.clear();
        let ent_entries: Vec<(String, Vec<char>)> = self
            .personal_entities
            .iter()
            .map(|(rc, by_surf)| {
                let firsts = by_surf.keys().filter_map(|s| s.chars().next()).collect();
                (rc.clone(), firsts)
            })
            .collect();
        for (rc, firsts) in ent_entries {
            self.index_entity_prefixes(&rc);
            let scheme = scheme_of_raw_code(&rc);
            for ch in firsts {
                self.entity_codes_by_first_char
                    .entry((scheme, ch))
                    .or_default()
                    .insert(rc.clone());
            }
        }
    }

    pub(crate) fn put_personal_entity(&mut self, raw_code: &str, surface: &str, slot: PersonalEntitySlot) {
        let is_new_code = !self.personal_entities.contains_key(raw_code);
        self.personal_entities.entry(raw_code.to_string()).or_default().insert(surface.to_string(), slot);
        if is_new_code {
            self.index_entity_prefixes(raw_code);
        }
        if let Some(first_ch) = surface.chars().next() {
            self.entity_codes_by_first_char
                .entry((scheme_of_raw_code(raw_code), first_ch))
                .or_default()
                .insert(raw_code.to_string());
        }
    }

    #[inline]
    pub(crate) fn get_personal_entity(&self, raw_code: &str, surface: &str) -> Option<PersonalEntitySlot> {
        self.personal_entities.get(raw_code).and_then(|m| m.get(surface)).copied()
    }

    pub(crate) fn remove_personal_entity(&mut self, raw_code: &str, surface: &str) {
        let mut emptied = false;
        let first_ch = surface.chars().next();
        let mut still_has_first_ch = false;
        if let Some(by_surf) = self.personal_entities.get_mut(raw_code) {
            by_surf.remove(surface);
            if by_surf.is_empty() {
                self.personal_entities.remove(raw_code);
                emptied = true;
            } else if let Some(fc) = first_ch {
                still_has_first_ch = by_surf.keys().any(|s| s.starts_with(fc));
            }
        }
        if emptied {
            self.unindex_entity_prefixes(raw_code);
        }
        if let Some(fc) = first_ch {
            if !still_has_first_ch {
                let key = (scheme_of_raw_code(raw_code), fc);
                if let Some(set) = self.entity_codes_by_first_char.get_mut(&key) {
                    set.remove(raw_code);
                    if set.is_empty() {
                        self.entity_codes_by_first_char.remove(&key);
                    }
                }
            }
        }
    }

    pub(crate) fn put_candidate_override(&mut self, scheme_code: &str, surface: &str, slot: CandidateOverrideSlot) {
        self.candidate_overrides
            .entry(scheme_code.to_string())
            .or_default()
            .insert(surface.to_string(), slot);
    }

    #[inline]
    pub(crate) fn get_candidate_override(&self, scheme_code: &str, surface: &str) -> Option<CandidateOverrideSlot> {
        self.candidate_overrides.get(scheme_code).and_then(|m| m.get(surface)).copied()
    }

    #[inline]
    pub(crate) fn is_raw_code_surface_hidden(&self, raw_code: &str, surface: &str) -> bool {
        is_raw_code_surface_hidden_in_map(&self.candidate_overrides, raw_code, surface)
    }

    #[inline]
    pub(crate) fn is_candidate_hidden(&self, scheme: InputScheme, bare_code: &str, surface: &str) -> bool {
        let canon = traditional_to_simplified_cow(surface);
        let surf = canon.as_ref();
        let stripped = bare_code.strip_prefix(MOHU_ZRM_CODE_PREFIX).unwrap_or(bare_code);
        if !stripped.is_empty() {
            let exact_key: std::borrow::Cow<'_, str> = match scheme {
                InputScheme::Tiger => std::borrow::Cow::Borrowed(stripped),
                InputScheme::MohuZrm => std::borrow::Cow::Owned(format!("{MOHU_ZRM_CODE_PREFIX}{stripped}")),
            };
            if let Some(slot) = self.candidate_overrides.get(exact_key.as_ref()).and_then(|m| m.get(surf)) {
                if slot.op_kind == CANDIDATE_OVERRIDE_OP_PIN {
                    return false;
                }
                if slot.op_kind == CANDIDATE_OVERRIDE_OP_HIDE {
                    return true;
                }
            }
        }
        if scheme == InputScheme::MohuZrm && surf.chars().count() >= 2 {
            if let Some(slot) = self.candidate_overrides.get(MOHU_ZRM_GLOBAL_HIDE_KEY).and_then(|m| m.get(surf)) {
                if slot.op_kind == CANDIDATE_OVERRIDE_OP_HIDE {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    pub(crate) fn is_candidate_pinned(&self, scheme: InputScheme, bare_code: &str, surface: &str) -> bool {
        let stripped = bare_code.strip_prefix(MOHU_ZRM_CODE_PREFIX).unwrap_or(bare_code);
        if stripped.is_empty() {
            return false;
        }
        let canon = traditional_to_simplified_cow(surface);
        let exact_key: std::borrow::Cow<'_, str> = match scheme {
            InputScheme::Tiger => std::borrow::Cow::Borrowed(stripped),
            InputScheme::MohuZrm => std::borrow::Cow::Owned(format!("{MOHU_ZRM_CODE_PREFIX}{stripped}")),
        };
        self.candidate_overrides
            .get(exact_key.as_ref())
            .and_then(|m| m.get(canon.as_ref()))
            .is_some_and(|s| s.op_kind == CANDIDATE_OVERRIDE_OP_PIN)
    }

    #[inline]
    pub(crate) fn is_exact_scoped_hidden(&self, scheme: InputScheme, bare_code: &str, surface: &str) -> bool {
        let stripped = bare_code.strip_prefix(MOHU_ZRM_CODE_PREFIX).unwrap_or(bare_code);
        if stripped.is_empty() || surface.is_empty() {
            return false;
        }
        let canon = traditional_to_simplified_cow(surface);
        let exact_key: std::borrow::Cow<'_, str> = match scheme {
            InputScheme::Tiger => std::borrow::Cow::Borrowed(stripped),
            InputScheme::MohuZrm => std::borrow::Cow::Owned(format!("{MOHU_ZRM_CODE_PREFIX}{stripped}")),
        };
        self.candidate_overrides
            .get(exact_key.as_ref())
            .and_then(|m| m.get(canon.as_ref()))
            .is_some_and(|s| s.op_kind == CANDIDATE_OVERRIDE_OP_HIDE)
    }

    #[inline]
    pub(crate) fn contains_global_mohu_hide(&self, surface: &str) -> bool {
        let Some(by_surf) = self.candidate_overrides.get(MOHU_ZRM_GLOBAL_HIDE_KEY) else {
            return false;
        };
        let canon = traditional_to_simplified_cow(surface);
        let s_ref = canon.as_ref();
        by_surf
            .iter()
            .any(|(h, s)| s.op_kind == CANDIDATE_OVERRIDE_OP_HIDE && h.chars().count() >= 2 && s_ref.contains(h.as_str()))
    }

    #[inline]
    pub(crate) fn has_active_scoped_hide_for_scheme(&self, scheme: InputScheme) -> bool {
        self.candidate_overrides.iter().any(|(sc, by_surf)| {
            sc != MOHU_ZRM_GLOBAL_HIDE_KEY
                && scheme_code_parts(sc).0 == scheme
                && by_surf.values().any(|s| s.op_kind == CANDIDATE_OVERRIDE_OP_HIDE)
        })
    }

    /// Single-lock hide evaluation covering:
    /// 1. Exact full-code Pin override (exempts inner hides and global Mohu hides).
    /// 2. Exact full-code Hide.
    /// 3. Global MohuZrm wildcard substring Hide.
    /// 4. Individual span Hide (`len == 1`) and contiguous multi-span window Hide (`len = 2..=8`),
    ///    checking both Pangu-spaced (when `pangu_spacing` is true) and unspaced window renderings.
    pub(crate) fn is_utterance_hidden(
        &self,
        scheme: InputScheme,
        full_code: Option<&str>,
        full_surface: &str,
        spans: &[(&str, &str)],
        pangu_spacing: bool,
    ) -> bool {
        let canon_full = traditional_to_simplified_cow(full_surface);
        let full_s = canon_full.as_ref();
        if let Some(fc) = full_code {
            if self.is_candidate_pinned(scheme, fc, full_s) {
                return false;
            }
            if self.is_candidate_hidden(scheme, fc, full_s) {
                return true;
            }
        }
        let check_global_mohu = scheme == InputScheme::MohuZrm && self.has_active_global_mohu_hides();
        if check_global_mohu && self.contains_global_mohu_hide(full_s) {
            return true;
        }
        for &(rc, sf) in spans {
            if !rc.is_empty() && !sf.is_empty() && self.is_candidate_hidden(scheme, rc, sf) {
                return true;
            }
        }
        if spans.len() >= 2 && (self.has_active_scoped_hide_for_scheme(scheme) || check_global_mohu) {
            let mut w_code = String::with_capacity(24);
            let mut w_surf_raw = String::with_capacity(24);
            let mut w_surf_pangu = String::with_capacity(24);
            for i in 0..spans.len() {
                if spans[i].0.is_empty() || spans[i].1.is_empty() {
                    continue;
                }
                w_code.clear();
                w_surf_raw.clear();
                w_surf_pangu.clear();
                w_code.push_str(spans[i].0);
                let first_c = traditional_to_simplified_cow(spans[i].1);
                w_surf_raw.push_str(first_c.as_ref());
                if pangu_spacing {
                    w_surf_pangu.push_str(first_c.as_ref());
                }
                for &(rc, sf) in spans.iter().take((i + 8).min(spans.len())).skip(i + 1) {
                    if rc.is_empty() || sf.is_empty() {
                        break;
                    }
                    w_code.push_str(rc);
                    if w_code.len() > 32 {
                        break;
                    }
                    let sf_c = traditional_to_simplified_cow(sf);
                    let sf_s = sf_c.as_ref();
                    w_surf_raw.push_str(sf_s);
                    if pangu_spacing {
                        if let (Some(l), Some(r)) = (w_surf_pangu.chars().last(), sf_s.chars().next()) {
                            if (is_cjk_char(l) && r.is_ascii_alphanumeric())
                                || (l.is_ascii_alphanumeric() && is_cjk_char(r))
                            {
                                w_surf_pangu.push(' ');
                            }
                        }
                        w_surf_pangu.push_str(sf_s);
                    }
                    if self.is_exact_scoped_hidden(scheme, &w_code, &w_surf_raw)
                        || (pangu_spacing
                            && w_surf_pangu != w_surf_raw
                            && self.is_exact_scoped_hidden(scheme, &w_code, &w_surf_pangu))
                    {
                        return true;
                    }
                    if check_global_mohu
                        && (self.contains_global_mohu_hide(&w_surf_raw)
                            || (pangu_spacing
                                && w_surf_pangu != w_surf_raw
                                && self.contains_global_mohu_hide(&w_surf_pangu)))
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub(crate) fn active_pins_for_code(&self, scheme: InputScheme, bare_code: &str) -> Vec<(u8, String)> {
        let stripped = bare_code.strip_prefix(MOHU_ZRM_CODE_PREFIX).unwrap_or(bare_code);
        if stripped.is_empty() {
            return Vec::new();
        }
        let exact_key: std::borrow::Cow<'_, str> = match scheme {
            InputScheme::Tiger => std::borrow::Cow::Borrowed(stripped),
            InputScheme::MohuZrm => std::borrow::Cow::Owned(format!("{MOHU_ZRM_CODE_PREFIX}{stripped}")),
        };
        let Some(by_surf) = self.candidate_overrides.get(exact_key.as_ref()) else {
            return Vec::new();
        };
        let mut pins: Vec<(u8, u64, u64, String)> = by_surf
            .iter()
            .filter(|(_, s)| s.op_kind == CANDIDATE_OVERRIDE_OP_PIN && (1..=MAX_PIN_SLOT).contains(&s.pin_slot))
            .map(|(surf, s)| (s.pin_slot, s.updated_at, s.write_gen, surf.clone()))
            .collect();
        pins.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.3.cmp(&b.3))
        });
        pins.into_iter().map(|(slot, _, _, surf)| (slot, surf)).collect()
    }

    #[inline]
    pub(crate) fn active_override_count(&self) -> usize {
        self.candidate_overrides
            .values()
            .flat_map(|m| m.values())
            .filter(|s| s.op_kind == CANDIDATE_OVERRIDE_OP_PIN || s.op_kind == CANDIDATE_OVERRIDE_OP_HIDE)
            .count()
    }

    #[inline]
    pub(crate) fn has_active_global_mohu_hides(&self) -> bool {
        self.candidate_overrides
            .get(MOHU_ZRM_GLOBAL_HIDE_KEY)
            .is_some_and(|m| m.iter().any(|(surf, s)| s.op_kind == CANDIDATE_OVERRIDE_OP_HIDE && surf.chars().count() >= 2))
    }

    #[inline]
    pub(crate) fn has_any_pins_for_scheme(&self, scheme: InputScheme) -> bool {
        self.candidate_overrides.iter().any(|(sc, by_surf)| {
            scheme_code_parts(sc).0 == scheme
                && by_surf.values().any(|s| s.op_kind == CANDIDATE_OVERRIDE_OP_PIN)
        })
    }

    pub(crate) fn list_active_candidate_overrides(&self, scheme_filter: Option<InputScheme>) -> Vec<CandidateOverrideEntry> {
        let mut out = Vec::new();
        for (sc, by_surf) in &self.candidate_overrides {
            let (scheme, code) = scheme_code_parts(sc);
            if scheme_filter.is_some_and(|target| target != scheme) {
                continue;
            }
            for (surf, s) in by_surf {
                let kind = match s.op_kind {
                    CANDIDATE_OVERRIDE_OP_PIN => CandidateOverrideKind::Pin,
                    CANDIDATE_OVERRIDE_OP_HIDE => CandidateOverrideKind::Hide,
                    _ => continue,
                };
                out.push(CandidateOverrideEntry {
                    scheme,
                    code: code.to_string(),
                    surface: surf.clone(),
                    kind,
                    pin_slot: if kind == CandidateOverrideKind::Pin { s.pin_slot } else { 0 },
                    updated_at: s.updated_at,
                });
            }
        }
        out.sort_by(|a, b| {
            a.scheme
                .as_str()
                .cmp(b.scheme.as_str())
                .then_with(|| a.code.cmp(&b.code))
                .then_with(|| a.pin_slot.cmp(&b.pin_slot))
                .then_with(|| a.surface.cmp(&b.surface))
        });
        out
    }

    /// Collect exact `RowMutation::Delete` entries for learning rows hidden by `(scheme_code, surface)`.
    /// Respects exact-code Pin exemptions when `scheme_code == MOHU_ZRM_GLOBAL_HIDE_KEY`.
    pub(crate) fn collect_hidden_learning_deletes(
        &self,
        scheme_code: &str,
        surface: &str,
        mutations: &mut SqliteBatchMutations,
    ) {
        let canon = traditional_to_simplified(surface.trim());
        let matches_surf = |s: &str| traditional_to_simplified_cow(s).as_ref() == canon.as_str();
        let is_global = scheme_code == MOHU_ZRM_GLOBAL_HIDE_KEY;
        let should_delete = |rc: &str, s: &str| -> bool {
            if !matches_surf(s) {
                return false;
            }
            if is_global {
                rc.starts_with(MOHU_ZRM_CODE_PREFIX)
                    && !self
                        .candidate_overrides
                        .get(rc)
                        .and_then(|m| m.get(canon.as_str()))
                        .is_some_and(|ov| ov.op_kind == CANDIDATE_OVERRIDE_OP_PIN)
            } else {
                rc == scheme_code
            }
        };
        for (rc, m) in &self.personal_entities {
            for k in m.keys() {
                if should_delete(rc, k) {
                    mutations.entities.push(RowMutation::Delete((rc.clone(), k.clone())));
                }
            }
        }
        for (rc, m) in &self.draft_phrases {
            for k in m.keys() {
                if should_delete(rc, k) {
                    mutations.drafts.push(RowMutation::Delete((rc.clone(), k.clone())));
                }
            }
        }
        self.for_each_habit(|rc, ctx, k, _| {
            if should_delete(rc, k) {
                mutations.habits.push(RowMutation::Delete((rc.to_string(), ctx.to_string(), k.to_string())));
            }
        });
        for (rc, by_pair) in &self.negative_feedback {
            for (rej, pref) in by_pair.keys() {
                if should_delete(rc, pref) {
                    mutations.neg_feedback.push(RowMutation::Delete((rc.clone(), rej.clone(), pref.clone())));
                }
            }
        }
    }

    pub(crate) fn collect_rescued_single_chars_for_code(
        &self,
        scheme: InputScheme,
        bare_code: &str,
        tick: u64,
        hl: u64,
    ) -> Vec<char> {
        let stripped = bare_code.strip_prefix(MOHU_ZRM_CODE_PREFIX).unwrap_or(bare_code);
        if stripped.is_empty() {
            return Vec::new();
        }
        let scheme_code: std::borrow::Cow<'_, str> = match scheme {
            InputScheme::Tiger => std::borrow::Cow::Borrowed(stripped),
            InputScheme::MohuZrm => std::borrow::Cow::Owned(format!("{MOHU_ZRM_CODE_PREFIX}{stripped}")),
        };
        let mut out: Vec<char> = Vec::new();
        let mut push_ch = |ch: char| {
            if !is_cjk_char(ch) {
                return;
            }
            if scheme == InputScheme::Tiger && stripped == "jx" && ch == '您' {
                return;
            }
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            if self.is_candidate_hidden(scheme, stripped, s) {
                return;
            }
            if !out.contains(&ch) {
                out.push(ch);
            }
        };

        if let Some(by_surf) = self.global_habits.get(scheme_code.as_ref()) {
            for (surf, s) in by_surf {
                if decay_weight_by_ticks(s.weight, s.last_tick, tick, hl) > 1e-6 {
                    let mut it = surf.chars();
                    if let (Some(ch), None) = (it.next(), it.next()) {
                        push_ch(ch);
                    }
                }
            }
        }
        if let Some(prevs) = self.ctx_prevs_by_code.get(scheme_code.as_ref()) {
            for &prev_ch in prevs {
                if let Some(by_surf) = self.ctx_habits.get(&prev_ch).and_then(|m| m.get(scheme_code.as_ref())) {
                    for (surf, s) in by_surf {
                        if decay_weight_by_ticks(s.weight, s.last_tick, tick, hl) > 1e-6 {
                            let mut it = surf.chars();
                            if let (Some(ch), None) = (it.next(), it.next()) {
                                push_ch(ch);
                            }
                        }
                    }
                }
            }
        }
        if let Some(ent_codes) = self.entity_codes_by_prefix.get(scheme_code.as_ref()) {
            for ent_rc in ent_codes {
                if let Some(by_surf) = self.personal_entities.get(ent_rc) {
                    for (surf, s) in by_surf {
                        if s.confirmations > 0
                            && decay_weight_by_ticks(s.weight, s.last_tick, tick, hl) > 1e-6
                            && !self.is_raw_code_surface_hidden(ent_rc, surf)
                        {
                            if let Some(first_ch) = surf.chars().next() {
                                push_ch(first_ch);
                            }
                        }
                    }
                }
            }
        }
        out.sort_unstable();
        out
    }

    pub(crate) fn rebuild_inline_phrases(&mut self) {
        self.phrases.sort_by(|a, b| a.sort_order.cmp(&b.sort_order).then_with(|| a.id.cmp(&b.id)));
        self.inline_by_code.clear();
        for p in &self.phrases {
            if p.enabled && !p.code.is_empty() && !p.code.starts_with('/') && !p.code.starts_with(';') {
                self.inline_by_code.entry(p.code.clone()).or_default().push(p.clone());
            }
        }
    }

    fn for_each_habit(&self, mut visit: impl FnMut(&str, &str, &str, &HabitSlot)) {
        for (rc, by_surf) in &self.global_habits {
            for (surf, slot) in by_surf { visit(rc, "", surf, slot); }
        }
        let mut buf = [0u8; 4];
        for (&ch, by_code) in &self.ctx_habits {
            let ctx = ch.encode_utf8(&mut buf);
            for (rc, by_surf) in by_code {
                for (surf, slot) in by_surf { visit(rc, ctx, surf, slot); }
            }
        }
    }

    pub(crate) fn total_habit_count(&self) -> usize {
        self.global_habits.values().map(HashMap::len).sum::<usize>()
            + self.ctx_habits.values().flat_map(|m| m.values()).map(HashMap::len).sum::<usize>()
    }

    pub(crate) fn total_personal_entity_count(&self) -> usize {
        self.personal_entities.values().map(HashMap::len).sum()
    }

    fn truncate_habit_bucket(
        &mut self,
        raw_code: &str,
        ctx: Option<char>,
        tick: u64,
        hl: u64,
        mut mutations: Option<&mut SqliteBatchMutations>,
    ) {
        let by_surf = match ctx {
            None => self.global_habits.get(raw_code),
            Some(ch) => self.ctx_habits.get(&ch).and_then(|m| m.get(raw_code)),
        };
        let Some(by_surf) = by_surf else { return };
        if by_surf.len() <= MAX_HABIT_FANOUT_PER_CTX {
            return;
        }
        let mut ranked: Vec<(String, f64, u64, u64)> = by_surf
            .iter()
            .map(|(surf, s)| (surf.clone(), decay_weight_by_ticks(s.weight, s.last_tick, tick, hl).abs(), s.updated_at, s.write_gen))
            .collect();
        ranked.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| b.3.cmp(&a.3))
                .then_with(|| b.0.cmp(&a.0))
        });
        let ctx_s = ctx_str(ctx);
        for (surf, _, _, _) in ranked.into_iter().skip(MAX_HABIT_FANOUT_PER_CTX) {
            self.remove_habit(raw_code, ctx, &surf);
            if let Some(ref mut m) = mutations {
                m.habits.push(RowMutation::Delete((raw_code.to_string(), ctx_s.clone(), surf)));
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn enforce_all_habit_fanout(
        &mut self,
        tick: u64,
        hl: u64,
        mut mutations: Option<&mut SqliteBatchMutations>,
    ) {
        let global_over: Vec<String> = self
            .global_habits
            .iter()
            .filter(|(_, m)| m.len() > MAX_HABIT_FANOUT_PER_CTX)
            .map(|(rc, _)| rc.clone())
            .collect();
        for rc in global_over {
            self.truncate_habit_bucket(&rc, None, tick, hl, mutations.as_deref_mut());
        }
        let ctx_over: Vec<(char, String)> = self
            .ctx_habits
            .iter()
            .flat_map(|(&ch, by_code)| {
                by_code
                    .iter()
                    .filter(|(_, m)| m.len() > MAX_HABIT_FANOUT_PER_CTX)
                    .map(move |(rc, _)| (ch, rc.clone()))
            })
            .collect();
        for (ch, rc) in ctx_over {
            self.truncate_habit_bucket(&rc, Some(ch), tick, hl, mutations.as_deref_mut());
        }
    }

    #[inline]
    pub(crate) fn query_span_delta(&self, prev_char: Option<char>, raw_code: &str, surface: &str, tick: u64, hl: u64) -> f64 {
        if self.global_habits.is_empty() && self.ctx_habits.is_empty() { return 0.0; }
        let g = self
            .global_habits
            .get(raw_code)
            .and_then(|m| m.get(surface))
            .map_or(0.0, |s| decay_weight_by_ticks(s.weight, s.last_tick, tick, hl));
        let c = prev_char
            .and_then(|ch| self.ctx_habits.get(&ch))
            .and_then(|m| m.get(raw_code))
            .and_then(|m| m.get(surface))
            .map_or(0.0, |s| decay_weight_by_ticks(s.weight, s.last_tick, tick, hl));
        let sum = g + c;
        if sum == 0.0 { 0.0 } else { sum.clamp(MIN_SPAN_DELTA, MAX_SPAN_DELTA) }
    }

    #[inline]
    pub(crate) fn hlc_observe(&mut self, ts: u64, gen: u64) {
        self.hlc_ts = self.hlc_ts.max(ts.min(MAX_PERSISTENT_U64));
        self.causal_gen = self.causal_gen.max(gen.min(MAX_PERSISTENT_U64));
    }

    #[inline]
    pub(crate) fn preview_next_hlc(&self, wall_ts: u64) -> (u64, u64) {
        let next_ts = wall_ts.min(MAX_PERSISTENT_U64).max(self.hlc_ts);
        let next_gen = self.causal_gen.saturating_add(1).min(MAX_PERSISTENT_U64);
        (next_ts, next_gen)
    }

    #[inline]
    pub(crate) fn alloc_hlc(&mut self, wall_ts: u64) -> (u64, u64) {
        let (t, g) = self.preview_next_hlc(wall_ts);
        self.hlc_ts = t;
        self.causal_gen = g;
        (t, g)
    }

    #[inline]
    fn scheme_draft_count(&self, scheme: InputScheme) -> usize {
        self.draft_phrases
            .iter()
            .filter(|(rc, _)| scheme_of_raw_code(rc) == scheme)
            .map(|(_, m)| m.len())
            .sum()
    }

    #[inline]
    pub(crate) fn has_any_learning_state(&self) -> bool {
        !self.global_habits.is_empty()
            || !self.ctx_habits.is_empty()
            || !self.bigrams.is_empty()
            || !self.negative_feedback.is_empty()
            || !self.personal_entities.is_empty()
            || !self.draft_phrases.is_empty()
    }

    #[inline]
    pub(crate) fn query_bigram_bonus(&self, scheme: InputScheme, l: char, r: char, tick: u64, hl: u64) -> f64 {
        self.bigrams.get(&(scheme, l, r)).map_or(0.0, |b| decay_weight_by_ticks(b.weight, b.last_tick, tick, hl).clamp(0.0, MAX_BIGRAM_BONUS))
    }

    #[inline]
    pub(crate) fn index_multichar_reject(&mut self, rej: &str) {
        if let Some((tail_ch, len)) = multichar_cjk_tail_and_len(rej) {
            self.reject_tail_max_len
                .entry(tail_ch)
                .and_modify(|m| *m = (*m).max(len))
                .or_insert(len);
        }
    }

    pub(crate) fn rebuild_reject_tail_index(&mut self) {
        self.reject_tail_max_len.clear();
        for by_pair in self.negative_feedback.values() {
            for ((rej, _), slot) in by_pair {
                if slot.weight > 0.0 {
                    if let Some((tail_ch, len)) = multichar_cjk_tail_and_len(rej) {
                        self.reject_tail_max_len
                            .entry(tail_ch)
                            .and_modify(|m| *m = (*m).max(len))
                            .or_insert(len);
                    }
                }
            }
        }
    }

    // B1/M2: All local writes, forgets, and clears allocate strictly-greater provenance through
    // the durable HLC pair `(hlc_ts, causal_gen)` via `alloc_hlc`/`preview_next_hlc` (which already
    // dominates every observed row, global clear, scheme floor, and forget tombstone).

    #[inline]
    pub(crate) fn paired_correction_delta(&self, raw_code: &str, surface: &str, tick: u64, hl: u64) -> f64 {
        let Some(pairs) = self.negative_feedback.get(raw_code) else { return 0.0 };
        let (mut pref_w, mut rej_w) = (0.0_f64, 0.0_f64);
        for ((rej, pref), s) in pairs {
            if s.weight <= 0.0 { continue; }
            if pref == surface { pref_w += decay_weight_by_ticks(s.weight, s.last_tick, tick, hl); }
            if rej == surface { rej_w += decay_weight_by_ticks(s.weight, s.last_tick, tick, hl); }
        }
        if pref_w == 0.0 && rej_w == 0.0 { 0.0 } else { compute_paired_correction_delta_weights(pref_w, rej_w) }
    }

    #[inline]
    pub(crate) fn paired_rejection_penalty_only(&self, raw_code: &str, surface: &str, tick: u64, hl: u64) -> f64 {
        let Some(pairs) = self.negative_feedback.get(raw_code) else { return 0.0 };
        let mut rej_w = 0.0_f64;
        for ((rej, _), s) in pairs {
            if s.weight <= 0.0 { continue; }
            if rej == surface { rej_w += decay_weight_by_ticks(s.weight, s.last_tick, tick, hl); }
        }
        compute_paired_rejection_penalty_only(rej_w)
    }

    #[inline]
    pub(crate) fn lookup_personal_entities(&self, raw_code: &str, tick: u64, hl: u64) -> Vec<(String, f64, u32)> {
        let Some(by_surf) = self.personal_entities.get(raw_code) else { return Vec::new() };
        let mut out: Vec<_> = by_surf
            .iter()
            .filter(|(_, s)| s.confirmations > 0 && s.weight > 0.0)
            .filter_map(|(surf, s)| {
                let d = decay_weight_by_ticks(s.weight, s.last_tick, tick, hl).clamp(0.0, MAX_ENTITY_WEIGHT);
                (d > 1e-6).then(|| (surf.clone(), d, s.confirmations))
            })
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.2.cmp(&a.2)).then_with(|| a.0.cmp(&b.0)));
        out
    }

    #[inline]
    pub(crate) fn lookup_personal_entities_by_prefix(
        &self,
        prefix_key: &str,
        tick: u64,
        hl: u64,
    ) -> Vec<(String, String, f64, u32)> {
        let Some(ent_codes) = self.entity_codes_by_prefix.get(prefix_key) else {
            return Vec::new();
        };
        let mut out: Vec<(String, String, f64, u32)> = Vec::new();
        for ent_rc in ent_codes {
            if let Some(by_surf) = self.personal_entities.get(ent_rc) {
                for (surf, s) in by_surf {
                    if s.confirmations > 0 && s.weight > 0.0 {
                        let d = decay_weight_by_ticks(s.weight, s.last_tick, tick, hl)
                            .clamp(0.0, MAX_ENTITY_WEIGHT);
                        if d > 1e-6 {
                            out.push((ent_rc.clone(), surf.clone(), d, s.confirmations));
                        }
                    }
                }
            }
        }
        out.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| b.3.cmp(&a.3))
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        out
    }

    pub(crate) fn lookup_personal_entities_by_first_chars(
        &self,
        scheme: InputScheme,
        first_chars: &[char],
        tick: u64,
        hl: u64,
    ) -> Vec<(String, String, f64, u32)> {
        if first_chars.is_empty() || self.entity_codes_by_first_char.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<(String, String, f64, u32)> = Vec::new();
        for &fc in first_chars {
            let Some(ent_codes) = self.entity_codes_by_first_char.get(&(scheme, fc)) else {
                continue;
            };
            for ent_rc in ent_codes {
                if let Some(by_surf) = self.personal_entities.get(ent_rc) {
                    for (surf, s) in by_surf {
                        if !surf.starts_with(fc) || s.confirmations == 0 || s.weight <= 0.0 {
                            continue;
                        }
                        let d = decay_weight_by_ticks(s.weight, s.last_tick, tick, hl)
                            .clamp(0.0, MAX_ENTITY_WEIGHT);
                        if d > 1e-6 && !out.iter().any(|(rc, sf, _, _)| rc == ent_rc && sf == surf) {
                            out.push((ent_rc.clone(), surf.clone(), d, s.confirmations));
                        }
                    }
                }
            }
        }
        out.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| b.3.cmp(&a.3))
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        out
    }

    pub(crate) fn list_personal_entities(&self, tick: u64, hl: u64) -> Vec<(String, String, u32, f64)> {
        let mut out: Vec<(String, String, u32, f64)> = Vec::new();
        for (rc, by_surf) in &self.personal_entities {
            for (surf, s) in by_surf {
                if s.confirmations > 0 && s.weight > 0.0 {
                    let d = decay_weight_by_ticks(s.weight, s.last_tick, tick, hl)
                        .clamp(0.0, MAX_ENTITY_WEIGHT);
                    if d > 1e-6 {
                        out.push((rc.clone(), surf.clone(), s.confirmations, d));
                    }
                }
            }
        }
        out.sort_by(|a, b| {
            b.3.total_cmp(&a.3)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        out
    }

    pub(crate) fn list_active_draft_phrases(&self, tick: u64) -> Vec<(String, String, u32, f64)> {
        let mut ranked: Vec<(String, String, u32, f64, u64)> = Vec::new();
        for (rc, by_surf) in &self.draft_phrases {
            let perm = self.personal_entities.get(rc);
            for (surf, s) in by_surf {
                if s.hits > 0
                    && tick.saturating_sub(s.last_tick) <= DRAFT_TTL_TICKS
                    && !perm.is_some_and(|pm| {
                        pm.get(surf.as_str())
                            .is_some_and(|p| p.confirmations > 0 && p.weight > 0.0)
                    })
                {
                    ranked.push((rc.clone(), surf.clone(), s.hits, s.pending_jump, s.last_tick));
                }
            }
        }
        ranked.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| b.4.cmp(&a.4))
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        ranked
            .into_iter()
            .map(|(rc, surf, hits, pending_jump, _)| (rc, surf, hits, pending_jump))
            .collect()
    }

    #[inline]
    pub(crate) fn has_active_draft(&self, raw_code: &str, surface: &str, tick: u64) -> bool {
        self.draft_phrases
            .get(raw_code)
            .and_then(|m| m.get(surface))
            .is_some_and(|s| s.hits > 0 && tick.saturating_sub(s.last_tick) <= DRAFT_TTL_TICKS)
    }

    #[inline]
    pub(crate) fn active_draft_pending_jump(
        &self,
        raw_code: &str,
        surface: &str,
        tick: u64,
    ) -> Option<(f64, u8)> {
        if self.is_raw_code_surface_hidden(raw_code, surface)
            || self
                .get_personal_entity(raw_code, surface)
                .is_some_and(|p| p.confirmations > 0 && p.weight > 0.0)
        {
            return None;
        }
        let s = self.draft_phrases.get(raw_code)?.get(surface)?;
        if s.hits == 0 || tick.saturating_sub(s.last_tick) > DRAFT_TTL_TICKS {
            return None;
        }
        let pending_jump = if s.pending_jump.is_finite() && s.pending_jump > 0.0 {
            s.pending_jump
        } else {
            0.0
        };
        Some((pending_jump, s.regime_tag))
    }

    #[inline]
    pub(crate) fn lookup_draft_phrases(&self, raw_code: &str, tick: u64) -> Vec<EntityLookupEntry> {
        let Some(by_surf) = self.draft_phrases.get(raw_code) else { return Vec::new() };
        let perm = self.personal_entities.get(raw_code);
        let mut out: Vec<_> = by_surf
            .iter()
            .filter(|(surf, s)| {
                s.hits > 0
                    && tick.saturating_sub(s.last_tick) <= DRAFT_TTL_TICKS
                    && !perm.is_some_and(|pm| pm.get(surf.as_str()).is_some_and(|p| p.confirmations > 0 && p.weight > 0.0))
            })
            .map(|(surf, s)| EntityLookupEntry {
                surface: surf.clone(),
                weight: DRAFT_ENTITY_WEIGHT_NATS,
                confirmations: s.hits,
                is_draft: true,
            })
            .collect();
        out.sort_by(|a, b| b.confirmations.cmp(&a.confirmations).then_with(|| a.surface.cmp(&b.surface)));
        out
    }

    fn remove_draft_phrase(&mut self, raw_code: &str, surface: &str) -> Option<DraftPhraseSlot> {
        let by_surf = self.draft_phrases.get_mut(raw_code)?;
        let removed = by_surf.remove(surface);
        if by_surf.is_empty() {
            self.draft_phrases.remove(raw_code);
        }
        removed
    }

    fn prune_draft_phrases(
        &mut self,
        tick: u64,
        protected: Option<(&str, &str)>,
        mutations: &mut SqliteBatchMutations,
    ) -> Vec<(String, String, DraftPhraseSlot)> {
        let mut expired: Vec<(String, String)> = Vec::new();
        for (rc, by_surf) in &self.draft_phrases {
            for (surf, s) in by_surf {
                if s.hits == 0 || tick.saturating_sub(s.last_tick) > DRAFT_TTL_TICKS {
                    expired.push((rc.clone(), surf.clone()));
                }
            }
        }
        for (rc, surf) in expired {
            self.remove_draft_phrase(&rc, &surf);
            mutations.drafts.push(RowMutation::Delete((rc, surf)));
        }

        let mut evicted: Vec<(String, String, DraftPhraseSlot)> = Vec::new();

        // 1. Per-code fanout cap (`MAX_DRAFT_FANOUT_PER_CODE = 10`).
        let oversized_codes: Vec<String> = self
            .draft_phrases
            .iter()
            .filter(|(_, m)| m.len() > MAX_DRAFT_FANOUT_PER_CODE)
            .map(|(rc, _)| rc.clone())
            .collect();
        for rc in oversized_codes {
            if let Some(by_surf) = self.draft_phrases.get(&rc) {
                let excess = by_surf.len().saturating_sub(MAX_DRAFT_FANOUT_PER_CODE);
                if excess > 0 {
                    let mut cands: Vec<(u32, u64, String)> = by_surf
                        .iter()
                        .filter(|(surf, _)| protected != Some((rc.as_str(), surf.as_str())))
                        .map(|(surf, s)| (s.hits, s.last_tick, surf.clone()))
                        .collect();
                    cands.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
                    for (_, _, surf) in cands.into_iter().take(excess) {
                        if let Some(slot) = self.remove_draft_phrase(&rc, &surf) {
                            mutations.drafts.push(RowMutation::Delete((rc.clone(), surf.clone())));
                            evicted.push((rc.clone(), surf, slot));
                        }
                    }
                }
            }
        }

        // 2. Per-scheme draft cap (`MAX_DRAFT_PHRASES_PER_SCHEME = 256` per scheme; R-M2),
        //    evicted by `(hits, last_tick, rc, surf)` strictly within each scheme's own quota.
        for scheme in [InputScheme::Tiger, InputScheme::MohuZrm] {
            let mut entries: Vec<(u32, u64, String, String)> = Vec::new();
            let mut scheme_total = 0usize;
            for (rc, by_surf) in &self.draft_phrases {
                if scheme_of_raw_code(rc) != scheme {
                    continue;
                }
                scheme_total += by_surf.len();
                for (surf, s) in by_surf {
                    if protected != Some((rc.as_str(), surf.as_str())) {
                        entries.push((s.hits, s.last_tick, rc.clone(), surf.clone()));
                    }
                }
            }
            if scheme_total > MAX_DRAFT_PHRASES_PER_SCHEME {
                entries.sort_by(|a, b| {
                    a.0.cmp(&b.0)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                        .then_with(|| a.3.cmp(&b.3))
                });
                for (_, _, rc, surf) in entries.into_iter().take(scheme_total - MAX_DRAFT_PHRASES_PER_SCHEME) {
                    if let Some(slot) = self.remove_draft_phrase(&rc, &surf) {
                        mutations.drafts.push(RowMutation::Delete((rc.clone(), surf.clone())));
                        evicted.push((rc, surf, slot));
                    }
                }
            }
        }

        evicted
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_draft_or_promote(
        &mut self,
        rc: &str,
        surf: &str,
        jump_nats: Option<f64>,
        regime_tag: u8,
        tick: u64,
        ts: u64,
        hl: u64,
    ) -> Option<(CommitUndoOps, SqliteBatchMutations)> {
        self.apply_draft_or_promote_opts(rc, surf, jump_nats, regime_tag, DraftWriteMode::StageOrPromote, &[], tick, ts, hl)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_draft_or_promote_opts(
        &mut self,
        rc: &str,
        surf: &str,
        jump_nats: Option<f64>,
        regime_tag: u8,
        mode: DraftWriteMode,
        dependent_rejections: &[(String, String)],
        tick: u64,
        ts: u64,
        hl: u64,
    ) -> Option<(CommitUndoOps, SqliteBatchMutations)> {
        if !is_valid_personal_entity(rc, surf) || self.is_raw_code_surface_hidden(rc, surf) {
            return None;
        }
        let mut undo = CommitUndoOps::default();
        let mut mutations = SqliteBatchMutations::default();
        if self.get_personal_entity(rc, surf).is_some_and(|s| s.confirmations > 0 && s.weight > 0.0) {
            if mode == DraftWriteMode::StageOnly {
                return None;
            }
            if self.remove_draft_phrase(rc, surf).is_some() {
                mutations.drafts.push(RowMutation::Delete((rc.to_string(), surf.to_string())));
                return Some((undo, mutations));
            }
            return None;
        }
        let prev = self.draft_phrases.get(rc).and_then(|m| m.get(surf)).copied();
        let active_prev = prev.filter(|s| s.hits > 0 && tick.saturating_sub(s.last_tick) <= DRAFT_TTL_TICKS);
        match mode {
            DraftWriteMode::PromoteActiveOnly if active_prev.is_none() => return None,
            DraftWriteMode::StageOnly if active_prev.is_some() => return None,
            _ => {}
        }
        let incoming_jump = jump_nats.filter(|g| g.is_finite() && *g > 0.0).unwrap_or(0.0);
        let (prev_hits, combined_jump) = match active_prev {
            None => (0, incoming_jump),
            Some(s) => {
                // Always prefer a valid current confirmation jump (even within the same regime);
                // fall back to historical `pending_jump` only when current confirmation has no gap,
                // capping cross-regime fallback at `CROSS_REGIME_JUMP_CAP_NATS`.
                let carried = if incoming_jump > 0.0 {
                    incoming_jump
                } else if s.regime_tag == regime_tag {
                    s.pending_jump
                } else {
                    s.pending_jump.min(CROSS_REGIME_JUMP_CAP_NATS)
                };
                (s.hits, carried)
            }
        };
        let new_hits = prev_hits.saturating_add(1);
        if new_hits >= DRAFT_PROMOTION_HITS && mode != DraftWriteMode::StageOnly {
            let cross_regime_cap = active_prev
                .is_some_and(|s| s.regime_tag != regime_tag && incoming_jump <= 0.0)
                .then_some(CROSS_REGIME_JUMP_CAP_NATS);
            let promote_jump = (combined_jump > 0.0).then_some(combined_jump);
            if let Some((entry, slot)) = self.apply_personal_entity_capped(rc, surf, promote_jump, cross_regime_cap, tick, ts, hl, &mut mutations) {
                undo.push(entry);
                mutations.entities.push(RowMutation::Upsert((rc.to_string(), surf.to_string()), slot));
                for (rej, pref) in dependent_rejections {
                    if let Some((nf_entry, nf_slot)) = self.apply_paired_correction(rc, rej, pref, tick, ts, hl, &mut mutations) {
                        undo.push(nf_entry);
                        mutations.neg_feedback.push(RowMutation::Upsert((rc.to_string(), rej.clone(), pref.clone()), nf_slot));
                    }
                }
            }
        } else {
            let (eff_ts, write_gen) = self.alloc_hlc(ts);
            let new_slot = DraftPhraseSlot {
                hits: new_hits,
                pending_jump: combined_jump,
                regime_tag,
                last_tick: tick,
                updated_at: eff_ts,
                write_gen,
            };
            self.draft_phrases
                .entry(rc.to_string())
                .or_default()
                .insert(surf.to_string(), new_slot);
            mutations.drafts.push(RowMutation::Upsert((rc.to_string(), surf.to_string()), new_slot));
            mutations.hlc = Some((self.hlc_ts, self.causal_gen));
            let _ = self.prune_draft_phrases(tick, Some((rc, surf)), &mut mutations);
            undo.push(UndoEntry::Draft {
                raw_code: rc.to_string(),
                surface: surf.to_string(),
                prev: active_prev,
                expected_ts: eff_ts,
                expected_gen: write_gen,
            });
        }
        Some((undo, mutations))
    }

    fn apply_commit_plan(&mut self, plan: PlannedCommit, tick: u64, ts: u64, hl: u64) -> (CommitUndoOps, SqliteBatchMutations) {
        let (mut undo, mut mutations) = (CommitUndoOps::default(), SqliteBatchMutations::default());
        for op in plan.habit_ops {
            if self.is_raw_code_surface_hidden(&op.raw_code, &op.surface) {
                continue;
            }
            let (eff_ts, write_gen) = self.alloc_hlc(ts);
            let prev = self.get_habit(&op.raw_code, op.context_prev, &op.surface);
            let (old_pos, old_lock, old_neg, wd) = prev.map_or((0, 0, 0, 0.0), |s| {
                (s.pos_hits, s.locked_hits, s.neg_hits, decay_weight_by_ticks(s.weight, s.last_tick, tick, hl))
            });
            let (new_pos, new_lock, new_neg) = (old_pos.saturating_add(op.pos_delta), old_lock.saturating_add(op.locked_delta), old_neg.saturating_add(op.neg_delta));
            let cap = if op.context_prev.is_none() && new_lock == 0 { MAX_MODALITY_GLOBAL_DELTA } else { MAX_SPAN_DELTA };
            let w_new = (wd + op.planned_weight_delta).clamp(MIN_SPAN_DELTA, cap);
            let ctx = ctx_str(op.context_prev);
            let slot = HabitSlot { pos_hits: new_pos, locked_hits: new_lock, neg_hits: new_neg, weight: w_new, last_tick: tick, updated_at: eff_ts, write_gen };
            self.put_habit_slot(&op.raw_code, &ctx, &op.surface, slot);
            mutations.habits.push(RowMutation::Upsert((op.raw_code.clone(), ctx, op.surface.clone()), slot));
            self.truncate_habit_bucket(&op.raw_code, op.context_prev, tick, hl, Some(&mut mutations));
            mutations.hlc = Some((self.hlc_ts, self.causal_gen));
            undo.push(UndoEntry::Habit {
                raw_code: op.raw_code,
                context_prev: op.context_prev,
                surface: op.surface,
                prev,
                expected_ts: eff_ts,
                expected_gen: write_gen,
            });
        }
        for (scheme, l, r) in plan.bigram_ops {
            let (eff_ts, write_gen) = self.alloc_hlc(ts);
            let prev = self.bigrams.get(&(scheme, l, r)).copied();
            let (old_hits, wd) = prev.map_or((0, 0.0), |s| (s.hits, decay_weight_by_ticks(s.weight, s.last_tick, tick, hl)));
            let w_new = (wd + BIGRAM_HIT_DELTA_NATS).clamp(0.0, MAX_BIGRAM_BONUS);
            let slot = BigramSlot { hits: old_hits.saturating_add(1), weight: w_new, last_tick: tick, updated_at: eff_ts, write_gen };
            self.bigrams.insert((scheme, l, r), slot);
            mutations.bigrams.push(RowMutation::Upsert((scheme, l, r), slot));
            mutations.hlc = Some((self.hlc_ts, self.causal_gen));
            undo.push(UndoEntry::Bigram {
                scheme,
                left_char: l,
                right_char: r,
                prev,
                expected_ts: eff_ts,
                expected_gen: write_gen,
            });
        }
        (undo, mutations)
    }

    pub(crate) fn apply_learning_batch_detailed(
        &mut self,
        batch: &LearningCommitBatch,
        tick: u64,
        ts: u64,
        hl: u64,
    ) -> (Vec<CommitUndoOps>, SqliteBatchMutations) {
        let mut per_action_undos = Vec::with_capacity(batch.actions.len());
        let mut mutations = SqliteBatchMutations::default();
        if batch.advance_tick {
            mutations.set_commit_tick = Some(tick);
        }
        for action in &batch.actions {
            let mut action_undo = CommitUndoOps::default();
            match action {
                LearningBatchAction::SpanOverride(rec) => {
                    if !self.is_raw_code_surface_hidden(&rec.raw_code, &rec.surface) {
                        let plan = plan_commit_ops(std::slice::from_ref(rec));
                        if !plan.habit_ops.is_empty() || !plan.bigram_ops.is_empty() {
                            let (mut u, mut m) = self.apply_commit_plan(plan, tick, ts, hl);
                            action_undo.extend_from(&mut u);
                            mutations.habits.append(&mut m.habits);
                            mutations.bigrams.append(&mut m.bigrams);
                            if m.hlc.is_some() {
                                mutations.hlc = Some((self.hlc_ts, self.causal_gen));
                            }
                        }
                    }
                }
                LearningBatchAction::PairedCorrection { raw_code, rejected, preferred } => {
                    if let Some((nf_entry, slot)) = self.apply_paired_correction(raw_code, rejected, preferred, tick, ts, hl, &mut mutations) {
                        action_undo.push(nf_entry);
                        mutations.neg_feedback.push(RowMutation::Upsert((raw_code.clone(), rejected.clone(), preferred.clone()), slot));
                    }
                }
                LearningBatchAction::PersonalEntity { raw_code, surface, jump_nats } => {
                    if let Some((ent_entry, slot)) = self.apply_personal_entity_capped(raw_code, surface, *jump_nats, None, tick, ts, hl, &mut mutations) {
                        action_undo.push(ent_entry);
                        mutations.entities.push(RowMutation::Upsert((raw_code.clone(), surface.clone()), slot));
                    }
                }
                LearningBatchAction::DraftOrPromote { raw_code, surface, jump_nats, regime_tag, mode, dependent_rejections } => {
                    if let Some((mut u, mut m)) = self.apply_draft_or_promote_opts(
                        raw_code, surface, *jump_nats, *regime_tag, *mode, dependent_rejections, tick, ts, hl,
                    ) {
                        action_undo.extend_from(&mut u);
                        mutations.entities.append(&mut m.entities);
                        mutations.drafts.append(&mut m.drafts);
                        mutations.neg_feedback.append(&mut m.neg_feedback);
                        if m.hlc.is_some() {
                            mutations.hlc = Some((self.hlc_ts, self.causal_gen));
                        }
                    }
                }
                LearningBatchAction::NegativeFeedback { prev_char, raw_code, surface } => {
                    let (mut neg_undos, mut m) = self.apply_negative_feedback(&[(*prev_char, raw_code.clone(), surface.clone())], tick, ts, hl);
                    action_undo.extend_from(&mut neg_undos);
                    mutations.habits.append(&mut m.habits);
                    if m.hlc.is_some() {
                        mutations.hlc = Some((self.hlc_ts, self.causal_gen));
                    }
                }
            }
            per_action_undos.push(action_undo);
        }
        (per_action_undos, mutations)
    }

    pub(crate) fn apply_revert_commit(&mut self, ops: &CommitUndoOps) -> SqliteBatchMutations {
        let mut mutations = SqliteBatchMutations::default();
        let mut neg_changed = false;
        for entry in ops.0.iter().rev() {
            match entry {
                UndoEntry::Habit { raw_code, context_prev, surface, prev, expected_ts, expected_gen } => {
                    let Some(cur) = self.get_habit(raw_code, *context_prev, surface) else { continue };
                    if (cur.updated_at, cur.write_gen) != (*expected_ts, *expected_gen) {
                        continue;
                    }
                    let ctx = ctx_str(*context_prev);
                    let restorable = prev.filter(|p| {
                        !self.is_raw_code_surface_hidden(raw_code, surface)
                            && !is_suppressed_by_tombstones(raw_code, surface, None, p.write_gen, p.updated_at, self.cleared_before_epoch, self.reset_floor, &self.scheme_floors, &self.forget_tombstones)
                    });
                    match restorable {
                        None => {
                            self.remove_habit(raw_code, *context_prev, surface);
                            mutations.habits.push(RowMutation::Delete((raw_code.clone(), ctx, surface.clone())));
                        }
                        Some(p) => {
                            self.put_habit_slot(raw_code, &ctx, surface, p);
                            mutations.habits.push(RowMutation::Upsert((raw_code.clone(), ctx, surface.clone()), p));
                        }
                    }
                }
                UndoEntry::Bigram { scheme, left_char, right_char, prev, expected_ts, expected_gen } => {
                    let key = (*scheme, *left_char, *right_char);
                    let Some(cur) = self.bigrams.get(&key).copied() else { continue };
                    if (cur.updated_at, cur.write_gen) != (*expected_ts, *expected_gen) {
                        continue;
                    }
                    let restorable = prev.filter(|p| {
                        !is_bigram_suppressed_by_tombstones(*scheme, *left_char, *right_char, p.write_gen, p.updated_at, self.cleared_before_epoch, self.reset_floor, &self.scheme_floors, &self.forget_tombstones)
                    });
                    match restorable {
                        None => {
                            self.bigrams.remove(&key);
                            mutations.bigrams.push(RowMutation::Delete(key));
                        }
                        Some(p) => {
                            self.bigrams.insert(key, p);
                            mutations.bigrams.push(RowMutation::Upsert(key, p));
                        }
                    }
                }
                UndoEntry::Entity { raw_code, surface, prev, displaced_draft, expected_ts, expected_gen } => {
                    let Some(cur) = self.get_personal_entity(raw_code, surface) else { continue };
                    if (cur.updated_at, cur.write_gen) != (*expected_ts, *expected_gen) {
                        continue;
                    }
                    let restorable = prev.filter(|p| {
                        !self.is_raw_code_surface_hidden(raw_code, surface)
                            && !is_suppressed_by_tombstones(raw_code, surface, None, p.write_gen, p.updated_at, self.cleared_before_epoch, self.reset_floor, &self.scheme_floors, &self.forget_tombstones)
                    });
                    match restorable {
                        None => {
                            self.remove_personal_entity(raw_code, surface);
                            mutations.entities.push(RowMutation::Delete((raw_code.clone(), surface.clone())));
                        }
                        Some(p) => {
                            self.put_personal_entity(raw_code, surface, p);
                            mutations.entities.push(RowMutation::Upsert((raw_code.clone(), surface.clone()), p));
                        }
                    }
                    if let Some(draft) = displaced_draft {
                        let d_scheme = scheme_of_raw_code(raw_code);
                        let code_len = self.draft_phrases.get(raw_code).map_or(0, HashMap::len);
                        if self.get_personal_entity(raw_code, surface).is_none()
                            && !self.is_raw_code_surface_hidden(raw_code, surface)
                            && self.draft_phrases.get(raw_code).and_then(|m| m.get(surface)).is_none()
                            && code_len < MAX_DRAFT_FANOUT_PER_CODE
                            && self.scheme_draft_count(d_scheme) < MAX_DRAFT_PHRASES_PER_SCHEME
                            && !is_draft_suppressed_by_tombstones(raw_code, surface, draft.write_gen, draft.updated_at, self.cleared_before_epoch, self.reset_floor, &self.scheme_floors, &self.forget_tombstones)
                        {
                            self.draft_phrases.entry(raw_code.clone()).or_default().insert(surface.clone(), *draft);
                            mutations.drafts.push(RowMutation::Upsert((raw_code.clone(), surface.clone()), *draft));
                        }
                    }
                }
                UndoEntry::NegFeedback { raw_code, rejected_surface, preferred_surface, prev, expected_ts, expected_gen } => {
                    let pair = (rejected_surface.clone(), preferred_surface.clone());
                    let Some(cur) = self.negative_feedback.get(raw_code).and_then(|m| m.get(&pair)).copied() else { continue };
                    if (cur.updated_at, cur.write_gen) != (*expected_ts, *expected_gen) {
                        continue;
                    }
                    neg_changed = true;
                    let restorable = prev.filter(|p| {
                        !self.is_raw_code_surface_hidden(raw_code, preferred_surface)
                            && !is_suppressed_by_tombstones(raw_code, rejected_surface, Some(preferred_surface.as_str()), p.write_gen, p.updated_at, self.cleared_before_epoch, self.reset_floor, &self.scheme_floors, &self.forget_tombstones)
                    });
                    match restorable {
                        None => {
                            if let Some(m) = self.negative_feedback.get_mut(raw_code) {
                                m.remove(&pair);
                                if m.is_empty() { self.negative_feedback.remove(raw_code); }
                            }
                            mutations.neg_feedback.push(RowMutation::Delete((raw_code.clone(), rejected_surface.clone(), preferred_surface.clone())));
                        }
                        Some(p) => {
                            self.negative_feedback.entry(raw_code.clone()).or_default().insert(pair, p);
                            mutations.neg_feedback.push(RowMutation::Upsert((raw_code.clone(), rejected_surface.clone(), preferred_surface.clone()), p));
                        }
                    }
                }
                UndoEntry::Draft { raw_code, surface, prev, expected_ts, expected_gen } => {
                    let Some(cur) = self.draft_phrases.get(raw_code).and_then(|m| m.get(surface)).copied() else { continue };
                    if (cur.updated_at, cur.write_gen) != (*expected_ts, *expected_gen) {
                        continue;
                    }
                    let restorable = prev.filter(|p| {
                        self.get_personal_entity(raw_code, surface).is_none()
                            && !self.is_raw_code_surface_hidden(raw_code, surface)
                            && !is_draft_suppressed_by_tombstones(raw_code, surface, p.write_gen, p.updated_at, self.cleared_before_epoch, self.reset_floor, &self.scheme_floors, &self.forget_tombstones)
                    });
                    match restorable {
                        None => {
                            if self.remove_draft_phrase(raw_code, surface).is_some() {
                                mutations.drafts.push(RowMutation::Delete((raw_code.clone(), surface.clone())));
                            }
                        }
                        Some(p) => {
                            self.draft_phrases.entry(raw_code.clone()).or_default().insert(surface.clone(), p);
                            mutations.drafts.push(RowMutation::Upsert((raw_code.clone(), surface.clone()), p));
                        }
                    }
                }
            }
        }
        if neg_changed {
            self.rebuild_reject_tail_index();
        }
        mutations
    }

    pub(crate) fn apply_negative_feedback(&mut self, spans: &[(Option<char>, String, String)], tick: u64, ts: u64, hl: u64) -> (CommitUndoOps, SqliteBatchMutations) {
        let mut undo = CommitUndoOps::default();
        let mut mutations = SqliteBatchMutations::default();
        let neg2_delta = -1.65 * 3.0_f64.ln();
        for (prev_char, raw_code, surface) in spans {
            if raw_code.is_empty() || surface.is_empty() || self.is_raw_code_surface_hidden(raw_code, surface) {
                continue;
            }
            let mut targets = [None, None];
            let mut len = 0usize;
            if !is_single_cjk_surface(surface) { targets[len] = None; len += 1; }
            if let Some(ch) = *prev_char { targets[len] = Some(ch); len += 1; }
            for &ctx_opt in &targets[..len] {
                let (eff_ts, write_gen) = self.alloc_hlc(ts);
                let prev = self.get_habit(raw_code, ctx_opt, surface);
                let (op, ol, on, wd) = prev.map_or((0, 0, 0, 0.0), |s| {
                    (s.pos_hits, s.locked_hits, s.neg_hits, decay_weight_by_ticks(s.weight, s.last_tick, tick, hl))
                });
                let base = if wd > 0.0 { (wd - 0.35).max(0.0) } else { wd };
                let cap = if ctx_opt.is_none() && ol == 0 { MAX_MODALITY_GLOBAL_DELTA } else { MAX_SPAN_DELTA };
                let w_new = (base + neg2_delta).clamp(MIN_SPAN_DELTA, cap);
                let ctx = ctx_str(ctx_opt);
                let slot = HabitSlot { pos_hits: op.saturating_sub(1), locked_hits: ol, neg_hits: on.saturating_add(2), weight: w_new, last_tick: tick, updated_at: eff_ts, write_gen };
                self.put_habit_slot(raw_code, &ctx, surface, slot);
                mutations.habits.push(RowMutation::Upsert((raw_code.clone(), ctx, surface.clone()), slot));
                self.truncate_habit_bucket(raw_code, ctx_opt, tick, hl, Some(&mut mutations));
                mutations.hlc = Some((self.hlc_ts, self.causal_gen));
                undo.push(UndoEntry::Habit {
                    raw_code: raw_code.clone(),
                    context_prev: ctx_opt,
                    surface: surface.clone(),
                    prev,
                    expected_ts: eff_ts,
                    expected_gen: write_gen,
                });
            }
        }
        (undo, mutations)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_paired_correction(
        &mut self,
        rc: &str,
        rej: &str,
        pref: &str,
        tick: u64,
        ts: u64,
        hl: u64,
        mutations: &mut SqliteBatchMutations,
    ) -> Option<(UndoEntry, NegFeedbackSlot)> {
        if rc.is_empty()
            || rej.is_empty()
            || pref.is_empty()
            || rej == pref
            || (is_single_cjk_surface(rej) && is_single_cjk_surface(pref))
            || self.is_raw_code_surface_hidden(rc, pref)
        {
            return None;
        }
        let (eff_ts, write_gen) = self.alloc_hlc(ts);
        let key = (rej.to_string(), pref.to_string());
        let prev = self.negative_feedback.get(rc).and_then(|m| m.get(&key)).copied();
        let (oc, wd) = prev.map_or((0, 0.0), |s| (s.count, decay_weight_by_ticks(s.weight, s.last_tick, tick, hl)));
        let (nc, wn) = (oc.saturating_add(1), (wd + 1.0).min(1_000.0));
        let slot = NegFeedbackSlot { count: nc, weight: wn, last_tick: tick, updated_at: eff_ts, write_gen };
        self.negative_feedback.entry(rc.to_string()).or_default().insert(key, slot);
        self.index_multichar_reject(rej);
        mutations.hlc = Some((self.hlc_ts, self.causal_gen));
        Some((
            UndoEntry::NegFeedback {
                raw_code: rc.to_string(),
                rejected_surface: rej.to_string(),
                preferred_surface: pref.to_string(),
                prev,
                expected_ts: eff_ts,
                expected_gen: write_gen,
            },
            slot,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_personal_entity_capped(
        &mut self,
        rc: &str,
        surf: &str,
        jump_nats: Option<f64>,
        delta_cap: Option<f64>,
        tick: u64,
        ts: u64,
        hl: u64,
        mutations: &mut SqliteBatchMutations,
    ) -> Option<(UndoEntry, PersonalEntitySlot)> {
        if !is_valid_personal_entity(rc, surf) || self.is_raw_code_surface_hidden(rc, surf) { return None; }
        let (eff_ts, write_gen) = self.alloc_hlc(ts);
        let jump = jump_nats.filter(|g| g.is_finite() && *g > 0.0).map_or(0.0, |g| g.clamp(0.8, 5.5));
        let max_delta = delta_cap.unwrap_or(MAX_ENTITY_WEIGHT).min(MAX_ENTITY_WEIGHT);
        let delta_w = (STANDARD_ENTITY_DELTA_NATS + jump).min(max_delta);
        let prev = self.get_personal_entity(rc, surf);
        let (oc, wd) = prev.map_or((0, 0.0), |s| (s.confirmations, decay_weight_by_ticks(s.weight, s.last_tick, tick, hl)));
        let (nc, wn) = (oc.saturating_add(1), (wd + delta_w).clamp(0.0, MAX_ENTITY_WEIGHT));
        let slot = PersonalEntitySlot { weight: wn, confirmations: nc, last_tick: tick, updated_at: eff_ts, write_gen };
        self.put_personal_entity(rc, surf, slot);
        mutations.hlc = Some((self.hlc_ts, self.causal_gen));
        let displaced_draft = self.remove_draft_phrase(rc, surf).map(|removed| {
            mutations.drafts.push(RowMutation::Delete((rc.to_string(), surf.to_string())));
            removed
        }).filter(|d| d.hits > 0 && tick.saturating_sub(d.last_tick) <= DRAFT_TTL_TICKS);
        Some((
            UndoEntry::Entity {
                raw_code: rc.to_string(),
                surface: surf.to_string(),
                prev,
                displaced_draft,
                expected_ts: eff_ts,
                expected_gen: write_gen,
            },
            slot,
        ))
    }

    pub(crate) fn plan_forget_habit_for_scheme(
        &self,
        query: &str,
        scheme: Option<InputScheme>,
        forgotten_at: u64,
        tomb_reset_floor: u64,
        hlc_ts: u64,
        causal_gen: u64,
    ) -> (usize, SqliteBatchMutations) {
        let mut mutations = SqliteBatchMutations::default();
        let mut deleted = 0usize;
        let matches_code_or_surf = |rc: &str, surf: &str| {
            forget_scheme_raw_match(rc, query, scheme)
                || (forget_scheme_surface_scope(rc, scheme) && surf == query)
        };
        self.for_each_habit(|rc, ctx, surf, _| {
            if matches_code_or_surf(rc, surf) {
                mutations.habits.push(RowMutation::Delete((rc.to_string(), ctx.to_string(), surf.to_string())));
                deleted += 1;
            }
        });
        for (rc, by_pair) in &self.negative_feedback {
            let raw_hit = forget_scheme_raw_match(rc, query, scheme);
            let scope_hit = forget_scheme_surface_scope(rc, scheme);
            for (rej, pref) in by_pair.keys() {
                if raw_hit || (scope_hit && (rej == query || pref == query)) {
                    mutations.neg_feedback.push(RowMutation::Delete((rc.clone(), rej.clone(), pref.clone())));
                    deleted += 1;
                }
            }
        }
        for (rc, by_surf) in &self.personal_entities {
            for surf in by_surf.keys() {
                if matches_code_or_surf(rc, surf) {
                    mutations.entities.push(RowMutation::Delete((rc.clone(), surf.clone())));
                    deleted += 1;
                }
            }
        }
        let bg_target = forget_bigram_target(query);
        for (rc, by_surf) in &self.draft_phrases {
            for surf in by_surf.keys() {
                let cjk_hit = matches!(bg_target, ForgetBigramTarget::SingleCjk(c) if forget_scheme_surface_scope(rc, scheme) && surf.contains(c));
                if matches_code_or_surf(rc, surf) || cjk_hit {
                    mutations.drafts.push(RowMutation::Delete((rc.clone(), surf.clone())));
                    deleted += 1;
                }
            }
        }
        match &bg_target {
            ForgetBigramTarget::None => {}
            ForgetBigramTarget::SingleCjk(c) => {
                for &(sc, l, r) in self.bigrams.keys() {
                    if scheme.is_none_or(|t| sc == t) && (l == *c || r == *c) {
                        mutations.bigrams.push(RowMutation::Delete((sc, l, r)));
                        deleted += 1;
                    }
                }
            }
            ForgetBigramTarget::Pairs(pairs) => {
                for &(sc, l, r) in self.bigrams.keys() {
                    if scheme.is_none_or(|t| sc == t) && pairs.contains(&(l, r)) {
                        mutations.bigrams.push(RowMutation::Delete((sc, l, r)));
                        deleted += 1;
                    }
                }
            }
        }
        let (eff_ts, eff_rf) = self
            .forget_tombstones
            .get(&(query.to_string(), scheme))
            .map_or((forgotten_at, tomb_reset_floor), |t| {
                floor_max(t.forgotten_at_secs, t.reset_floor, forgotten_at, tomb_reset_floor)
            });
        mutations.upsert_forget_tombstone = Some(UserSyncForgetTombstone {
            query: query.to_string(),
            scheme,
            forgotten_at_secs: eff_ts,
            reset_floor: eff_rf,
        });
        mutations.hlc = Some((hlc_ts.max(eff_ts), causal_gen.max(eff_rf)));
        (deleted, mutations)
    }

    pub(crate) fn clear_all_habits(&mut self, cleared_at: u64, reset_floor: u64, hlc_ts: u64, causal_gen: u64, clear_phrases: bool, clear_notebook: bool) {
        self.global_habits.clear();
        self.ctx_habits.clear();
        self.ctx_prevs_by_code.clear();
        self.bigrams.clear();
        self.negative_feedback.clear();
        self.reject_tail_max_len.clear();
        self.personal_entities.clear();
        self.entity_codes_by_prefix.clear();
        self.entity_codes_by_first_char.clear();
        self.draft_phrases.clear();
        let (eff_ce, eff_rf) = floor_max(self.cleared_before_epoch, self.reset_floor, cleared_at, reset_floor);
        self.cleared_before_epoch = eff_ce.min(MAX_PERSISTENT_U64);
        self.reset_floor = eff_rf.min(MAX_PERSISTENT_U64);
        self.hlc_observe(self.cleared_before_epoch, self.reset_floor);
        self.hlc_observe(hlc_ts, causal_gen);
        self.scheme_floors.retain(|_, sf| {
            !floor_dominated_by(sf.cleared_before_epoch, sf.reset_floor, self.cleared_before_epoch, self.reset_floor)
        });
        self.forget_tombstones.retain(|_, t| {
            !floor_dominated_by(t.forgotten_at_secs, t.reset_floor, self.cleared_before_epoch, self.reset_floor)
        });
        if clear_phrases { self.phrases.clear(); self.inline_by_code.clear(); }
        if clear_notebook { self.notebook.clear(); }
    }

    pub(crate) fn plan_clear_scheme_habits(
        &self,
        scheme: InputScheme,
        cleared_at: u64,
        scheme_reset_floor: u64,
        hlc_ts: u64,
        causal_gen: u64,
        clear_inline_phrases: bool,
    ) -> (usize, SqliteBatchMutations) {
        let mut mutations = SqliteBatchMutations::default();
        let mut removed = 0usize;
        self.for_each_habit(|rc, ctx, surf, _| {
            if forget_scheme_surface_scope(rc, Some(scheme)) {
                mutations.habits.push(RowMutation::Delete((rc.to_string(), ctx.to_string(), surf.to_string())));
                removed += 1;
            }
        });
        for &(sc, l, r) in self.bigrams.keys() {
            if sc == scheme {
                mutations.bigrams.push(RowMutation::Delete((sc, l, r)));
                removed += 1;
            }
        }
        for (rc, by_pair) in &self.negative_feedback {
            if forget_scheme_surface_scope(rc, Some(scheme)) {
                for (rej, pref) in by_pair.keys() {
                    mutations.neg_feedback.push(RowMutation::Delete((rc.clone(), rej.clone(), pref.clone())));
                    removed += 1;
                }
            }
        }
        for (rc, by_surf) in &self.personal_entities {
            if forget_scheme_surface_scope(rc, Some(scheme)) {
                for surf in by_surf.keys() {
                    mutations.entities.push(RowMutation::Delete((rc.clone(), surf.clone())));
                    removed += 1;
                }
            }
        }
        for (rc, by_surf) in &self.draft_phrases {
            if forget_scheme_surface_scope(rc, Some(scheme)) {
                for surf in by_surf.keys() {
                    mutations.drafts.push(RowMutation::Delete((rc.clone(), surf.clone())));
                    removed += 1;
                }
            }
        }
        if clear_inline_phrases {
            for p in &self.phrases {
                if !p.code.starts_with('/') && !p.code.starts_with(';') && forget_scheme_surface_scope(&p.code, Some(scheme)) {
                    mutations.delete_phrase_ids.push(p.id);
                    removed += 1;
                }
            }
        }
        let (eff_ts, eff_rf) = self
            .scheme_floors
            .get(&scheme)
            .map_or((cleared_at, scheme_reset_floor), |sf| {
                floor_max(sf.cleared_before_epoch, sf.reset_floor, cleared_at, scheme_reset_floor)
            });
        mutations.upsert_scheme_floor = Some(UserSyncSchemeFloor {
            scheme,
            cleared_before_epoch: eff_ts,
            reset_floor: eff_rf,
        });
        mutations.hlc = Some((hlc_ts.max(eff_ts), causal_gen.max(eff_rf)));
        (removed, mutations)
    }

    pub(crate) fn apply_mutations(&mut self, m: &SqliteBatchMutations) {
        if let Some((t, g)) = m.hlc {
            self.hlc_observe(t, g);
        }
        for item in &m.habits {
            match item {
                RowMutation::Delete((rc, ctx, surf)) => {
                    if let Some(ctx_opt) = parse_context_prev(ctx) {
                        self.remove_habit(rc, ctx_opt, surf);
                    }
                }
                RowMutation::Upsert((rc, ctx, surf), slot) => {
                    self.put_habit_slot(rc, ctx, surf, *slot);
                }
            }
        }
        for item in &m.bigrams {
            match item {
                RowMutation::Delete(k) => { self.bigrams.remove(k); }
                RowMutation::Upsert(k, slot) => { self.bigrams.insert(*k, *slot); }
            }
        }
        for item in &m.neg_feedback {
            match item {
                RowMutation::Delete((rc, rej, pref)) => {
                    if let Some(by_pair) = self.negative_feedback.get_mut(rc) {
                        by_pair.remove(&(rej.clone(), pref.clone()));
                        if by_pair.is_empty() { self.negative_feedback.remove(rc); }
                    }
                }
                RowMutation::Upsert((rc, rej, pref), slot) => {
                    self.negative_feedback.entry(rc.clone()).or_default().insert((rej.clone(), pref.clone()), *slot);
                }
            }
        }
        for item in &m.entities {
            match item {
                RowMutation::Delete((rc, surf)) => { self.remove_personal_entity(rc, surf); }
                RowMutation::Upsert((rc, surf), slot) => {
                    self.remove_draft_phrase(rc, surf);
                    self.put_personal_entity(rc, surf, *slot);
                }
            }
        }
        for item in &m.drafts {
            match item {
                RowMutation::Delete((rc, surf)) => { self.remove_draft_phrase(rc, surf); }
                RowMutation::Upsert((rc, surf), slot) => {
                    self.draft_phrases.entry(rc.clone()).or_default().insert(surf.clone(), *slot);
                }
            }
        }
        for item in &m.overrides {
            match item {
                RowMutation::Delete((sc, surf)) => {
                    if let Some(by_surf) = self.candidate_overrides.get_mut(sc) {
                        by_surf.remove(surf);
                        if by_surf.is_empty() { self.candidate_overrides.remove(sc); }
                    }
                }
                RowMutation::Upsert((sc, surf), slot) => {
                    self.put_candidate_override(sc, surf, *slot);
                }
            }
        }
        if !m.delete_phrase_ids.is_empty() {
            let del: HashSet<i64> = m.delete_phrase_ids.iter().copied().collect();
            self.phrases.retain(|p| !del.contains(&p.id));
            self.rebuild_inline_phrases();
        }
        if let Some(ft) = &m.upsert_forget_tombstone {
            self.hlc_observe(ft.forgotten_at_secs, ft.reset_floor);
            self.forget_tombstones.insert((ft.query.clone(), ft.scheme), ft.clone());
        }
        if let Some(sf) = &m.upsert_scheme_floor {
            self.hlc_observe(sf.cleared_before_epoch, sf.reset_floor);
            self.scheme_floors.insert(sf.scheme, sf.clone());
            self.forget_tombstones.retain(|_, t| {
                !(t.scheme == Some(sf.scheme)
                    && floor_dominated_by(t.forgotten_at_secs, t.reset_floor, sf.cleared_before_epoch, sf.reset_floor))
            });
        }
        self.rebuild_reject_tail_index();
        self.rebuild_rescue_indexes();
    }

    pub(crate) fn export_sync_snapshot(&self, tick: u64, now_secs: u64, hl: u64) -> UserSyncSnapshot {
        let mut habits = Vec::with_capacity(self.total_habit_count());
        self.for_each_habit(|rc, ctx, surf, s| {
            let d = decay_weight_by_ticks(s.weight, s.last_tick, tick, hl);
            if d.abs() > 1e-9 {
                habits.push(UserSyncHabit {
                    raw_code: rc.to_string(), context_prev: ctx.to_string(), surface: surf.to_string(),
                    pos_hits: s.pos_hits, locked_hits: s.locked_hits, neg_hits: s.neg_hits, updated_at: s.updated_at, effective_weight: Some(d), write_gen: s.write_gen, orig_weight: Some(d),
                });
            }
        });
        habits.sort_by(|a, b| a.raw_code.cmp(&b.raw_code).then_with(|| a.context_prev.cmp(&b.context_prev)).then_with(|| a.surface.cmp(&b.surface)));

        let mut bigrams: Vec<_> = self.bigrams.iter().filter_map(|(&(scheme, l, r), s)| {
            let d = decay_weight_by_ticks(s.weight, s.last_tick, tick, hl);
            (d > 1e-9).then(|| UserSyncBigram { scheme, left_char: l.to_string(), right_char: r.to_string(), hits: s.hits, updated_at: s.updated_at, effective_weight: Some(d), write_gen: s.write_gen, orig_weight: Some(d) })
        }).collect();
        bigrams.sort_by(|a, b| a.scheme.as_str().cmp(b.scheme.as_str()).then_with(|| a.left_char.cmp(&b.left_char)).then_with(|| a.right_char.cmp(&b.right_char)));

        let mut negative_feedback = Vec::new();
        for (rc, by_pair) in &self.negative_feedback {
            for ((rej, pref), s) in by_pair {
                let d = decay_weight_by_ticks(s.weight, s.last_tick, tick, hl);
                if d > 1e-9 {
                    negative_feedback.push(UserSyncNegativeFeedback {
                        raw_code: rc.clone(), rejected_surface: rej.clone(), preferred_surface: pref.clone(), count: s.count, updated_at: s.updated_at, effective_weight: Some(d), write_gen: s.write_gen, orig_weight: Some(d),
                    });
                }
            }
        }
        negative_feedback.sort_by(|a, b| a.raw_code.cmp(&b.raw_code).then_with(|| a.rejected_surface.cmp(&b.rejected_surface)).then_with(|| a.preferred_surface.cmp(&b.preferred_surface)));

        let mut personal_entities = Vec::with_capacity(self.total_personal_entity_count());
        for (rc, by_surf) in &self.personal_entities {
            for (surf, s) in by_surf {
                let d = decay_weight_by_ticks(s.weight, s.last_tick, tick, hl);
                if d > 1e-9 && s.confirmations > 0 {
                    personal_entities.push(UserSyncPersonalEntity { raw_code: rc.clone(), surface: surf.clone(), effective_weight: d, confirmations: s.confirmations, updated_at: s.updated_at, write_gen: s.write_gen, orig_weight: Some(d) });
                }
            }
        }
        personal_entities.sort_by(|a, b| a.raw_code.cmp(&b.raw_code).then_with(|| a.surface.cmp(&b.surface)));

        let mut scheme_floors: Vec<UserSyncSchemeFloor> = self.scheme_floors.values().cloned().collect();
        scheme_floors.sort_by(|a, b| a.scheme.as_str().cmp(b.scheme.as_str()));

        let mut forget_tombstones: Vec<UserSyncForgetTombstone> = self.forget_tombstones.values().cloned().collect();
        forget_tombstones.sort_by(|a, b| {
            a.query
                .cmp(&b.query)
                .then_with(|| a.scheme.map(InputScheme::as_str).cmp(&b.scheme.map(InputScheme::as_str)))
        });

        let mut candidate_overrides: Vec<UserSyncCandidateOverride> = Vec::new();
        for (sc, by_surf) in &self.candidate_overrides {
            for (surf, s) in by_surf {
                candidate_overrides.push(UserSyncCandidateOverride {
                    scheme_code: sc.clone(),
                    surface: surf.clone(),
                    op_kind: s.op_kind,
                    pin_slot: s.pin_slot,
                    updated_at: s.updated_at,
                    write_gen: s.write_gen,
                });
            }
        }
        candidate_overrides.sort_by(|a, b| a.scheme_code.cmp(&b.scheme_code).then_with(|| a.surface.cmp(&b.surface)));

        UserSyncSnapshot {
            version: SYNC_SNAPSHOT_VERSION,
            exported_at_secs: now_secs,
            cleared_before_epoch: self.cleared_before_epoch,
            reset_floor: self.reset_floor,
            scheme_floors,
            forget_tombstones,
            habits,
            bigrams,
            negative_feedback,
            personal_entities,
            candidate_overrides,
        }
    }

    pub(crate) fn plan_import_sync_snapshot(&self, snapshot: &UserSyncSnapshot, tick: u64, hl: u64) -> SyncImportPlan {
        let is_legacy = snapshot.version < MIN_CAUSAL_SYNC_VERSION;
        let incoming_global_rf = if is_legacy { 0 } else { snapshot.reset_floor };
        let (effective_cleared, effective_reset_floor) = floor_max(
            self.cleared_before_epoch,
            self.reset_floor,
            snapshot.cleared_before_epoch,
            incoming_global_rf,
        );
        let (mut hlc_t, mut hlc_g) = (self.hlc_ts, self.causal_gen);
        let obs = |ht: &mut u64, hg: &mut u64, t: u64, g: u64| {
            *ht = (*ht).max(t.min(MAX_PERSISTENT_U64));
            *hg = (*hg).max(g.min(MAX_PERSISTENT_U64));
        };
        obs(&mut hlc_t, &mut hlc_g, effective_cleared, effective_reset_floor);
        obs(&mut hlc_t, &mut hlc_g, snapshot.cleared_before_epoch, snapshot.reset_floor);

        let mut scheme_floors = self.scheme_floors.clone();
        for sf in &snapshot.scheme_floors {
            obs(&mut hlc_t, &mut hlc_g, sf.cleared_before_epoch, sf.reset_floor);
            let norm_rf = if is_legacy { 0 } else { sf.reset_floor };
            match scheme_floors.get_mut(&sf.scheme) {
                Some(cur) => {
                    let (e, g) = floor_max(cur.cleared_before_epoch, cur.reset_floor, sf.cleared_before_epoch, norm_rf);
                    cur.cleared_before_epoch = e;
                    cur.reset_floor = g;
                }
                None => {
                    scheme_floors.insert(
                        sf.scheme,
                        UserSyncSchemeFloor {
                            scheme: sf.scheme,
                            cleared_before_epoch: sf.cleared_before_epoch,
                            reset_floor: norm_rf,
                        },
                    );
                }
            }
        }
        scheme_floors.retain(|_, sf| {
            !floor_dominated_by(sf.cleared_before_epoch, sf.reset_floor, effective_cleared, effective_reset_floor)
        });

        let mut forget_tombstones = self.forget_tombstones.clone();
        for ft in &snapshot.forget_tombstones {
            if ft.query.is_empty() { continue; }
            obs(&mut hlc_t, &mut hlc_g, ft.forgotten_at_secs, ft.reset_floor);
            let norm_rf = if is_legacy { 0 } else { ft.reset_floor };
            let key = (ft.query.clone(), ft.scheme);
            match forget_tombstones.get_mut(&key) {
                Some(cur) => {
                    let (e, g) = floor_max(cur.forgotten_at_secs, cur.reset_floor, ft.forgotten_at_secs, norm_rf);
                    cur.forgotten_at_secs = e;
                    cur.reset_floor = g;
                }
                None => {
                    forget_tombstones.insert(
                        key,
                        UserSyncForgetTombstone {
                            query: ft.query.clone(),
                            scheme: ft.scheme,
                            forgotten_at_secs: ft.forgotten_at_secs,
                            reset_floor: norm_rf,
                        },
                    );
                }
            }
        }
        forget_tombstones.retain(|_, t| {
            if floor_dominated_by(t.forgotten_at_secs, t.reset_floor, effective_cleared, effective_reset_floor) {
                return false;
            }
            !t.scheme.is_some_and(|sc| {
                scheme_floors.get(&sc).is_some_and(|sf| {
                    floor_dominated_by(t.forgotten_at_secs, t.reset_floor, sf.cleared_before_epoch, sf.reset_floor)
                })
            })
        });

        for h in &snapshot.habits { obs(&mut hlc_t, &mut hlc_g, h.updated_at, h.write_gen); }
        for b in &snapshot.bigrams { obs(&mut hlc_t, &mut hlc_g, b.updated_at, b.write_gen); }
        for nf in &snapshot.negative_feedback { obs(&mut hlc_t, &mut hlc_g, nf.updated_at, nf.write_gen); }
        for ent in &snapshot.personal_entities { obs(&mut hlc_t, &mut hlc_g, ent.updated_at, ent.write_gen); }
        for ov in &snapshot.candidate_overrides { obs(&mut hlc_t, &mut hlc_g, ov.updated_at, ov.write_gen); }

        let mut plan = SyncImportPlan {
            effective_cleared,
            effective_reset_floor,
            effective_hlc_ts: hlc_t,
            effective_causal_gen: hlc_g,
            ..SyncImportPlan::default()
        };

        // 0. Merge `candidate_overrides` first via causal LWW on canonical Simplified surfaces.
        let mut merged_overrides = self.candidate_overrides.clone();
        for ov in &snapshot.candidate_overrides {
            let canon_surf = traditional_to_simplified(ov.surface.trim());
            if ov.scheme_code.is_empty() || canon_surf.is_empty() || ov.op_kind > CANDIDATE_OVERRIDE_OP_HIDE {
                continue;
            }
            let incoming = CandidateOverrideSlot {
                op_kind: ov.op_kind,
                pin_slot: if ov.op_kind == CANDIDATE_OVERRIDE_OP_PIN { ov.pin_slot } else { 0 },
                updated_at: ov.updated_at,
                write_gen: ov.write_gen,
            };
            let existing = merged_overrides.get(&ov.scheme_code).and_then(|m| m.get(&canon_surf)).copied();
            if let Some(winner) = crdt_join_candidate_override(existing, incoming) {
                merged_overrides.entry(ov.scheme_code.clone()).or_default().insert(canon_surf.clone(), winner);
                plan.mutations.overrides.push(RowMutation::Upsert((ov.scheme_code.clone(), canon_surf), winner));
                plan.candidate_overrides_merged += 1;
            }
        }

        // 1. Emit Deletes for local rows suppressed by merged tombstones/floors or active Hides.
        self.for_each_habit(|rc, ctx, surf, s| {
            if is_raw_code_surface_hidden_in_map(&merged_overrides, rc, surf)
                || is_suppressed_by_tombstones(rc, surf, None, s.write_gen, s.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones)
            {
                plan.mutations.habits.push(RowMutation::Delete((rc.to_string(), ctx.to_string(), surf.to_string())));
            }
        });
        for (&(scheme, l, r), s) in &self.bigrams {
            if is_bigram_suppressed_by_tombstones(scheme, l, r, s.write_gen, s.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones) {
                plan.mutations.bigrams.push(RowMutation::Delete((scheme, l, r)));
            }
        }
        for (rc, by_pair) in &self.negative_feedback {
            for ((rej, pref), s) in by_pair {
                if is_raw_code_surface_hidden_in_map(&merged_overrides, rc, pref)
                    || is_suppressed_by_tombstones(rc, rej, Some(pref.as_str()), s.write_gen, s.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones)
                {
                    plan.mutations.neg_feedback.push(RowMutation::Delete((rc.clone(), rej.clone(), pref.clone())));
                }
            }
        }
        for (rc, by_surf) in &self.personal_entities {
            for (surf, s) in by_surf {
                if is_raw_code_surface_hidden_in_map(&merged_overrides, rc, surf)
                    || is_suppressed_by_tombstones(rc, surf, None, s.write_gen, s.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones)
                {
                    plan.mutations.entities.push(RowMutation::Delete((rc.clone(), surf.clone())));
                }
            }
        }
        for (rc, by_surf) in &self.draft_phrases {
            for (surf, s) in by_surf {
                if is_raw_code_surface_hidden_in_map(&merged_overrides, rc, surf)
                    || is_draft_suppressed_by_tombstones(rc, surf, s.write_gen, s.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones)
                {
                    plan.mutations.drafts.push(RowMutation::Delete((rc.clone(), surf.clone())));
                }
            }
        }

        // 2. Merge incoming rows and enforce <= 10 habit fanout per bucket.
        let mut staged_habits_by_bucket: HashMap<(String, Option<char>), HashMap<String, HabitSlot>> = HashMap::new();
        for h in &snapshot.habits {
            if h.raw_code.is_empty()
                || h.surface.is_empty()
                || is_raw_code_surface_hidden_in_map(&merged_overrides, &h.raw_code, &h.surface)
                || is_suppressed_by_tombstones(&h.raw_code, &h.surface, None, h.write_gen, h.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones)
            {
                continue;
            }
            let Some(ctx_opt) = parse_context_prev(&h.context_prev) else { continue };
            let raw_w = h.effective_weight.unwrap_or_else(|| compute_legacy_habit_weight(&h.context_prev, h.pos_hits, h.locked_hits, h.neg_hits));
            if !raw_w.is_finite() || raw_w.abs() <= 1e-9 { continue; }
            let bucket_key = (h.raw_code.clone(), ctx_opt);
            let existing = staged_habits_by_bucket
                .get(&bucket_key)
                .and_then(|m| m.get(&h.surface))
                .copied()
                .or_else(|| {
                    self.get_habit(&h.raw_code, ctx_opt, &h.surface)
                        .filter(|s| !is_suppressed_by_tombstones(&h.raw_code, &h.surface, None, s.write_gen, s.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones))
                });
            let Some(slot) = crdt_join_signed_habit(existing, raw_w, h.pos_hits, h.locked_hits, h.neg_hits, h.updated_at, h.write_gen, &h.context_prev, tick) else {
                continue;
            };
            staged_habits_by_bucket.entry(bucket_key).or_default().insert(h.surface.clone(), slot);
            plan.mutations.habits.push(RowMutation::Upsert((h.raw_code.clone(), h.context_prev.clone(), h.surface.clone()), slot));
            plan.habits_merged += 1;
        }
        // Truncate any touched bucket that would exceed MAX_HABIT_FANOUT_PER_CTX after merge.
        for ((rc, ctx_opt), staged) in &staged_habits_by_bucket {
            let mut merged_bucket: HashMap<String, HabitSlot> = HashMap::new();
            let base = match ctx_opt {
                None => self.global_habits.get(rc),
                Some(ch) => self.ctx_habits.get(ch).and_then(|m| m.get(rc)),
            };
            if let Some(m) = base {
                for (surf, s) in m {
                    if !is_raw_code_surface_hidden_in_map(&merged_overrides, rc, surf)
                        && !is_suppressed_by_tombstones(rc, surf, None, s.write_gen, s.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones)
                    {
                        merged_bucket.insert(surf.clone(), *s);
                    }
                }
            }
            for (surf, s) in staged {
                merged_bucket.insert(surf.clone(), *s);
            }
            if merged_bucket.len() > MAX_HABIT_FANOUT_PER_CTX {
                let mut ranked: Vec<(String, f64, u64, u64)> = merged_bucket
                    .iter()
                    .map(|(surf, s)| (surf.clone(), decay_weight_by_ticks(s.weight, s.last_tick, tick, hl).abs(), s.updated_at, s.write_gen))
                    .collect();
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.2.cmp(&a.2)).then_with(|| b.3.cmp(&a.3)).then_with(|| b.0.cmp(&a.0)));
                let ctx_s = ctx_str(*ctx_opt);
                for (surf, _, _, _) in ranked.into_iter().skip(MAX_HABIT_FANOUT_PER_CTX) {
                    plan.mutations.habits.push(RowMutation::Delete((rc.clone(), ctx_s.clone(), surf)));
                }
            }
        }

        let mut staged_bigrams: HashMap<(InputScheme, char, char), BigramSlot> = HashMap::new();
        for b in &snapshot.bigrams {
            let (mut lc, mut rc) = (b.left_char.chars(), b.right_char.chars());
            let (Some(l), None, Some(r), None) = (lc.next(), lc.next(), rc.next(), rc.next()) else { continue };
            let scheme = b.scheme;
            if is_bigram_suppressed_by_tombstones(scheme, l, r, b.write_gen, b.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones) {
                continue;
            }
            let raw_w = b.effective_weight.unwrap_or_else(|| compute_bigram_bonus(b.hits));
            let imp_w = if raw_w.is_finite() { raw_w.max(0.0) } else { 0.0 };
            if imp_w <= 1e-9 { continue; }
            let existing = staged_bigrams.get(&(scheme, l, r)).copied().or_else(|| {
                self.bigrams.get(&(scheme, l, r)).copied().filter(|s| {
                    !is_bigram_suppressed_by_tombstones(scheme, l, r, s.write_gen, s.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones)
                })
            });
            let Some((mw, mhits, mu, mgen)) = crdt_join_nonneg(existing.map(|s| (s.weight, s.hits, s.updated_at, s.write_gen)), imp_w, b.hits, b.updated_at, b.write_gen, MAX_BIGRAM_BONUS) else {
                continue;
            };
            let slot = BigramSlot { hits: mhits, weight: mw, last_tick: tick, updated_at: mu, write_gen: mgen };
            staged_bigrams.insert((scheme, l, r), slot);
            plan.mutations.bigrams.push(RowMutation::Upsert((scheme, l, r), slot));
            plan.bigrams_merged += 1;
        }

        let mut staged_neg: HashMap<(String, String, String), NegFeedbackSlot> = HashMap::new();
        for nf in &snapshot.negative_feedback {
            if nf.raw_code.is_empty()
                || nf.rejected_surface.is_empty()
                || nf.preferred_surface.is_empty()
                || nf.rejected_surface == nf.preferred_surface
                || is_raw_code_surface_hidden_in_map(&merged_overrides, &nf.raw_code, &nf.preferred_surface)
                || is_suppressed_by_tombstones(&nf.raw_code, &nf.rejected_surface, Some(nf.preferred_surface.as_str()), nf.write_gen, nf.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones)
            {
                continue;
            }
            let raw_w = nf.effective_weight.unwrap_or(nf.count as f64);
            let imp_w = if raw_w.is_finite() { raw_w.max(0.0) } else { 0.0 };
            if imp_w <= 1e-9 { continue; }
            let key = (nf.raw_code.clone(), nf.rejected_surface.clone(), nf.preferred_surface.clone());
            let existing = staged_neg.get(&key).copied().or_else(|| {
                self.negative_feedback
                    .get(&nf.raw_code)
                    .and_then(|m| m.get(&(nf.rejected_surface.clone(), nf.preferred_surface.clone())))
                    .copied()
                    .filter(|s| !is_suppressed_by_tombstones(&nf.raw_code, &nf.rejected_surface, Some(nf.preferred_surface.as_str()), s.write_gen, s.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones))
            });
            let Some((mw, mcnt, mu, mgen)) = crdt_join_nonneg(existing.map(|s| (s.weight, s.count, s.updated_at, s.write_gen)), imp_w, nf.count, nf.updated_at, nf.write_gen, 1_000.0) else {
                continue;
            };
            let slot = NegFeedbackSlot { count: mcnt, weight: mw, last_tick: tick, updated_at: mu, write_gen: mgen };
            staged_neg.insert(key.clone(), slot);
            plan.mutations.neg_feedback.push(RowMutation::Upsert(key, slot));
            plan.negative_feedback_merged += 1;
        }

        let mut staged_ent: HashMap<(String, String), PersonalEntitySlot> = HashMap::new();
        for ent in &snapshot.personal_entities {
            if !is_valid_personal_entity(&ent.raw_code, &ent.surface)
                || ent.confirmations == 0
                || is_raw_code_surface_hidden_in_map(&merged_overrides, &ent.raw_code, &ent.surface)
                || is_suppressed_by_tombstones(&ent.raw_code, &ent.surface, None, ent.write_gen, ent.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones)
            {
                continue;
            }
            let imp_w = if ent.effective_weight.is_finite() { ent.effective_weight.max(0.0) } else { 0.0 };
            if imp_w <= 1e-9 { continue; }
            let key = (ent.raw_code.clone(), ent.surface.clone());
            let existing = staged_ent.get(&key).copied().or_else(|| {
                self.get_personal_entity(&ent.raw_code, &ent.surface)
                    .filter(|s| !is_suppressed_by_tombstones(&ent.raw_code, &ent.surface, None, s.write_gen, s.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones))
            });
            let Some((mw, mconf, mu, mgen)) = crdt_join_nonneg(existing.map(|s| (s.weight, s.confirmations, s.updated_at, s.write_gen)), imp_w, ent.confirmations, ent.updated_at, ent.write_gen, MAX_ENTITY_WEIGHT) else {
                continue;
            };
            let slot = PersonalEntitySlot { weight: mw, confirmations: mconf, last_tick: tick, updated_at: mu, write_gen: mgen };
            staged_ent.insert(key.clone(), slot);
            plan.mutations.entities.push(RowMutation::Upsert(key.clone(), slot));
            if self.draft_phrases.get(&key.0).and_then(|m| m.get(&key.1)).is_some() {
                plan.mutations.drafts.push(RowMutation::Delete(key));
            }
            plan.personal_entities_merged += 1;
        }

        let mut merged_scheme_floors: Vec<UserSyncSchemeFloor> = scheme_floors.into_values().collect();
        merged_scheme_floors.sort_by(|a, b| a.scheme.as_str().cmp(b.scheme.as_str()));
        plan.merged_scheme_floors = merged_scheme_floors;

        let mut merged_forget_tombstones: Vec<UserSyncForgetTombstone> = forget_tombstones.into_values().collect();
        merged_forget_tombstones.sort_by(|a, b| {
            a.query
                .cmp(&b.query)
                .then_with(|| a.scheme.map(InputScheme::as_str).cmp(&b.scheme.map(InputScheme::as_str)))
        });
        plan.merged_forget_tombstones = merged_forget_tombstones;
        plan.mutations.hlc = Some((hlc_t, hlc_g));
        plan
    }

    pub(crate) fn apply_import_sync_plan(&mut self, plan: SyncImportPlan) -> UserSyncImportReport {
        let (eff_ce, eff_rf) = floor_max(
            self.cleared_before_epoch,
            self.reset_floor,
            plan.effective_cleared,
            plan.effective_reset_floor,
        );
        self.cleared_before_epoch = eff_ce.min(MAX_PERSISTENT_U64);
        self.reset_floor = eff_rf.min(MAX_PERSISTENT_U64);
        self.hlc_observe(self.cleared_before_epoch, self.reset_floor);
        self.hlc_observe(plan.effective_hlc_ts, plan.effective_causal_gen);
        self.scheme_floors.clear();
        for sf in plan.merged_scheme_floors {
            self.scheme_floors.insert(sf.scheme, sf);
        }
        self.forget_tombstones.clear();
        for ft in plan.merged_forget_tombstones {
            self.forget_tombstones.insert((ft.query.clone(), ft.scheme), ft);
        }
        self.apply_mutations(&plan.mutations);

        UserSyncImportReport {
            habits_merged: plan.habits_merged,
            bigrams_merged: plan.bigrams_merged,
            negative_feedback_merged: plan.negative_feedback_merged,
            personal_entities_merged: plan.personal_entities_merged,
            candidate_overrides_merged: plan.candidate_overrides_merged,
            total_habits: self.total_habit_count(),
        }
    }

    pub(crate) fn summary(&self, db_path: &str, wal_enabled: bool, tick: u64, hl: u64) -> UserStoreSummary {
        let mut all_habits = Vec::with_capacity(self.total_habit_count());
        self.for_each_habit(|rc, ctx, surf, s| {
            all_habits.push(UserHabitEntry {
                raw_code: rc.to_string(),
                context_prev: ctx.to_string(),
                surface: surf.to_string(),
                pos_hits: s.pos_hits,
                locked_hits: s.locked_hits,
                neg_hits: s.neg_hits,
                net_delta: decay_weight_by_ticks(s.weight, s.last_tick, tick, hl),
                updated_at: s.updated_at,
            });
        });
        let habit_count = all_habits.len();
        all_habits.sort_by(|a, b| b.net_delta.abs().total_cmp(&a.net_delta.abs()).then_with(|| b.updated_at.cmp(&a.updated_at)).then_with(|| a.raw_code.cmp(&b.raw_code)).then_with(|| a.surface.cmp(&b.surface)));
        all_habits.truncate(50);

        let mut recent_lookups: Vec<LookupNotebookEntry> = self.notebook.values().cloned().collect();
        let notebook_count = recent_lookups.len();
        recent_lookups.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| b.lookup_count.cmp(&a.lookup_count)).then_with(|| a.ch.cmp(&b.ch)));
        recent_lookups.truncate(50);

        UserStoreSummary {
            db_path: db_path.to_string(),
            wal_enabled,
            habit_count,
            bigram_count: self.bigrams.len(),
            personal_entity_count: self.total_personal_entity_count(),
            candidate_override_count: self.active_override_count(),
            custom_phrase_count: self.phrases.len(),
            notebook_count,
            commit_tick: tick,
            top_habits: all_habits,
            custom_phrases: self.phrases.clone(),
            recent_lookups,
        }
    }
}

pub struct UserStore {
    db_path: String,
    wal_enabled: bool,
    #[cfg(not(target_arch = "wasm32"))]
    sqlite: Option<store::SqliteBackend>,
    #[cfg(target_arch = "wasm32")]
    next_phrase_id: AtomicU64,
    write_order: Mutex<()>,
    cache: RwLock<HotCache>,
    revision: AtomicU64,
    override_revision: AtomicU64,
    commit_tick: AtomicU64,
    has_multichar_rejects: AtomicBool,
    has_learning_state: AtomicBool,
    has_personal_entities: AtomicBool,
    has_candidate_overrides: AtomicBool,
    has_global_mohu_hides: AtomicBool,
    has_custom_phrases: AtomicBool,
}

impl UserStore {
    pub fn open(db_path: &Path) -> Result<Self, String> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let o = store::SqliteBackend::open(db_path)?;
            let has_mc = !o.cache.reject_tail_max_len.is_empty();
            let has_ls = o.cache.has_any_learning_state();
            let has_pe = !o.cache.personal_entities.is_empty();
            let has_ov = o.cache.active_override_count() > 0;
            let has_gmh = o.cache.has_active_global_mohu_hides();
            let has_cp = !o.cache.inline_by_code.is_empty();
            Ok(Self {
                db_path: o.db_path, wal_enabled: o.wal_enabled, sqlite: Some(o.backend),
                write_order: Mutex::new(()), cache: RwLock::new(o.cache),
                revision: AtomicU64::new(1), override_revision: AtomicU64::new(1), commit_tick: AtomicU64::new(o.initial_tick),
                has_multichar_rejects: AtomicBool::new(has_mc),
                has_learning_state: AtomicBool::new(has_ls),
                has_personal_entities: AtomicBool::new(has_pe),
                has_candidate_overrides: AtomicBool::new(has_ov),
                has_global_mohu_hides: AtomicBool::new(has_gmh),
                has_custom_phrases: AtomicBool::new(has_cp),
            })
        }
        #[cfg(target_arch = "wasm32")]
        { let _ = db_path; Self::open_in_memory() }
    }

    pub fn open_in_memory() -> Result<Self, String> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let o = store::SqliteBackend::open_in_memory()?;
            let has_mc = !o.cache.reject_tail_max_len.is_empty();
            let has_ls = o.cache.has_any_learning_state();
            let has_pe = !o.cache.personal_entities.is_empty();
            let has_ov = o.cache.active_override_count() > 0;
            let has_gmh = o.cache.has_active_global_mohu_hides();
            let has_cp = !o.cache.inline_by_code.is_empty();
            Ok(Self {
                db_path: o.db_path, wal_enabled: o.wal_enabled, sqlite: Some(o.backend),
                write_order: Mutex::new(()), cache: RwLock::new(o.cache),
                revision: AtomicU64::new(1), override_revision: AtomicU64::new(1), commit_tick: AtomicU64::new(o.initial_tick),
                has_multichar_rejects: AtomicBool::new(has_mc),
                has_learning_state: AtomicBool::new(has_ls),
                has_personal_entities: AtomicBool::new(has_pe),
                has_candidate_overrides: AtomicBool::new(has_ov),
                has_global_mohu_hides: AtomicBool::new(has_gmh),
                has_custom_phrases: AtomicBool::new(has_cp),
            })
        }
        #[cfg(target_arch = "wasm32")]
        {
            Ok(Self {
                db_path: "browser://localStorage".to_string(), wal_enabled: false,
                next_phrase_id: AtomicU64::new(0), write_order: Mutex::new(()),
                cache: RwLock::new(HotCache::default()), revision: AtomicU64::new(1), override_revision: AtomicU64::new(1), commit_tick: AtomicU64::new(0),
                has_multichar_rejects: AtomicBool::new(false),
                has_learning_state: AtomicBool::new(false),
                has_personal_entities: AtomicBool::new(false),
                has_candidate_overrides: AtomicBool::new(false),
                has_global_mohu_hides: AtomicBool::new(false),
                has_custom_phrases: AtomicBool::new(false),
            })
        }
    }

    #[inline]
    fn sync_cache_flags(&self, cache: &HotCache) {
        self.has_multichar_rejects
            .store(!cache.reject_tail_max_len.is_empty(), Ordering::Release);
        self.has_learning_state
            .store(cache.has_any_learning_state(), Ordering::Release);
        self.has_personal_entities
            .store(!cache.personal_entities.is_empty(), Ordering::Release);
        self.has_candidate_overrides
            .store(cache.active_override_count() > 0, Ordering::Release);
        self.has_global_mohu_hides
            .store(cache.has_active_global_mohu_hides(), Ordering::Release);
        self.has_custom_phrases
            .store(!cache.inline_by_code.is_empty(), Ordering::Release);
    }

    #[inline]
    pub fn override_revision(&self) -> u64 {
        self.override_revision.load(Ordering::Acquire)
    }

    #[inline]
    pub fn has_candidate_overrides(&self) -> bool {
        self.has_candidate_overrides.load(Ordering::Acquire)
    }

    #[inline]
    fn has_global_mohu_hides(&self) -> bool {
        self.has_global_mohu_hides.load(Ordering::Acquire)
    }

    #[inline]
    pub fn has_any_pins_for_scheme(&self, scheme: InputScheme) -> bool {
        if !self.has_candidate_overrides() {
            return false;
        }
        self.cache.read().unwrap_or_else(|p| p.into_inner()).has_any_pins_for_scheme(scheme)
    }

    #[inline]
    pub fn is_candidate_hidden(&self, scheme: InputScheme, bare_code: &str, surface: &str) -> bool {
        if !self.has_candidate_overrides() {
            return false;
        }
        self.cache.read().unwrap_or_else(|p| p.into_inner()).is_candidate_hidden(scheme, bare_code, surface)
    }

    #[inline]
    pub fn is_candidate_pinned(&self, scheme: InputScheme, bare_code: &str, surface: &str) -> bool {
        if !self.has_candidate_overrides() {
            return false;
        }
        self.cache.read().unwrap_or_else(|p| p.into_inner()).is_candidate_pinned(scheme, bare_code, surface)
    }

    #[inline]
    pub fn contains_global_mohu_hide(&self, surface: &str) -> bool {
        if !self.has_global_mohu_hides() {
            return false;
        }
        self.cache.read().unwrap_or_else(|p| p.into_inner()).contains_global_mohu_hide(surface)
    }

    pub fn is_utterance_hidden(
        &self,
        scheme: InputScheme,
        full_code: Option<&str>,
        full_surface: &str,
        spans: &[(&str, &str)],
        pangu_spacing: bool,
    ) -> bool {
        if !self.has_candidate_overrides() {
            return false;
        }
        self.cache
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .is_utterance_hidden(scheme, full_code, full_surface, spans, pangu_spacing)
    }

    pub fn active_pins_for_code(&self, scheme: InputScheme, bare_code: &str) -> Vec<(u8, String)> {
        if !self.has_candidate_overrides() {
            return Vec::new();
        }
        self.cache.read().unwrap_or_else(|p| p.into_inner()).active_pins_for_code(scheme, bare_code)
    }

    pub fn collect_rescued_single_chars_for_code(
        &self,
        scheme: InputScheme,
        bare_code: &str,
        half_life_ticks: u64,
    ) -> Vec<char> {
        if !self.has_learning_state.load(Ordering::Acquire) {
            return Vec::new();
        }
        let tick = self.commit_tick();
        self.cache
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .collect_rescued_single_chars_for_code(scheme, bare_code, tick, half_life_ticks)
    }

    #[allow(clippy::too_many_arguments)]
    fn mutate_candidate_override(
        &self,
        scheme: InputScheme,
        code: Option<&str>,
        allow_wildcard: bool,
        surface: &str,
        target_op_kind: u8,
        pin_slot: u8,
        expected_op_kind: Option<u8>,
    ) -> Result<(bool, String, String, u64), String> {
        let surf = traditional_to_simplified(surface.trim());
        if surf.is_empty() {
            return if expected_op_kind.is_some() {
                Ok((false, String::new(), surf, 0))
            } else {
                Err("Override surface must be 1..=64 characters".to_string())
            };
        }
        if expected_op_kind.is_none() && surf.chars().count() > 64 {
            return Err("Override surface must be 1..=64 characters".to_string());
        }
        if target_op_kind == CANDIDATE_OVERRIDE_OP_PIN && !(1..=MAX_PIN_SLOT).contains(&pin_slot) {
            return Err(format!("pin_slot must be in 1..={MAX_PIN_SLOT} (got {pin_slot})"));
        }
        let (scheme_code, bare, is_wildcard) = normalize_override_scheme_code(scheme, code, allow_wildcard)?;
        if is_wildcard && surf.chars().count() < 2 {
            return Err("Global wildcard Hide ('*') is forbidden for single characters".to_string());
        }

        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let (eff_ts, mutations) = {
            let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
            if let Some(exp) = expected_op_kind {
                if !cache.get_candidate_override(&scheme_code, &surf).is_some_and(|s| s.op_kind == exp) {
                    return Ok((false, bare, surf, 0));
                }
            }
            let (eff_ts, write_gen) = cache.preview_next_hlc(now_unix_secs());
            let slot = CandidateOverrideSlot { op_kind: target_op_kind, pin_slot, updated_at: eff_ts, write_gen };
            let mut m = SqliteBatchMutations { hlc: Some((eff_ts, write_gen)), ..SqliteBatchMutations::default() };
            m.overrides.push(RowMutation::Upsert((scheme_code.clone(), surf.clone()), slot));
            let exposes_wildcard = target_op_kind == CANDIDATE_OVERRIDE_OP_TOMBSTONE
                && scheme == InputScheme::MohuZrm
                && !is_wildcard
                && surf.chars().count() >= 2
                && cache
                    .get_candidate_override(MOHU_ZRM_GLOBAL_HIDE_KEY, &surf)
                    .is_some_and(|s| s.op_kind == CANDIDATE_OVERRIDE_OP_HIDE);
            if target_op_kind == CANDIDATE_OVERRIDE_OP_HIDE || exposes_wildcard {
                cache.collect_hidden_learning_deletes(&scheme_code, &surf, &mut m);
            }
            (eff_ts, m)
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite {
            sq.flush_locked()?;
            sq.call_sync(|reply| store::WriteCmd::SyncBatch { mutations: mutations.clone(), reply })?;
        }
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        cache.apply_mutations(&mutations);
        self.sync_cache_flags(&cache);
        drop(cache);
        self.override_revision.fetch_add(1, Ordering::AcqRel);
        self.revision.fetch_add(1, Ordering::AcqRel);
        Ok((true, bare, surf, eff_ts))
    }

    /// Pin canonical Simplified `surface` at 1-based `pin_slot` (`1..=20`) for `(scheme, code)`.
    pub fn pin_candidate_at(&self, scheme: InputScheme, code: &str, surface: &str, pin_slot: u8) -> Result<CandidateOverrideEntry, String> {
        let (_, bare, surf, updated_at) = self.mutate_candidate_override(scheme, Some(code), false, surface, CANDIDATE_OVERRIDE_OP_PIN, pin_slot, None)?;
        Ok(CandidateOverrideEntry { scheme, code: bare, surface: surf, kind: CandidateOverrideKind::Pin, pin_slot, updated_at })
    }

    /// Remove an active `Pin` override for `(scheme, code, surface)`, recording a sync tombstone.
    pub fn unpin_candidate(&self, scheme: InputScheme, code: &str, surface: &str) -> Result<bool, String> {
        Ok(self.mutate_candidate_override(scheme, Some(code), false, surface, CANDIDATE_OVERRIDE_OP_TOMBSTONE, 0, Some(CANDIDATE_OVERRIDE_OP_PIN))?.0)
    }

    /// Hide canonical Simplified `surface` for `(scheme, code)` (or globally for `MohuZrm` multi-char
    /// phrases when `code` is `None`, `Some("")`, or `Some("*")`). Purges residual learned rows.
    pub fn hide_candidate(&self, scheme: InputScheme, code: Option<&str>, surface: &str) -> Result<CandidateOverrideEntry, String> {
        let (_, bare, surf, updated_at) = self.mutate_candidate_override(scheme, code, true, surface, CANDIDATE_OVERRIDE_OP_HIDE, 0, None)?;
        Ok(CandidateOverrideEntry { scheme, code: bare, surface: surf, kind: CandidateOverrideKind::Hide, pin_slot: 0, updated_at })
    }

    /// Remove an active `Hide` override for `(scheme, code, surface)`, recording a sync tombstone.
    pub fn unhide_candidate(&self, scheme: InputScheme, code: Option<&str>, surface: &str) -> Result<bool, String> {
        Ok(self.mutate_candidate_override(scheme, code, true, surface, CANDIDATE_OVERRIDE_OP_TOMBSTONE, 0, Some(CANDIDATE_OVERRIDE_OP_HIDE))?.0)
    }

    pub fn list_candidate_overrides(&self, scheme: Option<InputScheme>) -> Vec<CandidateOverrideEntry> {
        if !self.has_candidate_overrides() {
            return Vec::new();
        }
        self.cache.read().unwrap_or_else(|p| p.into_inner()).list_active_candidate_overrides(scheme)
    }

    #[inline]
    pub fn has_multichar_rejects(&self) -> bool {
        self.has_multichar_rejects.load(Ordering::Acquire)
    }

    pub fn snapshot_multichar_reject_tails(&self) -> HashMap<char, u8> {
        if !self.has_multichar_rejects() {
            return HashMap::new();
        }
        self.cache.read().unwrap_or_else(|p| p.into_inner()).reject_tail_max_len.clone()
    }

    #[inline]
    fn send_mutations(&self, mutations: SqliteBatchMutations) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite { sq.send_async(store::WriteCmd::BatchMutations(mutations)); }
        #[cfg(target_arch = "wasm32")]
        let _ = mutations;
    }

    #[inline]
    pub fn revision(&self) -> u64 { self.revision.load(Ordering::Acquire) }

    /// Revision pair `(store_revision, active_commit_tick)` that advances whenever any
    /// learning-dependent decode score or draft TTL visibility can change (B7).
    /// When no learning state exists, the second component stays `0` so `NOLEARN` and
    /// cold stores experience zero unnecessary cache invalidation on tick advancement.
    #[inline]
    pub fn scoring_revision(&self) -> (u64, u64) {
        let rev = self.revision.load(Ordering::Acquire);
        let tick = if self.has_learning_state.load(Ordering::Acquire) {
            self.commit_tick.load(Ordering::Acquire)
        } else {
            0
        };
        (rev, tick)
    }

    #[inline]
    pub fn commit_tick(&self) -> u64 { self.commit_tick.load(Ordering::Acquire) }

    #[inline]
    pub fn advance_commit_tick(&self) -> u64 { self.advance_commit_ticks(1) }

    pub fn advance_commit_ticks(&self, delta: u64) -> u64 {
        if delta == 0 { return self.commit_tick(); }
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let max_tick = i64::MAX as u64;
        let prev = self.commit_tick.try_update(Ordering::AcqRel, Ordering::Acquire, |cur| Some(cur.saturating_add(delta).min(max_tick))).unwrap_or(max_tick);
        let next = prev.saturating_add(delta).min(max_tick);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite { sq.send_async(store::WriteCmd::SetCommitTick { tick: next }); }
        next
    }

    pub fn flush_checked(&self) -> Result<(), String> {
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite { return sq.flush_locked(); }
        Ok(())
    }

    pub fn flush(&self) {
        if let Err(e) = self.flush_checked() { eprintln!("tiger-store flush error: {e}"); }
    }

    #[inline]
    pub fn query_span_delta(&self, prev_char: Option<char>, raw_code: &str, surface: &str) -> f64 {
        self.query_span_delta_with_half_life_ticks(prev_char, raw_code, surface, DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    #[inline]
    pub fn query_span_delta_with_half_life_ticks(&self, prev_char: Option<char>, raw_code: &str, surface: &str, half_life_ticks: u64) -> f64 {
        if raw_code.is_empty() || surface.is_empty() { return 0.0; }
        let tick = self.commit_tick();
        self.cache.read().unwrap_or_else(|p| p.into_inner()).query_span_delta(prev_char, raw_code, surface, tick, half_life_ticks)
    }

    #[inline]
    pub fn query_bigram_bonus(&self, left_char: char, right_char: char) -> f64 {
        self.query_bigram_bonus_for_scheme_with_half_life_ticks(InputScheme::Tiger, left_char, right_char, DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    #[inline]
    pub fn query_bigram_bonus_with_half_life_ticks(&self, left_char: char, right_char: char, half_life_ticks: u64) -> f64 {
        self.query_bigram_bonus_for_scheme_with_half_life_ticks(InputScheme::Tiger, left_char, right_char, half_life_ticks)
    }

    #[inline]
    pub fn query_bigram_bonus_for_scheme_with_half_life_ticks(&self, scheme: InputScheme, left_char: char, right_char: char, half_life_ticks: u64) -> f64 {
        let tick = self.commit_tick();
        self.cache.read().unwrap_or_else(|p| p.into_inner()).query_bigram_bonus(scheme, left_char, right_char, tick, half_life_ticks)
    }

    #[inline]
    pub fn paired_correction_delta(&self, raw_code: &str, surface: &str) -> f64 {
        self.paired_correction_delta_with_half_life_ticks(raw_code, surface, DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    #[inline]
    pub fn paired_correction_delta_with_half_life_ticks(&self, raw_code: &str, surface: &str, half_life_ticks: u64) -> f64 {
        if raw_code.is_empty() || surface.is_empty() { return 0.0; }
        let tick = self.commit_tick();
        self.cache.read().unwrap_or_else(|p| p.into_inner()).paired_correction_delta(raw_code, surface, tick, half_life_ticks)
    }

    #[inline]
    pub fn paired_rejection_penalty_only(&self, raw_code: &str, surface: &str) -> f64 {
        self.paired_rejection_penalty_only_with_half_life_ticks(raw_code, surface, DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    #[inline]
    pub fn paired_rejection_penalty_only_with_half_life_ticks(&self, raw_code: &str, surface: &str, half_life_ticks: u64) -> f64 {
        if raw_code.is_empty() || surface.is_empty() { return 0.0; }
        let tick = self.commit_tick();
        self.cache.read().unwrap_or_else(|p| p.into_inner()).paired_rejection_penalty_only(raw_code, surface, tick, half_life_ticks)
    }

    #[inline]
    pub fn lookup_personal_entities_with_half_life_ticks(&self, raw_code: &str, half_life_ticks: u64) -> Vec<(String, f64, u32)> {
        if raw_code.is_empty() || !self.has_personal_entities.load(Ordering::Acquire) { return Vec::new(); }
        let tick = self.commit_tick();
        self.cache.read().unwrap_or_else(|p| p.into_inner()).lookup_personal_entities(raw_code, tick, half_life_ticks)
    }

    #[inline]
    pub fn lookup_personal_entities_by_first2_prefix_with_half_life_ticks(
        &self,
        prefix_key: &str,
        half_life_ticks: u64,
    ) -> Vec<(String, String, f64, u32)> {
        if prefix_key.is_empty() || !self.has_personal_entities.load(Ordering::Acquire) {
            return Vec::new();
        }
        let tick = self.commit_tick();
        self.cache
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .lookup_personal_entities_by_prefix(prefix_key, tick, half_life_ticks)
    }

    #[inline]
    pub fn lookup_personal_entities_by_first_chars_with_half_life_ticks(
        &self,
        scheme: InputScheme,
        first_chars: &[char],
        half_life_ticks: u64,
    ) -> Vec<(String, String, f64, u32)> {
        if first_chars.is_empty() || !self.has_personal_entities.load(Ordering::Acquire) {
            return Vec::new();
        }
        let tick = self.commit_tick();
        self.cache
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .lookup_personal_entities_by_first_chars(scheme, first_chars, tick, half_life_ticks)
    }

    pub fn list_personal_entities_with_half_life_ticks(
        &self,
        half_life_ticks: u64,
    ) -> Vec<(String, String, u32, f64)> {
        if !self.has_personal_entities.load(Ordering::Acquire) {
            return Vec::new();
        }
        let tick = self.commit_tick();
        self.cache
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .list_personal_entities(tick, half_life_ticks)
    }

    pub fn list_active_draft_phrases(&self) -> Vec<(String, String, u32, f64)> {
        let tick = self.commit_tick();
        self.cache
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .list_active_draft_phrases(tick)
    }

    #[inline]
    pub fn has_any_personal_entities(&self) -> bool {
        self.has_personal_entities.load(Ordering::Acquire)
    }

    #[inline]
    pub fn has_learning_state(&self) -> bool {
        self.has_learning_state.load(Ordering::Acquire)
    }

    #[inline]
    pub fn has_any_draft_phrases(&self) -> bool {
        !self.cache.read().unwrap_or_else(|p| p.into_inner()).draft_phrases.is_empty()
    }

    #[inline]
    pub fn has_active_draft_phrase(&self, raw_code: &str, surface: &str) -> bool {
        self.has_active_draft_phrase_at_offset(raw_code, surface, 0)
    }

    #[inline]
    pub fn has_active_draft_phrase_at_offset(&self, raw_code: &str, surface: &str, tick_offset: u64) -> bool {
        if raw_code.is_empty() || surface.is_empty() { return false; }
        let tick = self.commit_tick().saturating_add(tick_offset);
        self.cache.read().unwrap_or_else(|p| p.into_inner()).has_active_draft(raw_code, surface, tick)
    }

    #[inline]
    pub fn active_draft_pending_jump_at_offset(
        &self,
        raw_code: &str,
        surface: &str,
        tick_offset: u64,
    ) -> Option<(f64, u8)> {
        if raw_code.is_empty() || surface.is_empty() {
            return None;
        }
        let tick = self.commit_tick().saturating_add(tick_offset);
        self.cache
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .active_draft_pending_jump(raw_code, surface, tick)
    }

    #[inline]
    pub fn has_any_active_personal_entity(&self, raw_code: &str, half_life_ticks: u64) -> bool {
        if raw_code.is_empty() { return false; }
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        let tick = self.commit_tick();
        cache.personal_entities.get(raw_code).is_some_and(|by_surf| {
            by_surf.values().any(|s| {
                s.confirmations > 0 && decay_weight_by_ticks(s.weight, s.last_tick, tick, half_life_ticks) > 1e-6
            })
        })
    }

    #[inline]
    pub fn has_any_active_draft_for_code(&self, raw_code: &str) -> bool {
        if raw_code.is_empty() { return false; }
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        let tick = self.commit_tick();
        cache.draft_phrases.get(raw_code).is_some_and(|by_surf| {
            by_surf.values().any(|s| s.hits > 0 && tick.saturating_sub(s.last_tick) <= DRAFT_TTL_TICKS)
        })
    }

    #[inline]
    pub fn lookup_draft_phrases(&self, raw_code: &str) -> Vec<EntityLookupEntry> {
        if raw_code.is_empty() { return Vec::new(); }
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        if cache.draft_phrases.is_empty() || !cache.draft_phrases.contains_key(raw_code) {
            return Vec::new();
        }
        cache.lookup_draft_phrases(raw_code, self.commit_tick())
    }

    #[inline]
    pub fn lookup_personal_and_draft_entities_with_half_life_ticks(
        &self,
        raw_code: &str,
        half_life_ticks: u64,
    ) -> Vec<EntityLookupEntry> {
        if raw_code.is_empty() { return Vec::new(); }
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        let has_perm = cache.personal_entities.contains_key(raw_code);
        let has_draft = cache.draft_phrases.contains_key(raw_code);
        if !has_perm && !has_draft {
            return Vec::new();
        }
        let tick = self.commit_tick();
        let mut out: Vec<EntityLookupEntry> = if has_perm {
            cache
                .lookup_personal_entities(raw_code, tick, half_life_ticks)
                .into_iter()
                .map(|(surface, weight, confirmations)| EntityLookupEntry {
                    surface,
                    weight,
                    confirmations,
                    is_draft: false,
                })
                .collect()
        } else {
            Vec::new()
        };
        if has_draft {
            for draft in cache.lookup_draft_phrases(raw_code, tick) {
                if !out.iter().any(|e| e.surface == draft.surface) {
                    out.push(draft);
                }
            }
        }
        out
    }

    #[inline]
    pub fn record_draft_or_promote_with_half_life_ticks(
        &self,
        raw_code: &str,
        surface: &str,
        jump_nats: Option<f64>,
        half_life_ticks: u64,
    ) -> CommitUndoOps {
        self.record_draft_or_promote_with_regime_and_half_life_ticks(raw_code, surface, jump_nats, 0, half_life_ticks)
    }

    /// Atomically execute an ordered learning commit batch under a single `write_order` lock,
    /// a single logical `commit_tick`, a single wall-clock timestamp, and a single SQLite batch (M2),
    /// returning per-action [`CommitUndoOps`] aligned 1:1 with `batch.actions`.
    pub fn apply_learning_commit_batch_detailed(
        &self,
        batch: &LearningCommitBatch,
        half_life_ticks: u64,
    ) -> (u64, Vec<CommitUndoOps>) {
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let max_tick = i64::MAX as u64;
        let tick = if batch.advance_tick {
            let prev = self
                .commit_tick
                .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    Some(cur.saturating_add(1).min(max_tick))
                })
                .unwrap_or(max_tick);
            prev.saturating_add(1).min(max_tick)
        } else {
            self.commit_tick.load(Ordering::Acquire)
        };
        if batch.actions.is_empty() {
            if batch.advance_tick {
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(sq) = &self.sqlite {
                    sq.send_async(store::WriteCmd::SetCommitTick { tick });
                }
            }
            return (tick, Vec::new());
        }
        let ts = now_unix_secs();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let (per_action_undos, mutations) = cache.apply_learning_batch_detailed(batch, tick, ts, half_life_ticks);
        self.sync_cache_flags(&cache);
        drop(cache);
        if per_action_undos.iter().any(|u| !u.is_empty()) || mutations.has_row_mutations() {
            self.revision.fetch_add(1, Ordering::AcqRel);
        }
        if !mutations.is_empty() {
            self.send_mutations(mutations);
        }
        (tick, per_action_undos)
    }

    /// Atomically execute an ordered learning commit batch under a single `write_order` lock,
    /// a single logical `commit_tick`, a single wall-clock timestamp, and a single SQLite batch (M2).
    pub fn apply_learning_commit_batch(
        &self,
        batch: &LearningCommitBatch,
        half_life_ticks: u64,
    ) -> (u64, CommitUndoOps) {
        let (tick, per_action) = self.apply_learning_commit_batch_detailed(batch, half_life_ticks);
        let mut merged = CommitUndoOps::default();
        for mut u in per_action {
            merged.extend_from(&mut u);
        }
        (tick, merged)
    }

    pub fn record_draft_or_promote_with_regime_and_half_life_ticks(
        &self,
        raw_code: &str,
        surface: &str,
        jump_nats: Option<f64>,
        regime_tag: u8,
        half_life_ticks: u64,
    ) -> CommitUndoOps {
        self.apply_learning_commit_batch(
            &LearningCommitBatch {
                advance_tick: false,
                actions: vec![LearningBatchAction::DraftOrPromote {
                    raw_code: raw_code.to_string(),
                    surface: surface.to_string(),
                    jump_nats,
                    regime_tag,
                    mode: DraftWriteMode::StageOrPromote,
                    dependent_rejections: Vec::new(),
                }],
            },
            half_life_ticks,
        )
        .1
    }

    pub fn match_inline_phrases(&self, raw_slice: &str) -> Vec<CustomPhraseEntry> {
        if raw_slice.is_empty() || raw_slice.starts_with('/') || raw_slice.starts_with(';') { return Vec::new(); }
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        let Some(entries) = cache.inline_by_code.get(raw_slice) else { return Vec::new() };
        entries
            .iter()
            .map(|e| {
                let mut c = e.clone();
                if c.content.contains('{') { c.content = expand_macros_now(&c.content); }
                c
            })
            .collect()
    }

    #[inline]
    pub fn has_custom_phrases(&self) -> bool {
        self.has_custom_phrases.load(Ordering::Acquire)
    }

    /// Return a 26-bit lowercase ASCII mask of valid next keys implied by enabled inline custom
    /// phrases under `scheme_prefix` (e.g. `"mohu_zrm:"`) with code length `2..=8` where `keys`
    /// ends with a strict non-empty prefix of the unprefixed phrase code (matching mid-sentence
    /// `CustomPhrase` lattice starts in `decoder.rs`).
    pub fn inline_phrase_next_key_mask(&self, scheme_prefix: &str, keys: &str) -> u32 {
        if !self.has_custom_phrases() {
            return 0;
        }
        let key_bytes = keys.as_bytes();
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        let mut mask = 0u32;
        for code in cache.inline_by_code.keys() {
            let Some(rest) = code.strip_prefix(scheme_prefix) else { continue };
            let rb = rest.as_bytes();
            if !(2..=8).contains(&rb.len()) {
                continue;
            }
            for prefix_len in 1..rb.len() {
                if key_bytes.ends_with(&rb[..prefix_len]) {
                    let next_b = rb[prefix_len];
                    if next_b.is_ascii_lowercase() {
                        mask |= 1u32 << (next_b - b'a');
                    }
                }
            }
        }
        mask
    }

    pub fn list_custom_phrases(&self) -> Vec<CustomPhraseEntry> {
        self.cache.read().unwrap_or_else(|p| p.into_inner()).phrases.clone()
    }

    #[inline]
    pub fn record_commit(&self, spans: &[CommitSpanRecord], full_text: &str) -> CommitUndoOps {
        self.record_commit_with_half_life_ticks(spans, full_text, DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    pub fn record_commit_with_half_life_ticks(&self, spans: &[CommitSpanRecord], _full_text: &str, half_life_ticks: u64) -> CommitUndoOps {
        if spans.is_empty() { return CommitUndoOps::default(); }
        self.apply_learning_commit_batch(
            &LearningCommitBatch {
                advance_tick: false,
                actions: spans.iter().cloned().map(LearningBatchAction::SpanOverride).collect(),
            },
            half_life_ticks,
        )
        .1
    }

    pub fn revert_commit_with_half_life_ticks(&self, ops: &CommitUndoOps, _half_life_ticks: u64) {
        if ops.is_empty() { return; }
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let mutations = cache.apply_revert_commit(ops);
        self.sync_cache_flags(&cache);
        drop(cache);
        if mutations.has_row_mutations() {
            self.revision.fetch_add(1, Ordering::AcqRel);
            self.send_mutations(mutations);
        }
    }

    pub fn record_negative_feedback_with_half_life_ticks(&self, spans: &[(Option<char>, String, String)], half_life_ticks: u64) {
        if spans.is_empty() { return; }
        let _ = self.apply_learning_commit_batch(
            &LearningCommitBatch {
                advance_tick: false,
                actions: spans
                    .iter()
                    .map(|(prev_char, raw_code, surface)| LearningBatchAction::NegativeFeedback {
                        prev_char: *prev_char,
                        raw_code: raw_code.clone(),
                        surface: surface.clone(),
                    })
                    .collect(),
            },
            half_life_ticks,
        );
    }

    #[inline]
    pub fn record_paired_correction(&self, raw_code: &str, rejected_surface: &str, preferred_surface: &str) -> CommitUndoOps {
        self.record_paired_correction_with_half_life_ticks(raw_code, rejected_surface, preferred_surface, DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    pub fn record_paired_correction_with_half_life_ticks(&self, raw_code: &str, rejected: &str, preferred: &str, half_life_ticks: u64) -> CommitUndoOps {
        self.apply_learning_commit_batch(
            &LearningCommitBatch {
                advance_tick: false,
                actions: vec![LearningBatchAction::PairedCorrection {
                    raw_code: raw_code.to_string(),
                    rejected: rejected.to_string(),
                    preferred: preferred.to_string(),
                }],
            },
            half_life_ticks,
        )
        .1
    }

    #[inline]
    pub fn record_personal_entity(&self, raw_code: &str, surface: &str, margin_jump_nats: Option<f64>) -> CommitUndoOps {
        self.record_personal_entity_with_half_life_ticks(raw_code, surface, margin_jump_nats, DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    pub fn record_personal_entity_with_half_life_ticks(&self, raw_code: &str, surface: &str, jump_nats: Option<f64>, half_life_ticks: u64) -> CommitUndoOps {
        self.apply_learning_commit_batch(
            &LearningCommitBatch {
                advance_tick: false,
                actions: vec![LearningBatchAction::PersonalEntity {
                    raw_code: raw_code.to_string(),
                    surface: surface.to_string(),
                    jump_nats,
                }],
            },
            half_life_ticks,
        )
        .1
    }

    pub fn record_reverse_lookup(&self, text: &str, assets: &CompanionAssets) {
        self.record_reverse_lookup_with_codes(text, assets, |_| None);
    }

    pub fn record_reverse_lookup_with_codes<F>(&self, text: &str, assets: &CompanionAssets, mut code_override: F)
    where
        F: FnMut(char) -> Option<(String, String)>,
    {
        let cjk_chars: Vec<char> = text.chars().filter(|&c| is_cjk_char(c)).collect();
        if cjk_chars.is_empty() { return; }
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let ts = now_unix_secs();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        #[cfg(not(target_arch = "wasm32"))]
        let mut updated = Vec::with_capacity(cjk_chars.len());
        for ch in cjk_chars {
            let ch_str = ch.to_string();
            let e = cache.notebook.entry(ch_str.clone()).or_insert_with(|| LookupNotebookEntry {
                ch: ch_str, pinyin: String::new(), full_code: String::new(), short_code: String::new(), root_split: String::new(), lookup_count: 0, updated_at: ts,
            });
            if let Some(info) = assets.root_info(ch) {
                if !info.tone_pinyin.is_empty() { e.pinyin = info.tone_pinyin; }
                if !info.full_code.is_empty() { e.full_code = info.full_code; }
                if !info.short_code.is_empty() { e.short_code = info.short_code; }
                if !info.annotated_split.is_empty() { e.root_split = info.annotated_split; }
            }
            if let Some((short_code, full_code)) = code_override(ch) {
                if !short_code.is_empty() { e.short_code = short_code; }
                if !full_code.is_empty() { e.full_code = full_code; }
            }
            e.lookup_count = e.lookup_count.saturating_add(1);
            e.updated_at = ts;
            #[cfg(not(target_arch = "wasm32"))]
            updated.push(e.clone());
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite { sq.send_async(store::WriteCmd::UpsertNotebook(updated)); }
    }

    pub fn upsert_phrase(&self, req: UpsertPhraseRequest) -> Result<CustomPhraseEntry, String> {
        let code = req.code.trim().to_string();
        if code.is_empty() { return Err("Custom phrase trigger code must not be empty".to_string()); }
        if code.chars().any(char::is_whitespace) { return Err("Custom phrase trigger code must not contain whitespace".to_string()); }
        if req.content.is_empty() { return Err("Custom phrase content must not be empty".to_string()); }
        let comment = req.comment.trim().to_string();
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite {
            sq.flush_locked()?;
            let entry = sq.call_sync(|reply| store::WriteCmd::UpsertPhrase { req, code, comment, reply })?;
            let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
            if let Some(slot) = cache.phrases.iter_mut().find(|p| p.id == entry.id) { *slot = entry.clone(); } else { cache.phrases.push(entry.clone()); }
            cache.rebuild_inline_phrases();
            self.has_custom_phrases.store(!cache.inline_by_code.is_empty(), Ordering::Release);
            self.revision.fetch_add(1, Ordering::AcqRel);
            return Ok(entry);
        }

        #[cfg(target_arch = "wasm32")]
        {
            let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
            let entry = if let Some(id) = req.id.filter(|&i| i > 0) {
                if let Some(ex) = cache.phrases.iter_mut().find(|p| p.id == id) {
                    ex.code = code; ex.content = req.content; ex.comment = comment; ex.sort_order = req.sort_order; ex.enabled = req.enabled;
                    ex.clone()
                } else {
                    let _ = self.next_phrase_id.fetch_max(id as u64, Ordering::AcqRel);
                    let e = CustomPhraseEntry { id, code, content: req.content, comment, sort_order: req.sort_order, enabled: req.enabled };
                    cache.phrases.push(e.clone());
                    e
                }
            } else if let Some(ex) = cache.phrases.iter_mut().find(|p| p.code == code && p.content == req.content) {
                ex.comment = comment; ex.sort_order = req.sort_order; ex.enabled = req.enabled;
                ex.clone()
            } else {
                let id = (self.next_phrase_id.fetch_add(1, Ordering::AcqRel) + 1) as i64;
                let e = CustomPhraseEntry { id, code, content: req.content, comment, sort_order: req.sort_order, enabled: req.enabled };
                cache.phrases.push(e.clone());
                e
            };
            cache.rebuild_inline_phrases();
            self.has_custom_phrases.store(!cache.inline_by_code.is_empty(), Ordering::Release);
            self.revision.fetch_add(1, Ordering::AcqRel);
            Ok(entry)
        }

        #[cfg(not(target_arch = "wasm32"))]
        Err("UserStore backend unavailable".to_string())
    }

    pub fn delete_phrase(&self, id: i64) -> Result<(), String> {
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite {
            sq.flush_locked()?;
            sq.call_sync(|reply| store::WriteCmd::DeletePhrase { id, reply })?;
        }
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        cache.phrases.retain(|p| p.id != id);
        cache.rebuild_inline_phrases();
        self.has_custom_phrases.store(!cache.inline_by_code.is_empty(), Ordering::Release);
        self.revision.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    pub fn forget_habit(&self, query: &str) -> Result<usize, String> {
        self.forget_habit_for_scheme(query, None)
    }

    pub fn forget_habit_for_scheme(&self, query: &str, scheme: Option<InputScheme>) -> Result<usize, String> {
        let q = query.trim();
        if q.is_empty() { return Ok(0); }
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let (deleted, mutations) = {
            let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
            let (next_ts, next_gen) = cache.preview_next_hlc(now_unix_secs().saturating_add(1));
            cache.plan_forget_habit_for_scheme(q, scheme, next_ts, next_gen, next_ts, next_gen)
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite {
            sq.flush_locked()?;
            sq.call_sync(|reply| store::WriteCmd::SyncBatch { mutations: mutations.clone(), reply })?;
        }
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        cache.apply_mutations(&mutations);
        self.sync_cache_flags(&cache);
        drop(cache);
        if deleted > 0 { self.revision.fetch_add(1, Ordering::AcqRel); }
        Ok(deleted)
    }

    pub fn clear_habits(&self, clear_phrases: bool, clear_notebook: bool) -> Result<(), String> {
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let (cleared_at, reset_floor, hlc_ts, causal_gen) = {
            let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
            let (next_ts, next_gen) = cache.preview_next_hlc(now_unix_secs().saturating_add(1));
            let (eff_ce, eff_rf) = floor_max(cache.cleared_before_epoch, cache.reset_floor, next_ts, next_gen);
            (eff_ce.min(MAX_PERSISTENT_U64), eff_rf.min(MAX_PERSISTENT_U64), next_ts, next_gen)
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite {
            sq.flush_locked()?;
            sq.call_sync(|reply| store::WriteCmd::ClearHabits {
                cleared_at,
                reset_floor,
                hlc_ts,
                causal_gen,
                clear_phrases,
                clear_notebook,
                reply,
            })?;
        }
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        cache.clear_all_habits(cleared_at, reset_floor, hlc_ts, causal_gen, clear_phrases, clear_notebook);
        self.sync_cache_flags(&cache);
        drop(cache);
        self.revision.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    pub fn clear_habits_for_scheme(&self, scheme: InputScheme, clear_inline_phrases: bool) -> Result<usize, String> {
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let (removed, mutations) = {
            let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
            let (next_ts, next_gen) = cache.preview_next_hlc(now_unix_secs().saturating_add(1));
            cache.plan_clear_scheme_habits(scheme, next_ts, next_gen, next_ts, next_gen, clear_inline_phrases)
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite {
            sq.flush_locked()?;
            sq.call_sync(|reply| store::WriteCmd::SyncBatch { mutations: mutations.clone(), reply })?;
        }
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        cache.apply_mutations(&mutations);
        self.sync_cache_flags(&cache);
        drop(cache);
        self.revision.fetch_add(1, Ordering::AcqRel);
        Ok(removed)
    }

    #[inline]
    pub fn export_sync_snapshot(&self) -> UserSyncSnapshot {
        self.export_sync_snapshot_with_half_life_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    pub fn export_sync_snapshot_with_half_life_ticks(&self, half_life_ticks: u64) -> UserSyncSnapshot {
        let (tick, now) = (self.commit_tick(), now_unix_secs());
        self.cache.read().unwrap_or_else(|p| p.into_inner()).export_sync_snapshot(tick, now, half_life_ticks)
    }

    #[inline]
    pub fn import_sync_snapshot(&self, snapshot: &UserSyncSnapshot) -> Result<UserSyncImportReport, String> {
        self.import_sync_snapshot_with_half_life_ticks(snapshot, DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    pub fn import_sync_snapshot_with_half_life_ticks(&self, snapshot: &UserSyncSnapshot, half_life_ticks: u64) -> Result<UserSyncImportReport, String> {
        validate_sync_snapshot(snapshot)?;
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let tick = self.commit_tick();
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite {
            sq.flush_locked()?;
        }
        let plan = self.cache.read().unwrap_or_else(|p| p.into_inner()).plan_import_sync_snapshot(snapshot, tick, half_life_ticks);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite {
            let meta = store::SyncPersistMeta {
                cleared_before_epoch: plan.effective_cleared,
                reset_floor: plan.effective_reset_floor,
                scheme_floors: plan.merged_scheme_floors.clone(),
                forget_tombstones: plan.merged_forget_tombstones.clone(),
            };
            let mutations = plan.mutations.clone();
            sq.call_sync(|reply| store::WriteCmd::SyncSnapshotPersist { meta, mutations, reply })?;
        }
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let report = cache.apply_import_sync_plan(plan);
        self.sync_cache_flags(&cache);
        drop(cache);
        if report.candidate_overrides_merged > 0 {
            self.override_revision.fetch_add(1, Ordering::AcqRel);
        }
        self.revision.fetch_add(1, Ordering::AcqRel);
        Ok(report)
    }

    #[inline]
    pub fn summary(&self) -> UserStoreSummary {
        self.summary_with_half_life_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    pub fn summary_with_half_life_ticks(&self, half_life_ticks: u64) -> UserStoreSummary {
        let tick = self.commit_tick();
        self.cache.read().unwrap_or_else(|p| p.into_inner()).summary(&self.db_path, self.wal_enabled, tick, half_life_ticks)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for UserStore {
    fn drop(&mut self) {
        self.flush();
        if let Some(sq) = &self.sqlite { sq.shutdown(); }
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

    struct TempDb(PathBuf);
    impl TempDb {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            Self(std::env::temp_dir().join(format!("tiger_store_test_{}_{tag}_{nanos}", std::process::id())).join("habits.db"))
        }
        fn path(&self) -> &Path { &self.0 }
    }
    impl Drop for TempDb {
        fn drop(&mut self) { if let Some(dir) = self.0.parent() { let _ = fs::remove_dir_all(dir); } }
    }

    fn cspan(prev: Option<char>, code: &str, surf: &str, beaten: Option<&str>) -> CommitSpanRecord {
        CommitSpanRecord {
            prev_char: prev, raw_code: code.to_string(), surface: surf.to_string(),
            beaten_top1_surface: beaten.map(str::to_string), is_active_override: true,
            is_modality_or_case_override: false, is_standalone_single_cjk: false, margin_jump_nats: None,
        }
    }
    fn cspan_mod(prev: Option<char>, code: &str, surf: &str, beaten: Option<&str>) -> CommitSpanRecord {
        CommitSpanRecord { is_modality_or_case_override: true, ..cspan(prev, code, surf, beaten) }
    }
    fn cspan_jump(prev: Option<char>, code: &str, surf: &str, beaten: Option<&str>, jump: f64) -> CommitSpanRecord {
        CommitSpanRecord { margin_jump_nats: Some(jump), ..cspan(prev, code, surf, beaten) }
    }
    fn cspan_passive(prev: Option<char>, code: &str, surf: &str) -> CommitSpanRecord {
        CommitSpanRecord { is_active_override: false, ..cspan(prev, code, surf, None) }
    }
    static CLOCK_TEST_LOCK: Mutex<()> = Mutex::new(());
    struct ClockResetGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);
    impl ClockResetGuard {
        fn lock() -> Self {
            Self(CLOCK_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner()))
        }
    }
    impl Drop for ClockResetGuard {
        fn drop(&mut self) { set_now_unix_secs(0); }
    }

    #[allow(clippy::too_many_arguments)]
    fn shabit(code: &str, ctx: &str, surf: &str, pos: u32, lock: u32, neg: u32, ts: u64, w: Option<f64>) -> UserSyncHabit {
        UserSyncHabit { raw_code: code.into(), context_prev: ctx.into(), surface: surf.into(), pos_hits: pos, locked_hits: lock, neg_hits: neg, updated_at: ts, effective_weight: w, write_gen: 0, orig_weight: None }
    }
    fn sbigram(l: &str, r: &str, hits: u32, ts: u64, w: Option<f64>) -> UserSyncBigram {
        UserSyncBigram { scheme: InputScheme::Tiger, left_char: l.into(), right_char: r.into(), hits, updated_at: ts, effective_weight: w, write_gen: 0, orig_weight: None }
    }
    fn sneg(code: &str, rej: &str, pref: &str, count: u32, ts: u64, w: Option<f64>) -> UserSyncNegativeFeedback {
        UserSyncNegativeFeedback { raw_code: code.into(), rejected_surface: rej.into(), preferred_surface: pref.into(), count, updated_at: ts, effective_weight: w, write_gen: 0, orig_weight: None }
    }
    fn sent(code: &str, surf: &str, w: f64, conf: u32, ts: u64) -> UserSyncPersonalEntity {
        UserSyncPersonalEntity { raw_code: code.into(), surface: surf.into(), effective_weight: w, confirmations: conf, updated_at: ts, write_gen: 0, orig_weight: None }
    }
    fn phrase_req(id: Option<i64>, code: &str, content: &str, comment: &str, sort_order: i32, enabled: bool) -> UpsertPhraseRequest {
        UpsertPhraseRequest { id, code: code.into(), content: content.into(), comment: comment.into(), sort_order, enabled, input_scheme: None }
    }
    fn revert_def(store: &UserStore, ops: &CommitUndoOps) { store.revert_commit_with_half_life_ticks(ops, DEFAULT_HABIT_HALF_LIFE_TICKS); }
    fn neg_def(store: &UserStore, spans: &[(Option<char>, String, String)]) { store.record_negative_feedback_with_half_life_ticks(spans, DEFAULT_HABIT_HALF_LIFE_TICKS); }
    fn ents_def(store: &UserStore, code: &str) -> Vec<(String, f64, u32)> { store.lookup_personal_entities_with_half_life_ticks(code, DEFAULT_HABIT_HALF_LIFE_TICKS) }

    fn assert_approx_snap_eq(live: &UserSyncSnapshot, reopened: &UserSyncSnapshot) {
        assert_eq!(live.cleared_before_epoch, reopened.cleared_before_epoch);
        assert_eq!(live.reset_floor, reopened.reset_floor);
        assert_eq!(live.scheme_floors, reopened.scheme_floors);
        assert_eq!(live.forget_tombstones, reopened.forget_tombstones);
        assert_eq!(live.habits.len(), reopened.habits.len());
        for (a, b) in live.habits.iter().zip(&reopened.habits) {
            assert_eq!((&a.raw_code, &a.context_prev, &a.surface, a.pos_hits, a.locked_hits, a.neg_hits, a.updated_at, a.write_gen), (&b.raw_code, &b.context_prev, &b.surface, b.pos_hits, b.locked_hits, b.neg_hits, b.updated_at, b.write_gen));
            assert!((a.effective_weight.unwrap_or(0.0) - b.effective_weight.unwrap_or(0.0)).abs() < 1e-12);
            assert!((a.orig_weight.unwrap_or(0.0) - b.orig_weight.unwrap_or(0.0)).abs() < 1e-12);
        }
        assert_eq!(live.bigrams.len(), reopened.bigrams.len());
        for (a, b) in live.bigrams.iter().zip(&reopened.bigrams) {
            assert_eq!((a.scheme, &a.left_char, &a.right_char, a.hits, a.updated_at, a.write_gen), (b.scheme, &b.left_char, &b.right_char, b.hits, b.updated_at, b.write_gen));
            assert!((a.effective_weight.unwrap_or(0.0) - b.effective_weight.unwrap_or(0.0)).abs() < 1e-12);
            assert!((a.orig_weight.unwrap_or(0.0) - b.orig_weight.unwrap_or(0.0)).abs() < 1e-12);
        }
        assert_eq!(live.negative_feedback.len(), reopened.negative_feedback.len());
        for (a, b) in live.negative_feedback.iter().zip(&reopened.negative_feedback) {
            assert_eq!((&a.raw_code, &a.rejected_surface, &a.preferred_surface, a.count, a.updated_at, a.write_gen), (&b.raw_code, &b.rejected_surface, &b.preferred_surface, b.count, b.updated_at, b.write_gen));
            assert!((a.effective_weight.unwrap_or(0.0) - b.effective_weight.unwrap_or(0.0)).abs() < 1e-12);
            assert!((a.orig_weight.unwrap_or(0.0) - b.orig_weight.unwrap_or(0.0)).abs() < 1e-12);
        }
        assert_eq!(live.personal_entities.len(), reopened.personal_entities.len());
        for (a, b) in live.personal_entities.iter().zip(&reopened.personal_entities) {
            assert_eq!((&a.raw_code, &a.surface, a.confirmations, a.updated_at, a.write_gen), (&b.raw_code, &b.surface, b.confirmations, b.updated_at, b.write_gen));
            assert!((a.effective_weight - b.effective_weight).abs() < 1e-12);
            assert!((a.orig_weight.unwrap_or(0.0) - b.orig_weight.unwrap_or(0.0)).abs() < 1e-12);
        }
    }

    #[test]
    fn types_are_send_and_sync() {
        assert_send_sync::<CompanionAssets>();
        assert_send_sync::<SmartPunctuator>();
        assert_send_sync::<UserStore>();
    }

    #[test]
    fn wal_persistence_and_starter_phrases_seeding_lifecycle() {
        let mem = UserStore::open_in_memory().unwrap();
        let mem_sum = mem.summary();
        assert_eq!((mem_sum.db_path.as_str(), mem_sum.wal_enabled, mem_sum.custom_phrase_count), (":memory:", false, 0));
        assert!(mem.list_custom_phrases().is_empty());

        let db = TempDb::new("wal_seed");
        {
            let store = UserStore::open(db.path()).unwrap();
            let sum = store.summary();
            assert!(sum.wal_enabled && sum.custom_phrase_count == 4);
            let phrases = store.list_custom_phrases();
            for (code, content) in [("/gh", "https://github.com/"), ("/sig", "Best regards,"), ("/shrug", r"¯\_(ツ)_/¯"), ("myime", "虎码二三四码混输")] {
                assert!(phrases.iter().any(|p| p.code == code && p.content == content));
            }
            let inline = store.match_inline_phrases("myime");
            assert_eq!((inline.len(), inline[0].content.as_str()), (1, "虎码二三四码混输"));
            assert!(store.match_inline_phrases("/gh").is_empty());

            store.record_commit(&[cspan(Some('水'), "uks", "汞", None)], "水汞");
            for p in phrases { store.delete_phrase(p.id).unwrap(); }
            assert!(store.list_custom_phrases().is_empty());
        }
        let reopened = UserStore::open(db.path()).unwrap();
        let sum = reopened.summary();
        assert!(sum.wal_enabled && (sum.custom_phrase_count, sum.habit_count, sum.bigram_count) == (0, 1, 1));
        assert_eq!(reopened.query_span_delta(None, "uks", "汞"), 0.0);
        assert!(reopened.query_span_delta(Some('水'), "uks", "汞") > 1.2 && reopened.query_bigram_bonus('水', '汞') > 0.2);
    }

    #[test]
    fn candidate_selection_passive_cap_and_backspace_penalty() {
        let store = UserStore::open_in_memory().unwrap();
        assert!((compute_entry_delta(1, 1, 0) - 1.4556).abs() < 0.01);

        for _ in 0..40 { store.record_commit(&[cspan_mod(None, "rust", "Rust", Some("rust"))], "Rust"); }
        assert!((store.query_span_delta(None, "rust", "Rust") - 0.90).abs() < 1e-6);

        store.record_commit(&[cspan(Some('窗'), "rui", "帷", Some("维"))], "窗帷");
        assert!(store.query_span_delta(Some('窗'), "rui", "帷") > 1.3 && store.query_span_delta(Some('窗'), "rui", "维") < -0.9);
        assert_eq!((store.query_span_delta(None, "rui", "帷"), store.query_span_delta(None, "rui", "维")), (0.0, 0.0));

        store.record_commit(&[cspan_mod(None, "go", "go", None)], "go");
        assert!(store.query_span_delta(None, "go", "go") > 0.2);
        neg_def(&store, &[(None, "go".into(), "go".into())]);
        assert!((store.query_span_delta(None, "go", "go") - (-1.8127)).abs() < 0.02);

        for _ in 0..60 {
            neg_def(&store, &[(Some('在'), "go".into(), "go".into())]);
            store.record_commit(&[cspan(Some('窗'), "rui", "帷", None)], "窗帷");
        }
        assert_eq!((store.query_span_delta(Some('在'), "go", "go"), store.query_span_delta(Some('窗'), "rui", "帷"), store.query_bigram_bonus('窗', '帷')), (-4.5, 6.0, 1.4));

        let (t0, mut acc) = (Instant::now(), 0.0);
        for _ in 0..10_000 {
            acc += store.query_span_delta(Some('窗'), "rui", "帷") + store.query_span_delta(Some('我'), "tupg", "我") + store.query_bigram_bonus('窗', '帷');
        }
        assert!(acc > 0.0 && t0.elapsed().as_millis() < 100);
    }

    #[test]
    fn custom_phrases_crud_macros_and_clear_habits() {
        let store = UserStore::open_in_memory().unwrap();
        for (c, txt) in [("", "hello"), ("bad code", "hello"), ("ok", "")] {
            assert!(store.upsert_phrase(phrase_req(None, c, txt, "", 1, true)).is_err());
        }
        let p_inline = store.upsert_phrase(phrase_req(None, "today", "日期:{DATE_ISO}", "今日日期", 2, true)).unwrap();
        let p_slash = store.upsert_phrase(phrase_req(None, "/mail", "hi@tiger-ime.dev", "邮箱", 1, true)).unwrap();

        let matched = store.match_inline_phrases("today");
        assert!(matched.len() == 1 && matched[0].content.starts_with("日期:20") && !matched[0].content.contains("{DATE_ISO}"));
        let listed = store.list_custom_phrases();
        assert_eq!((listed.len(), listed[0].id, listed[1].content.as_str()), (2, p_slash.id, "日期:{DATE_ISO}"));

        let updated = store.upsert_phrase(phrase_req(Some(p_inline.id), "today", "日期:{DATE_ISO}", "已禁用", 2, false)).unwrap();
        assert!(!updated.enabled && store.match_inline_phrases("today").is_empty());
        store.delete_phrase(p_slash.id).unwrap();
        assert_eq!(store.list_custom_phrases().len(), 1);

        store.record_reverse_lookup("饕餮饕", &CompanionAssets::empty());
        store.record_commit(&[cspan(Some('大'), "dfaq", "饕", None)], "大饕");
        store.record_personal_entity("dfgj", "饕餮", None);
        store.flush();

        let sb = store.summary();
        assert_eq!((sb.habit_count, sb.personal_entity_count, sb.notebook_count), (1, 1, 2));
        assert_eq!(sb.recent_lookups.iter().find(|n| n.ch == "饕").unwrap().lookup_count, 2);

        store.clear_habits(false, false).unwrap();
        let sm = store.summary();
        assert_eq!((sm.habit_count, sm.personal_entity_count, sm.custom_phrase_count, sm.notebook_count), (0, 0, 1, 2));

        store.clear_habits(true, true).unwrap();
        let sa = store.summary();
        assert_eq!((sa.custom_phrase_count, sa.notebook_count), (0, 0));
    }

    #[test]
    fn smart_punctuator_numeric_code_exemptions_and_quote_pairing() {
        let mut sp = SmartPunctuator::new();
        for ch in ['a', '7', ' ', '\'', '`'] { assert_eq!(sp.map_punct(ch, "", true), None); }
        for (ch, hist, expected) in [
            ('.', "3", "."), (':', "12", ":"), ('.', "圆周率", "。"), (':', "时间", "："),
            ('_', "snake", "_"), ('-', "my", "-"), ('/', "https:", "/"), ('/', "https:/", "/"),
            ('_', "破折号", "——"), (',', "你好", "，"), ('?', "你好", "？"), ('!', "你好", "！"),
            (';', "你好", "；"), ('(', "", "（"), (')', "", "）"), ('[', "", "【"), (']', "", "】"),
            ('<', "", "《"), ('>', "", "》"), ('\\', "", "、"), ('^', "", "……"), ('$', "", "￥"), ('~', "", "～"),
        ] {
            assert_eq!(sp.map_punct(ch, hist, true).as_deref(), Some(expected));
        }
        assert_eq!(sp.map_punct('"', "", true).as_deref(), Some("“"));
        assert!(sp.double_quote_open);
        assert_eq!(sp.map_punct('"', "“你好", true).as_deref(), Some("”"));
        assert!(!sp.double_quote_open);
        assert_eq!((sp.next_paired_single_quote(), sp.next_paired_single_quote()), ("‘", "’"));

        sp.sync_from_history("他说“还没关引号，且‘单引号也开着");
        assert!(sp.double_quote_open && sp.single_quote_open);
        assert_eq!((sp.map_punct('"', "", true).as_deref(), sp.next_paired_single_quote()), (Some("”"), "’"));
        for (ch, exp) in [(',', ","), ('.', "."), ('"', "\"")] { assert_eq!(sp.map_punct(ch, "你好", false).as_deref(), Some(exp)); }
    }

    #[test]
    fn macro_expansion_and_builtin_quick_symbols() {
        assert_eq!(
            expand_macros_at("{DATE_ISO} | {DATE_CN} | {DATE_COMPACT} | {TIME_HM} | {TIME_HMS} | {DATETIME_ISO} | {WEEKDAY_CN} | {WEEKDAY_ZHOU}", 1_709_186_709),
            "2024-02-29 | 2024年02月29日 | 20240229 | 14:05 | 14:05:09 | 2024-02-29 14:05 | 星期四 | 周四"
        );
        assert_eq!(expand_macros_at("{DATE_ISO} {WEEKDAY_CN} {WEEKDAY_ZHOU}", 1_709_425_800), "2024-03-03 星期日 周日");

        let assets = CompanionAssets::empty();
        assert!(assets.quick_symbol_count() >= 38);
        for (trig, surf) in [(";", "；"), (";;", "："), (";a", "！"), (";f", "“"), (";g", "”"), (";z", "|"), ("/dui", "✅"), ("/cuo", "❌")] {
            assert_eq!(assets.lookup_symbols(trig, &[], 4)[0].surface, surf);
        }
        let rq = assets.lookup_symbols("/rq", &[], 5);
        assert!(rq.len() == 3 && !rq[0].surface.contains('{'));

        let custom = vec![CustomPhraseEntry { id: 1, code: ";a".into(), content: "‼".into(), comment: "自定义双叹号".into(), sort_order: 1, enabled: true }];
        let merged = assets.lookup_symbols(";a", &custom, 4);
        assert!(merged.len() == 2 && merged[0].is_custom && merged[0].surface == "‼" && !merged[1].is_custom && merged[1].surface == "！");
    }

    #[test]
    fn loads_real_data_dir_pinyin_and_tiger_roots() {
        let data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        assert!(data_dir.is_dir());
        let assets = CompanionAssets::load_from_dir(&data_dir);
        assert!(assets.pinyin_entry_count() > 90_000 && assets.quick_symbol_count() >= 700);
        assert_eq!(assets.format_tiger_annotation("我"), "wǒ · tu/tupg · 丿[t] 扌[u] 戈[pg]");
        assert_eq!(assets.format_tiger_annotation("一"), "yī · fi · 一[fi]");
        let hint = assets.format_tiger_annotation("饕餮");
        assert!(hint.contains("饕[df/dfaq:") && hint.contains("餮[gj/gjeq:"));

        let py_taotie = assets.lookup_pinyin_all_exact("taotie", 8);
        assert!(py_taotie[0].text == "饕餮" && py_taotie[0].tiger_hint.contains("df/dfaq"));
        assert_eq!(assets.lookup_pinyin_all_exact("tao'tie", 8)[0].text, "饕餮");
        assert_eq!(assets.lookup_pinyin_all_exact("xi'an", 8)[0].text.chars().count(), 2);
        let py_huma = assets.lookup_pinyin_all_exact("huma", 8);
        assert!(py_huma.len() >= 2 && py_huma[0].text.chars().count() == 2 && py_huma.iter().any(|c| c.text.chars().count() == 1));
        assert!(assets.lookup_pinyin_all_exact("tt", 60).iter().any(|c| c.text == "饕餮"));
        let py_tao_all = assets.lookup_pinyin_all_exact("tao", 64);
        assert!(py_tao_all.len() > 100 && py_tao_all.iter().any(|c| c.text == "饕"));
        assert_eq!(assets.lookup_pinyin_all_exact("s", 64).len(), 64);

        let store = UserStore::open_in_memory().unwrap();
        store.record_reverse_lookup("饕餮", &assets);
        let sum = store.summary();
        assert_eq!(sum.notebook_count, 2);
        let tao = sum.recent_lookups.iter().find(|e| e.ch == "饕").unwrap();
        assert!(tao.full_code == "dfaq" && tao.short_code == "df" && !tao.root_split.is_empty());
    }

    #[test]
    fn paired_negative_feedback_boosts_preferred_penalizes_rejected_and_persists() {
        let db = TempDb::new("paired_feedback");
        {
            let store = UserStore::open(db.path()).unwrap();
            store.record_paired_correction("ruix", "维修", "维修");
            store.record_paired_correction("", "维修", "帷幕");
            store.record_paired_correction("rui", "维", "帷");
            assert_eq!((store.paired_correction_delta("ruix", "维修"), store.paired_correction_delta("rui", "维"), store.paired_correction_delta("rui", "帷")), (0.0, 0.0, 0.0));

            store.record_paired_correction("ruix", "维修", "帷幕");
            let (p1, r1) = (store.paired_correction_delta("ruix", "帷幕"), store.paired_correction_delta("ruix", "维修"));
            assert!(p1 > 0.7 && p1 < 1.0 && r1 < -0.8 && r1 > -1.1 && store.paired_correction_delta("ruix", "唯美") == 0.0);
            for _ in 0..80 { store.record_paired_correction("ruix", "维修", "帷幕"); }
            assert_eq!((store.paired_correction_delta("ruix", "帷幕"), store.paired_correction_delta("ruix", "维修")), (3.0, -3.5));
        }
        let reopened = UserStore::open(db.path()).unwrap();
        assert_eq!((reopened.paired_correction_delta("ruix", "帷幕"), reopened.paired_correction_delta("ruix", "维修")), (3.0, -3.5));
        reopened.clear_habits(false, false).unwrap();
        assert_eq!((reopened.paired_correction_delta("ruix", "帷幕"), reopened.paired_correction_delta("ruix", "维修")), (0.0, 0.0));
    }

    #[test]
    fn tigersync_v2_roundtrip_v1_compat_stale_guard_and_idempotent_merge() {
        let store_a = UserStore::open_in_memory().unwrap();
        store_a.record_commit(&[cspan(Some('水'), "uks", "汞", None)], "水汞");
        store_a.record_paired_correction("ruix", "维修", "帷幕");
        store_a.record_personal_entity("muwxgy", "林黛玉", Some(2.4));
        store_a.advance_commit_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS);

        let snap_a = store_a.export_sync_snapshot();
        assert!(snap_a.version == SYNC_SNAPSHOT_VERSION && snap_a.exported_at_secs > 0 && snap_a.habits[0].effective_weight.unwrap_or(0.0) > 0.0);
        assert!(snap_a.bigrams[0].effective_weight.unwrap_or(0.0) > 0.0 && snap_a.negative_feedback[0].effective_weight.unwrap_or(0.0) > 0.0 && snap_a.personal_entities[0].effective_weight > 0.0);
        let decoded: UserSyncSnapshot = serde_json::from_str(&serde_json::to_string(&snap_a).unwrap()).unwrap();
        assert_eq!(decoded, snap_a);

        let store_b = UserStore::open_in_memory().unwrap();
        store_b.advance_commit_ticks(42_000);
        let r1 = store_b.import_sync_snapshot(&decoded).unwrap();
        assert_eq!((r1.habits_merged, r1.bigrams_merged, r1.negative_feedback_merged, r1.personal_entities_merged, r1.total_habits), (1, 1, 1, 1, 1));

        let (d1, p1, e1) = (store_b.query_span_delta(Some('水'), "uks", "汞"), store_b.paired_correction_delta("ruix", "帷幕"), ents_def(&store_b, "muwxgy"));
        assert!(e1.len() == 1 && (d1 - store_a.query_span_delta(Some('水'), "uks", "汞")).abs() < 1e-9);
        let snap_b1 = store_b.export_sync_snapshot();
        assert_eq!(store_b.import_sync_snapshot(&decoded).unwrap().total_habits, 1);
        assert!((store_b.query_span_delta(Some('水'), "uks", "汞") - d1).abs() < 1e-12 && (store_b.paired_correction_delta("ruix", "帷幕") - p1).abs() < 1e-12);
        assert_eq!(ents_def(&store_b, "muwxgy"), e1);
        assert_approx_snap_eq(&store_b.export_sync_snapshot(), &snap_b1);

        let v1_snap: UserSyncSnapshot = serde_json::from_str(
            r#"{"version":1,"exported_at_secs":1750000000,"cleared_before_epoch":0,"habits":[{"raw_code":"zh","context_prev":"","surface":"虎","pos_hits":3,"locked_hits":1,"neg_hits":0,"updated_at":1750000000}],"bigrams":[{"left_char":"虎","right_char":"码","hits":2,"updated_at":1750000000}],"negative_feedback":[]}"#,
        ).unwrap();
        assert_eq!((v1_snap.version, v1_snap.habits[0].effective_weight), (1, None));
        let v1_rep = store_b.import_sync_snapshot(&v1_snap).unwrap();
        assert!(v1_rep.habits_merged == 1 && v1_rep.bigrams_merged == 1 && store_b.query_span_delta(None, "zh", "虎") > 1.5 && store_b.query_bigram_bonus('虎', '码') > 0.3);

        let local_before = store_b.query_span_delta(None, "zh", "虎");
        store_b.advance_commit_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS);
        let decayed_local = store_b.query_span_delta(None, "zh", "虎");
        assert!((decayed_local - local_before * 0.5).abs() < 1e-6);

        let stale_ts = 1_750_000_000 - 45 * 86_400;
        let stale_snap = UserSyncSnapshot { version: 2, exported_at_secs: stale_ts, cleared_before_epoch: 0, habits: vec![shabit("zh", "", "虎", 10, 5, 0, stale_ts, Some(5.0))], ..UserSyncSnapshot::default() };
        store_b.import_sync_snapshot(&stale_snap).unwrap();
        assert!((store_b.query_span_delta(None, "zh", "虎") - decayed_local).abs() < 1e-6);

        let mut bad_snap = decoded;
        bad_snap.version = 99;
        assert!(store_b.import_sync_snapshot(&bad_snap).is_err());
    }

    #[test]
    fn tigersync_tombstone_prevents_resurrection_and_purges_stale_local_rows() {
        let db = TempDb::new("tombstone");
        {
            let store = UserStore::open(db.path()).unwrap();
            store.clear_habits(false, false).unwrap();
            let cleared_ts = store.export_sync_snapshot().cleared_before_epoch;
            assert!(cleared_ts > 0);
            let (stale_ts, fresh_ts) = (cleared_ts.saturating_sub(120), cleared_ts + 10);
            let incoming = UserSyncSnapshot {
                version: 2, exported_at_secs: fresh_ts, cleared_before_epoch: 0,
                habits: vec![shabit("old", "", "旧", 5, 2, 0, stale_ts, Some(2.5)), shabit("new", "", "新", 3, 1, 0, fresh_ts, Some(2.0))],
                bigrams: vec![sbigram("旧", "词", 4, stale_ts, Some(0.8))],
                negative_feedback: vec![sneg("old", "甲", "乙", 3, stale_ts, Some(3.0))],
                personal_entities: vec![sent("oldent", "旧实体", 2.2, 2, stale_ts), sent("newent", "新实体", 2.2, 2, fresh_ts)],
                ..UserSyncSnapshot::default()
            };
            let rep = store.import_sync_snapshot(&incoming).unwrap();
            assert_eq!((rep.habits_merged, rep.bigrams_merged, rep.negative_feedback_merged, rep.personal_entities_merged, rep.total_habits), (1, 0, 0, 1, 1));
            assert_eq!((store.query_span_delta(None, "old", "旧"), store.query_bigram_bonus('旧', '词'), store.paired_correction_delta("old", "乙")), (0.0, 0.0, 0.0));
            assert!(store.query_span_delta(None, "new", "新") > 1.5 && ents_def(&store, "oldent").is_empty() && ents_def(&store, "newent").len() == 1);
        }
        let reopened = UserStore::open(db.path()).unwrap();
        let before = reopened.export_sync_snapshot();
        assert!(before.cleared_before_epoch > 0 && before.habits.len() == 1 && before.personal_entities.len() == 1);
        let newer = before.cleared_before_epoch + 1000;
        let purge = UserSyncSnapshot { version: 2, exported_at_secs: newer, cleared_before_epoch: newer, ..UserSyncSnapshot::default() };
        assert_eq!(reopened.import_sync_snapshot(&purge).unwrap().total_habits, 0);
        assert!(reopened.query_span_delta(None, "new", "新") == 0.0 && ents_def(&reopened, "newent").is_empty() && reopened.export_sync_snapshot().cleared_before_epoch == newer);
    }

    #[test]
    fn commit_tick_ema_decay_prevents_resurrection_and_vacation_wipeout() {
        let db = TempDb::new("tick_ema");
        {
            let store = UserStore::open(db.path()).unwrap();
            assert_eq!(store.commit_tick(), 0);
            for _ in 0..4 { store.record_commit(&[cspan(Some('水'), "uks", "汞", None)], "水汞"); }
            let peak = store.query_span_delta(Some('水'), "uks", "汞");
            assert!((peak - 5.8).abs() < 1e-6);

            {
                let _clock_guard = ClockResetGuard::lock();
                let future = now_unix_secs() + 180 * 86_400;
                set_now_unix_secs(future);
                assert_eq!(now_unix_secs(), future);
                assert!((store.query_span_delta(Some('水'), "uks", "汞") - peak).abs() < 1e-9);
            }
            assert!(now_unix_secs() < u64::MAX);

            store.advance_commit_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert!((store.query_span_delta(Some('水'), "uks", "汞") - peak * 0.5).abs() < 1e-6);
            assert!((store.query_span_delta_with_half_life_ticks(Some('水'), "uks", "汞", 0) - peak).abs() < 1e-6);

            store.advance_commit_ticks(9 * DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert!(store.query_span_delta(Some('水'), "uks", "汞") < 0.01);

            store.record_commit(&[cspan(Some('水'), "uks", "汞", None)], "水汞");
            let after = store.query_span_delta(Some('水'), "uks", "汞");
            assert!(after > 1.44 && after < 1.47);
        }
        let reopened = UserStore::open(db.path()).unwrap();
        assert_eq!((reopened.commit_tick(), reopened.summary().commit_tick), (10 * DEFAULT_HABIT_HALF_LIFE_TICKS, 10 * DEFAULT_HABIT_HALF_LIFE_TICKS));
        let d = reopened.query_span_delta(Some('水'), "uks", "汞");
        assert!(d > 1.44 && d < 1.47);
    }

    #[test]
    fn margin_driven_jump_personal_entities_forget_habit_and_revert() {
        let db = TempDb::new("margin_entities_forget");
        {
            let store = UserStore::open(db.path()).unwrap();
            let ops_jump = store.record_commit(&[cspan_jump(Some('开'), "fa", "设", Some("发"), 3.4)], "开设");
            assert!(store.query_span_delta(Some('开'), "fa", "设") > 4.5);
            revert_def(&store, &ops_jump);
            assert_eq!((store.query_span_delta(Some('开'), "fa", "设"), store.query_span_delta(Some('开'), "fa", "发"), store.summary().habit_count), (0.0, 0.0, 0));

            for (c, s) in [("w", "我"), ("abcdefg", "一二三四五六七"), ("rust", "Rust语言"), ("", "林黛玉")] {
                assert!(store.record_personal_entity(c, s, None).is_empty());
            }
            let ent_op1 = store.record_personal_entity("muwxgy", "林黛玉", None);
            assert!(!ent_op1.is_empty());
            let w1 = ents_def(&store, "muwxgy")[0].1;
            let ent_op2 = store.record_personal_entity("muwxgy", "林黛玉", Some(2.2));
            assert!(!store.record_personal_entity("muwxgy", "木卫一", None).is_empty());

            let hits = ents_def(&store, "muwxgy");
            assert!(hits.len() == 2 && hits[0].0 == "林黛玉" && hits[0].2 == 2 && hits[0].1 > 5.5 && hits[1].0 == "木卫一" && hits[1].2 == 1);

            revert_def(&store, &ent_op2);
            let lin = ents_def(&store, "muwxgy").into_iter().find(|h| h.0 == "林黛玉").unwrap();
            assert!(lin.2 == 1 && (lin.1 - w1).abs() < 1e-9);

            store.record_paired_correction("muwxgy", "木卫一", "林黛玉");
            store.record_commit(&[cspan(Some('看'), "muwxgy", "林黛玉", None)], "看林黛玉");
            let rev_before = store.revision();
            assert_eq!(store.forget_habit("林黛玉").unwrap(), 6);
            assert!(store.revision() > rev_before);
            assert_eq!((store.query_span_delta(Some('看'), "muwxgy", "林黛玉"), store.paired_correction_delta("muwxgy", "林黛玉"), store.query_bigram_bonus('林', '黛'), store.query_bigram_bonus('黛', '玉')), (0.0, 0.0, 0.0, 0.0));
            assert!(store.query_bigram_bonus('看', '林') > 0.0 && ents_def(&store, "muwxgy")[0].0 == "木卫一");
        }
        let reopened = UserStore::open(db.path()).unwrap();
        assert!(reopened.summary().personal_entity_count == 1 && ents_def(&reopened, "muwxgy")[0].0 == "木卫一");
        assert!(reopened.forget_habit("muwxgy").unwrap() == 1 && ents_def(&reopened, "muwxgy").is_empty());
    }

    #[test]
    fn migrates_legacy_pre_v2_sqlite_schema_seamlessly() {
        let db = TempDb::new("legacy_migration");
        fs::create_dir_all(db.path().parent().unwrap()).unwrap();
        rusqlite::Connection::open(db.path())
            .unwrap()
            .execute_batch(
                "CREATE TABLE code_habits (raw_code TEXT NOT NULL, context_prev TEXT NOT NULL, surface TEXT NOT NULL, pos_hits INTEGER NOT NULL DEFAULT 0, locked_hits INTEGER NOT NULL DEFAULT 0, neg_hits INTEGER NOT NULL DEFAULT 0, updated_at INTEGER NOT NULL, PRIMARY KEY (raw_code, context_prev, surface));
                 CREATE TABLE user_bigrams (left_char TEXT NOT NULL, right_char TEXT NOT NULL, hits INTEGER NOT NULL DEFAULT 0, updated_at INTEGER NOT NULL, PRIMARY KEY (left_char, right_char));
                 CREATE TABLE negative_feedback (raw_code TEXT NOT NULL, rejected_surface TEXT NOT NULL, preferred_surface TEXT NOT NULL, count INTEGER NOT NULL DEFAULT 0, updated_at INTEGER NOT NULL, PRIMARY KEY (raw_code, rejected_surface, preferred_surface));
                 INSERT INTO code_habits VALUES ('uks', '水', '汞', 2, 1, 0, 1750000000);
                 INSERT INTO user_bigrams VALUES ('水', '汞', 3, 1750000000);
                 INSERT INTO negative_feedback VALUES ('ruix', '维修', '帷幕', 2, 1750000000);",
            )
            .unwrap();
        let store = UserStore::open(db.path()).unwrap();
        assert!(store.query_span_delta(Some('水'), "uks", "汞") > 1.2 && store.query_bigram_bonus('水', '汞') > 0.3 && store.paired_correction_delta("ruix", "帷幕") > 1.0);
        store.advance_commit_tick();
        store.flush();
    }

    #[test]
    fn zero_passive_reinforcement_and_revision_monotonicity() {
        let store = UserStore::open_in_memory().unwrap();
        assert_eq!(store.revision(), 1);
        let passive = store.record_commit(&[cspan_passive(Some('窗'), "rui", "维"), cspan_passive(Some('维'), "xiu", "修")], "窗维修");
        assert!(passive.is_empty() && store.revision() == 1 && store.advance_commit_tick() == 1 && store.revision() == 1);
        revert_def(&store, &passive);
        assert_eq!(store.revision(), 1);

        let ops = store.record_commit(&[cspan(Some('窗'), "rui", "帷", Some("维"))], "窗帷");
        assert!(!ops.is_empty() && store.revision() == 2);
        revert_def(&store, &ops);
        assert_eq!(store.revision(), 3);
        neg_def(&store, &[(None, "go".into(), "go".into())]);
        assert_eq!(store.revision(), 4);
        store.record_paired_correction("rui", "维", "帷");
        assert_eq!(store.revision(), 4);
        store.record_paired_correction("go", "构", "go");
        assert_eq!(store.revision(), 5);
        let p = store.upsert_phrase(phrase_req(None, "hi", "你好", "", 1, true)).unwrap();
        assert_eq!(store.revision(), 6);
        store.delete_phrase(p.id).unwrap();
        assert_eq!(store.revision(), 7);
        let snap = store.export_sync_snapshot();
        store.import_sync_snapshot(&snap).unwrap();
        assert_eq!(store.revision(), 8);
        store.clear_habits(false, false).unwrap();
        assert_eq!(store.revision(), 9);
    }

    #[test]
    fn standalone_single_cjk_protection_and_contextual_only() {
        let store = UserStore::open_in_memory().unwrap();
        let standalone = CommitSpanRecord { is_standalone_single_cjk: true, ..cspan(None, "jx", "您", Some("你")) };
        assert!(store.record_commit(&[standalone], "您").is_empty() && store.revision() == 1);
        assert_eq!((store.query_span_delta(None, "jx", "您"), store.query_span_delta(None, "jx", "你")), (0.0, 0.0));
        assert!(store.record_commit(&[cspan(None, "uks", "汞", None)], "汞").is_empty() && store.revision() == 1);

        let ops_ctx = store.record_commit(&[cspan(Some('水'), "uks", "汞", None)], "水汞");
        assert!(!ops_ctx.is_empty() && store.query_span_delta(None, "uks", "汞") == 0.0);
        assert!(store.query_span_delta(Some('水'), "uks", "汞") > 1.2);

        let ops_multi = store.record_commit(&[cspan(Some('窗'), "ruix", "帷幕", Some("维修"))], "窗帷幕");
        assert!(!ops_multi.is_empty() && store.query_span_delta(None, "ruix", "帷幕") > 1.4 && store.query_span_delta(Some('窗'), "ruix", "帷幕") > 2.5);
        assert!(store.query_span_delta(None, "ruix", "维修") < -1.0 && store.query_span_delta(Some('窗'), "ruix", "维修") < -2.0);
    }

    #[test]
    fn paired_correction_single_cjk_guard_vs_multichar_and_cross_track() {
        let store = UserStore::open_in_memory().unwrap();
        store.record_paired_correction("jx", "你", "您");
        assert_eq!((store.paired_correction_delta("jx", "您"), store.paired_correction_delta("jx", "你"), store.revision()), (0.0, 0.0, 1));
        for (i, (c, rej, pref)) in [("ruix", "维修", "帷幕"), ("go", "构", "go"), ("rust", "rust", "Rust")].into_iter().enumerate() {
            store.record_paired_correction(c, rej, pref);
            assert!(store.paired_correction_delta(c, pref) > 0.7 && store.paired_correction_delta(c, rej) < -0.8 && store.revision() == (i as u64 + 2));
        }
    }

    #[test]
    fn user_bigrams_filter_function_chars_and_ignore_unoverridden_full_text() {
        let store = UserStore::open_in_memory().unwrap();
        let ops = store.record_commit(
            &[cspan(Some('的'), "ruix", "帷幕", Some("维修")), cspan(Some('窗'), "uks", "汞", None), cspan(Some('水'), "de", "的", None)],
            "今天天气的帷幕窗汞水的",
        );
        assert!(!ops.is_empty());
        assert!(store.query_bigram_bonus('帷', '幕') > 0.2 && store.query_bigram_bonus('窗', '汞') > 0.2);
        for (l, r) in [('的', '帷'), ('水', '的'), ('今', '天'), ('天', '气')] { assert_eq!(store.query_bigram_bonus(l, r), 0.0); }
    }

    #[test]
    fn revert_commit_rolls_back_in_memory_and_sqlite_persistence() {
        let db = TempDb::new("revert_commit");
        {
            let store = UserStore::open(db.path()).unwrap();
            let ops1 = store.record_commit(&[cspan(Some('窗'), "ruix", "帷幕", Some("维修"))], "窗帷幕");
            let (ctx1, glob1, beaten1, bg1) = (
                store.query_span_delta(Some('窗'), "ruix", "帷幕"),
                store.query_span_delta(None, "ruix", "帷幕"),
                store.query_span_delta(Some('窗'), "ruix", "维修"),
                store.query_bigram_bonus('窗', '帷'),
            );
            let ops2 = store.record_commit(&[cspan_jump(Some('窗'), "ruix", "帷幕", Some("维修"), 2.0), cspan(Some('水'), "uks", "汞", None)], "窗帷幕水汞");
            assert!(store.query_span_delta(Some('窗'), "ruix", "帷幕") > ctx1 && store.query_span_delta(Some('水'), "uks", "汞") > 1.2);

            revert_def(&store, &ops2);
            assert!((store.query_span_delta(Some('窗'), "ruix", "帷幕") - ctx1).abs() < 1e-6 && (store.query_span_delta(None, "ruix", "帷幕") - glob1).abs() < 1e-6);
            assert!((store.query_span_delta(Some('窗'), "ruix", "维修") - beaten1).abs() < 1e-6 && (store.query_bigram_bonus('窗', '帷') - bg1).abs() < 1e-6);
            assert_eq!((store.query_span_delta(Some('水'), "uks", "汞"), store.query_bigram_bonus('水', '汞'), store.summary().habit_count, store.summary().bigram_count), (0.0, 0.0, 4, 2));

            store.flush();
            assert!((UserStore::open(db.path()).unwrap().query_span_delta(Some('窗'), "ruix", "帷幕") - ctx1).abs() < 1e-6);
            drop(store);

            let reopened = UserStore::open(db.path()).unwrap();
            assert!((reopened.query_span_delta(Some('窗'), "ruix", "帷幕") - ctx1).abs() < 1e-6 && (reopened.summary().habit_count, reopened.summary().bigram_count) == (4, 2));
            revert_def(&reopened, &ops1);
            assert_eq!((reopened.summary().habit_count, reopened.summary().bigram_count), (0, 0));
        }
        let reopened = UserStore::open(db.path()).unwrap();
        assert_eq!((reopened.summary().habit_count, reopened.summary().bigram_count), (0, 0));
    }

    #[test]
    fn async_sqlite_writer_nonblocking_hot_path_and_flush_persistence() {
        let db = TempDb::new("async_writer_perf");
        {
            let store = UserStore::open(db.path()).unwrap();
            let sample = [cspan_jump(Some('数'), "juku", "据库", Some("剧酷"), 1.6)];
            let (iters, t0) = (250_u64, Instant::now());
            for _ in 0..iters { store.record_commit(&sample, "数据库"); store.advance_commit_tick(); }
            store.record_personal_entity("ujku", "数据库", Some(2.0));
            assert!((t0.elapsed().as_micros() as f64) / ((iters * 2 + 1) as f64) < 25.0);
            assert!(store.commit_tick() == iters && !ents_def(&store, "ujku").is_empty());
            store.flush();
        }
        let reopened = UserStore::open(db.path()).unwrap();
        assert!(reopened.commit_tick() == 250 && reopened.query_span_delta(Some('数'), "juku", "据库") > 4.0 && ents_def(&reopened, "ujku")[0].0 == "数据库");
    }

    #[test]
    fn decode_config_and_pack_info_serde_defaults() {
        use tiger_types::{DecodeConfig, PackInfo};
        let def = DecodeConfig::default();
        assert!(def.habit_half_life_ticks == 10_000 && def.enabled_packs.is_empty());
        let mut val = serde_json::to_value(&def).unwrap();
        let obj = val.as_object_mut().unwrap();
        obj.remove("habit_half_life_ticks");
        obj.remove("enabled_packs");
        obj.insert("habit_half_life_days".into(), serde_json::json!(45.0));
        let migrated: DecodeConfig = serde_json::from_value(val).unwrap();
        assert!(migrated.habit_half_life_ticks == 10_000 && migrated.enabled_packs.is_empty());
        let pack = PackInfo { id: "developer".into(), name: "Developer Pack".into(), description: "Tech lexicon".into(), version: "1.0.0".into(), en_word_count: 1200, zh_phrase_count: 350, enabled: true };
        assert_eq!(serde_json::from_str::<PackInfo>(&serde_json::to_string(&pack).unwrap()).unwrap(), pack);
    }

    #[test]
    fn revert_commit_rolls_back_neg_feedback_ops_in_memory_and_sqlite() {
        let db = TempDb::new("revert_neg_feedback");
        let op1;
        {
            let store = UserStore::open(db.path()).unwrap();
            op1 = store.record_paired_correction("ruix", "维修", "帷幕");
            assert!(!op1.is_empty());
            let (p1, r1) = (store.paired_correction_delta("ruix", "帷幕"), store.paired_correction_delta("ruix", "维修"));
            let op2 = store.record_paired_correction("ruix", "维修", "帷幕");
            assert!(store.paired_correction_delta("ruix", "帷幕") > p1);
            revert_def(&store, &op2);
            assert!((store.paired_correction_delta("ruix", "帷幕") - p1).abs() < 1e-9 && (store.paired_correction_delta("ruix", "维修") - r1).abs() < 1e-9);
            store.flush();
        }
        {
            let reopened = UserStore::open(db.path()).unwrap();
            let pref = reopened.paired_correction_delta("ruix", "帷幕");
            assert!(pref > 0.7 && pref < 1.0);
            revert_def(&reopened, &op1);
            assert_eq!((reopened.paired_correction_delta("ruix", "帷幕"), reopened.paired_correction_delta("ruix", "维修")), (0.0, 0.0));
            reopened.flush();
        }
        let reopened = UserStore::open(db.path()).unwrap();
        assert_eq!((reopened.paired_correction_delta("ruix", "帷幕"), reopened.paired_correction_delta("ruix", "维修")), (0.0, 0.0));
    }

    #[test]
    fn half_life_ticks_zero_disables_decay_across_all_write_revert_export_summary_paths() {
        let store = UserStore::open_in_memory().unwrap();
        let span = [cspan(Some('水'), "uks", "汞", None)];
        store.record_commit_with_half_life_ticks(&span, "水汞", 0);
        store.record_paired_correction_with_half_life_ticks("ruix", "维修", "帷幕", 0);
        store.record_personal_entity_with_half_life_ticks("muwxgy", "林黛玉", None, 0);
        let (h1, bg1, nf1, ew1) = (
            store.query_span_delta_with_half_life_ticks(Some('水'), "uks", "汞", 0),
            store.query_bigram_bonus_with_half_life_ticks('水', '汞', 0),
            store.paired_correction_delta_with_half_life_ticks("ruix", "帷幕", 0),
            store.lookup_personal_entities_with_half_life_ticks("muwxgy", 0)[0].1,
        );

        store.advance_commit_ticks(5 * DEFAULT_HABIT_HALF_LIFE_TICKS);
        let mut undo2 = store.record_commit_with_half_life_ticks(&span, "水汞", 0);
        let mut nf_op2 = store.record_paired_correction_with_half_life_ticks("ruix", "维修", "帷幕", 0);
        let mut ent_op2 = store.record_personal_entity_with_half_life_ticks("muwxgy", "林黛玉", None, 0);

        let (h2, bg2, ew2) = (
            store.query_span_delta_with_half_life_ticks(Some('水'), "uks", "汞", 0),
            store.query_bigram_bonus_with_half_life_ticks('水', '汞', 0),
            store.lookup_personal_entities_with_half_life_ticks("muwxgy", 0)[0].1,
        );
        assert!((h2 - 2.0 * h1).abs() < 1e-9 && (bg2 - 2.0 * bg1).abs() < 1e-9 && (ew2 - 2.0 * ew1).abs() < 1e-9 && !nf_op2.is_empty());

        store.advance_commit_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS);
        assert!((store.export_sync_snapshot_with_half_life_ticks(0).habits[0].effective_weight.unwrap() - h2).abs() < 1e-9);
        assert!((store.export_sync_snapshot().habits[0].effective_weight.unwrap() - h2 * 0.5).abs() < 1e-9);
        assert!((store.summary_with_half_life_ticks(0).top_habits[0].net_delta - h2).abs() < 1e-9 && (store.summary().top_habits[0].net_delta - h2 * 0.5).abs() < 1e-9);

        undo2.extend_from(&mut ent_op2);
        undo2.extend_from(&mut nf_op2);
        store.revert_commit_with_half_life_ticks(&undo2, 0);
        assert!((store.query_span_delta_with_half_life_ticks(Some('水'), "uks", "汞", 0) - h1).abs() < 1e-9);
        assert!((store.query_bigram_bonus_with_half_life_ticks('水', '汞', 0) - bg1).abs() < 1e-9);
        assert!((store.paired_correction_delta_with_half_life_ticks("ruix", "帷幕", 0) - nf1).abs() < 1e-9);
        assert!((store.lookup_personal_entities_with_half_life_ticks("muwxgy", 0)[0].1 - ew1).abs() < 1e-9);
    }

    #[test]
    fn crdt_v2_commutativity_associativity_stale_guard_and_signed_habits() {
        let base_ts: u64 = 1_760_000_000;
        let (stale_ts, newer_ts) = (base_ts - 45 * 86_400, base_ts + 300);
        let make_snap = |habits, bigrams, negs, ents| UserSyncSnapshot { version: 2, exported_at_secs: newer_ts, cleared_before_epoch: 0, habits, bigrams, negative_feedback: negs, personal_entities: ents, ..UserSyncSnapshot::default() };

        let snap_a_in = make_snap(
            vec![
                shabit("stale_case", "水", "汞", 2, 1, 0, base_ts, Some(1.2)),
                shabit("neg_both", "", "go", 0, 0, 2, base_ts, Some(-2.1)),
                shabit("opp_lww", "窗", "维", 3, 1, 0, base_ts, Some(2.5)),
                shabit("opp_tie", "开", "发", 2, 1, 0, base_ts, Some(1.5)),
            ],
            vec![sbigram("水", "汞", 2, base_ts, Some(0.5))],
            vec![sneg("ruix", "维修", "帷幕", 2, base_ts, Some(2.0))],
            vec![sent("muwxgy", "林黛玉", 2.0, 2, base_ts)],
        );
        let snap_b_in = make_snap(
            vec![
                shabit("stale_case", "水", "汞", 15, 7, 0, stale_ts, Some(5.0)),
                shabit("neg_both", "", "go", 0, 0, 4, newer_ts, Some(-3.2)),
                shabit("opp_lww", "窗", "维", 0, 0, 2, newer_ts, Some(-1.9)),
                shabit("opp_tie", "开", "发", 0, 0, 3, base_ts, Some(-2.4)),
            ],
            vec![sbigram("水", "汞", 99, stale_ts, Some(1.4))],
            vec![sneg("ruix", "维修", "帷幕", 50, stale_ts, Some(50.0))],
            vec![sent("muwxgy", "林黛玉", 6.0, 40, stale_ts)],
        );

        let (store_ab, store_ba) = (UserStore::open_in_memory().unwrap(), UserStore::open_in_memory().unwrap());
        store_ab.import_sync_snapshot(&snap_a_in).unwrap();
        let exported_a = store_ab.export_sync_snapshot();
        assert!(exported_a.habits.iter().any(|h| h.raw_code == "neg_both" && h.effective_weight == Some(-2.1)));
        store_ba.import_sync_snapshot(&snap_b_in).unwrap();
        let exported_b = store_ba.export_sync_snapshot();

        store_ab.import_sync_snapshot(&exported_b).unwrap();
        store_ba.import_sync_snapshot(&exported_a).unwrap();
        let (final_ab, final_ba) = (store_ab.export_sync_snapshot(), store_ba.export_sync_snapshot());
        assert_eq!((&final_ab.habits, &final_ab.bigrams, &final_ab.negative_feedback, &final_ab.personal_entities), (&final_ba.habits, &final_ba.bigrams, &final_ba.negative_feedback, &final_ba.personal_entities));

        let find_h = |code: &str| final_ab.habits.iter().find(|h| h.raw_code == code).unwrap();
        let stale_h = find_h("stale_case");
        assert!(stale_h.pos_hits == 2 && stale_h.locked_hits == 1 && (stale_h.effective_weight.unwrap() - 1.2).abs() < 1e-9);
        assert_eq!((final_ab.bigrams[0].hits, final_ab.negative_feedback[0].count, final_ab.personal_entities[0].confirmations), (2, 2, 2));
        assert!((find_h("neg_both").effective_weight.unwrap() - (-3.2)).abs() < 1e-9 && find_h("neg_both").neg_hits == 4);
        assert!((find_h("opp_lww").effective_weight.unwrap() - (-1.9)).abs() < 1e-9 && (find_h("opp_lww").pos_hits, find_h("opp_lww").neg_hits) == (0, 2));
        assert!((find_h("opp_tie").effective_weight.unwrap() - (-2.4)).abs() < 1e-9);

        let snap_c = make_snap(vec![shabit("neg_both", "", "go", 0, 0, 6, newer_ts + 10, Some(-4.0)), shabit("opp_lww", "窗", "维", 5, 2, 0, newer_ts + 20, Some(3.1))], Vec::new(), Vec::new(), Vec::new());
        let (left_assoc, bc_store, right_assoc) = (UserStore::open_in_memory().unwrap(), UserStore::open_in_memory().unwrap(), UserStore::open_in_memory().unwrap());
        left_assoc.import_sync_snapshot(&final_ab).unwrap();
        left_assoc.import_sync_snapshot(&snap_c).unwrap();
        bc_store.import_sync_snapshot(&exported_b).unwrap();
        bc_store.import_sync_snapshot(&snap_c).unwrap();
        right_assoc.import_sync_snapshot(&exported_a).unwrap();
        right_assoc.import_sync_snapshot(&bc_store.export_sync_snapshot()).unwrap();
        assert_eq!(left_assoc.export_sync_snapshot().habits, right_assoc.export_sync_snapshot().habits);
    }

    #[test]
    fn forget_habit_purges_user_bigrams_single_and_multichar() {
        let db = TempDb::new("forget_bigrams");
        {
            let store = UserStore::open(db.path()).unwrap();
            store.record_commit(&[cspan(Some('看'), "muwxgy", "林黛玉", None), cspan(Some('水'), "uks", "汞", None)], "看林黛玉水汞");
            for (l, r) in [('看', '林'), ('林', '黛'), ('黛', '玉'), ('水', '汞')] { assert!(store.query_bigram_bonus(l, r) > 0.0); }
            store.forget_habit("林黛玉").unwrap();
            assert_eq!((store.query_bigram_bonus('林', '黛'), store.query_bigram_bonus('黛', '玉')), (0.0, 0.0));
            assert!(store.query_bigram_bonus('看', '林') > 0.0 && store.query_bigram_bonus('水', '汞') > 0.0);
            assert!(store.forget_habit("林").unwrap() == 1 && store.query_bigram_bonus('看', '林') == 0.0 && store.query_bigram_bonus('水', '汞') > 0.0);
        }
        let reopened = UserStore::open(db.path()).unwrap();
        for (l, r) in [('林', '黛'), ('黛', '玉'), ('看', '林')] { assert_eq!(reopened.query_bigram_bonus(l, r), 0.0); }
        assert!(reopened.query_bigram_bonus('水', '汞') > 0.0);
    }

    #[test]
    fn apply_revert_commit_coalesces_duplicate_habit_keys_without_premature_deletion() {
        let db = TempDb::new("coalesce_revert");
        {
            let store = UserStore::open(db.path()).unwrap();
            store.record_commit(&[cspan(Some('开'), "fa", "设", Some("发"))], "开设");
            assert!((store.query_span_delta(Some('开'), "fa", "发") - (-1.05)).abs() < 1e-9);

            let ops2 = store.record_commit(&[cspan(Some('开'), "fa", "发", None), cspan(Some('开'), "fa", "发", None)], "开发开发");
            assert_eq!(ops2.0.len(), 4);
            revert_def(&store, &ops2);
            assert!((store.query_span_delta(Some('开'), "fa", "发") - (-1.05)).abs() < 1e-9);

            let ops3 = store.record_commit(&[cspan_jump(Some('开'), "fa", "发", None, 1.6)], "开发");
            assert!((store.query_span_delta(Some('开'), "fa", "发") - 2.0).abs() < 1e-6);
            revert_def(&store, &ops3);
            assert!((store.query_span_delta(Some('开'), "fa", "发") - (-1.05)).abs() < 1e-6);
            store.flush();
        }
        assert!((UserStore::open(db.path()).unwrap().query_span_delta(Some('开'), "fa", "发") - (-1.05)).abs() < 1e-6);
    }

    #[test]
    fn schema_v2_prevents_zombie_resurrection_on_reopen() {
        let db = TempDb::new("no_zombie_resurrection");
        UserStore::open(db.path()).unwrap().flush();
        {
            let conn = rusqlite::Connection::open(db.path()).unwrap();
            assert_eq!(conn.query_row("SELECT value FROM store_meta WHERE key = 'schema_version'", [], |r| r.get::<_, String>(0)).unwrap(), "6");
            conn.execute_batch(
                "INSERT INTO code_habits VALUES ('uks', '水', '汞', 5, 2, 0, 0.0, 100, 1750000000, 0, 0.0);
                 INSERT INTO user_bigrams VALUES ('tiger', '水', '汞', 5, 0.0, 100, 1750000000, 0, 0.0);
                 INSERT INTO negative_feedback VALUES ('ruix', '维修', '帷幕', 5, 0.0, 100, 1750000000, 0, 0.0);",
            ).unwrap();
        }
        let reopened = UserStore::open(db.path()).unwrap();
        assert_eq!((reopened.query_span_delta(Some('水'), "uks", "汞"), reopened.query_bigram_bonus('水', '汞'), reopened.paired_correction_delta("ruix", "帷幕")), (0.0, 0.0, 0.0));
    }

    #[test]
    fn p2_guards_modality_cap_clear_boundary_tick_saturation_single_cjk_neg_and_multichar_ctx() {
        let db = TempDb::new("p2_guards");
        {
            let store = UserStore::open(db.path()).unwrap();
            neg_def(&store, &[(None, "rust".into(), "Rust".into())]);
            for _ in 0..25 { store.record_commit(&[cspan_mod(None, "rust", "Rust", None)], "Rust"); }
            assert!((store.query_span_delta(None, "rust", "Rust") - MAX_MODALITY_GLOBAL_DELTA).abs() < 1e-6);

            neg_def(&store, &[(None, "jx".into(), "你".into()), (Some('窗'), "rui".into(), "维".into())]);
            assert!(store.query_span_delta(None, "jx", "你") == 0.0 && store.query_span_delta(None, "rui", "维") == 0.0 && store.query_span_delta(Some('窗'), "rui", "维") < -1.5);

            let bad_ctx = UserSyncSnapshot { version: 2, exported_at_secs: now_unix_secs(), cleared_before_epoch: 0, habits: vec![shabit("bj", "北京", "烤鸭", 3, 1, 0, now_unix_secs(), Some(2.0))], ..UserSyncSnapshot::default() };
            assert_eq!(store.import_sync_snapshot(&bad_ctx).unwrap().habits_merged, 0);

            let snap_before = store.export_sync_snapshot();
            assert!(!snap_before.habits.is_empty());
            store.clear_habits(false, false).unwrap();
            assert!(store.export_sync_snapshot().cleared_before_epoch > snap_before.exported_at_secs);
            assert!(store.import_sync_snapshot(&snap_before).unwrap().habits_merged == 0 && store.summary().habit_count == 0);
            assert!(store.advance_commit_ticks(u64::MAX) == i64::MAX as u64 && store.advance_commit_ticks(12345) == i64::MAX as u64);
            store.flush();
        }
        assert_eq!(UserStore::open(db.path()).unwrap().commit_tick(), i64::MAX as u64);
    }

    #[test]
    fn import_sync_snapshot_and_writer_batch_rollback_on_sqlite_error() {
        let db = TempDb::new("sqlite_error_rollback");
        {
            let store = UserStore::open(db.path()).unwrap();
            store.record_commit(&[cspan(Some('水'), "uks", "汞", None)], "水汞");
            store.flush_checked().unwrap();
            rusqlite::Connection::open(db.path()).unwrap().execute_batch("CREATE TRIGGER abort_fail_me BEFORE INSERT ON code_habits WHEN NEW.raw_code = 'FAIL_ME' BEGIN SELECT RAISE(ABORT, 'simulated disk error'); END;").unwrap();

            let (rev_before, now) = (store.revision(), now_unix_secs());
            let failing = UserSyncSnapshot { version: 2, exported_at_secs: now, cleared_before_epoch: 0, habits: vec![shabit("good_row", "", "好词", 2, 1, 0, now, Some(2.0)), shabit("FAIL_ME", "", "坏词", 2, 1, 0, now, Some(2.0))], ..UserSyncSnapshot::default() };
            assert!(store.import_sync_snapshot(&failing).is_err() && store.revision() == rev_before);
            assert_eq!((store.query_span_delta(None, "good_row", "好词"), store.query_span_delta(None, "FAIL_ME", "坏词")), (0.0, 0.0));

            store.record_commit(&[cspan(Some('新'), "ok_batch", "词", None), cspan(Some('坏'), "FAIL_ME", "词", None)], "新词坏词");
            assert!(store.flush_checked().is_err());
        }
        let reopened = UserStore::open(db.path()).unwrap();
        assert!(reopened.query_span_delta(None, "good_row", "好词") == 0.0 && reopened.query_span_delta(Some('新'), "ok_batch", "词") == 0.0 && reopened.query_span_delta(Some('水'), "uks", "汞") > 1.2);
    }

    #[test]
    fn concurrent_async_writes_and_admin_ops_have_zero_cache_sqlite_split_brain() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        let db = TempDb::new("concurrent_write_order_no_split_brain");
        let assets = Arc::new(CompanionAssets::empty());
        let (live_tick, live_snap, live_sum, live_phrases) = {
            let store = Arc::new(UserStore::open(db.path()).unwrap());
            let barrier = Arc::new(Barrier::new(5));
            let base_ts = now_unix_secs();

            let t1 = {
                let (s, b) = (Arc::clone(&store), Arc::clone(&barrier));
                thread::spawn(move || {
                    b.wait();
                    let chars = ['水', '火', '风', '雷', '山', '林'];
                    for i in 0..160usize {
                        let (ch, surf) = (chars[i % chars.len()], format!("词{}", i % 8));
                        let ops = s.record_commit(&[cspan(Some(ch), &format!("c{}", i % 12), &surf, (i % 2 == 0).then_some("旧词"))], &format!("{ch}{surf}"));
                        if i % 5 == 0 { revert_def(&s, &ops); }
                        if i % 3 == 0 { s.advance_commit_ticks(1); }
                    }
                })
            };
            let t2 = {
                let (s, a, b) = (Arc::clone(&store), Arc::clone(&assets), Arc::clone(&barrier));
                thread::spawn(move || {
                    b.wait();
                    let entities = ["林黛玉", "贾宝玉", "薛宝钗", "王熙凤"];
                    for i in 0..140usize {
                        neg_def(&s, &[(Some('开'), format!("n{}", i % 10), format!("错词{}", i % 6))]);
                        s.record_paired_correction(&format!("p{}", i % 8), "拒绝词", "偏好词");
                        s.record_personal_entity(&format!("e{}", i % 4), entities[i % entities.len()], None);
                        s.record_reverse_lookup(entities[i % entities.len()], &a);
                        if i % 4 == 0 { s.advance_commit_ticks(2); }
                    }
                })
            };
            let t3 = {
                let (s, b) = (Arc::clone(&store), Arc::clone(&barrier));
                thread::spawn(move || {
                    b.wait();
                    for i in 0..35usize {
                        if i % 3 == 0 { s.clear_habits(false, i % 6 == 0).unwrap(); } else { let _ = s.forget_habit(&format!("c{}", i % 12)); let _ = s.forget_habit("林黛玉"); }
                        let e = s.upsert_phrase(phrase_req(None, &format!("pcode{}", i % 4), &format!("短语{i}"), "stress", 1, true)).unwrap();
                        if i % 4 == 0 { let _ = s.delete_phrase(e.id); }
                    }
                })
            };
            let t4 = {
                let (s, b) = (Arc::clone(&store), Arc::clone(&barrier));
                thread::spawn(move || {
                    b.wait();
                    for i in 0..35usize {
                        let ts = base_ts + 60 + (i as u64);
                        let snap = UserSyncSnapshot {
                            version: 2, exported_at_secs: ts, cleared_before_epoch: if i % 7 == 0 { base_ts } else { 0 },
                            habits: vec![shabit(&format!("s{}", i % 6), "看", &format!("同{}", i % 5), 2, 1, 0, ts, Some(1.75))],
                            bigrams: vec![sbigram("看", "山", 2, ts, Some(0.5))],
                            negative_feedback: vec![sneg(&format!("snf{}", i % 4), "旧项", "新项", 1, ts, Some(1.0))],
                            personal_entities: vec![sent(&format!("se{}", i % 3), "诸葛亮", 2.0, 1, ts)],
                            ..UserSyncSnapshot::default()
                        };
                        s.import_sync_snapshot(&snap).unwrap();
                    }
                })
            };
            let t5 = {
                let (s, b) = (Arc::clone(&store), Arc::clone(&barrier));
                thread::spawn(move || {
                    b.wait();
                    for i in 0..300usize {
                        let _ = s.query_span_delta(Some('水'), &format!("c{}", i % 12), "词0");
                        let _ = s.query_bigram_bonus('看', '山');
                        let _ = s.paired_correction_delta(&format!("p{}", i % 8), "偏好词");
                        let _ = ents_def(&s, &format!("e{}", i % 4));
                        let _ = s.summary();
                    }
                })
            };

            for t in [t1, t2, t3, t4, t5] { t.join().unwrap(); }
            store.flush_checked().unwrap();
            (store.commit_tick(), store.export_sync_snapshot(), store.summary(), store.list_custom_phrases())
        };

        let reopened = UserStore::open(db.path()).unwrap();
        let (re_sum, re_phrases) = (reopened.summary(), reopened.list_custom_phrases());
        assert_eq!(live_tick, reopened.commit_tick());
        assert_eq!((live_sum.habit_count, live_sum.bigram_count, live_sum.notebook_count, live_sum.custom_phrase_count, live_phrases.len()), (re_sum.habit_count, re_sum.bigram_count, re_sum.notebook_count, re_sum.custom_phrase_count, re_phrases.len()));
        for (a, b) in live_phrases.iter().zip(&re_phrases) {
            assert_eq!((a.id, &a.code, &a.content, &a.comment, a.sort_order, a.enabled), (b.id, &b.code, &b.content, &b.comment, b.sort_order, b.enabled));
        }
        assert_approx_snap_eq(&live_snap, &reopened.export_sync_snapshot());
    }

    #[test]
    fn draft_phrase_ttl_promotion_rollback_and_forget() {
        // 1. HotCache deterministic commit_tick TTL expiry & promotion lifecycle (zero wall-clock TTL dependency).
        let mut hc = HotCache::default();
        let t0 = 1_750_000_000u64;
        let reg_5g = encode_regime_tag(true, true, false, 0);
        let (u1, m1) = hc.apply_draft_or_promote("mztcqnsw", "奇蛋物语", None, reg_5g, 1, t0, DEFAULT_HABIT_HALF_LIFE_TICKS).unwrap();
        assert!(!m1.drafts.is_empty() && u1.0.len() == 1 && matches!(u1.0[0], UndoEntry::Draft { .. }));
        assert!(hc.has_active_draft("mztcqnsw", "奇蛋物语", 100));
        assert_eq!(hc.lookup_draft_phrases("mztcqnsw", 100).len(), 1);
        assert!(hc.lookup_draft_phrases("mztcqnsw", 100)[0].is_draft);
        assert!((hc.lookup_draft_phrases("mztcqnsw", 100)[0].weight - DRAFT_ENTITY_WEIGHT_NATS).abs() < 1e-9);
        assert!(hc.lookup_personal_entities("mztcqnsw", 1, DEFAULT_HABIT_HALF_LIFE_TICKS).is_empty());

        // After DRAFT_TTL_TICKS expires: draft is invisible and a fresh commit re-stages (does not promote).
        let tick_expired = 1 + DRAFT_TTL_TICKS + 1;
        assert!(!hc.has_active_draft("mztcqnsw", "奇蛋物语", tick_expired));
        assert!(hc.lookup_draft_phrases("mztcqnsw", tick_expired).is_empty());
        let (u_exp, m_exp) = hc.apply_draft_or_promote("mztcqnsw", "奇蛋物语", None, reg_5g, tick_expired, t0 + 100, DEFAULT_HABIT_HALF_LIFE_TICKS).unwrap();
        assert!(!m_exp.drafts.is_empty() && matches!(u_exp.0.first(), Some(UndoEntry::Draft { .. })) && hc.has_active_draft("mztcqnsw", "奇蛋物语", tick_expired));

        // 2nd commit within DRAFT_TTL_TICKS promotes to permanent personal_entities and deletes draft
        // (with displaced draft coupled inside UndoEntry::Entity).
        let (u2, m2) = hc.apply_draft_or_promote("mztcqnsw", "奇蛋物语", None, reg_5g, tick_expired + 30, t0 + 130, DEFAULT_HABIT_HALF_LIFE_TICKS).unwrap();
        assert!(!m2.entities.is_empty() && !m2.drafts.is_empty() && matches!(u2.0.first(), Some(UndoEntry::Entity { displaced_draft: Some(_), .. })));
        assert!(!hc.has_active_draft("mztcqnsw", "奇蛋物语", tick_expired + 30));
        assert_eq!(hc.lookup_personal_entities("mztcqnsw", tick_expired + 30, DEFAULT_HABIT_HALF_LIFE_TICKS).len(), 1);

        // 3rd commit when already permanent is a no-op (zero passive inflation).
        assert!(hc.apply_draft_or_promote("mztcqnsw", "奇蛋物语", None, reg_5g, tick_expired + 60, t0 + 160, DEFAULT_HABIT_HALF_LIFE_TICKS).is_none());

        // Reverting promotion deletes permanent entity AND restores draft slot in both cache & SQLite mutations.
        let rev_m = hc.apply_revert_commit(&u2);
        assert!(!rev_m.entities.is_empty() && !rev_m.drafts.is_empty());
        assert!(hc.lookup_personal_entities("mztcqnsw", tick_expired + 60, DEFAULT_HABIT_HALF_LIFE_TICKS).is_empty());
        assert!(hc.has_active_draft("mztcqnsw", "奇蛋物语", tick_expired + 60));

        // 2. End-to-end UserStore + SQLite persistence of drafts across cold reopen, vacation survival, rollback, and forget_habit.
        let db = TempDb::new("draft_promote");
        {
            let store = UserStore::open(db.path()).unwrap();
            let rev0 = store.revision();
            let ops1 = store.record_draft_or_promote_with_regime_and_half_life_ticks("mztcqnsw", "奇蛋物语", Some(3.5), reg_5g, DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert!(!ops1.is_empty() && store.revision() > rev0);
            assert!(store.has_active_draft_phrase("mztcqnsw", "奇蛋物语"));
            assert_eq!(store.summary().personal_entity_count, 0);
            // Drafts are strictly local and NEVER exported in `.tigersync`.
            assert!(store.export_sync_snapshot().personal_entities.is_empty());
            store.flush_checked().unwrap();
        }
        // Cold reopen preserves draft 100%, even after 30 days of wall-clock advance with 0 ticks.
        {
            let _clock_guard = ClockResetGuard::lock();
            set_now_unix_secs(now_unix_secs() + 30 * 86_400);
            let reopened = UserStore::open(db.path()).unwrap();
            assert!(reopened.has_active_draft_phrase("mztcqnsw", "奇蛋物语"));
            let entries = reopened.lookup_personal_and_draft_entities_with_half_life_ticks("mztcqnsw", DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert_eq!(entries.len(), 1);
            assert!(entries[0].is_draft && entries[0].surface == "奇蛋物语");

            // Forget by single CJK char purges matching draft in cache & SQLite.
            assert!(reopened.forget_habit("蛋").unwrap() >= 1);
            assert!(!reopened.has_active_draft_phrase("mztcqnsw", "奇蛋物语"));

            // Two commits promote to SQLite personal_entities.
            reopened.record_draft_or_promote_with_regime_and_half_life_ticks("mztcqnsw", "奇蛋物语", None, reg_5g, DEFAULT_HABIT_HALF_LIFE_TICKS);
            reopened.record_draft_or_promote_with_regime_and_half_life_ticks("mztcqnsw", "奇蛋物语", None, reg_5g, DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert_eq!(reopened.summary().personal_entity_count, 1);
            reopened.flush_checked().unwrap();
        }
        let reopened = UserStore::open(db.path()).unwrap();
        assert_eq!(reopened.summary().personal_entity_count, 1);
        assert_eq!(reopened.lookup_personal_entities_with_half_life_ticks("mztcqnsw", DEFAULT_HABIT_HALF_LIFE_TICKS)[0].0, "奇蛋物语");

        // 3. Same-regime jump preservation vs cross-regime jump cap (<= CROSS_REGIME_JUMP_CAP_NATS), sync cleanup, and 256-cap eviction by (hits, last_tick).
        let mut hc2 = HotCache::default();
        let reg_3g = encode_regime_tag(false, false, false, 0);
        hc2.apply_draft_or_promote("aabb", "甲乙", Some(4.0), reg_5g, 1, t0, DEFAULT_HABIT_HALF_LIFE_TICKS).unwrap();
        hc2.apply_draft_or_promote("aabb", "甲乙", None, reg_5g, 2, t0 + 10, DEFAULT_HABIT_HALF_LIFE_TICKS).unwrap();
        let promoted_w = hc2.lookup_personal_entities("aabb", 2, DEFAULT_HABIT_HALF_LIFE_TICKS)[0].1;
        assert!(promoted_w >= STANDARD_ENTITY_DELTA_NATS + 3.9, "expected preserved same-regime margin jump, got {promoted_w}");

        // Cross-regime promotion caps promoted entity weight to CROSS_REGIME_JUMP_CAP_NATS (2.20).
        hc2.apply_draft_or_promote("eeff", "戊己", Some(5.0), reg_3g, 1, t0, DEFAULT_HABIT_HALF_LIFE_TICKS).unwrap();
        hc2.apply_draft_or_promote("eeff", "戊己", None, reg_5g, 2, t0 + 10, DEFAULT_HABIT_HALF_LIFE_TICKS).unwrap();
        let cross_w = hc2.lookup_personal_entities("eeff", 2, DEFAULT_HABIT_HALF_LIFE_TICKS)[0].1;
        assert!((cross_w - CROSS_REGIME_JUMP_CAP_NATS).abs() < 1e-6, "expected cross-regime capped weight {}, got {cross_w}", CROSS_REGIME_JUMP_CAP_NATS);

        // Sync import cleans up shadowed drafts.
        hc2.apply_draft_or_promote("ccdd", "丙丁", None, reg_5g, 3, t0 + 20, DEFAULT_HABIT_HALF_LIFE_TICKS).unwrap();
        assert!(hc2.has_active_draft("ccdd", "丙丁", 3));
        let snap = UserSyncSnapshot {
            version: 2, exported_at_secs: t0 + 30, cleared_before_epoch: 0,
            personal_entities: vec![sent("ccdd", "丙丁", 2.5, 1, t0 + 30)],
            ..UserSyncSnapshot::default()
        };
        let plan = hc2.plan_import_sync_snapshot(&snap, 4, DEFAULT_HABIT_HALF_LIFE_TICKS);
        assert!(!plan.mutations.drafts.is_empty(), "sync import plan should delete shadowed draft in SQLite");
        hc2.apply_import_sync_plan(plan);
        assert!(!hc2.has_active_draft("ccdd", "丙丁", 4), "sync import must clear shadowed draft");

        // 256-entry per-scheme eviction evicts oldest last_tick entry and undo removes the 257th draft.
        let mut hc_lru = HotCache::default();
        let mut last_undo = CommitUndoOps::default();
        for i in 0..=MAX_DRAFT_PHRASES_PER_SCHEME {
            let code = format!("c{i:04}");
            let (u, _) = hc_lru.apply_draft_or_promote(&code, "奇蛋", None, reg_5g, 1 + (i as u64), t0 + (i as u64), DEFAULT_HABIT_HALF_LIFE_TICKS).unwrap();
            last_undo = u;
        }
        assert!(!hc_lru.has_active_draft("c0000", "奇蛋", 1 + MAX_DRAFT_PHRASES_PER_SCHEME as u64), "oldest draft should be evicted");
        assert!(hc_lru.has_active_draft(&format!("c{:04}", MAX_DRAFT_PHRASES_PER_SCHEME), "奇蛋", 1 + MAX_DRAFT_PHRASES_PER_SCHEME as u64));
        hc_lru.apply_revert_commit(&last_undo);
        assert!(!hc_lru.has_active_draft(&format!("c{:04}", MAX_DRAFT_PHRASES_PER_SCHEME), "奇蛋", 1 + MAX_DRAFT_PHRASES_PER_SCHEME as u64));
    }

    #[test]
    fn p0_pure_negative_penalty_tail_index_fanout_cas_undo_and_sync_tombstones() {
        // 1. Pure-negative paired_rejection_penalty_only ignores preferred side & maintains reject_tail_max_len.
        let store = UserStore::open_in_memory().unwrap();
        assert!(!store.has_multichar_rejects());
        let nf_op = store.record_paired_correction("mohu_zrm:qygfda", "请跟打", "晴跟打");
        assert!(!nf_op.is_empty());
        assert!(store.has_multichar_rejects());
        let tails = store.snapshot_multichar_reject_tails();
        assert_eq!(tails.get(&'打').copied(), Some(3));
        assert!(store.paired_rejection_penalty_only("mohu_zrm:qygfda", "请跟打") < -0.9);
        assert_eq!(store.paired_rejection_penalty_only("mohu_zrm:qygfda", "晴跟打"), 0.0, "pure-negative must never add positive boost");
        assert!(store.paired_correction_delta("mohu_zrm:qygfda", "晴跟打") > 0.7);
        revert_def(&store, &nf_op);
        assert!(!store.has_multichar_rejects() && store.snapshot_multichar_reject_tails().is_empty());

        // 2. Per-code draft fanout cap (10) & per-context habit fanout cap (10).
        let db = TempDb::new("fanout_cas_tombstone");
        {
            let store = UserStore::open(db.path()).unwrap();
            let draft_surfs = ["甲乙", "丙丁", "戊己", "庚辛", "壬癸", "子丑", "寅卯", "辰巳", "午未", "申酉", "戌亥"];
            let mut last_draft_undo = CommitUndoOps::default();
            for (i, s) in draft_surfs.iter().enumerate() {
                store.advance_commit_tick();
                last_draft_undo = store.record_draft_or_promote_with_half_life_ticks("aabb", s, None, DEFAULT_HABIT_HALF_LIFE_TICKS);
                if i == 0 {
                    assert!(store.has_active_draft_phrase("aabb", "甲乙"));
                }
            }
            assert_eq!(store.lookup_draft_phrases("aabb").len(), MAX_DRAFT_FANOUT_PER_CODE);
            assert!(!store.has_active_draft_phrase("aabb", "甲乙"), "oldest draft evicted at fanout 11");
            revert_def(&store, &last_draft_undo);
            assert!(!store.has_active_draft_phrase("aabb", "戌亥"));

            let habit_surfs = ["词零", "词一", "词二", "词三", "词四", "词五", "词六", "词七", "词八", "词九", "词十"];
            let mut last_habit_undo = CommitUndoOps::default();
            for (i, s) in habit_surfs.iter().enumerate() {
                store.advance_commit_tick();
                let jump = 1.0 + (i as f64) * 0.1;
                last_habit_undo = store.record_commit(&[cspan_jump(Some('看'), "ci", s, None, jump)], &format!("看{s}"));
            }
            assert_eq!(store.query_span_delta(Some('看'), "ci", "词零"), 0.0, "weakest habit evicted at fanout 11");
            assert!(store.query_span_delta(Some('看'), "ci", "词十") > 0.0);
            revert_def(&store, &last_habit_undo);
            assert_eq!(store.query_span_delta(Some('看'), "ci", "词十"), 0.0);

            // 3. HotCache CAS undo lock protects concurrent sync overwrite from stale Backspace rollback.
            let ops_local = store.record_commit(&[cspan(Some('水'), "uks", "汞", None)], "水汞");
            let w_local = store.query_span_delta(Some('水'), "uks", "汞");
            let sync_ts = now_unix_secs() + 100;
            let mut sync_h = shabit("uks", "水", "汞", 5, 3, 0, sync_ts, Some(4.2));
            let local_gen = match &ops_local.0[0] {
                UndoEntry::Habit { expected_gen, .. } => *expected_gen,
                _ => unreachable!(),
            };
            sync_h.write_gen = local_gen + 1;
            let sync_overwrite = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: sync_ts,
                habits: vec![sync_h],
                ..UserSyncSnapshot::default()
            };
            store.import_sync_snapshot(&sync_overwrite).unwrap();
            let w_synced = store.query_span_delta(Some('水'), "uks", "汞");
            assert!(w_synced > w_local + 1.0);
            // Stale local undo must NOT clobber the synced row!
            revert_def(&store, &ops_local);
            assert!((store.query_span_delta(Some('水'), "uks", "汞") - w_synced).abs() < 1e-9, "CAS lock must reject stale undo");

            // 4. `.tigersync` single-item forget tombstone & per-scheme clear floor prevent resurrection across devices.
            let dev_a = UserStore::open_in_memory().unwrap();
            let dev_b = UserStore::open_in_memory().unwrap();
            dev_a.record_personal_entity("badm", "甲丙", Some(2.0));
            dev_a.record_personal_entity("mohu_zrm:badm", "八点", Some(2.0));
            let snap_before_delete = dev_a.export_sync_snapshot();
            dev_b.import_sync_snapshot(&snap_before_delete).unwrap();
            assert!(!ents_def(&dev_b, "badm").is_empty() && !ents_def(&dev_b, "mohu_zrm:badm").is_empty());

            // Device A forgets MohuZrm `badm` -> syncs to B -> B purges MohuZrm `badm`, keeps Tiger `badm`.
            dev_a.forget_habit_for_scheme("badm", Some(InputScheme::MohuZrm)).unwrap();
            let snap_after_forget = dev_a.export_sync_snapshot();
            assert!(!snap_after_forget.forget_tombstones.is_empty());
            // Re-importing old snapshot into A must NOT resurrect MohuZrm `badm`.
            dev_a.import_sync_snapshot(&snap_before_delete).unwrap();
            assert!(ents_def(&dev_a, "mohu_zrm:badm").is_empty());
            assert!(!ents_def(&dev_a, "badm").is_empty());
            // Importing A's tombstone snapshot into B deletes MohuZrm `badm` on B too!
            dev_b.import_sync_snapshot(&snap_after_forget).unwrap();
            assert!(ents_def(&dev_b, "mohu_zrm:badm").is_empty());
            assert!(!ents_def(&dev_b, "badm").is_empty());

            // Device A clears Tiger scheme -> syncs to B -> B purges Tiger `badm` while keeping any fresh MohuZrm rows.
            dev_a.record_personal_entity("mohu_zrm:qygfda", "晴跟打", Some(2.0));
            dev_a.clear_habits_for_scheme(InputScheme::Tiger, false).unwrap();
            let snap_after_scheme_clear = dev_a.export_sync_snapshot();
            assert!(snap_after_scheme_clear.scheme_floors.iter().any(|sf| sf.scheme == InputScheme::Tiger));
            dev_a.import_sync_snapshot(&snap_before_delete).unwrap();
            assert!(ents_def(&dev_a, "badm").is_empty());
            dev_b.import_sync_snapshot(&snap_after_scheme_clear).unwrap();
            assert!(ents_def(&dev_b, "badm").is_empty());
            assert!(!ents_def(&dev_b, "mohu_zrm:qygfda").is_empty());

            // Fresh local re-learn after forget writes a newer causal generation above the retained tombstone and propagates cleanly.
            dev_a.record_personal_entity("mohu_zrm:badm", "八点", Some(2.0));
            assert!(!ents_def(&dev_a, "mohu_zrm:badm").is_empty());
            let snap_relearned = dev_a.export_sync_snapshot();
            dev_b.import_sync_snapshot(&snap_relearned).unwrap();
            assert!(!ents_def(&dev_b, "mohu_zrm:badm").is_empty());

            store.flush_checked().unwrap();
        }
        let reopened = UserStore::open(db.path()).unwrap();
        assert!(!reopened.has_active_draft_phrase("aabb", "甲乙"));
        assert!(!reopened.has_active_draft_phrase("aabb", "戌亥"));
        assert!(reopened.has_active_draft_phrase("aabb", "丙丁"));
    }

    #[test]
    fn forget_habit_matches_mohu_zrm_prefix_and_scheme_filter_across_sqlite_reopen() {
        let db = TempDb::new("forget_mohu_scheme");
        {
            let store = UserStore::open(db.path()).unwrap();
            let spans = |rc: &str, surf: &str| {
                vec![CommitSpanRecord {
                    prev_char: None,
                    raw_code: rc.into(),
                    surface: surf.into(),
                    beaten_top1_surface: Some("其他".into()),
                    is_active_override: true,
                    is_modality_or_case_override: false,
                    is_standalone_single_cjk: false,
                    margin_jump_nats: None,
                }]
            };
            let _ = store.record_commit(&spans("badm", "甲丙"), "甲丙");
            let _ = store.record_commit(&spans("mohu_zrm:badm", "八点"), "八点");
            let _ = store.record_paired_correction("badm", "甲丙", "乙丁");
            let _ = store.record_paired_correction("mohu_zrm:badm", "八点", "拔电");
            let _ = store.record_personal_entity("badm", "甲丙", None);
            let _ = store.record_personal_entity("mohu_zrm:badm", "八点", None);
            store.flush_checked().unwrap();

            // Scheme-scoped forget removes only MohuZrm `badm`, keeping Tiger `badm` intact.
            let del_mohu = store.forget_habit_for_scheme("badm", Some(InputScheme::MohuZrm)).unwrap();
            assert!(del_mohu >= 3, "expected MohuZrm habit + neg_feedback + entity deleted, got {del_mohu}");
            assert_eq!(store.query_span_delta(None, "mohu_zrm:badm", "八点"), 0.0);
            assert!(store.query_span_delta(None, "badm", "甲丙") > 0.0);
            assert!(!store.lookup_personal_entities_with_half_life_ticks("badm", DEFAULT_HABIT_HALF_LIFE_TICKS).is_empty());
            assert!(store.lookup_personal_entities_with_half_life_ticks("mohu_zrm:badm", DEFAULT_HABIT_HALF_LIFE_TICKS).is_empty());

            // Re-add MohuZrm `badm`, then unprefixed `forget_habit("badm")` deletes BOTH schemes.
            let _ = store.record_commit(&spans("mohu_zrm:badm", "八点"), "八点");
            let _ = store.record_personal_entity("mohu_zrm:badm", "八点", None);
            store.flush_checked().unwrap();
            let del_both = store.forget_habit("badm").unwrap();
            assert!(del_both >= 4, "expected both schemes forgotten, got {del_both}");
            store.flush_checked().unwrap();
        }
        let reopened = UserStore::open(db.path()).unwrap();
        assert_eq!(reopened.query_span_delta(None, "badm", "甲丙"), 0.0);
        assert_eq!(reopened.query_span_delta(None, "mohu_zrm:badm", "八点"), 0.0);
        assert!(reopened.lookup_personal_entities_with_half_life_ticks("badm", DEFAULT_HABIT_HALF_LIFE_TICKS).is_empty());
        assert!(reopened.lookup_personal_entities_with_half_life_ticks("mohu_zrm:badm", DEFAULT_HABIT_HALF_LIFE_TICKS).is_empty());
    }

    #[test]
    fn scheme_bigrams_atomic_batch_stage_only_and_dependent_rejections() {
        let db = TempDb::new("batch_scheme_stage");
        {
            let store = UserStore::open(db.path()).unwrap();
            assert_eq!(store.scoring_revision(), (1, 0));
            store.advance_commit_tick();
            assert_eq!(store.scoring_revision().1, 0, "empty store scoring_revision ignores tick");

            let batch = LearningCommitBatch {
                advance_tick: true,
                actions: vec![
                    LearningBatchAction::SpanOverride(cspan(Some('看'), "mohu_zrm:qygf", "晴跟", Some("请跟"))),
                    LearningBatchAction::DraftOrPromote {
                        raw_code: "mztcqnsw".into(),
                        surface: "奇蛋物语".into(),
                        jump_nats: Some(2.4),
                        regime_tag: encode_regime_tag(true, true, false, 0),
                        mode: DraftWriteMode::StageOnly,
                        dependent_rejections: vec![("丹霞物语".into(), "奇蛋物语".into())],
                    },
                ],
            };
            let (tick1, per_undos) = store.apply_learning_commit_batch_detailed(&batch, DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert_eq!(per_undos.len(), 2);
            assert_eq!(store.scoring_revision().1, tick1);
            assert!(store.query_bigram_bonus_for_scheme_with_half_life_ticks(InputScheme::MohuZrm, '晴', '跟', DEFAULT_HABIT_HALF_LIFE_TICKS) > 0.0);
            assert_eq!(store.query_bigram_bonus_for_scheme_with_half_life_ticks(InputScheme::Tiger, '晴', '跟', DEFAULT_HABIT_HALF_LIFE_TICKS), 0.0);
            assert!(store.has_active_draft_phrase("mztcqnsw", "奇蛋物语"));
            assert_eq!(store.paired_rejection_penalty_only("mztcqnsw", "丹霞物语"), 0.0, "StageOnly must never emit dependent rejections");

            // StageOnly refuses to promote an active draft.
            let (_, u_stage2) = store.apply_learning_commit_batch(&LearningCommitBatch {
                advance_tick: false,
                actions: vec![LearningBatchAction::DraftOrPromote {
                    raw_code: "mztcqnsw".into(),
                    surface: "奇蛋物语".into(),
                    jump_nats: Some(2.4),
                    regime_tag: encode_regime_tag(true, true, false, 0),
                    mode: DraftWriteMode::StageOnly,
                    dependent_rejections: vec![("丹霞物语".into(), "奇蛋物语".into())],
                }],
            }, DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert!(u_stage2.is_empty() && ents_def(&store, "mztcqnsw").is_empty());

            // PromoteActiveOnly promotes and atomically emits dependent_rejections.
            let (_, u_prom) = store.apply_learning_commit_batch(&LearningCommitBatch {
                advance_tick: true,
                actions: vec![LearningBatchAction::DraftOrPromote {
                    raw_code: "mztcqnsw".into(),
                    surface: "奇蛋物语".into(),
                    jump_nats: Some(2.4),
                    regime_tag: encode_regime_tag(true, true, false, 0),
                    mode: DraftWriteMode::PromoteActiveOnly,
                    dependent_rejections: vec![("丹霞物语".into(), "奇蛋物语".into())],
                }],
            }, DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert!(!u_prom.is_empty() && ents_def(&store, "mztcqnsw").len() == 1);
            assert!(store.paired_rejection_penalty_only("mztcqnsw", "丹霞物语") < -0.5);

            // Reverting promotion restores draft AND removes dependent rejection.
            revert_def(&store, &u_prom);
            assert!(ents_def(&store, "mztcqnsw").is_empty() && store.has_active_draft_phrase("mztcqnsw", "奇蛋物语"));
            assert_eq!(store.paired_rejection_penalty_only("mztcqnsw", "丹霞物语"), 0.0);

            // Clearing MohuZrm removes Mohu bigram + habits, leaves Tiger draft untouched.
            let cleared = store.clear_habits_for_scheme(InputScheme::MohuZrm, false).unwrap();
            assert!(cleared >= 3);
            assert_eq!(store.query_bigram_bonus_for_scheme_with_half_life_ticks(InputScheme::MohuZrm, '晴', '跟', DEFAULT_HABIT_HALF_LIFE_TICKS), 0.0);
            assert!(store.has_active_draft_phrase("mztcqnsw", "奇蛋物语"));
            store.flush_checked().unwrap();
        }
        let reopened = UserStore::open(db.path()).unwrap();
        assert!(reopened.has_active_draft_phrase("mztcqnsw", "奇蛋物语"));
        assert_eq!(reopened.query_bigram_bonus_for_scheme_with_half_life_ticks(InputScheme::MohuZrm, '晴', '跟', DEFAULT_HABIT_HALF_LIFE_TICKS), 0.0);
    }

    #[test]
    fn sync_validation_per_scheme_draft_cap_and_same_second_clear_guard() {
        let _clock_guard = ClockResetGuard::lock();
        set_now_unix_secs(1_760_100_000);
        let store = UserStore::open_in_memory().unwrap();

        // Same-second Clear -> Write -> Clear -> Import intervening snapshot MUST NOT resurrect.
        store.clear_habits(false, false).unwrap();
        store.record_personal_entity("aabb", "甲乙", Some(2.0));
        let snap_mid = store.export_sync_snapshot();
        store.clear_habits(false, false).unwrap();
        store.import_sync_snapshot(&snap_mid).unwrap();
        assert!(ents_def(&store, "aabb").is_empty());

        // Validation rejects unsupported version, non-finite weights, invalid overrides, and v2 non-Tiger bigrams.
        assert!(store.import_sync_snapshot(&UserSyncSnapshot { version: 99, ..Default::default() }).is_err());
        assert!(store.import_sync_snapshot(&UserSyncSnapshot {
            version: SYNC_SNAPSHOT_VERSION,
            personal_entities: vec![sent("aabb", "甲乙", f64::NAN, 1, 100)],
            ..Default::default()
        }).is_err());
        assert!(store.import_sync_snapshot(&UserSyncSnapshot {
            version: 2,
            bigrams: vec![UserSyncBigram { scheme: InputScheme::MohuZrm, ..sbigram("水", "汞", 1, 100, Some(0.5)) }],
            ..Default::default()
        }).is_err());
        assert!(store.import_sync_snapshot(&UserSyncSnapshot {
            version: SYNC_SNAPSHOT_VERSION,
            candidate_overrides: vec![UserSyncCandidateOverride {
                scheme_code: MOHU_ZRM_GLOBAL_HIDE_KEY.into(),
                surface: "单".into(),
                op_kind: CANDIDATE_OVERRIDE_OP_HIDE,
                pin_slot: 0,
                updated_at: 100,
                write_gen: 1,
            }],
            ..Default::default()
        }).is_err());

        // Per-scheme draft capacity isolation (256 Tiger + 257 Mohu -> all 256 Tiger drafts survive).
        for i in 0..MAX_DRAFT_PHRASES_PER_SCHEME {
            store.record_draft_or_promote_with_half_life_ticks(&format!("t{i:04}"), "奇蛋", None, DEFAULT_HABIT_HALF_LIFE_TICKS);
        }
        for i in 0..=MAX_DRAFT_PHRASES_PER_SCHEME {
            store.record_draft_or_promote_with_half_life_ticks(&format!("{MOHU_ZRM_CODE_PREFIX}m{i:04}"), "奇蛋", None, DEFAULT_HABIT_HALF_LIFE_TICKS);
        }
        assert!(store.has_active_draft_phrase("t0000", "奇蛋"));
        assert!(!store.has_active_draft_phrase(&format!("{MOHU_ZRM_CODE_PREFIX}m0000"), "奇蛋"));
    }

    #[test]
    fn pin_hide_overrides_persistence_pin_exemption_traditional_canonical_and_sync_v5() {
        let db = TempDb::new("pin_hide_v5");
        {
            let store = UserStore::open(db.path()).unwrap();
            // Pin & global Mohu Hide with Traditional input canonicalization.
            store.record_personal_entity("mohu_zrm:dama", "代码", Some(3.0));
            store.record_personal_entity("mohu_zrm:dema", "代码", Some(3.0));
            let pin = store.pin_candidate_at(InputScheme::MohuZrm, "dama", "代碼", 1).unwrap();
            assert_eq!((pin.surface.as_str(), pin.pin_slot), ("代码", 1));
            assert!(store.is_candidate_pinned(InputScheme::MohuZrm, "dama", "代码"));
            assert!(store.is_candidate_pinned(InputScheme::MohuZrm, "dama", "代碼"));

            // Global Mohu Hide purges unpinned `dema` while preserving Pin-exempt `dama`!
            let hide = store.hide_candidate(InputScheme::MohuZrm, None, "代碼").unwrap();
            assert_eq!((hide.code.as_str(), hide.surface.as_str()), ("*", "代码"));
            assert!(store.is_candidate_hidden(InputScheme::MohuZrm, "dema", "代码"));
            assert!(!store.is_candidate_hidden(InputScheme::MohuZrm, "dama", "代码"));
            assert!(ents_def(&store, "mohu_zrm:dema").is_empty());
            assert_eq!(ents_def(&store, "mohu_zrm:dama").len(), 1);
            // Hidden learning writes are blocked.
            assert!(store.record_personal_entity("mohu_zrm:dema", "代码", Some(3.0)).is_empty());
            // Wildcard Hide rejects single-char surfaces and Tiger scheme.
            assert!(store.hide_candidate(InputScheme::MohuZrm, None, "码").is_err());
            assert!(store.hide_candidate(InputScheme::Tiger, None, "代码").is_err());

            // Unpinning `dama` exposes the active global Mohu Hide and purges `dama`'s entity!
            assert!(store.unpin_candidate(InputScheme::MohuZrm, "dama", "代码").unwrap());
            assert!(!store.unpin_candidate(InputScheme::MohuZrm, "dama", "代码").unwrap());
            assert!(store.is_candidate_hidden(InputScheme::MohuZrm, "dama", "代码"));
            assert!(ents_def(&store, "mohu_zrm:dama").is_empty());

            // Sync v5 propagates Pin/Hide/tombstone to peer and purges peer's hidden rows.
            let peer = UserStore::open_in_memory().unwrap();
            peer.record_personal_entity("mohu_zrm:dema", "代码", Some(3.0));
            let snap = store.export_sync_snapshot();
            assert_eq!(snap.version, SYNC_SNAPSHOT_VERSION);
            let rep = peer.import_sync_snapshot(&snap).unwrap();
            assert!(rep.candidate_overrides_merged >= 2);
            assert!(peer.is_candidate_hidden(InputScheme::MohuZrm, "dema", "代码"));
            assert!(ents_def(&peer, "mohu_zrm:dema").is_empty());

            // Unhide removes global Hide and records tombstone.
            assert!(store.unhide_candidate(InputScheme::MohuZrm, None, "代码").unwrap());
            assert!(!store.is_candidate_hidden(InputScheme::MohuZrm, "dema", "代码"));
            store.flush_checked().unwrap();
        }
        let reopened = UserStore::open(db.path()).unwrap();
        assert!(!reopened.is_candidate_hidden(InputScheme::MohuZrm, "dema", "代码"));
        assert!(ents_def(&reopened, "mohu_zrm:dama").is_empty());
        assert!(ents_def(&reopened, "mohu_zrm:dema").is_empty());
    }

    #[test]
    fn prefix_entity_lookup_and_readonly_listings_stay_consistent_across_mutations() {
        let db = TempDb::new("prefix_entity_and_lists");
        {
            let store = UserStore::open(db.path()).unwrap();
            assert!(!store.has_any_personal_entities());
            assert!(store.lookup_personal_entities_by_first2_prefix_with_half_life_ticks("lj", DEFAULT_HABIT_HALF_LIFE_TICKS).is_empty());
            assert!(store.list_personal_entities_with_half_life_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS).is_empty());
            assert!(store.list_active_draft_phrases().is_empty());

            // Insert Tiger & MohuZrm confirmed personal entities.
            let undo_t = store.record_personal_entity("ljhhhxhh", "茶夹心卷", Some(3.0));
            store.record_personal_entity("ljabcd", "茶室馆", Some(1.0));
            store.record_personal_entity("mohu_zrm:iajx", "茶夹", Some(2.5));
            assert!(store.has_any_personal_entities());

            // Prefix lookup returns matching scheme-scoped entities sorted by decayed weight desc.
            let tiger_hits = store.lookup_personal_entities_by_first2_prefix_with_half_life_ticks("lj", DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert_eq!(tiger_hits.len(), 2);
            assert_eq!((tiger_hits[0].0.as_str(), tiger_hits[0].1.as_str(), tiger_hits[0].3), ("ljhhhxhh", "茶夹心卷", 1));
            assert_eq!((tiger_hits[1].0.as_str(), tiger_hits[1].1.as_str(), tiger_hits[1].3), ("ljabcd", "茶室馆", 1));
            assert!(tiger_hits[0].2 > tiger_hits[1].2);

            let mohu_hits = store.lookup_personal_entities_by_first2_prefix_with_half_life_ticks("mohu_zrm:ia", DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert_eq!(mohu_hits.len(), 1);
            assert_eq!((mohu_hits[0].0.as_str(), mohu_hits[0].1.as_str()), ("mohu_zrm:iajx", "茶夹"));
            assert!(store.lookup_personal_entities_by_first2_prefix_with_half_life_ticks("ia", DEFAULT_HABIT_HALF_LIFE_TICKS).is_empty());

            // list_personal_entities_with_half_life_ticks sorted by weight desc.
            let listed_ents = store.list_personal_entities_with_half_life_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert_eq!(listed_ents.len(), 3);
            assert_eq!(listed_ents[0].1, "茶夹心卷");
            assert_eq!(listed_ents[1].1, "茶夹");
            assert_eq!(listed_ents[2].1, "茶室馆");

            // Revert removes entry from both personal_entities and entity_codes_by_prefix.
            store.revert_commit_with_half_life_ticks(&undo_t, DEFAULT_HABIT_HALF_LIFE_TICKS);
            let after_revert = store.lookup_personal_entities_by_first2_prefix_with_half_life_ticks("lj", DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert_eq!(after_revert.len(), 1);
            assert_eq!(after_revert[0].1, "茶室馆");

            // Re-insert and verify forget removes prefix entry too.
            store.record_personal_entity("ljhhhxhh", "茶夹心卷", Some(3.0));
            store.forget_habit_for_scheme("茶室馆", Some(InputScheme::Tiger)).unwrap();
            let after_forget = store.lookup_personal_entities_by_first2_prefix_with_half_life_ticks("lj", DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert_eq!(after_forget.len(), 1);
            assert_eq!(after_forget[0].1, "茶夹心卷");

            // Sync import indexes entity prefixes cleanly.
            let peer = UserStore::open_in_memory().unwrap();
            let snap = store.export_sync_snapshot();
            peer.import_sync_snapshot(&snap).unwrap();
            let peer_hits = peer.lookup_personal_entities_by_first2_prefix_with_half_life_ticks("lj", DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert_eq!(peer_hits.len(), 1);
            assert_eq!(peer_hits[0].1, "茶夹心卷");

            // Active draft phrases list ordering by (hits, last_tick) desc + TTL filtering.
            store.record_draft_or_promote_with_half_life_ticks("mztcqnsw", "奇蛋物语", Some(2.0), DEFAULT_HABIT_HALF_LIFE_TICKS);
            store.advance_commit_ticks(5);
            store.record_draft_or_promote_with_half_life_ticks("mohu_zrm:qidjwuyu", "奇蛋物语", Some(1.5), DEFAULT_HABIT_HALF_LIFE_TICKS);
            let drafts = store.list_active_draft_phrases();
            assert_eq!(drafts.len(), 2);
            assert_eq!((drafts[0].0.as_str(), drafts[0].2), ("mohu_zrm:qidjwuyu", 1));
            assert_eq!((drafts[1].0.as_str(), drafts[1].2), ("mztcqnsw", 1));

            store.flush_checked().unwrap();
        }
        // Reopen from SQLite rebuilds prefix index and preserves listings.
        let reopened = UserStore::open(db.path()).unwrap();
        assert!(reopened.has_any_personal_entities());
        let hits = reopened.lookup_personal_entities_by_first2_prefix_with_half_life_ticks("lj", DEFAULT_HABIT_HALF_LIFE_TICKS);
        assert_eq!(hits.len(), 1);
        assert_eq!((hits[0].0.as_str(), hits[0].1.as_str()), ("ljhhhxhh", "茶夹心卷"));

        // Advancing ticks past TTL expires drafts; extreme decay filters expired personal entities.
        reopened.advance_commit_ticks(DRAFT_TTL_TICKS + 10);
        assert!(reopened.list_active_draft_phrases().is_empty());
        assert!(reopened.lookup_personal_entities_by_first2_prefix_with_half_life_ticks("lj", 1).is_empty());
        assert!(reopened.list_personal_entities_with_half_life_ticks(1).is_empty());

        // Clear removes everything and resets atomic flag.
        reopened.clear_habits(false, false).unwrap();
        assert!(!reopened.has_any_personal_entities());
        assert!(reopened.lookup_personal_entities_by_first2_prefix_with_half_life_ticks("lj", DEFAULT_HABIT_HALF_LIFE_TICKS).is_empty());
    }
}
