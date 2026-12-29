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
use std::hash::Hash;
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

/// Unified representable HLC domain shared across import, local allocation, persistence, and
/// export (M2): both components fit losslessly in SQLite signed 64-bit `INTEGER` (`<= i64::MAX`),
/// and the terminal ceiling `(MAX_PERSISTENT_U64, MAX_PERSISTENT_U64)` is strictly excluded so
/// every accepted or produced HLC state is mutually exportable and re-importable by peers.
#[inline]
pub(crate) const fn is_valid_hlc_pair(ts: u64, gen: u64) -> bool {
    ts <= MAX_PERSISTENT_U64
        && gen <= MAX_PERSISTENT_U64
        && !(ts == MAX_PERSISTENT_U64 && gen == MAX_PERSISTENT_U64)
}

/// Checked Hybrid Logical Clock successor shared between `HotCache::preview_next_hlc` and
/// SQLite `IMMEDIATE` transactions (M2, R7-#4): guarantees strict `(ts, gen)` monotonicity,
/// carries saturated generations `(t, M)` (`t < M`) into `(t + 1, 1)`, and returns `None` when
/// no valid representable successor exists (e.g. `(M, M - 1)` where `(M, M)` is forbidden).
#[inline]
pub(crate) fn checked_next_hlc(cur_ts: u64, cur_gen: u64, wall_ts: u64) -> Option<(u64, u64)> {
    let cur_t = cur_ts.min(MAX_PERSISTENT_U64);
    let cur_g = cur_gen.min(MAX_PERSISTENT_U64);
    let wall = wall_ts.min(MAX_PERSISTENT_U64);
    let next = if wall > cur_t {
        let next_gen = if cur_g >= MAX_PERSISTENT_U64
            || (wall == MAX_PERSISTENT_U64 && cur_g + 1 >= MAX_PERSISTENT_U64)
        {
            1
        } else {
            cur_g + 1
        };
        (wall, next_gen)
    } else if cur_g < MAX_PERSISTENT_U64 {
        (cur_t, cur_g + 1)
    } else if cur_t < MAX_PERSISTENT_U64 {
        (cur_t + 1, 1)
    } else {
        return None;
    };
    is_valid_hlc_pair(next.0, next.1).then_some(next)
}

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
    pub orig_weight: f64,
    pub last_tick: u64,
    pub updated_at: u64,
    pub write_gen: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BigramSlot {
    pub hits: u32,
    pub weight: f64,
    pub orig_weight: f64,
    pub last_tick: u64,
    pub updated_at: u64,
    pub write_gen: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NegFeedbackSlot {
    pub count: u32,
    pub weight: f64,
    pub orig_weight: f64,
    pub last_tick: u64,
    pub updated_at: u64,
    pub write_gen: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PersonalEntitySlot {
    pub weight: f64,
    pub orig_weight: f64,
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
pub struct RevertSpanOp {
    pub raw_code: String,
    pub context_prev: Option<char>,
    pub surface: String,
    pub pos_delta: u32,
    pub locked_delta: u32,
    pub neg_delta: u32,
    pub weight_delta: f64,
    pub prev_slot: Option<HabitSlot>,
    pub cas_expected: Option<HabitSlot>,
    pub evicted: Vec<(String, HabitSlot)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RevertBigramOp {
    pub scheme: InputScheme,
    pub left_char: char,
    pub right_char: char,
    pub weight_delta: f64,
    pub prev_slot: Option<BigramSlot>,
    pub cas_expected: Option<BigramSlot>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RevertEntityOp {
    pub raw_code: String,
    pub surface: String,
    pub weight_delta: f64,
    pub confirmations_delta: u32,
    pub prev_slot: Option<PersonalEntitySlot>,
    pub cas_expected: Option<PersonalEntitySlot>,
    pub displaced_draft: Option<DraftPhraseSlot>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RevertNegFeedbackOp {
    pub raw_code: String,
    pub rejected_surface: String,
    pub preferred_surface: String,
    pub weight_delta: f64,
    pub count_delta: u32,
    pub prev_slot: Option<NegFeedbackSlot>,
    pub cas_expected: Option<NegFeedbackSlot>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RevertDraftOp {
    pub raw_code: String,
    pub surface: String,
    pub prev_slot: Option<DraftPhraseSlot>,
    pub expected_slot: Option<DraftPhraseSlot>,
    pub evicted: Vec<(String, String, DraftPhraseSlot)>,
}

/// Write semantics for [`LearningBatchAction::DraftOrPromote`] evaluated atomically under the store lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftWriteMode {
    /// Stage a fresh 1-hit draft if absent, or promote an active draft when hits reach `DRAFT_PROMOTION_HITS`.
    StageOrPromote,
    /// Only promote an existing non-expired draft (never stages a fresh draft if absent or expired).
    PromoteActiveOnly,
    /// Only stage a brand-new 1-hit draft when neither an active draft nor a permanent entity exists
    /// (structurally incapable of incrementing or promoting an existing draft; B5).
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
        /// into a permanent personal entity (M1).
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

/// Table tag preserving exact cross-table execution order in [`CommitUndoOps::action_order`] (B3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UndoTable {
    Habit,
    Bigram,
    Entity,
    NegFeedback,
    Draft,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct CommitUndoOps {
    pub habit_ops: Vec<RevertSpanOp>,
    pub bigram_ops: Vec<RevertBigramOp>,
    pub entity_ops: Vec<RevertEntityOp>,
    pub neg_feedback_ops: Vec<RevertNegFeedbackOp>,
    pub draft_ops: Vec<RevertDraftOp>,
    /// Exact forward execution order across all 5 tables so `apply_revert_commit` can unwind
    /// cross-table mutations (such as draft promotion + sibling draft staging at the 10/256 cap)
    /// in true reverse order without dropping displaced drafts (B3).
    pub action_order: Vec<UndoTable>,
}

impl CommitUndoOps {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.habit_ops.is_empty()
            && self.bigram_ops.is_empty()
            && self.entity_ops.is_empty()
            && self.neg_feedback_ops.is_empty()
            && self.draft_ops.is_empty()
    }

    #[inline]
    fn total_op_count(&self) -> usize {
        self.habit_ops.len()
            + self.bigram_ops.len()
            + self.entity_ops.len()
            + self.neg_feedback_ops.len()
            + self.draft_ops.len()
    }

    #[inline]
    fn has_complete_action_order(&self) -> bool {
        if self.action_order.is_empty() || self.action_order.len() != self.total_op_count() {
            return false;
        }
        // M1: Verify exact per-table multiplicities before mutating any cache state so malformed
        // externally modified `action_order` metadata can never panic or partially mutate HotCache.
        let (mut h, mut b, mut e, mut n, mut d) = (0usize, 0usize, 0usize, 0usize, 0usize);
        for &tbl in &self.action_order {
            match tbl {
                UndoTable::Habit => h += 1,
                UndoTable::Bigram => b += 1,
                UndoTable::Entity => e += 1,
                UndoTable::NegFeedback => n += 1,
                UndoTable::Draft => d += 1,
            }
        }
        h == self.habit_ops.len()
            && b == self.bigram_ops.len()
            && e == self.entity_ops.len()
            && n == self.neg_feedback_ops.len()
            && d == self.draft_ops.len()
    }

    #[inline]
    pub fn push_habit(&mut self, op: RevertSpanOp) {
        self.habit_ops.push(op);
        self.action_order.push(UndoTable::Habit);
    }

    #[inline]
    pub fn push_bigram(&mut self, op: RevertBigramOp) {
        self.bigram_ops.push(op);
        self.action_order.push(UndoTable::Bigram);
    }

    #[inline]
    pub fn push_entity(&mut self, op: RevertEntityOp) {
        self.entity_ops.push(op);
        self.action_order.push(UndoTable::Entity);
    }

    #[inline]
    pub fn push_neg_feedback(&mut self, op: RevertNegFeedbackOp) {
        self.neg_feedback_ops.push(op);
        self.action_order.push(UndoTable::NegFeedback);
    }

    #[inline]
    pub fn push_draft(&mut self, op: RevertDraftOp) {
        self.draft_ops.push(op);
        self.action_order.push(UndoTable::Draft);
    }

    /// Append all undo ops from `other` while preserving exact cross-table execution order.
    pub fn extend_from(&mut self, other: &mut CommitUndoOps) {
        if other.is_empty() {
            return;
        }
        let self_ok = self.is_empty() || self.has_complete_action_order();
        let other_ok = other.has_complete_action_order();
        self.habit_ops.append(&mut other.habit_ops);
        self.bigram_ops.append(&mut other.bigram_ops);
        self.entity_ops.append(&mut other.entity_ops);
        self.neg_feedback_ops.append(&mut other.neg_feedback_ops);
        self.draft_ops.append(&mut other.draft_ops);
        if self_ok && other_ok {
            self.action_order.append(&mut other.action_order);
        } else {
            self.action_order.clear();
            other.action_order.clear();
        }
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
fn cas_f64_eq(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9
}

#[inline]
fn habit_slot_eq(a: HabitSlot, b: HabitSlot) -> bool {
    a.pos_hits == b.pos_hits
        && a.locked_hits == b.locked_hits
        && a.neg_hits == b.neg_hits
        && a.last_tick == b.last_tick
        && a.updated_at == b.updated_at
        && a.write_gen == b.write_gen
        && cas_f64_eq(a.weight, b.weight)
        && cas_f64_eq(a.orig_weight, b.orig_weight)
}

#[inline]
fn bigram_slot_eq(a: BigramSlot, b: BigramSlot) -> bool {
    a.hits == b.hits
        && a.last_tick == b.last_tick
        && a.updated_at == b.updated_at
        && a.write_gen == b.write_gen
        && cas_f64_eq(a.weight, b.weight)
        && cas_f64_eq(a.orig_weight, b.orig_weight)
}

#[inline]
fn entity_slot_eq(a: PersonalEntitySlot, b: PersonalEntitySlot) -> bool {
    a.confirmations == b.confirmations
        && a.last_tick == b.last_tick
        && a.updated_at == b.updated_at
        && a.write_gen == b.write_gen
        && cas_f64_eq(a.weight, b.weight)
        && cas_f64_eq(a.orig_weight, b.orig_weight)
}

#[inline]
fn neg_feedback_slot_eq(a: NegFeedbackSlot, b: NegFeedbackSlot) -> bool {
    a.count == b.count
        && a.last_tick == b.last_tick
        && a.updated_at == b.updated_at
        && a.write_gen == b.write_gen
        && cas_f64_eq(a.weight, b.weight)
        && cas_f64_eq(a.orig_weight, b.orig_weight)
}

#[inline]
fn draft_slot_eq(a: Option<DraftPhraseSlot>, b: Option<DraftPhraseSlot>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            x.hits == y.hits
                && x.regime_tag == y.regime_tag
                && x.last_tick == y.last_tick
                && x.updated_at == y.updated_at
                && x.write_gen == y.write_gen
                && cas_f64_eq(x.pending_jump, y.pending_jump)
        }
        _ => false,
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
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.set_commit_tick.is_none() && self.hlc.is_none() && !self.has_row_mutations()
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

fn coalesce_rev<K: Eq + Hash + Clone, Op, T>(
    ops: &[Op],
    key_of: impl Fn(&Op) -> K,
    init: impl Fn(&Op) -> T,
    mut merge: impl FnMut(&mut T, &Op),
) -> Vec<(K, T)> {
    let mut out: Vec<(K, T)> = Vec::with_capacity(ops.len());
    let mut idx_map: HashMap<K, usize> = HashMap::with_capacity(ops.len());
    for op in ops.iter().rev() {
        let key = key_of(op);
        if let Some(&idx) = idx_map.get(&key) {
            merge(&mut out[idx].1, op);
        } else {
            idx_map.insert(key.clone(), out.len());
            out.push((key, init(op)));
        }
    }
    out
}

/// Provenance-preserving CRDT join for non-negative tables (bigrams, negative feedback, personal entities).
///
/// Ordered strictly by `(updated_at, write_gen)` (B1). On equal provenance, compares the
/// IMMUTABLE original write identity `(orig_weight, count)` rather than decayed `effective_weight`
/// (B4): live peers exchanging decayed snapshots converge deterministically to the same winner
/// across repeated exchanges, while replaying identical evidence of the winning write returns
/// `None` and preserves the local `last_tick` decay anchor and CAS undo validity.
#[allow(clippy::too_many_arguments)]
fn crdt_join_nonneg(
    local: Option<(f64, f64, u32, u64, u64, u64)>,
    imp_weight: f64,
    imp_orig_weight: f64,
    imp_count: u32,
    imp_ts: u64,
    imp_gen: u64,
    cap: f64,
) -> Option<(f64, f64, u32, u64, u64)> {
    let imp_w = if imp_weight.is_finite() { imp_weight.clamp(0.0, cap) } else { 0.0 };
    let imp_orig = if imp_orig_weight.is_finite() { imp_orig_weight.clamp(0.0, cap) } else { imp_w };
    match local {
        None => Some((imp_w, imp_orig, imp_count, imp_ts, imp_gen)),
        Some((_lw, lorig, lcnt, _ltick, l_up, l_gen)) => {
            match (imp_ts, imp_gen).cmp(&(l_up, l_gen)) {
                std::cmp::Ordering::Less => None,
                std::cmp::Ordering::Greater => Some((imp_w, imp_orig, imp_count, imp_ts, imp_gen)),
                std::cmp::Ordering::Equal => {
                    let lo = if lorig.is_finite() { lorig.clamp(0.0, cap) } else { 0.0 };
                    if imp_orig.total_cmp(&lo).then_with(|| imp_count.cmp(&lcnt)).is_gt() {
                        Some((imp_w, imp_orig, imp_count, l_up, l_gen))
                    } else {
                        None
                    }
                }
            }
        }
    }
}

/// Provenance-preserving CRDT join for signed habit slots.
///
/// Ordered strictly by `(updated_at, write_gen)` (B1), breaking equal-provenance ties via a
/// decay-invariant total order on the IMMUTABLE original write identity
/// `(|orig_weight|, orig_weight, pos_hits, locked_hits, neg_hits)` (B4): live peers exchanging
/// decayed opposite-sign snapshots converge deterministically, while genuine duplicate replay
/// returns `None` and preserves the local `last_tick` decay anchor and CAS undo validity.
#[allow(clippy::too_many_arguments)]
fn crdt_join_signed_habit(
    local: Option<HabitSlot>,
    imp_weight: f64,
    imp_orig_weight: f64,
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
    let imp_orig = if imp_orig_weight.is_finite() { imp_orig_weight.clamp(MIN_SPAN_DELTA, imp_cap) } else { imp_w };
    let incoming_wins = match local {
        None => true,
        Some(s) => match (imp_ts, imp_gen).cmp(&(s.updated_at, s.write_gen)) {
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Equal => {
                let l_cap = if ctx.is_empty() && s.locked_hits == 0 { MAX_MODALITY_GLOBAL_DELTA } else { MAX_SPAN_DELTA };
                let lo = if s.orig_weight.is_finite() {
                    s.orig_weight.clamp(MIN_SPAN_DELTA, l_cap)
                } else {
                    s.weight.clamp(MIN_SPAN_DELTA, l_cap)
                };
                imp_orig
                    .abs()
                    .total_cmp(&lo.abs())
                    .then_with(|| imp_orig.total_cmp(&lo))
                    .then_with(|| (imp_pos, imp_lock, imp_neg).cmp(&(s.pos_hits, s.locked_hits, s.neg_hits)))
                    .is_gt()
            }
        },
    };
    incoming_wins.then_some(HabitSlot {
        pos_hits: imp_pos,
        locked_hits: imp_lock,
        neg_hits: imp_neg,
        weight: imp_w,
        orig_weight: imp_orig,
        last_tick: tick,
        updated_at: imp_ts,
        write_gen: imp_gen,
    })
}

/// Validate a sync snapshot before acquiring write locks or mutating cache/SQLite state (R-M1, R-M4, M2, B4).
fn validate_sync_snapshot(snapshot: &UserSyncSnapshot) -> Result<(), String> {
    if !(1..=SYNC_SNAPSHOT_VERSION).contains(&snapshot.version) {
        return Err(format!("Unsupported sync snapshot version: {}", snapshot.version));
    }
    let check_hlc = |name: &str, ts: u64, gen: u64| -> Result<(), String> {
        if !is_valid_hlc_pair(ts, gen) {
            return Err(format!(
                "Sync snapshot HLC `{name}` ({ts}, {gen}) is outside representable domain (< ({MAX_PERSISTENT_U64}, {MAX_PERSISTENT_U64}))"
            ));
        }
        Ok(())
    };
    let check_weight = |name: &str, w: f64| -> Result<(), String> {
        if !w.is_finite() {
            return Err(format!("Sync snapshot weight `{name}` is non-finite"));
        }
        Ok(())
    };

    if snapshot.exported_at_secs > MAX_PERSISTENT_U64 {
        return Err(format!("Sync snapshot field `exported_at_secs` exceeds SQLite i64::MAX ({})", snapshot.exported_at_secs));
    }
    check_hlc("global_floor", snapshot.cleared_before_epoch, snapshot.reset_floor)?;

    for sf in &snapshot.scheme_floors {
        check_hlc("scheme_floors", sf.cleared_before_epoch, sf.reset_floor)?;
    }
    for ft in &snapshot.forget_tombstones {
        check_hlc("forget_tombstones", ft.forgotten_at_secs, ft.reset_floor)?;
    }
    for h in &snapshot.habits {
        check_hlc("habits", h.updated_at, h.write_gen)?;
        if let Some(w) = h.effective_weight {
            check_weight("habits.effective_weight", w)?;
        }
        if let Some(ow) = h.orig_weight {
            check_weight("habits.orig_weight", ow)?;
        }
    }
    for b in &snapshot.bigrams {
        if snapshot.version < MIN_CAUSAL_SYNC_VERSION && b.scheme != InputScheme::Tiger {
            return Err(format!(
                "Legacy sync snapshot v{} cannot carry non-Tiger bigram scheme `{}`",
                snapshot.version,
                b.scheme.as_str()
            ));
        }
        check_hlc("bigrams", b.updated_at, b.write_gen)?;
        if let Some(w) = b.effective_weight {
            check_weight("bigrams.effective_weight", w)?;
        }
        if let Some(ow) = b.orig_weight {
            check_weight("bigrams.orig_weight", ow)?;
        }
    }
    for nf in &snapshot.negative_feedback {
        check_hlc("negative_feedback", nf.updated_at, nf.write_gen)?;
        if let Some(w) = nf.effective_weight {
            check_weight("negative_feedback.effective_weight", w)?;
        }
        if let Some(ow) = nf.orig_weight {
            check_weight("negative_feedback.orig_weight", ow)?;
        }
    }
    for ent in &snapshot.personal_entities {
        check_hlc("personal_entities", ent.updated_at, ent.write_gen)?;
        check_weight("personal_entities.effective_weight", ent.effective_weight)?;
        if let Some(ow) = ent.orig_weight {
            check_weight("personal_entities.orig_weight", ow)?;
        }
    }
    for ov in &snapshot.candidate_overrides {
        check_hlc("candidate_overrides", ov.updated_at, ov.write_gen)?;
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
        {
            if ov.scheme_code != MOHU_ZRM_GLOBAL_HIDE_KEY || ov.surface.chars().count() < 2 {
                return Err("Global wildcard Hide is only valid for MohuZrm multi-character phrases".to_string());
            }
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

fn forget_code_surf_map<V>(
    map: &mut HashMap<String, HashMap<String, V>>,
    query: &str,
    scheme: Option<InputScheme>,
) -> usize {
    let mut deleted = 0usize;
    map.retain(|rc, by_surf| {
        if forget_scheme_raw_match(rc, query, scheme) {
            deleted += by_surf.len();
            return false;
        }
        if forget_scheme_surface_scope(rc, scheme) {
            deleted += usize::from(by_surf.remove(query).is_some());
        }
        !by_surf.is_empty()
    });
    deleted
}

#[derive(Debug, Clone)]
pub(crate) struct TopKCacheEntry {
    pub hl: u64,
    pub valid_from_tick: u64,
    pub valid_until_tick: u64,
    /// Top-`MAX_HABIT_FANOUT_PER_CTX` active surfaces, sorted lexicographically for O(log k) binary search.
    pub surfaces: Vec<String>,
}

#[derive(Debug, Default)]
pub(crate) struct HotCache {
    pub global_habits: HashMap<String, HashMap<String, HabitSlot>>,
    pub ctx_habits: HashMap<char, HashMap<String, HashMap<String, HabitSlot>>>,
    /// Lazy per-bucket Top-10 active view cache for oversized buckets (`len > MAX_HABIT_FANOUT_PER_CTX`; M7).
    /// Leaf-only lock invalidated lock-free via `get_mut()` on every habit mutation.
    pub top_k_cache: RwLock<HashMap<Option<char>, HashMap<String, TopKCacheEntry>>>,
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
    pub cleared_before_epoch: u64,
    /// Global clear causal generation (bumped ONLY by `clear_habits`, never by scheme clear or single-item forget).
    pub reset_floor: u64,
    /// Durable Hybrid Logical Clock (HLC) high-water mark `(hlc_ts, causal_gen)` across all
    /// observed imports, writes, forgets, and clears — never rolls back on overwrite, eviction,
    /// undo, or SQLite reopen (B1/M2).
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
    #[inline]
    fn invalidate_top_k_bucket(&mut self, raw_code: &str, ctx: Option<char>) {
        let map = self.top_k_cache.get_mut().unwrap_or_else(|p| p.into_inner());
        if map.is_empty() {
            return;
        }
        if let Some(by_code) = map.get_mut(&ctx) {
            by_code.remove(raw_code);
            if by_code.is_empty() {
                map.remove(&ctx);
            }
        }
    }

    #[inline]
    fn invalidate_all_top_k_cache(&mut self) {
        let map = self.top_k_cache.get_mut().unwrap_or_else(|p| p.into_inner());
        map.clear();
    }

    pub(crate) fn put_habit_slot(&mut self, raw_code: &str, context_prev: &str, surface: &str, slot: HabitSlot) -> bool {
        match parse_context_prev(context_prev) {
            Some(None) => {
                self.global_habits.entry(raw_code.to_string()).or_default().insert(surface.to_string(), slot);
                self.invalidate_top_k_bucket(raw_code, None);
                true
            }
            Some(Some(ch)) => {
                self.ctx_habits.entry(ch).or_default().entry(raw_code.to_string()).or_default().insert(surface.to_string(), slot);
                self.ctx_prevs_by_code.entry(raw_code.to_string()).or_default().insert(ch);
                self.invalidate_top_k_bucket(raw_code, Some(ch));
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
        self.invalidate_top_k_bucket(raw_code, context_prev);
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
        let ent_codes: Vec<String> = self.personal_entities.keys().cloned().collect();
        for rc in ent_codes {
            self.index_entity_prefixes(&rc);
        }
    }

    pub(crate) fn put_personal_entity(&mut self, raw_code: &str, surface: &str, slot: PersonalEntitySlot) {
        let is_new_code = !self.personal_entities.contains_key(raw_code);
        self.personal_entities.entry(raw_code.to_string()).or_default().insert(surface.to_string(), slot);
        if is_new_code {
            self.index_entity_prefixes(raw_code);
        }
    }

    #[inline]
    pub(crate) fn get_personal_entity(&self, raw_code: &str, surface: &str) -> Option<PersonalEntitySlot> {
        self.personal_entities.get(raw_code).and_then(|m| m.get(surface)).copied()
    }

    pub(crate) fn remove_personal_entity(&mut self, raw_code: &str, surface: &str) {
        let mut emptied = false;
        if let Some(by_surf) = self.personal_entities.get_mut(raw_code) {
            by_surf.remove(surface);
            if by_surf.is_empty() {
                self.personal_entities.remove(raw_code);
                emptied = true;
            }
        }
        if emptied {
            self.unindex_entity_prefixes(raw_code);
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

    pub(crate) fn active_global_mohu_hides(&self) -> Vec<String> {
        let Some(by_surf) = self.candidate_overrides.get(MOHU_ZRM_GLOBAL_HIDE_KEY) else {
            return Vec::new();
        };
        let mut out: Vec<String> = by_surf
            .iter()
            .filter(|(surf, s)| s.op_kind == CANDIDATE_OVERRIDE_OP_HIDE && surf.chars().count() >= 2)
            .map(|(surf, _)| surf.clone())
            .collect();
        out.sort();
        out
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

    pub(crate) fn purge_learning_for_hidden(&mut self, scheme_code: &str, surface: &str) {
        let canon = traditional_to_simplified(surface.trim());
        let matches_surf = |s: &str| traditional_to_simplified_cow(s).as_ref() == canon.as_str();
        if scheme_code == MOHU_ZRM_GLOBAL_HIDE_KEY {
            // Respect exact-code Pin exemptions using the exact same merged-override predicate
            // as query/sync/SQLite reconciliation (`is_raw_code_surface_hidden_in_map`).
            let overrides = &self.candidate_overrides;
            self.personal_entities.retain(|rc, m| {
                if rc.starts_with(MOHU_ZRM_CODE_PREFIX) {
                    m.retain(|k, _| !(matches_surf(k) && is_raw_code_surface_hidden_in_map(overrides, rc, k)));
                }
                !m.is_empty()
            });
            self.draft_phrases.retain(|rc, m| {
                if rc.starts_with(MOHU_ZRM_CODE_PREFIX) {
                    m.retain(|k, _| !(matches_surf(k) && is_raw_code_surface_hidden_in_map(overrides, rc, k)));
                }
                !m.is_empty()
            });
            self.global_habits.retain(|rc, m| {
                if rc.starts_with(MOHU_ZRM_CODE_PREFIX) {
                    m.retain(|k, _| !(matches_surf(k) && is_raw_code_surface_hidden_in_map(overrides, rc, k)));
                }
                !m.is_empty()
            });
            self.ctx_habits.retain(|_, by_code| {
                by_code.retain(|rc, m| {
                    if rc.starts_with(MOHU_ZRM_CODE_PREFIX) {
                        m.retain(|k, _| !(matches_surf(k) && is_raw_code_surface_hidden_in_map(overrides, rc, k)));
                    }
                    !m.is_empty()
                });
                !by_code.is_empty()
            });
            self.negative_feedback.retain(|rc, by_pair| {
                if rc.starts_with(MOHU_ZRM_CODE_PREFIX) {
                    by_pair.retain(|(_, pref), _| {
                        !(matches_surf(pref) && is_raw_code_surface_hidden_in_map(overrides, rc, pref))
                    });
                }
                !by_pair.is_empty()
            });
        } else {
            if let Some(m) = self.personal_entities.get_mut(scheme_code) {
                m.retain(|k, _| !matches_surf(k));
                if m.is_empty() {
                    self.personal_entities.remove(scheme_code);
                }
            }
            if let Some(m) = self.draft_phrases.get_mut(scheme_code) {
                m.retain(|k, _| !matches_surf(k));
                if m.is_empty() {
                    self.draft_phrases.remove(scheme_code);
                }
            }
            if let Some(m) = self.global_habits.get_mut(scheme_code) {
                m.retain(|k, _| !matches_surf(k));
                if m.is_empty() {
                    self.global_habits.remove(scheme_code);
                }
            }
            if let Some(prevs) = self.ctx_prevs_by_code.get(scheme_code).cloned() {
                for ch in prevs {
                    if let Some(by_code) = self.ctx_habits.get_mut(&ch) {
                        if let Some(m) = by_code.get_mut(scheme_code) {
                            m.retain(|k, _| !matches_surf(k));
                            if m.is_empty() {
                                by_code.remove(scheme_code);
                            }
                        }
                        if by_code.is_empty() {
                            self.ctx_habits.remove(&ch);
                        }
                    }
                }
            }
            if let Some(by_pair) = self.negative_feedback.get_mut(scheme_code) {
                by_pair.retain(|(_, pref), _| !matches_surf(pref));
                if by_pair.is_empty() {
                    self.negative_feedback.remove(scheme_code);
                }
            }
        }
        self.invalidate_all_top_k_cache();
        self.rebuild_reject_tail_index();
        self.rebuild_rescue_indexes();
    }

    /// Purge all loaded learning rows across `personal_entities`, `draft_phrases`, `global_habits`,
    /// `ctx_habits`, and `negative_feedback` suppressed by any active canonical `Hide` override.
    /// Returns `true` if at least one row was removed.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn purge_all_active_hidden_learning_rows(&mut self) -> bool {
        let has_active_hide = self
            .candidate_overrides
            .values()
            .any(|m| m.values().any(|s| s.op_kind == CANDIDATE_OVERRIDE_OP_HIDE));
        if !has_active_hide {
            return false;
        }
        let overrides = &self.candidate_overrides;
        let mut removed = false;
        self.personal_entities.retain(|rc, by_surf| {
            let before = by_surf.len();
            by_surf.retain(|surf, _| !is_raw_code_surface_hidden_in_map(overrides, rc, surf));
            if by_surf.len() != before {
                removed = true;
            }
            !by_surf.is_empty()
        });
        self.draft_phrases.retain(|rc, by_surf| {
            let before = by_surf.len();
            by_surf.retain(|surf, _| !is_raw_code_surface_hidden_in_map(overrides, rc, surf));
            if by_surf.len() != before {
                removed = true;
            }
            !by_surf.is_empty()
        });
        self.global_habits.retain(|rc, by_surf| {
            let before = by_surf.len();
            by_surf.retain(|surf, _| !is_raw_code_surface_hidden_in_map(overrides, rc, surf));
            if by_surf.len() != before {
                removed = true;
            }
            !by_surf.is_empty()
        });
        self.ctx_habits.retain(|_, by_code| {
            by_code.retain(|rc, by_surf| {
                let before = by_surf.len();
                by_surf.retain(|surf, _| !is_raw_code_surface_hidden_in_map(overrides, rc, surf));
                if by_surf.len() != before {
                    removed = true;
                }
                !by_surf.is_empty()
            });
            !by_code.is_empty()
        });
        self.negative_feedback.retain(|rc, by_pair| {
            let before = by_pair.len();
            by_pair.retain(|(_, pref), _| !is_raw_code_surface_hidden_in_map(overrides, rc, pref));
            if by_pair.len() != before {
                removed = true;
            }
            !by_pair.is_empty()
        });
        if removed {
            self.invalidate_all_top_k_cache();
        }
        removed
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

    /// Compute the deterministic Top-10 active surface list for an oversized bucket (M7).
    ///
    /// For `hl > 0` and `tick >= max_last_tick`, every entry decays by the identical positive
    /// factor `2^(-(tick - max_last_tick) / hl)`, so the Top-10 ranking computed at
    /// `ref_tick = max_last_tick` stays invariant across `100 * hl` ticks without rescanning.
    fn compute_top_k_entry(by_surf: &HashMap<String, HabitSlot>, tick: u64, hl: u64) -> TopKCacheEntry {
        let max_last_tick = by_surf.values().map(|s| s.last_tick).max().unwrap_or(0);
        let (ref_tick, valid_from_tick, valid_until_tick) = if hl == 0 {
            (0u64, 0u64, u64::MAX)
        } else if tick >= max_last_tick {
            (max_last_tick, max_last_tick, max_last_tick.saturating_add(hl.saturating_mul(100)))
        } else {
            (tick, tick, tick)
        };
        let mut ranked: Vec<(&str, f64, u64, u64)> = by_surf
            .iter()
            .map(|(surf, s)| {
                let mag = decay_weight_by_ticks(s.weight, s.last_tick, ref_tick, hl).abs();
                (surf.as_str(), mag, s.updated_at, s.write_gen)
            })
            .collect();
        let cmp_desc = |a: &(&str, f64, u64, u64), b: &(&str, f64, u64, u64)| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| b.3.cmp(&a.3))
                .then_with(|| b.0.cmp(a.0))
        };
        if ranked.len() > MAX_HABIT_FANOUT_PER_CTX {
            ranked.select_nth_unstable_by(MAX_HABIT_FANOUT_PER_CTX - 1, cmp_desc);
            ranked.truncate(MAX_HABIT_FANOUT_PER_CTX);
        }
        let mut surfaces: Vec<String> = ranked.into_iter().map(|(s, _, _, _)| s.to_string()).collect();
        surfaces.sort_unstable();
        TopKCacheEntry { hl, valid_from_tick, valid_until_tick, surfaces }
    }

    /// Bounded Top-10 active scoring view predicate for a single habit bucket (M3/M7).
    /// `O(1)` when `by_surf.len() <= MAX_HABIT_FANOUT_PER_CTX`, and `O(1)` zero-allocation cached
    /// binary search over `<= 10` surfaces for oversized buckets (rebuilt lazily on bucket mutation
    /// or `hl` change).
    #[inline]
    fn is_in_top_k_habits(
        &self,
        raw_code: &str,
        ctx_opt: Option<char>,
        by_surf: &HashMap<String, HabitSlot>,
        target_surf: &str,
        tick: u64,
        hl: u64,
    ) -> bool {
        if by_surf.len() <= MAX_HABIT_FANOUT_PER_CTX {
            return true;
        }
        {
            let guard = self.top_k_cache.read().unwrap_or_else(|p| p.into_inner());
            if let Some(entry) = guard.get(&ctx_opt).and_then(|m| m.get(raw_code)) {
                if entry.hl == hl && tick >= entry.valid_from_tick && tick <= entry.valid_until_tick {
                    return entry.surfaces.binary_search_by(|s| s.as_str().cmp(target_surf)).is_ok();
                }
            }
        }
        let entry = Self::compute_top_k_entry(by_surf, tick, hl);
        let hit = entry.surfaces.binary_search_by(|s| s.as_str().cmp(target_surf)).is_ok();
        let mut guard = self.top_k_cache.write().unwrap_or_else(|p| p.into_inner());
        guard.entry(ctx_opt).or_default().insert(raw_code.to_string(), entry);
        hit
    }

    /// Return the cached Top-10 active surface keys for an oversized bucket (M7).
    fn top_k_surfaces(
        &self,
        raw_code: &str,
        ctx_opt: Option<char>,
        by_surf: &HashMap<String, HabitSlot>,
        tick: u64,
        hl: u64,
    ) -> Vec<String> {
        {
            let guard = self.top_k_cache.read().unwrap_or_else(|p| p.into_inner());
            if let Some(entry) = guard.get(&ctx_opt).and_then(|m| m.get(raw_code)) {
                if entry.hl == hl && tick >= entry.valid_from_tick && tick <= entry.valid_until_tick {
                    return entry.surfaces.clone();
                }
            }
        }
        let entry = Self::compute_top_k_entry(by_surf, tick, hl);
        let surfaces = entry.surfaces.clone();
        let mut guard = self.top_k_cache.write().unwrap_or_else(|p| p.into_inner());
        guard.entry(ctx_opt).or_default().insert(raw_code.to_string(), entry);
        surfaces
    }

    #[inline]
    pub(crate) fn query_span_delta(&self, prev_char: Option<char>, raw_code: &str, surface: &str, tick: u64, hl: u64) -> f64 {
        if self.global_habits.is_empty() && self.ctx_habits.is_empty() { return 0.0; }
        let g = self.global_habits.get(raw_code).and_then(|m| {
            let s = m.get(surface)?;
            self.is_in_top_k_habits(raw_code, None, m, surface, tick, hl).then_some(s)
        }).map_or(0.0, |s| decay_weight_by_ticks(s.weight, s.last_tick, tick, hl));
        let c = prev_char.and_then(|ch| self.ctx_habits.get(&ch)).and_then(|m| m.get(raw_code)).and_then(|m| {
            let s = m.get(surface)?;
            self.is_in_top_k_habits(raw_code, prev_char, m, surface, tick, hl).then_some(s)
        }).map_or(0.0, |s| decay_weight_by_ticks(s.weight, s.last_tick, tick, hl));
        let sum = g + c;
        if sum == 0.0 { 0.0 } else { sum.clamp(MIN_SPAN_DELTA, MAX_SPAN_DELTA) }
    }

    #[inline]
    pub(crate) fn hlc_observe(&mut self, ts: u64, gen: u64) {
        let t = ts.min(MAX_PERSISTENT_U64);
        let g = gen.min(MAX_PERSISTENT_U64);
        if (t, g) > (self.hlc_ts, self.causal_gen) {
            self.hlc_ts = t;
            self.causal_gen = g;
        }
    }

    #[inline]
    pub(crate) fn preview_next_hlc(&self, wall_ts: u64) -> Option<(u64, u64)> {
        checked_next_hlc(self.hlc_ts, self.causal_gen, wall_ts)
    }

    #[inline]
    pub(crate) fn alloc_hlc(&mut self, wall_ts: u64) -> Option<(u64, u64)> {
        let (next_ts, next_gen) = self.preview_next_hlc(wall_ts)?;
        self.hlc_ts = next_ts;
        self.causal_gen = next_gen;
        Some((next_ts, next_gen))
    }

    #[inline]
    fn habit_bucket_len(&self, raw_code: &str, context_prev: Option<char>) -> usize {
        match context_prev {
            None => self.global_habits.get(raw_code).map_or(0, HashMap::len),
            Some(ch) => self.ctx_habits.get(&ch).and_then(|m| m.get(raw_code)).map_or(0, HashMap::len),
        }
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
    pub(crate) fn has_active_draft(&self, raw_code: &str, surface: &str, tick: u64) -> bool {
        self.draft_phrases
            .get(raw_code)
            .and_then(|m| m.get(surface))
            .is_some_and(|s| s.hits > 0 && tick.saturating_sub(s.last_tick) <= DRAFT_TTL_TICKS)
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
            // `apply_personal_entity_capped` removes the promoted draft and couples
            // `displaced_draft` inside `RevertEntityOp` so draft restoration can ONLY
            // happen if the promoted entity's CAS reversal succeeds without an intervening forget/clear.
            if let Some((eop, slot)) = self.apply_personal_entity_capped(rc, surf, promote_jump, cross_regime_cap, tick, ts, hl, &mut mutations) {
                undo.push_entity(eop);
                mutations.entities.push(RowMutation::Upsert((rc.to_string(), surf.to_string()), slot));
                // M1: Dependent paired rejections execute atomically under the write lock ONLY
                // after promotion actually succeeds (zero orphaned rejections on expiration or forget).
                for (rej, pref) in dependent_rejections {
                    if let Some((nf_op, nf_slot)) = self.apply_paired_correction(rc, rej, pref, tick, ts, hl, &mut mutations) {
                        undo.push_neg_feedback(nf_op);
                        mutations.neg_feedback.push(RowMutation::Upsert((rc.to_string(), rej.clone(), pref.clone()), nf_slot));
                    }
                }
            }
        } else {
            let Some((eff_ts, write_gen)) = self.alloc_hlc(ts) else { return None };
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
            let evicted = self.prune_draft_phrases(tick, Some((rc, surf)), &mut mutations);
            undo.push_draft(RevertDraftOp {
                raw_code: rc.to_string(),
                surface: surf.to_string(),
                prev_slot: active_prev,
                expected_slot: Some(new_slot),
                evicted,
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
            let Some((eff_ts, write_gen)) = self.alloc_hlc(ts) else { continue };
            let prev_slot = self.get_habit(&op.raw_code, op.context_prev, &op.surface);
            let (old_pos, old_lock, old_neg, wd) = prev_slot.map_or((0, 0, 0, 0.0), |s| {
                (s.pos_hits, s.locked_hits, s.neg_hits, decay_weight_by_ticks(s.weight, s.last_tick, tick, hl))
            });
            let (new_pos, new_lock, new_neg) = (old_pos.saturating_add(op.pos_delta), old_lock.saturating_add(op.locked_delta), old_neg.saturating_add(op.neg_delta));
            let cap = if op.context_prev.is_none() && new_lock == 0 { MAX_MODALITY_GLOBAL_DELTA } else { MAX_SPAN_DELTA };
            let w_new = (wd + op.planned_weight_delta).clamp(MIN_SPAN_DELTA, cap);
            let ctx = ctx_str(op.context_prev);
            let slot = HabitSlot { pos_hits: new_pos, locked_hits: new_lock, neg_hits: new_neg, weight: w_new, orig_weight: w_new, last_tick: tick, updated_at: eff_ts, write_gen };
            self.put_habit_slot(&op.raw_code, &ctx, &op.surface, slot);
            mutations.habits.push(RowMutation::Upsert((op.raw_code.clone(), ctx, op.surface.clone()), slot));
            mutations.hlc = Some((self.hlc_ts, self.causal_gen));
            undo.push_habit(RevertSpanOp {
                raw_code: op.raw_code,
                context_prev: op.context_prev,
                surface: op.surface,
                pos_delta: op.pos_delta,
                locked_delta: op.locked_delta,
                neg_delta: op.neg_delta,
                weight_delta: w_new - wd,
                prev_slot,
                cas_expected: Some(slot),
                evicted: Vec::new(),
            });
        }
        for (scheme, l, r) in plan.bigram_ops {
            let Some((eff_ts, write_gen)) = self.alloc_hlc(ts) else { continue };
            let prev_slot = self.bigrams.get(&(scheme, l, r)).copied();
            let (old_hits, wd) = prev_slot.map_or((0, 0.0), |s| (s.hits, decay_weight_by_ticks(s.weight, s.last_tick, tick, hl)));
            let w_new = (wd + BIGRAM_HIT_DELTA_NATS).clamp(0.0, MAX_BIGRAM_BONUS);
            let slot = BigramSlot { hits: old_hits.saturating_add(1), weight: w_new, orig_weight: w_new, last_tick: tick, updated_at: eff_ts, write_gen };
            self.bigrams.insert((scheme, l, r), slot);
            mutations.bigrams.push(RowMutation::Upsert((scheme, l, r), slot));
            mutations.hlc = Some((self.hlc_ts, self.causal_gen));
            undo.push_bigram(RevertBigramOp {
                scheme,
                left_char: l,
                right_char: r,
                weight_delta: w_new - wd,
                prev_slot,
                cas_expected: Some(slot),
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
                    if let Some((nf_op, slot)) = self.apply_paired_correction(raw_code, rejected, preferred, tick, ts, hl, &mut mutations) {
                        action_undo.push_neg_feedback(nf_op);
                        mutations.neg_feedback.push(RowMutation::Upsert((raw_code.clone(), rejected.clone(), preferred.clone()), slot));
                    }
                }
                LearningBatchAction::PersonalEntity { raw_code, surface, jump_nats } => {
                    if let Some((eop, slot)) = self.apply_personal_entity(raw_code, surface, *jump_nats, tick, ts, hl, &mut mutations) {
                        action_undo.push_entity(eop);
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
                    let (neg_undos, mut m) = self.apply_negative_feedback(&[(*prev_char, raw_code.clone(), surface.clone())], tick, ts, hl);
                    for op in neg_undos {
                        action_undo.push_habit(op);
                    }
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

    fn revert_cas_habit_op(&mut self, op: &RevertSpanOp, exp: HabitSlot, mutations: &mut SqliteBatchMutations) {
        let Some(cur) = self.get_habit(&op.raw_code, op.context_prev, &op.surface) else { return };
        if !habit_slot_eq(cur, exp) {
            return;
        }
        let ctx = ctx_str(op.context_prev);
        let restorable_prev = op.prev_slot.filter(|prev| {
            !self.is_raw_code_surface_hidden(&op.raw_code, &op.surface)
                && !is_suppressed_by_tombstones(
                &op.raw_code,
                &op.surface,
                None,
                prev.write_gen,
                prev.updated_at,
                self.cleared_before_epoch,
                self.reset_floor,
                &self.scheme_floors,
                &self.forget_tombstones,
            )
        });
        match restorable_prev {
            None => {
                self.remove_habit(&op.raw_code, op.context_prev, &op.surface);
                mutations.habits.push(RowMutation::Delete((op.raw_code.clone(), ctx.clone(), op.surface.clone())));
            }
            Some(prev) => {
                self.put_habit_slot(&op.raw_code, &ctx, &op.surface, prev);
                mutations.habits.push(RowMutation::Upsert((op.raw_code.clone(), ctx.clone(), op.surface.clone()), prev));
            }
        }
        for (ev_surf, ev_slot) in &op.evicted {
            if self.get_habit(&op.raw_code, op.context_prev, ev_surf).is_none()
                && !self.is_raw_code_surface_hidden(&op.raw_code, ev_surf)
                && self.habit_bucket_len(&op.raw_code, op.context_prev) < MAX_HABIT_FANOUT_PER_CTX
                && !is_suppressed_by_tombstones(
                    &op.raw_code,
                    ev_surf,
                    None,
                    ev_slot.write_gen,
                    ev_slot.updated_at,
                    self.cleared_before_epoch,
                    self.reset_floor,
                    &self.scheme_floors,
                    &self.forget_tombstones,
                )
            {
                self.put_habit_slot(&op.raw_code, &ctx, ev_surf, *ev_slot);
                mutations.habits.push(RowMutation::Upsert((op.raw_code.clone(), ctx.clone(), ev_surf.clone()), *ev_slot));
            }
        }
    }

    fn revert_cas_bigram_op(&mut self, op: &RevertBigramOp, exp: BigramSlot, mutations: &mut SqliteBatchMutations) {
        let key = (op.scheme, op.left_char, op.right_char);
        let Some(cur) = self.bigrams.get(&key).copied() else { return };
        if !bigram_slot_eq(cur, exp) {
            return;
        }
        let restorable_prev = op.prev_slot.filter(|prev| {
            !is_bigram_suppressed_by_tombstones(
                op.scheme,
                op.left_char,
                op.right_char,
                prev.write_gen,
                prev.updated_at,
                self.cleared_before_epoch,
                self.reset_floor,
                &self.scheme_floors,
                &self.forget_tombstones,
            )
        });
        match restorable_prev {
            None => {
                self.bigrams.remove(&key);
                mutations.bigrams.push(RowMutation::Delete(key));
            }
            Some(prev) => {
                self.bigrams.insert(key, prev);
                mutations.bigrams.push(RowMutation::Upsert(key, prev));
            }
        }
    }

    fn revert_cas_entity_op(&mut self, op: &RevertEntityOp, exp: PersonalEntitySlot, mutations: &mut SqliteBatchMutations) {
        let Some(cur) = self.get_personal_entity(&op.raw_code, &op.surface) else { return };
        if !entity_slot_eq(cur, exp) {
            return;
        }
        let restorable_prev = op.prev_slot.filter(|prev| {
            !self.is_raw_code_surface_hidden(&op.raw_code, &op.surface)
                && !is_suppressed_by_tombstones(
                &op.raw_code,
                &op.surface,
                None,
                prev.write_gen,
                prev.updated_at,
                self.cleared_before_epoch,
                self.reset_floor,
                &self.scheme_floors,
                &self.forget_tombstones,
            )
        });
        match restorable_prev {
            None => {
                self.remove_personal_entity(&op.raw_code, &op.surface);
                mutations.entities.push(RowMutation::Delete((op.raw_code.clone(), op.surface.clone())));
            }
            Some(prev) => {
                self.put_personal_entity(&op.raw_code, &op.surface, prev);
                mutations.entities.push(RowMutation::Upsert((op.raw_code.clone(), op.surface.clone()), prev));
            }
        }
        if let Some(draft) = op.displaced_draft {
            let d_scheme = scheme_of_raw_code(&op.raw_code);
            let code_len = self.draft_phrases.get(&op.raw_code).map_or(0, HashMap::len);
            if self.get_personal_entity(&op.raw_code, &op.surface).is_none()
                && !self.is_raw_code_surface_hidden(&op.raw_code, &op.surface)
                && self.draft_phrases.get(&op.raw_code).and_then(|m| m.get(&op.surface)).is_none()
                && code_len < MAX_DRAFT_FANOUT_PER_CODE
                && self.scheme_draft_count(d_scheme) < MAX_DRAFT_PHRASES_PER_SCHEME
                && !is_draft_suppressed_by_tombstones(
                    &op.raw_code,
                    &op.surface,
                    draft.write_gen,
                    draft.updated_at,
                    self.cleared_before_epoch,
                    self.reset_floor,
                    &self.scheme_floors,
                    &self.forget_tombstones,
                )
            {
                self.draft_phrases
                    .entry(op.raw_code.clone())
                    .or_default()
                    .insert(op.surface.clone(), draft);
                mutations.drafts.push(RowMutation::Upsert((op.raw_code.clone(), op.surface.clone()), draft));
            }
        }
    }

    fn revert_cas_neg_feedback_op(&mut self, op: &RevertNegFeedbackOp, exp: NegFeedbackSlot, mutations: &mut SqliteBatchMutations) -> bool {
        let pair = (op.rejected_surface.clone(), op.preferred_surface.clone());
        let Some(cur) = self.negative_feedback.get(&op.raw_code).and_then(|m| m.get(&pair)).copied() else { return false };
        if !neg_feedback_slot_eq(cur, exp) {
            return false;
        }
        let restorable_prev = op.prev_slot.filter(|prev| {
            !self.is_raw_code_surface_hidden(&op.raw_code, &op.preferred_surface)
                && !is_suppressed_by_tombstones(
                &op.raw_code,
                &op.rejected_surface,
                Some(op.preferred_surface.as_str()),
                prev.write_gen,
                prev.updated_at,
                self.cleared_before_epoch,
                self.reset_floor,
                &self.scheme_floors,
                &self.forget_tombstones,
            )
        });
        match restorable_prev {
            None => {
                if let Some(m) = self.negative_feedback.get_mut(&op.raw_code) {
                    m.remove(&pair);
                    if m.is_empty() { self.negative_feedback.remove(&op.raw_code); }
                }
                mutations.neg_feedback.push(RowMutation::Delete((op.raw_code.clone(), op.rejected_surface.clone(), op.preferred_surface.clone())));
            }
            Some(prev) => {
                self.negative_feedback.entry(op.raw_code.clone()).or_default().insert(pair, prev);
                mutations.neg_feedback.push(RowMutation::Upsert((op.raw_code.clone(), op.rejected_surface.clone(), op.preferred_surface.clone()), prev));
            }
        }
        true
    }

    fn revert_cas_draft_op(&mut self, d: &RevertDraftOp, mutations: &mut SqliteBatchMutations) {
        let cur = self.draft_phrases.get(&d.raw_code).and_then(|m| m.get(&d.surface)).copied();
        if !draft_slot_eq(cur, d.expected_slot) {
            return;
        }
        let restorable_prev = d.prev_slot.filter(|prev| {
            self.get_personal_entity(&d.raw_code, &d.surface).is_none()
                && !self.is_raw_code_surface_hidden(&d.raw_code, &d.surface)
                && !is_draft_suppressed_by_tombstones(
                    &d.raw_code,
                    &d.surface,
                    prev.write_gen,
                    prev.updated_at,
                    self.cleared_before_epoch,
                    self.reset_floor,
                    &self.scheme_floors,
                    &self.forget_tombstones,
                )
        });
        match restorable_prev {
            None => {
                if self.remove_draft_phrase(&d.raw_code, &d.surface).is_some() {
                    mutations.drafts.push(RowMutation::Delete((d.raw_code.clone(), d.surface.clone())));
                }
            }
            Some(prev) => {
                let d_scheme = scheme_of_raw_code(&d.raw_code);
                let already_present = cur.is_some();
                let code_len = self.draft_phrases.get(&d.raw_code).map_or(0, HashMap::len);
                let fits_caps = already_present
                    || (code_len < MAX_DRAFT_FANOUT_PER_CODE
                        && self.scheme_draft_count(d_scheme) < MAX_DRAFT_PHRASES_PER_SCHEME);
                if fits_caps {
                    self.draft_phrases
                        .entry(d.raw_code.clone())
                        .or_default()
                        .insert(d.surface.clone(), prev);
                    mutations.drafts.push(RowMutation::Upsert((d.raw_code.clone(), d.surface.clone()), prev));
                } else if self.remove_draft_phrase(&d.raw_code, &d.surface).is_some() {
                    mutations.drafts.push(RowMutation::Delete((d.raw_code.clone(), d.surface.clone())));
                }
            }
        }
        for (ev_rc, ev_surf, ev_slot) in &d.evicted {
            let ev_scheme = scheme_of_raw_code(ev_rc);
            let ev_code_len = self.draft_phrases.get(ev_rc).map_or(0, HashMap::len);
            if self.get_personal_entity(ev_rc, ev_surf).is_none()
                && !self.is_raw_code_surface_hidden(ev_rc, ev_surf)
                && self.draft_phrases.get(ev_rc).and_then(|m| m.get(ev_surf)).is_none()
                && ev_code_len < MAX_DRAFT_FANOUT_PER_CODE
                && self.scheme_draft_count(ev_scheme) < MAX_DRAFT_PHRASES_PER_SCHEME
                && !is_draft_suppressed_by_tombstones(
                    ev_rc,
                    ev_surf,
                    ev_slot.write_gen,
                    ev_slot.updated_at,
                    self.cleared_before_epoch,
                    self.reset_floor,
                    &self.scheme_floors,
                    &self.forget_tombstones,
                )
            {
                self.draft_phrases
                    .entry(ev_rc.clone())
                    .or_default()
                    .insert(ev_surf.clone(), *ev_slot);
                mutations.drafts.push(RowMutation::Upsert((ev_rc.clone(), ev_surf.clone()), *ev_slot));
            }
        }
    }

    pub(crate) fn apply_revert_commit(&mut self, ops: &CommitUndoOps, tick: u64, hl: u64) -> SqliteBatchMutations {
        let mut mutations = SqliteBatchMutations::default();
        // M4: Strictly distinguish genuine legacy empty `action_order` (compatibility fallback)
        // from malformed non-empty ordering metadata (reject immediately as a no-op BEFORE
        // mutating any cache slot or SQLite row).
        if !ops.action_order.is_empty() && !ops.has_complete_action_order() {
            return mutations;
        }
        let mut legacy_habits: Vec<&RevertSpanOp> = Vec::new();
        let mut legacy_bigrams: Vec<&RevertBigramOp> = Vec::new();
        let mut legacy_entities: Vec<&RevertEntityOp> = Vec::new();
        let mut legacy_neg: Vec<&RevertNegFeedbackOp> = Vec::new();
        let mut neg_changed = false;

        if ops.has_complete_action_order() {
            // B3: Unwind all 5 tables in exact reverse execution order so cross-table batches
            // (e.g. draft promotion + sibling draft staging at the 10-per-code or 256-per-scheme
            // boundary, or stage-then-promote) release slots before earlier ops restore into them.
            let (mut hi, mut bi, mut ei, mut ni, mut di) = (
                ops.habit_ops.len(),
                ops.bigram_ops.len(),
                ops.entity_ops.len(),
                ops.neg_feedback_ops.len(),
                ops.draft_ops.len(),
            );
            for &tbl in ops.action_order.iter().rev() {
                match tbl {
                    UndoTable::Habit => {
                        hi -= 1;
                        let op = &ops.habit_ops[hi];
                        if let Some(exp) = op.cas_expected {
                            self.revert_cas_habit_op(op, exp, &mut mutations);
                        } else {
                            legacy_habits.push(op);
                        }
                    }
                    UndoTable::Bigram => {
                        bi -= 1;
                        let op = &ops.bigram_ops[bi];
                        if let Some(exp) = op.cas_expected {
                            self.revert_cas_bigram_op(op, exp, &mut mutations);
                        } else {
                            legacy_bigrams.push(op);
                        }
                    }
                    UndoTable::Entity => {
                        ei -= 1;
                        let op = &ops.entity_ops[ei];
                        if let Some(exp) = op.cas_expected {
                            self.revert_cas_entity_op(op, exp, &mut mutations);
                        } else {
                            legacy_entities.push(op);
                        }
                    }
                    UndoTable::NegFeedback => {
                        ni -= 1;
                        let op = &ops.neg_feedback_ops[ni];
                        if let Some(exp) = op.cas_expected {
                            neg_changed |= self.revert_cas_neg_feedback_op(op, exp, &mut mutations);
                        } else {
                            legacy_neg.push(op);
                        }
                    }
                    UndoTable::Draft => {
                        di -= 1;
                        self.revert_cas_draft_op(&ops.draft_ops[di], &mut mutations);
                    }
                }
            }
        } else {
            // Fallback for legacy hand-constructed `CommitUndoOps` without `action_order`.
            for op in ops.habit_ops.iter().rev() {
                if let Some(exp) = op.cas_expected {
                    self.revert_cas_habit_op(op, exp, &mut mutations);
                } else {
                    legacy_habits.push(op);
                }
            }
            for op in ops.bigram_ops.iter().rev() {
                if let Some(exp) = op.cas_expected {
                    self.revert_cas_bigram_op(op, exp, &mut mutations);
                } else {
                    legacy_bigrams.push(op);
                }
            }
            for op in ops.draft_ops.iter().rev() {
                self.revert_cas_draft_op(op, &mut mutations);
            }
            for op in ops.entity_ops.iter().rev() {
                if let Some(exp) = op.cas_expected {
                    self.revert_cas_entity_op(op, exp, &mut mutations);
                } else {
                    legacy_entities.push(op);
                }
            }
            for op in ops.neg_feedback_ops.iter().rev() {
                if let Some(exp) = op.cas_expected {
                    neg_changed |= self.revert_cas_neg_feedback_op(op, exp, &mut mutations);
                } else {
                    legacy_neg.push(op);
                }
            }
        }

        if !legacy_habits.is_empty() {
            legacy_habits.reverse();
            for ((rc, ctx_opt, surf), (pd, ld, nd, wd)) in coalesce_rev(
                &legacy_habits,
                |o| (o.raw_code.clone(), o.context_prev, o.surface.clone()),
                |o| (o.pos_delta, o.locked_delta, o.neg_delta, o.weight_delta),
                |a, o| *a = (a.0.saturating_add(o.pos_delta), a.1.saturating_add(o.locked_delta), a.2.saturating_add(o.neg_delta), a.3 + o.weight_delta),
            ) {
                let Some(s) = self.get_habit(&rc, ctx_opt, &surf) else { continue };
                let (np, nl, nn) = (s.pos_hits.saturating_sub(pd), s.locked_hits.saturating_sub(ld), s.neg_hits.saturating_sub(nd));
                let mut w = decay_weight_by_ticks(s.weight, s.last_tick, tick, hl) - wd;
                if (nn == 0 && w < 0.0) || (np == 0 && nl == 0 && w > 0.0) { w = 0.0; }
                let cap = if ctx_opt.is_none() && nl == 0 { MAX_MODALITY_GLOBAL_DELTA } else { MAX_SPAN_DELTA };
                w = w.clamp(MIN_SPAN_DELTA, cap);
                let ctx = ctx_str(ctx_opt);
                if (np == 0 && nl == 0 && nn == 0) || w.abs() < 1e-9 {
                    self.remove_habit(&rc, ctx_opt, &surf);
                    mutations.habits.push(RowMutation::Delete((rc, ctx, surf)));
                } else {
                    let slot = HabitSlot { pos_hits: np, locked_hits: nl, neg_hits: nn, weight: w, orig_weight: w, last_tick: tick, updated_at: s.updated_at, write_gen: s.write_gen };
                    self.put_habit_slot(&rc, &ctx, &surf, slot);
                    mutations.habits.push(RowMutation::Upsert((rc, ctx, surf), slot));
                }
            }
        }
        if !legacy_bigrams.is_empty() {
            legacy_bigrams.reverse();
            for ((scheme, l, r), (hd, wd)) in coalesce_rev(&legacy_bigrams, |b| (b.scheme, b.left_char, b.right_char), |b| (1u32, b.weight_delta), |a, b| *a = (a.0.saturating_add(1), a.1 + b.weight_delta)) {
                let Some(s) = self.bigrams.get(&(scheme, l, r)).copied() else { continue };
                let (nh, w) = (s.hits.saturating_sub(hd), (decay_weight_by_ticks(s.weight, s.last_tick, tick, hl) - wd).clamp(0.0, MAX_BIGRAM_BONUS));
                if nh == 0 || w <= 1e-9 {
                    self.bigrams.remove(&(scheme, l, r));
                    mutations.bigrams.push(RowMutation::Delete((scheme, l, r)));
                } else {
                    let slot = BigramSlot { hits: nh, weight: w, orig_weight: w, last_tick: tick, updated_at: s.updated_at, write_gen: s.write_gen };
                    self.bigrams.insert((scheme, l, r), slot);
                    mutations.bigrams.push(RowMutation::Upsert((scheme, l, r), slot));
                }
            }
        }
        if !legacy_entities.is_empty() {
            legacy_entities.reverse();
            for ((rc, surf), (cd, wd)) in coalesce_rev(&legacy_entities, |e| (e.raw_code.clone(), e.surface.clone()), |e| (e.confirmations_delta, e.weight_delta), |a, e| *a = (a.0.saturating_add(e.confirmations_delta), a.1 + e.weight_delta)) {
                let Some(s) = self.get_personal_entity(&rc, &surf) else { continue };
                let (nc, w) = (s.confirmations.saturating_sub(cd), (decay_weight_by_ticks(s.weight, s.last_tick, tick, hl) - wd).clamp(0.0, MAX_ENTITY_WEIGHT));
                if nc == 0 || w <= 1e-9 {
                    self.remove_personal_entity(&rc, &surf);
                    mutations.entities.push(RowMutation::Delete((rc, surf)));
                } else {
                    let slot = PersonalEntitySlot { weight: w, orig_weight: w, confirmations: nc, last_tick: tick, updated_at: s.updated_at, write_gen: s.write_gen };
                    self.put_personal_entity(&rc, &surf, slot);
                    mutations.entities.push(RowMutation::Upsert((rc, surf), slot));
                }
            }
        }
        if !legacy_neg.is_empty() {
            legacy_neg.reverse();
            for ((rc, rej, pref), (cd, wd)) in coalesce_rev(
                &legacy_neg,
                |n| (n.raw_code.clone(), n.rejected_surface.clone(), n.preferred_surface.clone()),
                |n| (n.count_delta, n.weight_delta),
                |a, n| *a = (a.0.saturating_add(n.count_delta), a.1 + n.weight_delta),
            ) {
                let pair = (rej.clone(), pref.clone());
                let Some(s) = self.negative_feedback.get(&rc).and_then(|m| m.get(&pair)).copied() else { continue };
                neg_changed = true;
                let (nc, w) = (s.count.saturating_sub(cd), (decay_weight_by_ticks(s.weight, s.last_tick, tick, hl) - wd).clamp(0.0, 1_000.0));
                if nc == 0 || w <= 1e-9 {
                    if let Some(m) = self.negative_feedback.get_mut(&rc) {
                        m.remove(&pair);
                        if m.is_empty() { self.negative_feedback.remove(&rc); }
                    }
                    mutations.neg_feedback.push(RowMutation::Delete((rc, rej, pref)));
                } else {
                    let slot = NegFeedbackSlot { count: nc, weight: w, orig_weight: w, last_tick: tick, updated_at: s.updated_at, write_gen: s.write_gen };
                    if let Some(m) = self.negative_feedback.get_mut(&rc) { m.insert(pair, slot); }
                    mutations.neg_feedback.push(RowMutation::Upsert((rc, rej, pref), slot));
                }
            }
        }
        if neg_changed {
            self.rebuild_reject_tail_index();
        }
        mutations
    }

    pub(crate) fn apply_negative_feedback(&mut self, spans: &[(Option<char>, String, String)], tick: u64, ts: u64, hl: u64) -> (Vec<RevertSpanOp>, SqliteBatchMutations) {
        let mut undo_ops = Vec::new();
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
                let Some((eff_ts, write_gen)) = self.alloc_hlc(ts) else { continue };
                let prev_slot = self.get_habit(raw_code, ctx_opt, surface);
                let (op, ol, on, wd) = prev_slot.map_or((0, 0, 0, 0.0), |s| {
                    (s.pos_hits, s.locked_hits, s.neg_hits, decay_weight_by_ticks(s.weight, s.last_tick, tick, hl))
                });
                let base = if wd > 0.0 { (wd - 0.35).max(0.0) } else { wd };
                let cap = if ctx_opt.is_none() && ol == 0 { MAX_MODALITY_GLOBAL_DELTA } else { MAX_SPAN_DELTA };
                let w_new = (base + neg2_delta).clamp(MIN_SPAN_DELTA, cap);
                let ctx = ctx_str(ctx_opt);
                let new_pos = op.saturating_sub(1);
                let new_neg = on.saturating_add(2);
                let slot = HabitSlot { pos_hits: new_pos, locked_hits: ol, neg_hits: new_neg, weight: w_new, orig_weight: w_new, last_tick: tick, updated_at: eff_ts, write_gen };
                self.put_habit_slot(raw_code, &ctx, surface, slot);
                mutations.habits.push(RowMutation::Upsert((raw_code.clone(), ctx, surface.clone()), slot));
                mutations.hlc = Some((self.hlc_ts, self.causal_gen));
                undo_ops.push(RevertSpanOp {
                    raw_code: raw_code.clone(),
                    context_prev: ctx_opt,
                    surface: surface.clone(),
                    pos_delta: 0,
                    locked_delta: 0,
                    neg_delta: new_neg - on,
                    weight_delta: w_new - wd,
                    prev_slot,
                    cas_expected: Some(slot),
                    evicted: Vec::new(),
                });
            }
        }
        (undo_ops, mutations)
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
    ) -> Option<(RevertNegFeedbackOp, NegFeedbackSlot)> {
        if rc.is_empty()
            || rej.is_empty()
            || pref.is_empty()
            || rej == pref
            || (is_single_cjk_surface(rej) && is_single_cjk_surface(pref))
            || self.is_raw_code_surface_hidden(rc, pref)
        {
            return None;
        }
        let (eff_ts, write_gen) = self.alloc_hlc(ts)?;
        let key = (rej.to_string(), pref.to_string());
        let prev_slot = self.negative_feedback.get(rc).and_then(|m| m.get(&key)).copied();
        let (oc, wd) = prev_slot.map_or((0, 0.0), |s| (s.count, decay_weight_by_ticks(s.weight, s.last_tick, tick, hl)));
        let (nc, wn) = (oc.saturating_add(1), (wd + 1.0).min(1_000.0));
        let slot = NegFeedbackSlot { count: nc, weight: wn, orig_weight: wn, last_tick: tick, updated_at: eff_ts, write_gen };
        self.negative_feedback.entry(rc.to_string()).or_default().insert(key, slot);
        self.index_multichar_reject(rej);
        mutations.hlc = Some((self.hlc_ts, self.causal_gen));
        Some((
            RevertNegFeedbackOp {
                raw_code: rc.to_string(),
                rejected_surface: rej.to_string(),
                preferred_surface: pref.to_string(),
                weight_delta: wn - wd,
                count_delta: nc - oc,
                prev_slot,
                cas_expected: Some(slot),
            },
            slot,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_personal_entity(
        &mut self,
        rc: &str,
        surf: &str,
        jump_nats: Option<f64>,
        tick: u64,
        ts: u64,
        hl: u64,
        mutations: &mut SqliteBatchMutations,
    ) -> Option<(RevertEntityOp, PersonalEntitySlot)> {
        self.apply_personal_entity_capped(rc, surf, jump_nats, None, tick, ts, hl, mutations)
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
    ) -> Option<(RevertEntityOp, PersonalEntitySlot)> {
        if !is_valid_personal_entity(rc, surf) || self.is_raw_code_surface_hidden(rc, surf) { return None; }
        let (eff_ts, write_gen) = self.alloc_hlc(ts)?;
        let jump = jump_nats.filter(|g| g.is_finite() && *g > 0.0).map_or(0.0, |g| g.clamp(0.8, 5.5));
        let max_delta = delta_cap.unwrap_or(MAX_ENTITY_WEIGHT).min(MAX_ENTITY_WEIGHT);
        let delta_w = (STANDARD_ENTITY_DELTA_NATS + jump).min(max_delta);
        let prev_slot = self.get_personal_entity(rc, surf);
        let (oc, wd) = prev_slot.map_or((0, 0.0), |s| (s.confirmations, decay_weight_by_ticks(s.weight, s.last_tick, tick, hl)));
        let (nc, wn) = (oc.saturating_add(1), (wd + delta_w).clamp(0.0, MAX_ENTITY_WEIGHT));
        let slot = PersonalEntitySlot { weight: wn, orig_weight: wn, confirmations: nc, last_tick: tick, updated_at: eff_ts, write_gen };
        self.put_personal_entity(rc, surf, slot);
        mutations.hlc = Some((self.hlc_ts, self.causal_gen));
        let displaced_draft = self.remove_draft_phrase(rc, surf).map(|removed| {
            mutations.drafts.push(RowMutation::Delete((rc.to_string(), surf.to_string())));
            removed
        }).filter(|d| d.hits > 0 && tick.saturating_sub(d.last_tick) <= DRAFT_TTL_TICKS);
        Some((
            RevertEntityOp {
                raw_code: rc.to_string(),
                surface: surf.to_string(),
                weight_delta: wn - wd,
                confirmations_delta: nc - oc,
                prev_slot,
                cas_expected: Some(slot),
                displaced_draft,
            },
            slot,
        ))
    }

    pub(crate) fn forget_habit_for_scheme(
        &mut self,
        query: &str,
        scheme: Option<InputScheme>,
        forgotten_at: u64,
        tomb_reset_floor: u64,
        hlc_ts: u64,
        causal_gen: u64,
    ) -> usize {
        let mut deleted = forget_code_surf_map(&mut self.global_habits, query, scheme);
        self.ctx_habits.retain(|_, by_code| {
            deleted += forget_code_surf_map(by_code, query, scheme);
            !by_code.is_empty()
        });
        self.negative_feedback.retain(|rc, by_pair| {
            if forget_scheme_raw_match(rc, query, scheme) {
                deleted += by_pair.len();
                return false;
            }
            if forget_scheme_surface_scope(rc, scheme) {
                by_pair.retain(|(rej, pref), _| {
                    let m = rej == query || pref == query;
                    deleted += usize::from(m);
                    !m
                });
            }
            !by_pair.is_empty()
        });
        deleted += forget_code_surf_map(&mut self.personal_entities, query, scheme);
        deleted += forget_code_surf_map(&mut self.draft_phrases, query, scheme);
        if let ForgetBigramTarget::SingleCjk(c) = forget_bigram_target(query) {
            self.draft_phrases.retain(|rc, by_surf| {
                if !forget_scheme_surface_scope(rc, scheme) {
                    return true;
                }
                let before = by_surf.len();
                by_surf.retain(|surf, _| !surf.contains(c));
                deleted += before - by_surf.len();
                !by_surf.is_empty()
            });
        }
        match forget_bigram_target(query) {
            ForgetBigramTarget::None => {}
            ForgetBigramTarget::SingleCjk(c) => {
                let before = self.bigrams.len();
                self.bigrams.retain(|&(sc, l, r), _| {
                    let in_scope = scheme.is_none_or(|target| sc == target);
                    !(in_scope && (l == c || r == c))
                });
                deleted += before - self.bigrams.len();
            }
            ForgetBigramTarget::Pairs(pairs) => {
                let before = self.bigrams.len();
                self.bigrams.retain(|&(sc, l, r), _| {
                    let in_scope = scheme.is_none_or(|target| sc == target);
                    !(in_scope && pairs.contains(&(l, r)))
                });
                deleted += before - self.bigrams.len();
            }
        }
        self.hlc_observe(forgotten_at, tomb_reset_floor);
        self.hlc_observe(hlc_ts, causal_gen);
        let key = (query.to_string(), scheme);
        self.forget_tombstones
            .entry(key)
            .and_modify(|t| {
                let (e, g) = floor_max(t.forgotten_at_secs, t.reset_floor, forgotten_at, tomb_reset_floor);
                t.forgotten_at_secs = e;
                t.reset_floor = g;
            })
            .or_insert_with(|| UserSyncForgetTombstone {
                query: query.to_string(),
                scheme,
                forgotten_at_secs: forgotten_at,
                reset_floor: tomb_reset_floor,
            });
        self.invalidate_all_top_k_cache();
        self.rebuild_reject_tail_index();
        self.rebuild_rescue_indexes();
        deleted
    }

    pub(crate) fn clear_all_habits(&mut self, cleared_at: u64, reset_floor: u64, hlc_ts: u64, causal_gen: u64, clear_phrases: bool, clear_notebook: bool) {
        self.global_habits.clear();
        self.ctx_habits.clear();
        self.ctx_prevs_by_code.clear();
        self.invalidate_all_top_k_cache();
        self.bigrams.clear();
        self.negative_feedback.clear();
        self.reject_tail_max_len.clear();
        self.personal_entities.clear();
        self.entity_codes_by_prefix.clear();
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

    pub(crate) fn clear_scheme_habits(
        &mut self,
        scheme: InputScheme,
        cleared_at: u64,
        scheme_reset_floor: u64,
        hlc_ts: u64,
        causal_gen: u64,
        clear_inline_phrases: bool,
    ) -> usize {
        let mut removed = 0usize;
        self.global_habits.retain(|rc, m| {
            if forget_scheme_surface_scope(rc, Some(scheme)) {
                removed += m.len();
                false
            } else {
                true
            }
        });
        self.ctx_habits.retain(|_, by_code| {
            by_code.retain(|rc, m| {
                if forget_scheme_surface_scope(rc, Some(scheme)) {
                    removed += m.len();
                    false
                } else {
                    true
                }
            });
            !by_code.is_empty()
        });
        let bg_before = self.bigrams.len();
        self.bigrams.retain(|&(sc, _, _), _| sc != scheme);
        removed += bg_before - self.bigrams.len();
        self.negative_feedback.retain(|rc, m| {
            if forget_scheme_surface_scope(rc, Some(scheme)) {
                removed += m.len();
                false
            } else {
                true
            }
        });
        self.personal_entities.retain(|rc, m| {
            if forget_scheme_surface_scope(rc, Some(scheme)) {
                removed += m.len();
                false
            } else {
                true
            }
        });
        self.draft_phrases.retain(|rc, m| {
            if forget_scheme_surface_scope(rc, Some(scheme)) {
                removed += m.len();
                false
            } else {
                true
            }
        });
        if clear_inline_phrases {
            let before = self.phrases.len();
            self.phrases.retain(|p| {
                p.code.starts_with('/')
                    || p.code.starts_with(';')
                    || !forget_scheme_surface_scope(&p.code, Some(scheme))
            });
            removed += before.saturating_sub(self.phrases.len());
            self.rebuild_inline_phrases();
        }
        self.hlc_observe(cleared_at, scheme_reset_floor);
        self.hlc_observe(hlc_ts, causal_gen);
        let eff_floor = self
            .scheme_floors
            .entry(scheme)
            .and_modify(|sf| {
                let (e, g) = floor_max(sf.cleared_before_epoch, sf.reset_floor, cleared_at, scheme_reset_floor);
                sf.cleared_before_epoch = e;
                sf.reset_floor = g;
            })
            .or_insert(UserSyncSchemeFloor {
                scheme,
                cleared_before_epoch: cleared_at,
                reset_floor: scheme_reset_floor,
            })
            .clone();
        self.forget_tombstones.retain(|_, t| {
            !(t.scheme == Some(scheme)
                && floor_dominated_by(t.forgotten_at_secs, t.reset_floor, eff_floor.cleared_before_epoch, eff_floor.reset_floor))
        });
        self.invalidate_all_top_k_cache();
        self.rebuild_reject_tail_index();
        self.rebuild_rescue_indexes();
        removed
    }

    pub(crate) fn export_sync_snapshot(&self, tick: u64, now_secs: u64, hl: u64) -> UserSyncSnapshot {
        let mut habits = Vec::with_capacity(self.total_habit_count());
        self.for_each_habit(|rc, ctx, surf, s| {
            let d = decay_weight_by_ticks(s.weight, s.last_tick, tick, hl);
            if d.abs() > 1e-9 {
                habits.push(UserSyncHabit {
                    raw_code: rc.to_string(), context_prev: ctx.to_string(), surface: surf.to_string(),
                    pos_hits: s.pos_hits, locked_hits: s.locked_hits, neg_hits: s.neg_hits, updated_at: s.updated_at, effective_weight: Some(d), write_gen: s.write_gen, orig_weight: Some(s.orig_weight),
                });
            }
        });
        habits.sort_by(|a, b| a.raw_code.cmp(&b.raw_code).then_with(|| a.context_prev.cmp(&b.context_prev)).then_with(|| a.surface.cmp(&b.surface)));

        let mut bigrams: Vec<_> = self.bigrams.iter().filter_map(|(&(scheme, l, r), s)| {
            let d = decay_weight_by_ticks(s.weight, s.last_tick, tick, hl);
            (d > 1e-9).then(|| UserSyncBigram { scheme, left_char: l.to_string(), right_char: r.to_string(), hits: s.hits, updated_at: s.updated_at, effective_weight: Some(d), write_gen: s.write_gen, orig_weight: Some(s.orig_weight) })
        }).collect();
        bigrams.sort_by(|a, b| a.scheme.as_str().cmp(b.scheme.as_str()).then_with(|| a.left_char.cmp(&b.left_char)).then_with(|| a.right_char.cmp(&b.right_char)));

        let mut negative_feedback = Vec::new();
        for (rc, by_pair) in &self.negative_feedback {
            for ((rej, pref), s) in by_pair {
                let d = decay_weight_by_ticks(s.weight, s.last_tick, tick, hl);
                if d > 1e-9 {
                    negative_feedback.push(UserSyncNegativeFeedback {
                        raw_code: rc.clone(), rejected_surface: rej.clone(), preferred_surface: pref.clone(), count: s.count, updated_at: s.updated_at, effective_weight: Some(d), write_gen: s.write_gen, orig_weight: Some(s.orig_weight),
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
                    personal_entities.push(UserSyncPersonalEntity { raw_code: rc.clone(), surface: surf.clone(), effective_weight: d, confirmations: s.confirmations, updated_at: s.updated_at, write_gen: s.write_gen, orig_weight: Some(s.orig_weight) });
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
        candidate_overrides.sort_by(|a, b| {
            a.scheme_code
                .cmp(&b.scheme_code)
                .then_with(|| a.surface.cmp(&b.surface))
        });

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

    pub(crate) fn plan_import_sync_snapshot(&self, snapshot: &UserSyncSnapshot, tick: u64, _hl: u64) -> SyncImportPlan {
        // R-B1 + B2: Legacy v1/v2 snapshots (`046a878`) had NO per-row `write_gen` (so rows import
        // with `write_gen = 0`), while scheme clears and forgets wrote `(T+1, reset_floor)` and
        // same-second post-clear writes received `updated_at = T+1`. Normalize ALL legacy floor
        // counters (`reset_floor`, `scheme_floors.reset_floor`, `forget_tombstones.reset_floor`)
        // to `0` (exact original epoch-only semantics `updated_at < floor_epoch`), while folding
        // all observed timestamps & legacy counters into durable HLC `(effective_hlc_ts, effective_causal_gen)`.
        let is_legacy = snapshot.version < MIN_CAUSAL_SYNC_VERSION;
        let incoming_global_reset_floor = if is_legacy { 0 } else { snapshot.reset_floor };
        let (effective_cleared, effective_reset_floor) = floor_max(
            self.cleared_before_epoch,
            self.reset_floor,
            snapshot.cleared_before_epoch,
            incoming_global_reset_floor,
        );
        let mut hlc = (self.hlc_ts, self.causal_gen);
        let mut legacy_max_gen = 0u64;
        let obs = |hlc: &mut (u64, u64), t: u64, g: u64| {
            let p = (t.min(MAX_PERSISTENT_U64), g.min(MAX_PERSISTENT_U64));
            if p > *hlc {
                *hlc = p;
            }
        };
        obs(&mut hlc, effective_cleared, effective_reset_floor);
        obs(&mut hlc, snapshot.cleared_before_epoch, snapshot.reset_floor);
        if is_legacy {
            legacy_max_gen = legacy_max_gen.max(snapshot.reset_floor.min(MAX_PERSISTENT_U64));
        }

        let mut scheme_floors = self.scheme_floors.clone();
        for sf in &snapshot.scheme_floors {
            obs(&mut hlc, sf.cleared_before_epoch, sf.reset_floor);
            if is_legacy {
                legacy_max_gen = legacy_max_gen.max(sf.reset_floor.min(MAX_PERSISTENT_U64));
            }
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
            if ft.query.is_empty() {
                continue;
            }
            obs(&mut hlc, ft.forgotten_at_secs, ft.reset_floor);
            if is_legacy {
                legacy_max_gen = legacy_max_gen.max(ft.reset_floor.min(MAX_PERSISTENT_U64));
            }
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
            if let Some(sc) = t.scheme {
                if scheme_floors.get(&sc).is_some_and(|sf| {
                    floor_dominated_by(t.forgotten_at_secs, t.reset_floor, sf.cleared_before_epoch, sf.reset_floor)
                }) {
                    return false;
                }
            }
            true
        });

        for h in &snapshot.habits { obs(&mut hlc, h.updated_at, h.write_gen); }
        for b in &snapshot.bigrams { obs(&mut hlc, b.updated_at, b.write_gen); }
        for nf in &snapshot.negative_feedback { obs(&mut hlc, nf.updated_at, nf.write_gen); }
        for ent in &snapshot.personal_entities { obs(&mut hlc, ent.updated_at, ent.write_gen); }
        for ov in &snapshot.candidate_overrides { obs(&mut hlc, ov.updated_at, ov.write_gen); }
        if hlc.0 < MAX_PERSISTENT_U64 && legacy_max_gen > hlc.1 {
            hlc.1 = legacy_max_gen;
        }

        let mut plan = SyncImportPlan {
            effective_cleared,
            effective_reset_floor,
            effective_hlc_ts: hlc.0,
            effective_causal_gen: hlc.1,
            ..SyncImportPlan::default()
        };

        // 0. Merge `candidate_overrides` (Pin / Hide / deletion tombstones) FIRST via causal LWW
        //    on canonical Simplified surfaces so Traditional peer snapshots resolve to the exact
        //    same key and enforce Hide-never-resurrect across all tables below.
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
            let existing = merged_overrides
                .get(&ov.scheme_code)
                .and_then(|m| m.get(&canon_surf))
                .copied();
            if let Some(winner) = crdt_join_candidate_override(existing, incoming) {
                merged_overrides
                    .entry(ov.scheme_code.clone())
                    .or_default()
                    .insert(canon_surf.clone(), winner);
                plan.mutations
                    .overrides
                    .push(RowMutation::Upsert((ov.scheme_code.clone(), canon_surf), winner));
                plan.candidate_overrides_merged += 1;
            }
        }

        // 1. Emit Deletes for any existing local rows suppressed by the merged tombstones/floors or active Hides.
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

        // 2. Merge incoming rows losslessly without destructive fanout truncation (M3/M7: the Top-10
        //    fanout bound is enforced via a cached deterministic scoring view in `is_in_top_k_habits`,
        //    guaranteeing commutative/associative convergence across arbitrary import orders).
        //    Near-zero-weight rows are uniformly skipped BEFORE CRDT join across all 4 tables (M3),
        //    matching `export_sync_snapshot` so import order is never observable.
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
            let imp_orig = h.orig_weight.unwrap_or(raw_w);
            let bucket_key = (h.raw_code.clone(), ctx_opt);
            let existing = staged_habits_by_bucket
                .get(&bucket_key)
                .and_then(|m| m.get(&h.surface))
                .copied()
                .or_else(|| {
                    self.get_habit(&h.raw_code, ctx_opt, &h.surface)
                        .filter(|s| !is_suppressed_by_tombstones(&h.raw_code, &h.surface, None, s.write_gen, s.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones))
                });
            let Some(slot) = crdt_join_signed_habit(existing, raw_w, imp_orig, h.pos_hits, h.locked_hits, h.neg_hits, h.updated_at, h.write_gen, &h.context_prev, tick) else {
                continue;
            };
            staged_habits_by_bucket
                .entry(bucket_key)
                .or_default()
                .insert(h.surface.clone(), slot);
            plan.mutations.habits.push(RowMutation::Upsert((h.raw_code.clone(), h.context_prev.clone(), h.surface.clone()), slot));
            plan.habits_merged += 1;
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
            let imp_orig = b.orig_weight.unwrap_or(imp_w);
            let existing = staged_bigrams.get(&(scheme, l, r)).copied().or_else(|| {
                self.bigrams
                    .get(&(scheme, l, r))
                    .copied()
                    .filter(|s| !is_bigram_suppressed_by_tombstones(scheme, l, r, s.write_gen, s.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones))
            });
            let Some((mw, morig, mhits, mu, mgen)) = crdt_join_nonneg(existing.map(|s| (s.weight, s.orig_weight, s.hits, s.last_tick, s.updated_at, s.write_gen)), imp_w, imp_orig, b.hits, b.updated_at, b.write_gen, MAX_BIGRAM_BONUS) else {
                continue;
            };
            let slot = BigramSlot { hits: mhits, weight: mw, orig_weight: morig, last_tick: tick, updated_at: mu, write_gen: mgen };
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
            let imp_orig = nf.orig_weight.unwrap_or(imp_w);
            let key = (nf.raw_code.clone(), nf.rejected_surface.clone(), nf.preferred_surface.clone());
            let existing = staged_neg.get(&key).copied().or_else(|| {
                self.negative_feedback
                    .get(&nf.raw_code)
                    .and_then(|m| m.get(&(nf.rejected_surface.clone(), nf.preferred_surface.clone())))
                    .copied()
                    .filter(|s| !is_suppressed_by_tombstones(&nf.raw_code, &nf.rejected_surface, Some(nf.preferred_surface.as_str()), s.write_gen, s.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones))
            });
            let Some((mw, morig, mcnt, mu, mgen)) = crdt_join_nonneg(existing.map(|s| (s.weight, s.orig_weight, s.count, s.last_tick, s.updated_at, s.write_gen)), imp_w, imp_orig, nf.count, nf.updated_at, nf.write_gen, 1_000.0) else {
                continue;
            };
            let slot = NegFeedbackSlot { count: mcnt, weight: mw, orig_weight: morig, last_tick: tick, updated_at: mu, write_gen: mgen };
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
            let imp_orig = ent.orig_weight.unwrap_or(imp_w);
            let key = (ent.raw_code.clone(), ent.surface.clone());
            let existing = staged_ent.get(&key).copied().or_else(|| {
                self.get_personal_entity(&ent.raw_code, &ent.surface)
                    .filter(|s| !is_suppressed_by_tombstones(&ent.raw_code, &ent.surface, None, s.write_gen, s.updated_at, effective_cleared, effective_reset_floor, &scheme_floors, &forget_tombstones))
            });
            let Some((mw, morig, mconf, mu, mgen)) = crdt_join_nonneg(existing.map(|s| (s.weight, s.orig_weight, s.confirmations, s.last_tick, s.updated_at, s.write_gen)), imp_w, imp_orig, ent.confirmations, ent.updated_at, ent.write_gen, MAX_ENTITY_WEIGHT) else {
                continue;
            };
            let slot = PersonalEntitySlot { weight: mw, orig_weight: morig, confirmations: mconf, last_tick: tick, updated_at: mu, write_gen: mgen };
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
        plan.mutations.hlc = Some((hlc.0, hlc.1));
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

        for m in plan.mutations.habits {
            match m {
                RowMutation::Delete((rc, ctx, surf)) => {
                    if let Some(ctx_opt) = parse_context_prev(&ctx) {
                        self.remove_habit(&rc, ctx_opt, &surf);
                    }
                }
                RowMutation::Upsert((rc, ctx, surf), slot) => {
                    self.put_habit_slot(&rc, &ctx, &surf, slot);
                }
            }
        }
        for m in plan.mutations.bigrams {
            match m {
                RowMutation::Delete(k) => { self.bigrams.remove(&k); }
                RowMutation::Upsert(k, slot) => { self.bigrams.insert(k, slot); }
            }
        }
        for m in plan.mutations.neg_feedback {
            match m {
                RowMutation::Delete((rc, rej, pref)) => {
                    if let Some(by_pair) = self.negative_feedback.get_mut(&rc) {
                        by_pair.remove(&(rej, pref));
                        if by_pair.is_empty() { self.negative_feedback.remove(&rc); }
                    }
                }
                RowMutation::Upsert((rc, rej, pref), slot) => {
                    self.negative_feedback.entry(rc).or_default().insert((rej, pref), slot);
                }
            }
        }
        for m in plan.mutations.entities {
            match m {
                RowMutation::Delete((rc, surf)) => { self.remove_personal_entity(&rc, &surf); }
                RowMutation::Upsert((rc, surf), slot) => {
                    self.remove_draft_phrase(&rc, &surf);
                    self.put_personal_entity(&rc, &surf, slot);
                }
            }
        }
        for m in plan.mutations.drafts {
            match m {
                RowMutation::Delete((rc, surf)) => { self.remove_draft_phrase(&rc, &surf); }
                RowMutation::Upsert((rc, surf), slot) => {
                    self.draft_phrases.entry(rc).or_default().insert(surf, slot);
                }
            }
        }
        for m in plan.mutations.overrides {
            match m {
                RowMutation::Delete((sc, surf)) => {
                    if let Some(by_surf) = self.candidate_overrides.get_mut(&sc) {
                        by_surf.remove(&surf);
                        if by_surf.is_empty() {
                            self.candidate_overrides.remove(&sc);
                        }
                    }
                }
                RowMutation::Upsert((sc, surf), slot) => {
                    self.put_candidate_override(&sc, &surf, slot);
                }
            }
        }
        self.rebuild_reject_tail_index();
        self.rebuild_rescue_indexes();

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
        // M3/M7: Report the cached bounded Top-10 active scoring view per `(raw_code, context_prev)`
        // bucket without O(N^2) rescanning on skewed buckets.
        let mut all_habits = Vec::new();
        let mut push_bucket = |rc: &str, ctx: &str, ctx_opt: Option<char>, by_surf: &HashMap<String, HabitSlot>| {
            if by_surf.len() <= MAX_HABIT_FANOUT_PER_CTX {
                for (surf, s) in by_surf {
                    all_habits.push(UserHabitEntry {
                        raw_code: rc.to_string(),
                        context_prev: ctx.to_string(),
                        surface: surf.clone(),
                        pos_hits: s.pos_hits,
                        locked_hits: s.locked_hits,
                        neg_hits: s.neg_hits,
                        net_delta: decay_weight_by_ticks(s.weight, s.last_tick, tick, hl),
                        updated_at: s.updated_at,
                    });
                }
            } else {
                for surf in self.top_k_surfaces(rc, ctx_opt, by_surf, tick, hl) {
                    if let Some(s) = by_surf.get(&surf) {
                        all_habits.push(UserHabitEntry {
                            raw_code: rc.to_string(),
                            context_prev: ctx.to_string(),
                            surface: surf,
                            pos_hits: s.pos_hits,
                            locked_hits: s.locked_hits,
                            neg_hits: s.neg_hits,
                            net_delta: decay_weight_by_ticks(s.weight, s.last_tick, tick, hl),
                            updated_at: s.updated_at,
                        });
                    }
                }
            }
        };
        for (rc, by_surf) in &self.global_habits {
            push_bucket(rc, "", None, by_surf);
        }
        let mut ctx_buf = [0u8; 4];
        for (&ch, by_code) in &self.ctx_habits {
            let ctx = ch.encode_utf8(&mut ctx_buf);
            for (rc, by_surf) in by_code {
                push_bucket(rc, ctx, Some(ch), by_surf);
            }
        }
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
    has_candidate_overrides: AtomicBool,
    has_global_mohu_hides: AtomicBool,
}

impl UserStore {
    pub fn open(db_path: &Path) -> Result<Self, String> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let o = store::SqliteBackend::open(db_path)?;
            let has_mc = !o.cache.reject_tail_max_len.is_empty();
            let has_ls = o.cache.has_any_learning_state();
            let has_ov = o.cache.active_override_count() > 0;
            let has_gmh = o.cache.has_active_global_mohu_hides();
            Ok(Self {
                db_path: o.db_path, wal_enabled: o.wal_enabled, sqlite: Some(o.backend),
                write_order: Mutex::new(()), cache: RwLock::new(o.cache),
                revision: AtomicU64::new(1), override_revision: AtomicU64::new(1), commit_tick: AtomicU64::new(o.initial_tick),
                has_multichar_rejects: AtomicBool::new(has_mc),
                has_learning_state: AtomicBool::new(has_ls),
                has_candidate_overrides: AtomicBool::new(has_ov),
                has_global_mohu_hides: AtomicBool::new(has_gmh),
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
            let has_ov = o.cache.active_override_count() > 0;
            let has_gmh = o.cache.has_active_global_mohu_hides();
            Ok(Self {
                db_path: o.db_path, wal_enabled: o.wal_enabled, sqlite: Some(o.backend),
                write_order: Mutex::new(()), cache: RwLock::new(o.cache),
                revision: AtomicU64::new(1), override_revision: AtomicU64::new(1), commit_tick: AtomicU64::new(o.initial_tick),
                has_multichar_rejects: AtomicBool::new(has_mc),
                has_learning_state: AtomicBool::new(has_ls),
                has_candidate_overrides: AtomicBool::new(has_ov),
                has_global_mohu_hides: AtomicBool::new(has_gmh),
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
                has_candidate_overrides: AtomicBool::new(false),
                has_global_mohu_hides: AtomicBool::new(false),
            })
        }
    }

    #[inline]
    fn sync_cache_flags(&self, cache: &HotCache) {
        self.has_multichar_rejects
            .store(!cache.reject_tail_max_len.is_empty(), Ordering::Release);
        self.has_learning_state
            .store(cache.has_any_learning_state(), Ordering::Release);
        self.has_candidate_overrides
            .store(cache.active_override_count() > 0, Ordering::Release);
        self.has_global_mohu_hides
            .store(cache.has_active_global_mohu_hides(), Ordering::Release);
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
    pub fn has_global_mohu_hides(&self) -> bool {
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

    pub fn active_global_mohu_hides(&self) -> Vec<String> {
        if !self.has_global_mohu_hides() {
            return Vec::new();
        }
        self.cache.read().unwrap_or_else(|p| p.into_inner()).active_global_mohu_hides()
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

    /// Pin canonical Simplified `surface` at 1-based `pin_slot` (`1..=20`) for `(scheme, code)`.
    pub fn pin_candidate_at(
        &self,
        scheme: InputScheme,
        code: &str,
        surface: &str,
        pin_slot: u8,
    ) -> Result<CandidateOverrideEntry, String> {
        let surf_owned = traditional_to_simplified(surface.trim());
        let surf = surf_owned.as_str();
        if surf.is_empty() || surf.chars().count() > 64 {
            return Err("Pinned surface must be 1..=64 characters".to_string());
        }
        if !(1..=MAX_PIN_SLOT).contains(&pin_slot) {
            return Err(format!("pin_slot must be in 1..={MAX_PIN_SLOT} (got {pin_slot})"));
        }
        let (scheme_code, bare, _) = normalize_override_scheme_code(scheme, Some(code), false)?;
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let (eff_ts, write_gen) = {
            let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
            cache
                .preview_next_hlc(now_unix_secs())
                .ok_or_else(|| "HLC clock exhausted at (i64::MAX, i64::MAX)".to_string())?
        };
        let slot = CandidateOverrideSlot {
            op_kind: CANDIDATE_OVERRIDE_OP_PIN,
            pin_slot,
            updated_at: eff_ts,
            write_gen,
        };
        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let mut effective_updated_at = eff_ts;
        #[cfg(not(target_arch = "wasm32"))]
        let mut db_outcome: Option<store::UpsertCandidateOverrideOutcome> = None;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite {
            sq.flush_locked()?;
            let out = sq.call_sync(|reply| store::WriteCmd::UpsertCandidateOverride {
                scheme_code: scheme_code.clone(),
                surface: surf.to_string(),
                slot,
                expected_op_kind: None,
                hlc_ts: eff_ts,
                causal_gen: write_gen,
                reply,
            })?;
            effective_updated_at = out.effective_updated_at;
            db_outcome = Some(out);
        }
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(out) = db_outcome {
            self.commit_tick.fetch_max(out.persisted_commit_tick, Ordering::AcqRel);
            *cache = *out.persisted_cache;
        } else {
            cache.hlc_observe(eff_ts, write_gen);
            cache.put_candidate_override(&scheme_code, surf, slot);
        }
        #[cfg(target_arch = "wasm32")]
        {
            cache.hlc_observe(eff_ts, write_gen);
            cache.put_candidate_override(&scheme_code, surf, slot);
        }
        self.sync_cache_flags(&cache);
        drop(cache);
        self.override_revision.fetch_add(1, Ordering::AcqRel);
        self.revision.fetch_add(1, Ordering::AcqRel);
        Ok(CandidateOverrideEntry {
            scheme,
            code: bare,
            surface: surf.to_string(),
            kind: CandidateOverrideKind::Pin,
            pin_slot,
            updated_at: effective_updated_at,
        })
    }

    /// Remove an active `Pin` override for `(scheme, code, surface)`, recording a sync tombstone.
    pub fn unpin_candidate(
        &self,
        scheme: InputScheme,
        code: &str,
        surface: &str,
    ) -> Result<bool, String> {
        let surf_owned = traditional_to_simplified(surface.trim());
        let surf = surf_owned.as_str();
        if surf.is_empty() {
            return Ok(false);
        }
        let (scheme_code, _, _) = normalize_override_scheme_code(scheme, Some(code), false)?;
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let (eff_ts, write_gen, exposes_wildcard_hide) = {
            let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
            if !cache
                .get_candidate_override(&scheme_code, surf)
                .is_some_and(|s| s.op_kind == CANDIDATE_OVERRIDE_OP_PIN)
            {
                return Ok(false);
            }
            let exposes_wildcard = scheme == InputScheme::MohuZrm
                && surf.chars().count() >= 2
                && cache
                    .get_candidate_override(MOHU_ZRM_GLOBAL_HIDE_KEY, surf)
                    .is_some_and(|s| s.op_kind == CANDIDATE_OVERRIDE_OP_HIDE);
            let (ts, gen) = cache
                .preview_next_hlc(now_unix_secs())
                .ok_or_else(|| "HLC clock exhausted at (i64::MAX, i64::MAX)".to_string())?;
            (ts, gen, exposes_wildcard)
        };
        let slot = CandidateOverrideSlot {
            op_kind: CANDIDATE_OVERRIDE_OP_TOMBSTONE,
            pin_slot: 0,
            updated_at: eff_ts,
            write_gen,
        };
        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let mut applied = true;
        #[cfg(not(target_arch = "wasm32"))]
        let mut db_outcome: Option<store::UpsertCandidateOverrideOutcome> = None;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite {
            sq.flush_locked()?;
            let out = sq.call_sync(|reply| store::WriteCmd::UpsertCandidateOverride {
                scheme_code: scheme_code.clone(),
                surface: surf.to_string(),
                slot,
                expected_op_kind: Some(CANDIDATE_OVERRIDE_OP_PIN),
                hlc_ts: eff_ts,
                causal_gen: write_gen,
                reply,
            })?;
            applied = out.applied;
            db_outcome = Some(out);
        }
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(out) = db_outcome {
            // Replace HotCache & advance local commit clock monotonically from the authoritative
            // serialized IMMEDIATE transaction snapshot (R6-#1, R6-#2, R7-#1, R7-#2, R8-#2).
            self.commit_tick.fetch_max(out.persisted_commit_tick, Ordering::AcqRel);
            *cache = *out.persisted_cache;
        } else {
            cache.hlc_observe(eff_ts, write_gen);
            cache.put_candidate_override(&scheme_code, surf, slot);
            if exposes_wildcard_hide {
                cache.purge_learning_for_hidden(&scheme_code, surf);
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            cache.hlc_observe(eff_ts, write_gen);
            cache.put_candidate_override(&scheme_code, surf, slot);
            if exposes_wildcard_hide {
                cache.purge_learning_for_hidden(&scheme_code, surf);
            }
        }
        self.sync_cache_flags(&cache);
        drop(cache);
        self.override_revision.fetch_add(1, Ordering::AcqRel);
        self.revision.fetch_add(1, Ordering::AcqRel);
        Ok(applied)
    }

    /// Hide canonical Simplified `surface` for `(scheme, code)` (or globally for `MohuZrm` multi-char
    /// phrases when `code` is `None`, `Some("")`, or `Some("*")`). Purges residual learned rows.
    pub fn hide_candidate(
        &self,
        scheme: InputScheme,
        code: Option<&str>,
        surface: &str,
    ) -> Result<CandidateOverrideEntry, String> {
        let surf_owned = traditional_to_simplified(surface.trim());
        let surf = surf_owned.as_str();
        if surf.is_empty() || surf.chars().count() > 64 {
            return Err("Hidden surface must be 1..=64 characters".to_string());
        }
        let (scheme_code, bare, is_wildcard) = normalize_override_scheme_code(scheme, code, true)?;
        if is_wildcard && surf.chars().count() < 2 {
            return Err("Global wildcard Hide ('*') is forbidden for single characters".to_string());
        }
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let (eff_ts, write_gen) = {
            let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
            cache
                .preview_next_hlc(now_unix_secs())
                .ok_or_else(|| "HLC clock exhausted at (i64::MAX, i64::MAX)".to_string())?
        };
        let slot = CandidateOverrideSlot {
            op_kind: CANDIDATE_OVERRIDE_OP_HIDE,
            pin_slot: 0,
            updated_at: eff_ts,
            write_gen,
        };
        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let mut effective_updated_at = eff_ts;
        #[cfg(not(target_arch = "wasm32"))]
        let mut db_outcome: Option<store::UpsertCandidateOverrideOutcome> = None;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite {
            sq.flush_locked()?;
            let out = sq.call_sync(|reply| store::WriteCmd::UpsertCandidateOverride {
                scheme_code: scheme_code.clone(),
                surface: surf.to_string(),
                slot,
                expected_op_kind: None,
                hlc_ts: eff_ts,
                causal_gen: write_gen,
                reply,
            })?;
            effective_updated_at = out.effective_updated_at;
            db_outcome = Some(out);
        }
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(out) = db_outcome {
            self.commit_tick.fetch_max(out.persisted_commit_tick, Ordering::AcqRel);
            *cache = *out.persisted_cache;
        } else {
            cache.hlc_observe(eff_ts, write_gen);
            cache.put_candidate_override(&scheme_code, surf, slot);
            cache.purge_learning_for_hidden(&scheme_code, surf);
        }
        #[cfg(target_arch = "wasm32")]
        {
            cache.hlc_observe(eff_ts, write_gen);
            cache.put_candidate_override(&scheme_code, surf, slot);
            cache.purge_learning_for_hidden(&scheme_code, surf);
        }
        self.sync_cache_flags(&cache);
        drop(cache);
        self.override_revision.fetch_add(1, Ordering::AcqRel);
        self.revision.fetch_add(1, Ordering::AcqRel);
        Ok(CandidateOverrideEntry {
            scheme,
            code: bare,
            surface: surf.to_string(),
            kind: CandidateOverrideKind::Hide,
            pin_slot: 0,
            updated_at: effective_updated_at,
        })
    }

    /// Remove an active `Hide` override for `(scheme, code, surface)`, recording a sync tombstone.
    pub fn unhide_candidate(
        &self,
        scheme: InputScheme,
        code: Option<&str>,
        surface: &str,
    ) -> Result<bool, String> {
        let surf_owned = traditional_to_simplified(surface.trim());
        let surf = surf_owned.as_str();
        if surf.is_empty() {
            return Ok(false);
        }
        let (scheme_code, _, is_wildcard) = normalize_override_scheme_code(scheme, code, true)?;
        if is_wildcard && surf.chars().count() < 2 {
            return Err("Global wildcard Hide ('*') is forbidden for single characters".to_string());
        }
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let (eff_ts, write_gen) = {
            let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
            if !cache
                .get_candidate_override(&scheme_code, surf)
                .is_some_and(|s| s.op_kind == CANDIDATE_OVERRIDE_OP_HIDE)
            {
                return Ok(false);
            }
            cache
                .preview_next_hlc(now_unix_secs())
                .ok_or_else(|| "HLC clock exhausted at (i64::MAX, i64::MAX)".to_string())?
        };
        let slot = CandidateOverrideSlot {
            op_kind: CANDIDATE_OVERRIDE_OP_TOMBSTONE,
            pin_slot: 0,
            updated_at: eff_ts,
            write_gen,
        };
        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let mut applied = true;
        #[cfg(not(target_arch = "wasm32"))]
        let mut db_outcome: Option<store::UpsertCandidateOverrideOutcome> = None;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite {
            sq.flush_locked()?;
            let out = sq.call_sync(|reply| store::WriteCmd::UpsertCandidateOverride {
                scheme_code: scheme_code.clone(),
                surface: surf.to_string(),
                slot,
                expected_op_kind: Some(CANDIDATE_OVERRIDE_OP_HIDE),
                hlc_ts: eff_ts,
                causal_gen: write_gen,
                reply,
            })?;
            applied = out.applied;
            db_outcome = Some(out);
        }
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(out) = db_outcome {
            self.commit_tick.fetch_max(out.persisted_commit_tick, Ordering::AcqRel);
            *cache = *out.persisted_cache;
        } else {
            cache.hlc_observe(eff_ts, write_gen);
            cache.put_candidate_override(&scheme_code, surf, slot);
        }
        #[cfg(target_arch = "wasm32")]
        {
            cache.hlc_observe(eff_ts, write_gen);
            cache.put_candidate_override(&scheme_code, surf, slot);
        }
        self.sync_cache_flags(&cache);
        drop(cache);
        self.override_revision.fetch_add(1, Ordering::AcqRel);
        self.revision.fetch_add(1, Ordering::AcqRel);
        Ok(applied)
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
    pub fn query_bigram_bonus_for_scheme(&self, scheme: InputScheme, left_char: char, right_char: char) -> f64 {
        self.query_bigram_bonus_for_scheme_with_half_life_ticks(scheme, left_char, right_char, DEFAULT_HABIT_HALF_LIFE_TICKS)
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
        if raw_code.is_empty() { return Vec::new(); }
        let tick = self.commit_tick();
        self.cache.read().unwrap_or_else(|p| p.into_inner()).lookup_personal_entities(raw_code, tick, half_life_ticks)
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
    pub fn has_any_active_personal_or_draft_entity(&self, raw_code: &str, half_life_ticks: u64) -> bool {
        if raw_code.is_empty() { return false; }
        let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
        let tick = self.commit_tick();
        if let Some(by_surf) = cache.personal_entities.get(raw_code) {
            if by_surf.values().any(|s| s.confirmations > 0 && decay_weight_by_ticks(s.weight, s.last_tick, tick, half_life_ticks) > 1e-6) {
                return true;
            }
        }
        if let Some(by_surf) = cache.draft_phrases.get(raw_code) {
            if by_surf.values().any(|s| s.hits > 0 && tick.saturating_sub(s.last_tick) <= DRAFT_TTL_TICKS) {
                return true;
            }
        }
        false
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
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let (ts, tick) = (now_unix_secs(), self.commit_tick());
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let Some((undo_ops, mutations)) = cache.apply_draft_or_promote(raw_code, surface, jump_nats, regime_tag, tick, ts, half_life_ticks)
        else {
            return CommitUndoOps::default();
        };
        self.sync_cache_flags(&cache);
        drop(cache);
        if !undo_ops.is_empty() || mutations.has_row_mutations() {
            self.revision.fetch_add(1, Ordering::AcqRel);
        }
        if !mutations.is_empty() {
            self.send_mutations(mutations);
        }
        undo_ops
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

    pub fn list_custom_phrases(&self) -> Vec<CustomPhraseEntry> {
        self.cache.read().unwrap_or_else(|p| p.into_inner()).phrases.clone()
    }

    #[inline]
    pub fn record_commit(&self, spans: &[CommitSpanRecord], full_text: &str) -> CommitUndoOps {
        self.record_commit_with_half_life_ticks(spans, full_text, DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    pub fn record_commit_with_half_life_ticks(&self, spans: &[CommitSpanRecord], _full_text: &str, half_life_ticks: u64) -> CommitUndoOps {
        if spans.is_empty() { return CommitUndoOps::default(); }
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let (ts, tick) = (now_unix_secs(), self.commit_tick());
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let plan = if self.has_candidate_overrides() {
            let visible: Vec<CommitSpanRecord> = spans
                .iter()
                .filter(|sp| !cache.is_raw_code_surface_hidden(&sp.raw_code, &sp.surface))
                .cloned()
                .collect();
            plan_commit_ops(&visible)
        } else {
            plan_commit_ops(spans)
        };
        if plan.habit_ops.is_empty() && plan.bigram_ops.is_empty() {
            return CommitUndoOps::default();
        }
        let (undo_ops, mutations) = cache.apply_commit_plan(plan, tick, ts, half_life_ticks);
        self.sync_cache_flags(&cache);
        drop(cache);
        if mutations.has_row_mutations() {
            self.revision.fetch_add(1, Ordering::AcqRel);
            self.send_mutations(mutations);
        }
        undo_ops
    }

    pub fn revert_commit_with_half_life_ticks(&self, ops: &CommitUndoOps, half_life_ticks: u64) {
        if ops.is_empty() { return; }
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let tick = self.commit_tick();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let mutations = cache.apply_revert_commit(ops, tick, half_life_ticks);
        self.sync_cache_flags(&cache);
        drop(cache);
        if mutations.has_row_mutations() {
            self.revision.fetch_add(1, Ordering::AcqRel);
            self.send_mutations(mutations);
        }
    }

    pub fn record_negative_feedback_with_half_life_ticks(&self, spans: &[(Option<char>, String, String)], half_life_ticks: u64) {
        if spans.is_empty() { return; }
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let (ts, tick) = (now_unix_secs(), self.commit_tick());
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let (_, mutations) = cache.apply_negative_feedback(spans, tick, ts, half_life_ticks);
        self.sync_cache_flags(&cache);
        drop(cache);
        if mutations.has_row_mutations() {
            self.revision.fetch_add(1, Ordering::AcqRel);
            self.send_mutations(mutations);
        }
    }

    #[inline]
    pub fn record_paired_correction(&self, raw_code: &str, rejected_surface: &str, preferred_surface: &str) -> Option<RevertNegFeedbackOp> {
        self.record_paired_correction_with_half_life_ticks(raw_code, rejected_surface, preferred_surface, DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    pub fn record_paired_correction_with_half_life_ticks(&self, raw_code: &str, rejected: &str, preferred: &str, half_life_ticks: u64) -> Option<RevertNegFeedbackOp> {
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let (ts, tick) = (now_unix_secs(), self.commit_tick());
        let mut mutations = SqliteBatchMutations::default();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let (undo_op, slot) = cache.apply_paired_correction(raw_code, rejected, preferred, tick, ts, half_life_ticks, &mut mutations)?;
        self.sync_cache_flags(&cache);
        drop(cache);
        self.revision.fetch_add(1, Ordering::AcqRel);
        mutations.neg_feedback.push(RowMutation::Upsert((raw_code.to_string(), rejected.to_string(), preferred.to_string()), slot));
        self.send_mutations(mutations);
        Some(undo_op)
    }

    #[inline]
    pub fn record_personal_entity(&self, raw_code: &str, surface: &str, margin_jump_nats: Option<f64>) -> Option<RevertEntityOp> {
        self.record_personal_entity_with_half_life_ticks(raw_code, surface, margin_jump_nats, DEFAULT_HABIT_HALF_LIFE_TICKS)
    }

    pub fn record_personal_entity_with_half_life_ticks(&self, raw_code: &str, surface: &str, jump_nats: Option<f64>, half_life_ticks: u64) -> Option<RevertEntityOp> {
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let (ts, tick) = (now_unix_secs(), self.commit_tick());
        let mut mutations = SqliteBatchMutations::default();
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let (undo_op, slot) = cache.apply_personal_entity(raw_code, surface, jump_nats, tick, ts, half_life_ticks, &mut mutations)?;
        self.sync_cache_flags(&cache);
        drop(cache);
        self.revision.fetch_add(1, Ordering::AcqRel);
        mutations.entities.push(RowMutation::Upsert((raw_code.to_string(), surface.to_string()), slot));
        self.send_mutations(mutations);
        Some(undo_op)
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
        let (forgotten_at, tomb_reset_floor, hlc_ts, causal_gen) = {
            let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
            let (next_ts, next_gen) = cache
                .preview_next_hlc(now_unix_secs().saturating_add(1))
                .ok_or_else(|| "HLC clock exhausted at (i64::MAX, i64::MAX)".to_string())?;
            (next_ts, next_gen, next_ts, next_gen)
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite {
            sq.flush_locked()?;
            sq.call_sync(|reply| store::WriteCmd::ForgetHabit {
                query: q.to_string(),
                scheme,
                forgotten_at,
                tomb_reset_floor,
                hlc_ts,
                causal_gen,
                reply,
            })?;
        }
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let deleted = cache.forget_habit_for_scheme(q, scheme, forgotten_at, tomb_reset_floor, hlc_ts, causal_gen);
        self.sync_cache_flags(&cache);
        drop(cache);
        if deleted > 0 { self.revision.fetch_add(1, Ordering::AcqRel); }
        Ok(deleted)
    }

    pub fn clear_habits(&self, clear_phrases: bool, clear_notebook: bool) -> Result<(), String> {
        let _guard = self.write_order.lock().unwrap_or_else(|p| p.into_inner());
        let (cleared_at, reset_floor, hlc_ts, causal_gen) = {
            let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
            let (next_ts, next_gen) = cache
                .preview_next_hlc(now_unix_secs().saturating_add(1))
                .ok_or_else(|| "HLC clock exhausted at (i64::MAX, i64::MAX)".to_string())?;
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
            let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
            cache.clear_all_habits(cleared_at, reset_floor, hlc_ts, causal_gen, clear_phrases, clear_notebook);
            self.sync_cache_flags(&cache);
            drop(cache);
            self.revision.fetch_add(1, Ordering::AcqRel);
            return Ok(());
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
        let (cleared_at, scheme_reset_floor, hlc_ts, causal_gen) = {
            let cache = self.cache.read().unwrap_or_else(|p| p.into_inner());
            let (next_ts, next_gen) = cache
                .preview_next_hlc(now_unix_secs().saturating_add(1))
                .ok_or_else(|| "HLC clock exhausted at (i64::MAX, i64::MAX)".to_string())?;
            (next_ts, next_gen, next_ts, next_gen)
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(sq) = &self.sqlite {
            sq.flush_locked()?;
            sq.call_sync(|reply| store::WriteCmd::ClearSchemeHabits {
                scheme,
                cleared_at,
                scheme_reset_floor,
                hlc_ts,
                causal_gen,
                clear_inline_phrases,
                reply,
            })?;
        }
        let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
        let removed = cache.clear_scheme_habits(scheme, cleared_at, scheme_reset_floor, hlc_ts, causal_gen, clear_inline_phrases);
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
            let out = sq.call_sync(|reply| store::WriteCmd::SyncSnapshotImport {
                snapshot: Box::new(snapshot.clone()),
                min_tick: tick,
                half_life_ticks,
                reply,
            })?;
            let mut cache = self.cache.write().unwrap_or_else(|p| p.into_inner());
            let overrides_changed = out.report.candidate_overrides_merged > 0
                || cache.candidate_overrides != out.persisted_cache.candidate_overrides;
            self.commit_tick.fetch_max(out.persisted_commit_tick, Ordering::AcqRel);
            *cache = *out.persisted_cache;
            self.sync_cache_flags(&cache);
            drop(cache);
            if overrides_changed {
                self.override_revision.fetch_add(1, Ordering::AcqRel);
            }
            self.revision.fetch_add(1, Ordering::AcqRel);
            return Ok(out.report);
        }
        let plan = self.cache.read().unwrap_or_else(|p| p.into_inner()).plan_import_sync_snapshot(snapshot, tick, half_life_ticks);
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

        let py_taotie = assets.lookup_pinyin("taotie", 8);
        assert!(py_taotie[0].text == "饕餮" && py_taotie[0].tiger_hint.contains("df/dfaq"));
        assert_eq!(assets.lookup_pinyin("tao'tie", 8)[0].text, "饕餮");
        assert_eq!(assets.lookup_pinyin("xi'an", 8)[0].text.chars().count(), 2);
        let py_huma = assets.lookup_pinyin("huma", 8);
        assert!(py_huma.len() >= 2 && py_huma[0].text.chars().count() == 2 && py_huma.iter().any(|c| c.text.chars().count() == 1));
        assert!(assets.lookup_pinyin("tt", 60).iter().any(|c| c.text == "饕餮"));
        let py_tao_all = assets.lookup_pinyin_all_exact("tao", 64);
        assert!(py_tao_all.len() > 100 && py_tao_all.iter().any(|c| c.text == "饕"));
        assert_eq!(assets.lookup_pinyin("tao", 12).len(), 12);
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
                assert!(store.record_personal_entity(c, s, None).is_none());
            }
            let ent_op1 = store.record_personal_entity("muwxgy", "林黛玉", None).unwrap();
            let ent_op2 = store.record_personal_entity("muwxgy", "林黛玉", Some(2.2)).unwrap();
            store.record_personal_entity("muwxgy", "木卫一", None).unwrap();

            let hits = ents_def(&store, "muwxgy");
            assert!(hits.len() == 2 && hits[0].0 == "林黛玉" && hits[0].2 == 2 && hits[0].1 > 5.5 && hits[1].0 == "木卫一" && hits[1].2 == 1);

            revert_def(&store, &CommitUndoOps { entity_ops: vec![ent_op2], ..CommitUndoOps::default() });
            let lin = ents_def(&store, "muwxgy").into_iter().find(|h| h.0 == "林黛玉").unwrap();
            assert!(lin.2 == 1 && (lin.1 - ent_op1.weight_delta).abs() < 1e-9);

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
        assert!(!ops.habit_ops.is_empty() && store.revision() == 2);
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
        assert_eq!((ops_ctx.habit_ops.len(), ops_ctx.habit_ops[0].context_prev, store.query_span_delta(None, "uks", "汞")), (1, Some('水'), 0.0));
        assert!(store.query_span_delta(Some('水'), "uks", "汞") > 1.2);

        let ops_multi = store.record_commit(&[cspan(Some('窗'), "ruix", "帷幕", Some("维修"))], "窗帷幕");
        assert!(ops_multi.habit_ops.len() == 4 && store.query_span_delta(None, "ruix", "帷幕") > 1.4 && store.query_span_delta(Some('窗'), "ruix", "帷幕") > 2.5);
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
        assert_eq!(ops.bigram_ops.iter().map(|b| (b.left_char, b.right_char)).collect::<Vec<_>>(), vec![('帷', '幕'), ('窗', '汞')]);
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
        {
            let store = UserStore::open(db.path()).unwrap();
            let op1 = store.record_paired_correction("ruix", "维修", "帷幕").unwrap();
            assert!(op1.count_delta == 1 && (op1.weight_delta - 1.0).abs() < 1e-9);
            let (p1, r1) = (store.paired_correction_delta("ruix", "帷幕"), store.paired_correction_delta("ruix", "维修"));
            let op2 = store.record_paired_correction("ruix", "维修", "帷幕").unwrap();
            assert!(store.paired_correction_delta("ruix", "帷幕") > p1);
            revert_def(&store, &CommitUndoOps { neg_feedback_ops: vec![op2], ..CommitUndoOps::default() });
            assert!((store.paired_correction_delta("ruix", "帷幕") - p1).abs() < 1e-9 && (store.paired_correction_delta("ruix", "维修") - r1).abs() < 1e-9);
            store.flush();
        }
        {
            let reopened = UserStore::open(db.path()).unwrap();
            let pref = reopened.paired_correction_delta("ruix", "帷幕");
            assert!(pref > 0.7 && pref < 1.0);
            revert_def(&reopened, &CommitUndoOps { neg_feedback_ops: vec![RevertNegFeedbackOp { raw_code: "ruix".into(), rejected_surface: "维修".into(), preferred_surface: "帷幕".into(), weight_delta: 1.0, count_delta: 1, prev_slot: None, cas_expected: None }], ..CommitUndoOps::default() });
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
        store.record_paired_correction_with_half_life_ticks("ruix", "维修", "帷幕", 0).unwrap();
        store.record_personal_entity_with_half_life_ticks("muwxgy", "林黛玉", None, 0).unwrap();
        let (h1, bg1, nf1, ew1) = (
            store.query_span_delta_with_half_life_ticks(Some('水'), "uks", "汞", 0),
            store.query_bigram_bonus_with_half_life_ticks('水', '汞', 0),
            store.paired_correction_delta_with_half_life_ticks("ruix", "帷幕", 0),
            store.lookup_personal_entities_with_half_life_ticks("muwxgy", 0)[0].1,
        );

        store.advance_commit_ticks(5 * DEFAULT_HABIT_HALF_LIFE_TICKS);
        let mut undo2 = store.record_commit_with_half_life_ticks(&span, "水汞", 0);
        let nf_op2 = store.record_paired_correction_with_half_life_ticks("ruix", "维修", "帷幕", 0).unwrap();
        let ent_op2 = store.record_personal_entity_with_half_life_ticks("muwxgy", "林黛玉", None, 0).unwrap();

        let (h2, bg2, ew2) = (
            store.query_span_delta_with_half_life_ticks(Some('水'), "uks", "汞", 0),
            store.query_bigram_bonus_with_half_life_ticks('水', '汞', 0),
            store.lookup_personal_entities_with_half_life_ticks("muwxgy", 0)[0].1,
        );
        assert!((h2 - 2.0 * h1).abs() < 1e-9 && (bg2 - 2.0 * bg1).abs() < 1e-9 && (ew2 - 2.0 * ew1).abs() < 1e-9 && (nf_op2.weight_delta - 1.0).abs() < 1e-9);

        store.advance_commit_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS);
        assert!((store.export_sync_snapshot_with_half_life_ticks(0).habits[0].effective_weight.unwrap() - h2).abs() < 1e-9);
        assert!((store.export_sync_snapshot().habits[0].effective_weight.unwrap() - h2 * 0.5).abs() < 1e-9);
        assert!((store.summary_with_half_life_ticks(0).top_habits[0].net_delta - h2).abs() < 1e-9 && (store.summary().top_habits[0].net_delta - h2 * 0.5).abs() < 1e-9);

        undo2.push_entity(ent_op2);
        undo2.push_neg_feedback(nf_op2);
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
            assert_eq!(ops2.habit_ops.len(), 2);
            revert_def(&store, &ops2);
            assert!((store.query_span_delta(Some('开'), "fa", "发") - (-1.05)).abs() < 1e-9);

            let ops3 = CommitUndoOps {
                habit_ops: vec![
                    RevertSpanOp { raw_code: "fa".into(), context_prev: Some('开'), surface: "发".into(), pos_delta: 1, locked_delta: 0, neg_delta: 0, weight_delta: 1.05, prev_slot: None, cas_expected: None, evicted: Vec::new() },
                    RevertSpanOp { raw_code: "fa".into(), context_prev: Some('开'), surface: "发".into(), pos_delta: 1, locked_delta: 1, neg_delta: 0, weight_delta: 2.0, prev_slot: None, cas_expected: None, evicted: Vec::new() },
                ],
                ..CommitUndoOps::default()
            };
            store.record_commit(&[cspan_jump(Some('开'), "fa", "发", None, 1.6)], "开发");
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
        assert!(!m1.drafts.is_empty() && u1.entity_ops.is_empty() && u1.draft_ops.len() == 1);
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
        assert!(!m_exp.drafts.is_empty() && u_exp.entity_ops.is_empty() && hc.has_active_draft("mztcqnsw", "奇蛋物语", tick_expired));

        // 2nd commit within DRAFT_TTL_TICKS promotes to permanent personal_entities and deletes draft
        // (with displaced draft coupled inside RevertEntityOp).
        let (u2, m2) = hc.apply_draft_or_promote("mztcqnsw", "奇蛋物语", None, reg_5g, tick_expired + 30, t0 + 130, DEFAULT_HABIT_HALF_LIFE_TICKS).unwrap();
        assert!(!m2.entities.is_empty() && !m2.drafts.is_empty() && u2.entity_ops.len() == 1 && u2.entity_ops[0].displaced_draft.is_some() && u2.draft_ops.is_empty());
        assert!(!hc.has_active_draft("mztcqnsw", "奇蛋物语", tick_expired + 30));
        assert_eq!(hc.lookup_personal_entities("mztcqnsw", tick_expired + 30, DEFAULT_HABIT_HALF_LIFE_TICKS).len(), 1);

        // 3rd commit when already permanent is a no-op (zero passive inflation).
        assert!(hc.apply_draft_or_promote("mztcqnsw", "奇蛋物语", None, reg_5g, tick_expired + 60, t0 + 160, DEFAULT_HABIT_HALF_LIFE_TICKS).is_none());

        // Reverting promotion deletes permanent entity AND restores draft slot in both cache & SQLite mutations.
        let rev_m = hc.apply_revert_commit(&u2, tick_expired + 60, DEFAULT_HABIT_HALF_LIFE_TICKS);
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

        // 256-entry per-scheme eviction evicts oldest last_tick entry and restores it cleanly on undo.
        let mut hc_lru = HotCache::default();
        let mut last_undo = CommitUndoOps::default();
        for i in 0..=MAX_DRAFT_PHRASES_PER_SCHEME {
            let code = format!("c{i:04}");
            let (u, _) = hc_lru.apply_draft_or_promote(&code, "奇蛋", None, reg_5g, 1 + (i as u64), t0 + (i as u64), DEFAULT_HABIT_HALF_LIFE_TICKS).unwrap();
            last_undo = u;
        }
        assert!(!hc_lru.has_active_draft("c0000", "奇蛋", 1 + MAX_DRAFT_PHRASES_PER_SCHEME as u64), "oldest draft should be evicted");
        assert!(hc_lru.has_active_draft(&format!("c{:04}", MAX_DRAFT_PHRASES_PER_SCHEME), "奇蛋", 1 + MAX_DRAFT_PHRASES_PER_SCHEME as u64));
        hc_lru.apply_revert_commit(&last_undo, 1 + MAX_DRAFT_PHRASES_PER_SCHEME as u64, DEFAULT_HABIT_HALF_LIFE_TICKS);
        assert!(hc_lru.has_active_draft("c0000", "奇蛋", 1 + MAX_DRAFT_PHRASES_PER_SCHEME as u64), "evicted draft must restore on undo");
    }

    #[test]
    fn p0_pure_negative_penalty_tail_index_fanout_cas_undo_and_sync_tombstones() {
        // 1. Pure-negative paired_rejection_penalty_only ignores preferred side & maintains reject_tail_max_len.
        let store = UserStore::open_in_memory().unwrap();
        assert!(!store.has_multichar_rejects());
        let nf_op = store.record_paired_correction("mohu_zrm:qygfda", "请跟打", "晴跟打").unwrap();
        assert!(store.has_multichar_rejects());
        let tails = store.snapshot_multichar_reject_tails();
        assert_eq!(tails.get(&'打').copied(), Some(3));
        assert!(store.paired_rejection_penalty_only("mohu_zrm:qygfda", "请跟打") < -0.9);
        assert_eq!(store.paired_rejection_penalty_only("mohu_zrm:qygfda", "晴跟打"), 0.0, "pure-negative must never add positive boost");
        assert!(store.paired_correction_delta("mohu_zrm:qygfda", "晴跟打") > 0.7);
        revert_def(&store, &CommitUndoOps { neg_feedback_ops: vec![nf_op], ..CommitUndoOps::default() });
        assert!(!store.has_multichar_rejects() && store.snapshot_multichar_reject_tails().is_empty());

        // 2. Per-code draft fanout cap (10) & per-context habit fanout cap (10) restore evicted rows on undo.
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
            assert!(store.has_active_draft_phrase("aabb", "甲乙"), "evicted draft restored on undo");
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
            assert!(store.query_span_delta(Some('看'), "ci", "词零") > 0.0, "evicted habit restored on undo");
            assert_eq!(store.query_span_delta(Some('看'), "ci", "词十"), 0.0);

            // 3. HotCache CAS undo lock protects concurrent sync overwrite from stale Backspace rollback.
            let ops_local = store.record_commit(&[cspan(Some('水'), "uks", "汞", None)], "水汞");
            let w_local = store.query_span_delta(Some('水'), "uks", "汞");
            let sync_ts = now_unix_secs() + 100;
            let mut sync_h = shabit("uks", "水", "汞", 5, 3, 0, sync_ts, Some(4.2));
            sync_h.write_gen = ops_local.habit_ops[0].cas_expected.unwrap().write_gen + 1;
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
        assert!(reopened.has_active_draft_phrase("aabb", "甲乙"));
        assert!(!reopened.has_active_draft_phrase("aabb", "戌亥"));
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
    fn batch_a_causal_tombstones_coupled_undo_cas_scheme_bigrams_fanout_and_atomic_batch() {
        // B1: Same-second Clear -> Write -> Clear -> Import intervening snapshot MUST NOT resurrect!
        {
            let _clock_guard = ClockResetGuard::lock();
            set_now_unix_secs(1_770_000_000);
            let store = UserStore::open_in_memory().unwrap();
            store.clear_habits_for_scheme(InputScheme::Tiger, false).unwrap();
            store.record_personal_entity("aabb", "甲乙", Some(2.0)).unwrap();
            let snap_intervening = store.export_sync_snapshot();
            assert_eq!(snap_intervening.personal_entities.len(), 1);
            assert!(snap_intervening.personal_entities[0].write_gen > 0);
            // Second clear in the exact same wall-clock second advances causal generation floor.
            store.clear_habits_for_scheme(InputScheme::Tiger, false).unwrap();
            assert!(ents_def(&store, "aabb").is_empty());
            store.import_sync_snapshot(&snap_intervening).unwrap();
            assert!(ents_def(&store, "aabb").is_empty(), "B1: same-second clear must suppress intervening snapshot");
            // Legitimate write AFTER second clear in the exact same second survives export/import!
            store.record_personal_entity("ccdd", "丙丁", Some(2.0)).unwrap();
            let snap_post_clear = store.export_sync_snapshot();
            let peer = UserStore::open_in_memory().unwrap();
            peer.import_sync_snapshot(&snap_post_clear).unwrap();
            assert_eq!(ents_def(&peer, "ccdd").len(), 1);
            assert!(ents_def(&peer, "aabb").is_empty());

            // Clock-skew peer: Peer A writes with clock +1h ahead; Peer B imports then clears -> A's row suppressed!
            set_now_unix_secs(1_770_003_600);
            let peer_fast = UserStore::open_in_memory().unwrap();
            peer_fast.record_personal_entity("eeff", "戊己", Some(2.0)).unwrap();
            let snap_fast = peer_fast.export_sync_snapshot();
            set_now_unix_secs(1_770_000_000);
            let peer_slow = UserStore::open_in_memory().unwrap();
            peer_slow.import_sync_snapshot(&snap_fast).unwrap();
            assert_eq!(ents_def(&peer_slow, "eeff").len(), 1);
            peer_slow.clear_habits_for_scheme(InputScheme::Tiger, false).unwrap();
            peer_slow.import_sync_snapshot(&snap_fast).unwrap();
            assert!(ents_def(&peer_slow, "eeff").is_empty(), "B1: causal write_gen must suppress clock-skew peer resurrection");
        }

        // B2: Immutable forget tombstones — staging+undoing draft A or re-learning A must NEVER resurrect unrelated stale B!
        {
            let _clock_guard = ClockResetGuard::lock();
            set_now_unix_secs(1_770_100_000);
            let dev = UserStore::open_in_memory().unwrap();
            dev.record_personal_entity("xyzq", "甲乙", Some(2.0)).unwrap();
            dev.record_personal_entity("xyzq", "丙丁", Some(2.0)).unwrap();
            let old_snap = dev.export_sync_snapshot();
            dev.forget_habit_for_scheme("xyzq", Some(InputScheme::Tiger)).unwrap();
            assert!(ents_def(&dev, "xyzq").is_empty());
            // Stage local 1-hit draft for 甲乙, then undo it.
            let reg = encode_regime_tag(true, true, false, 0);
            let d_undo = dev.record_draft_or_promote_with_regime_and_half_life_ticks("xyzq", "甲乙", None, reg, DEFAULT_HABIT_HALF_LIFE_TICKS);
            revert_def(&dev, &d_undo);
            // Importing old snapshot must NOT resurrect EITHER 甲乙 or 丙丁!
            dev.import_sync_snapshot(&old_snap).unwrap();
            assert!(ents_def(&dev, "xyzq").is_empty(), "B2: local draft+undo must not erase forget tombstone");

            // Now genuinely re-learn 甲乙 -> import old snapshot -> fresh 甲乙 survives, stale 丙丁 stays dead!
            dev.record_personal_entity("xyzq", "甲乙", Some(2.0)).unwrap();
            dev.import_sync_snapshot(&old_snap).unwrap();
            let ents = ents_def(&dev, "xyzq");
            assert_eq!(ents.len(), 1);
            assert_eq!(ents[0].0, "甲乙", "B2: re-learning A must not resurrect unrelated stale B");
        }

        // B3 + B4: Coupled draft restoration + delete_gen guard against resurrecting forgotten/evicted rows.
        {
            let db = TempDb::new("b3_b4_coupled_undo");
            let reg = encode_regime_tag(true, true, false, 0);
            {
                let store = UserStore::open(db.path()).unwrap();
                // B3: Stage draft X -> promote X -> forget X -> undo promotion MUST NOT resurrect draft X!
                let _d1 = store.record_draft_or_promote_with_regime_and_half_life_ticks("mztc", "奇蛋", None, reg, DEFAULT_HABIT_HALF_LIFE_TICKS);
                let promo_undo = store.record_draft_or_promote_with_regime_and_half_life_ticks("mztc", "奇蛋", None, reg, DEFAULT_HABIT_HALF_LIFE_TICKS);
                assert_eq!(ents_def(&store, "mztc").len(), 1);
                store.forget_habit_for_scheme("mztc", Some(InputScheme::Tiger)).unwrap();
                revert_def(&store, &promo_undo);
                assert!(!store.has_active_draft_phrase("mztc", "奇蛋"), "B3: undo after forget must not resurrect draft");
                assert!(ents_def(&store, "mztc").is_empty());

                // B4: Stage draft Y -> direct entity write Y -> undo direct entity restores draft Y!
                let _dy = store.record_draft_or_promote_with_regime_and_half_life_ticks("aabb", "甲乙", None, reg, DEFAULT_HABIT_HALF_LIFE_TICKS);
                assert!(store.has_active_draft_phrase("aabb", "甲乙"));
                let direct_eop = store.record_personal_entity("aabb", "甲乙", Some(2.0)).unwrap();
                assert!(!store.has_active_draft_phrase("aabb", "甲乙"));
                assert!(direct_eop.displaced_draft.is_some());
                revert_def(&store, &CommitUndoOps { entity_ops: vec![direct_eop], ..CommitUndoOps::default() });
                assert!(ents_def(&store, "aabb").is_empty());
                assert!(store.has_active_draft_phrase("aabb", "甲乙"), "B4: undo of direct entity write must restore displaced draft");

                // B3 evicted habit: fill 11 habits so oldest is evicted, then explicitly forget oldest,
                // then undo 11th -> forgotten evicted habit MUST NOT resurrect!
                let habit_surfs = ["词零", "词一", "词二", "词三", "词四", "词五", "词六", "词七", "词八", "词九", "词十"];
                let mut undo_11 = CommitUndoOps::default();
                for (i, s) in habit_surfs.iter().enumerate() {
                    store.advance_commit_tick();
                    undo_11 = store.record_commit(&[cspan_jump(Some('看'), "ci", s, None, 1.0 + i as f64 * 0.1)], &format!("看{s}"));
                }
                assert_eq!(store.query_span_delta(Some('看'), "ci", "词零"), 0.0);
                store.forget_habit("词零").unwrap();
                revert_def(&store, &undo_11);
                assert_eq!(store.query_span_delta(Some('看'), "ci", "词零"), 0.0, "B3: undo after forget must not resurrect evicted habit");
                store.flush_checked().unwrap();
            }
            let reopened = UserStore::open(db.path()).unwrap();
            assert!(!reopened.has_active_draft_phrase("mztc", "奇蛋"));
            assert!(reopened.has_active_draft_phrase("aabb", "甲乙"));
            assert_eq!(reopened.query_span_delta(Some('看'), "ci", "词零"), 0.0);
        }

        // B5: Full-slot CAS protects same-weight same-tick same-ts concurrent sync merge with higher confirmations!
        {
            let _clock_guard = ClockResetGuard::lock();
            set_now_unix_secs(1_770_200_000);
            let store = UserStore::open_in_memory().unwrap();
            let eop = store.record_personal_entity("aabb", "甲乙", Some(5.5)).unwrap();
            assert_eq!(ents_def(&store, "aabb")[0].2, 1);
            assert!((ents_def(&store, "aabb")[0].1 - MAX_ENTITY_WEIGHT).abs() < 1e-9);
            let mut sync_ent = sent("aabb", "甲乙", MAX_ENTITY_WEIGHT, 3, 1_770_200_000);
            sync_ent.write_gen = eop.cas_expected.unwrap().write_gen;
            let sync_same_w = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: 1_770_200_000,
                personal_entities: vec![sync_ent],
                ..UserSyncSnapshot::default()
            };
            store.import_sync_snapshot(&sync_same_w).unwrap();
            assert_eq!(ents_def(&store, "aabb")[0].2, 3);
            revert_def(&store, &CommitUndoOps { entity_ops: vec![eop], ..CommitUndoOps::default() });
            assert_eq!(ents_def(&store, "aabb").len(), 1, "B5: full-slot CAS must reject undo when confirmations changed");
            assert_eq!(ents_def(&store, "aabb")[0].2, 3);
        }

        // B6 + N1: Scheme-namespaced user_bigrams + clear_habits_for_scheme count includes bigrams/drafts/neg_feedback!
        {
            let db = TempDb::new("b6_scheme_bigrams");
            {
                let store = UserStore::open(db.path()).unwrap();
                store.record_commit(&[cspan(Some('费'), "mohu_zrm:jj", "劲", Some("尽"))], "费劲");
                assert!(store.query_bigram_bonus_for_scheme(InputScheme::MohuZrm, '费', '劲') > 0.2);
                assert_eq!(store.query_bigram_bonus_for_scheme(InputScheme::Tiger, '费', '劲'), 0.0, "B6: Mohu bigram must not leak into Tiger");

                // Add Mohu-only draft + neg_feedback and verify N1 clear count includes all tables.
                store.record_paired_correction("mohu_zrm:fwjj", "费尽", "费劲");
                let reg = encode_regime_tag(true, true, false, 0);
                store.record_draft_or_promote_with_regime_and_half_life_ticks("mohu_zrm:mabc", "马标", None, reg, DEFAULT_HABIT_HALF_LIFE_TICKS);
                // Add a Tiger bigram too to verify clearing Mohu leaves Tiger intact.
                store.record_commit(&[cspan(Some('费'), "jj", "劲", None)], "费劲");
                assert!(store.query_bigram_bonus_for_scheme(InputScheme::Tiger, '费', '劲') > 0.2);
                store.flush_checked().unwrap();

                let removed = store.clear_habits_for_scheme(InputScheme::MohuZrm, false).unwrap();
                // 2 ctx_habits (劲, 尽) + 1 Mohu bigram + 1 neg_feedback + 1 draft = 5!
                assert_eq!(removed, 5, "N1: clear_habits_for_scheme must count habits + bigrams + neg_feedback + drafts");
                assert_eq!(store.query_bigram_bonus_for_scheme(InputScheme::MohuZrm, '费', '劲'), 0.0);
                assert!(store.query_bigram_bonus_for_scheme(InputScheme::Tiger, '费', '劲') > 0.2);
                store.flush_checked().unwrap();
            }
            let reopened = UserStore::open(db.path()).unwrap();
            assert_eq!(reopened.query_bigram_bonus_for_scheme(InputScheme::MohuZrm, '费', '劲'), 0.0);
            assert!(reopened.query_bigram_bonus_for_scheme(InputScheme::Tiger, '费', '劲') > 0.2);
        }

        // B7: scoring_revision advances with commit_tick when learning state exists, stays static when empty!
        {
            let store = UserStore::open_in_memory().unwrap();
            let sr0 = store.scoring_revision();
            store.advance_commit_tick();
            assert_eq!(store.scoring_revision(), sr0, "empty store tick advance must not churn scoring_revision");
            let reg = encode_regime_tag(true, true, false, 0);
            store.record_draft_or_promote_with_regime_and_half_life_ticks("mztc", "奇蛋", None, reg, DEFAULT_HABIT_HALF_LIFE_TICKS);
            let sr1 = store.scoring_revision();
            assert_ne!(sr1, sr0);
            store.advance_commit_tick();
            let sr2 = store.scoring_revision();
            assert_eq!(sr2.0, sr1.0);
            assert_eq!(sr2.1, sr1.1 + 1, "B7: tick advance with active learning state must advance scoring_revision");
        }

        // M1: >1024 distinct forgets remain durable (no arbitrary tombstone eviction) and match after reopen.
        {
            let db = TempDb::new("m1_tombstones");
            let snap_first;
            {
                let store = UserStore::open(db.path()).unwrap();
                store.record_personal_entity("k0000", "甲乙", Some(2.0)).unwrap();
                snap_first = store.export_sync_snapshot();
                for i in 0..1030usize {
                    store.forget_habit_for_scheme(&format!("k{i:04}"), Some(InputScheme::Tiger)).unwrap();
                }
                assert_eq!(store.export_sync_snapshot().forget_tombstones.len(), 1030);
                store.import_sync_snapshot(&snap_first).unwrap();
                assert!(ents_def(&store, "k0000").is_empty(), "M1: 1025+ forgets must not evict oldest tombstone");
                store.flush_checked().unwrap();
            }
            let reopened = UserStore::open(db.path()).unwrap();
            assert_eq!(reopened.export_sync_snapshot().forget_tombstones.len(), 1030);
            reopened.import_sync_snapshot(&snap_first).unwrap();
            assert!(ents_def(&reopened, "k0000").is_empty());
        }

        // M2: Atomic LearningCommitBatch advances tick & writes all ops under one tick + one SQLite tx.
        {
            let db = TempDb::new("m2_atomic_batch");
            {
                let store = UserStore::open(db.path()).unwrap();
                let batch = LearningCommitBatch {
                    advance_tick: true,
                    actions: vec![
                        LearningBatchAction::PairedCorrection { raw_code: "mohu_zrm:qygfda".into(), rejected: "请跟打".into(), preferred: "晴跟打".into() },
                        LearningBatchAction::PersonalEntity { raw_code: "mohu_zrm:qygfda".into(), surface: "晴跟打".into(), jump_nats: Some(2.5) },
                    ],
                };
                let (tick, undo) = store.apply_learning_commit_batch(&batch, DEFAULT_HABIT_HALF_LIFE_TICKS);
                assert_eq!(tick, 1);
                assert_eq!(undo.neg_feedback_ops.len(), 1);
                assert_eq!(undo.entity_ops.len(), 1);
                assert_eq!(undo.neg_feedback_ops[0].cas_expected.unwrap().last_tick, 1);
                assert_eq!(undo.entity_ops[0].cas_expected.unwrap().last_tick, 1);
                store.flush_checked().unwrap();
            }
            let reopened = UserStore::open(db.path()).unwrap();
            assert_eq!(reopened.commit_tick(), 1);
            assert_eq!(ents_def(&reopened, "mohu_zrm:qygfda").len(), 1);
            assert!(reopened.paired_rejection_penalty_only("mohu_zrm:qygfda", "请跟打") < -0.9);
        }

        // M9: 10-entry habit fanout enforced on sync import, negative feedback, and legacy DB load.
        {
            let db = TempDb::new("m9_fanout");
            {
                let store = UserStore::open(db.path()).unwrap();
                let ts = now_unix_secs();
                let mut h1 = Vec::new();
                let mut h2 = Vec::new();
                for i in 0..10usize {
                    h1.push(shabit("ci", "看", &format!("甲{i}"), 2, 1, 0, ts, Some(1.0 + i as f64 * 0.1)));
                    h2.push(shabit("ci", "看", &format!("乙{i}"), 2, 1, 0, ts, Some(1.05 + i as f64 * 0.1)));
                }
                store.import_sync_snapshot(&UserSyncSnapshot { version: 2, exported_at_secs: ts, habits: h1, ..UserSyncSnapshot::default() }).unwrap();
                store.import_sync_snapshot(&UserSyncSnapshot { version: 2, exported_at_secs: ts, habits: h2, ..UserSyncSnapshot::default() }).unwrap();
                assert_eq!(store.summary().habit_count, MAX_HABIT_FANOUT_PER_CTX, "M9: merged import must enforce 10-entry fanout");
                // Direct negative feedback into the same contextual bucket must also enforce fanout <= 10.
                neg_def(&store, &[(Some('看'), "ci".into(), "丙".into())]);
                assert_eq!(store.summary().habit_count, MAX_HABIT_FANOUT_PER_CTX, "M9: negative feedback must enforce 10-entry fanout");
                // Direct negative feedback on multi-char surfaces into global bucket also caps at 10.
                for i in 0..12usize {
                    neg_def(&store, &[(None, "gci".into(), format!("全局{i}"))]);
                }
                assert_eq!(store.summary().habit_count, MAX_HABIT_FANOUT_PER_CTX * 2, "M9: global negative feedback must cap at 10");
                store.flush_checked().unwrap();
            }
            // Inject an 11th row directly into SQLite to simulate a legacy DB and verify reopen trims & persists!
            {
                std::fs::create_dir_all(db.path().parent().unwrap()).unwrap();
                let conn = rusqlite::Connection::open(db.path()).unwrap();
                conn.execute(
                    "INSERT INTO code_habits VALUES ('ci', '看', '遗留超限', 1, 0, 0, 0.01, 0, 1700000000, 0, 0.01)",
                    [],
                ).unwrap();
            }
            let reopened = UserStore::open(db.path()).unwrap();
            assert_eq!(reopened.summary().habit_count, MAX_HABIT_FANOUT_PER_CTX * 2, "M9: DB load must enforce 10-entry fanout");
            assert_eq!(reopened.query_span_delta(Some('看'), "ci", "遗留超限"), 0.0);
        }

        // M10: Same-regime draft promotion prefers current valid `incoming_jump` over old provisional jump.
        {
            let store = UserStore::open_in_memory().unwrap();
            let reg = encode_regime_tag(true, true, false, 0);
            store.record_draft_or_promote_with_regime_and_half_life_ticks("aabb", "甲乙", Some(5.2), reg, DEFAULT_HABIT_HALF_LIFE_TICKS);
            store.record_draft_or_promote_with_regime_and_half_life_ticks("aabb", "甲乙", Some(1.0), reg, DEFAULT_HABIT_HALF_LIFE_TICKS);
            let w = ents_def(&store, "aabb")[0].1;
            let expected = STANDARD_ENTITY_DELTA_NATS + 1.0;
            assert!((w - expected).abs() < 1e-6, "M10: expected current incoming_jump weight {expected}, got {w}");
        }
    }

    #[test]
    fn round2_sync_v3_provenance_crdt_per_row_undo_scheme_drafts_and_validation() {
        // R-B1 + R-M1: Legacy v2 Mohu-only clear (`reset_floor=1, cleared_before_epoch=0`) must NOT
        // purge legacy `write_gen=0` Tiger rows, and exported snapshots use v3 (rejecting unsafe v2 Mohu bigrams).
        {
            let db = TempDb::new("rb1_legacy_v2_mohu_clear");
            let ts = 1_775_000_000u64;
            {
                let store = UserStore::open(db.path()).unwrap();
                store.flush_checked().unwrap();
            }
            {
                std::fs::create_dir_all(db.path().parent().unwrap()).unwrap();
                let conn = rusqlite::Connection::open(db.path()).unwrap();
                conn.execute_batch(&format!(
                    "INSERT INTO personal_entities VALUES ('aabb', '甲乙', 2.5, 1, 0, {ts}, 0, 2.5);
                     INSERT INTO personal_entities VALUES ('mohu_zrm:qygf', '晴跟', 2.5, 1, 0, {ts}, 0, 2.5);
                     INSERT INTO code_habits VALUES ('uks', '水', '汞', 2, 1, 0, 2.0, 0, {ts}, 0, 2.0);
                     INSERT INTO user_bigrams VALUES ('tiger', '水', '汞', 2, 0.4, 0, {ts}, 0, 0.4);"
                ))
                .unwrap();
            }
            let reopened = UserStore::open(db.path()).unwrap();
            assert_eq!(ents_def(&reopened, "aabb").len(), 1);
            assert_eq!(ents_def(&reopened, "mohu_zrm:qygf").len(), 1);

            // Simulate `046a878` v2 Mohu-only clear snapshot: `reset_floor=1, cleared_before_epoch=0`.
            let legacy_v2_mohu_clear = UserSyncSnapshot {
                version: 2,
                exported_at_secs: ts + 5,
                cleared_before_epoch: 0,
                reset_floor: 1,
                scheme_floors: vec![UserSyncSchemeFloor {
                    scheme: InputScheme::MohuZrm,
                    cleared_before_epoch: ts + 5,
                    reset_floor: 1,
                }],
                ..UserSyncSnapshot::default()
            };
            reopened.import_sync_snapshot(&legacy_v2_mohu_clear).unwrap();
            assert_eq!(ents_def(&reopened, "aabb").len(), 1, "R-B1: legacy write_gen=0 Tiger entity must survive v2 Mohu clear");
            assert!(reopened.query_span_delta(Some('水'), "uks", "汞") > 1.0, "R-B1: legacy Tiger habit must survive");
            assert!(reopened.query_bigram_bonus_for_scheme(InputScheme::Tiger, '水', '汞') > 0.2, "R-B1: legacy Tiger bigram must survive");
            assert!(ents_def(&reopened, "mohu_zrm:qygf").is_empty(), "R-B1: older Mohu entity must still be purged");

            // R-M1: Export uses v3, and a legacy v2 snapshot carrying non-Tiger bigrams is rejected cleanly.
            let exported = reopened.export_sync_snapshot();
            assert_eq!(exported.version, SYNC_SNAPSHOT_VERSION);
            let bad_v2_mohu_bg = UserSyncSnapshot {
                version: 2,
                exported_at_secs: ts + 10,
                bigrams: vec![UserSyncBigram {
                    scheme: InputScheme::MohuZrm,
                    left_char: "费".into(),
                    right_char: "劲".into(),
                    hits: 2,
                    updated_at: ts + 10,
                    effective_weight: Some(0.5),
                    write_gen: 0,
                    orig_weight: None,
                }],
                ..UserSyncSnapshot::default()
            };
            assert!(reopened.import_sync_snapshot(&bad_v2_mohu_bg).is_err(), "R-M1: v2 non-Tiger bigram must be rejected");
        }

        // R-B2: Permutation-invariant CRDT merge across stale high-weight A(gen=1), tombstone B(gen=2),
        // and fresh low-weight C(gen=3) for BOTH personal entities and signed habits.
        {
            let ts = 1_776_000_000u64;
            let snap_a = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: ts,
                personal_entities: vec![UserSyncPersonalEntity {
                    raw_code: "aabb".into(),
                    surface: "甲乙".into(),
                    effective_weight: 5.5,
                    confirmations: 4,
                    updated_at: ts,
                    write_gen: 1,
                    orig_weight: None,
                }],
                habits: vec![UserSyncHabit {
                    raw_code: "uks".into(),
                    context_prev: "水".into(),
                    surface: "汞".into(),
                    pos_hits: 5,
                    locked_hits: 2,
                    neg_hits: 0,
                    updated_at: ts,
                    effective_weight: Some(5.0),
                    write_gen: 1,
                    orig_weight: None,
                }],
                ..UserSyncSnapshot::default()
            };
            let snap_b = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: ts + 10,
                forget_tombstones: vec![
                    UserSyncForgetTombstone { query: "aabb".into(), scheme: Some(InputScheme::Tiger), forgotten_at_secs: ts + 10, reset_floor: 2 },
                    UserSyncForgetTombstone { query: "uks".into(), scheme: Some(InputScheme::Tiger), forgotten_at_secs: ts + 10, reset_floor: 2 },
                ],
                ..UserSyncSnapshot::default()
            };
            let snap_c = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: ts + 20,
                personal_entities: vec![UserSyncPersonalEntity {
                    raw_code: "aabb".into(),
                    surface: "甲乙".into(),
                    effective_weight: 2.2,
                    confirmations: 1,
                    updated_at: ts + 20,
                    write_gen: 3,
                    orig_weight: None,
                }],
                habits: vec![UserSyncHabit {
                    raw_code: "uks".into(),
                    context_prev: "水".into(),
                    surface: "汞".into(),
                    pos_hits: 1,
                    locked_hits: 1,
                    neg_hits: 0,
                    updated_at: ts + 20,
                    effective_weight: Some(1.6),
                    write_gen: 3,
                    orig_weight: None,
                }],
                ..UserSyncSnapshot::default()
            };
            let snaps = [&snap_a, &snap_b, &snap_c];
            let perms: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
            for p in perms {
                let st = UserStore::open_in_memory().unwrap();
                for &idx in &p {
                    st.import_sync_snapshot(snaps[idx]).unwrap();
                }
                let ents = ents_def(&st, "aabb");
                assert_eq!(ents.len(), 1, "R-B2 perm {p:?}: fresh C must survive");
                assert!((ents[0].1 - 2.2).abs() < 1e-9 && ents[0].2 == 1, "R-B2 perm {p:?}: expected C(2.2, conf=1), got {:?}", ents[0]);
                let hw = st.query_span_delta(Some('水'), "uks", "汞");
                assert!((hw - 1.6).abs() < 1e-9, "R-B2 perm {p:?}: expected habit C(1.6), got {hw}");
            }
        }

        // R-B3: CAS undo MUST NOT restore a `prev_slot` suppressed by a remote tombstone; it must delete current row instead.
        {
            let _clock_guard = ClockResetGuard::lock();
            let db = TempDb::new("rb3_cas_undo_suppressed_prev");
            let t0 = 1_777_000_000u64;
            {
                set_now_unix_secs(t0);
                let dev_a = UserStore::open(db.path()).unwrap();
                let dev_b = UserStore::open_in_memory().unwrap();
                dev_a.record_personal_entity("aabb", "甲乙", Some(1.5)).unwrap(); // gen 1
                let snap1 = dev_a.export_sync_snapshot();
                dev_b.import_sync_snapshot(&snap1).unwrap();

                // B forgets X at gen 2.
                set_now_unix_secs(t0 + 5);
                dev_b.forget_habit_for_scheme("aabb", Some(InputScheme::Tiger)).unwrap();
                let snap_tomb = dev_b.export_sync_snapshot();

                // A advances its clock via unrelated write (gen 2), then reinforces X at gen 3 after B's epoch.
                set_now_unix_secs(t0 + 20);
                dev_a.record_personal_entity("ccdd", "丙丁", Some(1.0)).unwrap(); // gen 2
                let undo_gen3 = dev_a.record_personal_entity("aabb", "甲乙", Some(1.5)).unwrap(); // gen 3, prev_slot=gen 1

                // A imports B's tombstone (gen 2): current gen-3 row legitimately survives.
                dev_a.import_sync_snapshot(&snap_tomb).unwrap();
                assert_eq!(ents_def(&dev_a, "aabb").len(), 1);

                // Backspace on A passes CAS on gen-3, sees prev_slot(gen=1) is suppressed -> removes row!
                revert_def(&dev_a, &CommitUndoOps { entity_ops: vec![undo_gen3], ..CommitUndoOps::default() });
                assert!(ents_def(&dev_a, "aabb").is_empty(), "R-B3: CAS undo must NOT resurrect tombstoned gen-1 prev_slot");
                dev_a.flush_checked().unwrap();
            }
            let reopened = UserStore::open(db.path()).unwrap();
            assert!(ents_def(&reopened, "aabb").is_empty(), "R-B3: SQLite must also delete row instead of restoring suppressed prev_slot");
        }

        // R-B4: Clearing Mohu (even empty!) must NOT break lossless Tiger draft/eviction undo.
        {
            let store = UserStore::open_in_memory().unwrap();
            let reg = encode_regime_tag(true, true, false, 0);
            store.record_draft_or_promote_with_regime_and_half_life_ticks("aabb", "甲乙", None, reg, DEFAULT_HABIT_HALF_LIFE_TICKS);
            let promo_undo = store.record_draft_or_promote_with_regime_and_half_life_ticks("aabb", "甲乙", None, reg, DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert_eq!(ents_def(&store, "aabb").len(), 1);
            // Clear unrelated empty Mohu scheme.
            store.clear_habits_for_scheme(InputScheme::MohuZrm, false).unwrap();
            // Undo Tiger promotion: displaced Tiger draft MUST be restored!
            revert_def(&store, &promo_undo);
            assert!(ents_def(&store, "aabb").is_empty());
            assert!(store.has_active_draft_phrase("aabb", "甲乙"), "R-B4: unrelated Mohu clear must NOT block Tiger displaced-draft restore");

            // Also verify evicted Tiger habit restores after unrelated Mohu clear.
            let mut last_h_undo = CommitUndoOps::default();
            for i in 0..=MAX_HABIT_FANOUT_PER_CTX {
                store.advance_commit_tick();
                last_h_undo = store.record_commit(
                    &[cspan_jump(Some('看'), "ci", &format!("词{i}"), None, 1.0 + i as f64 * 0.1)],
                    &format!("看词{i}"),
                );
            }
            assert_eq!(store.query_span_delta(Some('看'), "ci", "词0"), 0.0);
            store.clear_habits_for_scheme(InputScheme::MohuZrm, false).unwrap();
            revert_def(&store, &last_h_undo);
            assert!(store.query_span_delta(Some('看'), "ci", "词0") > 0.0, "R-B4: unrelated Mohu clear must NOT block Tiger evicted-habit restore");
        }

        // R-M2: Per-scheme draft capacity isolation (256 Tiger + 257 Mohu -> all 256 Tiger drafts survive).
        {
            let store = UserStore::open_in_memory().unwrap();
            let reg = encode_regime_tag(true, true, false, 0);
            for i in 0..MAX_DRAFT_PHRASES_PER_SCHEME {
                store.advance_commit_tick();
                store.record_draft_or_promote_with_regime_and_half_life_ticks(&format!("t{i:04}"), "奇蛋", None, reg, DEFAULT_HABIT_HALF_LIFE_TICKS);
            }
            for i in 0..=MAX_DRAFT_PHRASES_PER_SCHEME {
                store.advance_commit_tick();
                store.record_draft_or_promote_with_regime_and_half_life_ticks(&format!("mohu_zrm:m{i:04}"), "晴跟", None, reg, DEFAULT_HABIT_HALF_LIFE_TICKS);
            }
            for i in 0..MAX_DRAFT_PHRASES_PER_SCHEME {
                assert!(store.has_active_draft_phrase(&format!("t{i:04}"), "奇蛋"), "R-M2: Tiger draft #{i} must NOT be evicted by Mohu saturation");
            }
            assert!(!store.has_active_draft_phrase("mohu_zrm:m0000", "晴跟"), "R-M2: oldest Mohu draft evicted at 257");
            assert!(store.has_active_draft_phrase(&format!("mohu_zrm:m{:04}", MAX_DRAFT_PHRASES_PER_SCHEME), "晴跟"));
        }

        // R-M3: `LearningBatchAction::NegativeFeedback` returns full CAS undo and deterministically
        // displaces/restores a weaker habit at the active Top-10 fanout boundary.
        {
            let store = UserStore::open_in_memory().unwrap();
            for i in 0..MAX_HABIT_FANOUT_PER_CTX {
                store.advance_commit_tick();
                let mut rec = cspan_jump(Some('看'), "nf", &format!("词{i}"), None, 1.0 + i as f64 * 0.1);
                if i == 0 {
                    rec.margin_jump_nats = None;
                }
                store.record_commit(&[rec], &format!("看词{i}"));
            }
            assert!(store.query_span_delta(Some('看'), "nf", "词0") > 0.0);
            let batch = LearningCommitBatch {
                advance_tick: true,
                actions: vec![LearningBatchAction::NegativeFeedback {
                    prev_char: Some('看'),
                    raw_code: "nf".into(),
                    surface: "错词".into(),
                }],
            };
            let (_, undo) = store.apply_learning_commit_batch(&batch, DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert!(!undo.habit_ops.is_empty(), "R-M3: NegativeFeedback batch action must return undo ops");
            assert!(store.query_span_delta(Some('看'), "nf", "错词") < -1.0);
            assert_eq!(store.query_span_delta(Some('看'), "nf", "词0"), 0.0, "weakest habit displaced from active Top-10 by stronger NegativeFeedback");
            revert_def(&store, &undo);
            assert_eq!(store.query_span_delta(Some('看'), "nf", "错词"), 0.0, "R-M3: NegativeFeedback row must be reverted");
            assert!(store.query_span_delta(Some('看'), "nf", "词0") > 0.0, "R-M3: displaced habit must re-enter active Top-10 on NegativeFeedback undo");
        }

        // R-M4: Out-of-range generations/epochs/NaN weights rejected cleanly before mutating state.
        {
            let db = TempDb::new("rm4_overflow_reject");
            let store = UserStore::open(db.path()).unwrap();
            store.record_personal_entity("aabb", "甲乙", Some(2.0)).unwrap();
            let rev0 = store.revision();
            let ts = now_unix_secs();

            let bad_gen = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: ts,
                personal_entities: vec![UserSyncPersonalEntity {
                    raw_code: "ccdd".into(),
                    surface: "丙丁".into(),
                    effective_weight: 2.0,
                    confirmations: 1,
                    updated_at: ts,
                    write_gen: u64::MAX,
                    orig_weight: None,
                }],
                ..UserSyncSnapshot::default()
            };
            assert!(store.import_sync_snapshot(&bad_gen).is_err(), "R-M4: u64::MAX write_gen must be rejected");
            let bad_ts = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: u64::MAX,
                ..UserSyncSnapshot::default()
            };
            assert!(store.import_sync_snapshot(&bad_ts).is_err(), "R-M4: u64::MAX timestamp must be rejected");
            let bad_nan = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: ts,
                personal_entities: vec![UserSyncPersonalEntity {
                    raw_code: "ccdd".into(),
                    surface: "丙丁".into(),
                    effective_weight: f64::NAN,
                    confirmations: 1,
                    updated_at: ts,
                    write_gen: 2,
                    orig_weight: None,
                }],
                ..UserSyncSnapshot::default()
            };
            assert!(store.import_sync_snapshot(&bad_nan).is_err(), "R-M4: NaN weight must be rejected");
            assert_eq!(store.revision(), rev0, "R-M4: rejected snapshots must not mutate store revision");
            assert!(ents_def(&store, "ccdd").is_empty());
            // Subsequent local writes still succeed cleanly and persist across SQLite reopen.
            store.record_personal_entity("eeff", "戊己", Some(2.0)).unwrap();
            store.flush_checked().unwrap();
            let reopened = UserStore::open(db.path()).unwrap();
            assert_eq!(ents_def(&reopened, "eeff").len(), 1);
        }
    }

    #[test]
    fn round3_store_b1_b2_b3_b5_m1_m2_m3_regressions() {
        // B1: Inverted-generation 6-permutation sync convergence (A: gen=100 @ T, B: tomb gen=2 @ T+10, C: gen=3 @ T+20)
        // across personal_entities, habits, bigrams, and negative_feedback — including SQLite flush + reopen!
        {
            let ts = 1_780_000_000u64;
            let snap_a = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: ts,
                personal_entities: vec![UserSyncPersonalEntity {
                    raw_code: "aabb".into(),
                    surface: "甲乙".into(),
                    effective_weight: 5.5,
                    confirmations: 4,
                    updated_at: ts,
                    write_gen: 100,
                    orig_weight: None,
                }],
                habits: vec![UserSyncHabit {
                    raw_code: "uks".into(),
                    context_prev: "水".into(),
                    surface: "汞".into(),
                    pos_hits: 5,
                    locked_hits: 2,
                    neg_hits: 0,
                    updated_at: ts,
                    effective_weight: Some(5.0),
                    write_gen: 100,
                    orig_weight: None,
                }],
                bigrams: vec![UserSyncBigram {
                    scheme: InputScheme::Tiger,
                    left_char: "水".into(),
                    right_char: "汞".into(),
                    hits: 8,
                    updated_at: ts,
                    effective_weight: Some(1.2),
                    write_gen: 100,
                    orig_weight: None,
                }],
                negative_feedback: vec![UserSyncNegativeFeedback {
                    raw_code: "aabb".into(),
                    rejected_surface: "假乙".into(),
                    preferred_surface: "甲乙".into(),
                    count: 5,
                    updated_at: ts,
                    effective_weight: Some(3.0),
                    write_gen: 100,
                    orig_weight: None,
                }],
                ..UserSyncSnapshot::default()
            };
            let snap_b = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: ts + 10,
                forget_tombstones: vec![
                    UserSyncForgetTombstone { query: "aabb".into(), scheme: Some(InputScheme::Tiger), forgotten_at_secs: ts + 10, reset_floor: 2 },
                    UserSyncForgetTombstone { query: "uks".into(), scheme: Some(InputScheme::Tiger), forgotten_at_secs: ts + 10, reset_floor: 2 },
                    UserSyncForgetTombstone { query: "水汞".into(), scheme: Some(InputScheme::Tiger), forgotten_at_secs: ts + 10, reset_floor: 2 },
                ],
                ..UserSyncSnapshot::default()
            };
            let snap_c = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: ts + 20,
                personal_entities: vec![UserSyncPersonalEntity {
                    raw_code: "aabb".into(),
                    surface: "甲乙".into(),
                    effective_weight: 2.2,
                    confirmations: 1,
                    updated_at: ts + 20,
                    write_gen: 3,
                    orig_weight: None,
                }],
                habits: vec![UserSyncHabit {
                    raw_code: "uks".into(),
                    context_prev: "水".into(),
                    surface: "汞".into(),
                    pos_hits: 1,
                    locked_hits: 1,
                    neg_hits: 0,
                    updated_at: ts + 20,
                    effective_weight: Some(1.6),
                    write_gen: 3,
                    orig_weight: None,
                }],
                bigrams: vec![UserSyncBigram {
                    scheme: InputScheme::Tiger,
                    left_char: "水".into(),
                    right_char: "汞".into(),
                    hits: 2,
                    updated_at: ts + 20,
                    effective_weight: Some(0.45),
                    write_gen: 3,
                    orig_weight: None,
                }],
                negative_feedback: vec![UserSyncNegativeFeedback {
                    raw_code: "aabb".into(),
                    rejected_surface: "假乙".into(),
                    preferred_surface: "甲乙".into(),
                    count: 1,
                    updated_at: ts + 20,
                    effective_weight: Some(1.4),
                    write_gen: 3,
                    orig_weight: None,
                }],
                ..UserSyncSnapshot::default()
            };
            let snaps = [&snap_a, &snap_b, &snap_c];
            let perms: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
            for (pi, p) in perms.iter().enumerate() {
                let db = TempDb::new(&format!("r3_b1_perm_{pi}"));
                {
                    let st = UserStore::open(db.path()).unwrap();
                    for &idx in p {
                        st.import_sync_snapshot(snaps[idx]).unwrap();
                    }
                    let ents = ents_def(&st, "aabb");
                    assert_eq!(ents.len(), 1, "B1 perm {p:?}: C must survive");
                    assert!((ents[0].1 - 2.2).abs() < 1e-9 && ents[0].2 == 1, "B1 perm {p:?}: got {:?}", ents[0]);
                    assert!((st.query_span_delta(Some('水'), "uks", "汞") - 1.6).abs() < 1e-9, "B1 perm {p:?}: habit mismatch");
                    assert!((st.query_bigram_bonus_for_scheme(InputScheme::Tiger, '水', '汞') - 0.45).abs() < 1e-9, "B1 perm {p:?}: bigram mismatch");
                    assert!((st.paired_rejection_penalty_only("aabb", "假乙") - compute_paired_rejection_penalty_only(1.4)).abs() < 1e-9, "B1 perm {p:?}: neg_feedback mismatch");
                    let exp = st.export_sync_snapshot();
                    assert_eq!(exp.negative_feedback.len(), 1);
                    assert_eq!(exp.negative_feedback[0].count, 1);
                    assert!((exp.negative_feedback[0].effective_weight.unwrap() - 1.4).abs() < 1e-9);
                    st.flush_checked().unwrap();
                }
                let reopened = UserStore::open(db.path()).unwrap();
                let ents = ents_def(&reopened, "aabb");
                assert_eq!(ents.len(), 1, "B1 reopen perm {p:?}: C must survive");
                assert!((ents[0].1 - 2.2).abs() < 1e-9 && ents[0].2 == 1);
                assert!((reopened.query_span_delta(Some('水'), "uks", "汞") - 1.6).abs() < 1e-9);
                assert!((reopened.query_bigram_bonus_for_scheme(InputScheme::Tiger, '水', '汞') - 0.45).abs() < 1e-9);
                assert!((reopened.paired_rejection_penalty_only("aabb", "假乙") - compute_paired_rejection_penalty_only(1.4)).abs() < 1e-9);
            }
        }

        // B2: SQLite v3 -> v4 migration with BOTH nonzero `cleared_before_epoch` AND `reset_floor = 10`
        // (from subsequent Mohu-only clears / single forgets under `046a878`) must neutralize `reset_floor`
        // to 0 while retaining `cleared_before_epoch` and seeding `causal_gen >= 10`.
        {
            let _clock_guard = ClockResetGuard::lock();
            let db = TempDb::new("r3_b2_v3_migration");
            let t_global_clear = 1_781_000_000u64;
            set_now_unix_secs(t_global_clear + 100);
            {
                let seed_st = UserStore::open(db.path()).unwrap();
                seed_st.flush_checked().unwrap();
            }
            {
                let conn = rusqlite::Connection::open(db.path()).unwrap();
                conn.execute_batch(&format!(
                    "DROP TABLE user_bigrams;
                     CREATE TABLE user_bigrams (left_char TEXT NOT NULL, right_char TEXT NOT NULL, hits INTEGER NOT NULL DEFAULT 0, weight REAL NOT NULL DEFAULT 0.0, last_tick INTEGER NOT NULL DEFAULT 0, updated_at INTEGER NOT NULL, PRIMARY KEY (left_char, right_char));
                     INSERT OR REPLACE INTO store_meta VALUES ('schema_version', '3');
                     INSERT OR REPLACE INTO store_meta VALUES ('cleared_before_epoch', '{t_global_clear}');
                     INSERT OR REPLACE INTO store_meta VALUES ('reset_floor', '10');
                     DELETE FROM store_meta WHERE key = 'causal_gen';"
                ))
                .unwrap();
            }
            let upgraded = UserStore::open(db.path()).unwrap();
            let exported = upgraded.export_sync_snapshot();
            assert_eq!(exported.cleared_before_epoch, t_global_clear, "B2: global clear epoch preserved");
            assert_eq!(exported.reset_floor, 0, "B2: ambiguous legacy v3 reset_floor must be neutralized to 0");

            // Local write on upgraded device advances causal_gen past legacy 10.
            let eop = upgraded.record_personal_entity("ccdd", "丙丁", Some(2.0)).unwrap();
            assert!(eop.cas_expected.unwrap().write_gen >= 11, "B2: causal_gen must preserve legacy old_rf=10");

            // Peer holding a Tiger entity written AFTER `t_global_clear` with `write_gen = 5`, plus one written BEFORE.
            let peer = UserStore::open_in_memory().unwrap();
            peer.import_sync_snapshot(&UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: t_global_clear + 50,
                personal_entities: vec![
                    UserSyncPersonalEntity {
                        raw_code: "aabb".into(),
                        surface: "甲乙".into(),
                        effective_weight: 2.5,
                        confirmations: 1,
                        updated_at: t_global_clear + 20,
                        write_gen: 5,
                        orig_weight: None,
                    },
                    UserSyncPersonalEntity {
                        raw_code: "eeff".into(),
                        surface: "戊己".into(),
                        effective_weight: 2.5,
                        confirmations: 1,
                        updated_at: t_global_clear - 20,
                        write_gen: 2,
                        orig_weight: None,
                    },
                ],
                ..UserSyncSnapshot::default()
            })
            .unwrap();
            peer.import_sync_snapshot(&exported).unwrap();
            assert_eq!(ents_def(&peer, "aabb").len(), 1, "B2: post-clear Tiger entity(gen=5) must survive upgraded v3 snapshot");
            assert!(ents_def(&peer, "eeff").is_empty(), "B2: pre-clear Tiger entity must still be suppressed by cleared_before_epoch");
        }

        // B3: Lossless cross-table batch undo at 10-per-code AND 256-per-scheme boundaries (memory + SQLite)
        // plus stage-then-promote in one batch.
        {
            let reg = encode_regime_tag(true, true, false, 0);
            // 1. 10-per-code fanout boundary: 10 drafts under `"aabb"`, batch [promote A, stage B] -> undo restores exact 10 drafts!
            let db10 = TempDb::new("r3_b3_code10");
            let cjk10 = ["甲零", "甲一", "甲二", "甲三", "甲四", "甲五", "甲六", "甲七", "甲八", "甲九"];
            {
                let st = UserStore::open(db10.path()).unwrap();
                for s in cjk10 {
                    st.advance_commit_tick();
                    st.record_draft_or_promote_with_regime_and_half_life_ticks(
                        "aabb", s, None, reg, DEFAULT_HABIT_HALF_LIFE_TICKS,
                    );
                }
                assert_eq!(st.lookup_personal_and_draft_entities_with_half_life_ticks("aabb", DEFAULT_HABIT_HALF_LIFE_TICKS).len(), 10);
                let batch = LearningCommitBatch {
                    advance_tick: true,
                    actions: vec![
                        LearningBatchAction::DraftOrPromote {
                            raw_code: "aabb".into(),
                            surface: "甲零".into(),
                            jump_nats: Some(2.0),
                            regime_tag: reg,
                            mode: DraftWriteMode::PromoteActiveOnly,
                            dependent_rejections: Vec::new(),
                        },
                        LearningBatchAction::DraftOrPromote {
                            raw_code: "aabb".into(),
                            surface: "新乙".into(),
                            jump_nats: None,
                            regime_tag: reg,
                            mode: DraftWriteMode::StageOnly,
                            dependent_rejections: Vec::new(),
                        },
                    ],
                };
                let (_t, batch_undo) = st.apply_learning_commit_batch(&batch, DEFAULT_HABIT_HALF_LIFE_TICKS);
                assert_eq!(ents_def(&st, "aabb").len(), 1);
                assert!(st.has_active_draft_phrase("aabb", "新乙"));
                assert!(!st.has_active_draft_phrase("aabb", "甲零"));
                revert_def(&st, &batch_undo);
                assert!(ents_def(&st, "aabb").is_empty(), "B3(10): promoted entity must be removed");
                assert!(!st.has_active_draft_phrase("aabb", "新乙"), "B3(10): staged sibling draft must be removed");
                for s in cjk10 {
                    assert!(st.has_active_draft_phrase("aabb", s), "B3(10): draft {s} must be restored");
                }
                st.flush_checked().unwrap();
            }
            let reopened10 = UserStore::open(db10.path()).unwrap();
            assert!(ents_def(&reopened10, "aabb").is_empty());
            assert!(!reopened10.has_active_draft_phrase("aabb", "新乙"));
            for s in cjk10 {
                assert!(reopened10.has_active_draft_phrase("aabb", s), "B3(10) SQLite reopen: draft {s} missing");
            }

            // 2. 256-per-scheme boundary: 256 Tiger drafts, batch [promote t0000, stage t0256] -> undo restores exact 256 drafts!
            let db256 = TempDb::new("r3_b3_scheme256");
            {
                let st = UserStore::open(db256.path()).unwrap();
                for i in 0..MAX_DRAFT_PHRASES_PER_SCHEME {
                    st.advance_commit_tick();
                    st.record_draft_or_promote_with_regime_and_half_life_ticks(
                        &format!("t{i:04}"), "奇蛋", None, reg, DEFAULT_HABIT_HALF_LIFE_TICKS,
                    );
                }
                let batch = LearningCommitBatch {
                    advance_tick: true,
                    actions: vec![
                        LearningBatchAction::DraftOrPromote {
                            raw_code: "t0000".into(),
                            surface: "奇蛋".into(),
                            jump_nats: Some(2.0),
                            regime_tag: reg,
                            mode: DraftWriteMode::PromoteActiveOnly,
                            dependent_rejections: Vec::new(),
                        },
                        LearningBatchAction::DraftOrPromote {
                            raw_code: "t0256".into(),
                            surface: "奇蛋".into(),
                            jump_nats: None,
                            regime_tag: reg,
                            mode: DraftWriteMode::StageOnly,
                            dependent_rejections: Vec::new(),
                        },
                    ],
                };
                let (_, u) = st.apply_learning_commit_batch(&batch, DEFAULT_HABIT_HALF_LIFE_TICKS);
                assert_eq!(ents_def(&st, "t0000").len(), 1);
                assert!(st.has_active_draft_phrase("t0256", "奇蛋"));
                revert_def(&st, &u);
                assert!(ents_def(&st, "t0000").is_empty());
                assert!(!st.has_active_draft_phrase("t0256", "奇蛋"));
                for i in 0..MAX_DRAFT_PHRASES_PER_SCHEME {
                    assert!(st.has_active_draft_phrase(&format!("t{i:04}"), "奇蛋"), "B3(256): draft t{i:04} lost");
                }
                st.flush_checked().unwrap();
            }
            let reopened256 = UserStore::open(db256.path()).unwrap();
            assert!(ents_def(&reopened256, "t0000").is_empty());
            assert!(!reopened256.has_active_draft_phrase("t0256", "奇蛋"));
            for i in 0..MAX_DRAFT_PHRASES_PER_SCHEME {
                assert!(reopened256.has_active_draft_phrase(&format!("t{i:04}"), "奇蛋"), "B3(256) SQLite reopen: draft t{i:04} lost");
            }

            // 3. Stage-then-promote same draft in a single batch -> undo leaves clean empty state.
            {
                let st = UserStore::open_in_memory().unwrap();
                let batch = LearningCommitBatch {
                    advance_tick: true,
                    actions: vec![
                        LearningBatchAction::DraftOrPromote {
                            raw_code: "mztc".into(),
                            surface: "奇蛋".into(),
                            jump_nats: None,
                            regime_tag: reg,
                            mode: DraftWriteMode::StageOnly,
                            dependent_rejections: Vec::new(),
                        },
                        LearningBatchAction::DraftOrPromote {
                            raw_code: "mztc".into(),
                            surface: "奇蛋".into(),
                            jump_nats: Some(2.0),
                            regime_tag: reg,
                            mode: DraftWriteMode::PromoteActiveOnly,
                            dependent_rejections: Vec::new(),
                        },
                    ],
                };
                let (_, u) = st.apply_learning_commit_batch(&batch, DEFAULT_HABIT_HALF_LIFE_TICKS);
                assert_eq!(ents_def(&st, "mztc").len(), 1);
                revert_def(&st, &u);
                assert!(ents_def(&st, "mztc").is_empty(), "B3(stage+promote): entity must be undone");
                assert!(!st.has_active_draft_phrase("mztc", "奇蛋"), "B3(stage+promote): draft must also be undone");
            }
        }

        // B5 (store): `DraftWriteMode::StageOnly` refuses to increment/promote an active draft or existing entity.
        {
            let st = UserStore::open_in_memory().unwrap();
            let reg = encode_regime_tag(true, true, false, 0);
            let b1 = LearningCommitBatch {
                advance_tick: true,
                actions: vec![LearningBatchAction::DraftOrPromote {
                    raw_code: "mohu_zrm:qytada".into(),
                    surface: "请她打".into(),
                    jump_nats: None,
                    regime_tag: reg,
                    mode: DraftWriteMode::StageOnly,
                    dependent_rejections: Vec::new(),
                }],
            };
            let (_, u1) = st.apply_learning_commit_batch(&b1, DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert!(!u1.is_empty());
            assert!(st.has_active_draft_phrase("mohu_zrm:qytada", "请她打"));
            assert!(ents_def(&st, "mohu_zrm:qytada").is_empty());

            // Second StageOnly call on same active draft MUST be an atomic no-op!
            let (_, u2) = st.apply_learning_commit_batch(&b1, DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert!(u2.is_empty(), "B5: StageOnly must NOT mutate or promote an active draft");
            assert!(ents_def(&st, "mohu_zrm:qytada").is_empty(), "B5: active draft must NOT be promoted by StageOnly");
            assert!(st.has_active_draft_phrase("mohu_zrm:qytada", "请她打"));

            // Existing confirmed entity also ignored by StageOnly.
            st.record_personal_entity("aabb", "甲乙", Some(2.0)).unwrap();
            let b_ent = LearningCommitBatch {
                advance_tick: true,
                actions: vec![LearningBatchAction::DraftOrPromote {
                    raw_code: "aabb".into(),
                    surface: "甲乙".into(),
                    jump_nats: None,
                    regime_tag: reg,
                    mode: DraftWriteMode::StageOnly,
                    dependent_rejections: Vec::new(),
                }],
            };
            let (_, u3) = st.apply_learning_commit_batch(&b_ent, DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert!(u3.is_empty(), "B5: StageOnly must ignore existing confirmed entity");
            assert!(!st.has_active_draft_phrase("aabb", "甲乙"));
        }

        // M1: Equal-provenance signed habit join is 100% associative/commutative across mixed signs!
        {
            let ts = 1_782_000_000u64;
            let mk_snap = |w: f64, pos: u32, lock: u32, neg: u32| UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: ts,
                habits: vec![UserSyncHabit {
                    raw_code: "ci".into(),
                    context_prev: "看".into(),
                    surface: "词".into(),
                    pos_hits: pos,
                    locked_hits: lock,
                    neg_hits: neg,
                    updated_at: ts,
                    effective_weight: Some(w),
                    write_gen: 7,
                    orig_weight: None,
                }],
                ..UserSyncSnapshot::default()
            };
            let snap_a = mk_snap(1.0, 10, 1, 0);
            let snap_b = mk_snap(-2.0, 0, 0, 3);
            let snap_c = mk_snap(3.0, 2, 1, 0);
            let snaps = [&snap_a, &snap_b, &snap_c];
            let perms: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
            let mut results = Vec::new();
            for p in perms {
                let st = UserStore::open_in_memory().unwrap();
                for &idx in &p {
                    st.import_sync_snapshot(snaps[idx]).unwrap();
                }
                let exp = st.export_sync_snapshot();
                assert_eq!(exp.habits.len(), 1);
                let h = &exp.habits[0];
                results.push((h.effective_weight.unwrap(), h.pos_hits, h.locked_hits, h.neg_hits));
            }
            for (i, r) in results.iter().enumerate() {
                assert!((r.0 - 3.0).abs() < 1e-9 && r.1 == 2 && r.2 == 1 && r.3 == 0, "M1 perm #{i}: expected C(3.0, 2, 1, 0), got {r:?}");
            }
        }

        // M2: Older sync snapshot losing to local rows across ALL 4 CAS-protected tables leaves
        // local slots bit-exact untouched so active CAS undo remains valid even after tick advances!
        {
            let _clock_guard = ClockResetGuard::lock();
            let t0 = 1_783_000_000u64;
            set_now_unix_secs(t0 + 100);
            let st = UserStore::open_in_memory().unwrap();
            let batch = LearningCommitBatch {
                advance_tick: true,
                actions: vec![
                    LearningBatchAction::SpanOverride(cspan_jump(Some('看'), "ci", "词", None, 2.0)),
                    LearningBatchAction::PairedCorrection { raw_code: "aabb".into(), rejected: "假乙".into(), preferred: "甲乙".into() },
                    LearningBatchAction::PersonalEntity { raw_code: "aabb".into(), surface: "甲乙".into(), jump_nats: Some(2.5) },
                ],
            };
            let (_tick1, undo) = st.apply_learning_commit_batch(&batch, DEFAULT_HABIT_HALF_LIFE_TICKS);
            // Advance logical tick to simulate another session committing unrelated turns.
            st.advance_commit_tick();
            st.advance_commit_tick();

            // Import strictly older rows for all 4 tables (`updated_at = t0 < t0 + 100`).
            let older_snap = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: t0,
                habits: vec![UserSyncHabit {
                    raw_code: "ci".into(),
                    context_prev: "看".into(),
                    surface: "词".into(),
                    pos_hits: 1,
                    locked_hits: 0,
                    neg_hits: 0,
                    updated_at: t0,
                    effective_weight: Some(0.5),
                    write_gen: 1,
                    orig_weight: None,
                }],
                bigrams: vec![UserSyncBigram {
                    scheme: InputScheme::Tiger,
                    left_char: "看".into(),
                    right_char: "词".into(),
                    hits: 1,
                    updated_at: t0,
                    effective_weight: Some(0.1),
                    write_gen: 1,
                    orig_weight: None,
                }],
                negative_feedback: vec![UserSyncNegativeFeedback {
                    raw_code: "aabb".into(),
                    rejected_surface: "假乙".into(),
                    preferred_surface: "甲乙".into(),
                    count: 1,
                    updated_at: t0,
                    effective_weight: Some(0.5),
                    write_gen: 1,
                    orig_weight: None,
                }],
                personal_entities: vec![UserSyncPersonalEntity {
                    raw_code: "aabb".into(),
                    surface: "甲乙".into(),
                    effective_weight: 1.0,
                    confirmations: 1,
                    updated_at: t0,
                    write_gen: 1,
                    orig_weight: None,
                }],
                ..UserSyncSnapshot::default()
            };
            st.import_sync_snapshot(&older_snap).unwrap();

            // Active CAS undo MUST still succeed across all 4 tables!
            revert_def(&st, &undo);
            assert_eq!(st.query_span_delta(Some('看'), "ci", "词"), 0.0, "M2: habit CAS undo must survive losing sync import");
            assert_eq!(st.query_bigram_bonus_for_scheme(InputScheme::Tiger, '看', '词'), 0.0, "M2: bigram CAS undo must survive losing sync import");
            assert_eq!(st.paired_rejection_penalty_only("aabb", "假乙"), 0.0, "M2: neg_feedback CAS undo must survive losing sync import");
            assert!(ents_def(&st, "aabb").is_empty(), "M2: entity CAS undo must survive losing sync import");
        }

        // M3: Closed generation domain `MAX_PERSISTENT_U64 = i64::MAX` under import -> local writes -> forget -> re-write -> SQLite reopen -> export -> re-import!
        {
            let _clock_guard = ClockResetGuard::lock();
            let t0 = 1_784_000_000u64;
            set_now_unix_secs(t0);
            let db_a = TempDb::new("r3_m3_max_gen_a");
            let exported_after_writes;
            {
                let st_a = UserStore::open(db_a.path()).unwrap();
                let boundary_snap = UserSyncSnapshot {
                    version: SYNC_SNAPSHOT_VERSION,
                    exported_at_secs: t0,
                    personal_entities: vec![UserSyncPersonalEntity {
                        raw_code: "aabb".into(),
                        surface: "甲乙".into(),
                        effective_weight: 2.5,
                        confirmations: 1,
                        updated_at: t0,
                        write_gen: MAX_PERSISTENT_U64,
                        orig_weight: None,
                    }],
                    ..UserSyncSnapshot::default()
                };
                st_a.import_sync_snapshot(&boundary_snap).unwrap();
                assert_eq!(ents_def(&st_a, "aabb").len(), 1);

                // Subsequent local write at same wall clock carries into (t0 + 1, 1) > (t0, MAX_PERSISTENT_U64).
                let e_local = st_a.record_personal_entity("ccdd", "丙丁", Some(2.0)).unwrap();
                let exp_local = e_local.cas_expected.unwrap();
                assert_eq!((exp_local.updated_at, exp_local.write_gen), (t0 + 1, 1));

                // Forget `"aabb"` at same wall clock, then re-write `"aabb"` -> HLC stays strictly monotonic > tombstone!
                st_a.forget_habit_for_scheme("aabb", Some(InputScheme::Tiger)).unwrap();
                assert!(ents_def(&st_a, "aabb").is_empty());
                let e_rewritten = st_a.record_personal_entity("aabb", "甲乙", Some(3.0)).unwrap();
                assert!(e_rewritten.cas_expected.unwrap().updated_at > t0, "M3: HLC must advance past saturated gen ts");
                st_a.flush_checked().unwrap();
            }
            let reopened_a = UserStore::open(db_a.path()).unwrap();
            assert_eq!(ents_def(&reopened_a, "aabb").len(), 1);
            assert_eq!(ents_def(&reopened_a, "ccdd").len(), 1);
            exported_after_writes = reopened_a.export_sync_snapshot();

            // Fresh device B MUST accept exported snapshot cleanly and persist across SQLite reopen!
            let db_b = TempDb::new("r3_m3_max_gen_b");
            {
                let st_b = UserStore::open(db_b.path()).unwrap();
                st_b.import_sync_snapshot(&exported_after_writes).expect("M3: exported max-gen snapshot must be re-importable");
                assert_eq!(ents_def(&st_b, "aabb").len(), 1);
                assert_eq!(ents_def(&st_b, "ccdd").len(), 1);
                st_b.flush_checked().unwrap();
            }
            let reopened_b = UserStore::open(db_b.path()).unwrap();
            assert_eq!(ents_def(&reopened_b, "aabb").len(), 1);
            assert_eq!(ents_def(&reopened_b, "ccdd").len(), 1);
        }
    }

    #[test]
    fn round4_store_b1_b2_m1_m2_m3_m4_regressions() {
        let _clock_guard = ClockResetGuard::lock();

        // B1: Future-dated import (T+60, gen=7) across ALL 4 synced tables -> backward clock local
        // confirmation at T -> stale replay does NOT overwrite -> forget at T -> stale replay does
        // NOT resurrect -> SQLite reopen + undo preserves durable HLC!
        {
            let t = 1_785_000_000u64;
            set_now_unix_secs(t);
            let db = TempDb::new("r4_b1_hlc_skew");
            let future_snap = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: t + 60,
                habits: vec![UserSyncHabit {
                    raw_code: "ci".into(),
                    context_prev: "看".into(),
                    surface: "词".into(),
                    pos_hits: 1,
                    locked_hits: 0,
                    neg_hits: 0,
                    updated_at: t + 60,
                    effective_weight: Some(1.2),
                    write_gen: 7,
                    orig_weight: None,
                }],
                bigrams: vec![UserSyncBigram {
                    scheme: InputScheme::Tiger,
                    left_char: "看".into(),
                    right_char: "词".into(),
                    hits: 1,
                    updated_at: t + 60,
                    effective_weight: Some(0.3),
                    write_gen: 7,
                    orig_weight: None,
                }],
                negative_feedback: vec![UserSyncNegativeFeedback {
                    raw_code: "aabb".into(),
                    rejected_surface: "假乙".into(),
                    preferred_surface: "甲乙".into(),
                    count: 1,
                    updated_at: t + 60,
                    effective_weight: Some(1.0),
                    write_gen: 7,
                    orig_weight: None,
                }],
                personal_entities: vec![UserSyncPersonalEntity {
                    raw_code: "aabb".into(),
                    surface: "甲乙".into(),
                    effective_weight: 2.0,
                    confirmations: 1,
                    updated_at: t + 60,
                    write_gen: 7,
                    orig_weight: None,
                }],
                ..UserSyncSnapshot::default()
            };
            {
                let st = UserStore::open(db.path()).unwrap();
                st.import_sync_snapshot(&future_snap).unwrap();

                // Backward clock local reconfirmation across all 4 tables at wall time T (< T+60):
                let batch = LearningCommitBatch {
                    advance_tick: true,
                    actions: vec![
                        LearningBatchAction::SpanOverride(cspan_jump(Some('看'), "ci", "词", None, 2.0)),
                        LearningBatchAction::PairedCorrection { raw_code: "aabb".into(), rejected: "假乙".into(), preferred: "甲乙".into() },
                        LearningBatchAction::PersonalEntity { raw_code: "aabb".into(), surface: "甲乙".into(), jump_nats: Some(2.5) },
                    ],
                };
                let (_, _u) = st.apply_learning_commit_batch(&batch, DEFAULT_HABIT_HALF_LIFE_TICKS);
                // Reimporting future_snap MUST NOT overwrite the newer local confirmation (confirmations stays 2).
                st.import_sync_snapshot(&future_snap).unwrap();
                assert_eq!(ents_def(&st, "aabb")[0].2, 2, "B1: future_snap must not overwrite newer local confirmation");

                // Forget across all 4 tables at wall time T (even after moving clock further backward to T-30!).
                set_now_unix_secs(t - 30);
                st.forget_habit_for_scheme("aabb", Some(InputScheme::Tiger)).unwrap();
                st.forget_habit_for_scheme("ci", Some(InputScheme::Tiger)).unwrap();
                st.forget_habit_for_scheme("看词", Some(InputScheme::Tiger)).unwrap();
                assert!(ents_def(&st, "aabb").is_empty());
                assert_eq!(st.query_span_delta(Some('看'), "ci", "词"), 0.0);
                assert_eq!(st.query_bigram_bonus_for_scheme(InputScheme::Tiger, '看', '词'), 0.0);
                assert_eq!(st.paired_rejection_penalty_only("aabb", "假乙"), 0.0);

                // Reimporting future_snap MUST NOT resurrect ANY of the 4 forgotten tables!
                st.import_sync_snapshot(&future_snap).unwrap();
                assert!(ents_def(&st, "aabb").is_empty(), "B1: entity resurrected after skew forget");
                assert_eq!(st.query_span_delta(Some('看'), "ci", "词"), 0.0, "B1: habit resurrected after skew forget");
                assert_eq!(st.query_bigram_bonus_for_scheme(InputScheme::Tiger, '看', '词'), 0.0, "B1: bigram resurrected");
                assert_eq!(st.paired_rejection_penalty_only("aabb", "假乙"), 0.0, "B1: neg_feedback resurrected");
                st.flush_checked().unwrap();
            }
            // SQLite reopen + undo must still preserve durable HLC >= T+60!
            set_now_unix_secs(t - 100);
            let reopened = UserStore::open(db.path()).unwrap();
            reopened.import_sync_snapshot(&future_snap).unwrap();
            assert!(ents_def(&reopened, "aabb").is_empty(), "B1 SQLite reopen: entity resurrected");
            let eop = reopened.record_personal_entity("ccdd", "丙丁", Some(2.0)).unwrap();
            let slot = eop.cas_expected.unwrap();
            assert!(slot.updated_at >= t + 60, "B1 SQLite reopen: durable HLC must stay >= T+60, got {}", slot.updated_at);
            let mut u = CommitUndoOps::default();
            u.push_entity(eop);
            revert_def(&reopened, &u);
            let eop2 = reopened.record_personal_entity("eeff", "戊己", Some(2.0)).unwrap();
            assert!(
                (eop2.cas_expected.unwrap().updated_at, eop2.cas_expected.unwrap().write_gen) > (slot.updated_at, slot.write_gen),
                "B1: undo must NOT roll back durable HLC"
            );
        }

        // B2: Legacy 046a878 v2 snapshot AND SQLite v3 migration same-second post-clear write survival
        // for scheme floors AND forget tombstones (`updated_at = T+1, write_gen = 0` vs floor `(T+1, 1)`).
        {
            let t = 1_786_000_000u64;
            set_now_unix_secs(t + 50);
            // (a) Legacy v2 snapshot with scheme_floor(T+1, 1) + forget_tombstone(T+1, 1) + same-second post-clear writes (T+1, 0) + pre-clear (T, 0).
            let legacy_v2 = UserSyncSnapshot {
                version: 2,
                exported_at_secs: t + 1,
                cleared_before_epoch: 0,
                reset_floor: 2,
                scheme_floors: vec![UserSyncSchemeFloor {
                    scheme: InputScheme::Tiger,
                    cleared_before_epoch: t + 1,
                    reset_floor: 1,
                }],
                forget_tombstones: vec![UserSyncForgetTombstone {
                    query: "ccdd".into(),
                    scheme: Some(InputScheme::Tiger),
                    forgotten_at_secs: t + 2,
                    reset_floor: 2,
                }],
                personal_entities: vec![
                    UserSyncPersonalEntity { raw_code: "aabb".into(), surface: "甲乙".into(), effective_weight: 2.5, confirmations: 1, updated_at: t + 1, write_gen: 0, orig_weight: None },
                    UserSyncPersonalEntity { raw_code: "eeff".into(), surface: "戊己".into(), effective_weight: 2.5, confirmations: 1, updated_at: t, write_gen: 0, orig_weight: None },
                    UserSyncPersonalEntity { raw_code: "ccdd".into(), surface: "丙丁".into(), effective_weight: 2.5, confirmations: 1, updated_at: t + 2, write_gen: 0, orig_weight: None },
                ],
                ..UserSyncSnapshot::default()
            };
            let st_v2 = UserStore::open_in_memory().unwrap();
            st_v2.import_sync_snapshot(&legacy_v2).unwrap();
            assert_eq!(ents_def(&st_v2, "aabb").len(), 1, "B2(v2): same-second post-clear entity (T+1, 0) must survive legacy scheme_floor (T+1, 1)");
            assert!(ents_def(&st_v2, "eeff").is_empty(), "B2(v2): pre-clear entity (T, 0) must remain suppressed");
            assert_eq!(ents_def(&st_v2, "ccdd").len(), 1, "B2(v2): same-second post-forget rewrite (T+2, 0) must survive legacy forget_tombstone (T+2, 2)");
            let exp_v2 = st_v2.export_sync_snapshot();
            assert_eq!(exp_v2.scheme_floors[0].reset_floor, 0);
            assert_eq!(exp_v2.forget_tombstones[0].reset_floor, 0);

            // (b) Legacy v3 SQLite migration with same-second post-clear entity + subsequent peer sync!
            let db = TempDb::new("r4_b2_v3_scheme_floor");
            {
                let seed = UserStore::open(db.path()).unwrap();
                seed.flush_checked().unwrap();
            }
            {
                let conn = rusqlite::Connection::open(db.path()).unwrap();
                conn.execute_batch(&format!(
                    "DROP TABLE user_bigrams;
                     CREATE TABLE user_bigrams (left_char TEXT NOT NULL, right_char TEXT NOT NULL, hits INTEGER NOT NULL DEFAULT 0, weight REAL NOT NULL DEFAULT 0.0, last_tick INTEGER NOT NULL DEFAULT 0, updated_at INTEGER NOT NULL, PRIMARY KEY (left_char, right_char));
                     INSERT OR REPLACE INTO store_meta VALUES ('schema_version', '3');
                     INSERT OR REPLACE INTO store_meta VALUES ('reset_floor', '5');
                     DELETE FROM store_meta WHERE key IN ('causal_gen', 'hlc_ts');
                     INSERT OR REPLACE INTO sync_scheme_floors VALUES ('tiger', {}, 4);
                     INSERT OR REPLACE INTO sync_forget_tombstones VALUES ('ccdd', 'tiger', {}, 5);
                     INSERT OR REPLACE INTO personal_entities VALUES ('aabb', '甲乙', 2.5, 1, 1, {}, 0, 2.5);
                     INSERT OR REPLACE INTO personal_entities VALUES ('ccdd', '丙丁', 2.5, 1, 1, {}, 0, 2.5);",
                    t + 1, t + 2, t + 1, t + 2
                ))
                .unwrap();
            }
            let upgraded = UserStore::open(db.path()).unwrap();
            assert_eq!(ents_def(&upgraded, "aabb").len(), 1);
            assert_eq!(ents_def(&upgraded, "ccdd").len(), 1);
            let exp_upg = upgraded.export_sync_snapshot();
            assert_eq!(exp_upg.scheme_floors[0].reset_floor, 0, "B2(v3): migrated scheme_floor reset_floor must be 0");
            assert_eq!(exp_upg.forget_tombstones[0].reset_floor, 0, "B2(v3): migrated forget_tombstone reset_floor must be 0");
            let peer = UserStore::open_in_memory().unwrap();
            peer.import_sync_snapshot(&exp_upg).unwrap();
            assert_eq!(ents_def(&peer, "aabb").len(), 1, "B2(v3->sync): same-second post-clear entity must survive sync to peer");
            assert_eq!(ents_def(&peer, "ccdd").len(), 1, "B2(v3->sync): same-second post-forget entity must survive sync to peer");
        }

        // M1/M4: Malformed non-empty externally tampered `CommitUndoOps.action_order` must be
        // rejected cleanly as a no-op BEFORE mutating any cache or SQLite state (M4), while
        // genuinely empty legacy `action_order` uses the grouped compatibility fallback.
        {
            let db = TempDb::new("r4_m1_malformed_undo");
            {
                let st = UserStore::open(db.path()).unwrap();
                let batch = LearningCommitBatch {
                    advance_tick: true,
                    actions: vec![
                        LearningBatchAction::SpanOverride(cspan_jump(Some('看'), "ci", "词", None, 2.0)),
                        LearningBatchAction::PersonalEntity { raw_code: "aabb".into(), surface: "甲乙".into(), jump_nats: Some(2.0) },
                    ],
                };
                let (_, mut undo) = st.apply_learning_commit_batch(&batch, DEFAULT_HABIT_HALF_LIFE_TICKS);
                // Tamper with action_order keeping total length equal (same-length wrong table multiplicities!).
                let bad_len = undo.action_order.len();
                undo.action_order = vec![UndoTable::Draft; bad_len];
                revert_def(&st, &undo);
                assert_eq!(ents_def(&st, "aabb").len(), 1, "M4: malformed non-empty action_order must reject as no-op");
                assert!(st.query_span_delta(Some('看'), "ci", "词") > 0.0, "M4: malformed non-empty action_order must not mutate habit");
                assert!(st.query_bigram_bonus_for_scheme(InputScheme::Tiger, '看', '词') > 0.0, "M4: malformed non-empty action_order must not mutate bigram");
                // Genuine empty legacy `action_order` still runs grouped compatibility fallback cleanly.
                undo.action_order.clear();
                revert_def(&st, &undo);
                assert!(ents_def(&st, "aabb").is_empty(), "M4: legacy empty action_order fallback must cleanly undo entity");
                assert_eq!(st.query_span_delta(Some('看'), "ci", "词"), 0.0, "M4: legacy empty action_order fallback must cleanly undo habit");
                assert_eq!(st.query_bigram_bonus_for_scheme(InputScheme::Tiger, '看', '词'), 0.0, "M4: legacy empty action_order fallback must cleanly undo bigram");
                st.flush_checked().unwrap();
            }
            let reopened = UserStore::open(db.path()).unwrap();
            assert!(ents_def(&reopened, "aabb").is_empty(), "M1 SQLite reopen: rollback must persist cleanly");
        }

        // M2: Combined `(i64::MAX, i64::MAX)` floor rejected before mutating state; repeated same-second
        // writes after generation saturation `(t0, i64::MAX)` carry to `(t0+1, 1) < (t0+1, 2) < (t0+1, 3)`.
        {
            let t0 = 1_787_000_000u64;
            set_now_unix_secs(t0);
            let st = UserStore::open_in_memory().unwrap();
            st.record_personal_entity("aabb", "甲乙", Some(2.0)).unwrap();
            let exhausted = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: t0,
                cleared_before_epoch: MAX_PERSISTENT_U64,
                reset_floor: MAX_PERSISTENT_U64,
                ..UserSyncSnapshot::default()
            };
            assert!(st.import_sync_snapshot(&exhausted).is_err(), "M2: (i64::MAX, i64::MAX) floor must be rejected");
            assert_eq!(ents_def(&st, "aabb").len(), 1, "M2: rejected snapshot must not mutate store");

            // Repeated same-second writes after gen saturation:
            let sat = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: t0,
                cleared_before_epoch: t0,
                reset_floor: MAX_PERSISTENT_U64,
                ..UserSyncSnapshot::default()
            };
            st.import_sync_snapshot(&sat).unwrap();
            let e1 = st.record_personal_entity("ccdd", "丙丁", Some(2.0)).unwrap().cas_expected.unwrap();
            let e2 = st.record_personal_entity("eeff", "戊己", Some(2.0)).unwrap().cas_expected.unwrap();
            let e3 = st.record_personal_entity("gghh", "庚辛", Some(2.0)).unwrap().cas_expected.unwrap();
            assert_eq!((e1.updated_at, e1.write_gen), (t0 + 1, 1));
            assert_eq!((e2.updated_at, e2.write_gen), (t0 + 1, 2));
            assert_eq!((e3.updated_at, e3.write_gen), (t0 + 1, 3));
            // Re-importing the saturated floor must NOT suppress any of e1/e2/e3!
            st.import_sync_snapshot(&sat).unwrap();
            assert_eq!((ents_def(&st, "ccdd").len(), ents_def(&st, "eeff").len(), ents_def(&st, "gghh").len()), (1, 1, 1));
        }

        // M3: Order-independent fanout convergence across ALL 6 permutations of A (10 habits @ 2.0),
        // B (11th habit X @ 1.0), C (newer A0 @ 0.5) + stale replay of A + SQLite reopen!
        {
            let ts = 1_788_000_000u64;
            let snap_a = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: ts,
                habits: (0..MAX_HABIT_FANOUT_PER_CTX)
                    .map(|i| UserSyncHabit {
                        raw_code: "fan".into(),
                        context_prev: "看".into(),
                        surface: format!("词{i}"),
                        pos_hits: 2,
                        locked_hits: 0,
                        neg_hits: 0,
                        updated_at: ts,
                        effective_weight: Some(2.0),
                        write_gen: 1,
                        orig_weight: None,
                    })
                    .collect(),
                ..UserSyncSnapshot::default()
            };
            let snap_b = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: ts,
                habits: vec![UserSyncHabit {
                    raw_code: "fan".into(),
                    context_prev: "看".into(),
                    surface: "新词X".into(),
                    pos_hits: 1,
                    locked_hits: 0,
                    neg_hits: 0,
                    updated_at: ts,
                    effective_weight: Some(1.0),
                    write_gen: 2,
                    orig_weight: None,
                }],
                ..UserSyncSnapshot::default()
            };
            let snap_c = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: ts + 5,
                habits: vec![UserSyncHabit {
                    raw_code: "fan".into(),
                    context_prev: "看".into(),
                    surface: "词0".into(),
                    pos_hits: 1,
                    locked_hits: 0,
                    neg_hits: 0,
                    updated_at: ts + 5,
                    effective_weight: Some(0.5),
                    write_gen: 3,
                    orig_weight: None,
                }],
                ..UserSyncSnapshot::default()
            };
            let snaps = [&snap_a, &snap_b, &snap_c];
            let perms: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
            for (pi, p) in perms.iter().enumerate() {
                let db = TempDb::new(&format!("r4_m3_perm_{pi}"));
                {
                    let st = UserStore::open(db.path()).unwrap();
                    for &idx in p {
                        st.import_sync_snapshot(snaps[idx]).unwrap();
                    }
                    // Stale replay of A must NOT resurrect weakened 词0 @ 2.0!
                    st.import_sync_snapshot(&snap_a).unwrap();
                    assert_eq!(st.summary().habit_count, MAX_HABIT_FANOUT_PER_CTX, "M3 perm #{pi}: active scoring view capped at 10");
                    assert_eq!(st.query_span_delta(Some('看'), "fan", "词0"), 0.0, "M3 perm #{pi}: weakened 词0 must fall outside active Top-10");
                    assert!((st.query_span_delta(Some('看'), "fan", "新词X") - 1.0).abs() < 1e-9, "M3 perm #{pi}: 新词X must enter active Top-10");
                    st.flush_checked().unwrap();
                }
                let reopened = UserStore::open(db.path()).unwrap();
                assert_eq!(reopened.summary().habit_count, MAX_HABIT_FANOUT_PER_CTX);
                assert_eq!(reopened.query_span_delta(Some('看'), "fan", "词0"), 0.0);
                assert!((reopened.query_span_delta(Some('看'), "fan", "新词X") - 1.0).abs() < 1e-9);
            }
        }

        // M4: Replaying identical snapshot after 1 half-life across ALL 4 tables must NOT refresh
        // decayed weights and MUST preserve CAS undo validity!
        {
            let ts = 1_789_000_000u64;
            set_now_unix_secs(ts);
            let st = UserStore::open_in_memory().unwrap();
            let batch = LearningCommitBatch {
                advance_tick: true,
                actions: vec![
                    LearningBatchAction::SpanOverride(cspan_jump(Some('看'), "ci", "词", None, 2.0)),
                    LearningBatchAction::PairedCorrection { raw_code: "aabb".into(), rejected: "假乙".into(), preferred: "甲乙".into() },
                    LearningBatchAction::PersonalEntity { raw_code: "aabb".into(), surface: "甲乙".into(), jump_nats: Some(2.5) },
                ],
            };
            let (_, undo) = st.apply_learning_commit_batch(&batch, DEFAULT_HABIT_HALF_LIFE_TICKS);
            let snap_initial = st.export_sync_snapshot();

            // Advance exactly 1 half-life (`10_000` ticks) -> effective weights halve!
            st.advance_commit_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS);
            let h_before = st.query_span_delta(Some('看'), "ci", "词");
            let b_before = st.query_bigram_bonus_for_scheme(InputScheme::Tiger, '看', '词');
            let n_before = st.paired_rejection_penalty_only("aabb", "假乙");
            let e_before = ents_def(&st, "aabb")[0].1;

            // Replay the EXACT unchanged snapshot exported at tick 1!
            st.import_sync_snapshot(&snap_initial).unwrap();
            assert!((st.query_span_delta(Some('看'), "ci", "词") - h_before).abs() < 1e-12, "M4: habit decay refreshed on replay");
            assert!((st.query_bigram_bonus_for_scheme(InputScheme::Tiger, '看', '词') - b_before).abs() < 1e-12, "M4: bigram decay refreshed on replay");
            assert!((st.paired_rejection_penalty_only("aabb", "假乙") - n_before).abs() < 1e-12, "M4: neg_feedback decay refreshed on replay");
            assert!((ents_def(&st, "aabb")[0].1 - e_before).abs() < 1e-12, "M4: entity decay refreshed on replay");

            // Original CAS undo MUST still succeed across all 4 tables!
            revert_def(&st, &undo);
            assert_eq!(st.query_span_delta(Some('看'), "ci", "词"), 0.0, "M4: habit CAS undo broken by replay");
            assert_eq!(st.query_bigram_bonus_for_scheme(InputScheme::Tiger, '看', '词'), 0.0, "M4: bigram CAS undo broken by replay");
            assert_eq!(st.paired_rejection_penalty_only("aabb", "假乙"), 0.0, "M4: neg_feedback CAS undo broken by replay");
            assert!(ents_def(&st, "aabb").is_empty(), "M4: entity CAS undo broken by replay");
        }
    }

    #[test]
    fn round5_store_b4_m1_m2_m3_m4_m7_regressions() {
        let _clock_guard = ClockResetGuard::lock();

        // B4: Equal-provenance CRDT convergence across live decay + opposite-sign bidirectional
        // export/import + repeated exchange + SQLite reopen (plus v4->v5 migration check).
        {
            let t0 = 1_790_000_000u64;
            set_now_unix_secs(t0);
            let db_a = TempDb::new("r5_b4_peer_a");
            let db_b = TempDb::new("r5_b4_peer_b");
            let expected_eff: f64;
            let expected_ent_eff: f64;
            {
                let dev_a = UserStore::open(db_a.path()).unwrap();
                let dev_b = UserStore::open(db_b.path()).unwrap();

                // Write entity FIRST so BOTH devices get identical HLC provenance `(t0, gen=1)` on `aabb`,
                // then write the SAME contextual habit key at identical HLC provenance `(t0, gen=2)` with
                // opposite signs: A writes +1.450 (SpanOverride), B writes -1.8127 (NegativeFeedback).
                dev_a.record_personal_entity("aabb", "甲乙", Some(1.0)).unwrap(); // (t0, gen=1), weight 2.80
                dev_b.record_personal_entity("aabb", "甲乙", Some(3.0)).unwrap(); // (t0, gen=1), weight 4.80
                dev_a.record_commit(&[cspan(Some('看'), "ci", "词", None)], "看词"); // habit at (t0, gen=2)
                neg_def(&dev_b, &[(Some('看'), "ci".into(), "词".into())]); // habit at (t0, gen=2)

                let a_raw = dev_a.query_span_delta(Some('看'), "ci", "词");
                let b_raw = dev_b.query_span_delta(Some('看'), "ci", "词");
                assert!(a_raw > 1.4 && b_raw < -1.8, "B4 setup: expected A={a_raw} > 1.4, B={b_raw} < -1.8");

                // Advance BOTH devices by 1 half-life (10,000 ticks) before exchanging snapshots!
                dev_a.advance_commit_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS);
                dev_b.advance_commit_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS);
                expected_eff = dev_b.query_span_delta(Some('看'), "ci", "词");
                expected_ent_eff = ents_def(&dev_b, "aabb")[0].1;

                let snap_a1 = dev_a.export_sync_snapshot();
                let snap_b1 = dev_b.export_sync_snapshot();
                assert!(snap_a1.habits[0].orig_weight.unwrap() > 1.4);
                assert!(snap_b1.habits[0].orig_weight.unwrap() < -1.8);

                // Bidirectional exchange: BOTH must converge to B's stronger |-1.8127| negative habit & 4.80 entity!
                dev_a.import_sync_snapshot(&snap_b1).unwrap();
                dev_b.import_sync_snapshot(&snap_a1).unwrap();
                assert!((dev_a.query_span_delta(Some('看'), "ci", "词") - expected_eff).abs() < 1e-12, "B4: A must adopt winning negative habit after decay");
                assert!((dev_b.query_span_delta(Some('看'), "ci", "词") - expected_eff).abs() < 1e-12, "B4: B must retain winning negative habit");
                assert!((ents_def(&dev_a, "aabb")[0].1 - expected_ent_eff).abs() < 1e-12, "B4: A must adopt stronger entity after decay");
                assert!((ents_def(&dev_b, "aabb")[0].1 - expected_ent_eff).abs() < 1e-12, "B4: B must retain stronger entity");

                // Repeated bidirectional exchange after further decay stays strictly convergent & preserves local decay!
                dev_a.advance_commit_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS);
                dev_b.advance_commit_ticks(DEFAULT_HABIT_HALF_LIFE_TICKS);
                let expected_eff2 = expected_eff * 0.5;
                let snap_a2 = dev_a.export_sync_snapshot();
                let snap_b2 = dev_b.export_sync_snapshot();
                dev_a.import_sync_snapshot(&snap_b2).unwrap();
                dev_b.import_sync_snapshot(&snap_a2).unwrap();
                assert!((dev_a.query_span_delta(Some('看'), "ci", "词") - expected_eff2).abs() < 1e-12, "B4: repeated exchange A drift");
                assert!((dev_b.query_span_delta(Some('看'), "ci", "词") - expected_eff2).abs() < 1e-12, "B4: repeated exchange B drift");
                // Replaying earlier snap_b1 MUST NOT refresh local decay anchor!
                dev_a.import_sync_snapshot(&snap_b1).unwrap();
                assert!((dev_a.query_span_delta(Some('看'), "ci", "词") - expected_eff2).abs() < 1e-12, "B4: duplicate replay refreshed decay on A");
                dev_a.flush_checked().unwrap();
                dev_b.flush_checked().unwrap();
            }
            let ra = UserStore::open(db_a.path()).unwrap();
            let rb = UserStore::open(db_b.path()).unwrap();
            assert_approx_snap_eq(&ra.export_sync_snapshot(), &rb.export_sync_snapshot());
            assert!((ra.query_span_delta(Some('看'), "ci", "词") - expected_eff * 0.5).abs() < 1e-12);
        }

        // M1 (store side): `DraftOrPromote.dependent_rejections` executes ONLY when promotion actually
        // succeeds under `write_order`; expired or concurrently forgotten drafts emit ZERO rejections!
        {
            let st = UserStore::open_in_memory().unwrap();
            let reg = encode_regime_tag(true, true, false, 0);
            // (a) Expired draft case: draft at tick 0, advance 1500 ticks, then advance_tick=true -> age 1501 (expired!).
            st.record_draft_or_promote_with_regime_and_half_life_ticks("mztc", "奇蛋", None, reg, DEFAULT_HABIT_HALF_LIFE_TICKS);
            st.advance_commit_ticks(DRAFT_TTL_TICKS);
            let expired_batch = LearningCommitBatch {
                advance_tick: true,
                actions: vec![LearningBatchAction::DraftOrPromote {
                    raw_code: "mztc".into(),
                    surface: "奇蛋".into(),
                    jump_nats: Some(2.0),
                    regime_tag: reg,
                    mode: DraftWriteMode::PromoteActiveOnly,
                    dependent_rejections: vec![("丹霞".into(), "奇蛋".into())],
                }],
            };
            let (_, undo_exp) = st.apply_learning_commit_batch(&expired_batch, DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert!(undo_exp.is_empty(), "M1: expired promotion must produce empty undo");
            assert!(ents_def(&st, "mztc").is_empty(), "M1: expired draft must not promote");
            assert_eq!(st.paired_rejection_penalty_only("mztc", "丹霞"), 0.0, "M1: expired draft must NOT emit orphaned paired rejection");

            // (b) Concurrent forget case: stage draft, forget it, then run PromoteActiveOnly -> ZERO rejections!
            st.record_draft_or_promote_with_regime_and_half_life_ticks("qnsw", "物语", None, reg, DEFAULT_HABIT_HALF_LIFE_TICKS);
            st.forget_habit_for_scheme("qnsw", Some(InputScheme::Tiger)).unwrap();
            let forgotten_batch = LearningCommitBatch {
                advance_tick: true,
                actions: vec![LearningBatchAction::DraftOrPromote {
                    raw_code: "qnsw".into(),
                    surface: "物语".into(),
                    jump_nats: Some(2.0),
                    regime_tag: reg,
                    mode: DraftWriteMode::PromoteActiveOnly,
                    dependent_rejections: vec![("无语".into(), "物语".into())],
                }],
            };
            let (_, undo_fg) = st.apply_learning_commit_batch(&forgotten_batch, DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert!(undo_fg.is_empty());
            assert_eq!(st.paired_rejection_penalty_only("qnsw", "无语"), 0.0, "M1: forgotten draft must NOT emit orphaned paired rejection");

            // (c) Successful promotion atomically records entity + dependent rejection, and undo cleanly reverts BOTH!
            st.record_draft_or_promote_with_regime_and_half_life_ticks("aabb", "甲乙", None, reg, DEFAULT_HABIT_HALF_LIFE_TICKS);
            let ok_batch = LearningCommitBatch {
                advance_tick: true,
                actions: vec![LearningBatchAction::DraftOrPromote {
                    raw_code: "aabb".into(),
                    surface: "甲乙".into(),
                    jump_nats: Some(2.0),
                    regime_tag: reg,
                    mode: DraftWriteMode::PromoteActiveOnly,
                    dependent_rejections: vec![("假乙".into(), "甲乙".into())],
                }],
            };
            let (_, undo_ok) = st.apply_learning_commit_batch(&ok_batch, DEFAULT_HABIT_HALF_LIFE_TICKS);
            assert_eq!(ents_def(&st, "aabb").len(), 1);
            assert!(st.paired_rejection_penalty_only("aabb", "假乙") < -0.5);
            revert_def(&st, &undo_ok);
            assert!(ents_def(&st, "aabb").is_empty());
            assert!(st.has_active_draft_phrase("aabb", "甲乙"));
            assert_eq!(st.paired_rejection_penalty_only("aabb", "假乙"), 0.0, "M1: undo must also revert dependent rejection");
        }

        // M2: Consistent representable HLC boundary `< (M, M)`:
        // Import `(M-1, M)` -> local write carries to `(M, 1)` -> export -> peer import -> SQLite reopen
        // -> advance to `(M, M-1)` -> export/import succeeds -> next write/clear refuses BEFORE `(M, M)`!
        {
            let m = MAX_PERSISTENT_U64;
            set_now_unix_secs(m - 1);
            let db_a = TempDb::new("r5_m2_hlc_a");
            let db_b = TempDb::new("r5_m2_hlc_b");
            let snap_m1: UserSyncSnapshot;
            {
                let st_a = UserStore::open(db_a.path()).unwrap();
                let seed = UserSyncSnapshot {
                    version: SYNC_SNAPSHOT_VERSION,
                    exported_at_secs: m - 1,
                    cleared_before_epoch: m - 1,
                    reset_floor: m,
                    ..UserSyncSnapshot::default()
                };
                st_a.import_sync_snapshot(&seed).unwrap();
                let e1 = st_a.record_personal_entity("aabb", "甲乙", Some(2.0)).unwrap().cas_expected.unwrap();
                assert_eq!((e1.updated_at, e1.write_gen), (m, 1), "M2: (M-1, M) must carry to (M, 1)");
                snap_m1 = st_a.export_sync_snapshot();
                st_a.flush_checked().unwrap();
            }
            // Peer B imports `(M, 1)`, writes `(M, 2)`, persists & reopens cleanly!
            {
                let st_b = UserStore::open(db_b.path()).unwrap();
                st_b.import_sync_snapshot(&snap_m1).expect("M2: peer must accept exported (M, 1) snapshot");
                assert_eq!(ents_def(&st_b, "aabb").len(), 1);
                let e2 = st_b.record_personal_entity("ccdd", "丙丁", Some(2.0)).unwrap().cas_expected.unwrap();
                assert_eq!((e2.updated_at, e2.write_gen), (m, 2));
                st_b.flush_checked().unwrap();
            }
            let reopened_b = UserStore::open(db_b.path()).unwrap();
            assert_eq!(ents_def(&reopened_b, "aabb").len(), 1);
            assert_eq!(ents_def(&reopened_b, "ccdd").len(), 1);

            // At `(M, M-1)`, import succeeds and export/import roundtrips, while further local writes/clears
            // refuse cleanly BEFORE producing `(M, M)`!
            let near_max = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: m,
                personal_entities: vec![UserSyncPersonalEntity {
                    raw_code: "eeff".into(),
                    surface: "戊己".into(),
                    effective_weight: 2.5,
                    confirmations: 1,
                    updated_at: m,
                    write_gen: m - 1,
                    orig_weight: Some(2.5),
                }],
                ..UserSyncSnapshot::default()
            };
            reopened_b.import_sync_snapshot(&near_max).expect("M2: (M, M-1) must be importable");
            assert!(reopened_b.record_personal_entity("gghh", "庚辛", Some(2.0)).is_none(), "M2: local write at (M, M-1) must refuse before (M, M)");
            assert!(reopened_b.clear_habits(false, false).is_err(), "M2: clear_habits at (M, M-1) must refuse before (M, M)");
            assert!(reopened_b.forget_habit("aabb").is_err(), "M2: forget_habit at (M, M-1) must refuse before (M, M)");
            // Export from `(M, M-1)` store is still 100% peer-importable!
            let peer_c = UserStore::open_in_memory().unwrap();
            peer_c.import_sync_snapshot(&reopened_b.export_sync_snapshot()).expect("M2: (M, M-1) export must be peer-importable");
            assert_eq!(ents_def(&peer_c, "eeff").len(), 1);
        }

        // M3: Zero-weight snapshot rows are uniformly skipped before CRDT join across ALL 4 tables
        // so `A -> B` and `B -> A` converge identically (live + SQLite reopen)!
        {
            let ts = 1_791_000_000u64;
            let snap_pos = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: ts,
                habits: vec![UserSyncHabit { raw_code: "ci".into(), context_prev: "看".into(), surface: "词".into(), pos_hits: 2, locked_hits: 1, neg_hits: 0, updated_at: ts, effective_weight: Some(2.0), write_gen: 1, orig_weight: Some(2.0) }],
                bigrams: vec![UserSyncBigram { scheme: InputScheme::Tiger, left_char: "看".into(), right_char: "词".into(), hits: 2, updated_at: ts, effective_weight: Some(0.5), write_gen: 1, orig_weight: Some(0.5) }],
                negative_feedback: vec![UserSyncNegativeFeedback { raw_code: "aabb".into(), rejected_surface: "假乙".into(), preferred_surface: "甲乙".into(), count: 2, updated_at: ts, effective_weight: Some(2.0), write_gen: 1, orig_weight: Some(2.0) }],
                personal_entities: vec![UserSyncPersonalEntity { raw_code: "aabb".into(), surface: "甲乙".into(), effective_weight: 2.5, confirmations: 1, updated_at: ts, write_gen: 1, orig_weight: Some(2.5) }],
                ..UserSyncSnapshot::default()
            };
            let snap_zero = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: ts + 100,
                habits: vec![UserSyncHabit { raw_code: "ci".into(), context_prev: "看".into(), surface: "词".into(), pos_hits: 2, locked_hits: 1, neg_hits: 0, updated_at: ts + 100, effective_weight: Some(0.0), write_gen: 2, orig_weight: Some(0.0) }],
                bigrams: vec![UserSyncBigram { scheme: InputScheme::Tiger, left_char: "看".into(), right_char: "词".into(), hits: 2, updated_at: ts + 100, effective_weight: Some(0.0), write_gen: 2, orig_weight: Some(0.0) }],
                negative_feedback: vec![UserSyncNegativeFeedback { raw_code: "aabb".into(), rejected_surface: "假乙".into(), preferred_surface: "甲乙".into(), count: 2, updated_at: ts + 100, effective_weight: Some(0.0), write_gen: 2, orig_weight: Some(0.0) }],
                personal_entities: vec![UserSyncPersonalEntity { raw_code: "aabb".into(), surface: "甲乙".into(), effective_weight: 0.0, confirmations: 1, updated_at: ts + 100, write_gen: 2, orig_weight: Some(0.0) }],
                ..UserSyncSnapshot::default()
            };
            let db_ab = TempDb::new("r5_m3_ab");
            let db_ba = TempDb::new("r5_m3_ba");
            {
                let st_ab = UserStore::open(db_ab.path()).unwrap();
                st_ab.import_sync_snapshot(&snap_pos).unwrap();
                st_ab.import_sync_snapshot(&snap_zero).unwrap();
                let st_ba = UserStore::open(db_ba.path()).unwrap();
                st_ba.import_sync_snapshot(&snap_zero).unwrap();
                st_ba.import_sync_snapshot(&snap_pos).unwrap();
                assert_approx_snap_eq(&st_ab.export_sync_snapshot(), &st_ba.export_sync_snapshot());
                assert!((st_ab.query_span_delta(Some('看'), "ci", "词") - 2.0).abs() < 1e-12);
                assert!((st_ab.query_bigram_bonus_for_scheme(InputScheme::Tiger, '看', '词') - 0.5).abs() < 1e-12);
                assert!(st_ab.paired_rejection_penalty_only("aabb", "假乙") < -1.0);
                assert_eq!(ents_def(&st_ab, "aabb").len(), 1);
                st_ab.flush_checked().unwrap();
                st_ba.flush_checked().unwrap();
            }
            let rab = UserStore::open(db_ab.path()).unwrap();
            let rba = UserStore::open(db_ba.path()).unwrap();
            assert_approx_snap_eq(&rab.export_sync_snapshot(), &rba.export_sync_snapshot());
        }

        // M4: Stage+promote `[Draft, Entity]` batch with tampered `[Draft, Draft]` `action_order`
        // MUST reject as strict no-op (never leaving an orphaned 1-hit draft in an initially empty store!).
        {
            let db = TempDb::new("r5_m4_stage_promote_tampered");
            let reg = encode_regime_tag(true, true, false, 0);
            {
                let st = UserStore::open(db.path()).unwrap();
                let batch = LearningCommitBatch {
                    advance_tick: true,
                    actions: vec![
                        LearningBatchAction::DraftOrPromote {
                            raw_code: "mztc".into(),
                            surface: "奇蛋".into(),
                            jump_nats: None,
                            regime_tag: reg,
                            mode: DraftWriteMode::StageOnly,
                            dependent_rejections: Vec::new(),
                        },
                        LearningBatchAction::DraftOrPromote {
                            raw_code: "mztc".into(),
                            surface: "奇蛋".into(),
                            jump_nats: Some(2.0),
                            regime_tag: reg,
                            mode: DraftWriteMode::PromoteActiveOnly,
                            dependent_rejections: Vec::new(),
                        },
                    ],
                };
                let (_, mut undo) = st.apply_learning_commit_batch(&batch, DEFAULT_HABIT_HALF_LIFE_TICKS);
                assert_eq!(undo.action_order, vec![UndoTable::Draft, UndoTable::Entity]);
                let rev_before = st.revision();
                undo.action_order = vec![UndoTable::Draft, UndoTable::Draft];
                revert_def(&st, &undo);
                assert_eq!(st.revision(), rev_before, "M4: malformed action_order must not bump revision");
                assert_eq!(ents_def(&st, "mztc").len(), 1, "M4: entity must remain untouched on malformed undo");
                assert!(!st.has_active_draft_phrase("mztc", "奇蛋"), "M4: malformed undo must NEVER leave an orphaned draft");
                st.flush_checked().unwrap();
            }
            let reopened = UserStore::open(db.path()).unwrap();
            assert_eq!(ents_def(&reopened, "mztc").len(), 1);
            assert!(!reopened.has_active_draft_phrase("mztc", "奇蛋"));
        }

        // M7: 5,000-habit skewed bucket cached Top-10 active view — verify O(1) lookup & summary latency,
        // cache invalidation on mutation & half-life change, and exact convergence!
        {
            let ts = 1_792_000_000u64;
            let st = UserStore::open_in_memory().unwrap();
            let habits: Vec<UserSyncHabit> = (0..5_000usize)
                .map(|i| UserSyncHabit {
                    raw_code: "skew".into(),
                    context_prev: "看".into(),
                    surface: format!("词{i:04}"),
                    pos_hits: 2,
                    locked_hits: 1,
                    neg_hits: 0,
                    updated_at: ts,
                    effective_weight: Some(0.1 + (i as f64) * 0.001),
                    write_gen: (i as u64) + 1,
                    orig_weight: Some(0.1 + (i as f64) * 0.001),
                })
                .collect();
            st.import_sync_snapshot(&UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: ts,
                habits,
                ..UserSyncSnapshot::default()
            })
            .unwrap();

            // Verify exact Top-10 membership (`词4990..=词4999` active, `词0000..=词4989` excluded).
            assert!(st.query_span_delta(Some('看'), "skew", "词4999") > 5.0);
            assert!(st.query_span_delta(Some('看'), "skew", "词4990") > 5.0);
            assert_eq!(st.query_span_delta(Some('看'), "skew", "词4989"), 0.0);
            assert_eq!(st.query_span_delta(Some('看'), "skew", "词0000"), 0.0);
            assert_eq!(st.summary().habit_count, MAX_HABIT_FANOUT_PER_CTX);

            // Warm O(1) latency check: 10,000 queries + 100 summaries across advancing ticks on a 5,000-habit bucket!
            let t_q = Instant::now();
            let mut acc = 0.0_f64;
            for iter in 0..10_000usize {
                if iter % 1_000 == 0 {
                    st.advance_commit_tick();
                }
                acc += st.query_span_delta(Some('看'), "skew", "词4999");
                acc += st.query_span_delta(Some('看'), "skew", "词0000");
            }
            let q_elapsed = t_q.elapsed();
            assert!(acc > 0.0);
            assert!(
                q_elapsed.as_millis() < 500,
                "M7: 20,000 queries on 5,000-habit skewed bucket took {:?} (expected cached O(1) < 500 ms)",
                q_elapsed
            );

            let t_s = Instant::now();
            for _ in 0..100 {
                assert_eq!(st.summary().habit_count, MAX_HABIT_FANOUT_PER_CTX);
            }
            let s_elapsed = t_s.elapsed();
            assert!(
                s_elapsed.as_millis() < 500,
                "M7: 100 summary() calls on 5,000-habit skewed bucket took {:?} (expected cached O(1) < 500 ms)",
                s_elapsed
            );

            // Mutation invalidates the bucket cache immediately: boosting a brand-new single-CJK surface to 6.0 displaces `词4990`!
            st.record_commit(&[cspan_jump(Some('看'), "skew", "冠", None, 5.0)], "看冠");
            assert!(st.query_span_delta(Some('看'), "skew", "冠") > 5.9, "M7: new champion must enter cached Top-10");
            assert_eq!(st.query_span_delta(Some('看'), "skew", "词4990"), 0.0, "M7: displaced #10 must leave cached Top-10");
            assert_eq!(st.summary().habit_count, MAX_HABIT_FANOUT_PER_CTX);
        }
    }

    #[test]
    fn p1_3_round3_legacy_sqlite_v6_traditional_rows_purged_on_reopen() {
        let db = TempDb::new("p1_3_r3_legacy_v6_reopen");
        // 1. Initialize schema via UserStore, then close cleanly.
        {
            let st = UserStore::open(db.path()).unwrap();
            st.flush_checked().unwrap();
        }
        // 2. Simulate a pre-R2 SQLite v6 DB containing Traditional learning rows across all
        //    4 tables PLUS a canonical Hide (`代码`) and an older Traditional Pin (`代碼`).
        {
            let conn = rusqlite::Connection::open(db.path()).unwrap();
            conn.execute(
                "INSERT INTO personal_entities (raw_code, surface, weight, confirmations, last_tick, updated_at, write_gen, orig_weight)
                 VALUES ('jpmn', '代碼', 4.5, 3, 10, 1700000001, 1, 4.5)",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO draft_phrases (raw_code, surface, hits, pending_jump, regime_tag, last_tick, updated_at, write_gen)
                 VALUES ('jpmn', '代碼', 1, 2.0, 1, 10, 1700000002, 2)",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO code_habits (raw_code, context_prev, surface, pos_hits, locked_hits, neg_hits, weight, last_tick, updated_at, write_gen, orig_weight)
                 VALUES ('jpmn', '', '代碼', 2, 1, 0, 2.5, 10, 1700000003, 3, 2.5)",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO negative_feedback (raw_code, rejected_surface, preferred_surface, count, weight, last_tick, updated_at, write_gen, orig_weight)
                 VALUES ('jpmn', '代马', '代碼', 2, 2.0, 10, 1700000004, 4, 2.0)",
                [],
            )
            .unwrap();
            // Older Traditional Pin vs newer canonical Hide in `candidate_overrides`.
            conn.execute(
                "INSERT INTO candidate_overrides (scheme_code, surface, op_kind, pin_slot, updated_at, write_gen)
                 VALUES ('jpmn', '代碼', 1, 1, 1700000005, 5)",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO candidate_overrides (scheme_code, surface, op_kind, pin_slot, updated_at, write_gen)
                 VALUES ('jpmn', '代码', 2, 0, 1700000010, 10)",
                [],
            )
            .unwrap();
        }

        // 3. Reopen with UserStore: suppressed Traditional learning rows must be excluded from
        //    HotCache, omitted from `.tigersync` export, and transactionally purged on disk.
        {
            let reopened = UserStore::open(db.path()).unwrap();
            assert!(
                reopened
                    .lookup_personal_entities_with_half_life_ticks("jpmn", DEFAULT_HABIT_HALF_LIFE_TICKS)
                    .is_empty(),
                "R3-#5: legacy Traditional personal_entity must be purged on reopen"
            );
            assert!(
                reopened.lookup_draft_phrases("jpmn").is_empty(),
                "R3-#5: legacy Traditional draft_phrase must be purged on reopen"
            );
            assert_eq!(reopened.query_span_delta(None, "jpmn", "代碼"), 0.0);
            assert_eq!(reopened.paired_correction_delta("jpmn", "代碼"), 0.0);

            let snap = reopened.export_sync_snapshot();
            assert!(snap.personal_entities.is_empty(), "R3-#5: hidden legacy entity must not export");
            assert!(snap.habits.is_empty(), "R3-#5: hidden legacy habit must not export");
            assert!(snap.negative_feedback.is_empty(), "R3-#5: hidden legacy neg_feedback must not export");
            assert_eq!(snap.candidate_overrides.len(), 1);
            assert_eq!(snap.candidate_overrides[0].surface, "代码");
            assert_eq!(snap.candidate_overrides[0].op_kind, CANDIDATE_OVERRIDE_OP_HIDE);

            // Even after unhiding, the purged legacy rows must never resurrect.
            assert!(reopened.unhide_candidate(InputScheme::Tiger, Some("jpmn"), "代码").unwrap());
            reopened.flush_checked().unwrap();
        }

        let after_unhide = UserStore::open(db.path()).unwrap();
        assert!(
            after_unhide
                .lookup_personal_entities_with_half_life_ticks("jpmn", DEFAULT_HABIT_HALF_LIFE_TICKS)
                .is_empty(),
            "R3-#5: purged legacy Traditional entity must stay deleted on disk after unhide+reopen"
        );
        assert!(after_unhide.lookup_draft_phrases("jpmn").is_empty());
        assert_eq!(after_unhide.query_span_delta(None, "jpmn", "代碼"), 0.0);
        assert_eq!(after_unhide.paired_correction_delta("jpmn", "代碼"), 0.0);
    }

    #[test]
    fn p1_3_round4_exact_pin_preserved_across_reconcile_global_hide_and_concurrent_open() {
        // R4-#1a: Legacy v6 DB with wildcard Hide `mohu_zrm:* -> 代码`, exact Pin `mohu_zrm:dama -> 代码`,
        // learned entities for both `dama` (Pin-protected) and `dema` (unpinned), plus an unrelated
        // non-canonical override (`jpmn -> 測試`) that triggers load-time reconciliation.
        let db = TempDb::new("p1_3_r4_pin_exempt_reconcile");
        {
            let st = UserStore::open(db.path()).unwrap();
            st.flush_checked().unwrap();
        }
        {
            let conn = rusqlite::Connection::open(db.path()).unwrap();
            conn.execute(
                "INSERT INTO personal_entities (raw_code, surface, weight, confirmations, last_tick, updated_at, write_gen, orig_weight)
                 VALUES ('mohu_zrm:dama', '代码', 4.5, 3, 10, 1700000001, 1, 4.5),
                        ('mohu_zrm:dema', '代码', 4.5, 3, 10, 1700000002, 2, 4.5)",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO candidate_overrides (scheme_code, surface, op_kind, pin_slot, updated_at, write_gen)
                 VALUES ('mohu_zrm:*', '代码', 2, 0, 1700000003, 3),
                        ('mohu_zrm:dama', '代码', 1, 1, 1700000004, 4),
                        ('jpmn', '測試', 1, 1, 1700000005, 5)",
                [],
            )
            .unwrap();
        }

        // First open: reconciles non-canonical `測試 -> 测试` and purges hidden `dema`, while
        // preserving Pin-protected `dama` in BOTH HotCache and SQLite.
        {
            let st1 = UserStore::open(db.path()).unwrap();
            assert_eq!(
                st1.lookup_personal_entities_with_half_life_ticks("mohu_zrm:dama", DEFAULT_HABIT_HALF_LIFE_TICKS).len(),
                1,
                "R4-#1: HotCache must preserve exact-Pin-protected Mohu entity on first open"
            );
            assert!(
                st1.lookup_personal_entities_with_half_life_ticks("mohu_zrm:dema", DEFAULT_HABIT_HALF_LIFE_TICKS).is_empty(),
                "R4-#1: HotCache must purge unpinned wildcard-hidden Mohu entity on first open"
            );
        }
        // Second cold reopen: exact-Pin-protected `dama` MUST still exist in SQLite too!
        {
            let st2 = UserStore::open(db.path()).unwrap();
            assert_eq!(
                st2.lookup_personal_entities_with_half_life_ticks("mohu_zrm:dama", DEFAULT_HABIT_HALF_LIFE_TICKS).len(),
                1,
                "R4-#1: SQLite reconciliation must NOT delete exact-Pin-protected Mohu entity"
            );
            assert!(
                st2.lookup_personal_entities_with_half_life_ticks("mohu_zrm:dema", DEFAULT_HABIT_HALF_LIFE_TICKS).is_empty()
            );
        }

        // R4-#1b: Live `hide_candidate(MohuZrm, None, "代码")` when exact Pin `dama -> 代码` exists
        // must also preserve `dama`'s entity in HotCache and SQLite while purging `dema`.
        let db_live = TempDb::new("p1_3_r4_live_global_hide_pin_exempt");
        {
            let st = UserStore::open(db_live.path()).unwrap();
            assert!(st.record_personal_entity("mohu_zrm:dama", "代码", Some(4.0)).is_some());
            assert!(st.record_personal_entity("mohu_zrm:dema", "代码", Some(4.0)).is_some());
            st.pin_candidate_at(InputScheme::MohuZrm, "dama", "代码", 1).unwrap();
            st.hide_candidate(InputScheme::MohuZrm, None, "代码").unwrap();
            assert_eq!(
                st.lookup_personal_entities_with_half_life_ticks("mohu_zrm:dama", DEFAULT_HABIT_HALF_LIFE_TICKS).len(),
                1,
                "R4-#1b: live wildcard Hide must preserve exact-Pin-protected entity in HotCache"
            );
            assert!(
                st.lookup_personal_entities_with_half_life_ticks("mohu_zrm:dema", DEFAULT_HABIT_HALF_LIFE_TICKS).is_empty()
            );
            st.flush_checked().unwrap();
        }
        {
            let reopened = UserStore::open(db_live.path()).unwrap();
            assert_eq!(
                reopened.lookup_personal_entities_with_half_life_ticks("mohu_zrm:dama", DEFAULT_HABIT_HALF_LIFE_TICKS).len(),
                1,
                "R4-#1b: live wildcard Hide must preserve exact-Pin-protected entity on disk"
            );
            assert!(
                reopened.lookup_personal_entities_with_half_life_ticks("mohu_zrm:dema", DEFAULT_HABIT_HALF_LIFE_TICKS).is_empty()
            );
        }

        // R4-#2: Concurrent openers of a legacy DB with a non-canonical override + concurrent Hide
        // commit must never erase the newly committed Hide via stale DELETE+rewrite.
        let db_conc = TempDb::new("p1_3_r4_concurrent_reconcile");
        {
            let st = UserStore::open(db_conc.path()).unwrap();
            st.flush_checked().unwrap();
        }
        {
            let conn = rusqlite::Connection::open(db_conc.path()).unwrap();
            conn.execute(
                "INSERT INTO candidate_overrides (scheme_code, surface, op_kind, pin_slot, updated_at, write_gen)
                 VALUES ('jpmn', '代碼', 1, 1, 1700000001, 1)",
                [],
            )
            .unwrap();
        }
        let path_a = db_conc.path().to_path_buf();
        let path_b = db_conc.path().to_path_buf();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let b1 = std::sync::Arc::clone(&barrier);
        let b2 = std::sync::Arc::clone(&barrier);
        let t1 = std::thread::spawn(move || {
            b1.wait();
            let st_a = UserStore::open(&path_a).unwrap();
            st_a.hide_candidate(InputScheme::Tiger, Some("wfrk"), "写入").unwrap();
            st_a.flush_checked().unwrap();
        });
        let t2 = std::thread::spawn(move || {
            b2.wait();
            let st_b = UserStore::open(&path_b).unwrap();
            st_b.hide_candidate(InputScheme::Tiger, Some("kosp"), "测试").unwrap();
            st_b.flush_checked().unwrap();
        });
        t1.join().unwrap();
        t2.join().unwrap();
        let final_st = UserStore::open(db_conc.path()).unwrap();
        assert!(
            final_st.is_candidate_hidden(InputScheme::Tiger, "wfrk", "写入"),
            "R4-#2: concurrent reconciliation must preserve Hide committed by opener A"
        );
        assert!(
            final_st.is_candidate_hidden(InputScheme::Tiger, "kosp", "测试"),
            "R4-#2: concurrent reconciliation must preserve Hide committed by opener B"
        );

        // R5-#1: Independent stores A and B — B applies wildcard Hide `代码` while exact Pin
        // `mohu_zrm:dama -> 代码` protects learned entity; A (whose HotCache lacks B's wildcard Hide)
        // removes the exact Pin. SQLite transaction MUST detect the persisted wildcard Hide, purge
        // the exposed entity on disk, and propagate the purge to A's HotCache.
        let db_r5 = TempDb::new("p1_3_r5_concurrent_unpin_wildcard_hide");
        {
            let init = UserStore::open(db_r5.path()).unwrap();
            assert!(init.record_personal_entity("mohu_zrm:dama", "代码", Some(4.0)).is_some());
            init.pin_candidate_at(InputScheme::MohuZrm, "dama", "代码", 1).unwrap();
            init.flush_checked().unwrap();
        }
        {
            let store_a = UserStore::open(db_r5.path()).unwrap();
            let store_b = UserStore::open(db_r5.path()).unwrap();

            // Store B applies wildcard Hide `代码`; exact Pin protects `dama`.
            store_b.hide_candidate(InputScheme::MohuZrm, None, "代码").unwrap();
            store_b.flush_checked().unwrap();

            // Store A removes exact Pin `dama -> 代码` without having B's wildcard Hide in memory.
            assert!(store_a.unpin_candidate(InputScheme::MohuZrm, "dama", "代码").unwrap());
            assert!(
                store_a
                    .lookup_personal_entities_with_half_life_ticks("mohu_zrm:dama", DEFAULT_HABIT_HALF_LIFE_TICKS)
                    .is_empty(),
                "R5-#1: concurrent Unpin exposing another store's wildcard Hide must purge A's HotCache"
            );
            // R6-#1: A's HotCache must now enforce B's active wildcard Hide immediately, blocking
            // any immediate re-write before B removes the wildcard Hide.
            assert!(
                store_a.record_personal_entity("mohu_zrm:dama", "代码", Some(4.0)).is_none(),
                "R6-#1: concurrent Unpin must reconcile persisted wildcard Hide into A's HotCache"
            );
            store_a.flush_checked().unwrap();

            // R8-#1: Stale-cache Store B (whose cache still has the exact Pin A just removed)
            // writes the hidden entity and flushes BEFORE removing its wildcard Hide: SQLite batch
            // write MUST enforce persisted Hide predicates and skip inserting it, and Unhide MUST
            // leave the entity absent from both export and reopen.
            let _ = store_b.record_personal_entity("mohu_zrm:dama", "代码", Some(4.0));
            store_b.flush_checked().unwrap();

            // Store B removes wildcard Hide `代码`.
            assert!(store_b.unhide_candidate(InputScheme::MohuZrm, None, "代码").unwrap());
            // R7-#1: B's HotCache must reconcile SQLite's deletion of `mohu_zrm:dama -> 代码`
            // so exporting B's sync snapshot cannot resurrect the purged entity!
            let b_export = store_b.export_sync_snapshot();
            assert!(
                !b_export
                    .personal_entities
                    .iter()
                    .any(|e| e.raw_code == "mohu_zrm:dama" && e.surface == "代码"),
                "R7-#1: wildcard Unhide must reconcile deleted SQLite learning rows before sync export"
            );
            store_b.flush_checked().unwrap();

            let reopened_r7_1 = UserStore::open(db_r5.path()).unwrap();
            reopened_r7_1.import_sync_snapshot(&b_export).unwrap();
            assert!(
                reopened_r7_1
                    .lookup_personal_entities_with_half_life_ticks("mohu_zrm:dama", DEFAULT_HABIT_HALF_LIFE_TICKS)
                    .is_empty(),
                "R7-#1: importing B's post-unhide sync snapshot must never resurrect purged entity"
            );
        }
        {
            let reopened = UserStore::open(db_r5.path()).unwrap();
            assert!(
                reopened
                    .lookup_personal_entities_with_half_life_ticks("mohu_zrm:dama", DEFAULT_HABIT_HALF_LIFE_TICKS)
                    .is_empty(),
                "R5-#1 & R6-#1: entity exposed to wildcard Hide during concurrent Unpin must stay purged on reopen"
            );
        }

        // R7-#2: Exact Unhide exposing wildcard Hide for surface 2 must ALSO purge HotCache rows
        // hidden by another store's concurrent exact Hide on `mohu_zrm:dama -> 代码` (no short-circuit).
        let db_r7_2 = TempDb::new("p1_3_r7_unhide_no_short_circuit");
        {
            let init = UserStore::open(db_r7_2.path()).unwrap();
            assert!(init.record_personal_entity("mohu_zrm:dama", "代码", Some(4.0)).is_some());
            init.hide_candidate(InputScheme::MohuZrm, Some("bide"), "别的").unwrap();
            init.flush_checked().unwrap();
        }
        {
            let store_a = UserStore::open(db_r7_2.path()).unwrap();
            let store_b = UserStore::open(db_r7_2.path()).unwrap();

            store_b.hide_candidate(InputScheme::MohuZrm, None, "别的").unwrap();
            store_b.hide_candidate(InputScheme::MohuZrm, Some("dama"), "代码").unwrap();
            store_b.flush_checked().unwrap();

            assert!(store_a.unhide_candidate(InputScheme::MohuZrm, Some("bide"), "别的").unwrap());
            assert!(
                store_a
                    .lookup_personal_entities_with_half_life_ticks("mohu_zrm:dama", DEFAULT_HABIT_HALF_LIFE_TICKS)
                    .is_empty(),
                "R7-#2: exact Unhide must reconcile B's Hide and purge hidden entity from A's HotCache"
            );
            assert!(
                !store_a
                    .export_sync_snapshot()
                    .personal_entities
                    .iter()
                    .any(|e| e.raw_code == "mohu_zrm:dama" && e.surface == "代码"),
                "R7-#2: A's sync export must not retain entity hidden by B"
            );
        }

        // R7-#4: SQLite HLC allocator must reject saturation at `(M, M - 1)` instead of emitting
        // invalid `(M, M)`, and must carry `(t, M)` (`t < M`) cleanly into `(t + 1, 1)`.
        let db_r7_4 = TempDb::new("p1_3_r7_hlc_saturation");
        {
            let init = UserStore::open(db_r7_4.path()).unwrap();
            init.flush_checked().unwrap();
        }
        {
            let store_a = UserStore::open(db_r7_4.path()).unwrap();
            let store_b = UserStore::open(db_r7_4.path()).unwrap();
            let m = MAX_PERSISTENT_U64;
            let sat_snap = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: 1_900_000_000,
                candidate_overrides: vec![UserSyncCandidateOverride {
                    scheme_code: "jpmn".into(),
                    surface: "代码".into(),
                    op_kind: CANDIDATE_OVERRIDE_OP_PIN,
                    pin_slot: 1,
                    updated_at: m,
                    write_gen: m - 1,
                }],
                ..UserSyncSnapshot::default()
            };
            store_b.import_sync_snapshot(&sat_snap).unwrap();
            store_b.flush_checked().unwrap();

            // Store A (stale cached HLC) attempts pin_candidate_at -> MUST fail instead of writing `(M, M)`.
            assert!(
                store_a.pin_candidate_at(InputScheme::Tiger, "kosp", "测试", 1).is_err(),
                "R7-#4: SQLite HLC allocator must abort when persisted clock is at (M, M-1)"
            );
            // Export from fresh open MUST remain valid and re-importable!
            let fresh = UserStore::open(db_r7_4.path()).unwrap();
            let exp = fresh.export_sync_snapshot();
            let peer = UserStore::open_in_memory().unwrap();
            peer.import_sync_snapshot(&exp).unwrap();
        }
        // Carry test: `(t, M)` with `t < M` carries cleanly to `(t + 1, 1)`.
        let db_r7_4b = TempDb::new("p1_3_r7_hlc_carry");
        {
            let init = UserStore::open(db_r7_4b.path()).unwrap();
            init.flush_checked().unwrap();
        }
        {
            let store_a = UserStore::open(db_r7_4b.path()).unwrap();
            let store_b = UserStore::open(db_r7_4b.path()).unwrap();
            let m = MAX_PERSISTENT_U64;
            let t = 4_000_000_000u64;
            let carry_snap = UserSyncSnapshot {
                version: SYNC_SNAPSHOT_VERSION,
                exported_at_secs: t,
                candidate_overrides: vec![UserSyncCandidateOverride {
                    scheme_code: "jpmn".into(),
                    surface: "代码".into(),
                    op_kind: CANDIDATE_OVERRIDE_OP_PIN,
                    pin_slot: 1,
                    updated_at: t,
                    write_gen: m,
                }],
                ..UserSyncSnapshot::default()
            };
            store_b.import_sync_snapshot(&carry_snap).unwrap();
            store_b.flush_checked().unwrap();

            let pinned = store_a.pin_candidate_at(InputScheme::Tiger, "kosp", "测试", 1).unwrap();
            assert_eq!(pinned.updated_at, t + 1, "R7-#4: saturated (t, M) must carry to (t + 1, 1)");
            let exp = store_a.export_sync_snapshot();
            let kosp_ov = exp
                .candidate_overrides
                .iter()
                .find(|o| o.scheme_code == "kosp" && o.surface == "测试")
                .unwrap();
            assert_eq!((kosp_ov.updated_at, kosp_ov.write_gen), (t + 1, 1));
            let peer = UserStore::open_in_memory().unwrap();
            peer.import_sync_snapshot(&exp).unwrap();
        }

        // R8-#2: Full cache replacement on Pin/Hide must advance local `commit_tick` monotonically
        // from SQLite so expired drafts loaded from another store are NEVER promoted, and SQLite's
        // persisted `commit_tick` can NEVER decrease.
        let db_r8_2 = TempDb::new("p1_3_r8_commit_tick_monotonic_reconcile");
        {
            let init = UserStore::open(db_r8_2.path()).unwrap();
            init.flush_checked().unwrap();
        }
        {
            let store_a = UserStore::open(db_r8_2.path()).unwrap();
            let store_b = UserStore::open(db_r8_2.path()).unwrap();
            let store_c = UserStore::open(db_r8_2.path()).unwrap();

            // B stages draft "mztc" -> "奇蛋", advances beyond DRAFT_TTL_TICKS, and flushes.
            assert!(
                !store_b
                    .record_draft_or_promote_with_half_life_ticks(
                        "mztc",
                        "奇蛋",
                        Some(3.0),
                        DEFAULT_HABIT_HALF_LIFE_TICKS,
                    )
                    .draft_ops
                    .is_empty()
            );
            for _ in 0..=(DRAFT_TTL_TICKS + 1) {
                store_b.advance_commit_tick();
            }
            store_b.flush_checked().unwrap();
            let b_tick = store_b.commit_tick();
            assert!(b_tick > DRAFT_TTL_TICKS);

            // A performs unrelated Pin -> reloads B's draft AND advances A's local commit_tick.
            store_a.pin_candidate_at(InputScheme::Tiger, "kosp", "测试", 1).unwrap();
            assert!(
                store_a.commit_tick() >= b_tick,
                "R8-#2: override reconciliation must advance local commit_tick to SQLite's clock"
            );
            // A records "mztc" -> "奇蛋": expired draft must NOT promote to permanent entity!
            let _ = store_a.record_draft_or_promote_with_half_life_ticks(
                "mztc",
                "奇蛋",
                Some(3.0),
                DEFAULT_HABIT_HALF_LIFE_TICKS,
            );
            assert!(
                store_a
                    .lookup_personal_entities_with_half_life_ticks("mztc", DEFAULT_HABIT_HALF_LIFE_TICKS)
                    .is_empty(),
                "R8-#2: expired draft imported during reconciliation must NOT promote to personal_entity"
            );

            // Store C (at tick 0) advances 1 tick and flushes: SQLite's persisted commit_tick MUST NOT decrease.
            store_c.advance_commit_tick();
            store_c.flush_checked().unwrap();
        }
        {
            let reopened = UserStore::open(db_r8_2.path()).unwrap();
            assert!(
                reopened.commit_tick() > DRAFT_TTL_TICKS,
                "R8-#2: SQLite commit_tick must stay monotonic and never decrease"
            );
        }

        // R9-#1: Sync Hide followed by sync Unhide on a stale-cache store must purge A's
        // persisted entity in SQLite rather than letting it resurrect on reopen.
        let db_r9_1 = TempDb::new("p1_3_r9_sync_hide_unhide_purges_persisted");
        {
            let init = UserStore::open(db_r9_1.path()).unwrap();
            init.flush_checked().unwrap();
        }
        {
            let store_a = UserStore::open(db_r9_1.path()).unwrap();
            let store_b = UserStore::open(db_r9_1.path()).unwrap();
            let peer = UserStore::open_in_memory().unwrap();

            // A records and flushes `mohu_zrm:dama -> 代码`.
            let _ = store_a.record_personal_entity("mohu_zrm:dama", "代码", Some(4.5));
            store_a.flush_checked().unwrap();

            // Peer hides `mohu_zrm:dama -> 代码`, exports snap_hide, then unhides and exports snap_unhide.
            peer.hide_candidate(InputScheme::MohuZrm, Some("dama"), "代码").unwrap();
            let snap_hide = peer.export_sync_snapshot();
            assert!(peer.unhide_candidate(InputScheme::MohuZrm, Some("dama"), "代码").unwrap());
            let snap_unhide = peer.export_sync_snapshot();

            // Stale-cache Store B imports Hide then Unhide.
            store_b.import_sync_snapshot(&snap_hide).unwrap();
            store_b.import_sync_snapshot(&snap_unhide).unwrap();
            assert!(
                store_b
                    .lookup_personal_entities_with_half_life_ticks("mohu_zrm:dama", DEFAULT_HABIT_HALF_LIFE_TICKS)
                    .is_empty(),
                "R9-#1: B's HotCache must have purged persisted entity on sync Hide"
            );
        }
        {
            let reopened = UserStore::open(db_r9_1.path()).unwrap();
            assert!(
                reopened
                    .lookup_personal_entities_with_half_life_ticks("mohu_zrm:dama", DEFAULT_HABIT_HALF_LIFE_TICKS)
                    .is_empty(),
                "R9-#1: persisted entity must NOT resurrect after sync Hide + sync Unhide"
            );
        }

        // R9-#2: A losing older sync Hide must NOT delete learning protected by a newer persisted Pin.
        let db_r9_2 = TempDb::new("p1_3_r9_losing_sync_hide_preserves_newer_pin_learning");
        {
            let init = UserStore::open(db_r9_2.path()).unwrap();
            let _ = init.record_personal_entity("mohu_zrm:dama", "代码", Some(4.5));
            init.flush_checked().unwrap();
        }
        {
            let store_a = UserStore::open(db_r9_2.path()).unwrap();
            let store_b = UserStore::open(db_r9_2.path()).unwrap();

            // A hides it, exports snapshot H, then pins it (newer HLC) and relearns it.
            store_a.hide_candidate(InputScheme::MohuZrm, Some("dama"), "代码").unwrap();
            let snap_h = store_a.export_sync_snapshot();
            store_a.pin_candidate_at(InputScheme::MohuZrm, "dama", "代码", 1).unwrap();
            let _ = store_a.record_personal_entity("mohu_zrm:dama", "代码", Some(4.5));
            store_a.flush_checked().unwrap();

            // Stale-cache Store B imports losing Hide snapshot H.
            store_b.import_sync_snapshot(&snap_h).unwrap();
            assert_eq!(
                store_b.list_candidate_overrides(Some(InputScheme::MohuZrm)).len(),
                1,
                "R9-#2: B must reconcile A's newer Pin"
            );
            assert_eq!(
                store_b.list_candidate_overrides(Some(InputScheme::MohuZrm))[0].kind,
                CandidateOverrideKind::Pin
            );
            assert!(
                !store_b
                    .lookup_personal_entities_with_half_life_ticks("mohu_zrm:dama", DEFAULT_HABIT_HALF_LIFE_TICKS)
                    .is_empty(),
                "R9-#2: losing Hide must NOT delete relearned entity in B's HotCache"
            );
        }
        {
            let reopened = UserStore::open(db_r9_2.path()).unwrap();
            let ovs = reopened.list_candidate_overrides(Some(InputScheme::MohuZrm));
            assert_eq!(ovs.len(), 1);
            assert_eq!(ovs[0].kind, CandidateOverrideKind::Pin);
            assert!(
                !reopened
                    .lookup_personal_entities_with_half_life_ticks("mohu_zrm:dama", DEFAULT_HABIT_HALF_LIFE_TICKS)
                    .is_empty(),
                "R9-#2: reopening must retain BOTH the newer Pin AND the relearned entity"
            );
        }

        // R9-#3: Rejected older sync Pin + hidden entity must NOT enter B's HotCache or exports.
        let db_r9_3 = TempDb::new("p1_3_r9_rejected_sync_pin_never_enters_hotcache");
        {
            let init = UserStore::open(db_r9_3.path()).unwrap();
            init.flush_checked().unwrap();
        }
        {
            let store_a = UserStore::open(db_r9_3.path()).unwrap();
            let store_b = UserStore::open(db_r9_3.path()).unwrap();

            // A pins and learns entity, exports snapshot P, then hides it (newer HLC).
            store_a.pin_candidate_at(InputScheme::MohuZrm, "dama", "代码", 1).unwrap();
            let _ = store_a.record_personal_entity("mohu_zrm:dama", "代码", Some(4.5));
            store_a.flush_checked().unwrap();
            let snap_p = store_a.export_sync_snapshot();
            store_a.hide_candidate(InputScheme::MohuZrm, Some("dama"), "代码").unwrap();
            store_a.flush_checked().unwrap();

            // Stale-cache Store B imports stale snapshot P.
            let ov_rev_before = store_b.override_revision();
            store_b.import_sync_snapshot(&snap_p).unwrap();
            assert!(
                store_b.override_revision() > ov_rev_before,
                "R9-#3: override_revision must bump when reconciling A's persisted Hide"
            );
            let b_ovs = store_b.list_candidate_overrides(Some(InputScheme::MohuZrm));
            assert_eq!(b_ovs.len(), 1);
            assert_eq!(
                b_ovs[0].kind,
                CandidateOverrideKind::Hide,
                "R9-#3: B must reflect A's persisted newer Hide instead of obsolete Pin"
            );
            assert!(
                store_b
                    .lookup_personal_entities_with_half_life_ticks("mohu_zrm:dama", DEFAULT_HABIT_HALF_LIFE_TICKS)
                    .is_empty(),
                "R9-#3: rejected hidden entity must NOT enter B's HotCache"
            );
            let exp_b = store_b.export_sync_snapshot();
            assert!(
                exp_b.personal_entities.iter().all(|e| !(e.raw_code == "mohu_zrm:dama" && e.surface == "代码")),
                "R9-#3: rejected hidden entity must NOT appear in B's sync export"
            );
            assert!(
                exp_b.candidate_overrides.iter().any(|o| o.scheme_code == "mohu_zrm:dama" && o.surface == "代码" && o.op_kind == CANDIDATE_OVERRIDE_OP_HIDE),
                "R9-#3: B's sync export must carry A's persisted newer Hide"
            );
        }

        // R6-#2: Stale Unpin from Store A must NOT overwrite Store B's newer exact Hide with a tombstone.
        let db_r6_2 = TempDb::new("p1_3_r6_stale_unpin_preserves_hide");
        {
            let init = UserStore::open(db_r6_2.path()).unwrap();
            init.pin_candidate_at(InputScheme::MohuZrm, "dama", "代码", 1).unwrap();
            init.flush_checked().unwrap();
        }
        {
            let store_a = UserStore::open(db_r6_2.path()).unwrap();
            let store_b = UserStore::open(db_r6_2.path()).unwrap();

            // Store B replaces Pin with Hide on `mohu_zrm:dama -> 代码`.
            store_b.hide_candidate(InputScheme::MohuZrm, Some("dama"), "代码").unwrap();
            store_b.flush_checked().unwrap();

            // Store A (with stale cached Pin) calls unpin_candidate: must return Ok(false),
            // preserve B's Hide on disk, and reconcile B's Hide into A's HotCache.
            assert!(
                !store_a.unpin_candidate(InputScheme::MohuZrm, "dama", "代码").unwrap(),
                "R6-#2: stale Unpin encountering another store's Hide must return Ok(false)"
            );
            assert!(
                store_a.is_candidate_hidden(InputScheme::MohuZrm, "dama", "代码"),
                "R6-#2: Store A's HotCache must reconcile B's persisted Hide"
            );
            store_a.flush_checked().unwrap();
        }
        {
            let reopened = UserStore::open(db_r6_2.path()).unwrap();
            assert!(
                reopened.is_candidate_hidden(InputScheme::MohuZrm, "dama", "代码"),
                "R6-#2: B's active Hide must remain intact on disk after A's stale Unpin"
            );
        }

        // R5-#2: Concurrent legacy DB reconciliation must read learning rows & override winners
        // from the SAME serialized IMMEDIATE transaction snapshot — never exporting a learning row
        // deleted by another opener alongside that opener's post-unhide tombstone.
        let db_r5_2 = TempDb::new("p1_3_r5_concurrent_reconcile_snapshot_consistency");
        {
            let init = UserStore::open(db_r5_2.path()).unwrap();
            init.flush_checked().unwrap();
        }
        {
            let conn = rusqlite::Connection::open(db_r5_2.path()).unwrap();
            conn.execute(
                "INSERT INTO personal_entities (raw_code, surface, weight, confirmations, last_tick, updated_at, write_gen, orig_weight)
                 VALUES ('kosp', '测试', 4.5, 3, 10, 1700000001, 1, 4.5)",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO candidate_overrides (scheme_code, surface, op_kind, pin_slot, updated_at, write_gen)
                 VALUES ('jpmn', '代碼', 1, 1, 1700000002, 2)",
                [],
            )
            .unwrap();
        }
        let p_a = db_r5_2.path().to_path_buf();
        let p_b = db_r5_2.path().to_path_buf();
        let bar2 = std::sync::Arc::new(std::sync::Barrier::new(2));
        let ba = std::sync::Arc::clone(&bar2);
        let bb = std::sync::Arc::clone(&bar2);
        let th_b = std::thread::spawn(move || {
            bb.wait();
            let st_b = UserStore::open(&p_b).unwrap();
            st_b.hide_candidate(InputScheme::Tiger, Some("kosp"), "测试").unwrap();
            st_b.unhide_candidate(InputScheme::Tiger, Some("kosp"), "测试").unwrap();
            st_b.flush_checked().unwrap();
        });
        let th_a = std::thread::spawn(move || {
            ba.wait();
            let st_a = UserStore::open(&p_a).unwrap();
            let snap = st_a.export_sync_snapshot();
            let has_tombstone = snap
                .candidate_overrides
                .iter()
                .any(|o| o.scheme_code == "kosp" && o.surface == "测试" && o.op_kind == CANDIDATE_OVERRIDE_OP_TOMBSTONE);
            let has_entity = snap
                .personal_entities
                .iter()
                .any(|e| e.raw_code == "kosp" && e.surface == "测试");
            assert!(
                !(has_tombstone && has_entity),
                "R5-#2: opener A must never export both post-unhide tombstone AND deleted entity"
            );
        });
        th_b.join().unwrap();
        th_a.join().unwrap();
    }
}
