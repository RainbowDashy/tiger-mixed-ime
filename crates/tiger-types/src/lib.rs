#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

fn default_true() -> bool { true }
fn default_one() -> f64 { 1.0 }
fn default_config_version() -> u32 { 1 }
fn default_page_size() -> usize { 8 }
fn default_one_usize() -> usize { 1 }
fn default_habit_half_life_ticks() -> u64 { 10_000 }
fn default_sort_order() -> i32 { 1 }
fn default_suspect_warn_threshold() -> f64 { 0.25 }
fn default_suspect_tail_guard_keys() -> usize { 6 }

/// Privacy mode controlling user-learning reads and writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LearningPrivacyMode {
    #[default]
    ReadWrite,
    ReadOnly,
    Disabled,
}

/// Active Chinese input encoding scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputScheme {
    #[default]
    Tiger,
    MohuZrm,
}

impl InputScheme {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tiger => "tiger",
            Self::MohuZrm => "mohu_zrm",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tiger" | "huma" => Some(Self::Tiger),
            "mohu_zrm" | "mohu-zrm" | "mohuzrm" | "mohu" | "zrm" => Some(Self::MohuZrm),
            _ => None,
        }
    }
}

/// Real-time tunable parameters exposed across desktop, mobile, and sandbox UIs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DecodeConfig {
    pub redundant3_penalty: f64,
    pub redundant4_penalty: f64,
    pub rare4_protection_bonus: f64,
    pub rank_penalty_beta: f64,
    pub cs_gate_2letter: f64,
    pub cs_gate_3letter: f64,
    pub cs_gate_4letter: f64,
    pub cs_bonus_5plus: f64,
    pub char_reward: f64,
    pub beam_width: usize,
    pub pangu_spacing: bool,
    #[serde(default = "default_true")]
    pub smart_punctuation: bool,
    #[serde(default = "default_true")]
    pub enable_user_learning: bool,
    #[serde(default = "default_one")]
    pub user_learning_scale: f64,
    #[serde(default = "default_true")]
    pub quick_symbol_auto_commit: bool,
    #[serde(default = "default_true")]
    pub enable_post_filters: bool,
    #[serde(default)]
    pub traditional_output: bool,
    #[serde(default = "default_config_version")]
    pub config_version: u32,
    #[serde(default = "default_page_size")]
    pub page_size: usize,
    /// Logical exponential half-life in committed-sentence ticks (`0` disables decay).
    #[serde(default = "default_habit_half_life_ticks")]
    pub habit_half_life_ticks: u64,
    /// Opt-in extra dictionary pack IDs (e.g. `["developer"]`).
    #[serde(default)]
    pub enabled_packs: Vec<String>,
    /// Enable fixed 1-key words/chars and exact-match 3/4-key ZRM fast phrases (`fast_phrases.tsv`).
    #[serde(default = "default_true")]
    pub enable_fast_phrases: bool,
    /// Active Chinese encoding scheme (`tiger` default, or `mohu_zrm`).
    #[serde(default)]
    pub input_scheme: InputScheme,
    /// Enable smart mid-sentence auxiliary-code amend (`Tab` / `Left` / `Right`).
    #[serde(default = "default_true")]
    pub enable_smart_amend: bool,
    /// Enable steady-zone Plan-A uncertainty underline on suspicious characters.
    #[serde(default = "default_true")]
    pub enable_suspect_underline: bool,
    /// Minimum confusion-network disagreement `D_i` required to show steady-zone underline.
    #[serde(default = "default_suspect_warn_threshold")]
    pub suspect_warn_threshold: f64,
    /// Key distance from trailing input tail excluded from Plan-A steady-zone underline.
    #[serde(default = "default_suspect_tail_guard_keys")]
    pub suspect_tail_guard_keys: usize,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            redundant3_penalty: 1.8,
            redundant4_penalty: 2.4,
            rare4_protection_bonus: 0.6,
            rank_penalty_beta: 0.85,
            cs_gate_2letter: 3.2,
            cs_gate_3letter: 1.25,
            cs_gate_4letter: 0.75,
            cs_bonus_5plus: 0.6,
            char_reward: 1.6,
            beam_width: 48,
            pangu_spacing: true,
            smart_punctuation: true,
            enable_user_learning: true,
            user_learning_scale: 1.0,
            quick_symbol_auto_commit: true,
            enable_post_filters: true,
            traditional_output: false,
            config_version: 1,
            page_size: 8,
            habit_half_life_ticks: 10_000,
            enabled_packs: Vec::new(),
            enable_fast_phrases: true,
            input_scheme: InputScheme::Tiger,
            enable_smart_amend: true,
            enable_suspect_underline: true,
            suspect_warn_threshold: 0.25,
            suspect_tail_guard_keys: 6,
        }
    }
}

/// Classification of a decoded span edge in the dual-track lattice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanKind {
    Single1,
    Primary2,
    Stem2,
    Primary3,
    Primary4,
    Redundant3,
    Redundant4,
    EngAuto,
    EngCap,
    EngVerbatim,
    PinyinLookup,
    QuickSymbol,
    CustomPhrase,
    FastPhrase,
    IncompleteTail,
}

/// Score breakdown for a single decoded span, rendered in the UI Lattice X-Ray panel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpanDebug {
    pub raw_code: String,
    pub surface: String,
    pub kind: SpanKind,
    pub dict_rank: usize,
    pub lm_score: f64,
    pub tier_delta: f64,
    pub rank_penalty: f64,
    pub cs_delta: f64,
    #[serde(default)]
    pub user_delta: f64,
    #[serde(default)]
    pub annotation: Option<String>,
    pub total_span_score: f64,
}

/// Unicode scalar (`char`) range inside `CandidateView.text` that differs from candidate `#1`.
/// Frontends MUST slice using Unicode scalar values (e.g. `Array.from(cand.text)` in JS), never UTF-16 units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextDiffRange {
    pub char_start: usize,
    pub char_end: usize,
}

/// A full-sentence or partial candidate returned to the UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateView {
    pub text: String,
    pub score: f64,
    pub confidence: f64,
    #[serde(default)]
    pub comment: Option<String>,
    pub spans: Vec<SpanDebug>,
    #[serde(default)]
    pub consumed_keys: usize,
    #[serde(default)]
    pub diff_ranges: Vec<TextDiffRange>,
    #[serde(default)]
    pub amend_span_index: Option<usize>,
    /// Marks cross-regime fallback candidates (e.g. MohuZrm Pass-1 Primary4/3 fallbacks spliced
    /// into a Pass-2 `2+2` + Stage-2 list) so selection learning uses a fixed conservative jump
    /// rather than subtracting scores across incomparable regimes.
    #[serde(default)]
    pub is_regime_fallback: bool,
    /// Pre-clamping ranking score for presentation-clamped candidates (e.g. surfaced 1-hit drafts)
    /// so selection learning computes the true score gap without a separate side-channel table.
    #[serde(skip)]
    pub genuine_score: Option<f64>,
    /// Marks presentation-only synthesized embedded draft runner-ups that were not present in the
    /// beam, so promotion learning preserves the staged `pending_jump` (floored at 2.2 nats)
    /// instead of subtracting a synthetic display score from `#1`.
    #[serde(skip)]
    pub is_synthetic_draft: bool,
}

/// Current inline FSM input mode of the session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputMode {
    Idle,
    DualTrack,
    CapSpan,
    VerbatimSpan,
    ReverseLookup,
    QuickSymbol,
}

/// Focus/visual annotation state attached to a `PreeditSegment` and `#1` span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreeditFocusKind {
    #[default]
    None,
    SlotFocus,
    EditingRaw,
    Pinned,
}

/// Visual segment of the segmented raw-code Preedit line.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreeditSegment {
    pub display: String,
    pub raw: String,
    #[serde(default)]
    pub surface: String,
    pub style: String,
    pub badge: Option<String>,
    #[serde(default)]
    pub suspect_level: u8,
    #[serde(default)]
    pub focus_kind: PreeditFocusKind,
    #[serde(default)]
    pub span_index: Option<usize>,
}

/// Keystroke action sent to the Rust session engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum KeyAction {
    Char { ch: char },
    Backspace,
    Space,
    Enter,
    Escape,
    SelectCandidate { index: usize },
    PageNext,
    PagePrev,
    Tab,
    ShiftTab,
    Left,
    Right,
    ShiftLeft,
    ShiftRight,
    FocusAmendSpan { span_index: usize },
}

/// Map a character in a replay/batch key sequence into a `KeyAction` (skipping `\r` in CRLF).
pub fn map_sequence_char(ch: char) -> Option<KeyAction> {
    match ch {
        '\r' => None,
        ' ' => Some(KeyAction::Space),
        '\t' => Some(KeyAction::Tab),
        '⌫' | '\u{0008}' => Some(KeyAction::Backspace),
        '\n' => Some(KeyAction::Enter),
        '\u{001b}' => Some(KeyAction::Escape),
        c => Some(KeyAction::Char { ch: c }),
    }
}

/// Current phase of the orthogonal 2-state Slot Magnifier state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AmendPhase {
    #[default]
    Normal,
    SlotFocus,
}

/// UI summary for the 2-state Slot Magnifier amend state machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmendUiState {
    pub phase: AmendPhase,
    pub aux_keys: String,
    pub focus_span_index: Option<usize>,
    pub pinned_count: usize,
    #[serde(default)]
    pub warning: Option<String>,
    pub digit_pins_only: bool,
    #[serde(default)]
    pub can_amend: bool,
    #[serde(default)]
    pub focus_surface: String,
    #[serde(default)]
    pub focus_raw_code: String,
    #[serde(default)]
    pub editing_raw: bool,
    #[serde(default)]
    pub resume_next_surface: Option<String>,
}

/// Outcome of processing a single `KeyAction` on a `Session`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSnapshot {
    pub committed: Option<String>,
    pub committed_history: String,
    pub raw_display: String,
    pub active_key_count: usize,
    pub mode: InputMode,
    pub preedit_segments: Vec<PreeditSegment>,
    pub candidates: Vec<CandidateView>,
    pub decode_us: u64,
    pub last_event_note: String,
    pub config: DecodeConfig,
    #[serde(default)]
    pub page_index: usize,
    #[serde(default = "default_one_usize")]
    pub total_pages: usize,
    #[serde(default)]
    pub revision: u64,
    #[serde(default)]
    pub neural_pending: bool,
    #[serde(default)]
    pub amend_ui: Option<AmendUiState>,
    /// Optional 26-bit lowercase ASCII legal-next-key hint (`bit i` = `'a' + i`).
    /// `0` means "no constraint / do not intervene" (both empty and full `0x03ff_ffff` normalize to `0`).
    #[serde(default)]
    pub next_key_legal_mask: u32,
}

/// Reverse lookup entry for a single Chinese character.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharCodeInfo {
    pub ch: String,
    pub codes: Vec<CodeBadge>,
    #[serde(default)]
    pub root_split: String,
    #[serde(default)]
    pub pinyin: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeBadge {
    pub code: String,
    pub tier: SpanKind,
    pub rank: usize,
}

/// Summary statistics of loaded dictionaries & LM.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineStats {
    pub tiger_char_count: usize,
    pub tiger_code_entries: usize,
    pub en_word_count: usize,
    pub zh_bigram_count: usize,
    pub zh_trigram_count: usize,
    pub zh_phrase_count: usize,
    #[serde(default)]
    pub pinyin_entry_count: usize,
    #[serde(default)]
    pub quick_symbol_count: usize,
    #[serde(default)]
    pub has_fivegram: bool,
    #[serde(default)]
    pub has_neural: bool,
    #[serde(default)]
    pub fivegram_model: Option<String>,
    #[serde(default)]
    pub neural_model: Option<String>,
    #[serde(default)]
    pub available_schemes: Vec<InputScheme>,
}

/// Metadata for a discoverable extra dictionary pack (e.g. `developer`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackInfo {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub version: String,
    pub en_word_count: usize,
    pub zh_phrase_count: usize,
    pub enabled: bool,
}

/// Cross-platform runtime status returned by `AsyncEngineHost` for Settings UIs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeStatus {
    pub stats: EngineStats,
    pub default_config: DecodeConfig,
    pub active_sessions: usize,
    pub live_entities: usize,
    #[serde(default)]
    pub data_dir: Option<String>,
    #[serde(default)]
    pub user_dir: Option<String>,
    #[serde(default)]
    pub models_dir: Option<String>,
}

/// Persistent user-defined custom phrase stored in SQLite (`custom_phrases` table).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomPhraseEntry {
    pub id: i64,
    pub code: String,
    pub content: String,
    pub comment: String,
    pub sort_order: i32,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsertPhraseRequest {
    #[serde(default)]
    pub id: Option<i64>,
    pub code: String,
    pub content: String,
    #[serde(default)]
    pub comment: String,
    #[serde(default = "default_sort_order")]
    pub sort_order: i32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub input_scheme: Option<InputScheme>,
}

/// Learned personal habit record from SQLite (`code_habits` table).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserHabitEntry {
    pub raw_code: String,
    pub context_prev: String,
    pub surface: String,
    pub pos_hits: u32,
    pub locked_hits: u32,
    pub neg_hits: u32,
    pub net_delta: f64,
    pub updated_at: u64,
}

/// Character recorded from `` ` `` Pinyin reverse-lookup for forgotten-split review.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LookupNotebookEntry {
    pub ch: String,
    pub pinyin: String,
    pub full_code: String,
    pub short_code: String,
    pub root_split: String,
    pub lookup_count: u32,
    pub updated_at: u64,
}

/// Live telemetry & contents of the personal habit database exposed to the UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserStoreSummary {
    pub db_path: String,
    pub wal_enabled: bool,
    pub habit_count: usize,
    pub bigram_count: usize,
    #[serde(default)]
    pub personal_entity_count: usize,
    #[serde(default)]
    pub candidate_override_count: usize,
    pub custom_phrase_count: usize,
    pub notebook_count: usize,
    #[serde(default)]
    pub commit_tick: u64,
    pub top_habits: Vec<UserHabitEntry>,
    pub custom_phrases: Vec<CustomPhraseEntry>,
    pub recent_lookups: Vec<LookupNotebookEntry>,
}

/// Explicit hard control action on a candidate (`Pin-at-N` or scoped `Hide`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateOverrideKind {
    Pin,
    Hide,
}

/// Active candidate hard-control entry (`Pin-at-N` or scoped `Hide`), stored keyed by
/// canonical Simplified Chinese surface before OpenCC conversion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateOverrideEntry {
    pub scheme: InputScheme,
    /// Unprefixed bare code (e.g. `"qygfda"`, `"jx"`), or `"*"` for MohuZrm global multi-char hide.
    pub code: String,
    /// Canonical Simplified Chinese surface text.
    pub surface: String,
    pub kind: CandidateOverrideKind,
    /// 1-based target slot (`1..=20`) when `kind == Pin`, or `0` when `kind == Hide`.
    #[serde(default)]
    pub pin_slot: u8,
    #[serde(default)]
    pub updated_at: u64,
}

/// Synced `candidate_overrides` record (including deletion tombstones with `op_kind == 0`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UserSyncCandidateOverride {
    pub scheme_code: String,
    pub surface: String,
    /// `0` = deletion tombstone (unpin/unhide), `1` = Pin, `2` = Hide.
    pub op_kind: u8,
    #[serde(default)]
    pub pin_slot: u8,
    pub updated_at: u64,
    #[serde(default)]
    pub write_gen: u64,
}

/// Per-scheme logical/epoch clear floor propagated via `.tigersync`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UserSyncSchemeFloor {
    pub scheme: InputScheme,
    pub cleared_before_epoch: u64,
    #[serde(default)]
    pub reset_floor: u64,
}

/// Single-item deletion tombstone propagated via `.tigersync` to prevent cross-device resurrection.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UserSyncForgetTombstone {
    pub query: String,
    #[serde(default)]
    pub scheme: Option<InputScheme>,
    pub forgotten_at_secs: u64,
    #[serde(default)]
    pub reset_floor: u64,
}

/// Portable, privacy-safe `.tigersync` snapshot of personal language habits (v1–v5).
/// - v1/v2: legacy wall-clock snapshots without scheme-scoped bigrams or separate global/scheme causal floors.
/// - v3: scheme-scoped bigrams (`UserSyncBigram.scheme`) and causal per-row `write_gen` + global/scheme/forget floors.
/// - v4: immutable `orig_weight` on all four synced tables for decay-invariant equal-provenance CRDT convergence.
/// - v5: explicit candidate bar hard controls (`candidate_overrides` Pin-at-N / Hide + deletion tombstones).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct UserSyncSnapshot {
    pub version: u32,
    pub exported_at_secs: u64,
    #[serde(default)]
    pub cleared_before_epoch: u64,
    #[serde(default)]
    pub reset_floor: u64,
    #[serde(default)]
    pub scheme_floors: Vec<UserSyncSchemeFloor>,
    #[serde(default)]
    pub forget_tombstones: Vec<UserSyncForgetTombstone>,
    #[serde(default)]
    pub habits: Vec<UserSyncHabit>,
    #[serde(default)]
    pub bigrams: Vec<UserSyncBigram>,
    #[serde(default)]
    pub negative_feedback: Vec<UserSyncNegativeFeedback>,
    #[serde(default)]
    pub personal_entities: Vec<UserSyncPersonalEntity>,
    #[serde(default)]
    pub candidate_overrides: Vec<UserSyncCandidateOverride>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncPersonalEntity {
    pub raw_code: String,
    pub surface: String,
    pub effective_weight: f64,
    pub confirmations: u32,
    pub updated_at: u64,
    #[serde(default)]
    pub write_gen: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orig_weight: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncHabit {
    pub raw_code: String,
    pub context_prev: String,
    pub surface: String,
    pub pos_hits: u32,
    pub locked_hits: u32,
    pub neg_hits: u32,
    pub updated_at: u64,
    #[serde(default)]
    pub effective_weight: Option<f64>,
    #[serde(default)]
    pub write_gen: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orig_weight: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncBigram {
    #[serde(default)]
    pub scheme: InputScheme,
    pub left_char: String,
    pub right_char: String,
    pub hits: u32,
    pub updated_at: u64,
    #[serde(default)]
    pub effective_weight: Option<f64>,
    #[serde(default)]
    pub write_gen: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orig_weight: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncNegativeFeedback {
    pub raw_code: String,
    pub rejected_surface: String,
    pub preferred_surface: String,
    pub count: u32,
    pub updated_at: u64,
    #[serde(default)]
    pub effective_weight: Option<f64>,
    #[serde(default)]
    pub write_gen: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orig_weight: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UserSyncImportReport {
    pub habits_merged: usize,
    pub bigrams_merged: usize,
    pub negative_feedback_merged: usize,
    #[serde(default)]
    pub personal_entities_merged: usize,
    #[serde(default)]
    pub candidate_overrides_merged: usize,
    pub total_habits: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InitResponse<S> {
    pub stats: EngineStats,
    pub snapshot: SessionSnapshot,
    pub scenarios: S,
    pub user_store: UserStoreSummary,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BatchKeysRequest {
    #[serde(default)]
    pub sequence: String,
    #[serde(default)]
    pub actions: Option<Vec<KeyAction>>,
    #[serde(default)]
    pub reset_first: bool,
    #[serde(default)]
    pub commit_at_end: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchKeysResponse {
    pub steps: Vec<SessionSnapshot>,
    pub final_snapshot: SessionSnapshot,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResetRequest {
    #[serde(default)]
    pub clear_history: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LookupRequest {
    pub text: String,
    #[serde(default)]
    pub enable_stem2: Option<bool>,
    #[serde(default)]
    pub input_scheme: Option<InputScheme>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LookupResponse {
    pub chars: Vec<CharCodeInfo>,
    pub hint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeletePhraseRequest {
    pub id: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ClearHabitsRequest {
    #[serde(default)]
    pub clear_phrases: bool,
    #[serde(default)]
    pub clear_notebook: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TogglePackRequest {
    pub id: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TogglePackResponse {
    pub packs: Vec<PackInfo>,
    pub enabled_packs: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForgetHabitRequest {
    pub query: String,
    #[serde(default)]
    pub input_scheme: Option<InputScheme>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForgetHabitResponse {
    pub deleted: usize,
    pub summary: UserStoreSummary,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PollRefinedRequest {
    #[serde(default)]
    pub after_revision: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PollRefinedResponse {
    pub ready: bool,
    pub snapshot: Option<SessionSnapshot>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AckRefinedRequest {
    #[serde(default)]
    pub revision: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AckRefinedResponse {
    pub acked: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PinCandidateRequest {
    #[serde(default)]
    pub input_scheme: Option<InputScheme>,
    pub code: String,
    pub surface: String,
    pub pin_slot: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnpinCandidateRequest {
    #[serde(default)]
    pub input_scheme: Option<InputScheme>,
    pub code: String,
    pub surface: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HideCandidateRequest {
    #[serde(default)]
    pub input_scheme: Option<InputScheme>,
    /// Omit or pass `"*"` for MohuZrm global multi-character phrase hide.
    #[serde(default)]
    pub code: Option<String>,
    pub surface: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnhideCandidateRequest {
    #[serde(default)]
    pub input_scheme: Option<InputScheme>,
    /// Omit or pass `"*"` for MohuZrm global multi-character phrase unhide.
    #[serde(default)]
    pub code: Option<String>,
    pub surface: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateOverridesResponse {
    pub overrides: Vec<CandidateOverrideEntry>,
    pub summary: UserStoreSummary,
}
