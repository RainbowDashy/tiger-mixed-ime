#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

fn default_one() -> f64 {
    1.0
}

fn default_freeze_min_score_gap() -> f64 {
    1.2
}

fn default_config_version() -> u32 {
    1
}

fn default_page_size() -> usize {
    8
}

fn default_one_usize() -> usize {
    1
}

fn default_habit_half_life_ticks() -> u64 {
    10_000
}

/// Real-time tunable parameters exposed in the browser sandbox UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodeConfig {
    /// Penalty (in nats, positive number subtracted from score, e.g. 1.8) for 3-code redundant form of a 2-jian character.
    pub redundant3_penalty: f64,
    /// Penalty (in nats, positive number subtracted from score, e.g. 2.4) for 4-code redundant full form of a 2/3-jian character.
    pub redundant4_penalty: f64,
    /// Bonus (in nats, e.g. 0.6) protecting non-redundant 4-code rare characters.
    pub rare4_protection_bonus: f64,
    /// Rank penalty coefficient `beta * ln(1 + rank)` within the same code slot (default ~0.85).
    pub rank_penalty_beta: f64,
    /// Base switching gate penalty (in nats, positive number subtracted) for 2-letter all-lowercase English (default ~3.2).
    pub cs_gate_2letter: f64,
    /// Base switching gate penalty (in nats, positive number subtracted) for 3-letter all-lowercase English (default ~1.25).
    pub cs_gate_3letter: f64,
    /// Base switching gate penalty (in nats, positive number subtracted) for 4-letter all-lowercase English (default ~0.75).
    pub cs_gate_4letter: f64,
    /// Bonus (in nats) for 5+ letter dictionary English words (default ~0.6).
    pub cs_bonus_5plus: f64,
    /// Per-character emission reward to balance varying segment counts in beam search (default ~1.6).
    pub char_reward: f64,
    /// Chime-style freeze horizon in raw input keys behind the cursor (default 8).
    pub freeze_horizon_keys: usize,
    /// Beam width per lattice position (default 48).
    pub beam_width: usize,
    /// Also allow the 26 1-jian characters to be typed via their 2-letter `stem` in mid-sentence (e.g. 我=tu, 的=un, 是=ot).
    pub enable_1jian_stem2: bool,
    /// Automatically insert half-width spaces at Chinese <-> English/Number boundaries.
    pub pangu_spacing: bool,
    /// Smart Chinese punctuation pairing (`“”`, `‘’`, `，。？！【】《》`) with automatic numeric/tech exemption (`3.14`, `12:30`).
    #[serde(default = "default_true")]
    pub smart_punctuation: bool,
    /// Enable SQLite (WAL) personal word frequency, `;` lock memory, code-switch preference & backspace negative feedback.
    #[serde(default = "default_true")]
    pub enable_user_learning: bool,
    /// Multiplier on personal SQLite habit log-score adjustments (default 1.0).
    #[serde(default = "default_one")]
    pub user_learning_scale: f64,
    /// Immediately commit unique `;a`..`;z` quick symbols when typed from Idle state.
    #[serde(default = "default_true")]
    pub quick_symbol_auto_commit: bool,
    /// Minimum score gap (nats) between #1 and #2 before freezing a prefix behind the freeze horizon.
    #[serde(default = "default_freeze_min_score_gap")]
    pub freeze_min_score_gap: f64,
    /// Enable composable post-decode filter chain (traditional conversion, annotations, dedup).
    #[serde(default = "default_true")]
    pub enable_post_filters: bool,
    /// Convert output Chinese text to Traditional Chinese in the post-decode filter chain.
    #[serde(default)]
    pub traditional_output: bool,
    /// Schema version for backward-compatible config migration.
    #[serde(default = "default_config_version")]
    pub config_version: u32,
    /// Number of candidates displayed per page (default 8).
    #[serde(default = "default_page_size")]
    pub page_size: usize,
    /// Logical exponential half-life in committed-sentence ticks for personal habit decay (`0` disables decay, default `10_000`).
    #[serde(default = "default_habit_half_life_ticks")]
    pub habit_half_life_ticks: u64,
    /// Opt-in extra dictionary pack IDs (e.g. `["developer"]`; empty by default for a clean general core).
    #[serde(default)]
    pub enabled_packs: Vec<String>,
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
            freeze_horizon_keys: 8,
            beam_width: 48,
            enable_1jian_stem2: false,
            pangu_spacing: true,
            smart_punctuation: true,
            enable_user_learning: true,
            user_learning_scale: 1.0,
            quick_symbol_auto_commit: true,
            freeze_min_score_gap: 1.2,
            enable_post_filters: true,
            traditional_output: false,
            config_version: 1,
            page_size: 8,
            habit_half_life_ticks: 10_000,
            enabled_packs: Vec::new(),
        }
    }
}

/// Classification of a decoded span edge in the dual-track lattice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanKind {
    /// Single-character 1-jian when entire buffer length == 1.
    Single1,
    /// Optimal 2-code short form or 2-code single-root full character.
    Primary2,
    /// Optional 2-letter `stem` form of a 1-jian character (`我=tu`, `的=un`).
    Stem2,
    /// Optimal 3-code short form or 3-code two-root full character.
    Primary3,
    /// Non-redundant 4-code full character.
    Primary4,
    /// Soft-penalized 3-code redundant form of a character that has a 2-code short form.
    Redundant3,
    /// Soft-penalized 4-code redundant full form of a character that has a 2/3-code short form.
    Redundant4,
    /// Modeless lowercase dictionary English word (`git`, `rust`, `review`, `github` -> `GitHub`).
    EngAuto,
    /// Uppercase-triggered English span (`GitHub`, `PR`, `MyRpc`).
    EngCap,
    /// Single-quote `'...'` explicit verbatim English / identifier span (`'go'`, `'v0.2'`).
    EngVerbatim,
    /// Backtick `` `... `` Pinyin reverse-lookup span (standalone or inline mid-sentence).
    PinyinLookup,
    /// `;a`..`;z` quick symbol or `/xx` symbol/dynamic date-time macro.
    QuickSymbol,
    /// User-defined custom phrase from SQLite `custom_phrases`.
    CustomPhrase,
    /// Trailing unfinished code prefix at the very end of the buffer.
    IncompleteTail,
}

/// Detailed score breakdown for a single decoded span, rendered in the UI Lattice X-Ray panel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpanDebug {
    /// Raw key slice consumed by this span (excluding `;` / `'` control markers, or showing exact raw).
    pub raw_code: String,
    /// Output text surface for this span (before Pangu spacing).
    pub surface: String,
    /// Classification of this span.
    pub kind: SpanKind,
    /// 1-based dictionary rank within `raw_code` (1 = primary candidate).
    pub dict_rank: usize,
    /// Whether this span was explicitly pinned by the user pressing `;` mid-sentence.
    pub locked_rank: Option<usize>,
    /// Whether this span lies inside the Chime-style frozen horizon.
    pub is_frozen: bool,
    /// Language model log-probability contribution (including word cohesion bonus).
    pub lm_score: f64,
    /// Tier bonus/penalty (`0.0`, `-redundant3_penalty`, `-redundant4_penalty`, `+rare4_protection_bonus`).
    pub tier_delta: f64,
    /// Dictionary rank penalty (`-beta * ln(1 + rank - 1)`).
    pub rank_penalty: f64,
    /// Code-switching gate delta (for English spans).
    pub cs_delta: f64,
    /// Personal SQLite habit boost (+) or backspace negative-feedback suppression (-).
    #[serde(default)]
    pub user_delta: f64,
    /// Optional rich annotation (e.g. Tiger root breakdown `丿[t] 扌[u] 戈[pg]` during reverse lookup).
    #[serde(default)]
    pub annotation: Option<String>,
    /// Total additive score contribution of this span.
    pub total_span_score: f64,
}

/// A full-sentence or partial candidate returned to the UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateView {
    /// Final rendered surface text (with Pangu spacing applied when enabled).
    pub text: String,
    /// Total path score (nats).
    pub score: f64,
    /// Probability share among top candidates (`0.0..=1.0`, softmax over beam).
    pub confidence: f64,
    /// Optional inline candidate comment (Tiger code + root split hint in reverse lookup, macro label, or `⚡习惯` badge).
    #[serde(default)]
    pub comment: Option<String>,
    /// Ordered spans composing this candidate.
    pub spans: Vec<SpanDebug>,
    /// Number of raw active keys consumed by this candidate (for partial-prefix selection).
    #[serde(default)]
    pub consumed_keys: usize,
}

/// Current inline FSM input mode of the session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputMode {
    /// Idle (empty buffer).
    Idle,
    /// Normal dual-track mode (Tiger 2/3/4-code + modeless English).
    DualTrack,
    /// Inside an uppercase-triggered English span (`A-Z...`, auto-exits at word boundary or `'` delimiter).
    CapSpan,
    /// Inside an explicit `'...'` verbatim English capsule (100% shields from Tiger Code until closing `'` or Space).
    VerbatimSpan,
    /// Inside a backtick `` `... `` Pinyin reverse-lookup span (standalone or inline mid-sentence).
    ReverseLookup,
    /// Inside a `;x` quick-symbol or `/xx` slash symbol/phrase trigger.
    QuickSymbol,
}

/// Visual segment of the segmented raw-code Preedit line.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreeditSegment {
    /// Segmented raw code displayed for this span (e.g. `"tu"`, `"Rust"`, `` "`taotie" ``, `"/rq"`).
    pub display: String,
    /// Underlying raw input keys for this segment.
    pub raw: String,
    /// True if stabilized behind the 8-key Chime freeze horizon.
    pub frozen: bool,
    /// Visual style tag: `"frozen_zh" | "active_zh" | "en_auto" | "en_cap" | "en_verbatim" | "py_lookup" | "quick_sym" | "tail_raw"`.
    pub style: String,
    /// Optional badge such as `"#2"` when rank-locked via `;`, `"EN"` in verbatim capsule, or `"拼"` in reverse lookup.
    pub badge: Option<String>,
}

/// Keystroke action sent from the browser UI to the Rust session engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum KeyAction {
    /// Printable key press (`a-z`, `A-Z`, `0-9`, `'`, `;`, `` ` ``, `.`, `,`, `?`, `!`, `-`, `_`, `/`, etc.).
    Char { ch: char },
    /// Backspace key (reverts preedit atom when active, or deletes last committed char & records negative feedback!).
    Backspace,
    /// Space key (commits #1 candidate when preedit is non-empty, or inserts space when idle).
    Space,
    /// Enter key (commits raw ASCII input without mode switch when preedit is non-empty).
    Enter,
    /// Escape key (clears preedit buffer).
    Escape,
    /// Select 1-based candidate index (`1..=9`) from current candidate page.
    SelectCandidate { index: usize },
    /// Advance candidate bar to next page (`=` / `PageDown`).
    PageNext,
    /// Move candidate bar to previous page (`-` / `PageUp`).
    PagePrev,
}

/// Outcome of processing a single `KeyAction` on a `Session`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSnapshot {
    /// Text committed during this action (if Space / Enter / digit selection / smart punct triggered a commit), else `None`.
    pub committed: Option<String>,
    /// Cumulative committed text in the current document session (for left-context LM & display).
    pub committed_history: String,
    /// Current raw keystroke display (including `'`, `;`, `` ` `` markers).
    pub raw_display: String,
    /// Count of active raw code keys in buffer.
    pub active_key_count: usize,
    /// Current FSM state (`idle | dual_track | cap_span | verbatim_span | reverse_lookup | quick_symbol`).
    pub mode: InputMode,
    /// Segmented raw-code preedit spans aligned to `#1`'s segmentation.
    pub preedit_segments: Vec<PreeditSegment>,
    /// Top full-sentence or reverse-lookup candidates (`#1..#8`) with Lattice X-Ray breakdown & comments.
    pub candidates: Vec<CandidateView>,
    /// Decode latency in microseconds (`µs`).
    pub decode_us: u64,
    /// Human-readable explanation of the last state transition (including habit learning / negative feedback events!).
    pub last_event_note: String,
    /// Active configuration snapshot.
    pub config: DecodeConfig,
    /// Current 0-based candidate page index.
    #[serde(default)]
    pub page_index: usize,
    /// Total number of candidate pages available (`>= 1`).
    #[serde(default = "default_one_usize")]
    pub total_pages: usize,
    /// Monotonic per-session state revision (`0` initially).
    #[serde(default)]
    pub revision: u64,
    /// `true` when this snapshot returned fast Stage-1 candidates and a background Stage-2 neural
    /// pass is scheduled for `revision`.
    #[serde(default)]
    pub neural_pending: bool,
}

/// Reverse lookup entry for a single Chinese character so users can check Tiger codes & root split in the UI.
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

/// Summary statistics of loaded dictionaries & LM reported to UI header.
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

/// Cross-platform runtime status returned by `AsyncEngineHost` for Settings UIs (Windows/Linux/macOS/Android).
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
    /// Trigger code (either `/xx` slash code like `/mail`, `;x` override, or alpha code like `mygh`).
    pub code: String,
    /// Output text committed when selected (supports `{DATE_ISO}`, `{TIME_HM}`, etc.).
    pub content: String,
    /// Optional display label/note.
    pub comment: String,
    /// Priority order (smaller = higher priority, default 1).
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
}

fn default_sort_order() -> i32 {
    1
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

/// Automatically recorded character from `` ` `` Pinyin reverse-lookup so users can review forgotten splits.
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

/// Live telemetry & contents of the SQLite (WAL) personal habit database exposed to the UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserStoreSummary {
    pub db_path: String,
    pub wal_enabled: bool,
    pub habit_count: usize,
    pub bigram_count: usize,
    #[serde(default)]
    pub personal_entity_count: usize,
    pub custom_phrase_count: usize,
    pub notebook_count: usize,
    #[serde(default)]
    pub commit_tick: u64,
    pub top_habits: Vec<UserHabitEntry>,
    pub custom_phrases: Vec<CustomPhraseEntry>,
    pub recent_lookups: Vec<LookupNotebookEntry>,
}

/// Portable, privacy-safe `.tigersync` snapshot of personal language habits (v1 & v2).
/// Strictly excludes raw keystroke logs; includes a tombstone watermark so cleared
/// habits do not resurrect on merge, and exports pre-decayed non-negative CRDT weights in v2.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncSnapshot {
    pub version: u32,
    pub exported_at_secs: u64,
    #[serde(default)]
    pub cleared_before_epoch: u64,
    #[serde(default)]
    pub habits: Vec<UserSyncHabit>,
    #[serde(default)]
    pub bigrams: Vec<UserSyncBigram>,
    #[serde(default)]
    pub negative_feedback: Vec<UserSyncNegativeFeedback>,
    #[serde(default)]
    pub personal_entities: Vec<UserSyncPersonalEntity>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncPersonalEntity {
    pub raw_code: String,
    pub surface: String,
    pub effective_weight: f64,
    pub confirmations: u32,
    pub updated_at: u64,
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
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserSyncBigram {
    pub left_char: String,
    pub right_char: String,
    pub hits: u32,
    pub updated_at: u64,
    #[serde(default)]
    pub effective_weight: Option<f64>,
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
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UserSyncImportReport {
    pub habits_merged: usize,
    pub bigrams_merged: usize,
    pub negative_feedback_merged: usize,
    #[serde(default)]
    pub personal_entities_merged: usize,
    pub total_habits: usize,
}

/// One row appended to `benchmarks/history.jsonl` by `tiger-cli bench`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkRecord {
    pub timestamp_secs: u64,
    pub suite: String,
    pub total_cases: usize,
    pub top1_exact: usize,
    pub top1_rate: f64,
    pub top5_hits: usize,
    pub top5_rate: f64,
    pub char_accuracy: f64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub has_fivegram: bool,
    pub cold_load_ms: u64,
}
