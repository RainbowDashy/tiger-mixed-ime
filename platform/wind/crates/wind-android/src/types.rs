//! UniFFI data types & listener trait exported to the WindInputAndroid Kotlin shell.

/// A single edit operation delivered synchronously from `key_down` / `press` / `select_candidate`.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct EditOp {
    /// 0=Commit 1=SetComposition 2=DeleteBackward 3=ReplaceBackward 4=MoveCursor
    pub kind: u8,
    /// Payload text for Commit / SetComposition / ReplaceBackward.
    pub text: String,
    /// Caret char offset for SetComposition, or code-point count for DeleteBackward/ReplaceBackward.
    pub count: u32,
    /// Relative cursor movement in characters for MoveCursor.
    pub delta: i32,
}

impl EditOp {
    pub fn commit(text: impl Into<String>) -> Self {
        Self {
            kind: 0,
            text: text.into(),
            count: 0,
            delta: 0,
        }
    }

    pub fn set_composition(text: impl Into<String>, caret_chars: usize) -> Self {
        Self {
            kind: 1,
            text: text.into(),
            count: caret_chars as u32,
            delta: 0,
        }
    }

    pub fn clear_composition() -> Self {
        Self::set_composition(String::new(), 0)
    }

    pub fn delete_backward(count: usize) -> Self {
        Self {
            kind: 2,
            text: String::new(),
            count: count as u32,
            delta: 0,
        }
    }

    pub fn replace_backward(count: usize, text: impl Into<String>) -> Self {
        Self {
            kind: 3,
            text: text.into(),
            count: count as u32,
            delta: 0,
        }
    }

    pub fn move_cursor(delta: i32) -> Self {
        Self {
            kind: 4,
            text: String::new(),
            count: 0,
            delta,
        }
    }
}

/// Synchronous result of a key or candidate-selection event.
#[derive(Debug, Default, Clone, PartialEq, Eq, uniffi::Record)]
pub struct KeyResult {
    pub consumed: bool,
    pub ops: Vec<EditOp>,
    pub mode_changed: bool,
}

/// Candidate bar + preedit bar update frame pushed via [`UiEventListener::on_candidates`].
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct CandidateUpdate {
    /// Monotonic event sequence number allocated under `MobileState` lock.
    pub seq: u64,
    pub preedit: String,
    /// UTF-16 code-unit offset inside `preedit`.
    pub preedit_caret: u32,
    pub mode_label: String,
    pub composing: bool,
    pub has_candidates: bool,
    pub selected: u32,
    /// 1-based current page index.
    pub page: u32,
    pub total_pages: u32,
}

/// Engine input mode truth pushed via [`UiEventListener::on_status`].
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct InputStatus {
    /// Monotonic event sequence number allocated under `MobileState` lock.
    pub seq: u64,
    pub chinese_mode: bool,
    pub latin_input: bool,
    pub icon_label: String,
    pub full_width: bool,
    pub chinese_punct: bool,
    pub s2t_enabled: bool,
    pub s2t_shown: bool,
}

/// Active / selectable schema entry.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SchemaInfo {
    pub id: String,
    pub name: String,
    pub icon_label: String,
    pub active: bool,
}

/// High-level commands dispatched from the Android toolbar / quick panel / settings UI.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum EngineCommand {
    English,
    SelectSchema { index: u32 },
    TogglePunct,
    ToggleWidth,
    ToggleS2t,
    ReloadConfig,
    SetShuangpinLayout { id: String },
}

/// Origin of a key event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum KeySource {
    Touch,
    Physical,
}

/// Logical key press forwarded from the soft or hardware keyboard.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum PressKey {
    Char { ch: String, shifted: bool },
    Space,
    Backspace,
    Enter,
    Keypad { key: String },
}

/// Styled segment inside a candidate display string.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct TextSegment {
    pub text: String,
    pub role: Option<String>,
}

/// Paginated slice of the full candidate list pulled by the scrollable bar & expanded grid.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct CandidateWindow {
    pub items: Vec<String>,
    pub offset: u32,
    pub total: u32,
    pub selected: u32,
    pub comments: Vec<String>,
    pub text_segments: Vec<Vec<TextSegment>>,
    pub rebuilt: bool,
}

/// Shuangpin layout metadata (empty for Tiger Mixed IME; kept for UI schema compatibility).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct LayoutInfo {
    pub id: String,
    pub name: String,
    pub active: bool,
}

/// Reverse callback channel from Rust (including Stage-2 async neural refinement worker) to Kotlin.
#[uniffi::export(with_foreign)]
pub trait UiEventListener: Send + Sync {
    fn on_candidates(&self, update: CandidateUpdate);
    fn on_hide_candidates(&self, seq: u64);
    fn on_status(&self, status: InputStatus);
    fn on_toast(&self, text: String);
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct ConfigField {
    pub key: String,
    pub ty: String,
    pub options: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, uniffi::Enum)]
pub enum ConfigValue {
    Bool { v: bool },
    Int { v: i64 },
    Float { v: f64 },
    Str { v: String },
    StrList { v: Vec<String> },
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Error)]
pub enum ConfigError {
    Rejected { reason: String },
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::Rejected { reason } => f.write_str(reason),
        }
    }
}

impl std::error::Error for ConfigError {}

impl ConfigError {
    pub fn rejected(reason: impl Into<String>) -> Self {
        Self::Rejected {
            reason: reason.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct StatsSummaryInfo {
    pub today_chars: u32,
    pub today_chinese: u32,
    pub today_english: u32,
    pub total_chars: u64,
    pub active_days: u64,
    pub daily_avg: u64,
    pub streak_current: u32,
    pub streak_max: u32,
    pub week_chars: u64,
    pub month_chars: u64,
    pub max_day_chars: u32,
    pub max_day_date: String,
    pub avg_code_len: f64,
    pub first_select_rate: f64,
    pub today_speed: u32,
    pub overall_speed: u32,
    pub max_speed: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct DailyTotalInfo {
    pub date: String,
    pub total: u32,
    pub chinese: u32,
    pub english: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct UserWordInfo {
    pub code: String,
    pub text: String,
    pub weight: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct PhraseInfo {
    pub code: String,
    pub text: String,
    pub enabled: bool,
    pub is_system: bool,
    pub preview: String,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct UserWordPageInfo {
    pub items: Vec<UserWordInfo>,
    pub total: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct DictImportSectionInfo {
    pub key: String,
    pub added: u64,
    pub updated: u64,
    pub unchanged: u64,
    pub imported: u64,
    pub skipped: u64,
    pub rejected: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct DictImportInfo {
    pub sections: Vec<DictImportSectionInfo>,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct CandidateTooltipInfo {
    pub title: Option<String>,
    pub inline: bool,
    pub lines: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct LeadingReadingInfo {
    pub label: String,
    pub head: String,
    pub orig_len: u32,
    pub selected: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct CandidateMenuItemInfo {
    pub label: String,
    pub action: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct InstalledSchemaInfo {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub locked: bool,
    pub user: bool,
    pub builtin: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct TooltipSectionStateInfo {
    pub label: String,
    pub title: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct QuickMixMembersInfo {
    pub found: bool,
    pub current: Vec<String>,
    pub defaults: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct EmojiModuleInfo {
    pub id: String,
    pub label: String,
    pub description: String,
    pub user: bool,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SchemaDictItem {
    pub id: String,
    pub label: String,
    pub description: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum SchemaSettingGroup {
    Basic,
    Behavior,
    CodeTable,
    AuxCode,
    Experimental,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum SchemaSettingKind {
    Bool,
    Int,
    Choice,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SchemaSettingItem {
    pub key: String,
    pub group: SchemaSettingGroup,
    pub kind: SchemaSettingKind,
    pub value: String,
    pub default_value: String,
    pub overridden: bool,
    pub options: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SchemeFormInfo {
    pub effective: String,
    pub default_values: String,
    pub builtin: String,
    pub members: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct SchemeFormSet {
    pub key: String,
    pub value: ConfigValue,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SchemaSettingsInfo {
    pub id: String,
    pub name: String,
    pub engine_type: String,
    pub version: String,
    pub author: String,
    pub description: String,
    pub items: Vec<SchemaSettingItem>,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SchemePreviewInfo {
    pub title: String,
    pub description: String,
    pub schema_ids: Vec<String>,
    pub will_add: Vec<String>,
    pub conflicts: Vec<String>,
    pub system_refs: Vec<String>,
    pub missing: Vec<String>,
    pub overrides_builtin: Vec<String>,
    pub overrides_builtin_files: Vec<String>,
    pub ignored_config_patch: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SchemeImportInfo {
    pub imported: Vec<String>,
    pub conflicts: Vec<String>,
    pub schema_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SchemeDeleteInfo {
    pub deleted: Vec<String>,
    pub kept_shared: Vec<String>,
    pub restored_builtin: Vec<String>,
    pub schema_ids: Vec<String>,
}
