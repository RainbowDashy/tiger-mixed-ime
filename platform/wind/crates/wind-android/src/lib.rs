//! Pure-Rust UniFFI bridge (`libwind_android.so`) connecting the WindInputAndroid Kotlin UI
//! directly to `tiger-core` (`AsyncEngineHost`) with zero Rime/OpenCC/network dependencies.

#![forbid(unsafe_code)]

mod engine;
pub mod types;

use std::path::Path;
use std::sync::Arc;

use engine::TigerMobileEngine;
pub use types::{
    AmendPhase, AmendUiInfo, CandidateMenuItemInfo, CandidateOverrideInfo, CandidateOverrideKind,
    CandidateTooltipInfo, CandidateUpdate, CandidateWindow, ConfigError, ConfigField, ConfigValue,
    DailyTotalInfo, DictImportInfo, DictImportSectionInfo, EditOp, EmojiModuleInfo, EngineCommand,
    InputStatus, InstalledSchemaInfo, KeyResult, KeySource, LayoutInfo, LeadingReadingInfo,
    PhraseInfo, PreeditFocusKind, PreeditSegmentInfo, PressKey, QuickMixMembersInfo,
    SchemaDictItem, SchemaInfo, SchemaSettingGroup, SchemaSettingItem, SchemaSettingKind,
    SchemaSettingsInfo, SchemeDeleteInfo, SchemeFormInfo, SchemeFormSet, SchemeImportInfo,
    SchemePreviewInfo, StatsSummaryInfo, TextDiffRange, TextSegment, TooltipSectionStateInfo,
    UiEventListener, UserWordInfo, UserWordPageInfo,
};

uniffi::setup_scaffolding!();

/// Initialize Rust logging -> Android logcat (`tag: TigerWindRust`). Safe to call repeatedly.
#[uniffi::export]
pub fn init_logging(filter: String) {
    #[cfg(target_os = "android")]
    {
        use tracing_subscriber::filter::{LevelFilter, Targets};
        use tracing_subscriber::layer::SubscriberExt;
        use tracing_subscriber::util::SubscriberInitExt;
        let trimmed = filter.trim();
        let targets = if trimmed.is_empty() {
            Targets::new().with_default(LevelFilter::WARN)
        } else {
            trimmed
                .parse::<Targets>()
                .unwrap_or_else(|_| Targets::new().with_default(LevelFilter::WARN))
        };
        let _ = tracing_subscriber::registry()
            .with(targets)
            .with(tracing_android::layer("TigerWindRust").expect("android tracing layer"))
            .try_init();
    }
    #[cfg(not(target_os = "android"))]
    let _ = filter;
}

/// Process-wide IME core handle exported to Kotlin via UniFFI (`uniffi.wind_android.WindCore`).
#[derive(uniffi::Object)]
pub struct WindCore {
    inner: Arc<TigerMobileEngine>,
}

#[uniffi::export]
impl WindCore {
    #[uniffi::constructor]
    pub fn new(
        data_dir: String,
        user_root: String,
        local_root: String,
        schema: String,
        listener: Arc<dyn UiEventListener>,
    ) -> Arc<Self> {
        Arc::new(Self {
            inner: TigerMobileEngine::new(
                Path::new(&data_dir),
                Path::new(&user_root),
                Path::new(&local_root),
                &schema,
                listener,
            ),
        })
    }

    pub fn mount_user_dir(&self, user_root: String) -> Result<(), ConfigError> {
        self.inner.mount_user_dir(&user_root)
    }

    pub fn is_fallback_engine(&self) -> bool {
        self.inner.is_fallback_engine()
    }

    pub fn current_status(&self) -> InputStatus {
        self.inner.current_status()
    }

    pub fn key_down(&self, vk: u32, modifiers: u32) -> KeyResult {
        self.inner.key_down(vk, modifiers)
    }

    pub fn press(&self, key: PressKey, source: KeySource) -> KeyResult {
        self.inner.press(key, source)
    }

    pub fn set_keypad(&self, _on: bool) -> KeyResult {
        // Tiger Mixed IME uses 26-key QWERTY; toggling T9 is a clean no-op.
        KeyResult::default()
    }

    pub fn keypad_supported(&self, _schema_id: String) -> bool {
        false
    }

    pub fn keypad_active(&self) -> bool {
        false
    }

    pub fn press_literal(&self, text: String) -> KeyResult {
        self.inner.press_literal(&text)
    }

    pub fn set_auto_space(&self, on: bool) {
        self.inner.set_auto_space(on);
    }

    pub fn set_touch_quick_trigger(&self, on: bool) {
        self.inner.set_touch_quick_trigger(on);
    }

    pub fn set_touch_key_bindings(&self, spec: String) {
        self.inner.set_touch_key_bindings(&spec);
    }

    pub fn focus_gained(&self) {
        self.inner.focus_gained();
    }

    pub fn set_preceding_text(&self, text: String) {
        self.inner.set_preceding_text(text);
    }

    pub fn set_learning_suspended(&self, on: bool) {
        self.inner.set_learning_suspended(on);
    }

    pub fn set_password_mode(&self, on: bool) {
        self.inner.set_password_mode(on);
    }

    pub fn note_passthrough_char(&self, ch: String) {
        if let Some(c) = ch.chars().next() {
            self.inner.note_passthrough_char(c);
        }
    }

    pub fn focus_lost(&self) {
        self.inner.focus_lost();
    }

    pub fn run_command(&self, cmd: EngineCommand) {
        self.inner.run_command(cmd);
    }

    pub fn schemas(&self) -> Vec<SchemaInfo> {
        self.inner.schemas()
    }

    pub fn separator_key(&self) -> Option<String> {
        self.inner.separator_key()
    }

    pub fn candidates(&self, offset: u32, limit: u32) -> CandidateWindow {
        self.inner.candidates(offset as usize, limit as usize, false)
    }

    pub fn candidates_with_comments(&self, offset: u32, limit: u32) -> CandidateWindow {
        self.inner.candidates(offset as usize, limit as usize, true)
    }

    pub fn select_candidate(&self, index: u32) -> KeyResult {
        self.inner.select_candidate(index as usize, true)
    }

    pub fn select_candidate_plain(&self, index: u32) -> KeyResult {
        self.inner.select_candidate(index as usize, false)
    }

    /// Select a candidate with text & revision stability guards so an asynchronous Stage-2
    /// reorder arriving mid-tap never commits an unintended candidate.
    pub fn select_candidate_matching(
        &self,
        index: u32,
        expected_text: String,
        expected_revision: u64,
        auto_space: bool,
    ) -> KeyResult {
        self.inner.select_candidate_matching(
            index as usize,
            &expected_text,
            expected_revision,
            auto_space,
        )
    }

    /// Mobile direct trigger for Smart Amend (equivalent to pressing `Tab` while composing).
    pub fn trigger_amend(&self) -> KeyResult {
        self.inner.trigger_amend()
    }

    /// Mobile direct tap on a preedit segment: jumps `LockedFocus` directly to `span_index`.
    pub fn focus_amend_span(&self, span_index: u32) -> KeyResult {
        self.inner.focus_amend_span(span_index as usize)
    }

    /// Mobile capsule confirm/exit action (`✓/→`): pins active 1-code capsule and returns to `Normal`
    /// for seamless continuation typing, or closes an empty slot/focus back to `Normal`.
    pub fn exit_amend_capsule(&self) -> KeyResult {
        self.inner.exit_amend_capsule()
    }

    /// Mobile capsule cancel action (`×`): drops unpinned amend state back to `Normal` without
    /// deleting preedit or earlier pinned patches (no-op if already `Normal`).
    pub fn cancel_amend(&self) -> KeyResult {
        self.inner.cancel_amend()
    }

    /// Fully clears the active preedit buffer, amend state, and pinned patches in one step
    /// (for keyboard dismissal, editor cursor click, or explicit ClearInput).
    pub fn clear_composition(&self) -> KeyResult {
        self.inner.clear_composition()
    }

    /// Acknowledge that the Android UI thread has accepted & is rendering the Stage-2 refined
    /// snapshot at `revision`, promoting any deferred Layer-2 hold and remaining candidate pages.
    pub fn ack_refined(&self, revision: u64) -> bool {
        self.inner.ack_refined(revision)
    }

    pub fn leading_readings(&self) -> Vec<LeadingReadingInfo> {
        self.inner.leading_readings()
    }

    pub fn set_leading_reading(&self, _head: String, _orig_len: u32) -> Option<KeyResult> {
        None
    }

    pub fn candidate_menu(&self, index: u32) -> Vec<CandidateMenuItemInfo> {
        self.inner.candidate_menu(index as usize)
    }

    pub fn candidate_tooltip(&self, index: u32) -> Vec<CandidateTooltipInfo> {
        self.inner.candidate_tooltip(index as usize)
    }

    pub fn candidate_menu_run(&self, index: u32, action: String) -> bool {
        self.inner.candidate_menu_run(index as usize, &action)
    }

    /// Pin `surface` at 1-based `pin_slot` (`1..=20`) for `(schema_id, code)` and refresh active
    /// candidates via `host.snapshot`. Empty `schema_id` targets the active input scheme.
    pub fn pin_candidate(
        &self,
        schema_id: String,
        code: String,
        surface: String,
        pin_slot: u8,
    ) -> Result<CandidateOverrideInfo, ConfigError> {
        self.inner.pin_candidate(&schema_id, &code, &surface, pin_slot)
    }

    /// Remove an active `Pin` override for `(schema_id, code, surface)` and refresh active candidates.
    pub fn unpin_candidate(
        &self,
        schema_id: String,
        code: String,
        surface: String,
    ) -> Result<bool, ConfigError> {
        self.inner.unpin_candidate(&schema_id, &code, &surface)
    }

    /// Hide `surface` for `(schema_id, code)` (or globally for `mohu_zrm` multi-char phrases when
    /// `code` is `None`, `Some("")`, or `Some("*")`) and refresh active candidates.
    pub fn hide_candidate(
        &self,
        schema_id: String,
        code: Option<String>,
        surface: String,
    ) -> Result<CandidateOverrideInfo, ConfigError> {
        self.inner
            .hide_candidate(&schema_id, code.as_deref(), &surface)
    }

    /// Remove an active `Hide` override for `(schema_id, code, surface)` and refresh active candidates.
    pub fn unhide_candidate(
        &self,
        schema_id: String,
        code: Option<String>,
        surface: String,
    ) -> Result<bool, ConfigError> {
        self.inner
            .unhide_candidate(&schema_id, code.as_deref(), &surface)
    }

    /// List active `Pin` / `Hide` overrides (empty or `None` `schema_id` lists all schemes).
    pub fn list_candidate_overrides(&self, schema_id: Option<String>) -> Vec<CandidateOverrideInfo> {
        self.inner.list_candidate_overrides(schema_id.as_deref())
    }

    pub fn forget_user_habit(&self, query: String) -> Result<u64, ConfigError> {
        self.inner.forget_user_habit(&query)
    }

    pub fn shuangpin_layouts(&self) -> Vec<LayoutInfo> {
        self.inner.shuangpin_layouts()
    }

    pub fn config_snapshot(&self) -> String {
        self.inner.config_snapshot()
    }

    pub fn config_defaults(&self) -> String {
        self.inner.config_defaults()
    }

    pub fn config_registry(&self) -> Vec<ConfigField> {
        self.inner.config_registry()
    }

    pub fn config_set(&self, key: String, value: ConfigValue) -> Result<(), ConfigError> {
        self.inner.config_set(&key, value)
    }

    pub fn config_get(&self, key: String) -> Option<String> {
        self.inner.config_get(&key)
    }

    pub fn schema_dicts(&self, schema_id: String) -> Vec<SchemaDictItem> {
        self.inner.schema_dicts(&schema_id)
    }

    pub fn set_schema_dict_enabled(
        &self,
        schema_id: String,
        dict_id: String,
        on: bool,
    ) -> Result<(), ConfigError> {
        self.inner.set_schema_dict_enabled(&schema_id, &dict_id, on)
    }

    pub fn schema_settings(&self, schema_id: String) -> Result<SchemaSettingsInfo, ConfigError> {
        self.inner.schema_settings(&schema_id)
    }

    pub fn set_schema_setting(
        &self,
        schema_id: String,
        key: String,
        value: String,
    ) -> Result<(), ConfigError> {
        self.inner
            .set_schema_setting(&schema_id, &key, Some(&value))
    }

    pub fn reset_schema_setting(&self, schema_id: String, key: String) -> Result<(), ConfigError> {
        self.inner.set_schema_setting(&schema_id, &key, None)
    }

    pub fn reset_schema_settings(&self, schema_id: String) -> Result<(), ConfigError> {
        self.inner.reset_schema_settings(&schema_id)
    }

    pub fn scheme_form(&self, schema_id: String) -> Result<SchemeFormInfo, ConfigError> {
        self.inner.scheme_form(&schema_id)
    }

    pub fn apply_scheme_form(
        &self,
        schema_id: String,
        sets: Vec<SchemeFormSet>,
        resets: Vec<String>,
    ) -> Result<(), ConfigError> {
        self.inner.apply_scheme_form(&schema_id, sets, resets)
    }

    pub fn emoji_modules(&self) -> Vec<EmojiModuleInfo> {
        self.inner.emoji_modules()
    }

    pub fn set_emoji_module(&self, _id: String, _on: bool) -> Result<(), ConfigError> {
        Ok(())
    }

    pub fn installed_schemas(&self) -> Vec<InstalledSchemaInfo> {
        self.inner.installed_schemas()
    }

    pub fn scheme_preview(&self, _path: String) -> Result<SchemePreviewInfo, ConfigError> {
        Err(self.inner.unsupported_scheme_pkg())
    }

    pub fn scheme_import(
        &self,
        _path: String,
        _replace: bool,
    ) -> Result<SchemeImportInfo, ConfigError> {
        Err(self.inner.unsupported_scheme_pkg())
    }

    pub fn scheme_delete(&self, _id: String) -> Result<SchemeDeleteInfo, ConfigError> {
        Err(self.inner.unsupported_scheme_pkg())
    }

    pub fn set_schema_enabled(&self, _id: String, _on: bool) -> Result<(), ConfigError> {
        Err(ConfigError::rejected("内置虎码与英文方案保持常驻"))
    }

    pub fn set_schema_order(&self, _order: Vec<String>) -> Result<(), ConfigError> {
        Ok(())
    }

    pub fn tooltip_sections(&self) -> Vec<TooltipSectionStateInfo> {
        self.inner.tooltip_sections()
    }

    pub fn set_tooltip_section_enabled(&self, _label: String, _on: bool) -> Result<(), ConfigError> {
        Ok(())
    }

    pub fn quick_mix_members(&self) -> QuickMixMembersInfo {
        self.inner.quick_mix_members()
    }

    pub fn set_quick_mix_members(&self, _members: Vec<String>) -> Result<(), ConfigError> {
        Ok(())
    }

    pub fn stats_summary(&self) -> Option<StatsSummaryInfo> {
        self.inner.stats_summary()
    }

    pub fn stats_daily(&self, from: String, to: String) -> Vec<DailyTotalInfo> {
        self.inner.stats_daily(&from, &to)
    }

    pub fn stats_devices(&self) -> Vec<String> {
        Vec::new()
    }

    pub fn stats_summary_for(
        &self,
        device: String,
    ) -> Result<Option<StatsSummaryInfo>, ConfigError> {
        match device.as_str() {
            "all" | "self" | "" => Ok(self.inner.stats_summary()),
            _ => Err(ConfigError::rejected(format!("未知设备：{device}"))),
        }
    }

    pub fn stats_daily_for(
        &self,
        from: String,
        to: String,
        device: String,
    ) -> Result<Vec<DailyTotalInfo>, ConfigError> {
        match device.as_str() {
            "all" | "self" | "" => Ok(self.inner.stats_daily(&from, &to)),
            _ => Err(ConfigError::rejected(format!("未知设备：{device}"))),
        }
    }

    pub fn stats_clear(&self) -> Result<(), ConfigError> {
        self.inner.stats_clear()
    }

    pub fn user_words(
        &self,
        schema_id: String,
        query: String,
        offset: u32,
        limit: u32,
    ) -> UserWordPageInfo {
        self.inner.user_words(&schema_id, &query, offset, limit)
    }

    pub fn user_word_add(
        &self,
        schema_id: String,
        code: String,
        text: String,
    ) -> Result<(), ConfigError> {
        self.inner.user_word_add(&schema_id, &code, &text)
    }

    pub fn user_word_remove(
        &self,
        schema_id: String,
        code: String,
        text: String,
    ) -> Result<(), ConfigError> {
        self.inner.user_word_remove(&schema_id, &code, &text)
    }

    pub fn phrases(&self) -> Vec<PhraseInfo> {
        self.inner.phrases()
    }

    pub fn phrase_set_enabled(
        &self,
        code: String,
        text: String,
        enabled: bool,
    ) -> Result<(), ConfigError> {
        self.inner.phrase_set_enabled(&code, &text, enabled)
    }

    pub fn phrase_add(&self, code: String, text: String) -> Result<(), ConfigError> {
        self.inner.phrase_add(&code, &text)
    }

    pub fn phrase_remove(&self, code: String, text: String) -> Result<(), ConfigError> {
        self.inner.phrase_remove(&code, &text)
    }

    pub fn phrases_restore_defaults(&self) -> Result<u64, ConfigError> {
        Ok(0)
    }

    pub fn assoc_hold(&self, _hold: bool) {}

    pub fn assoc_history_count(&self) -> u64 {
        self.inner.assoc_history_count()
    }

    pub fn assoc_history_clear(&self) -> Result<u64, ConfigError> {
        self.inner.assoc_history_clear()
    }

    pub fn user_words_clear(&self, schema_id: String) -> Result<u64, ConfigError> {
        self.inner.user_words_clear(&schema_id)
    }

    pub fn dict_export(&self, schema_id: String) -> Result<String, ConfigError> {
        self.inner.dict_export(&schema_id)
    }

    pub fn dict_stats(
        &self,
        schema_id: String,
        _top_n: u32,
        _refresh: bool,
    ) -> Result<String, ConfigError> {
        self.inner.dict_stats(&schema_id)
    }

    pub fn dict_import(
        &self,
        schema_id: String,
        content: String,
        replace: bool,
    ) -> Result<DictImportInfo, ConfigError> {
        self.inner.dict_import(&schema_id, &content, replace)
    }
}
