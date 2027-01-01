//! Core mobile adapter bridging WindInputAndroid's UniFFI surface to `tiger-core` (`AsyncEngineHost`).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, Weak};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tiger_core::overrides_ui::{
    CandidateOverrideTarget, OverrideMenuOp, PIN_AT_MAX, plan_override_menu,
};
use tiger_core::{load_persisted_config, AsyncEngineHost, Engine};
use tiger_types::{
    CandidateOverrideEntry as CoreOverrideEntry, CandidateOverrideKind as CoreOverrideKind,
    CandidateView, DecodeConfig, InputMode, InputScheme, KeyAction as TigerKeyAction,
    SessionSnapshot, SpanKind, UpsertPhraseRequest, UserSyncSnapshot,
};
use tracing::{error, info, warn};
use wind_keys::keymap;

use crate::types::{
    AmendPhase, AmendUiInfo, CandidateMenuItemInfo, CandidateOverrideInfo, CandidateOverrideKind,
    CandidateTooltipInfo, CandidateUpdate, CandidateWindow, ConfigError, ConfigField, ConfigValue,
    DailyTotalInfo, DictImportInfo, DictImportSectionInfo, EditOp, EmojiModuleInfo, EngineCommand,
    InputStatus, InstalledSchemaInfo, KeyResult, KeySource, LayoutInfo, LeadingReadingInfo,
    PhraseInfo, PreeditFocusKind, PreeditSegmentInfo, PressKey, QuickMixMembersInfo,
    SchemaDictItem, SchemaInfo, SchemaSettingGroup, SchemaSettingItem, SchemaSettingKind,
    SchemaSettingsInfo, SchemeFormInfo, SchemeFormSet, StatsSummaryInfo, TextDiffRange,
    TextSegment, TooltipSectionStateInfo, UiEventListener, UserWordInfo, UserWordPageInfo,
};

pub const SCHEMA_TIGER: &str = "tiger";
pub const SCHEMA_MOHU_ZRM: &str = "mohu_zrm";
pub const SCHEMA_ENGLISH: &str = "english";
const MOHU_ZRM_CODE_PREFIX: &str = "mohu_zrm:";
const DEFAULT_MOBILE_PAGE_SIZE: usize = 12;
const INPUT_SCOPE_PASSWORD_BIT: u32 = 1u32 << 31;
const MOD_SHIFT: u32 = 0x01;
const MOD_SHORTCUT_MASK: u32 = 0x0E; // Ctrl | Alt | Meta
const STATS_FILE: &str = "stats.json";
const MOBILE_PREFS_FILE: &str = "mobile_engine_prefs.json";

struct BoolSetting {
    key: &'static str,
    alias: Option<&'static str>,
    in_schema_settings: bool,
    get: fn(&DecodeConfig) -> bool,
    set: fn(&mut DecodeConfig, bool),
}

const BOOL_SETTINGS: &[BoolSetting] = &[
    BoolSetting {
        key: "tiger.smart_punctuation",
        alias: Some("input.chinese_punctuation"),
        in_schema_settings: true,
        get: |c| c.smart_punctuation,
        set: |c, v| c.smart_punctuation = v,
    },
    BoolSetting {
        key: "tiger.pangu_spacing",
        alias: None,
        in_schema_settings: true,
        get: |c| c.pangu_spacing,
        set: |c, v| c.pangu_spacing = v,
    },
    BoolSetting {
        key: "tiger.traditional_output",
        alias: Some("input.s2t"),
        in_schema_settings: true,
        get: |c| c.traditional_output,
        set: |c, v| c.traditional_output = v,
    },
    BoolSetting {
        key: "tiger.enable_user_learning",
        alias: None,
        in_schema_settings: true,
        get: |c| c.enable_user_learning,
        set: |c, v| c.enable_user_learning = v,
    },
    BoolSetting {
        key: "tiger.enable_fast_phrases",
        alias: None,
        in_schema_settings: true,
        get: |c| c.enable_fast_phrases,
        set: |c, v| c.enable_fast_phrases = v,
    },
    BoolSetting {
        key: "tiger.quick_symbol_auto_commit",
        alias: None,
        in_schema_settings: true,
        get: |c| c.quick_symbol_auto_commit,
        set: |c, v| c.quick_symbol_auto_commit = v,
    },
    BoolSetting {
        key: "tiger.enable_smart_amend",
        alias: None,
        in_schema_settings: false,
        get: |c| c.enable_smart_amend,
        set: |c, v| c.enable_smart_amend = v,
    },
    BoolSetting {
        key: "tiger.enable_suspect_underline",
        alias: None,
        in_schema_settings: false,
        get: |c| c.enable_suspect_underline,
        set: |c, v| c.enable_suspect_underline = v,
    },
];

fn find_bool_setting(key: &str, allow_alias: bool) -> Option<&'static BoolSetting> {
    BOOL_SETTINGS
        .iter()
        .find(|s| s.key == key || (allow_alias && s.alias == Some(key)))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MobilePrefs {
    #[serde(default = "default_log_level")]
    log_level: String,
    #[serde(default)]
    full_width: bool,
    #[serde(default = "default_true")]
    auto_space: bool,
    #[serde(default)]
    touch_quick_trigger: bool,
}

fn default_log_level() -> String {
    "warn".to_string()
}

fn default_true() -> bool {
    true
}

impl Default for MobilePrefs {
    fn default() -> Self {
        Self {
            log_level: default_log_level(),
            full_width: false,
            auto_space: true,
            touch_quick_trigger: false,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct DailyStatsRecord {
    chinese: u32,
    english: u32,
    commits: u32,
    top1_commits: u32,
    total_keys: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct LocalStats {
    days: BTreeMap<String, DailyStatsRecord>,
}

impl LocalStats {
    fn load(user_dir: &Path) -> Self {
        fs::read_to_string(user_dir.join(STATS_FILE))
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default()
    }

    fn save(&self, user_dir: Option<&Path>) {
        let Some(user_dir) = user_dir else {
            return;
        };
        if user_dir.as_os_str().is_empty() || fs::create_dir_all(user_dir).is_err() {
            return;
        }
        let path = user_dir.join(STATS_FILE);
        let tmp = user_dir.join(format!("{STATS_FILE}.tmp"));
        if let Ok(json) = serde_json::to_string(self)
            && fs::write(&tmp, json).is_ok()
            && fs::rename(&tmp, &path).is_err()
        {
            let _ = fs::remove_file(&tmp);
        }
    }

    fn merge_from(&mut self, other: &Self) -> bool {
        if other.days.is_empty() {
            return false;
        }
        for (date, rec) in &other.days {
            let dst = self.days.entry(date.clone()).or_default();
            dst.chinese = dst.chinese.saturating_add(rec.chinese);
            dst.english = dst.english.saturating_add(rec.english);
            dst.commits = dst.commits.saturating_add(rec.commits);
            dst.top1_commits = dst.top1_commits.saturating_add(rec.top1_commits);
            dst.total_keys = dst.total_keys.saturating_add(rec.total_keys);
        }
        true
    }

    fn record_commit(&mut self, text: &str, key_count: usize, was_top1: bool) {
        let mut zh = 0u32;
        let mut en = 0u32;
        for ch in text.chars() {
            if is_cjk(ch) {
                zh += 1;
            } else if ch.is_ascii_alphanumeric() {
                en += 1;
            }
        }
        if zh == 0 && en == 0 {
            return;
        }
        let date = today_ymd();
        let rec = self.days.entry(date).or_default();
        rec.chinese = rec.chinese.saturating_add(zh);
        rec.english = rec.english.saturating_add(en);
        rec.commits = rec.commits.saturating_add(1);
        if was_top1 {
            rec.top1_commits = rec.top1_commits.saturating_add(1);
        }
        rec.total_keys = rec.total_keys.saturating_add(key_count as u64);
    }

    fn summary(&self) -> StatsSummaryInfo {
        let today = today_ymd();
        let today_rec = self.days.get(&today);
        let today_zh = today_rec.map_or(0, |r| r.chinese);
        let today_en = today_rec.map_or(0, |r| r.english);
        let today_chars = today_zh.saturating_add(today_en);

        let mut total_chars = 0u64;
        let mut total_commits = 0u64;
        let mut top1_commits = 0u64;
        let mut total_keys = 0u64;
        let mut max_day_chars = 0u32;
        let mut max_day_date = String::new();

        for (day, r) in &self.days {
            let day_total = r.chinese.saturating_add(r.english);
            total_chars = total_chars.saturating_add(u64::from(day_total));
            total_commits = total_commits.saturating_add(u64::from(r.commits));
            top1_commits = top1_commits.saturating_add(u64::from(r.top1_commits));
            total_keys = total_keys.saturating_add(r.total_keys);
            if day_total > max_day_chars {
                max_day_chars = day_total;
                max_day_date = day.clone();
            }
        }

        let active_days = self.days.len() as u64;
        let daily_avg = total_chars.checked_div(active_days).unwrap_or(0);
        let avg_code_len = if total_chars > 0 {
            (total_keys as f64) / (total_chars as f64)
        } else {
            0.0
        };
        let first_select_rate = if total_commits > 0 {
            (top1_commits as f64) / (total_commits as f64)
        } else {
            1.0
        };

        // Recent 7 / 30 days totals
        let week_cutoff = offset_ymd(-6);
        let month_cutoff = offset_ymd(-29);
        let week_chars: u64 = self
            .days
            .range(week_cutoff..)
            .map(|(_, r)| u64::from(r.chinese.saturating_add(r.english)))
            .sum();
        let month_chars: u64 = self
            .days
            .range(month_cutoff..)
            .map(|(_, r)| u64::from(r.chinese.saturating_add(r.english)))
            .sum();

        StatsSummaryInfo {
            today_chars,
            today_chinese: today_zh,
            today_english: today_en,
            total_chars,
            active_days,
            daily_avg,
            streak_current: if today_chars > 0 { 1 } else { 0 },
            streak_max: if active_days > 0 { 1 } else { 0 },
            week_chars,
            month_chars,
            max_day_chars,
            max_day_date,
            avg_code_len,
            first_select_rate,
            today_speed: 0,
            overall_speed: 0,
            max_speed: 0,
        }
    }

    fn daily_range(&self, from: &str, to: &str) -> Vec<DailyTotalInfo> {
        let mut out = Vec::new();
        for (date, r) in &self.days {
            if date.as_str() >= from && date.as_str() <= to {
                out.push(DailyTotalInfo {
                    date: date.clone(),
                    total: r.chinese.saturating_add(r.english),
                    chinese: r.chinese,
                    english: r.english,
                });
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
enum TouchBindingAction {
    Select(usize), // 0-based candidate index
    PageNext,
    PagePrev,
}

enum OutboundEvent {
    Candidates(Box<CandidateUpdate>),
    HideCandidates(u64),
    Status(InputStatus),
    Toast(String),
}

struct MobileState {
    host_gen: u64,
    is_fallback: bool,
    user_root: Option<PathBuf>,
    event_seq: u64,
    session_id: u64,
    chinese_mode: bool,
    full_width: bool,
    learning_suspended: bool,
    password_mode: bool,
    touch_quick_trigger: bool,
    touch_bindings: HashMap<char, TouchBindingAction>,
    last_snapshot: Option<SessionSnapshot>,
    staged_refined: Option<SessionSnapshot>,
    all_candidates: Vec<CandidateView>,
    last_revision: u64,
    selected: usize,
    recent_commit_chars: usize,
    last_committed_history: String,
    last_synced_preceding: Option<String>,
    prefs: MobilePrefs,
    stats: LocalStats,
}

impl MobileState {
    fn next_event_seq(&mut self) -> u64 {
        self.event_seq = self.event_seq.saturating_add(1);
        self.event_seq
    }

    fn clear_composition_cache(&mut self) {
        self.last_snapshot = None;
        self.staged_refined = None;
        self.all_candidates.clear();
        self.selected = 0;
    }
}

pub struct TigerMobileEngine {
    engine_dir: PathBuf,
    host: RwLock<Arc<AsyncEngineHost>>,
    listener: Arc<dyn UiEventListener>,
    state: Mutex<MobileState>,
}

impl Drop for TigerMobileEngine {
    fn drop(&mut self) {
        let host = self.current_host();
        host.set_refined_callback(None);
        host.engine().flush_user_store();
    }
}

impl TigerMobileEngine {
    pub fn new(
        data_dir: &Path,
        user_root: &Path,
        _local_root: &Path,
        schema: &str,
        listener: Arc<dyn UiEventListener>,
    ) -> Arc<Self> {
        let user_root_opt = (!user_root.as_os_str().is_empty()).then(|| user_root.to_path_buf());
        if let Some(dir) = user_root_opt.as_deref() {
            let _ = fs::create_dir_all(dir);
        }
        let engine_dir = resolve_engine_data_dir(data_dir);
        let (host, is_fallback) =
            match AsyncEngineHost::from_dirs(engine_dir.clone(), user_root_opt.clone()) {
                Ok(h) => (Arc::new(h), false),
                Err(err) => {
                    error!(
                        "Failed loading tiger-core from {} (user={}): {err}; falling back to minimal engine",
                        engine_dir.display(),
                        user_root.display()
                    );
                    let fallback = Engine::from_parts(
                        "...\n的\t1000000\tu\tun\n我\t900000\tt\ttu\n",
                        "hello\thello\t-5.0\t0\n",
                        "U\t的\t-3.2\nU\t我\t-4.7\n",
                    )
                    .expect("minimal fallback engine must construct");
                    let host = match user_root_opt.clone() {
                        Some(udir) => {
                            AsyncEngineHost::from_engine_and_dirs(Arc::new(fallback), engine_dir.clone(), udir)
                        }
                        None => AsyncEngineHost::new(Arc::new(fallback)),
                    };
                    (Arc::new(host), true)
                }
            };

        let prefs = user_root_opt
            .as_deref()
            .map(load_mobile_prefs)
            .unwrap_or_default();
        let stats = user_root_opt
            .as_deref()
            .map(LocalStats::load)
            .unwrap_or_default();
        if schema == SCHEMA_MOHU_ZRM && host.engine().has_scheme(InputScheme::MohuZrm) {
            let mut cfg = host.default_config();
            if cfg.input_scheme != InputScheme::MohuZrm {
                cfg.input_scheme = InputScheme::MohuZrm;
                let _ = host.update_default_config(cfg);
            }
        }
        let mut session_cfg = host.default_config();
        session_cfg.input_scheme = active_scheme_with_host(&host);
        session_cfg.page_size = session_cfg.page_size.max(DEFAULT_MOBILE_PAGE_SIZE);
        let session_id = host.create_session(session_cfg);
        let chinese_mode = schema != SCHEMA_ENGLISH;

        let engine = Arc::new(Self {
            engine_dir,
            host: RwLock::new(Arc::clone(&host)),
            listener,
            state: Mutex::new(MobileState {
                host_gen: 1,
                is_fallback,
                user_root: user_root_opt,
                event_seq: 0,
                session_id,
                chinese_mode,
                full_width: prefs.full_width,
                learning_suspended: false,
                password_mode: false,
                touch_quick_trigger: prefs.touch_quick_trigger,
                touch_bindings: HashMap::new(),
                last_snapshot: None,
                staged_refined: None,
                all_candidates: Vec::new(),
                last_revision: 0,
                selected: 0,
                recent_commit_chars: 0,
                last_committed_history: String::new(),
                last_synced_preceding: None,
                prefs,
                stats,
            }),
        });

        engine.attach_refined_callback(&host, 1);

        // Emit initial status so Kotlin toolbar/mode badge reflects Tiger Mixed IME immediately.
        let status = {
            let mut st = engine.lock_state();
            engine.build_status_with_host(&host, &mut st)
        };
        engine.listener.on_status(status);
        info!(
            "TigerMobileEngine initialized (schema={schema}, chinese_mode={chinese_mode}, direct_boot_locked={}, fallback={is_fallback})",
            user_root.as_os_str().is_empty()
        );
        engine
    }

    fn current_host(&self) -> Arc<AsyncEngineHost> {
        Arc::clone(&self.host.read().unwrap_or_else(|p| p.into_inner()))
    }

    fn attach_refined_callback(self: &Arc<Self>, host: &AsyncEngineHost, host_gen: u64) {
        let weak: Weak<Self> = Arc::downgrade(self);
        host.set_refined_callback(Some(Arc::new(move |sid, rev| {
            if let Some(me) = weak.upgrade() {
                me.on_neural_refined(host_gen, sid, rev);
            }
        })));
    }

    pub fn is_fallback_engine(&self) -> bool {
        self.lock_state().is_fallback
    }

    pub fn current_status(&self) -> InputStatus {
        let host = self.current_host();
        let mut st = self.lock_state();
        self.build_status_with_host(&host, &mut st)
    }

    /// Mount persistent Credential-Encrypted user storage after Direct Boot unlock by swapping
    /// the inner `AsyncEngineHost` while preserving active input mode flags.
    pub fn mount_user_dir(self: &Arc<Self>, user_root: &str) -> Result<(), ConfigError> {
        let trimmed = user_root.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        let dir = PathBuf::from(trimmed);
        let (learning_suspended, password_mode, next_host_gen) = {
            let st = self.lock_state();
            if st.user_root.as_deref() == Some(dir.as_path()) && !st.is_fallback {
                return Ok(());
            }
            (
                st.learning_suspended,
                st.password_mode,
                st.host_gen.saturating_add(1),
            )
        };

        fs::create_dir_all(&dir)
            .map_err(|e| ConfigError::rejected(format!("无法创建用户目录 {}: {e}", dir.display())))?;

        // Build the persistent host outside all locks so typing/callbacks never block on disk/model load.
        let new_host = Arc::new(
            AsyncEngineHost::from_dirs(self.engine_dir.clone(), Some(dir.clone()))
                .map_err(ConfigError::rejected)?,
        );
        let disk_prefs = load_mobile_prefs(&dir);
        let mut disk_stats = LocalStats::load(&dir);

        let mut session_cfg = new_host.default_config();
        session_cfg.input_scheme = active_scheme_with_host(&new_host);
        session_cfg.page_size = session_cfg.page_size.max(DEFAULT_MOBILE_PAGE_SIZE);
        if learning_suspended || password_mode {
            session_cfg.enable_user_learning = false;
        }
        let new_session_id = new_host.create_session(session_cfg);
        self.attach_refined_callback(&new_host, next_host_gen);

        let old_host = {
            let mut g = self.host.write().unwrap_or_else(|p| p.into_inner());
            std::mem::replace(&mut *g, Arc::clone(&new_host))
        };
        old_host.set_refined_callback(None);
        old_host.engine().flush_user_store();

        let events = {
            let mut st = self.lock_state();
            st.host_gen = next_host_gen;
            st.is_fallback = false;
            st.user_root = Some(dir.clone());
            st.session_id = new_session_id;
            st.prefs = disk_prefs.clone();
            st.full_width = disk_prefs.full_width;
            st.touch_quick_trigger = disk_prefs.touch_quick_trigger;
            if disk_stats.merge_from(&st.stats) {
                disk_stats.save(Some(&dir));
            }
            st.stats = disk_stats;
            st.clear_composition_cache();
            st.last_revision = 0;
            st.recent_commit_chars = 0;
            st.last_synced_preceding = None;

            // Re-sync session config in case learning_suspended / password_mode changed during load.
            let eff_cfg = self.effective_session_config(&new_host, &st);
            let _ = new_host.set_config(new_session_id, eff_cfg);

            let hide_seq = st.next_event_seq();
            let status = self.build_status_with_host(&new_host, &mut st);
            vec![
                OutboundEvent::HideCandidates(hide_seq),
                OutboundEvent::Status(status),
            ]
        };
        drop(old_host);
        self.emit_events(events);
        info!("Mounted persistent user_dir: {}", dir.display());
        Ok(())
    }

    fn lock_state(&self) -> MutexGuard<'_, MobileState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn emit_events(&self, events: Vec<OutboundEvent>) {
        for ev in events {
            match ev {
                OutboundEvent::Candidates(u) => self.listener.on_candidates(*u),
                OutboundEvent::HideCandidates(seq) => self.listener.on_hide_candidates(seq),
                OutboundEvent::Status(s) => self.listener.on_status(s),
                OutboundEvent::Toast(t) => self.listener.on_toast(t),
            }
        }
    }

    fn on_neural_refined(&self, host_gen: u64, session_id: u64, revision: u64) {
        let host = self.current_host();
        // Use `poll_refined_unacked` so background Stage-2 delivery never prematurely promotes a
        // deferred Layer-2 hold or advances `last_polled_gen` before the Android Main Looper
        // renders the frame and confirms via `WindCore::ack_refined(revision)`.
        let Some(refined) = host.poll_refined_unacked(session_id, revision) else {
            return;
        };
        let event = {
            let mut st = self.lock_state();
            if st.host_gen != host_gen
                || session_id != st.session_id
                || refined.revision < st.last_revision
                || !has_preedit(&refined)
                || !has_preedit_opt(&st.last_snapshot)
            {
                return;
            }
            let update = self.make_candidate_update_locked(
                &host,
                &mut st,
                &refined,
                refined.candidates.len(),
                true,
            );
            // Stage until UI thread acknowledges via `ack_refined(revision)`; do not mutate
            // `last_snapshot` or `all_candidates` here so concurrent keystrokes and taps stay
            // 100% consistent with what is currently displayed on screen.
            st.staged_refined = Some(refined);
            OutboundEvent::Candidates(Box::new(update))
        };
        self.emit_events(vec![event]);
    }

    pub fn ack_refined(&self, revision: u64) -> bool {
        let host = self.current_host();
        let mut st = self.lock_state();
        if !st
            .staged_refined
            .as_ref()
            .is_some_and(|s| s.revision == revision)
        {
            return false;
        }
        let sid = st.session_id;
        if !host.ack_refined(sid, revision) {
            st.staged_refined = None;
            return false;
        }
        let Some(refined) = st.staged_refined.take() else {
            return false;
        };
        st.last_revision = refined.revision;
        let all_cands = host.all_candidates(sid);
        st.selected = if all_cands.is_empty() {
            0
        } else {
            st.selected.min(all_cands.len() - 1)
        };
        st.all_candidates = all_cands;
        st.last_snapshot = Some(refined);
        true
    }

    fn make_candidate_update_locked(
        &self,
        host: &AsyncEngineHost,
        st: &mut MobileState,
        snap: &SessionSnapshot,
        total_candidates: usize,
        refined_needs_ack: bool,
    ) -> CandidateUpdate {
        let page_size = host.default_config().page_size.max(DEFAULT_MOBILE_PAGE_SIZE);
        let seq = st.next_event_seq();
        let selected = if total_candidates == 0 {
            0
        } else {
            st.selected.min(total_candidates - 1)
        };
        let revision = if refined_needs_ack {
            snap.revision
        } else {
            st.last_revision
        };
        build_candidate_update(
            seq,
            revision,
            snap,
            active_scheme_with_host(host),
            selected,
            total_candidates,
            page_size,
            refined_needs_ack,
        )
    }

    fn sync_snapshot_locked(
        &self,
        host: &AsyncEngineHost,
        st: &mut MobileState,
        snap: SessionSnapshot,
        reset_selected: bool,
    ) -> OutboundEvent {
        st.staged_refined = None;
        st.last_revision = snap.revision;
        if has_preedit(&snap) {
            let all_cands = host.all_candidates(st.session_id);
            st.selected = if reset_selected || all_cands.is_empty() {
                0
            } else {
                st.selected.min(all_cands.len() - 1)
            };
            let update =
                self.make_candidate_update_locked(host, st, &snap, all_cands.len(), false);
            st.all_candidates = all_cands;
            st.last_snapshot = Some(snap);
            OutboundEvent::Candidates(Box::new(update))
        } else {
            st.clear_composition_cache();
            OutboundEvent::HideCandidates(st.next_event_seq())
        }
    }

    fn build_status_with_host(&self, host: &AsyncEngineHost, st: &mut MobileState) -> InputStatus {
        let cfg = host.default_config();
        let scheme = active_scheme_with_host(host);
        let latin_input = !st.chinese_mode || st.password_mode;
        let seq = st.next_event_seq();
        InputStatus {
            seq,
            chinese_mode: st.chinese_mode,
            latin_input,
            icon_label: if latin_input {
                "英".to_string()
            } else if scheme == InputScheme::MohuZrm {
                "魔".to_string()
            } else {
                "虎".to_string()
            },
            full_width: st.full_width,
            chinese_punct: cfg.smart_punctuation,
            s2t_enabled: cfg.traditional_output,
            s2t_shown: true,
        }
    }

    fn effective_session_config(&self, host: &AsyncEngineHost, st: &MobileState) -> DecodeConfig {
        let mut cfg = host.default_config();
        cfg.input_scheme = active_scheme_with_host(host);
        cfg.page_size = cfg.page_size.max(DEFAULT_MOBILE_PAGE_SIZE);
        if st.learning_suspended || st.password_mode {
            cfg.enable_user_learning = false;
        }
        cfg
    }

    fn apply_session_config_locked(
        &self,
        host: &AsyncEngineHost,
        st: &mut MobileState,
    ) -> Option<OutboundEvent> {
        let cfg = self.effective_session_config(host, st);
        let snap = host.set_config(st.session_id, cfg)?;
        Some(self.sync_snapshot_locked(host, st, snap, false))
    }

    fn refresh_active_snapshot_locked(
        &self,
        host: &AsyncEngineHost,
        st: &mut MobileState,
    ) -> Option<OutboundEvent> {
        if !has_preedit_opt(&st.last_snapshot) {
            return None;
        }
        let snap = host.snapshot(st.session_id)?;
        Some(self.sync_snapshot_locked(host, st, snap, true))
    }

    pub fn focus_gained(&self) {
        let host = self.current_host();
        let events = {
            let mut st = self.lock_state();
            let _ = host.reset_session(st.session_id, false);
            st.clear_composition_cache();
            st.recent_commit_chars = 0;
            let hide_seq = st.next_event_seq();
            let status = self.build_status_with_host(&host, &mut st);
            vec![
                OutboundEvent::HideCandidates(hide_seq),
                OutboundEvent::Status(status),
            ]
        };
        self.emit_events(events);
    }

    pub fn focus_lost(&self) {
        let host = self.current_host();
        let hide_seq = {
            let mut st = self.lock_state();
            let _ = host.reset_session(st.session_id, false);
            st.clear_composition_cache();
            st.recent_commit_chars = 0;
            st.last_synced_preceding = None;
            st.next_event_seq()
        };
        host.engine().flush_user_store();
        self.emit_events(vec![OutboundEvent::HideCandidates(hide_seq)]);
    }

    pub fn set_preceding_text(&self, text: String) {
        let host = self.current_host();
        let mut st = self.lock_state();
        if st.last_synced_preceding.as_deref() == Some(text.as_str()) {
            return;
        }
        // Preserve 96-char Cache-LM, open quote parity, and multi-char idle Backspace undo /
        // pending_retype when the editor echoes back a trailing window of our committed history.
        if !text.is_empty()
            && !st.last_committed_history.is_empty()
            && matches_committed_history_suffix(
                &text,
                &st.last_committed_history,
                st.full_width,
                st.recent_commit_chars > 0,
            )
        {
            st.last_synced_preceding = Some(text);
            return;
        }
        st.last_synced_preceding = Some(text.clone());
        st.recent_commit_chars = 0;
        let _ = host.sync_context(st.session_id, &text);
        st.last_committed_history = tail_chars(&text, 128);
    }

    pub fn note_passthrough_char(&self, ch: char) {
        let host = self.current_host();
        let mut st = self.lock_state();
        let _ = host.note_passthrough_char(st.session_id, ch);
        st.recent_commit_chars = 0;
        st.last_synced_preceding = None;
        st.last_committed_history.push(ch);
        if st.last_committed_history.chars().count() > 128 {
            st.last_committed_history = tail_chars(&st.last_committed_history, 128);
        }
    }

    pub fn set_learning_suspended(&self, on: bool) {
        let host = self.current_host();
        let ev = {
            let mut st = self.lock_state();
            if st.learning_suspended == on {
                return;
            }
            st.learning_suspended = on;
            self.apply_session_config_locked(&host, &mut st)
        };
        if let Some(ev) = ev {
            self.emit_events(vec![ev]);
        }
    }

    pub fn set_password_mode(&self, on: bool) {
        let host = self.current_host();
        let events = {
            let mut st = self.lock_state();
            if st.password_mode == on {
                return;
            }
            st.password_mode = on;
            let mut out = Vec::new();
            if on {
                let _ = host.reset_session(st.session_id, false);
                st.clear_composition_cache();
                st.recent_commit_chars = 0;
                let hide_seq = st.next_event_seq();
                out.push(OutboundEvent::HideCandidates(hide_seq));
            }
            let _ = self.apply_session_config_locked(&host, &mut st);
            out.push(OutboundEvent::Status(
                self.build_status_with_host(&host, &mut st),
            ));
            out
        };
        self.emit_events(events);
    }

    pub fn set_auto_space(&self, on: bool) {
        let mut st = self.lock_state();
        st.prefs.auto_space = on;
        save_mobile_prefs(st.user_root.as_deref(), &st.prefs);
    }

    pub fn set_touch_quick_trigger(&self, on: bool) {
        let mut st = self.lock_state();
        st.touch_quick_trigger = on;
        st.prefs.touch_quick_trigger = on;
        save_mobile_prefs(st.user_root.as_deref(), &st.prefs);
    }

    pub fn set_touch_key_bindings(&self, spec: &str) {
        let mut bindings = HashMap::new();
        for token in spec.split_whitespace() {
            let Some((lhs, rhs)) = token.split_once('=') else {
                continue;
            };
            let mut chars = lhs.chars();
            let (Some(ch), None) = (chars.next(), chars.next()) else {
                continue;
            };
            let act = if let Some(n_str) = rhs.strip_prefix("select:") {
                let Ok(n) = n_str.parse::<usize>() else {
                    continue;
                };
                if n == 0 {
                    continue;
                }
                TouchBindingAction::Select(n - 1)
            } else if rhs == "page_next" {
                TouchBindingAction::PageNext
            } else if rhs == "page_prev" {
                TouchBindingAction::PagePrev
            } else {
                continue;
            };
            bindings.insert(ch, act);
        }
        self.lock_state().touch_bindings = bindings;
    }

    pub fn key_down(&self, vk: u32, modifiers: u32) -> KeyResult {
        if (modifiers & INPUT_SCOPE_PASSWORD_BIT) != 0 {
            return KeyResult::default();
        }
        if (modifiers & MOD_SHORTCUT_MASK) != 0 {
            return KeyResult::default();
        }
        let shift = (modifiers & MOD_SHIFT) != 0;

        match vk {
            keymap::VK_ESCAPE => return self.press(PressKey::Escape, KeySource::Physical),
            keymap::VK_SPACE => return self.press(PressKey::Space, KeySource::Physical),
            keymap::VK_BACK => return self.press(PressKey::Backspace, KeySource::Physical),
            keymap::VK_RETURN => return self.press(PressKey::Enter, KeySource::Physical),
            keymap::VK_TAB => {
                return self.press(
                    if shift {
                        PressKey::ShiftTab
                    } else {
                        PressKey::Tab
                    },
                    KeySource::Physical,
                );
            }
            keymap::VK_LEFT => {
                return self.press(
                    if shift {
                        PressKey::ShiftLeft
                    } else {
                        PressKey::Left
                    },
                    KeySource::Physical,
                );
            }
            keymap::VK_RIGHT => {
                return self.press(
                    if shift {
                        PressKey::ShiftRight
                    } else {
                        PressKey::Right
                    },
                    KeySource::Physical,
                );
            }
            keymap::VK_UP => return self.shift_selection(-1, false),
            keymap::VK_DOWN => return self.shift_selection(1, false),
            keymap::VK_PRIOR => return self.shift_selection(-1, true),
            keymap::VK_NEXT => return self.shift_selection(1, true),
            _ => {}
        }

        if let Some(ch) = keymap::vk_to_ascii(vk, shift, false) {
            return self.press(
                PressKey::Char {
                    ch: ch.to_string(),
                    shifted: shift,
                },
                KeySource::Physical,
            );
        }
        KeyResult::default()
    }

    pub fn press(&self, key: PressKey, source: KeySource) -> KeyResult {
        let (
            chinese_mode,
            password_mode,
            full_width,
            had_preedit,
            mode,
            in_amend_mode,
            selected,
            touch_quick,
            binding,
        ) = {
            let st = self.lock_state();
            let had = has_preedit_opt(&st.last_snapshot);
            let mode = st
                .last_snapshot
                .as_ref()
                .map_or(InputMode::Idle, |s| s.mode);
            let in_amend = is_in_amend_mode_opt(&st.last_snapshot);
            let binding = match &key {
                PressKey::Char { ch, shifted }
                    if source == KeySource::Touch && had && !shifted && !in_amend =>
                {
                    single_char(ch).and_then(|c| st.touch_bindings.get(&c).cloned())
                }
                _ => None,
            };
            (
                st.chinese_mode,
                st.password_mode,
                st.full_width,
                had,
                mode,
                in_amend,
                st.selected,
                st.touch_quick_trigger,
                binding,
            )
        };

        if password_mode {
            return KeyResult::default();
        }

        // English / Latin mode: pass through (with full-width conversion if enabled) & track history.
        if !chinese_mode {
            return self.handle_english_mode_key(key, full_width);
        }

        // Touch custom key bindings (e.g. `,=select:2 .=select:3`) while composing in Normal mode.
        if let Some(act) = binding {
            match act {
                TouchBindingAction::Select(idx) => return self.select_candidate(idx, true),
                TouchBindingAction::PageNext => return self.shift_selection(1, true),
                TouchBindingAction::PagePrev => return self.shift_selection(-1, true),
            }
        }

        match key {
            PressKey::Tab => {
                if !had_preedit {
                    return KeyResult::default();
                }
                self.dispatch_tiger_action(TigerKeyAction::Tab, false)
            }
            PressKey::ShiftTab => {
                if !had_preedit {
                    return KeyResult::default();
                }
                self.dispatch_tiger_action(TigerKeyAction::ShiftTab, false)
            }
            PressKey::Left => {
                if !had_preedit {
                    return KeyResult::default();
                }
                self.dispatch_tiger_action(TigerKeyAction::Left, false)
            }
            PressKey::Right => {
                if !had_preedit {
                    return KeyResult::default();
                }
                self.dispatch_tiger_action(TigerKeyAction::Right, false)
            }
            PressKey::ShiftLeft => {
                if !had_preedit {
                    return KeyResult::default();
                }
                self.dispatch_tiger_action(TigerKeyAction::ShiftLeft, false)
            }
            PressKey::ShiftRight => {
                if !had_preedit {
                    return KeyResult::default();
                }
                self.dispatch_tiger_action(TigerKeyAction::ShiftRight, false)
            }
            PressKey::Escape => {
                if !had_preedit {
                    return KeyResult::default();
                }
                self.dispatch_tiger_action(TigerKeyAction::Escape, false)
            }
            PressKey::Space => {
                if !had_preedit {
                    if full_width {
                        self.note_passthrough_char('\u{3000}');
                        return KeyResult {
                            consumed: true,
                            ops: vec![EditOp::commit("\u{3000}")],
                            mode_changed: false,
                        };
                    }
                    self.note_passthrough_char(' ');
                    return KeyResult::default();
                }
                if selected > 0 && !in_amend_mode {
                    self.select_candidate(selected, true)
                } else {
                    self.dispatch_tiger_action(TigerKeyAction::Space, true)
                }
            }
            PressKey::Enter => {
                if !had_preedit {
                    self.note_passthrough_char('\n');
                    return KeyResult::default();
                }
                self.dispatch_tiger_action(TigerKeyAction::Enter, false)
            }
            PressKey::Backspace => {
                if !had_preedit {
                    let host = self.current_host();
                    let mut st = self.lock_state();
                    if st.recent_commit_chars > 0 {
                        let sid = st.session_id;
                        if let Some(snap) =
                            host.process_key_fast(sid, TigerKeyAction::Backspace, false)
                        {
                            st.last_committed_history = snap.committed_history;
                        }
                        st.recent_commit_chars -= 1;
                    }
                    return KeyResult::default();
                }
                self.dispatch_tiger_action(TigerKeyAction::Backspace, false)
            }
            PressKey::Keypad { .. } => KeyResult::default(),
            PressKey::Char { ch, shifted } => {
                let Some(raw_ch) = single_char(&ch) else {
                    return KeyResult::default();
                };
                let effective_ch = if shifted && raw_ch.is_ascii_lowercase() {
                    raw_ch.to_ascii_uppercase()
                } else {
                    raw_ch
                };

                // Touch keyboard idle `;` respects `touch_quick_trigger`: when disabled and idle,
                // commit semicolon punctuation directly instead of opening `;` QuickSymbol.
                if !had_preedit
                    && source == KeySource::Touch
                    && effective_ch == ';'
                    && !touch_quick
                {
                    let smart_punct = self.current_host().default_config().smart_punctuation;
                    let text = if full_width || smart_punct {
                        "；"
                    } else {
                        ";"
                    };
                    if let Some(c) = text.chars().next() {
                        self.note_passthrough_char(c);
                    }
                    return KeyResult {
                        consumed: true,
                        ops: vec![EditOp::commit(text)],
                        mode_changed: false,
                    };
                }

                // On touch keyboards, digits 0-9 while composing are literal unless in
                // ReverseLookup / QuickSymbol / VerbatimSpan / CapSpan / AmendMode: commit current #1
                // candidate, append literal digit, and note passthrough for SmartPunctuator.
                let in_verbatim_or_cap = matches!(mode, InputMode::VerbatimSpan | InputMode::CapSpan);
                let in_special_digit_mode = in_amend_mode
                    || matches!(
                        mode,
                        InputMode::ReverseLookup
                            | InputMode::QuickSymbol
                            | InputMode::VerbatimSpan
                            | InputMode::CapSpan
                    );
                if had_preedit
                    && source == KeySource::Touch
                    && effective_ch.is_ascii_digit()
                    && !in_special_digit_mode
                {
                    let mut ops = Vec::new();
                    let flush = if selected > 0 {
                        self.select_candidate(selected, true)
                    } else {
                        self.dispatch_tiger_action(TigerKeyAction::Space, true)
                    };
                    ops.extend(flush.ops);
                    let digit_text = if full_width {
                        to_fullwidth_char(effective_ch).to_string()
                    } else {
                        effective_ch.to_string()
                    };
                    if let Some(c) = digit_text.chars().next() {
                        self.note_passthrough_char(c);
                    }
                    ops.push(EditOp::commit(digit_text));
                    return KeyResult {
                        consumed: true,
                        ops,
                        mode_changed: flush.mode_changed,
                    };
                }

                if had_preedit
                    && source == KeySource::Physical
                    && !in_verbatim_or_cap
                    && !shifted
                {
                    if effective_ch == '=' {
                        return self.shift_selection(1, true);
                    }
                    if effective_ch == '-' {
                        return self.shift_selection(-1, true);
                    }
                }

                if had_preedit || keymap::is_idle_trigger_char(effective_ch) {
                    self.dispatch_tiger_action(TigerKeyAction::Char { ch: effective_ch }, false)
                } else if full_width && effective_ch.is_ascii() {
                    let fw = to_fullwidth_char(effective_ch);
                    self.note_passthrough_char(fw);
                    KeyResult {
                        consumed: true,
                        ops: vec![EditOp::commit(fw.to_string())],
                        mode_changed: false,
                    }
                } else {
                    self.note_passthrough_char(effective_ch);
                    KeyResult::default()
                }
            }
        }
    }

    pub fn press_literal(&self, text: &str) -> KeyResult {
        if text.is_empty() {
            return KeyResult::default();
        }
        let (had_preedit, mode) = {
            let st = self.lock_state();
            (
                has_preedit_opt(&st.last_snapshot),
                st.last_snapshot
                    .as_ref()
                    .map_or(InputMode::Idle, |s| s.mode),
            )
        };

        // Inside QuickSymbol (`/rq` or `;...`) or VerbatimSpan (`'...'`), feed literal ASCII chars
        // into the composing buffer so `/rq`, `'3.14'`, etc. work seamlessly.
        if had_preedit && matches!(mode, InputMode::QuickSymbol | InputMode::VerbatimSpan) {
            let mut combined_ops = Vec::new();
            let mut any_consumed = false;
            for ch in text.chars() {
                let res = self.dispatch_tiger_action(TigerKeyAction::Char { ch }, false);
                any_consumed |= res.consumed;
                combined_ops.extend(res.ops);
            }
            return KeyResult {
                consumed: any_consumed,
                ops: combined_ops,
                mode_changed: false,
            };
        }

        // Otherwise: if composing, flush top-1 first, note the literal passthrough chars for
        // SmartPunctuator (e.g. `3` before `.` -> `3.14`), and return `consumed = false` so
        // Kotlin commits the literal string right after our `ops`.
        let mut ops = Vec::new();
        if had_preedit {
            let flush = self.dispatch_tiger_action(TigerKeyAction::Space, true);
            ops.extend(flush.ops);
        }
        for ch in text.chars() {
            self.note_passthrough_char(ch);
        }
        KeyResult {
            consumed: false,
            ops,
            mode_changed: false,
        }
    }

    fn handle_english_mode_key(&self, key: PressKey, full_width: bool) -> KeyResult {
        match key {
            PressKey::Char { ch, shifted } => {
                let Some(raw_ch) = single_char(&ch) else {
                    return KeyResult::default();
                };
                let eff = if shifted && raw_ch.is_ascii_lowercase() {
                    raw_ch.to_ascii_uppercase()
                } else {
                    raw_ch
                };
                if full_width {
                    let fw = to_fullwidth_char(eff);
                    self.note_passthrough_char(fw);
                    return KeyResult {
                        consumed: true,
                        ops: vec![EditOp::commit(fw.to_string())],
                        mode_changed: false,
                    };
                }
                self.note_passthrough_char(eff);
                KeyResult::default()
            }
            PressKey::Space => {
                if full_width {
                    self.note_passthrough_char('\u{3000}');
                    return KeyResult {
                        consumed: true,
                        ops: vec![EditOp::commit("\u{3000}")],
                        mode_changed: false,
                    };
                }
                self.note_passthrough_char(' ');
                KeyResult::default()
            }
            PressKey::Enter => {
                self.note_passthrough_char('\n');
                KeyResult::default()
            }
            PressKey::Backspace
            | PressKey::Tab
            | PressKey::ShiftTab
            | PressKey::Left
            | PressKey::Right
            | PressKey::ShiftLeft
            | PressKey::ShiftRight
            | PressKey::Escape
            | PressKey::Keypad { .. } => KeyResult::default(),
        }
    }

    pub fn trigger_amend(&self) -> KeyResult {
        self.press(PressKey::Tab, KeySource::Touch)
    }

    pub fn exit_amend_capsule(&self) -> KeyResult {
        let host = self.current_host();
        let (result, events) = {
            let mut st = self.lock_state();
            if !st.chinese_mode || st.password_mode || !has_preedit_opt(&st.last_snapshot) {
                return KeyResult::default();
            }
            let Some(ui) = st.last_snapshot.as_ref().and_then(|s| s.amend_ui.as_ref()) else {
                return KeyResult::default();
            };
            if ui.phase != tiger_types::AmendPhase::SlotFocus {
                return KeyResult::default();
            }

            let sid = st.session_id;
            let prev_keys = st
                .last_snapshot
                .as_ref()
                .map_or(0, |s| s.active_key_count);
            let password_mode = st.password_mode;

            let snap = if ui.editing_raw {
                if !st.all_candidates.is_empty() {
                    // CJK SlotDraft with candidates (e.g. Tiger 1-key Single1 or >=2-key CJK
                    // draft): select #1 so tiger-core splices the draft and returns to Normal.
                    st.staged_refined = None;
                    let Some(s) = host.process_key_fast(
                        sid,
                        TigerKeyAction::SelectCandidate { index: 1 },
                        password_mode,
                    ) else {
                        return KeyResult::default();
                    };
                    s
                } else {
                    let is_non_cjk_draft = !ui.focus_raw_code.is_empty()
                        && !ui.focus_surface.is_empty()
                        && ui.focus_surface == ui.focus_raw_code;
                    let is_valid_len_draft = ui.focus_raw_code.len() >= 2;
                    if is_non_cjk_draft || is_valid_len_draft {
                        // Valid non-CJK (or >=2-key) draft: Right commits into atoms; if that
                        // remained in SlotFocus on span+1, follow up with Escape in one atomic
                        // transition so tapping ✓ always confirms and returns cleanly to Normal.
                        st.staged_refined = None;
                        let Some(after_right) =
                            host.process_key_fast(sid, TigerKeyAction::Right, password_mode)
                        else {
                            return KeyResult::default();
                        };
                        if is_in_amend_mode(&after_right) {
                            host.process_key_fast(sid, TigerKeyAction::Escape, password_mode)
                                .unwrap_or(after_right)
                        } else {
                            after_right
                        }
                    } else {
                        // Unconfirmable empty or 0-candidate 1-key CJK draft (e.g. MohuZrm "j"):
                        // safe no-op that preserves the draft and current span focus.
                        return KeyResult::default();
                    }
                }
            } else if !ui.aux_keys.is_empty() {
                st.staged_refined = None;
                let Some(s) = host.process_key_fast(sid, TigerKeyAction::Right, password_mode)
                else {
                    return KeyResult::default();
                };
                s
            } else {
                st.staged_refined = None;
                let Some(s) = host.process_key_fast(sid, TigerKeyAction::Escape, password_mode)
                else {
                    return KeyResult::default();
                };
                s
            };

            self.apply_snapshot_locked(&host, &mut st, true, prev_keys, false, snap)
        };
        self.emit_events(events);
        result
    }

    pub fn cancel_amend(&self) -> KeyResult {
        let (chinese_mode, password_mode, had_preedit, in_amend) = {
            let st = self.lock_state();
            (
                st.chinese_mode,
                st.password_mode,
                has_preedit_opt(&st.last_snapshot),
                is_in_amend_mode_opt(&st.last_snapshot),
            )
        };
        if !chinese_mode || password_mode || !had_preedit || !in_amend {
            return KeyResult::default();
        }
        self.dispatch_tiger_action(TigerKeyAction::Escape, false)
    }

    pub fn clear_composition(&self) -> KeyResult {
        let host = self.current_host();
        let (result, events) = {
            let mut st = self.lock_state();
            let had_preedit = has_preedit_opt(&st.last_snapshot);
            st.staged_refined = None;
            if !had_preedit {
                return KeyResult::default();
            }
            let _ = host.reset_session(st.session_id, false);
            st.clear_composition_cache();
            let hide_seq = st.next_event_seq();
            (
                KeyResult {
                    consumed: true,
                    ops: vec![EditOp::clear_composition()],
                    mode_changed: false,
                },
                vec![OutboundEvent::HideCandidates(hide_seq)],
            )
        };
        self.emit_events(events);
        result
    }

    /// Directly focuses `target_span` in `SlotFocus` via `KeyAction::FocusAmendSpan`.
    pub fn focus_amend_span(&self, target_span: usize) -> KeyResult {
        let can_focus = {
            let st = self.lock_state();
            st.chinese_mode && !st.password_mode && has_preedit_opt(&st.last_snapshot)
        };
        if !can_focus {
            return KeyResult::default();
        }
        self.dispatch_tiger_action(
            TigerKeyAction::FocusAmendSpan {
                span_index: target_span,
            },
            false,
        )
    }

    /// Move candidate highlight by 1 item (`by_page == false`) or by 1 page (`by_page == true`)
    /// across `st.all_candidates` while keeping `Session.page_index == 0`.
    fn shift_selection(&self, delta: i32, by_page: bool) -> KeyResult {
        let host = self.current_host();
        let page_size = host.default_config().page_size.max(DEFAULT_MOBILE_PAGE_SIZE);
        let event = {
            let mut st = self.lock_state();
            let len = if has_preedit_opt(&st.last_snapshot) && !st.all_candidates.is_empty() {
                st.all_candidates.len()
            } else {
                return KeyResult::default();
            };
            st.selected = if by_page {
                let total_pages = len.div_ceil(page_size).max(1);
                let cur_page = st.selected / page_size;
                let next_page = if delta > 0 {
                    (cur_page + 1).min(total_pages - 1)
                } else {
                    cur_page.saturating_sub(1)
                };
                (next_page * page_size).min(len - 1)
            } else if delta > 0 {
                (st.selected + 1).min(len - 1)
            } else {
                st.selected.saturating_sub(1)
            };
            let snap = st.last_snapshot.clone().expect("checked above");
            OutboundEvent::Candidates(Box::new(self.make_candidate_update_locked(
                &host, &mut st, &snap, len, false,
            )))
        };
        self.emit_events(vec![event]);
        KeyResult {
            consumed: true,
            ops: Vec::new(),
            mode_changed: false,
        }
    }

    fn dispatch_tiger_action(&self, action: TigerKeyAction, was_top1_commit: bool) -> KeyResult {
        let host = self.current_host();
        let (result, events) = {
            let mut st = self.lock_state();
            st.staged_refined = None;
            let sid = st.session_id;
            let had_preedit = has_preedit_opt(&st.last_snapshot);
            let prev_keys = st
                .last_snapshot
                .as_ref()
                .map_or(0, |s| s.active_key_count);
            let Some(snap) = host.process_key_fast(sid, action, st.password_mode) else {
                return KeyResult::default();
            };
            self.apply_snapshot_locked(&host, &mut st, had_preedit, prev_keys, was_top1_commit, snap)
        };
        self.emit_events(events);
        result
    }

    fn apply_snapshot_locked(
        &self,
        host: &AsyncEngineHost,
        st: &mut MobileState,
        had_preedit: bool,
        prev_keys: usize,
        was_top1: bool,
        snap: SessionSnapshot,
    ) -> (KeyResult, Vec<OutboundEvent>) {
        let still_composing = has_preedit(&snap);
        let mut ops = Vec::new();

        if let Some(raw_commit) = snap.committed.as_deref() {
            let committed = if st.full_width {
                to_fullwidth_str(raw_commit)
            } else {
                raw_commit.to_string()
            };
            if !committed.is_empty() {
                ops.push(EditOp::commit(committed.clone()));
                st.recent_commit_chars = committed.chars().count();
                st.last_committed_history = snap.committed_history.clone();
                st.last_synced_preceding = None;
                if !st.learning_suspended && !st.password_mode {
                    st.stats.record_commit(&committed, prev_keys.max(1), was_top1);
                    st.stats.save(st.user_root.as_deref());
                }
            }
        }

        if still_composing {
            let preedit = format_preedit(&snap);
            let caret_utf16 = preedit.encode_utf16().count();
            ops.push(EditOp::set_composition(preedit, caret_utf16));
        } else if had_preedit && snap.committed.is_none() {
            ops.push(EditOp::clear_composition());
        }
        let ev = self.sync_snapshot_locked(host, st, snap, true);

        let consumed = had_preedit || still_composing || !ops.is_empty();
        (
            KeyResult {
                consumed,
                ops,
                mode_changed: false,
            },
            vec![ev],
        )
    }

    pub fn candidates(&self, offset: usize, limit: usize, with_comments: bool) -> CandidateWindow {
        let st = self.lock_state();
        if st.all_candidates.is_empty() {
            return CandidateWindow {
                items: Vec::new(),
                offset: offset as u32,
                total: 0,
                selected: 0,
                comments: Vec::new(),
                text_segments: Vec::new(),
                rebuilt: false,
                diff_ranges: Vec::new(),
                revision: st.last_revision,
            };
        }
        let total = st.all_candidates.len();
        let start = offset.min(total);
        let end = start.saturating_add(limit).min(total);
        let slice = &st.all_candidates[start..end];
        let items: Vec<String> = slice.iter().map(|c| c.text.clone()).collect();
        let in_amend = is_in_amend_mode_opt(&st.last_snapshot);
        let comments = if with_comments {
            slice.iter().map(format_candidate_comment).collect()
        } else if in_amend
            && slice
                .iter()
                .any(|c| c.comment.as_deref().is_some_and(|s| s.contains('↔')))
        {
            slice
                .iter()
                .map(|c| {
                    c.comment
                        .as_deref()
                        .filter(|s| s.contains('↔'))
                        .unwrap_or_default()
                        .to_string()
                })
                .collect()
        } else {
            Vec::new()
        };
        let text_segments = vec![Vec::<TextSegment>::new(); items.len()];
        let diff_ranges = slice.iter().map(map_candidate_diff_ranges).collect();
        CandidateWindow {
            items,
            offset: offset as u32,
            total: total as u32,
            selected: st.selected.min(total.saturating_sub(1)) as u32,
            comments,
            text_segments,
            rebuilt: false,
            diff_ranges,
            revision: st.last_revision,
        }
    }

    pub fn select_candidate(&self, abs_index: usize, auto_space: bool) -> KeyResult {
        self.select_candidate_matching(abs_index, "", 0, auto_space)
    }

    pub fn select_candidate_matching(
        &self,
        abs_index: usize,
        expected_text: &str,
        _expected_revision: u64,
        _auto_space: bool,
    ) -> KeyResult {
        let host = self.current_host();
        let (result, events) = {
            let mut st = self.lock_state();
            if !has_preedit_opt(&st.last_snapshot) {
                return KeyResult::default();
            }
            let prev_keys = st
                .last_snapshot
                .as_ref()
                .map_or(0, |s| s.active_key_count);
            let unacked_stage1 = st
                .last_snapshot
                .as_ref()
                .is_some_and(|s| s.neural_pending);
            let page_size = st
                .last_snapshot
                .as_ref()
                .map_or(DEFAULT_MOBILE_PAGE_SIZE, |s| s.config.page_size)
                .max(1);
            let sid = st.session_id;

            // Preserve unacked Stage-1 WYSIWYG for non-top1 index selections (e.g. `,=select:2`
            // or physical `↓`+`Space`) while keeping `abs_index == 0` on Stage-2 top-1 parity.
            let unacked_non_top1 = expected_text.is_empty() && abs_index > 0 && unacked_stage1;
            let stage1_vis_text = if unacked_non_top1 {
                let Some(vis_text) = st.all_candidates.get(abs_index).map(|c| c.text.clone())
                else {
                    return KeyResult::default();
                };
                Some(vis_text)
            } else {
                None
            };
            st.staged_refined = None;
            if unacked_non_top1 && abs_index < page_size {
                let Some(snap) = host.process_key_fast(
                    sid,
                    TigerKeyAction::SelectCandidate {
                        index: abs_index + 1,
                    },
                    st.password_mode,
                ) else {
                    return KeyResult::default();
                };
                self.apply_snapshot_locked(&host, &mut st, true, prev_keys, false, snap)
            } else {
                let query_text = stage1_vis_text.as_deref().unwrap_or(expected_text);
                let Some(snap) = host.select_candidate_matching(sid, query_text, Some(abs_index))
                else {
                    return KeyResult::default();
                };
                if snap.last_event_note.ends_with("candidate not found") {
                    if !query_text.is_empty() {
                        let ev = self.sync_snapshot_locked(&host, &mut st, snap, false);
                        (
                            KeyResult {
                                consumed: true,
                                ops: Vec::new(),
                                mode_changed: false,
                            },
                            vec![ev],
                        )
                    } else {
                        return KeyResult::default();
                    }
                } else {
                    let was_top1 = !unacked_non_top1
                        && snap
                            .last_event_note
                            .starts_with("select_candidate_matching(#1):");
                    self.apply_snapshot_locked(&host, &mut st, true, prev_keys, was_top1, snap)
                }
            }
        };
        self.emit_events(events);
        result
    }

    pub fn candidate_tooltip(&self, abs_index: usize) -> Vec<CandidateTooltipInfo> {
        let cand = {
            let st = self.lock_state();
            st.all_candidates.get(abs_index).cloned()
        };
        let Some(cand) = cand else {
            return Vec::new();
        };
        let mut sections = Vec::new();

        // Character codes & root splits from tiger-core companion assets.
        let host = self.current_host();
        let scheme = active_scheme_with_host(&host);
        let char_infos = host.engine().lookup_chars_for_scheme(&cand.text, true, scheme);
        if !char_infos.is_empty() {
            let mut code_lines = Vec::new();
            for ci in char_infos.into_iter().take(6) {
                let codes: Vec<&str> = ci.codes.iter().map(|b| b.code.as_str()).take(3).collect();
                let mut line = format!("{}  {}", ci.ch, codes.join(" / "));
                if !ci.root_split.is_empty() {
                    line.push_str(&format!("  [{}]", ci.root_split));
                }
                if !ci.pinyin.is_empty() {
                    line.push_str(&format!("  {}", ci.pinyin));
                }
                code_lines.push(line);
            }
            sections.push(CandidateTooltipInfo {
                title: Some(
                    if scheme == InputScheme::MohuZrm {
                        "魔虎编码"
                    } else {
                        "虎码编码"
                    }
                    .to_string(),
                ),
                inline: false,
                lines: code_lines,
            });
        }

        if let Some(comment) = cand.comment.filter(|c| !c.trim().is_empty()) {
            sections.push(CandidateTooltipInfo {
                title: Some("注释".to_string()),
                inline: true,
                lines: vec![comment],
            });
        }

        sections
    }

    fn capture_override_target(&self, abs_index: usize) -> Option<CandidateOverrideTarget> {
        let st = self.lock_state();
        let cand = st.all_candidates.get(abs_index)?;
        let snap = st.last_snapshot.as_ref()?;
        Some(CandidateOverrideTarget::from_snapshot(
            snap,
            cand,
            st.all_candidates.len(),
        ))
    }

    pub fn candidate_menu(&self, abs_index: usize) -> Vec<CandidateMenuItemInfo> {
        let Some(target) = self.capture_override_target(abs_index) else {
            return Vec::new();
        };
        if target.in_amend {
            return vec![CandidateMenuItemInfo {
                label: "复制".to_string(),
                action: "copy".to_string(),
                enabled: true,
            }];
        }

        let host = self.current_host();
        let scheme = active_scheme_with_host(&host);
        let plan = plan_override_menu(&host.engine(), scheme, &target, DEFAULT_MOBILE_PAGE_SIZE);
        let mut items = Vec::with_capacity(6);
        if plan.can_pin {
            if let Some(slot) = plan.existing_pin_slot {
                items.push(CandidateMenuItemInfo {
                    label: "取消固顶".to_string(),
                    action: "unpin_candidate".to_string(),
                    enabled: true,
                });
                if slot != 1 {
                    items.push(CandidateMenuItemInfo {
                        label: "固顶首选".to_string(),
                        action: "pin_candidate".to_string(),
                        enabled: true,
                    });
                }
            } else {
                items.push(CandidateMenuItemInfo {
                    label: "固顶此词".to_string(),
                    action: "pin_candidate".to_string(),
                    enabled: true,
                });
            }
        }
        if plan.can_hide_global {
            items.push(CandidateMenuItemInfo {
                label: "屏蔽此词".to_string(),
                action: "hide_candidate".to_string(),
                enabled: plan.hide_enabled,
            });
            if plan.can_hide_at_code {
                items.push(CandidateMenuItemInfo {
                    label: "此码隐藏".to_string(),
                    action: "hide_candidate_here".to_string(),
                    enabled: plan.hide_enabled,
                });
            }
        } else if plan.can_hide_at_code {
            items.push(CandidateMenuItemInfo {
                label: "隐藏此词".to_string(),
                action: "hide_candidate".to_string(),
                enabled: plan.hide_enabled,
            });
        }
        items.push(CandidateMenuItemInfo {
            label: "忘记习惯".to_string(),
            action: "delete".to_string(),
            enabled: plan.can_forget_habit,
        });
        items.push(CandidateMenuItemInfo {
            label: "复制".to_string(),
            action: "copy".to_string(),
            enabled: true,
        });
        items
    }

    pub fn candidate_menu_run(&self, abs_index: usize, action: &str) -> bool {
        if action == "copy" {
            return false;
        }
        let Some(target) = self.capture_override_target(abs_index) else {
            return false;
        };
        let host = self.current_host();
        let scheme = active_scheme_with_host(&host);
        let op = match action {
            "pin_candidate" | "move_top" => OverrideMenuOp::PinAt(1),
            s if s.starts_with("pin_at:") => match s["pin_at:".len()..].parse::<u8>() {
                Ok(slot) if (1..=PIN_AT_MAX).contains(&slot) => OverrideMenuOp::PinAt(slot),
                _ => {
                    self.emit_events(vec![OutboundEvent::Toast("固顶位次无效".to_string())]);
                    return false;
                }
            },
            "unpin_candidate" => OverrideMenuOp::Unpin,
            "hide_candidate" => {
                if target.is_mohu_multichar(scheme) {
                    OverrideMenuOp::HideGlobal
                } else {
                    OverrideMenuOp::HideAtCode
                }
            }
            "hide_candidate_here" => OverrideMenuOp::HideAtCode,
            "delete" | "reset" | "forget" => {
                if target.in_amend {
                    return false;
                }
                OverrideMenuOp::ForgetHabit
            }
            _ => return false,
        };

        let mut events = Vec::new();
        let (ok, should_refresh) = match host.execute_override_op(scheme, &target, op) {
            Ok(outcome) => {
                events.push(OutboundEvent::Toast(outcome.message));
                let ok = outcome.changed || matches!(op, OverrideMenuOp::ForgetHabit);
                (ok, outcome.changed)
            }
            Err(e) => {
                events.push(OutboundEvent::Toast(e));
                (false, false)
            }
        };
        if should_refresh {
            let mut st = self.lock_state();
            if let Some(ev) = self.refresh_active_snapshot_locked(&host, &mut st) {
                events.push(ev);
            }
        }
        self.emit_events(events);
        ok
    }

    fn resolve_override_scheme(
        &self,
        host: &AsyncEngineHost,
        schema_id: &str,
    ) -> Result<InputScheme, ConfigError> {
        let trimmed = schema_id.trim();
        if trimmed.is_empty() {
            return Ok(active_scheme_with_host(host));
        }
        InputScheme::parse(trimmed)
            .ok_or_else(|| ConfigError::rejected(format!("不支持的输入方案：{trimmed}")))
    }

    fn emit_refresh_after_override(&self, host: &AsyncEngineHost) {
        let ev = {
            let mut st = self.lock_state();
            self.refresh_active_snapshot_locked(host, &mut st)
        };
        if let Some(ev) = ev {
            self.emit_events(vec![ev]);
        }
    }

    pub fn pin_candidate(
        &self,
        schema_id: &str,
        code: &str,
        surface: &str,
        pin_slot: u8,
    ) -> Result<CandidateOverrideInfo, ConfigError> {
        let host = self.current_host();
        let scheme = self.resolve_override_scheme(&host, schema_id)?;
        let entry = host
            .pin_candidate_at(scheme, code, surface, pin_slot)
            .map_err(ConfigError::rejected)?;
        self.emit_refresh_after_override(&host);
        Ok(map_override_entry(entry))
    }

    pub fn unpin_candidate(
        &self,
        schema_id: &str,
        code: &str,
        surface: &str,
    ) -> Result<bool, ConfigError> {
        let host = self.current_host();
        let scheme = self.resolve_override_scheme(&host, schema_id)?;
        let removed = host
            .unpin_candidate(scheme, code, surface)
            .map_err(ConfigError::rejected)?;
        if removed {
            self.emit_refresh_after_override(&host);
        }
        Ok(removed)
    }

    pub fn hide_candidate(
        &self,
        schema_id: &str,
        code: Option<&str>,
        surface: &str,
    ) -> Result<CandidateOverrideInfo, ConfigError> {
        let host = self.current_host();
        let scheme = self.resolve_override_scheme(&host, schema_id)?;
        let entry = host
            .hide_candidate(scheme, code, surface)
            .map_err(ConfigError::rejected)?;
        self.emit_refresh_after_override(&host);
        Ok(map_override_entry(entry))
    }

    pub fn unhide_candidate(
        &self,
        schema_id: &str,
        code: Option<&str>,
        surface: &str,
    ) -> Result<bool, ConfigError> {
        let host = self.current_host();
        let scheme = self.resolve_override_scheme(&host, schema_id)?;
        let removed = host
            .unhide_candidate(scheme, code, surface)
            .map_err(ConfigError::rejected)?;
        if removed {
            self.emit_refresh_after_override(&host);
        }
        Ok(removed)
    }

    pub fn list_candidate_overrides(&self, schema_id: Option<&str>) -> Vec<CandidateOverrideInfo> {
        let host = self.current_host();
        let scheme_filter = match schema_id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) => match InputScheme::parse(s) {
                Some(sc) => Some(sc),
                None => return Vec::new(),
            },
            None => None,
        };
        host.list_candidate_overrides(scheme_filter)
            .into_iter()
            .map(map_override_entry)
            .collect()
    }

    pub fn forget_user_habit(&self, query: &str) -> Result<u64, ConfigError> {
        let q = query.trim();
        if q.is_empty() {
            return Err(ConfigError::rejected("查询词不能为空"));
        }
        let host = self.current_host();
        let deleted = host
            .engine()
            .forget_user_habit(q)
            .map_err(ConfigError::rejected)?;
        self.emit_refresh_after_override(&host);
        Ok(deleted as u64)
    }

    pub fn run_command(&self, cmd: EngineCommand) {
        let host = self.current_host();
        let mut events = Vec::new();
        match cmd {
            EngineCommand::English => {
                let mut st = self.lock_state();
                if st.chinese_mode {
                    let _ = host.reset_session(st.session_id, false);
                    st.clear_composition_cache();
                    st.chinese_mode = false;
                    let hide_seq = st.next_event_seq();
                    events.push(OutboundEvent::HideCandidates(hide_seq));
                    events.push(OutboundEvent::Status(
                        self.build_status_with_host(&host, &mut st),
                    ));
                }
            }
            EngineCommand::SelectSchema { index } => {
                let has_mohu = host.engine().has_scheme(InputScheme::MohuZrm);
                match schema_id_at(has_mohu, index as usize) {
                    Some(SCHEMA_TIGER) | Some(SCHEMA_MOHU_ZRM) => {
                        let target_scheme = if schema_id_at(has_mohu, index as usize) == Some(SCHEMA_MOHU_ZRM) {
                            InputScheme::MohuZrm
                        } else {
                            InputScheme::Tiger
                        };
                        let mut cfg = host.default_config();
                        let scheme_changed = cfg.input_scheme != target_scheme;
                        if scheme_changed {
                            cfg.input_scheme = target_scheme;
                            if let Err(e) = host.update_default_config(cfg) {
                                warn!("SelectSchema update_default_config failed: {e}");
                            }
                        }
                        let mut st = self.lock_state();
                        if !st.chinese_mode || scheme_changed {
                            let _ = host.reset_session(st.session_id, false);
                            st.clear_composition_cache();
                            st.chinese_mode = true;
                            let _ = self.apply_session_config_locked(&host, &mut st);
                            let hide_seq = st.next_event_seq();
                            events.push(OutboundEvent::HideCandidates(hide_seq));
                        }
                        events.push(OutboundEvent::Status(
                            self.build_status_with_host(&host, &mut st),
                        ));
                    }
                    Some(SCHEMA_ENGLISH) => {
                        let mut st = self.lock_state();
                        if st.chinese_mode {
                            let _ = host.reset_session(st.session_id, false);
                            st.clear_composition_cache();
                            st.chinese_mode = false;
                            let hide_seq = st.next_event_seq();
                            events.push(OutboundEvent::HideCandidates(hide_seq));
                        }
                        events.push(OutboundEvent::Status(
                            self.build_status_with_host(&host, &mut st),
                        ));
                    }
                    _ => {
                        let mut st = self.lock_state();
                        events.push(OutboundEvent::Status(
                            self.build_status_with_host(&host, &mut st),
                        ));
                    }
                }
            }
            EngineCommand::TogglePunct => {
                let mut cfg = host.default_config();
                cfg.smart_punctuation = !cfg.smart_punctuation;
                let now_zh = cfg.smart_punctuation;
                if let Err(e) = host.update_default_config(cfg) {
                    warn!("TogglePunct failed: {e}");
                }
                let mut st = self.lock_state();
                let _ = self.apply_session_config_locked(&host, &mut st);
                events.push(OutboundEvent::Status(
                    self.build_status_with_host(&host, &mut st),
                ));
                events.push(OutboundEvent::Toast(if now_zh {
                    "中文标点".to_string()
                } else {
                    "英文标点".to_string()
                }));
            }
            EngineCommand::ToggleWidth => {
                let mut st = self.lock_state();
                st.full_width = !st.full_width;
                st.prefs.full_width = st.full_width;
                save_mobile_prefs(st.user_root.as_deref(), &st.prefs);
                events.push(OutboundEvent::Status(
                    self.build_status_with_host(&host, &mut st),
                ));
                events.push(OutboundEvent::Toast(if st.full_width {
                    "全角字符".to_string()
                } else {
                    "半角字符".to_string()
                }));
            }
            EngineCommand::ToggleS2t => {
                let mut cfg = host.default_config();
                cfg.traditional_output = !cfg.traditional_output;
                let trad = cfg.traditional_output;
                if let Err(e) = host.update_default_config(cfg) {
                    warn!("ToggleS2t failed: {e}");
                }
                let mut st = self.lock_state();
                if let Some(ev) = self.apply_session_config_locked(&host, &mut st) {
                    events.push(ev);
                }
                events.push(OutboundEvent::Status(
                    self.build_status_with_host(&host, &mut st),
                ));
                events.push(OutboundEvent::Toast(if trad {
                    "繁体输出".to_string()
                } else {
                    "简体输出".to_string()
                }));
            }
            EngineCommand::ReloadConfig => {
                // Lightweight config-only reload: re-reads `config.json` and `mobile_engine_prefs.json`
                // and updates active sessions + enabled packs without reloading core.tigerdict/5-gram/neural.
                let user_root = self.lock_state().user_root.clone();
                if let Some(dir) = user_root.as_deref() {
                    if dir.join("config.json").is_file() {
                        let disk_cfg = load_persisted_config(dir);
                        if let Err(e) = host.update_default_config(disk_cfg) {
                            warn!("ReloadConfig update_default_config failed: {e}");
                        }
                    } else {
                        let cur = host.default_config();
                        host.engine().set_enabled_packs(&cur.enabled_packs);
                    }
                    let disk_prefs = load_mobile_prefs(dir);
                    let mut st = self.lock_state();
                    st.prefs = disk_prefs.clone();
                    st.full_width = disk_prefs.full_width;
                    st.touch_quick_trigger = disk_prefs.touch_quick_trigger;
                    if let Some(ev) = self.apply_session_config_locked(&host, &mut st) {
                        events.push(ev);
                    }
                    events.push(OutboundEvent::Status(
                        self.build_status_with_host(&host, &mut st),
                    ));
                } else {
                    let mut st = self.lock_state();
                    if let Some(ev) = self.apply_session_config_locked(&host, &mut st) {
                        events.push(ev);
                    }
                    events.push(OutboundEvent::Status(
                        self.build_status_with_host(&host, &mut st),
                    ));
                }
            }
            EngineCommand::SetShuangpinLayout { .. } => {}
        }
        self.emit_events(events);
    }

    pub fn schemas(&self) -> Vec<SchemaInfo> {
        let host = self.current_host();
        let has_mohu = host.engine().has_scheme(InputScheme::MohuZrm);
        let active_scheme = active_scheme_with_host(&host);
        let chinese_mode = self.lock_state().chinese_mode;
        let mut out = vec![SchemaInfo {
            id: SCHEMA_TIGER.to_string(),
            name: "虎码整句混输".to_string(),
            icon_label: "虎".to_string(),
            active: chinese_mode && active_scheme == InputScheme::Tiger,
        }];
        if has_mohu {
            out.push(SchemaInfo {
                id: SCHEMA_MOHU_ZRM.to_string(),
                name: "魔虎·自然码".to_string(),
                icon_label: "魔".to_string(),
                active: chinese_mode && active_scheme == InputScheme::MohuZrm,
            });
        }
        out.push(SchemaInfo {
            id: SCHEMA_ENGLISH.to_string(),
            name: "英文".to_string(),
            icon_label: "英".to_string(),
            active: !chinese_mode,
        });
        out
    }

    pub fn installed_schemas(&self) -> Vec<InstalledSchemaInfo> {
        let has_mohu = self.current_host().engine().has_scheme(InputScheme::MohuZrm);
        let mut out = vec![InstalledSchemaInfo {
            id: SCHEMA_TIGER.to_string(),
            name: "虎码整句混输".to_string(),
            enabled: true,
            locked: true,
            user: false,
            builtin: true,
        }];
        if has_mohu {
            out.push(InstalledSchemaInfo {
                id: SCHEMA_MOHU_ZRM.to_string(),
                name: "魔虎·自然码".to_string(),
                enabled: true,
                locked: true,
                user: false,
                builtin: true,
            });
        }
        out.push(InstalledSchemaInfo {
            id: SCHEMA_ENGLISH.to_string(),
            name: "英文".to_string(),
            enabled: true,
            locked: true,
            user: false,
            builtin: true,
        });
        out
    }

    pub fn separator_key(&self) -> Option<String> {
        // Tiger Mixed IME does not hijack Shift into an apostrophe syllable separator:
        // keep soft-keyboard Shift dedicated to uppercase `CapSpan` (`MyRpc`, `wfjgGitHub`).
        None
    }

    // ── Domain dictionary packs & schema settings ────────────────────────

    pub fn schema_dicts(&self, schema_id: &str) -> Vec<SchemaDictItem> {
        if !is_chinese_schema_id(schema_id) {
            return Vec::new();
        }
        self.current_host()
            .engine()
            .list_packs()
            .into_iter()
            .map(|p| {
                let desc = if p.description.is_empty() {
                    format!("{} 英文词 / {} 中文词组", p.en_word_count, p.zh_phrase_count)
                } else {
                    format!(
                        "{}（{} 英 / {} 词）",
                        p.description, p.en_word_count, p.zh_phrase_count
                    )
                };
                SchemaDictItem {
                    id: p.id,
                    label: p.name,
                    description: desc,
                    enabled: p.enabled,
                }
            })
            .collect()
    }

    pub fn set_schema_dict_enabled(
        &self,
        schema_id: &str,
        dict_id: &str,
        on: bool,
    ) -> Result<(), ConfigError> {
        if !is_chinese_schema_id(schema_id) {
            return Err(ConfigError::rejected(format!("方案 {schema_id} 无可扩展词库包")));
        }
        let host = self.current_host();
        let known = host
            .engine()
            .list_packs()
            .into_iter()
            .any(|p| p.id == dict_id);
        if !known {
            return Err(ConfigError::rejected(format!("未知词库包：{dict_id}")));
        }
        let mut cfg = host.default_config();
        if on {
            if !cfg.enabled_packs.iter().any(|p| p == dict_id) {
                cfg.enabled_packs.push(dict_id.to_string());
            }
        } else {
            cfg.enabled_packs.retain(|p| p != dict_id);
        }
        host.update_default_config(cfg)
            .map_err(ConfigError::rejected)?;
        let ev = {
            let mut st = self.lock_state();
            self.apply_session_config_locked(&host, &mut st)
        };
        if let Some(ev) = ev {
            self.emit_events(vec![ev]);
        }
        Ok(())
    }

    pub fn schema_settings(&self, schema_id: &str) -> Result<SchemaSettingsInfo, ConfigError> {
        let host = self.current_host();
        let cfg = host.default_config();
        let def = DecodeConfig::default();
        let behavior_items = || {
            BOOL_SETTINGS
                .iter()
                .filter(|s| s.in_schema_settings)
                .map(|s| {
                    let cur = (s.get)(&cfg);
                    let default_val = (s.get)(&def);
                    SchemaSettingItem {
                        key: s.key.to_string(),
                        group: SchemaSettingGroup::Behavior,
                        kind: SchemaSettingKind::Bool,
                        value: cur.to_string(),
                        default_value: default_val.to_string(),
                        overridden: cur != default_val,
                        options: Vec::new(),
                    }
                })
                .collect()
        };
        match schema_id {
            SCHEMA_TIGER => Ok(SchemaSettingsInfo {
                id: SCHEMA_TIGER.to_string(),
                name: "虎码整句混输".to_string(),
                engine_type: SCHEMA_TIGER.to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
                author: "tiger-mixed-ime".to_string(),
                description: "纯 Rust 虎码 2/3/4 码整句 + 无模式中英混输 + 5-gram / TGRNN 神经重排"
                    .to_string(),
                items: behavior_items(),
            }),
            SCHEMA_MOHU_ZRM => {
                if !host.engine().has_scheme(InputScheme::MohuZrm) {
                    return Err(ConfigError::rejected("魔虎·自然码词库未加载"));
                }
                Ok(SchemaSettingsInfo {
                    id: SCHEMA_MOHU_ZRM.to_string(),
                    name: "魔虎·自然码".to_string(),
                    engine_type: SCHEMA_TIGER.to_string(),
                    version: env!("CARGO_PKG_VERSION").to_string(),
                    author: "tiger-mixed-ime".to_string(),
                    description:
                        "自然码双拼 + 虎码一二码形辅整句混输 + 5-gram / TGRNN 神经重排"
                            .to_string(),
                    items: behavior_items(),
                })
            }
            SCHEMA_ENGLISH => Ok(SchemaSettingsInfo {
                id: SCHEMA_ENGLISH.to_string(),
                name: "英文".to_string(),
                engine_type: "english".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
                author: "tiger-mixed-ime".to_string(),
                description: "英文直输模式".to_string(),
                items: Vec::new(),
            }),
            _ => Err(ConfigError::rejected(format!("未知方案：{schema_id}"))),
        }
    }

    pub fn set_schema_setting(
        &self,
        schema_id: &str,
        key: &str,
        value: Option<&str>,
    ) -> Result<(), ConfigError> {
        if !is_chinese_schema_id(schema_id) {
            return Err(ConfigError::rejected(format!("方案 {schema_id} 无可修改设置")));
        }
        let Some(desc) = BOOL_SETTINGS
            .iter()
            .find(|s| s.in_schema_settings && s.key == key)
        else {
            return Err(ConfigError::rejected(format!("不支持的方案设置键：{key}")));
        };
        let host = self.current_host();
        let def = DecodeConfig::default();
        let mut cfg = host.default_config();
        let next_val = match value {
            Some(v) => match v.trim() {
                "true" | "1" => true,
                "false" | "0" => false,
                _ => return Err(ConfigError::rejected(format!("无效布尔值：{v}"))),
            },
            None => (desc.get)(&def),
        };
        (desc.set)(&mut cfg, next_val);
        host.update_default_config(cfg)
            .map_err(ConfigError::rejected)?;
        let (ev, status) = {
            let mut st = self.lock_state();
            let ev = self.apply_session_config_locked(&host, &mut st);
            (ev, self.build_status_with_host(&host, &mut st))
        };
        let mut out = Vec::new();
        if let Some(ev) = ev {
            out.push(ev);
        }
        out.push(OutboundEvent::Status(status));
        self.emit_events(out);
        Ok(())
    }

    pub fn reset_schema_settings(&self, schema_id: &str) -> Result<(), ConfigError> {
        if !is_chinese_schema_id(schema_id) {
            return Ok(());
        }
        let host = self.current_host();
        let cur = host.default_config();
        let def = DecodeConfig {
            enabled_packs: cur.enabled_packs,
            input_scheme: cur.input_scheme,
            ..DecodeConfig::default()
        };
        host.update_default_config(def)
            .map_err(ConfigError::rejected)?;
        let status = {
            let mut st = self.lock_state();
            let _ = self.apply_session_config_locked(&host, &mut st);
            self.build_status_with_host(&host, &mut st)
        };
        self.emit_events(vec![OutboundEvent::Status(status)]);
        Ok(())
    }

    pub fn scheme_form(&self, schema_id: &str) -> Result<SchemeFormInfo, ConfigError> {
        if !is_chinese_schema_id(schema_id) && schema_id != SCHEMA_ENGLISH {
            return Err(ConfigError::rejected(format!("未知方案：{schema_id}")));
        }
        Ok(SchemeFormInfo {
            effective: self.config_snapshot(),
            default_values: self.config_defaults(),
            builtin: String::new(),
            members: Vec::new(),
        })
    }

    pub fn apply_scheme_form(
        &self,
        schema_id: &str,
        sets: Vec<SchemeFormSet>,
        resets: Vec<String>,
    ) -> Result<(), ConfigError> {
        if !is_chinese_schema_id(schema_id) && schema_id != SCHEMA_ENGLISH {
            return Err(ConfigError::rejected(format!("未知方案：{schema_id}")));
        }
        let def = DecodeConfig::default();
        for key in resets {
            if let Some(desc) = find_bool_setting(&key, true) {
                self.config_set(&key, ConfigValue::Bool { v: (desc.get)(&def) })?;
            } else if key == "tiger.beam_width" {
                self.config_set(&key, ConfigValue::Int { v: def.beam_width as i64 })?;
            } else if key == "tiger.page_size" {
                self.config_set(&key, ConfigValue::Int { v: def.page_size as i64 })?;
            }
        }
        for s in sets {
            self.config_set(&s.key, s.value)?;
        }
        Ok(())
    }

    // ── Config registry & TOML snapshot ──────────────────────────────────

    pub fn config_registry(&self) -> Vec<ConfigField> {
        let scheme_options: Vec<String> = self
            .current_host()
            .engine()
            .available_schemes()
            .into_iter()
            .map(|s| s.as_str().to_string())
            .collect();
        let mut fields = vec![
            ConfigField {
                key: "tiger.input_scheme".into(),
                ty: "enum".into(),
                options: scheme_options,
            },
            ConfigField {
                key: "input.s2t".into(),
                ty: "bool".into(),
                options: Vec::new(),
            },
            ConfigField {
                key: "input.chinese_punctuation".into(),
                ty: "bool".into(),
                options: Vec::new(),
            },
        ];
        for s in BOOL_SETTINGS {
            fields.push(ConfigField {
                key: s.key.into(),
                ty: "bool".into(),
                options: Vec::new(),
            });
        }
        fields.extend([
            ConfigField {
                key: "tiger.beam_width".into(),
                ty: "int".into(),
                options: Vec::new(),
            },
            ConfigField {
                key: "tiger.page_size".into(),
                ty: "int".into(),
                options: Vec::new(),
            },
            ConfigField {
                key: "debug.log_level".into(),
                ty: "enum".into(),
                options: vec![
                    "error".into(),
                    "warn".into(),
                    "info".into(),
                    "debug".into(),
                    "trace".into(),
                ],
            },
        ]);
        fields
    }

    pub fn config_snapshot(&self) -> String {
        let cfg = self.current_host().default_config();
        let log_level = self.lock_state().prefs.log_level.clone();
        render_config_toml(&cfg, &log_level)
    }

    pub fn config_defaults(&self) -> String {
        render_config_toml(&DecodeConfig::default(), "warn")
    }

    pub fn config_get(&self, key: &str) -> Option<String> {
        let host = self.current_host();
        let cfg = host.default_config();
        if let Some(desc) = find_bool_setting(key, true) {
            return Some((desc.get)(&cfg).to_string());
        }
        match key {
            "debug.log_level" => Some(self.lock_state().prefs.log_level.clone()),
            "tiger.input_scheme" => Some(active_scheme_with_host(&host).as_str().to_string()),
            "tiger.beam_width" => Some(cfg.beam_width.to_string()),
            "tiger.page_size" => Some(cfg.page_size.to_string()),
            _ => None,
        }
    }

    pub fn config_set(&self, key: &str, value: ConfigValue) -> Result<(), ConfigError> {
        let host = self.current_host();
        let mut cfg = host.default_config();
        let mut updated_decode = true;
        if let (Some(desc), ConfigValue::Bool { v }) = (find_bool_setting(key, true), &value) {
            (desc.set)(&mut cfg, *v);
        } else {
            match (key, value) {
                ("tiger.input_scheme", ConfigValue::Str { v }) => {
                    let Some(scheme) = InputScheme::parse(&v) else {
                        return Err(ConfigError::rejected(format!("不支持的输入方案：{v}")));
                    };
                    if !host.engine().has_scheme(scheme) {
                        return Err(ConfigError::rejected(format!(
                            "输入方案不可用：{}",
                            scheme.as_str()
                        )));
                    }
                    cfg.input_scheme = scheme;
                }
                ("tiger.beam_width", ConfigValue::Int { v }) => {
                    cfg.beam_width = v.clamp(16, 128) as usize;
                }
                ("tiger.page_size", ConfigValue::Int { v }) => {
                    cfg.page_size = v.clamp(4, 64) as usize;
                }
                ("debug.log_level", ConfigValue::Str { v }) => {
                    updated_decode = false;
                    let mut st = self.lock_state();
                    st.prefs.log_level = v;
                    save_mobile_prefs(st.user_root.as_deref(), &st.prefs);
                }
                (k, _) => {
                    return Err(ConfigError::rejected(format!("不支持的配置键或类型：{k}")));
                }
            }
        }
        if updated_decode {
            host.update_default_config(cfg)
                .map_err(ConfigError::rejected)?;
            let status = {
                let mut st = self.lock_state();
                let _ = self.apply_session_config_locked(&host, &mut st);
                self.build_status_with_host(&host, &mut st)
            };
            self.emit_events(vec![OutboundEvent::Status(status)]);
        }
        Ok(())
    }

    // ── Stats, user words, custom phrases, dict export/import ────────────

    pub fn stats_summary(&self) -> Option<StatsSummaryInfo> {
        Some(self.lock_state().stats.summary())
    }

    pub fn stats_daily(&self, from: &str, to: &str) -> Vec<DailyTotalInfo> {
        self.lock_state().stats.daily_range(from, to)
    }

    pub fn stats_clear(&self) -> Result<(), ConfigError> {
        let mut st = self.lock_state();
        st.stats.days.clear();
        let dir = st.user_root.clone();
        st.stats.save(dir.as_deref());
        Ok(())
    }

    pub fn user_words(
        &self,
        schema_id: &str,
        query: &str,
        offset: u32,
        limit: u32,
    ) -> UserWordPageInfo {
        let summary = self.current_host().engine().user_store_summary();
        let filter_scheme = scheme_for_schema_id(schema_id);
        let q = query.trim();
        let mut all: Vec<UserWordInfo> = Vec::new();
        for p in summary.custom_phrases {
            let Some(display_code) = strip_scheme_code(&p.code, filter_scheme, true) else {
                continue;
            };
            if q.is_empty() || display_code.contains(q) || p.content.contains(q) {
                all.push(UserWordInfo {
                    code: display_code.to_string(),
                    text: p.content,
                    weight: p.sort_order,
                });
            }
        }
        for h in summary.top_habits {
            let Some(display_code) = strip_scheme_code(&h.raw_code, filter_scheme, false) else {
                continue;
            };
            if q.is_empty() || display_code.contains(q) || h.surface.contains(q) {
                all.push(UserWordInfo {
                    code: display_code.to_string(),
                    text: h.surface,
                    weight: (h.pos_hits + h.locked_hits) as i32,
                });
            }
        }
        let total = all.len() as u64;
        let start = (offset as usize).min(all.len());
        let end = start.saturating_add(limit as usize).min(all.len());
        UserWordPageInfo {
            items: all[start..end].to_vec(),
            total,
        }
    }

    pub fn user_word_add(
        &self,
        schema_id: &str,
        code: &str,
        text: &str,
    ) -> Result<(), ConfigError> {
        let (code, text) = (code.trim(), text.trim());
        if code.is_empty() || text.is_empty() {
            return Err(ConfigError::rejected("编码与词条均不能为空"));
        }
        let is_global = code.starts_with('/')
            || code.starts_with(';')
            || code.starts_with(MOHU_ZRM_CODE_PREFIX);
        let input_scheme = if is_global {
            None
        } else {
            scheme_for_schema_id(schema_id)
        };
        self.current_host()
            .engine()
            .upsert_custom_phrase(UpsertPhraseRequest {
                id: None,
                code: code.to_string(),
                content: text.to_string(),
                comment: String::new(),
                sort_order: 1,
                enabled: true,
                input_scheme,
            })
            .map(|_| ())
            .map_err(ConfigError::rejected)
    }

    pub fn user_word_remove(
        &self,
        schema_id: &str,
        code: &str,
        text: &str,
    ) -> Result<(), ConfigError> {
        let host = self.current_host();
        let summary = host.engine().user_store_summary();
        let target_scheme = scheme_for_schema_id(schema_id);
        let mut removed = false;
        for p in summary.custom_phrases {
            let code_matches = strip_scheme_code(&p.code, target_scheme, true) == Some(code)
                || (target_scheme == Some(InputScheme::MohuZrm)
                    && code.starts_with(MOHU_ZRM_CODE_PREFIX)
                    && p.code == code);
            if code_matches && p.content == text {
                host.engine()
                    .delete_custom_phrase(p.id)
                    .map_err(ConfigError::rejected)?;
                removed = true;
            }
        }
        if !removed {
            let _ = host
                .engine()
                .forget_user_habit_for_scheme(text, target_scheme)
                .map_err(ConfigError::rejected)?;
        }
        Ok(())
    }

    pub fn user_words_clear(&self, schema_id: &str) -> Result<u64, ConfigError> {
        let Some(scheme) = scheme_for_schema_id(schema_id) else {
            return Ok(0);
        };
        let host = self.current_host();
        let removed = host
            .engine()
            .clear_user_habits_for_scheme(scheme, true)
            .map_err(ConfigError::rejected)?;
        Ok(removed as u64)
    }

    pub fn phrases(&self) -> Vec<PhraseInfo> {
        self.current_host()
            .engine()
            .user_store_summary()
            .custom_phrases
            .into_iter()
            .map(|p| PhraseInfo {
                code: p.code,
                preview: p.content.clone(),
                text: p.content,
                enabled: p.enabled,
                is_system: false,
            })
            .collect()
    }

    pub fn phrase_set_enabled(
        &self,
        code: &str,
        text: &str,
        enabled: bool,
    ) -> Result<(), ConfigError> {
        let host = self.current_host();
        let summary = host.engine().user_store_summary();
        let Some(p) = summary
            .custom_phrases
            .into_iter()
            .find(|p| p.code == code && p.content == text)
        else {
            return Err(ConfigError::rejected("未找到该短语"));
        };
        host.engine()
            .upsert_custom_phrase(UpsertPhraseRequest {
                id: Some(p.id),
                code: p.code,
                content: p.content,
                comment: p.comment,
                sort_order: p.sort_order,
                enabled,
                input_scheme: None,
            })
            .map(|_| ())
            .map_err(ConfigError::rejected)
    }

    pub fn phrase_add(&self, code: &str, text: &str) -> Result<(), ConfigError> {
        let active = active_scheme_with_host(&self.current_host());
        self.user_word_add(active.as_str(), code, text)
    }

    pub fn phrase_remove(&self, code: &str, text: &str) -> Result<(), ConfigError> {
        let host = self.current_host();
        let summary = host.engine().user_store_summary();
        for p in summary.custom_phrases {
            if p.code == code && p.content == text {
                host.engine()
                    .delete_custom_phrase(p.id)
                    .map_err(ConfigError::rejected)?;
            }
        }
        Ok(())
    }

    pub fn dict_export(&self, _schema_id: &str) -> Result<String, ConfigError> {
        let snap = self.current_host().engine().export_sync_snapshot();
        serde_json::to_string_pretty(&snap).map_err(|e| ConfigError::rejected(e.to_string()))
    }

    pub fn dict_import(
        &self,
        schema_id: &str,
        content: &str,
        replace: bool,
    ) -> Result<DictImportInfo, ConfigError> {
        let host = self.current_host();
        if replace {
            let _ = host.engine().clear_user_habits(false, false);
        }
        let trimmed = content.trim();
        if trimmed.starts_with('{') {
            let snap: UserSyncSnapshot = serde_json::from_str(trimmed)
                .map_err(|e| ConfigError::rejected(format!("JSON 解析失败：{e}")))?;
            let report = host
                .engine()
                .import_sync_snapshot(&snap)
                .map_err(ConfigError::rejected)?;
            return Ok(DictImportInfo {
                sections: vec![DictImportSectionInfo {
                    key: "userWords".to_string(),
                    added: (report.habits_merged + report.personal_entities_merged) as u64,
                    updated: report.bigrams_merged as u64,
                    unchanged: 0,
                    imported: report.total_habits as u64,
                    skipped: 0,
                    rejected: 0,
                }],
            });
        }
        // Fallback: TSV / Rime-style `text\tcode` or `code\ttext` custom phrase lines.
        let mut added = 0u64;
        let mut skipped = 0u64;
        for line in trimmed.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split('\t');
            let (Some(a), Some(b)) = (parts.next(), parts.next()) else {
                skipped += 1;
                continue;
            };
            let (code, text) = if a.is_ascii() && !b.is_ascii() {
                (a.trim(), b.trim())
            } else {
                (b.trim(), a.trim())
            };
            if !code.is_empty() && !text.is_empty() {
                if self.user_word_add(schema_id, code, text).is_ok() {
                    added += 1;
                } else {
                    skipped += 1;
                }
            } else {
                skipped += 1;
            }
        }
        Ok(DictImportInfo {
            sections: vec![DictImportSectionInfo {
                key: "userWords".to_string(),
                added,
                updated: 0,
                unchanged: 0,
                imported: added,
                skipped,
                rejected: 0,
            }],
        })
    }

    pub fn dict_stats(&self, schema_id: &str) -> Result<String, ConfigError> {
        let host = self.current_host();
        let engine = host.engine();
        let stats = engine.stats();
        let is_mohu = schema_id == SCHEMA_MOHU_ZRM;
        let scheme = if is_mohu {
            InputScheme::MohuZrm
        } else {
            InputScheme::Tiger
        };
        let (char_count, code_entries) = engine.scheme_dict_counts(scheme);
        let mut layers = vec![serde_json::json!({
            "name": if is_mohu {
                "魔虎·自然码核心词典 (mohu_zrm.dict.yaml)"
            } else {
                "虎码核心词典 (core.tigerdict)"
            },
            "entries": code_entries,
            "chars": char_count
        })];
        if let Some(fg) = &stats.fivegram_model {
            layers.push(serde_json::json!({
                "name": format!("5-gram 语言模型: {fg}"),
                "entries": stats.zh_bigram_count + stats.zh_trigram_count,
                "chars": char_count
            }));
        }
        if let Some(nn) = &stats.neural_model {
            layers.push(serde_json::json!({
                "name": format!("Stage-2 神经重排: {nn}"),
                "entries": 1,
                "chars": 0
            }));
        }
        let doc = serde_json::json!({
            "schemaId": if is_mohu { SCHEMA_MOHU_ZRM } else { SCHEMA_TIGER },
            "schemaName": if is_mohu { "魔虎·自然码" } else { "虎码整句混输" },
            "engineType": SCHEMA_TIGER,
            "totalEntries": code_entries + stats.en_word_count,
            "uniqueChars": char_count,
            "uniqueWords": stats.zh_phrase_count + stats.en_word_count,
            "layers": layers,
            "codeLen": [],
            "topDuplicates": [],
            "charsets": []
        });
        serde_json::to_string(&doc).map_err(|e| ConfigError::rejected(e.to_string()))
    }

    pub fn assoc_history_count(&self) -> u64 {
        let s = self.current_host().engine().user_store_summary();
        (s.habit_count + s.bigram_count + s.personal_entity_count) as u64
    }

    pub fn assoc_history_clear(&self) -> Result<u64, ConfigError> {
        let host = self.current_host();
        let count = self.assoc_history_count();
        host.engine()
            .clear_user_habits(false, false)
            .map_err(ConfigError::rejected)?;
        Ok(count)
    }

    // ── Compatibility stubs for non-Tiger upstream surfaces ──────────────

    pub fn leading_readings(&self) -> Vec<LeadingReadingInfo> {
        Vec::new()
    }

    pub fn shuangpin_layouts(&self) -> Vec<LayoutInfo> {
        Vec::new()
    }

    pub fn emoji_modules(&self) -> Vec<EmojiModuleInfo> {
        Vec::new()
    }

    pub fn tooltip_sections(&self) -> Vec<TooltipSectionStateInfo> {
        vec![TooltipSectionStateInfo {
            label: "tiger_code".to_string(),
            title: "虎码编码与拆字".to_string(),
            enabled: true,
        }]
    }

    pub fn quick_mix_members(&self) -> QuickMixMembersInfo {
        QuickMixMembersInfo {
            found: false,
            current: Vec::new(),
            defaults: Vec::new(),
        }
    }

    pub fn unsupported_scheme_pkg(&self) -> ConfigError {
        ConfigError::rejected("虎码整句引擎内置核心词典与扩展词库包，不支持外部 .wpkg 方案包")
    }
}

fn strip_scheme_code(
    raw: &str,
    scheme: Option<InputScheme>,
    allow_global: bool,
) -> Option<&str> {
    match scheme {
        Some(InputScheme::MohuZrm) => raw.strip_prefix(MOHU_ZRM_CODE_PREFIX).or_else(|| {
            (allow_global && (raw.starts_with('/') || raw.starts_with(';'))).then_some(raw)
        }),
        Some(InputScheme::Tiger) => (!raw.starts_with(MOHU_ZRM_CODE_PREFIX)).then_some(raw),
        None => Some(raw),
    }
}

fn map_override_entry(e: CoreOverrideEntry) -> CandidateOverrideInfo {
    CandidateOverrideInfo {
        scheme: e.scheme.as_str().to_string(),
        code: e.code,
        surface: e.surface,
        kind: match e.kind {
            CoreOverrideKind::Pin => CandidateOverrideKind::Pin,
            CoreOverrideKind::Hide => CandidateOverrideKind::Hide,
        },
        pin_slot: e.pin_slot,
        updated_at: e.updated_at,
    }
}

fn resolve_engine_data_dir(data_dir: &Path) -> PathBuf {
    let nested = data_dir.join("engine");
    if nested.join("core.tigerdict").is_file()
        || nested.join("tigress.dict.yaml").is_file()
        || nested.join("tiger.dict.yaml").is_file()
    {
        return nested;
    }
    data_dir.to_path_buf()
}

fn has_preedit(snap: &SessionSnapshot) -> bool {
    snap.mode != InputMode::Idle && !snap.raw_display.is_empty()
}

fn has_preedit_opt(snap: &Option<SessionSnapshot>) -> bool {
    snap.as_ref().is_some_and(has_preedit)
}

fn format_preedit(snap: &SessionSnapshot) -> String {
    if !snap.preedit_segments.is_empty() {
        let joined: String = snap
            .preedit_segments
            .iter()
            .map(|seg| seg.display.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        if !joined.is_empty() {
            return joined;
        }
    }
    snap.raw_display.clone()
}

fn active_scheme_with_host(host: &AsyncEngineHost) -> InputScheme {
    let scheme = host.default_config().input_scheme;
    if host.engine().has_scheme(scheme) {
        scheme
    } else {
        InputScheme::Tiger
    }
}

fn is_chinese_schema_id(schema_id: &str) -> bool {
    matches!(schema_id, SCHEMA_TIGER | SCHEMA_MOHU_ZRM)
}

fn scheme_for_schema_id(schema_id: &str) -> Option<InputScheme> {
    match schema_id {
        SCHEMA_TIGER => Some(InputScheme::Tiger),
        SCHEMA_MOHU_ZRM => Some(InputScheme::MohuZrm),
        _ => None,
    }
}

fn schema_id_at(has_mohu: bool, index: usize) -> Option<&'static str> {
    if has_mohu {
        match index {
            0 => Some(SCHEMA_TIGER),
            1 => Some(SCHEMA_MOHU_ZRM),
            2 => Some(SCHEMA_ENGLISH),
            _ => None,
        }
    } else {
        match index {
            0 => Some(SCHEMA_TIGER),
            1 => Some(SCHEMA_ENGLISH),
            _ => None,
        }
    }
}

fn mode_label_for(mode: InputMode, scheme: InputScheme) -> String {
    match mode {
        InputMode::Idle => String::new(),
        InputMode::DualTrack => if scheme == InputScheme::MohuZrm {
            "魔".to_string()
        } else {
            "虎".to_string()
        },
        InputMode::CapSpan => "英".to_string(),
        InputMode::VerbatimSpan => "原".to_string(),
        InputMode::ReverseLookup => "拼".to_string(),
        InputMode::QuickSymbol => "符".to_string(),
    }
}

fn is_in_amend_mode(snap: &SessionSnapshot) -> bool {
    snap.amend_ui
        .as_ref()
        .is_some_and(|u| u.phase != tiger_types::AmendPhase::Normal)
}

fn is_in_amend_mode_opt(snap: &Option<SessionSnapshot>) -> bool {
    snap.as_ref().is_some_and(is_in_amend_mode)
}

fn map_focus_kind(kind: tiger_types::PreeditFocusKind) -> PreeditFocusKind {
    match kind {
        tiger_types::PreeditFocusKind::None => PreeditFocusKind::None,
        tiger_types::PreeditFocusKind::SlotFocus => PreeditFocusKind::SlotFocus,
        tiger_types::PreeditFocusKind::EditingRaw => PreeditFocusKind::EditingRaw,
        tiger_types::PreeditFocusKind::Pinned => PreeditFocusKind::Pinned,
    }
}

fn map_amend_phase(phase: tiger_types::AmendPhase) -> AmendPhase {
    match phase {
        tiger_types::AmendPhase::Normal => AmendPhase::Normal,
        tiger_types::AmendPhase::SlotFocus => AmendPhase::SlotFocus,
    }
}

fn map_preedit_segments(snap: &SessionSnapshot) -> Vec<PreeditSegmentInfo> {
    snap.preedit_segments
        .iter()
        .map(|seg| PreeditSegmentInfo {
            display: seg.display.clone(),
            surface: seg.surface.clone(),
            suspect_level: seg.suspect_level,
            focus_kind: map_focus_kind(seg.focus_kind),
            span_index: seg.span_index.map(|i| i as u32),
        })
        .collect()
}

fn map_amend_ui(snap: &SessionSnapshot) -> AmendUiInfo {
    if let Some(ui) = &snap.amend_ui {
        AmendUiInfo {
            phase: map_amend_phase(ui.phase),
            aux_keys: ui.aux_keys.clone(),
            focus_span_index: ui.focus_span_index.map(|i| i as u32),
            pinned_count: ui.pinned_count as u32,
            warning: ui.warning.clone(),
            digit_pins_only: ui.digit_pins_only,
            can_amend: ui.can_amend,
            focus_surface: ui.focus_surface.clone(),
            focus_raw_code: ui.focus_raw_code.clone(),
            editing_raw: ui.editing_raw,
            resume_next_surface: ui.resume_next_surface.clone(),
        }
    } else {
        AmendUiInfo::default()
    }
}

fn map_candidate_diff_ranges(cand: &CandidateView) -> Vec<TextDiffRange> {
    if cand.diff_ranges.is_empty() {
        return Vec::new();
    }
    let char_len = cand.text.chars().count();
    cand.diff_ranges
        .iter()
        .filter_map(|r| {
            let start = r.char_start.min(char_len);
            let end = r.char_end.min(char_len);
            (start < end).then_some(TextDiffRange {
                char_start: start as u32,
                char_end: end as u32,
            })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn build_candidate_update(
    seq: u64,
    revision: u64,
    snap: &SessionSnapshot,
    scheme: InputScheme,
    selected: usize,
    total_candidates: usize,
    page_size: usize,
    refined_needs_ack: bool,
) -> CandidateUpdate {
    let preedit = format_preedit(snap);
    let preedit_caret = preedit.encode_utf16().count() as u32;
    let ps = page_size.max(1);
    let total_pages = total_candidates
        .div_ceil(ps)
        .max(snap.total_pages)
        .max(1);
    let page = (selected / ps) + 1;
    CandidateUpdate {
        seq,
        revision,
        refined_needs_ack,
        neural_pending: snap.neural_pending,
        preedit,
        preedit_caret,
        mode_label: mode_label_for(snap.mode, scheme),
        composing: has_preedit(snap),
        has_candidates: total_candidates > 0,
        selected: selected as u32,
        page: page as u32,
        total_pages: total_pages as u32,
        preedit_segments: map_preedit_segments(snap),
        amend_ui: map_amend_ui(snap),
        next_key_legal_mask: snap.next_key_legal_mask,
    }
}

fn format_candidate_comment(cand: &CandidateView) -> String {
    if let Some(c) = &cand.comment
        && !c.trim().is_empty()
    {
        return c.trim().to_string();
    }
    // Show reverse-lookup Tiger code annotations when present.
    let annos: Vec<&str> = cand
        .spans
        .iter()
        .filter_map(|sp| {
            if matches!(sp.kind, SpanKind::PinyinLookup | SpanKind::QuickSymbol) {
                sp.annotation.as_deref()
            } else {
                None
            }
        })
        .filter(|s| !s.is_empty())
        .collect();
    if !annos.is_empty() {
        return annos.join(" ");
    }
    String::new()
}

fn render_config_toml(cfg: &DecodeConfig, log_level: &str) -> String {
    format!(
        "[input]\ns2t = {}\nchinese_punctuation = {}\n\n[tiger]\ninput_scheme = {:?}\nsmart_punctuation = {}\npangu_spacing = {}\ntraditional_output = {}\nenable_user_learning = {}\nenable_fast_phrases = {}\nquick_symbol_auto_commit = {}\nenable_smart_amend = {}\nenable_suspect_underline = {}\nbeam_width = {}\npage_size = {}\n\n[debug]\nlog_level = {:?}\n",
        cfg.traditional_output,
        cfg.smart_punctuation,
        cfg.input_scheme.as_str(),
        cfg.smart_punctuation,
        cfg.pangu_spacing,
        cfg.traditional_output,
        cfg.enable_user_learning,
        cfg.enable_fast_phrases,
        cfg.quick_symbol_auto_commit,
        cfg.enable_smart_amend,
        cfg.enable_suspect_underline,
        cfg.beam_width,
        cfg.page_size,
        log_level,
    )
}

fn load_mobile_prefs(user_dir: &Path) -> MobilePrefs {
    fs::read_to_string(user_dir.join(MOBILE_PREFS_FILE))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_mobile_prefs(user_dir: Option<&Path>, prefs: &MobilePrefs) {
    let Some(user_dir) = user_dir else {
        return;
    };
    if user_dir.as_os_str().is_empty() || fs::create_dir_all(user_dir).is_err() {
        return;
    }
    let path = user_dir.join(MOBILE_PREFS_FILE);
    let tmp = user_dir.join(format!("{MOBILE_PREFS_FILE}.tmp"));
    if let Ok(json) = serde_json::to_string_pretty(prefs)
        && fs::write(&tmp, json).is_ok()
        && fs::rename(&tmp, &path).is_err()
    {
        let _ = fs::remove_file(&tmp);
    }
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    s.chars().skip(count - max_chars).collect()
}

fn matches_committed_history_suffix(
    text: &str,
    history: &str,
    full_width: bool,
    allow_longer_prefix: bool,
) -> bool {
    let text_chars = text.chars().count();
    let hist_chars = history.chars().count();
    if text_chars <= hist_chars {
        let hist_tail = tail_chars(history, text_chars);
        if hist_tail == text {
            return true;
        }
        if full_width && to_fullwidth_str(&hist_tail) == text {
            return true;
        }
        return false;
    }
    if allow_longer_prefix {
        if text.ends_with(history) {
            return true;
        }
        if full_width && text.ends_with(&to_fullwidth_str(history)) {
            return true;
        }
    }
    false
}

fn single_char(s: &str) -> Option<char> {
    let mut it = s.chars();
    match (it.next(), it.next()) {
        (Some(c), None) => Some(c),
        _ => None,
    }
}

fn to_fullwidth_char(ch: char) -> char {
    match ch {
        ' ' => '\u{3000}',
        '\x21'..='\x7E' => char::from_u32(u32::from(ch) + 0xFEE0).unwrap_or(ch),
        _ => ch,
    }
}

fn to_fullwidth_str(s: &str) -> String {
    s.chars().map(to_fullwidth_char).collect()
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2CEAF
    )
}

fn today_ymd() -> String {
    offset_ymd(0)
}

fn offset_ymd(day_delta: i64) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as i64;
    let days = secs.div_euclid(86_400) + day_delta;
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}")
}

/// Howard Hinnant's civil-from-days algorithm (UTC).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d)
}
