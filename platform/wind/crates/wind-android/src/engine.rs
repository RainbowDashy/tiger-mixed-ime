//! Core mobile adapter bridging WindInputAndroid's UniFFI surface to `tiger-core` (`AsyncEngineHost`).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, Weak};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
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
const MAX_COLLECTED_PAGES: usize = 32;
const INPUT_SCOPE_PASSWORD_BIT: u32 = 1u32 << 31;
const MOD_SHIFT: u32 = 0x01;
const MOD_SHORTCUT_MASK: u32 = 0x0E; // Ctrl | Alt | Meta
const STATS_FILE: &str = "stats.json";
const MOBILE_PREFS_FILE: &str = "mobile_engine_prefs.json";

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
    Candidates(CandidateUpdate),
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
    auto_space: bool,
    touch_quick_trigger: bool,
    touch_bindings: HashMap<char, TouchBindingAction>,
    last_snapshot: Option<SessionSnapshot>,
    staged_refined: Option<SessionSnapshot>,
    last_normal_surfaces: Vec<String>,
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
        self.last_normal_surfaces.clear();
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
                auto_space: prefs.auto_space,
                touch_quick_trigger: prefs.touch_quick_trigger,
                touch_bindings: HashMap::new(),
                last_snapshot: None,
                staged_refined: None,
                last_normal_surfaces: Vec::new(),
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
            st.auto_space = disk_prefs.auto_space;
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
                OutboundEvent::Candidates(u) => self.listener.on_candidates(u),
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
        let page_size = host.default_config().page_size.max(DEFAULT_MOBILE_PAGE_SIZE);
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
            let selected = if refined.candidates.is_empty() {
                0
            } else {
                st.selected.min(refined.candidates.len() - 1)
            };
            let surfaces = extract_span_surfaces(&refined, &st.last_normal_surfaces);
            let seq = st.next_event_seq();
            let update = build_candidate_update(
                seq,
                refined.revision,
                &refined,
                active_scheme_with_host(&host),
                selected,
                refined.candidates.len(),
                page_size,
                true,
                &surfaces,
            );
            // Stage until UI thread acknowledges via `ack_refined(revision)`; do not mutate
            // `last_snapshot` or `all_candidates` here so concurrent keystrokes and taps stay
            // 100% consistent with what is currently displayed on screen.
            st.staged_refined = Some(refined);
            OutboundEvent::Candidates(update)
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
        self.promote_refined_locked(&host, &mut st, refined);
        true
    }

    fn promote_refined_locked(
        &self,
        host: &AsyncEngineHost,
        st: &mut MobileState,
        refined: SessionSnapshot,
    ) {
        st.last_revision = refined.revision;
        if !is_in_amend_mode(&refined) {
            st.last_normal_surfaces = extract_normal_surfaces(&refined);
        }
        let all_cands = self.collect_all_candidates_locked(host, st, &refined);
        if !all_cands.is_empty() {
            st.selected = st.selected.min(all_cands.len() - 1);
        } else {
            st.selected = 0;
        }
        st.all_candidates = all_cands;
        st.last_snapshot = Some(refined);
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

    /// Collect all pages of candidates for the scrollable Android candidate bar (including trailing
    /// partial-prefix candidates on page 2+ and Pinyin reverse-lookup homophones) from `Session`'s
    /// exact decode cache, then restore `page_index = 0` so `SelectCandidate { index: abs_index + 1 }`
    /// always indexes from 0. Skips extra paging while `snap.neural_pending` is true so Stage-2 is
    /// never preempted.
    fn collect_all_candidates_locked(
        &self,
        host: &AsyncEngineHost,
        st: &mut MobileState,
        snap: &SessionSnapshot,
    ) -> Vec<CandidateView> {
        let mut all = snap.candidates.clone();
        if snap.neural_pending || snap.total_pages <= 1 || snap.page_index != 0 {
            return all;
        }
        let sid = st.session_id;
        let max_pages = snap.total_pages.min(MAX_COLLECTED_PAGES);
        let mut stepped = 0usize;
        for _ in 1..max_pages {
            let Some(next_snap) =
                host.process_key_fast(sid, TigerKeyAction::PageNext, st.password_mode)
            else {
                break;
            };
            st.last_revision = next_snap.revision;
            stepped += 1;
            all.extend(next_snap.candidates);
        }
        for _ in 0..stepped {
            if let Some(prev_snap) =
                host.process_key_fast(sid, TigerKeyAction::PagePrev, st.password_mode)
            {
                st.last_revision = prev_snap.revision;
            }
        }
        all
    }

    fn apply_session_config_locked(
        &self,
        host: &AsyncEngineHost,
        st: &mut MobileState,
    ) -> Option<OutboundEvent> {
        let cfg = self.effective_session_config(host, st);
        let page_size = cfg.page_size.max(DEFAULT_MOBILE_PAGE_SIZE);
        st.staged_refined = None;
        let snap = host.set_config(st.session_id, cfg)?;
        st.last_revision = snap.revision;
        if has_preedit(&snap) {
            if !is_in_amend_mode(&snap) {
                st.last_normal_surfaces = extract_normal_surfaces(&snap);
            }
            let all_cands = self.collect_all_candidates_locked(host, st, &snap);
            st.selected = st.selected.min(all_cands.len().saturating_sub(1));
            let surfaces = extract_span_surfaces(&snap, &st.last_normal_surfaces);
            let seq = st.next_event_seq();
            let update = build_candidate_update(
                seq,
                st.last_revision,
                &snap,
                active_scheme_with_host(host),
                st.selected,
                all_cands.len(),
                page_size,
                false,
                &surfaces,
            );
            st.all_candidates = all_cands;
            st.last_snapshot = Some(snap);
            Some(OutboundEvent::Candidates(update))
        } else {
            st.clear_composition_cache();
            let seq = st.next_event_seq();
            Some(OutboundEvent::HideCandidates(seq))
        }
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
        st.auto_space = on;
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
                return if shift {
                    KeyResult::default()
                } else {
                    self.press(PressKey::Tab, KeySource::Physical)
                };
            }
            keymap::VK_LEFT => {
                return if shift {
                    KeyResult::default()
                } else {
                    self.press(PressKey::Left, KeySource::Physical)
                };
            }
            keymap::VK_RIGHT => {
                return if shift {
                    KeyResult::default()
                } else {
                    self.press(PressKey::Right, KeySource::Physical)
                };
            }
            keymap::VK_UP => return self.move_highlight(-1),
            keymap::VK_DOWN => return self.move_highlight(1),
            keymap::VK_PRIOR => return self.step_page(-1),
            keymap::VK_NEXT => return self.step_page(1),
            _ => {}
        }

        if let Some(ch) = vk_to_ascii(vk, shift) {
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
                TouchBindingAction::PageNext => return self.step_page(1),
                TouchBindingAction::PagePrev => return self.step_page(-1),
            }
        }

        match key {
            PressKey::Tab => {
                if !had_preedit {
                    return KeyResult::default();
                }
                self.dispatch_tiger_action(TigerKeyAction::Tab, false)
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
                        return self.step_page(1);
                    }
                    if effective_ch == '-' {
                        return self.step_page(-1);
                    }
                }

                if had_preedit || is_idle_trigger_char(effective_ch) {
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
            | PressKey::Left
            | PressKey::Right
            | PressKey::Escape
            | PressKey::Keypad { .. } => KeyResult::default(),
        }
    }

    pub fn trigger_amend(&self) -> KeyResult {
        self.press(PressKey::Tab, KeySource::Touch)
    }

    pub fn exit_amend_capsule(&self) -> KeyResult {
        let (chinese_mode, password_mode, had_preedit, phase, has_aux) = {
            let st = self.lock_state();
            let ui = st.last_snapshot.as_ref().and_then(|s| s.amend_ui.as_ref());
            (
                st.chinese_mode,
                st.password_mode,
                has_preedit_opt(&st.last_snapshot),
                ui.map_or(tiger_types::AmendPhase::Normal, |u| u.phase),
                ui.is_some_and(|u| !u.aux_keys.is_empty()),
            )
        };
        if !chinese_mode || password_mode || !had_preedit {
            return KeyResult::default();
        }
        match phase {
            tiger_types::AmendPhase::Normal => KeyResult::default(),
            tiger_types::AmendPhase::CapsuleAux1 | tiger_types::AmendPhase::CapsuleAux2Hold => {
                self.dispatch_tiger_action(TigerKeyAction::Right, false)
            }
            tiger_types::AmendPhase::LockedFocus if has_aux => {
                self.dispatch_tiger_action(TigerKeyAction::Right, false)
            }
            tiger_types::AmendPhase::SlotEmpty | tiger_types::AmendPhase::LockedFocus => {
                self.dispatch_tiger_action(TigerKeyAction::Escape, false)
            }
        }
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

    /// Directly focuses `target_span` in `LockedFocus` using pure in-memory `Session` navigation
    /// steps, emitting a single flicker-free `CandidateUpdate`.
    pub fn focus_amend_span(&self, target_span: usize) -> KeyResult {
        let host = self.current_host();
        let (result, events) = {
            let mut st = self.lock_state();
            if !st.chinese_mode || st.password_mode || !has_preedit_opt(&st.last_snapshot) {
                return KeyResult::default();
            }
            st.staged_refined = None;
            let sid = st.session_id;
            let pw = st.password_mode;
            let prev_keys = st.last_snapshot.as_ref().map_or(0, |s| s.active_key_count);
            let mut cur_snap = st.last_snapshot.clone().expect("checked had_preedit");
            let mut changed = false;

            let mut step = |action: TigerKeyAction, snap_out: &mut SessionSnapshot| -> bool {
                if let Some(next) = host.process_key_fast(sid, action, pw) {
                    *snap_out = next;
                    changed = true;
                    true
                } else {
                    false
                }
            };

            let phase_of = |s: &SessionSnapshot| {
                s.amend_ui
                    .as_ref()
                    .map_or(tiger_types::AmendPhase::Normal, |u| u.phase)
            };
            let focus_of = |s: &SessionSnapshot| {
                s.amend_ui.as_ref().and_then(|u| u.focus_span_index)
            };
            let span_count_of = |s: &SessionSnapshot| -> usize {
                s.preedit_segments
                    .iter()
                    .filter_map(|seg| seg.span_index)
                    .max()
                    .map_or(0, |m| m + 1)
                    .max(s.candidates.first().map_or(0, |c| c.spans.len()))
            };

            // If currently in a global capsule, drop unpinned aux back to Normal first.
            if matches!(
                phase_of(&cur_snap),
                tiger_types::AmendPhase::CapsuleAux1 | tiger_types::AmendPhase::CapsuleAux2Hold
            ) {
                step(TigerKeyAction::Escape, &mut cur_snap);
            }

            match phase_of(&cur_snap) {
                tiger_types::AmendPhase::Normal => {
                    if step(TigerKeyAction::Left, &mut cur_snap)
                        && phase_of(&cur_snap) == tiger_types::AmendPhase::LockedFocus
                        && let Some(mut cur_focus) = focus_of(&cur_snap)
                    {
                        let target = target_span.min(cur_focus);
                        let mut guard = 0usize;
                        while cur_focus > target && guard < 128 {
                            guard += 1;
                            if !step(TigerKeyAction::Left, &mut cur_snap)
                                || phase_of(&cur_snap) != tiger_types::AmendPhase::LockedFocus
                            {
                                break;
                            }
                            let next_focus = focus_of(&cur_snap).unwrap_or(cur_focus);
                            if next_focus >= cur_focus {
                                break;
                            }
                            cur_focus = next_focus;
                        }
                    }
                }
                tiger_types::AmendPhase::SlotEmpty => {
                    let count = span_count_of(&cur_snap);
                    if count > 0 {
                        let target = target_span.min(count - 1);
                        let mut cur_focus = focus_of(&cur_snap).unwrap_or(0);
                        if target == cur_focus {
                            // Upgrade SlotEmpty(cur) -> LockedFocus(cur) in-place.
                            if cur_focus > 0 {
                                if step(TigerKeyAction::Left, &mut cur_snap) {
                                    let _ = step(TigerKeyAction::Right, &mut cur_snap);
                                }
                            } else if count > 1 {
                                if step(TigerKeyAction::Right, &mut cur_snap) {
                                    let _ = step(TigerKeyAction::Left, &mut cur_snap);
                                }
                            } else {
                                let _ = step(TigerKeyAction::Tab, &mut cur_snap);
                            }
                        } else if target < cur_focus {
                            let mut guard = 0usize;
                            while cur_focus > target && guard < 128 {
                                guard += 1;
                                if !step(TigerKeyAction::Left, &mut cur_snap)
                                    || phase_of(&cur_snap) != tiger_types::AmendPhase::LockedFocus
                                {
                                    break;
                                }
                                let next_focus = focus_of(&cur_snap).unwrap_or(cur_focus);
                                if next_focus >= cur_focus {
                                    break;
                                }
                                cur_focus = next_focus;
                            }
                        } else {
                            let mut guard = 0usize;
                            while cur_focus < target && guard < 128 {
                                guard += 1;
                                if !step(TigerKeyAction::Right, &mut cur_snap)
                                    || phase_of(&cur_snap) != tiger_types::AmendPhase::LockedFocus
                                {
                                    break;
                                }
                                let next_focus = focus_of(&cur_snap).unwrap_or(cur_focus);
                                if next_focus <= cur_focus {
                                    break;
                                }
                                cur_focus = next_focus;
                            }
                        }
                    }
                }
                tiger_types::AmendPhase::LockedFocus => {
                    let count = span_count_of(&cur_snap);
                    if count > 0 {
                        let target = target_span.min(count - 1);
                        let has_aux = cur_snap
                            .amend_ui
                            .as_ref()
                            .is_some_and(|u| !u.aux_keys.is_empty());
                        if has_aux {
                            // Pop locked aux first so Right moves focus instead of pinning aux1.
                            let _ = step(TigerKeyAction::Backspace, &mut cur_snap);
                        }
                        if phase_of(&cur_snap) == tiger_types::AmendPhase::LockedFocus {
                            let mut cur_focus = focus_of(&cur_snap).unwrap_or(0);
                            if target < cur_focus {
                                let mut guard = 0usize;
                                while cur_focus > target && guard < 128 {
                                    guard += 1;
                                    if !step(TigerKeyAction::Left, &mut cur_snap)
                                        || phase_of(&cur_snap)
                                            != tiger_types::AmendPhase::LockedFocus
                                    {
                                        break;
                                    }
                                    let next_focus = focus_of(&cur_snap).unwrap_or(cur_focus);
                                    if next_focus >= cur_focus {
                                        break;
                                    }
                                    cur_focus = next_focus;
                                }
                            } else if target > cur_focus {
                                let mut guard = 0usize;
                                while cur_focus < target && guard < 128 {
                                    guard += 1;
                                    if !step(TigerKeyAction::Right, &mut cur_snap)
                                        || phase_of(&cur_snap)
                                            != tiger_types::AmendPhase::LockedFocus
                                    {
                                        break;
                                    }
                                    let next_focus = focus_of(&cur_snap).unwrap_or(cur_focus);
                                    if next_focus <= cur_focus {
                                        break;
                                    }
                                    cur_focus = next_focus;
                                }
                            }
                        }
                    }
                }
                tiger_types::AmendPhase::CapsuleAux1 | tiger_types::AmendPhase::CapsuleAux2Hold => {}
            }

            if !changed {
                return KeyResult {
                    consumed: true,
                    ops: Vec::new(),
                    mode_changed: false,
                };
            }
            self.apply_snapshot_locked(&host, &mut st, true, prev_keys, false, cur_snap)
        };
        self.emit_events(events);
        result
    }

    fn move_highlight(&self, delta: i32) -> KeyResult {
        let host = self.current_host();
        let page_size = host.default_config().page_size.max(DEFAULT_MOBILE_PAGE_SIZE);
        let event = {
            let mut st = self.lock_state();
            let len = if has_preedit_opt(&st.last_snapshot) && !st.all_candidates.is_empty() {
                st.all_candidates.len()
            } else {
                return KeyResult::default();
            };
            if delta > 0 {
                st.selected = (st.selected + 1).min(len - 1);
            } else {
                st.selected = st.selected.saturating_sub(1);
            }
            let selected = st.selected;
            let surfaces = st
                .last_snapshot
                .as_ref()
                .map(|s| extract_span_surfaces(s, &st.last_normal_surfaces))
                .unwrap_or_default();
            let seq = st.next_event_seq();
            let snap = st.last_snapshot.as_ref().expect("checked above");
            OutboundEvent::Candidates(build_candidate_update(
                seq,
                st.last_revision,
                snap,
                active_scheme_with_host(&host),
                selected,
                len,
                page_size,
                false,
                &surfaces,
            ))
        };
        self.emit_events(vec![event]);
        KeyResult {
            consumed: true,
            ops: Vec::new(),
            mode_changed: false,
        }
    }

    /// Step candidate selection by one page across `st.all_candidates` while keeping
    /// `Session.page_index == 0` so `all_candidates` is never truncated and `SelectCandidate`
    /// always indexes from 0.
    fn step_page(&self, delta: i32) -> KeyResult {
        let host = self.current_host();
        let page_size = host.default_config().page_size.max(DEFAULT_MOBILE_PAGE_SIZE);
        let event = {
            let mut st = self.lock_state();
            let len = if has_preedit_opt(&st.last_snapshot) && !st.all_candidates.is_empty() {
                st.all_candidates.len()
            } else {
                return KeyResult::default();
            };
            let total_pages = len.div_ceil(page_size).max(1);
            let cur_page = st.selected / page_size;
            let next_page = if delta > 0 {
                (cur_page + 1).min(total_pages - 1)
            } else {
                cur_page.saturating_sub(1)
            };
            st.selected = (next_page * page_size).min(len - 1);
            let selected = st.selected;
            let surfaces = st
                .last_snapshot
                .as_ref()
                .map(|s| extract_span_surfaces(s, &st.last_normal_surfaces))
                .unwrap_or_default();
            let seq = st.next_event_seq();
            let snap = st.last_snapshot.as_ref().expect("checked above");
            OutboundEvent::Candidates(build_candidate_update(
                seq,
                st.last_revision,
                snap,
                active_scheme_with_host(&host),
                selected,
                len,
                page_size,
                false,
                &surfaces,
            ))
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
        st.last_revision = snap.revision;
        st.staged_refined = None;
        st.selected = 0;
        let still_composing = has_preedit(&snap);
        let page_size = host.default_config().page_size.max(DEFAULT_MOBILE_PAGE_SIZE);
        let mut ops = Vec::new();
        let mut events = Vec::new();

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
            if !is_in_amend_mode(&snap) {
                st.last_normal_surfaces = extract_normal_surfaces(&snap);
            }
            let preedit = format_preedit(&snap);
            let caret_utf16 = preedit.encode_utf16().count();
            ops.push(EditOp::set_composition(preedit, caret_utf16));
            let all_cands = self.collect_all_candidates_locked(host, st, &snap);
            let surfaces = extract_span_surfaces(&snap, &st.last_normal_surfaces);
            let seq = st.next_event_seq();
            let update = build_candidate_update(
                seq,
                st.last_revision,
                &snap,
                active_scheme_with_host(host),
                st.selected,
                all_cands.len(),
                page_size,
                false,
                &surfaces,
            );
            st.all_candidates = all_cands;
            st.last_snapshot = Some(snap);
            events.push(OutboundEvent::Candidates(update));
        } else {
            if had_preedit && snap.committed.is_none() {
                ops.push(EditOp::clear_composition());
            }
            st.clear_composition_cache();
            let hide_seq = st.next_event_seq();
            events.push(OutboundEvent::HideCandidates(hide_seq));
        }

        let consumed = had_preedit || still_composing || !ops.is_empty();
        (
            KeyResult {
                consumed,
                ops,
                mode_changed: false,
            },
            events,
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
        let comments = if with_comments {
            slice.iter().map(format_candidate_comment).collect()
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
        expected_revision: u64,
        _auto_space: bool,
    ) -> KeyResult {
        let host = self.current_host();
        let (result, events) = {
            let mut st = self.lock_state();
            let had_preedit = has_preedit_opt(&st.last_snapshot);
            if !had_preedit {
                return KeyResult::default();
            }
            let prev_keys = st
                .last_snapshot
                .as_ref()
                .map_or(0, |s| s.active_key_count);
            let sid = st.session_id;

            // When `expected_text` is provided (touch tap on a specific candidate), synchronize
            // any staged or pending Stage-2 refinement FIRST so `expected_text` is resolved against
            // `tiger-core`'s authoritative candidate list rather than stale Stage-1 ordering
            // (otherwise tapping Stage-1 #1 while Stage-2 flipped #1 would let `SelectCandidate(1)`
            // commit the flipped Stage-2 top-1 instead of `expected_text`).
            // Empty `expected_text` preserves legacy Space / index-1 Stage-2 top-1 parity.
            if !expected_text.is_empty() {
                if let Some(staged_rev) = st.staged_refined.as_ref().map(|s| s.revision) {
                    if host.ack_refined(sid, staged_rev) {
                        if let Some(refined) = st.staged_refined.take() {
                            self.promote_refined_locked(&host, &mut st, refined);
                        }
                    } else {
                        st.staged_refined = None;
                    }
                } else if st
                    .last_snapshot
                    .as_ref()
                    .is_some_and(|s| s.neural_pending)
                {
                    if let Some(refined) = host.poll_refined(sid, 0) {
                        self.promote_refined_locked(&host, &mut st, refined);
                    } else if !is_in_amend_mode_opt(&st.last_snapshot)
                        && let Some(synced) = host.process_key_fast(
                            sid,
                            TigerKeyAction::PagePrev,
                            st.password_mode,
                        )
                        && has_preedit(&synced)
                    {
                        self.promote_refined_locked(&host, &mut st, synced);
                    }
                }
            }

            let total = st.all_candidates.len();
            let resolved_idx = if !expected_text.is_empty() {
                if st
                    .all_candidates
                    .get(abs_index)
                    .is_some_and(|c| c.text == expected_text)
                {
                    Some(abs_index)
                } else {
                    st.all_candidates
                        .iter()
                        .position(|c| c.text == expected_text)
                }
            } else if abs_index < total {
                Some(abs_index)
            } else {
                None
            };

            let _ = expected_revision;
            let Some(resolved_idx) = resolved_idx else {
                if !expected_text.is_empty() {
                    // Tapped text is absent from the authoritative candidate list: reject safely
                    // without committing and push a fresh candidate frame so the UI resyncs.
                    let page_size = host.default_config().page_size.max(DEFAULT_MOBILE_PAGE_SIZE);
                    let surfaces = st
                        .last_snapshot
                        .as_ref()
                        .map(|s| extract_span_surfaces(s, &st.last_normal_surfaces))
                        .unwrap_or_default();
                    let seq = st.next_event_seq();
                    let snap = st.last_snapshot.as_ref().expect("checked had_preedit");
                    let upd = build_candidate_update(
                        seq,
                        st.last_revision,
                        snap,
                        active_scheme_with_host(&host),
                        st.selected,
                        st.all_candidates.len(),
                        page_size,
                        false,
                        &surfaces,
                    );
                    drop(st);
                    self.emit_events(vec![OutboundEvent::Candidates(upd)]);
                    return KeyResult {
                        consumed: true,
                        ops: Vec::new(),
                        mode_changed: false,
                    };
                }
                return KeyResult::default();
            };

            st.staged_refined = None;
            let ps = st
                .last_snapshot
                .as_ref()
                .map_or(DEFAULT_MOBILE_PAGE_SIZE, |s| s.config.page_size)
                .max(1);
            let target_page = resolved_idx / ps;
            let slot_1based = (resolved_idx % ps) + 1;
            for _ in 0..target_page {
                if let Some(p_snap) =
                    host.process_key_fast(sid, TigerKeyAction::PageNext, st.password_mode)
                {
                    st.last_revision = p_snap.revision;
                } else {
                    break;
                }
            }
            let Some(mut snap) = host.process_key_fast(
                sid,
                TigerKeyAction::SelectCandidate { index: slot_1based },
                st.password_mode,
            ) else {
                return KeyResult::default();
            };
            while snap.page_index > 0 {
                if let Some(prev) =
                    host.process_key_fast(sid, TigerKeyAction::PagePrev, st.password_mode)
                {
                    snap = prev;
                } else {
                    break;
                }
            }
            self.apply_snapshot_locked(
                &host,
                &mut st,
                had_preedit,
                prev_keys,
                resolved_idx == 0,
                snap,
            )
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

    fn refresh_active_snapshot_locked(
        &self,
        host: &AsyncEngineHost,
        st: &mut MobileState,
    ) -> Option<OutboundEvent> {
        if !has_preedit_opt(&st.last_snapshot) {
            return None;
        }
        let page_size = host.default_config().page_size.max(DEFAULT_MOBILE_PAGE_SIZE);
        st.staged_refined = None;
        let snap = host.snapshot(st.session_id)?;
        st.last_revision = snap.revision;
        if has_preedit(&snap) {
            if !is_in_amend_mode(&snap) {
                st.last_normal_surfaces = extract_normal_surfaces(&snap);
            }
            let all_cands = self.collect_all_candidates_locked(host, st, &snap);
            st.selected = 0;
            let surfaces = extract_span_surfaces(&snap, &st.last_normal_surfaces);
            let seq = st.next_event_seq();
            let update = build_candidate_update(
                seq,
                st.last_revision,
                &snap,
                active_scheme_with_host(host),
                st.selected,
                all_cands.len(),
                page_size,
                false,
                &surfaces,
            );
            st.all_candidates = all_cands;
            st.last_snapshot = Some(snap);
            Some(OutboundEvent::Candidates(update))
        } else {
            st.clear_composition_cache();
            let seq = st.next_event_seq();
            Some(OutboundEvent::HideCandidates(seq))
        }
    }

    pub fn candidate_menu(&self, abs_index: usize) -> Vec<CandidateMenuItemInfo> {
        let (target, in_amend) = {
            let st = self.lock_state();
            let Some(cand) = st.all_candidates.get(abs_index) else {
                return Vec::new();
            };
            let Some(snap) = st.last_snapshot.as_ref() else {
                return Vec::new();
            };
            let in_amend = is_in_amend_mode(snap);
            (
                MobileOverrideTarget::from_snapshot(snap, cand, st.all_candidates.len()),
                in_amend,
            )
        };
        if in_amend {
            return vec![CandidateMenuItemInfo {
                label: "复制".to_string(),
                action: "copy".to_string(),
                enabled: true,
            }];
        }

        let host = self.current_host();
        let scheme = active_scheme_with_host(&host);
        let existing_pin_slot = if target.is_full_dual {
            target.bare_code.as_deref().and_then(|code| {
                host.list_candidate_overrides(Some(scheme))
                    .into_iter()
                    .find(|ov| {
                        ov.kind == CoreOverrideKind::Pin
                            && ov.code == code
                            && ov.surface == target.canon_surface
                    })
                    .map(|ov| ov.pin_slot)
            })
        } else {
            None
        };

        let mut items = Vec::with_capacity(6);
        if target.is_full_dual && target.bare_code.is_some() {
            if let Some(slot) = existing_pin_slot {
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

        let can_hide = target.has_multiple_candidates;
        if target.is_mohu_multichar(scheme) {
            items.push(CandidateMenuItemInfo {
                label: "屏蔽此词".to_string(),
                action: "hide_candidate".to_string(),
                enabled: can_hide,
            });
            if target.bare_code.is_some() {
                items.push(CandidateMenuItemInfo {
                    label: "此码隐藏".to_string(),
                    action: "hide_candidate_here".to_string(),
                    enabled: can_hide,
                });
            }
        } else if target.bare_code.is_some() {
            items.push(CandidateMenuItemInfo {
                label: "隐藏此词".to_string(),
                action: "hide_candidate".to_string(),
                enabled: can_hide,
            });
        }

        items.push(CandidateMenuItemInfo {
            label: "忘记习惯".to_string(),
            action: "delete".to_string(),
            enabled: true,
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
        let (cand, target) = {
            let st = self.lock_state();
            let Some(cand) = st.all_candidates.get(abs_index).cloned() else {
                return false;
            };
            let Some(snap) = st.last_snapshot.as_ref() else {
                return false;
            };
            let target = MobileOverrideTarget::from_snapshot(snap, &cand, st.all_candidates.len());
            (cand, target)
        };

        let host = self.current_host();
        let scheme = active_scheme_with_host(&host);
        let mut events = Vec::new();
        let ok = match action {
            "pin_candidate" | "move_top" => {
                self.run_menu_pin(&host, scheme, &target, 1, &mut events)
            }
            s if s.starts_with("pin_at:") => {
                match s["pin_at:".len()..].parse::<u8>() {
                    Ok(slot) if (1..=20).contains(&slot) => {
                        self.run_menu_pin(&host, scheme, &target, slot, &mut events)
                    }
                    _ => {
                        events.push(OutboundEvent::Toast("固顶位次无效".to_string()));
                        false
                    }
                }
            }
            "unpin_candidate" => {
                if target.in_amend || !target.is_full_dual {
                    events.push(OutboundEvent::Toast("当前候选不支持取消固顶".to_string()));
                    false
                } else if let Some(code) = target.bare_code.as_deref() {
                    match host.unpin_candidate(scheme, code, &target.surface) {
                        Ok(true) => {
                            events.push(OutboundEvent::Toast(format!(
                                "已取消固顶「{}」",
                                target.raw_text
                            )));
                            true
                        }
                        Ok(false) => {
                            events.push(OutboundEvent::Toast(format!(
                                "「{}」未固顶",
                                target.raw_text
                            )));
                            false
                        }
                        Err(e) => {
                            events.push(OutboundEvent::Toast(format!("取消固顶失败：{e}")));
                            false
                        }
                    }
                } else {
                    false
                }
            }
            "hide_candidate" => {
                if target.in_amend {
                    events.push(OutboundEvent::Toast("补码态不支持隐藏候选".to_string()));
                    false
                } else if !target.has_multiple_candidates {
                    events.push(OutboundEvent::Toast("唯一候选无法隐藏".to_string()));
                    false
                } else {
                    let code_opt: Option<Option<&str>> = if target.is_mohu_multichar(scheme) {
                        Some(None)
                    } else if let Some(code) = target.bare_code.as_deref() {
                        Some(Some(code))
                    } else {
                        None
                    };
                    if let Some(code_arg) = code_opt {
                        match host.hide_candidate(scheme, code_arg, &target.surface) {
                            Ok(_) => {
                                let _ = self.forget_candidate_habits(&host, scheme, &target, None);
                                let msg = if code_arg.is_none() {
                                    format!("已全局屏蔽「{}」", target.raw_text)
                                } else {
                                    format!("已隐藏「{}」", target.raw_text)
                                };
                                events.push(OutboundEvent::Toast(msg));
                                true
                            }
                            Err(e) => {
                                events.push(OutboundEvent::Toast(format!("隐藏失败：{e}")));
                                false
                            }
                        }
                    } else {
                        events.push(OutboundEvent::Toast("当前候选不支持隐藏".to_string()));
                        false
                    }
                }
            }
            "hide_candidate_here" => {
                if target.in_amend {
                    events.push(OutboundEvent::Toast("补码态不支持隐藏候选".to_string()));
                    false
                } else if !target.has_multiple_candidates {
                    events.push(OutboundEvent::Toast("唯一候选无法隐藏".to_string()));
                    false
                } else if let Some(code) = target.bare_code.as_deref() {
                    match host.hide_candidate(scheme, Some(code), &target.surface) {
                        Ok(_) => {
                            events.push(OutboundEvent::Toast(format!(
                                "已在此编码下隐藏「{}」",
                                target.raw_text
                            )));
                            true
                        }
                        Err(e) => {
                            events.push(OutboundEvent::Toast(format!("隐藏失败：{e}")));
                            false
                        }
                    }
                } else {
                    events.push(OutboundEvent::Toast("当前候选不支持按编码隐藏".to_string()));
                    false
                }
            }
            "delete" | "reset" | "forget" => {
                let total_deleted = self.forget_candidate_habits(&host, scheme, &target, Some(&cand));
                let msg = if total_deleted > 0 {
                    format!("已忘记「{}」的 {} 条学习记录", target.raw_text, total_deleted)
                } else {
                    format!("「{}」暂无个人学习记录", target.raw_text)
                };
                events.push(OutboundEvent::Toast(msg));
                true
            }
            _ => false,
        };

        if ok {
            let mut st = self.lock_state();
            if let Some(ev) = self.refresh_active_snapshot_locked(&host, &mut st) {
                events.push(ev);
            }
        }
        self.emit_events(events);
        ok
    }

    fn run_menu_pin(
        &self,
        host: &AsyncEngineHost,
        scheme: InputScheme,
        target: &MobileOverrideTarget,
        pin_slot: u8,
        events: &mut Vec<OutboundEvent>,
    ) -> bool {
        if target.in_amend || !target.is_full_dual {
            events.push(OutboundEvent::Toast("当前候选不支持固顶".to_string()));
            return false;
        }
        let Some(code) = target.bare_code.as_deref() else {
            events.push(OutboundEvent::Toast("当前候选不支持固顶".to_string()));
            return false;
        };
        match host.pin_candidate_at(scheme, code, &target.surface, pin_slot) {
            Ok(_) => {
                let msg = if pin_slot == 1 {
                    format!("已固顶「{}」到第 1 位", target.raw_text)
                } else {
                    format!("已固顶「{}」到第 {pin_slot} 位", target.raw_text)
                };
                events.push(OutboundEvent::Toast(msg));
                true
            }
            Err(e) => {
                events.push(OutboundEvent::Toast(format!("固顶失败：{e}")));
                false
            }
        }
    }

    fn forget_candidate_habits(
        &self,
        host: &AsyncEngineHost,
        scheme: InputScheme,
        target: &MobileOverrideTarget,
        cand_for_spans: Option<&CandidateView>,
    ) -> usize {
        let mut total_deleted = 0usize;
        if !target.canon_surface.is_empty() {
            total_deleted += host
                .engine()
                .forget_user_habit_for_scheme(&target.canon_surface, Some(scheme))
                .unwrap_or(0);
        }
        if !target.surface.is_empty() && target.surface != target.canon_surface {
            total_deleted += host
                .engine()
                .forget_user_habit_for_scheme(&target.surface, Some(scheme))
                .unwrap_or(0);
        }
        // Also forget any span-level learned single-char habits that boosted this candidate.
        if let Some(cand) = cand_for_spans
            && cand.spans.len() > 1
        {
            for sp in &cand.spans {
                if sp.user_delta > 0.0 && !sp.surface.is_empty() {
                    let sp_canon = tiger_core::filter::traditional_to_simplified(sp.surface.trim());
                    if !sp_canon.is_empty() && sp_canon != target.canon_surface {
                        total_deleted += host
                            .engine()
                            .forget_user_habit_for_scheme(&sp_canon, Some(scheme))
                            .unwrap_or(0);
                    }
                    if sp.surface != sp_canon && sp.surface != target.surface {
                        total_deleted += host
                            .engine()
                            .forget_user_habit_for_scheme(&sp.surface, Some(scheme))
                            .unwrap_or(0);
                    }
                }
            }
        }
        total_deleted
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
        let ev = {
            let mut st = self.lock_state();
            self.refresh_active_snapshot_locked(&host, &mut st)
        };
        if let Some(ev) = ev {
            self.emit_events(vec![ev]);
        }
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
            let ev = {
                let mut st = self.lock_state();
                self.refresh_active_snapshot_locked(&host, &mut st)
            };
            if let Some(ev) = ev {
                self.emit_events(vec![ev]);
            }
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
        let ev = {
            let mut st = self.lock_state();
            self.refresh_active_snapshot_locked(&host, &mut st)
        };
        if let Some(ev) = ev {
            self.emit_events(vec![ev]);
        }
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
            let ev = {
                let mut st = self.lock_state();
                self.refresh_active_snapshot_locked(&host, &mut st)
            };
            if let Some(ev) = ev {
                self.emit_events(vec![ev]);
            }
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
        let ev = {
            let mut st = self.lock_state();
            self.refresh_active_snapshot_locked(&host, &mut st)
        };
        if let Some(ev) = ev {
            self.emit_events(vec![ev]);
        }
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
                    st.auto_space = disk_prefs.auto_space;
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
            vec![
                SchemaSettingItem {
                    key: "tiger.smart_punctuation".to_string(),
                    group: SchemaSettingGroup::Behavior,
                    kind: SchemaSettingKind::Bool,
                    value: cfg.smart_punctuation.to_string(),
                    default_value: def.smart_punctuation.to_string(),
                    overridden: cfg.smart_punctuation != def.smart_punctuation,
                    options: Vec::new(),
                },
                SchemaSettingItem {
                    key: "tiger.pangu_spacing".to_string(),
                    group: SchemaSettingGroup::Behavior,
                    kind: SchemaSettingKind::Bool,
                    value: cfg.pangu_spacing.to_string(),
                    default_value: def.pangu_spacing.to_string(),
                    overridden: cfg.pangu_spacing != def.pangu_spacing,
                    options: Vec::new(),
                },
                SchemaSettingItem {
                    key: "tiger.traditional_output".to_string(),
                    group: SchemaSettingGroup::Behavior,
                    kind: SchemaSettingKind::Bool,
                    value: cfg.traditional_output.to_string(),
                    default_value: def.traditional_output.to_string(),
                    overridden: cfg.traditional_output != def.traditional_output,
                    options: Vec::new(),
                },
                SchemaSettingItem {
                    key: "tiger.enable_user_learning".to_string(),
                    group: SchemaSettingGroup::Behavior,
                    kind: SchemaSettingKind::Bool,
                    value: cfg.enable_user_learning.to_string(),
                    default_value: def.enable_user_learning.to_string(),
                    overridden: cfg.enable_user_learning != def.enable_user_learning,
                    options: Vec::new(),
                },
                SchemaSettingItem {
                    key: "tiger.enable_fast_phrases".to_string(),
                    group: SchemaSettingGroup::Behavior,
                    kind: SchemaSettingKind::Bool,
                    value: cfg.enable_fast_phrases.to_string(),
                    default_value: def.enable_fast_phrases.to_string(),
                    overridden: cfg.enable_fast_phrases != def.enable_fast_phrases,
                    options: Vec::new(),
                },
                SchemaSettingItem {
                    key: "tiger.quick_symbol_auto_commit".to_string(),
                    group: SchemaSettingGroup::Behavior,
                    kind: SchemaSettingKind::Bool,
                    value: cfg.quick_symbol_auto_commit.to_string(),
                    default_value: def.quick_symbol_auto_commit.to_string(),
                    overridden: cfg.quick_symbol_auto_commit != def.quick_symbol_auto_commit,
                    options: Vec::new(),
                },
            ]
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
        let host = self.current_host();
        let def = DecodeConfig::default();
        let mut cfg = host.default_config();
        let parse_bool = |v: &str| -> Result<bool, ConfigError> {
            match v.trim() {
                "true" | "1" => Ok(true),
                "false" | "0" => Ok(false),
                _ => Err(ConfigError::rejected(format!("无效布尔值：{v}"))),
            }
        };
        match key {
            "tiger.smart_punctuation" => {
                cfg.smart_punctuation = match value {
                    Some(v) => parse_bool(v)?,
                    None => def.smart_punctuation,
                };
            }
            "tiger.pangu_spacing" => {
                cfg.pangu_spacing = match value {
                    Some(v) => parse_bool(v)?,
                    None => def.pangu_spacing,
                };
            }
            "tiger.traditional_output" => {
                cfg.traditional_output = match value {
                    Some(v) => parse_bool(v)?,
                    None => def.traditional_output,
                };
            }
            "tiger.enable_user_learning" => {
                cfg.enable_user_learning = match value {
                    Some(v) => parse_bool(v)?,
                    None => def.enable_user_learning,
                };
            }
            "tiger.enable_fast_phrases" => {
                cfg.enable_fast_phrases = match value {
                    Some(v) => parse_bool(v)?,
                    None => def.enable_fast_phrases,
                };
            }
            "tiger.quick_symbol_auto_commit" => {
                cfg.quick_symbol_auto_commit = match value {
                    Some(v) => parse_bool(v)?,
                    None => def.quick_symbol_auto_commit,
                };
            }
            _ => return Err(ConfigError::rejected(format!("不支持的方案设置键：{key}"))),
        }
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
            match key.as_str() {
                "tiger.smart_punctuation" | "input.chinese_punctuation" => {
                    self.config_set(&key, ConfigValue::Bool { v: def.smart_punctuation })?;
                }
                "tiger.pangu_spacing" => {
                    self.config_set(&key, ConfigValue::Bool { v: def.pangu_spacing })?;
                }
                "tiger.traditional_output" | "input.s2t" => {
                    self.config_set(&key, ConfigValue::Bool { v: def.traditional_output })?;
                }
                "tiger.enable_user_learning" => {
                    self.config_set(&key, ConfigValue::Bool { v: def.enable_user_learning })?;
                }
                "tiger.enable_fast_phrases" => {
                    self.config_set(&key, ConfigValue::Bool { v: def.enable_fast_phrases })?;
                }
                "tiger.quick_symbol_auto_commit" => {
                    self.config_set(&key, ConfigValue::Bool { v: def.quick_symbol_auto_commit })?;
                }
                "tiger.enable_smart_amend" => {
                    self.config_set(&key, ConfigValue::Bool { v: def.enable_smart_amend })?;
                }
                "tiger.enable_suspect_underline" => {
                    self.config_set(&key, ConfigValue::Bool { v: def.enable_suspect_underline })?;
                }
                "tiger.beam_width" => {
                    self.config_set(&key, ConfigValue::Int { v: def.beam_width as i64 })?;
                }
                "tiger.page_size" => {
                    self.config_set(&key, ConfigValue::Int { v: def.page_size as i64 })?;
                }
                _ => {}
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
        vec![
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
            ConfigField {
                key: "tiger.smart_punctuation".into(),
                ty: "bool".into(),
                options: Vec::new(),
            },
            ConfigField {
                key: "tiger.pangu_spacing".into(),
                ty: "bool".into(),
                options: Vec::new(),
            },
            ConfigField {
                key: "tiger.traditional_output".into(),
                ty: "bool".into(),
                options: Vec::new(),
            },
            ConfigField {
                key: "tiger.enable_user_learning".into(),
                ty: "bool".into(),
                options: Vec::new(),
            },
            ConfigField {
                key: "tiger.enable_fast_phrases".into(),
                ty: "bool".into(),
                options: Vec::new(),
            },
            ConfigField {
                key: "tiger.quick_symbol_auto_commit".into(),
                ty: "bool".into(),
                options: Vec::new(),
            },
            ConfigField {
                key: "tiger.enable_smart_amend".into(),
                ty: "bool".into(),
                options: Vec::new(),
            },
            ConfigField {
                key: "tiger.enable_suspect_underline".into(),
                ty: "bool".into(),
                options: Vec::new(),
            },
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
        ]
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
        match key {
            "debug.log_level" => Some(self.lock_state().prefs.log_level.clone()),
            "tiger.input_scheme" => Some(active_scheme_with_host(&host).as_str().to_string()),
            "input.s2t" | "tiger.traditional_output" => Some(cfg.traditional_output.to_string()),
            "input.chinese_punctuation" | "tiger.smart_punctuation" => {
                Some(cfg.smart_punctuation.to_string())
            }
            "tiger.pangu_spacing" => Some(cfg.pangu_spacing.to_string()),
            "tiger.enable_user_learning" => Some(cfg.enable_user_learning.to_string()),
            "tiger.enable_fast_phrases" => Some(cfg.enable_fast_phrases.to_string()),
            "tiger.quick_symbol_auto_commit" => Some(cfg.quick_symbol_auto_commit.to_string()),
            "tiger.enable_smart_amend" => Some(cfg.enable_smart_amend.to_string()),
            "tiger.enable_suspect_underline" => Some(cfg.enable_suspect_underline.to_string()),
            "tiger.beam_width" => Some(cfg.beam_width.to_string()),
            "tiger.page_size" => Some(cfg.page_size.to_string()),
            _ => None,
        }
    }

    pub fn config_set(&self, key: &str, value: ConfigValue) -> Result<(), ConfigError> {
        let host = self.current_host();
        let mut cfg = host.default_config();
        let mut updated_decode = true;
        match (key, value) {
            ("tiger.input_scheme", ConfigValue::Str { v }) => {
                let Some(scheme) = InputScheme::parse(&v) else {
                    return Err(ConfigError::rejected(format!("不支持的输入方案：{v}")));
                };
                if !host.engine().has_scheme(scheme) {
                    return Err(ConfigError::rejected(format!("输入方案不可用：{}", scheme.as_str())));
                }
                cfg.input_scheme = scheme;
            }
            ("input.s2t" | "tiger.traditional_output", ConfigValue::Bool { v }) => {
                cfg.traditional_output = v;
            }
            ("input.chinese_punctuation" | "tiger.smart_punctuation", ConfigValue::Bool { v }) => {
                cfg.smart_punctuation = v;
            }
            ("tiger.pangu_spacing", ConfigValue::Bool { v }) => {
                cfg.pangu_spacing = v;
            }
            ("tiger.enable_user_learning", ConfigValue::Bool { v }) => {
                cfg.enable_user_learning = v;
            }
            ("tiger.enable_fast_phrases", ConfigValue::Bool { v }) => {
                cfg.enable_fast_phrases = v;
            }
            ("tiger.quick_symbol_auto_commit", ConfigValue::Bool { v }) => {
                cfg.quick_symbol_auto_commit = v;
            }
            ("tiger.enable_smart_amend", ConfigValue::Bool { v }) => {
                cfg.enable_smart_amend = v;
            }
            ("tiger.enable_suspect_underline", ConfigValue::Bool { v }) => {
                cfg.enable_suspect_underline = v;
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
            let is_global = p.code.starts_with('/') || p.code.starts_with(';');
            let display_code = match filter_scheme {
                Some(InputScheme::MohuZrm) => {
                    if let Some(stripped) = p.code.strip_prefix(MOHU_ZRM_CODE_PREFIX) {
                        stripped.to_string()
                    } else if is_global {
                        p.code.clone()
                    } else {
                        continue;
                    }
                }
                Some(InputScheme::Tiger) => {
                    if p.code.starts_with(MOHU_ZRM_CODE_PREFIX) {
                        continue;
                    }
                    p.code.clone()
                }
                None => p.code.clone(),
            };
            if q.is_empty() || display_code.contains(q) || p.content.contains(q) {
                all.push(UserWordInfo {
                    code: display_code,
                    text: p.content,
                    weight: p.sort_order,
                });
            }
        }
        for h in summary.top_habits {
            let display_code = match filter_scheme {
                Some(InputScheme::MohuZrm) => {
                    let Some(stripped) = h.raw_code.strip_prefix(MOHU_ZRM_CODE_PREFIX) else {
                        continue;
                    };
                    stripped.to_string()
                }
                Some(InputScheme::Tiger) => {
                    if h.raw_code.starts_with(MOHU_ZRM_CODE_PREFIX) {
                        continue;
                    }
                    h.raw_code.clone()
                }
                None => h.raw_code.clone(),
            };
            if q.is_empty() || display_code.contains(q) || h.surface.contains(q) {
                all.push(UserWordInfo {
                    code: display_code,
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
        let is_global_or_prefixed = code.starts_with('/')
            || code.starts_with(';')
            || code.starts_with(MOHU_ZRM_CODE_PREFIX);
        let mut removed = false;
        for p in summary.custom_phrases {
            let code_matches = match target_scheme {
                Some(InputScheme::MohuZrm) => {
                    p.code.strip_prefix(MOHU_ZRM_CODE_PREFIX) == Some(code)
                        || (is_global_or_prefixed && p.code == code)
                }
                Some(InputScheme::Tiger) => {
                    !p.code.starts_with(MOHU_ZRM_CODE_PREFIX) && p.code == code
                }
                None => p.code == code,
            };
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

struct MobileOverrideTarget {
    raw_text: String,
    surface: String,
    canon_surface: String,
    bare_code: Option<String>,
    is_full_dual: bool,
    mode: InputMode,
    in_amend: bool,
    has_multiple_candidates: bool,
}

impl MobileOverrideTarget {
    fn from_snapshot(snap: &SessionSnapshot, cand: &CandidateView, total_cands: usize) -> Self {
        let in_amend = is_in_amend_mode(snap);
        let raw_text = cand.text.clone();
        let surface = raw_text.trim().to_string();
        let canon_surface = tiger_core::filter::traditional_to_simplified(&surface);
        let surface_ok = !canon_surface.is_empty() && canon_surface.chars().count() <= 64;
        let (bare_code, is_full_dual) = if !in_amend && snap.mode == InputMode::DualTrack && surface_ok {
            if cand.consumed_keys == snap.active_key_count && snap.active_key_count > 0 {
                let raw = snap.raw_display.trim();
                if (1..=24).contains(&raw.len()) && raw.bytes().all(|b| b.is_ascii_lowercase()) {
                    (Some(raw.to_string()), true)
                } else {
                    (None, false)
                }
            } else if cand.consumed_keys > 0
                && cand.consumed_keys < snap.active_key_count
                && !cand.spans.is_empty()
                && !cand.spans.iter().any(|sp| {
                    matches!(
                        sp.kind,
                        SpanKind::PinyinLookup
                            | SpanKind::QuickSymbol
                            | SpanKind::EngVerbatim
                            | SpanKind::EngCap
                            | SpanKind::IncompleteTail
                    )
                })
            {
                let joined: String = cand.spans.iter().map(|sp| sp.raw_code.trim()).collect();
                if joined.len() == cand.consumed_keys
                    && (1..=24).contains(&joined.len())
                    && joined.bytes().all(|b| b.is_ascii_lowercase())
                {
                    (Some(joined), false)
                } else {
                    (None, false)
                }
            } else {
                (None, false)
            }
        } else {
            (None, false)
        };
        Self {
            raw_text,
            surface,
            canon_surface,
            bare_code,
            is_full_dual,
            mode: snap.mode,
            in_amend,
            has_multiple_candidates: total_cands > 1,
        }
    }

    fn is_mohu_multichar(&self, scheme: InputScheme) -> bool {
        scheme == InputScheme::MohuZrm
            && !self.in_amend
            && self.mode == InputMode::DualTrack
            && !self.canon_surface.is_empty()
            && self.canon_surface.chars().count() >= 2
            && self.canon_surface.chars().count() <= 64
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
        tiger_types::PreeditFocusKind::SoftSuspect => PreeditFocusKind::SoftSuspect,
        tiger_types::PreeditFocusKind::LockedSolid => PreeditFocusKind::LockedSolid,
        tiger_types::PreeditFocusKind::AmendPreview => PreeditFocusKind::AmendPreview,
        tiger_types::PreeditFocusKind::Pinned => PreeditFocusKind::Pinned,
    }
}

fn map_amend_phase(phase: tiger_types::AmendPhase) -> AmendPhase {
    match phase {
        tiger_types::AmendPhase::Normal => AmendPhase::Normal,
        tiger_types::AmendPhase::SlotEmpty => AmendPhase::SlotEmpty,
        tiger_types::AmendPhase::CapsuleAux1 => AmendPhase::CapsuleAux1,
        tiger_types::AmendPhase::CapsuleAux2Hold => AmendPhase::CapsuleAux2Hold,
        tiger_types::AmendPhase::LockedFocus => AmendPhase::LockedFocus,
    }
}

fn is_single_cjk_char(s: &str) -> bool {
    let mut chars = s.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => is_cjk(c),
        _ => false,
    }
}

fn has_editable_cjk_span(snap: &SessionSnapshot) -> bool {
    if !snap.config.enable_smart_amend || snap.mode != InputMode::DualTrack {
        return false;
    }
    if is_in_amend_mode(snap) {
        return true;
    }
    let Some(top1) = snap.candidates.first() else {
        return false;
    };
    let direct_cjk = top1.spans.iter().any(|sp| {
        matches!(
            sp.kind,
            SpanKind::Primary2
                | SpanKind::Stem2
                | SpanKind::Primary3
                | SpanKind::Primary4
                | SpanKind::Redundant3
                | SpanKind::Redundant4
        ) && (2..=4).contains(&sp.raw_code.len())
            && sp.raw_code.bytes().all(|b| b.is_ascii_lowercase())
            && is_single_cjk_char(&sp.surface)
    });
    if direct_cjk {
        return true;
    }
    top1.spans.iter().any(|sp| sp.kind == SpanKind::FastPhrase)
        && snap.active_key_count >= 2
        && snap.raw_display.bytes().all(|b| b.is_ascii_lowercase())
}

fn extract_normal_surfaces(snap: &SessionSnapshot) -> Vec<String> {
    snap.candidates
        .first()
        .map(|c| c.spans.iter().map(|sp| sp.surface.clone()).collect())
        .unwrap_or_default()
}

fn extract_span_surfaces(snap: &SessionSnapshot, fallback_normal: &[String]) -> Vec<String> {
    let phase = snap
        .amend_ui
        .as_ref()
        .map_or(tiger_types::AmendPhase::Normal, |u| u.phase);
    match phase {
        tiger_types::AmendPhase::Normal
        | tiger_types::AmendPhase::CapsuleAux1
        | tiger_types::AmendPhase::CapsuleAux2Hold => {
            let live = extract_normal_surfaces(snap);
            if !live.is_empty() {
                live
            } else {
                fallback_normal.to_vec()
            }
        }
        tiger_types::AmendPhase::SlotEmpty | tiger_types::AmendPhase::LockedFocus => {
            let mut out = fallback_normal.to_vec();
            if let Some(ui) = snap.amend_ui.as_ref()
                && !ui.aux_keys.is_empty()
                && let (Some(fidx), Some(top_ch)) = (ui.focus_span_index, snap.candidates.first())
            {
                if fidx >= out.len() {
                    out.resize(fidx + 1, String::new());
                }
                out[fidx] = top_ch.text.clone();
            }
            out
        }
    }
}

fn map_preedit_segments(snap: &SessionSnapshot, surfaces: &[String]) -> Vec<PreeditSegmentInfo> {
    snap.preedit_segments
        .iter()
        .map(|seg| {
            let surface = seg
                .span_index
                .and_then(|idx| surfaces.get(idx))
                .cloned()
                .unwrap_or_default();
            PreeditSegmentInfo {
                display: seg.display.clone(),
                surface,
                suspect_level: seg.suspect_level,
                focus_kind: map_focus_kind(seg.focus_kind),
                span_index: seg.span_index.map(|i| i as u32),
            }
        })
        .collect()
}

fn map_amend_ui(snap: &SessionSnapshot) -> AmendUiInfo {
    let can_amend = has_editable_cjk_span(snap);
    if let Some(ui) = &snap.amend_ui {
        AmendUiInfo {
            phase: map_amend_phase(ui.phase),
            aux_keys: ui.aux_keys.clone(),
            focus_span_index: ui.focus_span_index.map(|i| i as u32),
            pinned_count: ui.pinned_count as u32,
            warning: ui.warning.clone(),
            digit_pins_only: ui.digit_pins_only,
            can_amend,
        }
    } else {
        AmendUiInfo {
            phase: AmendPhase::Normal,
            aux_keys: String::new(),
            focus_span_index: None,
            pinned_count: 0,
            warning: None,
            digit_pins_only: false,
            can_amend,
        }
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
    surfaces: &[String],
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
        preedit_segments: map_preedit_segments(snap, surfaces),
        amend_ui: map_amend_ui(snap),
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

fn is_idle_trigger_char(ch: char) -> bool {
    matches!(
        ch,
        'a'..='z'
            | 'A'..='Z'
            | '\''
            | ';'
            | '`'
            | '/'
            | '\\'
            | '^'
            | '_'
            | '$'
            | '~'
            | ','
            | '.'
            | '?'
            | '!'
            | ':'
            | '"'
            | '('
            | ')'
            | '['
            | ']'
            | '<'
            | '>'
    )
}

fn vk_to_ascii(vk: u32, shift: bool) -> Option<char> {
    if (keymap::VK_A..=keymap::VK_Z).contains(&vk) {
        let base = (b'a' + (vk - keymap::VK_A) as u8) as char;
        return Some(if shift {
            base.to_ascii_uppercase()
        } else {
            base
        });
    }
    if (keymap::VK_0..=keymap::VK_9).contains(&vk) {
        const SHIFTED: [char; 10] = [')', '!', '@', '#', '$', '%', '^', '&', '*', '('];
        let idx = (vk - keymap::VK_0) as usize;
        return Some(if shift {
            SHIFTED[idx]
        } else {
            (b'0' + idx as u8) as char
        });
    }
    let pair = match vk {
        keymap::VK_SEMICOLON => (';', ':'),
        keymap::VK_EQUAL => ('=', '+'),
        keymap::VK_COMMA => (',', '<'),
        keymap::VK_MINUS => ('-', '_'),
        keymap::VK_PERIOD => ('.', '>'),
        keymap::VK_SLASH => ('/', '?'),
        keymap::VK_BACKTICK => ('`', '~'),
        keymap::VK_LBRACKET => ('[', '{'),
        keymap::VK_BACKSLASH => ('\\', '|'),
        keymap::VK_RBRACKET => (']', '}'),
        keymap::VK_QUOTE => ('\'', '"'),
        _ => return None,
    };
    Some(if shift { pair.1 } else { pair.0 })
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
