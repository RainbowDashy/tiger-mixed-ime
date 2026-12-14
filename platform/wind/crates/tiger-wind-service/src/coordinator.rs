//! `TigerCoordinator`: implements `wind_bridge::handler::MessageHandler` backed by
//! `tiger_core::AsyncEngineHost` and drives `wind-ui` via `UiCommand`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, Weak};

use serde::{Deserialize, Serialize};
use tiger_core::AsyncEngineHost;
use tiger_types::{InputMode, KeyAction as TigerKeyAction, SessionSnapshot};
use tracing::{debug, info, warn};
use wind_bridge::handler::{
    CaretData, CommitRequestData, CommitResultData, FocusData, FocusLostReason,
    KeyAction as BridgeKeyAction, KeyEventData, MessageHandler, ModeSwitchSource,
    StatusUpdateData,
};
use wind_bridge::push::PushServer;
use wind_ipc::codec::{
    MenuNode, encode_commit_text, encode_menu_show, encode_state_push, encode_sync_config,
    encode_update_composition,
};
#[cfg(windows)]
use wind_ipc::codec::{encode_activation_status_push, encode_refresh_icon};
use wind_ipc::protocol::{
    CONFIG_KEY_LANGBAR_TOOLTIP, EVENT_KEY_DOWN, EVENT_KEY_UP, MOD_LSHIFT, MOD_RSHIFT, MOD_SHIFT,
    MOD_SHORTCUT, TOGGLE_CAPSLOCK, calc_key_hash, menu_pointer, menu_target,
};
use wind_keys::keymap;
#[cfg(any(windows, test))]
use wind_ui::langbar_icon::{IconSpec, PunctBadge};
use wind_ui_types::candidate::{CandidateItem, TooltipDoc};
use wind_ui_types::menu::{
    CandidateOp, MenuAnchor, MenuCmd, MenuItemSpec, MenuKind, MenuPointerEvent, ToolbarAction,
};
use wind_ui_types::styled::StyledText;
use wind_ui_types::toast::{ToastKind, ToastPosition};
use wind_ui_types::toolbar::ToolbarState;
use wind_ui_types::{HOVER_PAGE_NEXT, HOVER_PAGE_PREV, UiCommand, UiEvent};

use crate::key_map::{
    MappedKey, is_bare_modifier_or_function_vk, map_key_down, passthrough_char_for, vk_to_ascii,
};

const MENU_ID_TOGGLE_MODE: i32 = 1001;
const MENU_ID_TOGGLE_TRADITIONAL: i32 = 1002;
const MENU_ID_TOGGLE_VERTICAL: i32 = 1003;
const MENU_ID_RELOAD_ENGINE: i32 = 1004;
const MENU_ID_OPEN_DATA_DIR: i32 = 1005;
const MENU_ID_RESTART: i32 = 1006;
const MENU_ID_THEME_BASE: i32 = 1100;
const MENU_ID_PACK_BASE: i32 = 1200;

const CUSTOM_SCHEMA_TOGGLE_VERTICAL: usize = 1;
const CUSTOM_SCHEMA_PACK_OFFSET: usize = 100;

const UI_PREFS_FILE: &str = "ui.json";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct UiPrefs {
    #[serde(default = "default_theme_name")]
    theme: String,
    #[serde(default)]
    vertical_layout: bool,
}

fn default_theme_name() -> String {
    "default".to_string()
}

impl Default for UiPrefs {
    fn default() -> Self {
        Self {
            theme: default_theme_name(),
            vertical_layout: false,
        }
    }
}

fn load_ui_prefs(user_dir: &Path) -> UiPrefs {
    let path = user_dir.join(UI_PREFS_FILE);
    match std::fs::read_to_string(&path) {
        Ok(raw) => match serde_json::from_str::<UiPrefs>(&raw) {
            Ok(prefs) => prefs,
            Err(e) => {
                warn!("Invalid {}: {e}; using defaults", path.display());
                UiPrefs::default()
            }
        },
        Err(_) => UiPrefs::default(),
    }
}

fn save_ui_prefs(user_dir: &Path, prefs: &UiPrefs) {
    if let Err(e) = std::fs::create_dir_all(user_dir) {
        warn!("Failed to create {}: {e}", user_dir.display());
        return;
    }
    let path = user_dir.join(UI_PREFS_FILE);
    let tmp = user_dir.join(format!("{UI_PREFS_FILE}.tmp"));
    match serde_json::to_string_pretty(prefs) {
        Ok(json) => {
            if let Err(e) = std::fs::write(&tmp, json) {
                warn!("Failed to write {}: {e}", tmp.display());
                return;
            }
            if let Err(e) = std::fs::rename(&tmp, &path) {
                warn!("Failed to persist {}: {e}", path.display());
                let _ = std::fs::remove_file(&tmp);
            }
        }
        Err(e) => warn!("Failed to serialize ui prefs: {e}"),
    }
}

const BUILTIN_THEMES: &[(&str, &str)] = &[
    ("default", "默认蓝"),
    ("amber", "琥珀暖"),
    ("jade", "翡翠绿"),
    ("msime", "现代简白"),
    ("violet", "紫罗兰"),
];

/// Sends `UiCommand` to the UI thread and wakes it when required (Windows LayeredWindow).
#[derive(Clone)]
pub struct UiSender {
    tx: Sender<UiCommand>,
    wake: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl UiSender {
    pub fn new(tx: Sender<UiCommand>, wake: Option<Arc<dyn Fn() + Send + Sync>>) -> Self {
        Self { tx, wake }
    }

    pub fn send(&self, cmd: UiCommand) {
        let _ = self.tx.send(cmd);
        if let Some(w) = &self.wake {
            w();
        }
    }
}

const INPUT_SCOPE_PASSWORD_BIT: u64 = 1u64 << 31;

struct CoordState {
    chinese_mode: bool,
    input_blocked: bool,
    caps_lock: bool,
    vertical_layout: bool,
    theme_name: String,
    persisted_theme: String,
    is_dark: bool,
    active_client: u64,
    active_session_id: u64,
    client_sessions: HashMap<u64, u64>,
    last_snapshot: Option<SessionSnapshot>,
    last_revision: u64,
    selected: usize,
    hover: i32,
    caret_x: i32,
    caret_y: i32,
    caret_height: i32,
    caret_valid: bool,
    recent_commit_chars: usize,
    shift_down_pending: bool,
    shift_interrupted: bool,
    menu_open: bool,
    menu_candidate_target: Option<usize>,
    host_inline_preedit: bool,
}

pub struct TigerCoordinator {
    host: Arc<AsyncEngineHost>,
    push_server: Arc<PushServer>,
    ui_tx: UiSender,
    user_dir: PathBuf,
    theme_dirs: Vec<PathBuf>,
    restart_tx: Option<Sender<()>>,
    state: Mutex<CoordState>,
    #[cfg(windows)]
    icon_publisher: Mutex<Option<wind_ui::langbar_icon::LangBarIconPublisher>>,
    #[cfg(windows)]
    host_render: Mutex<Option<Arc<wind_bridge::host_render_windows::HostRenderManager>>>,
}

impl TigerCoordinator {
    pub fn new(
        host: Arc<AsyncEngineHost>,
        push_server: Arc<PushServer>,
        ui_tx: UiSender,
        user_dir: PathBuf,
        theme_dirs: Vec<PathBuf>,
        theme_override: Option<String>,
        is_dark: bool,
        restart_tx: Option<Sender<()>>,
    ) -> Arc<Self> {
        let prefs = load_ui_prefs(&user_dir);
        let persisted_theme = prefs.theme.clone();
        let theme_name = theme_override.unwrap_or(prefs.theme);
        let vertical_layout = prefs.vertical_layout;
        let default_session = host.create_session_default();
        #[cfg(windows)]
        let icon_publisher = match wind_ui::langbar_icon::LangBarIconPublisher::new(
            push_server.suffix(),
            wind_ui::langbar_icon::BadgeStyle::None,
        ) {
            Ok(publisher) => {
                info!(
                    shm = %publisher.shm_name(),
                    "Windows language-bar icon SHM initialized"
                );
                Some(publisher)
            }
            Err(e) => {
                warn!("Failed to initialize Windows language-bar icon SHM: {e}");
                None
            }
        };
        let coord = Arc::new(Self {
            host,
            push_server,
            ui_tx,
            user_dir,
            theme_dirs,
            restart_tx,
            state: Mutex::new(CoordState {
                chinese_mode: true,
                input_blocked: false,
                caps_lock: false,
                vertical_layout,
                theme_name,
                persisted_theme,
                is_dark,
                active_client: 0,
                active_session_id: default_session,
                client_sessions: HashMap::new(),
                last_snapshot: None,
                last_revision: 0,
                selected: 0,
                hover: -1,
                caret_x: 0,
                caret_y: 0,
                caret_height: 24,
                caret_valid: false,
                recent_commit_chars: 0,
                shift_down_pending: false,
                shift_interrupted: false,
                menu_open: false,
                menu_candidate_target: None,
                host_inline_preedit: true,
            }),
            #[cfg(windows)]
            icon_publisher: Mutex::new(icon_publisher),
            #[cfg(windows)]
            host_render: Mutex::new(None),
        });

        // Wire Stage-2 async neural refinement push into wind-ui.
        let weak: Weak<Self> = Arc::downgrade(&coord);
        coord
            .host
            .set_refined_callback(Some(Arc::new(move |session_id, revision| {
                if let Some(c) = weak.upgrade() {
                    c.on_neural_refined(session_id, revision);
                }
            })));

        coord.apply_current_theme();
        coord.ui_tx.send(UiCommand::SetCandidateLayout {
            vertical: vertical_layout,
            rotated: false,
            upright: false,
        });
        coord.ui_tx.send(UiCommand::SetPreeditEmbedded(false));
        {
            let st = coord.lock_state();
            coord.broadcast_state(&st);
        }
        coord
    }

    #[cfg(windows)]
    pub fn set_host_render(
        &self,
        mgr: Arc<wind_bridge::host_render_windows::HostRenderManager>,
    ) {
        *self.host_render.lock().unwrap_or_else(|p| p.into_inner()) = Some(mgr);
    }

    #[cfg(windows)]
    fn host_render_avail_for_token(&self, client_token: u64) -> bool {
        let pid = (client_token >> 32) as u32;
        if pid == 0 {
            return false;
        }
        let mgr = self
            .host_render
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        mgr.is_some_and(|hr| hr.is_process_whitelisted(pid))
    }

    #[cfg(windows)]
    fn publish_langbar_icon(&self, status: &StatusUpdateData) {
        let spec = build_icon_spec(status);
        let mut guard = self.icon_publisher.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(publisher) = guard.as_mut() {
            match publisher.publish(&spec) {
                Ok(Some(seq)) => {
                    debug!(
                        seq,
                        label = %spec.label,
                        english = spec.english,
                        "Published Windows language-bar icon SHM"
                    );
                }
                Ok(None) => {}
                Err(e) => warn!("Failed to publish Windows language-bar icon SHM: {e}"),
            }
        }
    }

    #[cfg(windows)]
    fn push_activation_status_data(
        &self,
        client_token: u64,
        status: &StatusUpdateData,
        traditional: bool,
        input_blocked: bool,
    ) {
        self.publish_langbar_icon(status);
        if client_token == 0 {
            return;
        }
        let host_render_avail = self.host_render_avail_for_token(client_token);
        let tooltip = build_langbar_tooltip(status, traditional, input_blocked);
        let tip_frame = encode_sync_config(CONFIG_KEY_LANGBAR_TOOLTIP, &encode_utf16_le(&tooltip));
        self.push_server.push_to_token(client_token, &tip_frame);
        let frame = encode_activation_status_push(
            status.chinese_mode,
            status.full_width,
            status.chinese_punct,
            status.toolbar_visible,
            status.caps_lock,
            host_render_avail,
            status.soft_keyboard,
            status.soft_keyboard_keys,
            status.hotkey_session,
            &status.key_down_hotkeys,
            &status.key_up_hotkeys,
            &status.icon_label,
        );
        self.push_server.push_to_token(client_token, &frame);
    }

    /// Invoked on Windows when a new TSF push client finishes its token handshake.
    /// Sends directed `CMD_ACTIVATION_STATUS_PUSH` (with per-PID `host_render_avail` + hotkeys),
    /// tooltip text, and `CMD_REFRESH_ICON` so the taskbar indicator leaves the loading state immediately.
    #[cfg(windows)]
    pub fn on_push_client_connected(&self, client_token: u64) {
        let (status, traditional, input_blocked) = {
            let st = self.lock_state();
            (
                self.build_status(&st),
                self.host.default_config().traditional_output,
                st.input_blocked,
            )
        };
        self.push_activation_status_data(client_token, &status, traditional, input_blocked);
        self.push_server
            .push_to_token(client_token, &encode_refresh_icon());
    }

    /// Re-load and apply the currently selected wind-theme to `wind-ui`.
    pub fn apply_current_theme(&self) {
        let (theme_name, is_dark) = {
            let st = self.lock_state();
            (st.theme_name.clone(), st.is_dark)
        };
        if self.theme_dirs.is_empty() {
            return;
        }
        match wind_theme::load_resolved_dirs(&self.theme_dirs, &theme_name, is_dark)
            .or_else(|_| wind_theme::load_resolved_dirs(&self.theme_dirs, "default", is_dark))
        {
            Ok(resolved) => {
                self.ui_tx.send(UiCommand::SetTheme(Box::new(resolved)));
            }
            Err(e) => {
                warn!("Failed to load theme '{theme_name}': {e}");
            }
        }
    }

    /// Process a reverse `UiEvent` coming from `wind-ui` or macOS system theme observer.
    pub fn handle_ui_event(&self, ev: UiEvent) {
        match ev {
            UiEvent::CandidateSelect(idx) => self.handle_candidate_select(idx as i32),
            UiEvent::Page(delta) | UiEvent::PageClick(delta) => {
                let wheel = if delta > 0 { -120 } else { 120 };
                self.handle_candidate_scroll(wheel);
            }
            UiEvent::Hover(idx) => self.handle_candidate_hover(idx),
            UiEvent::SystemThemeChanged => {
                let is_dark = crate::detect_system_dark_mode();
                let changed = {
                    let mut st = self.lock_state();
                    if st.is_dark == is_dark {
                        false
                    } else {
                        st.is_dark = is_dark;
                        true
                    }
                };
                if changed {
                    info!("System theme changed: is_dark={is_dark}");
                    self.apply_current_theme();
                    #[cfg(windows)]
                    {
                        let status = {
                            let st = self.lock_state();
                            self.build_status(&st)
                        };
                        self.publish_langbar_icon(&status);
                    }
                }
                // Windows Custom theme mode tracks AppsUseLightTheme and SystemUsesLightTheme
                // independently: always notify the taskbar indicator to re-check SystemUsesLightTheme.
                #[cfg(windows)]
                self.push_server.push_to_active(&encode_refresh_icon());
            }
            UiEvent::Toolbar(action) => match action {
                ToolbarAction::ToggleMode => {
                    let _ = self.handle_toggle_mode();
                }
                ToolbarAction::ToggleS2t => self.toggle_traditional(),
                ToolbarAction::OpenSettings => self.open_data_dir(),
                _ => {}
            },
            UiEvent::RequestCandidateMenu { page_local, x, y } => {
                self.open_candidate_context_menu(page_local, x, y);
            }
            UiEvent::RequestMainMenu(anchor) | UiEvent::RequestToolbarMenu { anchor, .. } => {
                self.open_main_context_menu(anchor);
            }
            UiEvent::CandidateOp { op, page_local } => {
                if matches!(op, CandidateOp::Delete) {
                    self.forget_candidate_at(page_local);
                }
            }
            UiEvent::MenuAction(kind) => {
                let (target, cand_text) = {
                    let mut st = self.lock_state();
                    st.menu_open = false;
                    let idx = st.menu_candidate_target.take();
                    let text = idx.and_then(|i| {
                        st.last_snapshot
                            .as_ref()
                            .and_then(|s| s.candidates.get(i))
                            .map(|c| c.text.clone())
                    });
                    (idx, text)
                };
                self.ui_tx.send(UiCommand::HideMenu);
                match kind {
                    MenuKind::Copy => {
                        if let Some(text) = cand_text {
                            self.ui_tx.send(UiCommand::CopyToClipboard(text.clone()));
                            self.show_toast(&format!("已复制「{text}」"), ToastKind::Info);
                        }
                    }
                    MenuKind::Op(CandidateOp::Delete) => {
                        if let Some(idx) = target {
                            self.forget_candidate_at(idx);
                        }
                    }
                    MenuKind::Command(cmd) => match cmd {
                        MenuCmd::SchemaEnglish => {
                            let _ = self.handle_toggle_mode();
                        }
                        MenuCmd::ToggleS2t => self.toggle_traditional(),
                        MenuCmd::SchemaSelect(CUSTOM_SCHEMA_TOGGLE_VERTICAL) => {
                            self.toggle_vertical_layout();
                        }
                        MenuCmd::SchemaSelect(n) if n >= CUSTOM_SCHEMA_PACK_OFFSET => {
                            self.toggle_pack(n - CUSTOM_SCHEMA_PACK_OFFSET);
                        }
                        MenuCmd::ThemeSelect(idx) => {
                            if let Some(&(name, _)) = BUILTIN_THEMES.get(idx) {
                                self.switch_theme(name);
                            }
                        }
                        MenuCmd::ReloadConfig => self.handle_menu_action_id(MENU_ID_RELOAD_ENGINE),
                        MenuCmd::OpenConfigDir => self.open_data_dir(),
                        MenuCmd::RestartService => self.handle_menu_action_id(MENU_ID_RESTART),
                        _ => {}
                    },
                    _ => {}
                }
            }
            UiEvent::MenuClose => {
                let mut st = self.lock_state();
                self.dismiss_menu_if_open(&mut st);
            }
            _ => {}
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, CoordState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn dismiss_menu_if_open(&self, st: &mut CoordState) {
        if st.menu_open || st.menu_candidate_target.is_some() {
            st.menu_open = false;
            st.menu_candidate_target = None;
            self.ui_tx.send(UiCommand::HideMenu);
        }
    }

    fn note_idle_passthrough(&self, st: &mut CoordState, data: &KeyEventData) {
        if is_bare_modifier_or_function_vk(data.key_code) {
            return;
        }
        st.recent_commit_chars = 0;
        if let Some(ch) = passthrough_char_for(data) {
            let _ = self.host.note_passthrough_char(st.active_session_id, ch);
        }
    }

    fn ensure_session_for_client(&self, st: &mut CoordState, client_token: u64) -> u64 {
        if client_token == 0 {
            return st.active_session_id;
        }
        let prev_sid = st.active_session_id;
        let sid = if let Some(&existing) = st.client_sessions.get(&client_token)
            && self.host.has_session(existing)
        {
            existing
        } else {
            // Prune evicted sessions so the map stays bounded with AsyncEngineHost.
            st.client_sessions
                .retain(|_, &mut s| self.host.has_session(s));
            let created = self.host.create_session_default();
            st.client_sessions.insert(client_token, created);
            created
        };
        st.active_client = client_token;
        st.active_session_id = sid;
        if sid != prev_sid {
            st.last_snapshot = self.host.snapshot(sid).filter(|s| {
                !s.preedit_segments.is_empty() || !s.raw_display.is_empty()
            });
            st.last_revision = st.last_snapshot.as_ref().map_or(0, |s| s.revision);
            st.selected = 0;
            st.hover = -1;
            st.recent_commit_chars = 0;
            self.dismiss_menu_if_open(st);
            if st.last_snapshot.is_none() {
                self.ui_tx.send(UiCommand::HideCandidates);
            }
        }
        sid
    }

    fn build_status(&self, st: &CoordState) -> StatusUpdateData {
        let traditional = self.host.default_config().traditional_output;
        let icon_label = if st.chinese_mode && !st.input_blocked {
            if traditional {
                "繁".to_string()
            } else {
                "虎".to_string()
            }
        } else {
            "英".to_string()
        };
        StatusUpdateData {
            chinese_mode: st.chinese_mode && !st.input_blocked,
            full_width: false,
            chinese_punct: st.chinese_mode && !st.input_blocked,
            toolbar_visible: true,
            caps_lock: st.caps_lock,
            soft_keyboard: false,
            soft_keyboard_keys: false,
            hotkey_session: false,
            icon_label,
            key_down_hotkeys: Vec::new(),
            key_up_hotkeys: vec![
                // Physical Shift taps carry MOD_SHIFT | MOD_LSHIFT/MOD_RSHIFT in KeyEventSink.cpp.
                calc_key_hash(MOD_SHIFT | MOD_LSHIFT, keymap::VK_LSHIFT),
                calc_key_hash(MOD_SHIFT | MOD_RSHIFT, keymap::VK_RSHIFT),
                // WebView2 / Chromium / synthetic Shift events may omit side-specific modifier bits
                // or report generic VK_SHIFT (0x10).
                calc_key_hash(MOD_SHIFT, keymap::VK_LSHIFT),
                calc_key_hash(MOD_SHIFT, keymap::VK_RSHIFT),
                calc_key_hash(MOD_SHIFT, 0x10 /* VK_SHIFT */),
                // Bare VKs for legacy/modifierless fallback callers.
                keymap::VK_LSHIFT,
                keymap::VK_RSHIFT,
            ],
        }
    }

    fn broadcast_state(&self, st: &CoordState) {
        let status = self.build_status(st);
        let traditional = self.host.default_config().traditional_output;
        #[cfg(windows)]
        self.publish_langbar_icon(&status);
        let tooltip = build_langbar_tooltip(&status, traditional, st.input_blocked);
        let tip_frame = encode_sync_config(CONFIG_KEY_LANGBAR_TOOLTIP, &encode_utf16_le(&tooltip));
        self.push_server.push_to_active(&tip_frame);
        let frame = encode_state_push(
            status.chinese_mode,
            status.full_width,
            status.chinese_punct,
            status.toolbar_visible,
            status.caps_lock,
            status.soft_keyboard,
            status.soft_keyboard_keys,
            status.hotkey_session,
            &status.icon_label,
        );
        self.push_server.push_to_active(&frame);
        self.ui_tx.send(UiCommand::UpdateToolbar(ToolbarState {
            chinese_mode: status.chinese_mode,
            icon_label: status.icon_label,
            caps_lock: status.caps_lock,
            full_width: status.full_width,
            chinese_punct: status.chinese_punct,
            s2t_enabled: traditional,
            t2s_enabled: false,
            s2t_shown: true,
            soft_keyboard_on: false,
            input_blocked: st.input_blocked,
        }));
    }

    fn has_preedit(snap: &Option<SessionSnapshot>) -> bool {
        snap.as_ref()
            .is_some_and(|s| !s.preedit_segments.is_empty() || !s.raw_display.is_empty())
    }

    fn format_preedit(snap: &SessionSnapshot) -> String {
        if !snap.preedit_segments.is_empty() {
            snap.preedit_segments
                .iter()
                .map(|seg| seg.display.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        } else {
            snap.raw_display.clone()
        }
    }

    fn mode_label_for(snap: &SessionSnapshot) -> String {
        match snap.mode {
            InputMode::ReverseLookup => "反查".to_string(),
            InputMode::QuickSymbol => "符".to_string(),
            InputMode::VerbatimSpan => "英".to_string(),
            InputMode::CapSpan => "Aa".to_string(),
            InputMode::DualTrack => {
                if snap.config.traditional_output {
                    "繁".to_string()
                } else {
                    "虎".to_string()
                }
            }
            InputMode::Idle => String::new(),
        }
    }

    fn build_candidate_items(snap: &SessionSnapshot) -> Vec<CandidateItem> {
        let empty_tip = Arc::new(TooltipDoc::default());
        snap.candidates
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let comment = c
                    .comment
                    .as_deref()
                    .map(clean_comment)
                    .unwrap_or_default();
                CandidateItem {
                    text: c.text.clone(),
                    text_styled: StyledText::default(),
                    code: String::new(),
                    label: (i + 1).to_string(),
                    tooltip: Arc::clone(&empty_tip),
                    comment: StyledText::from(comment),
                    comment_above: StyledText::default(),
                    no_index: false,
                }
            })
            .collect()
    }

    fn emit_candidates_ui(&self, st: &mut CoordState) {
        if !Self::has_preedit(&st.last_snapshot) {
            self.dismiss_menu_if_open(st);
            self.ui_tx.send(UiCommand::HideCandidates);
            return;
        }
        let Some(snap) = st.last_snapshot.as_ref() else {
            self.dismiss_menu_if_open(st);
            self.ui_tx.send(UiCommand::HideCandidates);
            return;
        };
        let preedit = Self::format_preedit(snap);
        let preedit_caret = preedit.len();
        let items = Self::build_candidate_items(snap);
        let selected = if items.is_empty() {
            0
        } else {
            st.selected.min(items.len() - 1)
        };
        let page = snap.page_index + 1;
        let total_pages = snap.total_pages.max(1);

        self.ui_tx.send(UiCommand::UpdateCandidates {
            preedit,
            preedit_caret,
            preedit_host_owned: st.host_inline_preedit,
            composing: true,
            mode_label: Self::mode_label_for(snap),
            candidates: items,
            selected,
            hover: st.hover,
            page,
            total_pages,
            grid: None,
            caret_x: st.caret_x,
            caret_y: st.caret_y,
            caret_height: st.caret_height.max(18),
            caret_valid: st.caret_valid,
            fixed: false,
            fixed_x: 0,
            fixed_y: 0,
        });
    }

    /// Callback invoked on `AsyncEngineHost`'s neural worker thread when Stage-2 finishes.
    fn on_neural_refined(&self, session_id: u64, revision: u64) {
        let mut st = self.lock_state();
        if st.active_session_id != session_id || revision < st.last_revision {
            return;
        }
        let Some(refined) = self.host.poll_refined(session_id, st.last_revision.saturating_sub(1))
        else {
            return;
        };
        if refined.revision < st.last_revision {
            return;
        }
        if !Self::has_preedit(&Some(refined.clone())) {
            return;
        }
        debug!(
            session_id,
            revision = refined.revision,
            top1 = refined.candidates.first().map(|c| c.text.as_str()).unwrap_or(""),
            "Stage-2 async neural refinement applied"
        );
        let prev_selected_text = if st.selected > 0 {
            st.last_snapshot
                .as_ref()
                .and_then(|s| s.candidates.get(st.selected))
                .map(|c| c.text.clone())
        } else {
            None
        };
        let old_preedit = st.last_snapshot.as_ref().map(Self::format_preedit);
        let new_preedit = Self::format_preedit(&refined);
        st.last_revision = refined.revision;
        if let Some(sel_text) = prev_selected_text {
            st.selected = refined
                .candidates
                .iter()
                .position(|c| c.text == sel_text)
                .unwrap_or(0);
        } else if st.selected >= refined.candidates.len() {
            st.selected = 0;
        }
        st.last_snapshot = Some(refined);
        if st.host_inline_preedit && old_preedit.as_deref() != Some(new_preedit.as_str()) {
            let caret_utf16 = new_preedit.encode_utf16().count() as u32;
            let frame = encode_update_composition(&new_preedit, caret_utf16);
            self.push_server.push_to_active(&frame);
        }
        self.emit_candidates_ui(&mut st);
    }

    fn apply_snapshot_to_bridge_action(
        &self,
        st: &mut CoordState,
        had_preedit: bool,
        snap: SessionSnapshot,
    ) -> BridgeKeyAction {
        let committed = snap.committed.clone().filter(|t| !t.is_empty());
        let has_new_preedit = !snap.preedit_segments.is_empty() || !snap.raw_display.is_empty();
        let new_comp = has_new_preedit.then(|| Self::format_preedit(&snap));

        st.last_revision = snap.revision;
        st.last_snapshot = Some(snap);
        st.selected = 0;
        st.hover = -1;
        if let Some(ref text) = committed {
            st.recent_commit_chars = text.chars().count();
        }

        self.emit_candidates_ui(st);

        if let Some(text) = committed {
            let has_comp = new_comp.is_some();
            return BridgeKeyAction::InsertText {
                text,
                new_composition: new_comp,
                mode_changed: false,
                chinese_mode: st.chinese_mode,
                has_new_composition: has_comp,
            };
        }

        if let Some(comp) = new_comp {
            let caret_utf16 = comp.encode_utf16().count() as u32;
            return BridgeKeyAction::UpdateComposition {
                text: comp,
                caret_pos: caret_utf16,
            };
        }

        if had_preedit {
            BridgeKeyAction::ClearComposition
        } else {
            BridgeKeyAction::PassThrough
        }
    }

    fn refresh_active_candidates(&self) {
        let mut st = self.lock_state();
        if !Self::has_preedit(&st.last_snapshot) {
            return;
        }
        let sid = st.active_session_id;
        if let Some(snap) = self.host.snapshot(sid) {
            st.last_revision = snap.revision;
            if st.selected >= snap.candidates.len() {
                st.selected = 0;
            }
            st.last_snapshot = Some(snap);
            self.emit_candidates_ui(&mut st);
        }
    }

    fn forget_candidate_at(&self, page_local: usize) {
        let text = {
            let st = self.lock_state();
            st.last_snapshot
                .as_ref()
                .and_then(|s| s.candidates.get(page_local))
                .map(|c| c.text.clone())
        };
        let Some(query) = text else { return };
        match self.host.engine().forget_user_habit(&query) {
            Ok(deleted) => {
                self.refresh_active_candidates();
                self.show_toast(
                    &format!("已遗忘「{query}」习惯 ({deleted} 条)"),
                    ToastKind::Info,
                );
            }
            Err(e) => {
                warn!("forget_user_habit failed: {e}");
            }
        }
    }

    fn show_toast(&self, text: &str, kind: ToastKind) {
        self.ui_tx.send(UiCommand::ShowToast {
            text: text.to_string(),
            position: ToastPosition::BottomRight,
            kind,
            duration_ms: 2200,
            accent: None,
        });
    }

    fn switch_theme(&self, name: &str) {
        let prefs = {
            let mut st = self.lock_state();
            st.theme_name = name.to_string();
            st.persisted_theme = name.to_string();
            UiPrefs {
                theme: st.persisted_theme.clone(),
                vertical_layout: st.vertical_layout,
            }
        };
        save_ui_prefs(&self.user_dir, &prefs);
        self.apply_current_theme();
        self.show_toast(&format!("已切换主题：{name}"), ToastKind::Info);
    }

    fn toggle_traditional(&self) {
        let mut cfg = self.host.default_config();
        cfg.traditional_output = !cfg.traditional_output;
        let enabled = cfg.traditional_output;
        if let Err(e) = self.host.update_default_config(cfg) {
            warn!("Failed to toggle traditional_output: {e}");
            return;
        }
        {
            let st = self.lock_state();
            self.broadcast_state(&st);
        }
        self.refresh_active_candidates();
        self.show_toast(
            if enabled { "已切换：繁体输出" } else { "已切换：简体输出" },
            ToastKind::Info,
        );
    }

    fn toggle_vertical_layout(&self) {
        let (vertical, prefs) = {
            let mut st = self.lock_state();
            st.vertical_layout = !st.vertical_layout;
            let prefs = UiPrefs {
                theme: st.persisted_theme.clone(),
                vertical_layout: st.vertical_layout,
            };
            (st.vertical_layout, prefs)
        };
        save_ui_prefs(&self.user_dir, &prefs);
        self.ui_tx.send(UiCommand::SetCandidateLayout {
            vertical,
            rotated: false,
            upright: false,
        });
        self.show_toast(
            if vertical { "候选窗：竖排" } else { "候选窗：横排" },
            ToastKind::Info,
        );
    }

    fn toggle_pack(&self, pack_index: usize) {
        let packs = self.host.engine().list_packs();
        let Some(pack) = packs.get(pack_index) else {
            return;
        };
        let mut cfg = self.host.default_config();
        let enabled = if let Some(pos) = cfg.enabled_packs.iter().position(|id| id == &pack.id) {
            cfg.enabled_packs.remove(pos);
            false
        } else {
            cfg.enabled_packs.push(pack.id.clone());
            true
        };
        if let Err(e) = self.host.update_default_config(cfg) {
            warn!("Failed to toggle dictionary pack '{}': {e}", pack.id);
            self.show_toast(&format!("词库包切换失败: {e}"), ToastKind::Error);
            return;
        }
        self.refresh_active_candidates();
        self.show_toast(
            &format!(
                "{}词库包：{}",
                if enabled { "已启用" } else { "已关闭" },
                pack.name
            ),
            ToastKind::Info,
        );
    }

    fn open_data_dir(&self) {
        let _ = std::fs::create_dir_all(&self.user_dir);
        self.ui_tx
            .send(UiCommand::OpenPath(self.user_dir.to_string_lossy().into_owned()));
    }

    fn commit_pending_on_deactivate(&self, st: &mut CoordState) -> String {
        if !Self::has_preedit(&st.last_snapshot) {
            self.dismiss_menu_if_open(st);
            return String::new();
        }
        let sid = st.active_session_id;
        let secure = st.input_blocked;
        let action = if st.selected > 0 {
            TigerKeyAction::SelectCandidate {
                index: st.selected + 1,
            }
        } else {
            TigerKeyAction::Space
        };
        let committed = if secure {
            String::new()
        } else {
            self.host
                .process_key(sid, action, secure)
                .and_then(|s| s.committed)
                .unwrap_or_default()
        };
        let _ = self.host.reset_session(sid, false);
        st.last_snapshot = None;
        st.selected = 0;
        st.hover = -1;
        if !committed.is_empty() {
            st.recent_commit_chars = committed.chars().count();
        }
        self.dismiss_menu_if_open(st);
        self.ui_tx.send(UiCommand::HideCandidates);
        committed
    }

    fn apply_input_block_state(&self, st: &mut CoordState, blocked: bool) {
        if st.input_blocked == blocked {
            return;
        }
        st.input_blocked = blocked;
        if blocked {
            let sid = st.active_session_id;
            let _ = self.host.reset_session(sid, false);
            st.last_snapshot = None;
            st.selected = 0;
            st.hover = -1;
            st.recent_commit_chars = 0;
            self.dismiss_menu_if_open(st);
            self.ui_tx.send(UiCommand::HideCandidates);
        }
        self.broadcast_state(st);
    }

    fn build_self_drawn_main_menu(&self, st: &CoordState) -> Vec<MenuItemSpec> {
        let traditional = self.host.default_config().traditional_output;
        let chinese_mode = st.chinese_mode;
        let vertical = st.vertical_layout;
        let current_theme = st.theme_name.clone();

        let mut items = vec![
            MenuItemSpec::leaf(
                if chinese_mode {
                    "中/英切换 (当前：虎码中英混输)"
                } else {
                    "中/英切换 (当前：纯英文)"
                },
                MenuKind::Command(MenuCmd::SchemaEnglish),
                true,
                chinese_mode,
            ),
            MenuItemSpec::leaf(
                "繁体输出",
                MenuKind::Command(MenuCmd::ToggleS2t),
                true,
                traditional,
            ),
            MenuItemSpec::leaf(
                "竖排候选窗",
                MenuKind::Command(MenuCmd::SchemaSelect(CUSTOM_SCHEMA_TOGGLE_VERTICAL)),
                true,
                vertical,
            ),
            MenuItemSpec::separator(),
        ];

        let theme_children = BUILTIN_THEMES
            .iter()
            .enumerate()
            .map(|(idx, (id, label))| {
                MenuItemSpec::leaf(
                    *label,
                    MenuKind::Command(MenuCmd::ThemeSelect(idx)),
                    true,
                    *id == current_theme,
                )
            })
            .collect();
        items.push(MenuItemSpec::submenu("候选窗主题", theme_children));

        let packs = self.host.engine().list_packs();
        if !packs.is_empty() {
            let pack_children = packs
                .iter()
                .enumerate()
                .map(|(idx, p)| {
                    MenuItemSpec::leaf(
                        format!(
                            "{} ({} 英 / {} 词)",
                            p.name, p.en_word_count, p.zh_phrase_count
                        ),
                        MenuKind::Command(MenuCmd::SchemaSelect(CUSTOM_SCHEMA_PACK_OFFSET + idx)),
                        true,
                        p.enabled,
                    )
                })
                .collect();
            items.push(MenuItemSpec::submenu("扩展词库包", pack_children));
        }

        items.push(MenuItemSpec::separator());
        items.push(MenuItemSpec::leaf(
            "重新加载词库与模型",
            MenuKind::Command(MenuCmd::ReloadConfig),
            true,
            false,
        ));
        items.push(MenuItemSpec::leaf(
            "打开配置与数据目录",
            MenuKind::Command(MenuCmd::OpenConfigDir),
            true,
            false,
        ));
        items.push(MenuItemSpec::leaf(
            "重启服务",
            MenuKind::Command(MenuCmd::RestartService),
            true,
            false,
        ));
        items
    }

    fn open_candidate_context_menu(&self, page_local: usize, x: i32, y: i32) {
        let mut st = self.lock_state();
        let cand_text = st
            .last_snapshot
            .as_ref()
            .and_then(|s| s.candidates.get(page_local))
            .map(|c| c.text.clone());
        let copy_label = cand_text
            .as_deref()
            .map(|t| format!("复制「{t}」"))
            .unwrap_or_else(|| "复制候选".into());
        let forget_label = cand_text
            .as_deref()
            .map(|t| format!("忘记「{t}」习惯"))
            .unwrap_or_else(|| "忘记此词习惯".into());
        st.menu_open = true;
        st.menu_candidate_target = Some(page_local);
        drop(st);
        self.ui_tx.send(UiCommand::ShowCandidateMenu {
            items: vec![
                MenuItemSpec::leaf(copy_label, MenuKind::Copy, true, false),
                MenuItemSpec::leaf(
                    forget_label,
                    MenuKind::Op(CandidateOp::Delete),
                    true,
                    false,
                ),
            ],
            anchor: MenuAnchor::at_point(x, y),
        });
    }

    fn open_main_context_menu(&self, anchor: MenuAnchor) {
        let mut st = self.lock_state();
        let items = self.build_self_drawn_main_menu(&st);
        st.menu_open = true;
        st.menu_candidate_target = None;
        drop(st);
        self.ui_tx.send(UiCommand::ShowCandidateMenu { items, anchor });
    }
}

impl MessageHandler for TigerCoordinator {
    fn handle_key_event(&self, data: &KeyEventData) -> BridgeKeyAction {
        let mut st = self.lock_state();

        let caps_now = (data.toggles & TOGGLE_CAPSLOCK) != 0;
        if st.caps_lock != caps_now {
            st.caps_lock = caps_now;
            self.broadcast_state(&st);
        }

        // Password / secure-input / disabled contexts must always pass raw keys straight through.
        if st.input_blocked {
            return BridgeKeyAction::PassThrough;
        }

        // Handle Shift tap to toggle Chinese / English mode.
        // Note: macOS (`wind_macos`) and Windows (`wind_tsf`) detect solitary Shift taps
        // client-side and send ONLY `EVENT_KEY_UP` (no `EVENT_KEY_DOWN`).
        if data.event_type == EVENT_KEY_UP {
            let was_interrupted = st.shift_interrupted;
            st.shift_down_pending = false;
            st.shift_interrupted = false;
            if matches!(data.key_code, keymap::VK_LSHIFT | keymap::VK_RSHIFT)
                && !was_interrupted
                && (data.modifiers & MOD_SHORTCUT) == 0
            {
                let had_preedit = Self::has_preedit(&st.last_snapshot);
                let committed = self.commit_pending_on_deactivate(&mut st);
                st.chinese_mode = !st.chinese_mode;
                self.broadcast_state(&st);
                if !committed.is_empty() {
                    return BridgeKeyAction::InsertText {
                        text: committed,
                        new_composition: None,
                        mode_changed: true,
                        chinese_mode: st.chinese_mode,
                        has_new_composition: false,
                    };
                }
                if had_preedit {
                    return BridgeKeyAction::ClearComposition;
                }
                return BridgeKeyAction::StatusUpdate(self.build_status(&st));
            }
            return BridgeKeyAction::PassThrough;
        }

        if data.event_type != EVENT_KEY_DOWN {
            return BridgeKeyAction::PassThrough;
        }

        if matches!(data.key_code, keymap::VK_LSHIFT | keymap::VK_RSHIFT) {
            st.shift_down_pending = true;
            st.shift_interrupted = (data.modifiers & MOD_SHORTCUT) != 0;
            return BridgeKeyAction::PassThrough;
        }
        if st.shift_down_pending {
            st.shift_interrupted = true;
        }

        // Route keyboard navigation or guaranteed dismissal when a self-drawn popup menu is open,
        // ensuring full-screen MenuCatcherPanel overlays on macOS can never get stranded.
        if st.menu_open && !is_bare_modifier_or_function_vk(data.key_code) {
            match data.key_code {
                keymap::VK_ESCAPE => {
                    self.dismiss_menu_if_open(&mut st);
                    return BridgeKeyAction::Consumed;
                }
                keymap::VK_UP | keymap::VK_DOWN | keymap::VK_LEFT | keymap::VK_RIGHT
                | keymap::VK_RETURN => {
                    self.ui_tx.send(UiCommand::MenuKey(data.key_code));
                    return BridgeKeyAction::Consumed;
                }
                _ => {
                    self.dismiss_menu_if_open(&mut st);
                }
            }
        }

        if !st.chinese_mode {
            self.note_idle_passthrough(&mut st, data);
            return BridgeKeyAction::PassThrough;
        }

        let had_preedit = Self::has_preedit(&st.last_snapshot);
        let mode = st
            .last_snapshot
            .as_ref()
            .map_or(InputMode::Idle, |s| s.mode);

        // Idle Backspace notifies engine for multi-char undo-commit / negative-feedback retype
        // bookkeeping across all characters of the most recent commit without consuming the key.
        if !had_preedit && data.key_code == keymap::VK_BACK {
            if st.recent_commit_chars > 0 {
                let sid = st.active_session_id;
                let _ = self
                    .host
                    .process_key_fast(sid, TigerKeyAction::Backspace, st.input_blocked);
                st.recent_commit_chars -= 1;
            }
            return BridgeKeyAction::PassThrough;
        }

        // Reconcile preceding character from host tracker for post-digit / post-identifier
        // half-width exemptions (`3.14`, `12:30`, `foo_bar`) WITHOUT clobbering `committed_history`,
        // `Cache-LM`, `SmartPunctuator` quote parity, or `pending_retype`.
        if !had_preedit
            && data.prev_char != 0
            && let Some(prev) = char::from_u32(u32::from(data.prev_char))
        {
            let _ = self.host.note_host_prev_char(st.active_session_id, prev);
        }

        match map_key_down(data, had_preedit, mode, st.selected) {
            MappedKey::PassThrough => {
                if !had_preedit {
                    self.note_idle_passthrough(&mut st, data);
                }
                BridgeKeyAction::PassThrough
            }
            MappedKey::CommitAndPassThrough => {
                let committed = self.commit_pending_on_deactivate(&mut st);
                if !committed.is_empty() {
                    BridgeKeyAction::InsertText {
                        text: committed,
                        new_composition: None,
                        mode_changed: false,
                        chinese_mode: st.chinese_mode,
                        has_new_composition: false,
                    }
                } else {
                    BridgeKeyAction::ClearComposition
                }
            }
            MappedKey::MoveHighlight(delta) => {
                let (count, cur_page) = st
                    .last_snapshot
                    .as_ref()
                    .map_or((0, 0), |s| (s.candidates.len(), s.page_index));
                if count == 0 {
                    return BridgeKeyAction::Consumed;
                }
                if delta > 0 {
                    if st.selected + 1 < count {
                        st.selected += 1;
                        self.emit_candidates_ui(&mut st);
                    } else {
                        let sid = st.active_session_id;
                        if let Some(snap) = self.host.process_key_fast(
                            sid,
                            TigerKeyAction::PageNext,
                            st.input_blocked,
                        ) && snap.page_index != cur_page
                        {
                            st.last_revision = snap.revision;
                            st.last_snapshot = Some(snap);
                            st.selected = 0;
                            self.emit_candidates_ui(&mut st);
                        }
                    }
                } else if st.selected > 0 {
                    st.selected -= 1;
                    self.emit_candidates_ui(&mut st);
                } else {
                    let sid = st.active_session_id;
                    if let Some(snap) = self.host.process_key_fast(
                        sid,
                        TigerKeyAction::PagePrev,
                        st.input_blocked,
                    ) && snap.page_index != cur_page
                    {
                        let last_idx = snap.candidates.len().saturating_sub(1);
                        st.last_revision = snap.revision;
                        st.last_snapshot = Some(snap);
                        st.selected = last_idx;
                        self.emit_candidates_ui(&mut st);
                    }
                }
                BridgeKeyAction::Consumed
            }
            MappedKey::Engine(action) => {
                let sid = st.active_session_id;
                let Some(snap) = self.host.process_key_fast(sid, action, st.input_blocked) else {
                    return BridgeKeyAction::PassThrough;
                };
                self.apply_snapshot_to_bridge_action(&mut st, had_preedit, snap)
            }
        }
    }

    fn handle_focus_gained(&self, data: &FocusData) -> Option<StatusUpdateData> {
        let (status, _traditional, _input_blocked) = {
            let mut st = self.lock_state();
            self.ensure_session_for_client(&mut st, data.client_token);
            let blocked = data.disabled || (data.input_scope_mask & INPUT_SCOPE_PASSWORD_BIT) != 0;
            self.apply_input_block_state(&mut st, blocked);
            if data.x != 0 || data.y != 0 {
                st.caret_x = data.x;
                st.caret_y = data.y;
                if data.height > 0 {
                    st.caret_height = data.height;
                }
                st.caret_valid = true;
            }
            self.push_server.note_focus_gained(data.client_token);
            #[cfg(windows)]
            self.push_server.set_active_token(data.client_token);
            self.broadcast_state(&st);
            (
                self.build_status(&st),
                self.host.default_config().traditional_output,
                st.input_blocked,
            )
        };
        #[cfg(windows)]
        self.push_activation_status_data(data.client_token, &status, _traditional, _input_blocked);
        Some(status)
    }

    fn handle_input_state_report(&self, pid: u32, disabled: bool, _reason: u8, mask: u64) {
        let mut st = self.lock_state();
        let active_pid = (st.active_client >> 32) as u32;
        if pid != 0 && active_pid != 0 && pid != active_pid {
            return;
        }
        let blocked = disabled || (mask & INPUT_SCOPE_PASSWORD_BIT) != 0;
        self.apply_input_block_state(&mut st, blocked);
    }

    fn handle_focus_lost(&self, client_token: u64, reason: FocusLostReason) {
        if matches!(reason, FocusLostReason::CtxLost) {
            return;
        }
        let mut st = self.lock_state();
        if client_token != 0 && st.active_client != 0 && client_token != st.active_client {
            return;
        }
        let sid = st.active_session_id;
        let _ = self.host.reset_session(sid, false);
        st.last_snapshot = None;
        st.selected = 0;
        st.hover = -1;
        st.recent_commit_chars = 0;
        self.dismiss_menu_if_open(&mut st);
        self.ui_tx.send(UiCommand::HideCandidates);
    }

    fn handle_ime_activated(&self, client_token: u64) -> Option<StatusUpdateData> {
        let (status, _traditional, _input_blocked) = {
            let mut st = self.lock_state();
            self.ensure_session_for_client(&mut st, client_token);
            #[cfg(windows)]
            self.push_server.set_active_token(client_token);
            self.broadcast_state(&st);
            (
                self.build_status(&st),
                self.host.default_config().traditional_output,
                st.input_blocked,
            )
        };
        #[cfg(windows)]
        self.push_activation_status_data(client_token, &status, _traditional, _input_blocked);
        Some(status)
    }

    fn handle_ime_deactivated(&self, client_token: u64) {
        let mut st = self.lock_state();
        if client_token != 0 && st.active_client != 0 && client_token != st.active_client {
            return;
        }
        let sid = st.active_session_id;
        let _ = self.host.reset_session(sid, false);
        st.last_snapshot = None;
        st.selected = 0;
        st.hover = -1;
        st.recent_commit_chars = 0;
        self.dismiss_menu_if_open(&mut st);
        self.ui_tx.send(UiCommand::HideCandidates);
    }

    fn handle_mode_notify(&self, _flags: u32) {}

    fn handle_toggle_mode(&self) -> (Option<StatusUpdateData>, String) {
        let mut st = self.lock_state();
        let committed = self.commit_pending_on_deactivate(&mut st);
        st.chinese_mode = !st.chinese_mode;
        let status = self.build_status(&st);
        self.broadcast_state(&st);
        (Some(status), committed)
    }

    fn handle_system_mode_switch(
        &self,
        chinese_mode: bool,
        _source: ModeSwitchSource,
        _ctrl_held: bool,
    ) -> (Option<StatusUpdateData>, String) {
        let mut st = self.lock_state();
        let committed = if !chinese_mode {
            self.commit_pending_on_deactivate(&mut st)
        } else {
            String::new()
        };
        st.chinese_mode = chinese_mode;
        let status = self.build_status(&st);
        self.broadcast_state(&st);
        (Some(status), committed)
    }

    fn handle_menu_command(&self, command: &str) -> Option<StatusUpdateData> {
        match command {
            "toggle_mode" => return self.handle_toggle_mode().0,
            "toggle_s2t" => self.toggle_traditional(),
            "settings" => self.open_data_dir(),
            "restart" => {
                if let Some(tx) = &self.restart_tx {
                    let _ = tx.send(());
                }
            }
            _ => debug!("Unhandled menu command: {command}"),
        }
        let st = self.lock_state();
        Some(self.build_status(&st))
    }

    fn handle_composition_terminated(&self) {
        let mut st = self.lock_state();
        let sid = st.active_session_id;
        let _ = self.host.reset_session(sid, false);
        st.last_snapshot = None;
        st.selected = 0;
        st.hover = -1;
        self.dismiss_menu_if_open(&mut st);
        self.ui_tx.send(UiCommand::HideCandidates);
    }

    fn handle_caret_update(&self, data: &CaretData) {
        let mut st = self.lock_state();
        st.caret_x = data.x;
        st.caret_y = data.y;
        if data.height > 0 {
            st.caret_height = data.height;
        }
        st.caret_valid = true;
        if Self::has_preedit(&st.last_snapshot) {
            self.emit_candidates_ui(&mut st);
        }
    }

    fn handle_focus_gained_caret(&self, data: &CaretData) {
        let mut st = self.lock_state();
        st.caret_x = data.x;
        st.caret_y = data.y;
        if data.height > 0 {
            st.caret_height = data.height;
        }
        st.caret_valid = true;
    }

    fn handle_caret_pending(&self) {}

    fn handle_caret_probe(&self, data: &CaretData) {
        self.handle_caret_update(data);
    }

    fn handle_selection_changed(&self, _prev_char: u16) {}

    fn handle_commit_request(&self, data: &CommitRequestData) -> Option<CommitResultData> {
        let mut st = self.lock_state();
        self.dismiss_menu_if_open(&mut st);
        let sid = st.active_session_id;
        let vk = data.trigger_key as u32;
        let shift = (data.modifiers & MOD_SHIFT) != 0;
        let action = match vk {
            keymap::VK_RETURN => TigerKeyAction::Enter,
            keymap::VK_ESCAPE => TigerKeyAction::Escape,
            keymap::VK_SPACE => {
                if st.selected > 0 {
                    TigerKeyAction::SelectCandidate {
                        index: st.selected + 1,
                    }
                } else {
                    TigerKeyAction::Space
                }
            }
            _ => {
                if let Some(ch) = vk_to_ascii(vk, shift, st.caps_lock) {
                    TigerKeyAction::Char { ch }
                } else if st.selected > 0 {
                    TigerKeyAction::SelectCandidate {
                        index: st.selected + 1,
                    }
                } else {
                    TigerKeyAction::Space
                }
            }
        };
        let snap = self.host.process_key(sid, action, st.input_blocked)?;
        let committed = snap.committed.clone().unwrap_or_default();
        let has_new = !snap.preedit_segments.is_empty() || !snap.raw_display.is_empty();
        let new_comp = if has_new {
            if st.host_inline_preedit {
                Self::format_preedit(&snap)
            } else {
                self.composition_placeholder().to_string()
            }
        } else {
            String::new()
        };
        st.last_revision = snap.revision;
        st.last_snapshot = Some(snap);
        st.selected = 0;
        st.hover = -1;
        if !committed.is_empty() {
            st.recent_commit_chars = committed.chars().count();
        }
        self.emit_candidates_ui(&mut st);
        Some(CommitResultData {
            barrier_seq: data.barrier_seq,
            text: committed,
            new_composition: new_comp,
            mode_changed: false,
            chinese_mode: st.chinese_mode,
        })
    }

    fn handle_candidate_select(&self, page_local_index: i32) {
        if page_local_index == -1 {
            self.handle_candidate_scroll(120);
            return;
        }
        if page_local_index == -2 {
            self.handle_candidate_scroll(-120);
            return;
        }
        if page_local_index < 0 {
            return;
        }
        let mut st = self.lock_state();
        self.dismiss_menu_if_open(&mut st);
        let sid = st.active_session_id;
        let idx_1based = (page_local_index as usize) + 1;
        let Some(snap) = self.host.process_key(
            sid,
            TigerKeyAction::SelectCandidate { index: idx_1based },
            st.input_blocked,
        ) else {
            return;
        };
        let committed = snap.committed.clone().unwrap_or_default();
        let has_new = !snap.preedit_segments.is_empty() || !snap.raw_display.is_empty();
        let new_comp = has_new.then(|| {
            if st.host_inline_preedit {
                Self::format_preedit(&snap)
            } else {
                self.composition_placeholder().to_string()
            }
        });
        st.last_revision = snap.revision;
        st.last_snapshot = Some(snap);
        st.selected = 0;
        st.hover = -1;
        if !committed.is_empty() {
            st.recent_commit_chars = committed.chars().count();
            let frame = encode_commit_text(
                &committed,
                new_comp.as_deref(),
                false,
                st.chinese_mode,
                has_new,
            );
            self.push_server.push_commit_to_active(&frame);
        }
        self.emit_candidates_ui(&mut st);
    }

    fn handle_candidate_scroll(&self, delta: i32) {
        let mut st = self.lock_state();
        if !Self::has_preedit(&st.last_snapshot) {
            return;
        }
        let sid = st.active_session_id;
        let action = if delta > 0 {
            TigerKeyAction::PagePrev
        } else {
            TigerKeyAction::PageNext
        };
        if let Some(snap) = self.host.process_key_fast(sid, action, st.input_blocked) {
            st.last_revision = snap.revision;
            st.last_snapshot = Some(snap);
            st.selected = 0;
            self.emit_candidates_ui(&mut st);
        }
    }

    fn handle_candidate_hover(&self, page_local_index: i32) {
        let mapped = match page_local_index {
            -1 => HOVER_PAGE_PREV,
            -2 => HOVER_PAGE_NEXT,
            i if i == i32::MIN || i < 0 => -1,
            i => i,
        };
        let mut st = self.lock_state();
        if st.hover == mapped || !Self::has_preedit(&st.last_snapshot) {
            return;
        }
        st.hover = mapped;
        self.emit_candidates_ui(&mut st);
    }

    fn preedit_uses_placeholder(&self) -> bool {
        !self.lock_state().host_inline_preedit
    }

    fn handle_client_disconnected(&self) {
        let mut st = self.lock_state();
        st.host_inline_preedit = true;
        self.dismiss_menu_if_open(&mut st);
    }

    fn handle_ext(&self, kind: &str, body: &[u8]) {
        match kind {
            "host.display" => {
                #[derive(Deserialize)]
                struct HostDisplayReq {
                    #[serde(default)]
                    inline_preedit: Option<bool>,
                }
                if let Ok(req) = serde_json::from_slice::<HostDisplayReq>(body) {
                    if let Some(inline_preedit) = req.inline_preedit {
                        let mut st = self.lock_state();
                        if st.host_inline_preedit != inline_preedit {
                            st.host_inline_preedit = inline_preedit;
                            if Self::has_preedit(&st.last_snapshot) {
                                self.emit_candidates_ui(&mut st);
                            }
                        }
                    }
                }
            }
            "host.surrounding_left" => {
                if let Ok(text) = std::str::from_utf8(body) {
                    let mut st = self.lock_state();
                    if !st.input_blocked && !Self::has_preedit(&st.last_snapshot) {
                        st.recent_commit_chars = 0;
                        let _ = self.host.sync_context(st.active_session_id, text);
                    }
                }
            }
            "host.reduce_motion" => {
                #[cfg(ext_presenter)]
                {
                    #[derive(Deserialize)]
                    struct ReduceMotionReq {
                        reduce: bool,
                    }
                    if let Ok(req) = serde_json::from_slice::<ReduceMotionReq>(body) {
                        wind_ui::candidate_window::set_host_reduce_motion(req.reduce);
                    }
                }
            }
            "menu.open" => {
                #[derive(Deserialize)]
                struct MenuOpenReq {
                    target: i32,
                    x: i32,
                    y: i32,
                    #[serde(default)]
                    work: Option<[i32; 4]>,
                }
                let Ok(req) = serde_json::from_slice::<MenuOpenReq>(body) else {
                    return;
                };
                if let Some([left, top, right, bottom]) = req.work {
                    self.ui_tx.send(UiCommand::SetWorkArea {
                        left,
                        top,
                        right,
                        bottom,
                    });
                }
                if req.target >= 0 {
                    self.open_candidate_context_menu(req.target as usize, req.x, req.y);
                } else if req.target == menu_target::MENU_TARGET_MAIN {
                    self.open_main_context_menu(MenuAnchor::at_point(req.x, req.y));
                }
            }
            "menu.dismiss" => {
                let mut st = self.lock_state();
                self.dismiss_menu_if_open(&mut st);
            }
            _ => debug!("Unhandled ext message kind={kind}"),
        }
    }

    fn handle_menu_pointer(&self, event: u32, button: u32, x: i32, y: i32) {
        let ev = match event {
            menu_pointer::MENU_POINTER_MOTION => MenuPointerEvent::Move,
            menu_pointer::MENU_POINTER_PRESS => match button {
                1 => MenuPointerEvent::LeftPress,
                3 => MenuPointerEvent::RightPress,
                _ => MenuPointerEvent::OtherPress,
            },
            _ => return,
        };
        self.ui_tx.send(UiCommand::MenuPointer { event: ev, x, y });
    }

    fn query_menu_encoded(&self, _simplified: bool) -> Vec<u8> {
        let st = self.lock_state();
        let traditional = self.host.default_config().traditional_output;
        let chinese_mode = st.chinese_mode;
        let vertical = st.vertical_layout;
        let current_theme = st.theme_name.clone();
        drop(st);

        let mut items = vec![
            MenuNode {
                id: MENU_ID_TOGGLE_MODE,
                separator: false,
                checked: chinese_mode,
                disabled: false,
                label: if chinese_mode {
                    "中/英切换 (当前：虎码中英混输)".into()
                } else {
                    "中/英切换 (当前：纯英文)".into()
                },
                children: Vec::new(),
            },
            MenuNode {
                id: MENU_ID_TOGGLE_TRADITIONAL,
                separator: false,
                checked: traditional,
                disabled: false,
                label: "繁体输出".into(),
                children: Vec::new(),
            },
            MenuNode {
                id: MENU_ID_TOGGLE_VERTICAL,
                separator: false,
                checked: vertical,
                disabled: false,
                label: "竖排候选窗".into(),
                children: Vec::new(),
            },
        ];

        {
            let theme_children = BUILTIN_THEMES
                .iter()
                .enumerate()
                .map(|(idx, (id, label))| MenuNode {
                    id: MENU_ID_THEME_BASE + idx as i32,
                    separator: false,
                    checked: *id == current_theme,
                    disabled: false,
                    label: (*label).to_string(),
                    children: Vec::new(),
                })
                .collect();
            items.push(MenuNode {
                id: 0,
                separator: true,
                checked: false,
                disabled: false,
                label: String::new(),
                children: Vec::new(),
            });
            items.push(MenuNode {
                id: 0,
                separator: false,
                checked: false,
                disabled: false,
                label: "候选窗主题".into(),
                children: theme_children,
            });

            let packs = self.host.engine().list_packs();
            if !packs.is_empty() {
                let pack_children = packs
                    .iter()
                    .enumerate()
                    .map(|(idx, p)| MenuNode {
                        id: MENU_ID_PACK_BASE + idx as i32,
                        separator: false,
                        checked: p.enabled,
                        disabled: false,
                        label: format!(
                            "{} ({} 英 / {} 词)",
                            p.name, p.en_word_count, p.zh_phrase_count
                        ),
                        children: Vec::new(),
                    })
                    .collect();
                items.push(MenuNode {
                    id: 0,
                    separator: false,
                    checked: false,
                    disabled: false,
                    label: "扩展词库包".into(),
                    children: pack_children,
                });
            }
        }

        items.push(MenuNode {
            id: 0,
            separator: true,
            checked: false,
            disabled: false,
            label: String::new(),
            children: Vec::new(),
        });
        items.push(MenuNode {
            id: MENU_ID_RELOAD_ENGINE,
            separator: false,
            checked: false,
            disabled: false,
            label: "重新加载词库与模型".into(),
            children: Vec::new(),
        });
        items.push(MenuNode {
            id: MENU_ID_OPEN_DATA_DIR,
            separator: false,
            checked: false,
            disabled: false,
            label: "打开配置与数据目录".into(),
            children: Vec::new(),
        });
        items.push(MenuNode {
            id: MENU_ID_RESTART,
            separator: false,
            checked: false,
            disabled: false,
            label: "重启服务".into(),
            children: Vec::new(),
        });

        encode_menu_show(&items)
    }

    fn handle_menu_action_id(&self, id: i32) {
        match id {
            MENU_ID_TOGGLE_MODE => {
                let _ = self.handle_toggle_mode();
            }
            MENU_ID_TOGGLE_TRADITIONAL => self.toggle_traditional(),
            MENU_ID_TOGGLE_VERTICAL => self.toggle_vertical_layout(),
            MENU_ID_RELOAD_ENGINE => match self.host.reload_engine() {
                Ok(stats) => {
                    self.refresh_active_candidates();
                    self.show_toast(
                        &format!(
                            "已重载词库 ({} 字 / 5g={} / nn={})",
                            stats.tiger_char_count, stats.has_fivegram, stats.has_neural
                        ),
                        ToastKind::Info,
                    );
                }
                Err(e) => {
                    self.show_toast(&format!("重载失败: {e}"), ToastKind::Error);
                }
            },
            MENU_ID_OPEN_DATA_DIR => self.open_data_dir(),
            MENU_ID_RESTART => {
                if let Some(tx) = &self.restart_tx {
                    let _ = tx.send(());
                }
            }
            t if t >= MENU_ID_THEME_BASE
                && ((t - MENU_ID_THEME_BASE) as usize) < BUILTIN_THEMES.len() =>
            {
                let (name, _) = BUILTIN_THEMES[(t - MENU_ID_THEME_BASE) as usize];
                self.switch_theme(name);
            }
            p if p >= MENU_ID_PACK_BASE => {
                self.toggle_pack((p - MENU_ID_PACK_BASE) as usize);
            }
            _ => debug!("Unknown menu action id: {id}"),
        }
    }

    fn handle_host_render_failed(&self, reason: u32) {
        warn!(
            reason,
            "wind_tsf reported host-render failure; falling back to local LayeredWindow"
        );
    }

    fn handle_show_context_menu(&self, x: i32, y: i32) {
        self.open_main_context_menu(MenuAnchor::at_point(x, y));
    }

    fn get_current_mode(
        &self,
        _client_token: u64,
        _window_class: &str,
        _window_title: &str,
    ) -> (bool, bool, bool) {
        let st = self.lock_state();
        (st.chinese_mode, false, st.chinese_mode)
    }
}

fn clean_comment(raw: &str) -> String {
    raw.replace('⚡', "").trim().to_string()
}

/// Build the `wind_ui::langbar_icon::IconSpec` for Windows taskbar / language-bar SHM rendering.
#[cfg(any(windows, test))]
fn build_icon_spec(status: &StatusUpdateData) -> IconSpec {
    IconSpec {
        label: status.icon_label.clone(),
        punct: if status.chinese_mode {
            PunctBadge::Chinese
        } else {
            PunctBadge::None
        },
        full_width: status.full_width,
        dimmed: false,
        frame: 0,
        english: !status.chinese_mode,
    }
}

fn build_langbar_tooltip(
    status: &StatusUpdateData,
    traditional: bool,
    input_blocked: bool,
) -> String {
    if input_blocked {
        "虎码整句输入法 (安全输入/已禁用)".to_string()
    } else if !status.chinese_mode {
        "虎码整句输入法 (英文)".to_string()
    } else if traditional {
        "虎码整句输入法 (繁体)".to_string()
    } else {
        "虎码整句输入法 (中文)".to_string()
    }
}

fn encode_utf16_le(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() * 2);
    for unit in text.encode_utf16() {
        out.extend_from_slice(&unit.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::mpsc;
    use tiger_core::{Engine, ModelSelection};
    use wind_bridge::push::PushConfig;
    use wind_ipc::protocol::MOD_ALT;

    const VK_B: u32 = keymap::VK_A + (b'B' - b'A') as u32;
    const VK_E: u32 = keymap::VK_A + (b'E' - b'A') as u32;
    const VK_H: u32 = keymap::VK_A + (b'H' - b'A') as u32;
    const VK_I: u32 = keymap::VK_A + (b'I' - b'A') as u32;
    const VK_J: u32 = keymap::VK_A + (b'J' - b'A') as u32;
    const VK_O: u32 = keymap::VK_A + (b'O' - b'A') as u32;
    const VK_T: u32 = keymap::VK_A + (b'T' - b'A') as u32;
    const VK_V: u32 = keymap::VK_A + (b'V' - b'A') as u32;
    const VK_X: u32 = keymap::VK_A + (b'X' - b'A') as u32;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_test_coordinator() -> (Arc<TigerCoordinator>, mpsc::Receiver<UiCommand>, TempDirGuard) {
        let data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../data");
        let engine = Arc::new(
            Engine::load_from_dir_with_options(
                &data_dir,
                None,
                ModelSelection::Disabled,
                &[],
                ModelSelection::Disabled,
                &[],
            )
            .expect("load core.tigerdict from repo data/"),
        );
        let host = Arc::new(AsyncEngineHost::new(engine));
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let push = Arc::new(PushServer::new(PushConfig {
            suffix: format!("_test_{seq}"),
            write_timeout_ms: 1000,
        }));
        let (tx, rx) = mpsc::channel();
        let ui = UiSender::new(tx, None);
        let test_dir = std::env::temp_dir().join(format!(
            "tiger_wind_test_{}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
            seq
        ));
        let guard = TempDirGuard(test_dir.clone());
        let coord = TigerCoordinator::new(
            host,
            push,
            ui,
            test_dir,
            Vec::new(),
            None,
            false,
            None,
        );
        // Drain startup layout commands.
        while rx.try_recv().is_ok() {}
        (coord, rx, guard)
    }

    fn key_down(vk: u32) -> KeyEventData {
        KeyEventData {
            key_code: vk,
            scan_code: 0,
            modifiers: 0,
            event_type: EVENT_KEY_DOWN,
            toggles: 0,
            event_seq: 1,
            prev_char: 0,
            seq_char: 0,
        }
    }

    #[test]
    fn typing_emits_composition_and_candidates_then_space_commits() {
        let (coord, rx, _dir) = make_test_coordinator();

        let act1 = coord.handle_key_event(&key_down(VK_J));
        assert!(matches!(act1, BridgeKeyAction::UpdateComposition { .. }));

        let act2 = coord.handle_key_event(&key_down(VK_X));
        assert!(matches!(act2, BridgeKeyAction::UpdateComposition { .. }));

        // Drain emitted UpdateCandidates commands and check latest top-1 ("你" for "jx").
        let mut last_top1 = String::new();
        while let Ok(cmd) = rx.try_recv() {
            if let UiCommand::UpdateCandidates { candidates, .. } = cmd {
                assert!(!candidates.is_empty());
                last_top1 = candidates[0].text.clone();
            }
        }
        assert_eq!(last_top1, "你", "expected 'jx' to decode to '你'");

        // Space commits top candidate ("你") and hides panel.
        let commit = coord.handle_key_event(&key_down(keymap::VK_SPACE));
        assert!(matches!(
            commit,
            BridgeKeyAction::InsertText { ref text, .. } if text == "你"
        ));
        let mut saw_hide = false;
        while let Ok(cmd) = rx.try_recv() {
            if matches!(cmd, UiCommand::HideCandidates) {
                saw_hide = true;
            }
        }
        assert!(saw_hide, "expected HideCandidates after commit");
    }

    #[test]
    fn reverse_lookup_emits_raw_ascii_composition_not_wysiwyg() {
        let (coord, rx, _dir) = make_test_coordinator();

        let act0 = coord.handle_key_event_policed(&key_down(keymap::VK_BACKTICK));
        assert!(matches!(act0, BridgeKeyAction::UpdateComposition { ref text, .. } if text == "`"));

        let act1 = coord.handle_key_event_policed(&key_down(VK_T));
        assert!(matches!(act1, BridgeKeyAction::UpdateComposition { ref text, .. } if text == "`t"));

        let act2 = coord.handle_key_event_policed(&key_down(keymap::VK_A));
        assert!(matches!(act2, BridgeKeyAction::UpdateComposition { ref text, .. } if text == "`ta"));

        let act3 = coord.handle_key_event_policed(&key_down(VK_O));
        assert!(matches!(act3, BridgeKeyAction::UpdateComposition { ref text, .. } if text == "`tao"));

        // Syllable separator `'` and `;` rank lock keep raw ASCII composition without WYSIWYG.
        let act_sep = coord.handle_key_event_policed(&key_down(keymap::VK_QUOTE));
        assert!(matches!(act_sep, BridgeKeyAction::UpdateComposition { ref text, .. } if text == "`tao'"));
        let _ = coord.handle_key_event_policed(&key_down(VK_T));
        let _ = coord.handle_key_event_policed(&key_down(VK_I));
        let act_tie = coord.handle_key_event_policed(&key_down(VK_E));
        assert!(matches!(act_tie, BridgeKeyAction::UpdateComposition { ref text, .. } if text == "`tao'tie"));

        let act_lock = coord.handle_key_event_policed(&key_down(keymap::VK_SEMICOLON));
        assert!(matches!(act_lock, BridgeKeyAction::UpdateComposition { ref text, .. } if text == "`tao'tie"));

        let mut last_preedit = String::new();
        let mut last_top1 = String::new();
        let mut last_host_owned = false;
        while let Ok(cmd) = rx.try_recv() {
            if let UiCommand::UpdateCandidates {
                preedit,
                preedit_host_owned,
                candidates,
                ..
            } = cmd
            {
                last_preedit = preedit;
                last_host_owned = preedit_host_owned;
                if let Some(first) = candidates.first() {
                    last_top1 = first.text.clone();
                }
            }
        }
        assert_eq!(last_preedit, "`tao'tie");
        assert!(last_host_owned);
        assert!(
            last_top1.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)),
            "expected CJK reverse-lookup candidate for `tao'tie`, got {:?}",
            last_top1
        );
    }

    #[test]
    fn host_display_inline_preedit_false_moves_preedit_to_candidate_window() {
        let (coord, rx, _dir) = make_test_coordinator();

        coord.handle_ext("host.display", br#"{"inline_preedit":false}"#);
        assert!(coord.preedit_uses_placeholder());

        // Host receives a placeholder composition while candidate window owns the raw ASCII preedit.
        let act = coord.handle_key_event_policed(&key_down(keymap::VK_BACKTICK));
        assert!(matches!(
            act,
            BridgeKeyAction::UpdateComposition { ref text, caret_pos: 0 }
                if text == wind_bridge::handler::COMPOSITION_PLACEHOLDER
        ));
        let act_t = coord.handle_key_event_policed(&key_down(VK_T));
        assert!(matches!(
            act_t,
            BridgeKeyAction::UpdateComposition { ref text, caret_pos: 0 }
                if text == wind_bridge::handler::COMPOSITION_PLACEHOLDER
        ));

        let mut last_preedit = String::new();
        let mut last_host_owned = true;
        while let Ok(cmd) = rx.try_recv() {
            if let UiCommand::UpdateCandidates {
                preedit,
                preedit_host_owned,
                ..
            } = cmd
            {
                last_preedit = preedit;
                last_host_owned = preedit_host_owned;
            }
        }
        assert_eq!(last_preedit, "`t");
        assert!(!last_host_owned);

        // Escape clears reverse lookup, then `;` followed by `A` via handle_commit_request
        // commits `；` with remaining `A` replaced by placeholder (not raw `"A"`).
        let _ = coord.handle_key_event_policed(&key_down(keymap::VK_ESCAPE));
        let _ = coord.handle_key_event_policed(&key_down(keymap::VK_SEMICOLON));
        let commit_req = CommitRequestData {
            barrier_seq: 99,
            trigger_key: keymap::VK_A as u16,
            modifiers: wind_ipc::protocol::MOD_SHIFT,
            input_buffer: String::new(),
        };
        let commit_res = coord
            .handle_commit_request(&commit_req)
            .expect("expected commit result");
        assert_eq!(
            commit_res.new_composition,
            wind_bridge::handler::COMPOSITION_PLACEHOLDER
        );

        // Client disconnect resets back to host-owned inline preedit.
        coord.handle_client_disconnected();
        assert!(!coord.preedit_uses_placeholder());
    }

    #[test]
    fn toggle_mode_switches_to_english_passthrough() {
        let (coord, _rx, _dir) = make_test_coordinator();
        let (status, _) = coord.handle_toggle_mode();
        assert!(!status.unwrap().chinese_mode);
        let act = coord.handle_key_event(&key_down(keymap::VK_A));
        assert!(matches!(act, BridgeKeyAction::PassThrough));
    }

    #[test]
    fn shift_tap_key_up_toggles_mode_and_clears_empty_quote_capsule() {
        let (coord, _rx, _dir) = make_test_coordinator();
        // Open an empty verbatim quote capsule `'`, then tap Shift: must clear host marked text!
        let open_quote = coord.handle_key_event(&key_down(keymap::VK_QUOTE));
        assert!(matches!(open_quote, BridgeKeyAction::UpdateComposition { .. }));

        let shift_up = KeyEventData {
            key_code: keymap::VK_LSHIFT,
            scan_code: 0,
            modifiers: 0,
            event_type: EVENT_KEY_UP,
            toggles: 0,
            event_seq: 2,
            prev_char: 0,
            seq_char: 0,
        };
        let resp = coord.handle_key_event(&shift_up);
        assert!(matches!(resp, BridgeKeyAction::ClearComposition));
        assert!(matches!(
            coord.handle_key_event(&key_down(keymap::VK_A)),
            BridgeKeyAction::PassThrough
        ));
        // Second Shift-tap when Idle returns StatusUpdate back to Chinese mode.
        let resp2 = coord.handle_key_event(&shift_up);
        assert!(matches!(resp2, BridgeKeyAction::StatusUpdate(ref s) if s.chinese_mode));
    }

    #[test]
    fn password_field_blocks_interception_and_clears_preedit() {
        let (coord, _rx, _dir) = make_test_coordinator();
        let _ = coord.handle_key_event(&key_down(VK_J));
        coord.handle_input_state_report(1, false, 0, INPUT_SCOPE_PASSWORD_BIT);
        assert!(matches!(
            coord.handle_key_event(&key_down(VK_X)),
            BridgeKeyAction::PassThrough
        ));
        // Leaving password field restores normal Tiger decoding.
        coord.handle_input_state_report(1, false, 0, 0);
        assert!(matches!(
            coord.handle_key_event(&key_down(VK_J)),
            BridgeKeyAction::UpdateComposition { .. }
        ));
    }

    #[test]
    fn host_shortcut_commits_pending_sentence_while_bare_option_preserves_it() {
        let (coord, _rx, _dir) = make_test_coordinator();
        let _ = coord.handle_key_event(&key_down(VK_J));
        let _ = coord.handle_key_event(&key_down(VK_X));

        // Bare Option press during preedit must NOT wipe or commit the sentence.
        let mut bare_opt = key_down(0xA4);
        bare_opt.modifiers = MOD_ALT;
        assert!(matches!(
            coord.handle_key_event(&bare_opt),
            BridgeKeyAction::PassThrough
        ));
        assert!(TigerCoordinator::has_preedit(&coord.lock_state().last_snapshot));

        // Real host shortcut (Cmd/Ctrl+V) commits top-1 ("你") before letting shortcut run.
        let mut cmd_v = key_down(VK_V);
        cmd_v.modifiers = MOD_SHORTCUT;
        assert!(matches!(
            coord.handle_key_event(&cmd_v),
            BridgeKeyAction::InsertText { ref text, .. } if text == "你"
        ));
    }

    #[test]
    fn quote_pairing_and_history_survive_passthrough_digits_and_prev_char() {
        let (coord, _rx, _dir) = make_test_coordinator();
        let mut dbl_quote = key_down(keymap::VK_QUOTE);
        dbl_quote.modifiers = MOD_SHIFT;

        // Opening `"` -> `“`
        let open = coord.handle_key_event(&dbl_quote);
        assert!(matches!(
            open,
            BridgeKeyAction::InsertText { ref text, .. } if text == "“"
        ));

        // Commit `你好` (`jxbh` + Space)
        for vk in [VK_J, VK_X, VK_B, VK_H, keymap::VK_SPACE] {
            let _ = coord.handle_key_event(&key_down(vk));
        }

        // Passthrough Space + `3`, then `.` with `prev_char = '3'` -> half-width `.`!
        assert!(matches!(
            coord.handle_key_event(&key_down(keymap::VK_SPACE)),
            BridgeKeyAction::PassThrough
        ));
        assert!(matches!(
            coord.handle_key_event(&key_down(keymap::VK_0 + 3)),
            BridgeKeyAction::PassThrough
        ));
        let mut dot = key_down(keymap::VK_PERIOD);
        dot.prev_char = b'3' as u16;
        assert!(matches!(
            coord.handle_key_event(&dot),
            BridgeKeyAction::InsertText { ref text, .. } if text == "."
        ));
        let _ = coord.handle_key_event(&key_down(keymap::VK_0 + 1));
        let _ = coord.handle_key_event(&key_down(keymap::VK_0 + 4));

        // Closing `"` MUST still emit `”` (not a second `“`) AND preserve `"你好"` in history!
        let close = coord.handle_key_event(&dbl_quote);
        assert!(matches!(
            close,
            BridgeKeyAction::InsertText { ref text, .. } if text == "”"
        ));
        let sid = coord.lock_state().active_session_id;
        let hist = coord.host.snapshot(sid).unwrap().committed_history;
        assert!(
            hist.contains("你好") && hist.ends_with("3.14”"),
            "unexpected committed_history: {hist}"
        );
    }

    #[test]
    fn context_menu_dismisses_on_escape_and_supports_main_menu_target() {
        let (coord, rx, _dir) = make_test_coordinator();
        let _ = coord.handle_key_event(&key_down(VK_J));
        let _ = coord.handle_key_event(&key_down(VK_X));
        while rx.try_recv().is_ok() {}

        coord.handle_ext("menu.open", br#"{"target":0,"x":100,"y":120}"#);
        assert!(coord.lock_state().menu_open);
        assert!(matches!(rx.try_recv(), Ok(UiCommand::ShowCandidateMenu { .. })));

        // First Escape closes the popup menu (removing full-screen catchers) without losing preedit.
        let esc1 = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));
        assert!(matches!(esc1, BridgeKeyAction::Consumed));
        assert!(!coord.lock_state().menu_open);
        assert!(matches!(rx.try_recv(), Ok(UiCommand::HideMenu)));
        assert!(TigerCoordinator::has_preedit(&coord.lock_state().last_snapshot));

        // Second Escape clears preedit and hides candidates.
        let esc2 = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));
        assert!(matches!(esc2, BridgeKeyAction::ClearComposition));

        // Right-clicking blank candidate background (`target: -1`) opens main menu.
        while rx.try_recv().is_ok() {}
        coord.handle_ext("menu.open", br#"{"target":-1,"x":80,"y":90}"#);
        assert!(coord.lock_state().menu_open);
        assert!(matches!(rx.try_recv(), Ok(UiCommand::ShowCandidateMenu { .. })));
    }

    #[test]
    fn multi_char_backspace_undo_and_barrier_digit_commit() {
        let (coord, _rx, _dir) = make_test_coordinator();
        for vk in [VK_J, VK_X, VK_B, VK_H] {
            let _ = coord.handle_key_event(&key_down(vk));
        }
        // Barrier commit with Space commits 2-char "你好" and tracks 2 undoable chars.
        let res = coord
            .handle_commit_request(&CommitRequestData {
                barrier_seq: 7,
                trigger_key: keymap::VK_SPACE as u16,
                modifiers: 0,
                input_buffer: String::new(),
            })
            .unwrap();
        assert_eq!(res.text, "你好");
        assert_eq!(coord.lock_state().recent_commit_chars, 2);

        // Two idle Backspaces revert both characters from committed_history.
        let _ = coord.handle_key_event(&key_down(keymap::VK_BACK));
        assert_eq!(coord.lock_state().recent_commit_chars, 1);
        let _ = coord.handle_key_event(&key_down(keymap::VK_BACK));
        assert_eq!(coord.lock_state().recent_commit_chars, 0);
        let sid = coord.lock_state().active_session_id;
        assert!(coord.host.snapshot(sid).unwrap().committed_history.is_empty());

        // Barrier commit with digit `2` selects candidate #2 rather than top-1 Space.
        let _ = coord.handle_key_event(&key_down(VK_J));
        let _ = coord.handle_key_event(&key_down(VK_X));
        let cand2 = coord.lock_state().last_snapshot.as_ref().unwrap().candidates[1]
            .text
            .clone();
        let res2 = coord
            .handle_commit_request(&CommitRequestData {
                barrier_seq: 8,
                trigger_key: (keymap::VK_0 + 2) as u16,
                modifiers: 0,
                input_buffer: String::new(),
            })
            .unwrap();
        assert_eq!(res2.text, cand2);
    }

    #[test]
    fn escape_clears_preedit_and_hides_candidates() {
        let (coord, rx, _dir) = make_test_coordinator();
        let _ = coord.handle_key_event(&key_down(VK_J));
        while rx.try_recv().is_ok() {}
        let esc = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));
        assert!(matches!(esc, BridgeKeyAction::ClearComposition));
        assert!(matches!(rx.try_recv(), Ok(UiCommand::HideCandidates)));
    }

    #[test]
    fn ui_prefs_persist_across_restart() {
        let (coord, _rx, _dir) = make_test_coordinator();
        let dir = coord.user_dir.clone();

        // Switch to "jade" (index 2 in BUILTIN_THEMES) and enable vertical layout.
        coord.handle_menu_action_id(MENU_ID_THEME_BASE + 2);
        coord.handle_menu_action_id(MENU_ID_TOGGLE_VERTICAL);

        let loaded = load_ui_prefs(&dir);
        assert_eq!(loaded.theme, "jade");
        assert!(loaded.vertical_layout);
    }

    #[test]
    fn pack_toggle_updates_enabled_packs() {
        let (coord, _rx, _dir) = make_test_coordinator();
        let packs = coord.host.engine().list_packs();
        if packs.is_empty() {
            return;
        }
        let first_id = packs[0].id.clone();
        let was_enabled = packs[0].enabled;
        coord.handle_menu_action_id(MENU_ID_PACK_BASE);
        let after_enable = coord.host.engine().enabled_packs();
        assert_eq!(after_enable.contains(&first_id), !was_enabled);

        coord.handle_menu_action_id(MENU_ID_PACK_BASE);
        let after_restore = coord.host.engine().enabled_packs();
        assert_eq!(after_restore.contains(&first_id), was_enabled);
    }

    #[test]
    fn langbar_icon_spec_tracks_chinese_traditional_and_english_modes() {
        let (coord, _rx, _dir) = make_test_coordinator();

        let status_zh = {
            let st = coord.lock_state();
            coord.build_status(&st)
        };
        let spec_zh = build_icon_spec(&status_zh);
        assert_eq!(spec_zh.label, "虎");
        assert!(!spec_zh.english);
        assert_eq!(spec_zh.punct, PunctBadge::Chinese);
        assert_eq!(
            build_langbar_tooltip(&status_zh, false, false),
            "虎码整句输入法 (中文)"
        );

        coord.handle_menu_action_id(MENU_ID_TOGGLE_TRADITIONAL);
        let status_trad = {
            let st = coord.lock_state();
            coord.build_status(&st)
        };
        let spec_trad = build_icon_spec(&status_trad);
        assert_eq!(spec_trad.label, "繁");
        assert!(!spec_trad.english);
        assert_eq!(
            build_langbar_tooltip(&status_trad, true, false),
            "虎码整句输入法 (繁体)"
        );

        let _ = coord.handle_toggle_mode();
        let status_en = {
            let st = coord.lock_state();
            coord.build_status(&st)
        };
        let spec_en = build_icon_spec(&status_en);
        assert_eq!(spec_en.label, "英");
        assert!(spec_en.english);
        assert_eq!(spec_en.punct, PunctBadge::None);
        assert_eq!(
            build_langbar_tooltip(&status_en, true, false),
            "虎码整句输入法 (英文)"
        );
    }

    #[test]
    fn windows_context_menu_and_toolbar_events_drive_ui() {
        let (coord, rx, _dir) = make_test_coordinator();

        // Taskbar right-click (`CMD_SHOW_CONTEXT_MENU`) opens self-drawn main menu.
        coord.handle_show_context_menu(500, 1020);
        assert!(coord.lock_state().menu_open);
        assert!(matches!(
            rx.try_recv(),
            Ok(UiCommand::ShowCandidateMenu { .. })
        ));

        // Toolbar mode toggle flips to English.
        coord.handle_ui_event(UiEvent::Toolbar(ToolbarAction::ToggleMode));
        assert!(!coord.lock_state().chinese_mode);
    }

    #[test]
    fn key_up_hotkeys_include_modifier_qualified_shift_hashes() {
        let (coord, _rx, _dir) = make_test_coordinator();
        let status = {
            let st = coord.lock_state();
            coord.build_status(&st)
        };
        // Exact hashes computed by KeyEventSink.cpp CalcKeyHash(modifiers, resolvedVK).
        assert!(
            status.key_up_hotkeys.contains(&0x0011_00A0),
            "missing MOD_SHIFT|MOD_LSHIFT + VK_LSHIFT (0x0011_00A0): {:?}",
            status.key_up_hotkeys
        );
        assert!(
            status.key_up_hotkeys.contains(&0x0021_00A1),
            "missing MOD_SHIFT|MOD_RSHIFT + VK_RSHIFT (0x0021_00A1): {:?}",
            status.key_up_hotkeys
        );
        // WebView2 / synthetic Shift variants + bare VKs.
        assert!(status.key_up_hotkeys.contains(&0x0001_00A0));
        assert!(status.key_up_hotkeys.contains(&0x0001_00A1));
        assert!(status.key_up_hotkeys.contains(&0x0001_0010));
        assert!(status.key_up_hotkeys.contains(&keymap::VK_LSHIFT));
        assert!(status.key_up_hotkeys.contains(&keymap::VK_RSHIFT));
    }

    #[test]
    fn input_state_report_ignores_background_pid() {
        let (coord, _rx, _dir) = make_test_coordinator();
        let fg_pid: u32 = 4242;
        let bg_pid: u32 = 9999;
        let fg_token: u64 = (u64::from(fg_pid) << 32) | 1;

        // Foreground focuses a password field -> input_blocked = true.
        let _ = coord.handle_focus_gained(&FocusData {
            x: 100,
            y: 100,
            height: 20,
            composition_start_x: 0,
            composition_start_y: 0,
            client_token: fg_token,
            input_scope_mask: INPUT_SCOPE_PASSWORD_BIT,
            disabled: false,
            reason: 0,
            caret_source: 0,
            bundle_id: String::new(),
            window_class: String::new(),
            window_title: String::new(),
        });
        assert!(coord.lock_state().input_blocked);

        // Delayed background PID report with disabled=false, mask=0 MUST NOT unblock foreground password field.
        coord.handle_input_state_report(bg_pid, false, 0, 0);
        assert!(
            coord.lock_state().input_blocked,
            "background PID report must not unblock foreground password field"
        );

        // Foreground leaves password field and starts composing.
        coord.handle_input_state_report(fg_pid, false, 0, 0);
        assert!(!coord.lock_state().input_blocked);
        let _ = coord.handle_key_event(&key_down(VK_J));
        let _ = coord.handle_key_event(&key_down(VK_X));
        assert!(TigerCoordinator::has_preedit(&coord.lock_state().last_snapshot));

        // Background PID report with disabled=true MUST NOT wipe foreground preedit or block input.
        coord.handle_input_state_report(bg_pid, true, 1, 0);
        assert!(!coord.lock_state().input_blocked);
        assert!(
            TigerCoordinator::has_preedit(&coord.lock_state().last_snapshot),
            "background PID disabled report must not wipe foreground preedit"
        );
    }
}
