//! `TigerCoordinator`: implements `wind_bridge::handler::MessageHandler` backed by
//! `tiger_core::AsyncEngineHost` and drives `wind-ui` via `UiCommand`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, Weak};

use serde::{Deserialize, Serialize};
use tiger_core::overrides_ui::{CandidateOverrideTarget, OverrideMenuOp, plan_override_menu};
use tiger_core::AsyncEngineHost;
use tiger_types::{
    AmendPhase, InputMode, InputScheme, KeyAction as TigerKeyAction, PreeditFocusKind,
    SessionSnapshot,
};
use tracing::{debug, info, warn};
use wind_bridge::handler::{
    COMPOSITION_PLACEHOLDER, CaretData, CommitRequestData, CommitResultData, FocusData,
    FocusLostReason, KeyAction as BridgeKeyAction, KeyEventData, MessageHandler, ModeSwitchSource,
    StatusUpdateData,
};
use wind_bridge::push::PushServer;
#[cfg(any(windows, test))]
use wind_ipc::codec::encode_custom_en_punct_value;
#[cfg(any(target_os = "linux", test))]
use wind_ipc::codec::{NativePanelCandidate, NativePanelData};
#[cfg(target_os = "linux")]
use wind_ipc::codec::encode_native_panel;
use wind_ipc::codec::{
    MenuNode, encode_clear_composition, encode_commit_text, encode_menu_show, encode_state_push,
    encode_sync_config, encode_update_composition,
};
#[cfg(windows)]
use wind_ipc::codec::{encode_activation_status_push, encode_refresh_icon};
#[cfg(any(windows, test))]
use wind_ipc::protocol::{CONFIG_KEY_CN_PASSTHROUGH_PUNCT, CONFIG_KEY_EN_PASSTHROUGH_PUNCT};
use wind_ipc::protocol::{
    CONFIG_KEY_LANGBAR_TOOLTIP, EVENT_KEY_DOWN, EVENT_KEY_UP, MOD_LSHIFT, MOD_RSHIFT, MOD_SHIFT,
    TOGGLE_CAPSLOCK, calc_key_hash, menu_pointer, menu_target,
};
use wind_keys::key_inject::query_caps_lock_state;
use wind_keys::keymap;
#[cfg(any(windows, test))]
use wind_ui::langbar_icon::{IconSpec, PunctBadge};
use wind_ui_types::candidate::{
    CandidateItem, DiffCharRange, PreeditSegFocus, PreeditSegView, PreeditView,
};
use wind_ui_types::command::RefinedAckToken;
use wind_ui_types::menu::{
    CandidateOp, MenuAnchor, MenuCmd, MenuItemSpec, MenuKind, MenuPointerEvent,
};
use wind_ui_types::toast::{ToastKind, ToastPosition};
#[cfg(target_os = "macos")]
use wind_ui_types::toolbar::ToolbarState;
use wind_ui_types::{HOVER_PAGE_NEXT, HOVER_PAGE_PREV, UiCommand, UiEvent};

#[cfg(any(windows, test))]
use crate::key_map::IDLE_PASSTHROUGH_PUNCT_CHARS;
use crate::key_map::{
    MappedKey, is_bare_modifier_or_function_vk, is_shift_held, is_shortcut_held, map_key_down,
    passthrough_char_for, vk_to_ascii,
};

const CUSTOM_SCHEMA_TOGGLE_VERTICAL: usize = 1;
const CUSTOM_SCHEMA_TOGGLE_PREEDIT_BAR: usize = 2;
const CUSTOM_SCHEMA_SCHEME_TIGER: usize = 3;
const CUSTOM_SCHEMA_SCHEME_MOHU_ZRM: usize = 4;
const CUSTOM_SCHEMA_PACK_OFFSET: usize = 100;

const UI_PREFS_FILE: &str = "ui.json";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct UiPrefs {
    #[serde(default = "default_theme_name")]
    theme: String,
    #[serde(default)]
    vertical_layout: bool,
    /// Show segmented preedit / code bar inside the candidate window instead of relying
    /// solely on host-owned inline composition.
    #[serde(default)]
    show_preedit_in_window: bool,
}

fn default_theme_name() -> String {
    "default".to_string()
}

impl Default for UiPrefs {
    fn default() -> Self {
        Self {
            theme: default_theme_name(),
            vertical_layout: false,
            show_preedit_in_window: false,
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
    show_preedit_in_window: bool,
    host_inline_preedit: bool,
    ime_active: bool,
    candidates_flipped: bool,
    theme_name: String,
    persisted_theme: String,
    is_dark: bool,
    active_client: u64,
    active_session_id: u64,
    client_sessions: HashMap<u64, u64>,
    last_snapshot: Option<SessionSnapshot>,
    last_revision: u64,
    /// Staged Stage-2 refinement awaiting `UiEvent::RefinedRendered` render-ack.
    /// `last_snapshot` and `selected` stay on the visible Stage-1 state until ack arrives.
    /// The third tuple field marks whether UI state changed while staged so an in-flight
    /// `RefinedRendered` triggers a final resync repaint upon promotion.
    staged_refined: Option<(RefinedAckToken, SessionSnapshot, bool)>,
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
    menu_candidate_target: Option<CandidateOverrideTarget>,
}

impl CoordState {
    fn to_prefs(&self) -> UiPrefs {
        UiPrefs {
            theme: self.persisted_theme.clone(),
            vertical_layout: self.vertical_layout,
            show_preedit_in_window: self.show_preedit_in_window,
        }
    }

    /// True when the candidate window (rather than host inline composition) owns the preedit text.
    fn uses_window_preedit(&self) -> bool {
        self.show_preedit_in_window || !self.host_inline_preedit
    }

    #[cfg(test)]
    fn pending_refined_ack(&self) -> Option<RefinedAckToken> {
        self.staged_refined.as_ref().map(|(tok, _, _)| *tok)
    }

    fn clear_staged_refined(&mut self) {
        self.staged_refined = None;
    }

    /// Returns true if `snap` may advance UI state without regressing revision or clobbering an
    /// already-applied or staged Stage-2 refined snapshot (`neural_pending == false`) with a late
    /// Stage-1 fast snapshot (`neural_pending == true`) at the same revision.
    fn should_apply_snapshot(&self, snap: &SessionSnapshot) -> bool {
        if snap.revision < self.last_revision {
            return false;
        }
        if snap.neural_pending {
            if self
                .last_snapshot
                .as_ref()
                .is_some_and(|cur| cur.revision == snap.revision && !cur.neural_pending)
            {
                return false;
            }
            if self
                .staged_refined
                .as_ref()
                .is_some_and(|(tok, _, _)| tok.revision >= snap.revision)
            {
                return false;
            }
        }
        true
    }
}

pub struct TigerCoordinator {
    host: Arc<AsyncEngineHost>,
    push_server: Arc<PushServer>,
    ui_tx: UiSender,
    user_dir: PathBuf,
    restart_tx: Option<Sender<()>>,
    state: Mutex<CoordState>,
    #[cfg(windows)]
    icon_publisher: Mutex<Option<wind_ui::langbar_icon::LangBarIconPublisher>>,
    #[cfg(windows)]
    host_render: Mutex<Option<Arc<wind_bridge::host_render_windows::HostRenderManager>>>,
}

impl TigerCoordinator {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        host: Arc<AsyncEngineHost>,
        push_server: Arc<PushServer>,
        ui_tx: UiSender,
        user_dir: PathBuf,
        _theme_dirs: Vec<PathBuf>,
        theme_override: Option<String>,
        is_dark: bool,
        restart_tx: Option<Sender<()>>,
    ) -> Arc<Self> {
        let prefs = load_ui_prefs(&user_dir);
        let persisted_theme = prefs.theme.clone();
        let theme_name = theme_override.unwrap_or(prefs.theme);
        let vertical_layout = prefs.vertical_layout;
        let show_preedit_in_window = prefs.show_preedit_in_window;
        let default_session = host.create_session_default();
        #[cfg(windows)]
        let icon_publisher =
            match wind_ui::langbar_icon::LangBarIconPublisher::new(push_server.suffix()) {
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
        let initial_caps_lock = query_caps_lock_state().unwrap_or(false);
        let coord = Arc::new(Self {
            host,
            push_server,
            ui_tx,
            user_dir,
            restart_tx,
            state: Mutex::new(CoordState {
                chinese_mode: true,
                input_blocked: false,
                caps_lock: initial_caps_lock,
                vertical_layout,
                show_preedit_in_window,
                host_inline_preedit: true,
                ime_active: false,
                candidates_flipped: false,
                theme_name,
                persisted_theme,
                is_dark,
                active_client: 0,
                active_session_id: default_session,
                client_sessions: HashMap::new(),
                last_snapshot: None,
                last_revision: 0,
                staged_refined: None,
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
        });
        coord.ui_tx.send(UiCommand::SetCandidateFlipWhenAbove(true));
        coord.ui_tx.send(UiCommand::SetCandidateSwapWhenAbove(true));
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

    #[cfg(any(windows, test))]
    fn idle_passthrough_punct_sync_frames() -> [Vec<u8>; 2] {
        let val = encode_custom_en_punct_value(IDLE_PASSTHROUGH_PUNCT_CHARS);
        [
            encode_sync_config(CONFIG_KEY_CN_PASSTHROUGH_PUNCT, &val),
            encode_sync_config(CONFIG_KEY_EN_PASSTHROUGH_PUNCT, &val),
        ]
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
        let tooltip = build_langbar_tooltip(status, self.active_scheme(), traditional, input_blocked);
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
    /// Sends static idle-passthrough punctuation sets once per connection, directed
    /// `CMD_ACTIVATION_STATUS_PUSH` (with per-PID `host_render_avail` + hotkeys), tooltip text,
    /// and `CMD_REFRESH_ICON` so the taskbar indicator leaves the loading state immediately.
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
        if client_token != 0 {
            for sync_frame in Self::idle_passthrough_punct_sync_frames() {
                self.push_server.push_to_token(client_token, &sync_frame);
            }
        }
        self.push_activation_status_data(client_token, &status, traditional, input_blocked);
        self.push_server
            .push_to_token(client_token, &encode_refresh_icon());
    }

    /// Re-load and apply the currently selected built-in wind-theme to `wind-ui`.
    pub fn apply_current_theme(&self) {
        let (theme_name, is_dark) = {
            let st = self.lock_state();
            (st.theme_name.clone(), st.is_dark)
        };
        let resolved = wind_theme::load_builtin(&theme_name, is_dark);
        self.ui_tx.send(UiCommand::SetTheme(Box::new(resolved)));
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
            UiEvent::CandidateFlipped(flipped) => {
                self.lock_state().candidates_flipped = flipped;
            }
            UiEvent::RefinedRendered(token) => {
                // Hold `CoordState` across leaf-only `ack_refined` (strict DAG: CoordState ->
                // sessions -> entry.session; never touches worker/full_slot) so promoting the
                // staged Stage-2 snapshot is atomic with advancing `last_polled_gen` in core.
                let mut st = self.lock_state();
                if st.staged_refined.as_ref().is_some_and(|(t, _, _)| *t == token)
                    && st.active_session_id == token.session_id
                {
                    if !self.host.ack_refined(token.session_id, token.revision) {
                        st.staged_refined = None;
                        return;
                    }
                    if let Some((_, refined, needs_resync)) = st.staged_refined.take() {
                        let prev_sel_text = (st.selected > 0)
                            .then(|| {
                                st.last_snapshot
                                    .as_ref()
                                    .and_then(|s| s.candidates.get(st.selected))
                                    .map(|c| c.text.clone())
                            })
                            .flatten();
                        let old_preedit = st.last_snapshot.as_ref().map(Self::format_preedit);
                        let new_preedit = Self::format_preedit(&refined);
                        st.last_revision = refined.revision;
                        st.selected = prev_sel_text
                            .and_then(|t| refined.candidates.iter().position(|c| c.text == t))
                            .unwrap_or(0);
                        if st.hover >= 0 && (st.hover as usize) >= refined.candidates.len() {
                            st.hover = -1;
                        }
                        st.last_snapshot = Some(refined);
                        if !st.uses_window_preedit()
                            && old_preedit.as_deref() != Some(new_preedit.as_str())
                        {
                            let frame = encode_update_composition(
                                &new_preedit,
                                new_preedit.encode_utf16().count() as u32,
                            );
                            self.push_composition_to_client(st.active_client, &frame);
                        }
                        if needs_resync {
                            self.emit_candidates_ui(&mut st);
                        }
                    }
                }
            }
            UiEvent::RequestCandidateMenu { page_local, x, y } => {
                self.open_candidate_context_menu(page_local, x, y);
            }
            UiEvent::RequestMainMenu(anchor) => {
                self.open_main_context_menu(anchor);
            }
            UiEvent::CandidateOp { op, page_local } => {
                let target = {
                    let st = self.lock_state();
                    Self::resolve_candidate_target(&st, page_local)
                };
                if let Some(target) = target {
                    self.apply_candidate_op(op, target);
                }
            }
            UiEvent::MenuAction(kind) => {
                let target = {
                    let mut st = self.lock_state();
                    st.menu_open = false;
                    st.menu_candidate_target.take()
                };
                self.ui_tx.send(UiCommand::HideMenu);
                match kind {
                    MenuKind::Copy => {
                        if let Some(target) = target {
                            self.ui_tx
                                .send(UiCommand::CopyToClipboard(target.raw_text.clone()));
                            self.show_toast(&format!("已复制「{}」", target.raw_text), ToastKind::Info);
                        }
                    }
                    MenuKind::Op(op) => {
                        if let Some(target) = target {
                            self.apply_candidate_op(op, target);
                        }
                    }
                    MenuKind::Command(cmd) => self.execute_menu_cmd(cmd),
                    _ => {}
                }
            }
            UiEvent::MenuClose => {
                let mut st = self.lock_state();
                self.dismiss_menu_if_open(&mut st);
            }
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

    fn hide_candidates(&self, st: &mut CoordState) {
        st.candidates_flipped = false;
        self.ui_tx.send(UiCommand::HideCandidates);
        #[cfg(target_os = "linux")]
        {
            let frame = encode_native_panel(&NativePanelData::default());
            self.push_composition_to_client(st.active_client, &frame);
        }
    }

    fn host_composition_text(st: &CoordState, preedit: &str) -> (String, u32) {
        if preedit.is_empty() {
            (String::new(), 0)
        } else if st.uses_window_preedit() {
            (COMPOSITION_PLACEHOLDER.to_string(), 0)
        } else {
            (preedit.to_string(), preedit.encode_utf16().count() as u32)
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
            st.clear_staged_refined();
            st.selected = 0;
            st.hover = -1;
            st.recent_commit_chars = 0;
            self.dismiss_menu_if_open(st);
            if st.last_snapshot.is_none() {
                self.hide_candidates(st);
            }
        }
        sid
    }

    fn active_scheme(&self) -> InputScheme {
        let scheme = self.host.default_config().input_scheme;
        if self.host.engine().has_scheme(scheme) {
            scheme
        } else {
            InputScheme::Tiger
        }
    }

    fn build_status(&self, st: &CoordState) -> StatusUpdateData {
        let cfg = self.host.default_config();
        let traditional = cfg.traditional_output;
        let scheme = if self.host.engine().has_scheme(cfg.input_scheme) {
            cfg.input_scheme
        } else {
            InputScheme::Tiger
        };
        let icon_label = if st.input_blocked {
            "英".to_string()
        } else if st.caps_lock {
            "A".to_string()
        } else if st.chinese_mode {
            if traditional {
                "繁".to_string()
            } else {
                scheme_icon_label(scheme).to_string()
            }
        } else {
            "英".to_string()
        };
        StatusUpdateData {
            chinese_mode: st.chinese_mode && !st.input_blocked,
            full_width: false,
            chinese_punct: st.chinese_mode && !st.input_blocked && !st.caps_lock,
            toolbar_visible: false,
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
                calc_key_hash(MOD_SHIFT, keymap::VK_SHIFT),
                // Bare VKs for legacy/modifierless fallback callers.
                keymap::VK_LSHIFT,
                keymap::VK_RSHIFT,
                keymap::VK_SHIFT,
            ],
        }
    }

    fn sync_toolbar_ui(&self, st: &CoordState, status: &StatusUpdateData, traditional: bool) {
        #[cfg(target_os = "macos")]
        {
            // macOS renders no floating toolbar; `UpdateToolbar` updates the system menu-bar icon.
            let toolbar_state = ToolbarState {
                chinese_mode: status.chinese_mode,
                icon_label: status.icon_label.clone(),
                caps_lock: status.caps_lock,
                full_width: status.full_width,
                chinese_punct: status.chinese_punct,
                s2t_enabled: traditional,
                s2t_shown: true,
                input_blocked: st.input_blocked,
            };
            self.ui_tx.send(UiCommand::UpdateToolbar(toolbar_state));
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (st, status, traditional);
        }
    }

    fn broadcast_state(&self, st: &CoordState) {
        let status = self.build_status(st);
        let cfg = self.host.default_config();
        let traditional = cfg.traditional_output;
        let scheme = if self.host.engine().has_scheme(cfg.input_scheme) {
            cfg.input_scheme
        } else {
            InputScheme::Tiger
        };
        #[cfg(windows)]
        self.publish_langbar_icon(&status);
        let tooltip = build_langbar_tooltip(&status, scheme, traditional, st.input_blocked);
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
        self.sync_toolbar_ui(st, &status, traditional);
    }

    /// Deliver a private composition frame (`UpdateComposition` / `ClearComposition`) strictly
    /// to the focused active client — never broadcast to unrelated clients.
    ///
    /// - Windows: TSF clients handshake their exact `client_token`, so route exclusively by
    ///   `push_to_token(active_client, frame)` (skip when `active_client == 0`).
    /// - Unix (macOS / Linux): UDS push is server-write-only without a client-token handshake
    ///   (`push_unix` assigns sequential connection tokens `1, 2, ...`, whereas `active_client`
    ///   carries the nonzero host input-context focus token), so route unconditionally via
    ///   single-recipient `push_commit_to_active(frame)`.
    fn push_composition_to_client(&self, active_client: u64, frame: &[u8]) {
        #[cfg(windows)]
        {
            if active_client != 0 {
                let _ = self.push_server.push_to_token(active_client, frame);
            }
        }
        #[cfg(not(windows))]
        {
            let _ = active_client;
            let _ = self.push_server.push_commit_to_active(frame);
        }
    }

    fn has_preedit(snap: &Option<SessionSnapshot>) -> bool {
        snap.as_ref()
            .is_some_and(|s| !s.preedit_segments.is_empty() || !s.raw_display.is_empty())
    }

    fn in_amend_mode(snap: &Option<SessionSnapshot>) -> bool {
        snap.as_ref()
            .and_then(|s| s.amend_ui.as_ref())
            .is_some_and(|a| a.phase != AmendPhase::Normal)
    }

    fn in_non_cjk_slot_draft(snap: &Option<SessionSnapshot>) -> bool {
        let Some(snap) = snap.as_ref() else {
            return false;
        };
        let Some(amend) = snap.amend_ui.as_ref() else {
            return false;
        };
        if amend.phase != AmendPhase::SlotFocus || !amend.editing_raw {
            return false;
        }
        // In non-CJK `SlotDraft` (`orig_is_cjk == false`), `session.rs` mirrors `draft_raw`
        // verbatim into `focus_surface` whenever non-empty (whereas CJK drafts hold either empty
        // surface or a single CJK char), and non-CJK spans carry a non-CJK segment style or
        // non-lowercase `raw` code. MohuZrm 1-key CJK drafts (`style == "active_zh"`, lowercase
        // `raw`, empty `focus_surface`) therefore remain `false` even when `candidates.is_empty()`.
        if !amend.focus_raw_code.is_empty() && amend.focus_surface == amend.focus_raw_code {
            return true;
        }
        snap.preedit_segments
            .iter()
            .find(|seg| seg.focus_kind == PreeditFocusKind::EditingRaw)
            .is_some_and(|seg| {
                !matches!(seg.style.as_str(), "active_zh" | "tail_raw")
                    || !seg.raw.bytes().all(|b| b.is_ascii_lowercase())
            })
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
            InputMode::DualTrack | InputMode::Idle => String::new(),
        }
    }

    fn build_preedit_view(snap: &SessionSnapshot) -> Option<PreeditView> {
        let amend = snap.amend_ui.as_ref();
        let is_amend_active = amend.is_some_and(|a| a.phase == AmendPhase::SlotFocus);
        let warning = amend
            .and_then(|a| a.warning.clone())
            .filter(|w| !w.is_empty());
        let pinned_count = amend.map_or(0, |a| a.pinned_count);
        let resume_next_surface = amend
            .and_then(|a| a.resume_next_surface.as_deref())
            .filter(|s| !s.is_empty());
        let show_suspect =
            snap.config.enable_smart_amend && snap.config.enable_suspect_underline;
        let has_segment_decor = snap.preedit_segments.iter().any(|seg| {
            (show_suspect && seg.suspect_level > 0) || seg.focus_kind != PreeditFocusKind::None
        });
        if !is_amend_active
            && warning.is_none()
            && pinned_count == 0
            && resume_next_surface.is_none()
            && !has_segment_decor
        {
            return None;
        }

        let segments = snap
            .preedit_segments
            .iter()
            .map(|seg| PreeditSegView {
                display: seg.display.clone(),
                surface: seg.surface.clone(),
                suspect_level: if show_suspect { seg.suspect_level } else { 0 },
                focus_kind: match seg.focus_kind {
                    PreeditFocusKind::None => PreeditSegFocus::None,
                    PreeditFocusKind::SlotFocus => PreeditSegFocus::SlotFocus,
                    PreeditFocusKind::EditingRaw => PreeditSegFocus::EditingRaw,
                    PreeditFocusKind::Pinned => PreeditSegFocus::Pinned,
                },
            })
            .collect();

        let capsule = amend.and_then(|a| match a.phase {
            AmendPhase::Normal => None,
            AmendPhase::SlotFocus if a.editing_raw => Some("改码".to_string()),
            AmendPhase::SlotFocus if !a.aux_keys.is_empty() => Some(format!("+{}", a.aux_keys)),
            AmendPhase::SlotFocus => Some("改字".to_string()),
        });

        let status_hint = amend.and_then(|a| match a.phase {
            AmendPhase::SlotFocus if a.editing_raw => {
                Some("敲字母补码 · 再⌫删字 · Esc还原".to_string())
            }
            AmendPhase::SlotFocus => Some("1-9选字 · ⌫改码 · Space上屏".to_string()),
            AmendPhase::Normal => match (resume_next_surface, a.pinned_count) {
                (Some(next), n) if n > 0 => Some(format!("→ 改「{next}」 · 已钉死 {n} 处")),
                (Some(next), _) => Some(format!("→ 改「{next}」")),
                (None, n) if n > 0 => Some(format!("已钉死 {n} 处")),
                (None, _) => None,
            },
        });

        Some(PreeditView {
            segments,
            is_slot_focus: is_amend_active,
            capsule,
            status_hint,
            warning: warning.clone(),
            force_show_in_window: is_amend_active
                || warning.is_some()
                || pinned_count > 0
                || resume_next_surface.is_some(),
        })
    }

    fn build_candidate_items(snap: &SessionSnapshot) -> Vec<CandidateItem> {
        snap.candidates
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let comment = c
                    .comment
                    .as_deref()
                    .map(clean_comment)
                    .unwrap_or_default();
                let diff_ranges = c
                    .diff_ranges
                    .iter()
                    .filter_map(|r| {
                        let char_start = u32::try_from(r.char_start).ok()?;
                        let char_end = u32::try_from(r.char_end).ok()?;
                        (char_start < char_end).then_some(DiffCharRange {
                            char_start,
                            char_end,
                        })
                    })
                    .collect();
                CandidateItem {
                    text: c.text.clone(),
                    code: String::new(),
                    label: (i + 1).to_string(),
                    comment,
                    no_index: false,
                    diff_ranges,
                }
            })
            .collect()
    }

    #[cfg(any(target_os = "linux", test))]
    #[allow(clippy::too_many_arguments)]
    fn build_native_panel_data(
        preedit: &str,
        preedit_view: Option<&PreeditView>,
        mode_label: &str,
        items: &[CandidateItem],
        selected: usize,
        page: usize,
        total_pages: usize,
        vertical: bool,
    ) -> NativePanelData {
        let in_amend = preedit_view.is_some_and(|pv| pv.force_show_in_window);
        let native_preedit = if let Some(pv) = preedit_view
            && !pv.segments.is_empty()
            && in_amend
        {
            if pv.is_slot_focus {
                pv.segments
                    .iter()
                    .map(|seg| {
                        let ctx = if seg.surface.is_empty() {
                            seg.display.as_str()
                        } else {
                            seg.surface.as_str()
                        };
                        match seg.focus_kind {
                            PreeditSegFocus::SlotFocus => {
                                if seg.surface.is_empty() || seg.surface == seg.display {
                                    format!("[{}|]", seg.display)
                                } else {
                                    format!("[{}·{}|]", seg.surface, seg.display)
                                }
                            }
                            PreeditSegFocus::EditingRaw => {
                                if seg.display.is_empty() {
                                    "[✎ |]".to_string()
                                } else {
                                    format!("[✎ {}|]", seg.display)
                                }
                            }
                            PreeditSegFocus::Pinned => format!("{ctx}✓"),
                            PreeditSegFocus::None => ctx.to_string(),
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            } else {
                pv.segments
                    .iter()
                    .map(|seg| match seg.focus_kind {
                        PreeditSegFocus::Pinned => format!("{}✓", seg.display),
                        _ => seg.display.clone(),
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            }
        } else {
            preedit.to_string()
        };

        let mut up_parts: Vec<String> = Vec::new();
        if !mode_label.is_empty() {
            up_parts.push(format!("[{mode_label}]"));
        }
        if let Some(pv) = preedit_view {
            if let Some(ref cap) = pv.capsule {
                up_parts.push(format!("[{cap}]"));
            }
            if let Some(ref warn) = pv.warning {
                up_parts.push(format!("⚠ {warn}"));
            }
        }
        let mut down_parts: Vec<String> = Vec::new();
        if let Some(pv) = preedit_view
            && let Some(ref hint) = pv.status_hint
        {
            down_parts.push(hint.clone());
        }
        if total_pages > 1 {
            down_parts.push(format!("{page}/{total_pages}"));
        }

        NativePanelData {
            visible: true,
            has_prev: page > 1,
            has_next: page < total_pages,
            vertical,
            in_amend,
            selected: selected as u32,
            page: page as u32,
            total_pages: total_pages as u32,
            preedit: native_preedit,
            aux_up: up_parts.join("  "),
            aux_down: down_parts.join("  "),
            candidates: items
                .iter()
                .map(|it| NativePanelCandidate {
                    label: it.label.clone(),
                    text: it.text.clone(),
                    comment: it.comment.clone(),
                })
                .collect(),
        }
    }

    fn emit_snapshot_ui(
        &self,
        st: &CoordState,
        snap: &SessionSnapshot,
        selected: usize,
        hover: i32,
        refined_ack: Option<RefinedAckToken>,
    ) {
        let preedit = Self::format_preedit(snap);
        let preedit_caret = preedit.len();
        let preedit_view = Self::build_preedit_view(snap);
        let items = Self::build_candidate_items(snap);
        let selected = if items.is_empty() {
            0
        } else {
            selected.min(items.len() - 1)
        };
        let page = snap.page_index + 1;
        let total_pages = snap.total_pages.max(1);
        let mode_label = Self::mode_label_for(snap);

        #[cfg(target_os = "linux")]
        {
            let panel = Self::build_native_panel_data(
                &preedit,
                preedit_view.as_ref(),
                &mode_label,
                &items,
                selected,
                page,
                total_pages,
                st.vertical_layout,
            );
            let frame = encode_native_panel(&panel);
            self.push_composition_to_client(st.active_client, &frame);
        }

        self.ui_tx.send(UiCommand::UpdateCandidates {
            preedit,
            preedit_caret,
            preedit_host_owned: !st.uses_window_preedit(),
            preedit_view: preedit_view.map(Box::new),
            refined_ack,
            composing: true,
            mode_label,
            candidates: items,
            selected,
            hover,
            page,
            total_pages,
            caret_x: st.caret_x,
            caret_y: st.caret_y,
            caret_height: st.caret_height.max(18),
            caret_valid: st.caret_valid,
            fixed: false,
            fixed_x: 0,
            fixed_y: 0,
        });
    }

    fn emit_staged_refined_ui(
        &self,
        st: &CoordState,
        token: RefinedAckToken,
        refined: &SessionSnapshot,
    ) {
        let prev_selected_text = (st.selected > 0)
            .then(|| {
                st.last_snapshot
                    .as_ref()
                    .and_then(|s| s.candidates.get(st.selected))
                    .map(|c| c.text.as_str())
            })
            .flatten();
        let ui_selected = prev_selected_text
            .and_then(|t| refined.candidates.iter().position(|c| c.text == t))
            .unwrap_or(0);
        let ui_hover = if st.hover >= 0 && (st.hover as usize) >= refined.candidates.len() {
            -1
        } else {
            st.hover
        };
        self.emit_snapshot_ui(st, refined, ui_selected, ui_hover, Some(token));
    }

    fn emit_candidates_ui(&self, st: &mut CoordState) {
        if !Self::has_preedit(&st.last_snapshot) {
            st.clear_staged_refined();
            self.dismiss_menu_if_open(st);
            self.hide_candidates(st);
            return;
        }
        if let Some((_, _, needs_resync)) = st.staged_refined.as_mut() {
            *needs_resync = true;
        }
        if let Some((token, refined, _)) = st.staged_refined.as_ref() {
            self.emit_staged_refined_ui(st, *token, refined);
            return;
        }
        let Some(snap) = st.last_snapshot.as_ref() else {
            return;
        };
        self.emit_snapshot_ui(st, snap, st.selected, st.hover, None);
    }

    /// Callback invoked on `AsyncEngineHost`'s neural worker thread when Stage-2 finishes.
    /// Uses `poll_refined_unacked` and stages the refined snapshot until `wind-ui` emits
    /// `UiEvent::RefinedRendered`, keeping `st.last_snapshot` and `st.selected` aligned with
    /// the visible Stage-1 state in the meantime.
    fn on_neural_refined(&self, session_id: u64, revision: u64) {
        let mut st = self.lock_state();
        if !st.ime_active || st.active_session_id != session_id || revision < st.last_revision {
            return;
        }
        let Some(refined) = self
            .host
            .poll_refined_unacked(session_id, st.last_revision.saturating_sub(1))
        else {
            return;
        };
        if refined.revision < st.last_revision || !Self::has_preedit(&Some(refined.clone())) {
            return;
        }
        debug!(
            session_id,
            revision = refined.revision,
            top1 = refined.candidates.first().map(|c| c.text.as_str()).unwrap_or(""),
            "Stage-2 async neural refinement staged for UI render-ack"
        );
        let token = RefinedAckToken {
            session_id,
            revision: refined.revision,
        };
        self.emit_staged_refined_ui(&st, token, &refined);
        st.staged_refined = Some((token, refined, false));
    }

    fn apply_snapshot_to_bridge_action(
        &self,
        sid: u64,
        had_preedit: bool,
        snap: SessionSnapshot,
    ) -> BridgeKeyAction {
        let committed = snap.committed.clone().filter(|t| !t.is_empty());
        let has_new_preedit = !snap.preedit_segments.is_empty() || !snap.raw_display.is_empty();
        let mut new_comp = has_new_preedit.then(|| Self::format_preedit(&snap));

        let chinese_mode = {
            let mut st = self.lock_state();
            if st.active_session_id == sid {
                if let Some(ref text) = committed {
                    st.recent_commit_chars = text.chars().count();
                }
                if st.ime_active && st.should_apply_snapshot(&snap) {
                    st.last_revision = snap.revision;
                    st.clear_staged_refined();
                    st.last_snapshot = Some(snap);
                    st.selected = 0;
                    st.hover = -1;
                    self.emit_candidates_ui(&mut st);
                } else if committed.is_none() {
                    if let Some((tok, ref staged, _)) = st.staged_refined
                        && tok.revision == snap.revision
                    {
                        new_comp = Self::has_preedit(&Some(staged.clone()))
                            .then(|| Self::format_preedit(staged));
                        if st.ime_active && st.last_revision < snap.revision {
                            st.last_revision = snap.revision;
                            st.last_snapshot = Some(snap);
                            st.selected = 0;
                            st.hover = -1;
                        }
                    } else if let Some(cur) = st.last_snapshot.as_ref()
                        && cur.revision == snap.revision
                        && !cur.neural_pending
                    {
                        new_comp = Self::has_preedit(&st.last_snapshot)
                            .then(|| Self::format_preedit(cur));
                    }
                }
            }
            st.chinese_mode
        };

        if let Some(text) = committed {
            let has_comp = new_comp.is_some();
            return BridgeKeyAction::InsertText {
                text,
                new_composition: new_comp,
                mode_changed: false,
                chinese_mode,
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
        self.refresh_active_candidates_after_override(None, false);
    }

    fn refresh_active_candidates_after_override(
        &self,
        reset_to_slot: Option<u8>,
        reset_selection: bool,
    ) {
        let (sid, secure) = {
            let st = self.lock_state();
            if !Self::has_preedit(&st.last_snapshot) {
                return;
            }
            (st.active_session_id, st.input_blocked)
        };
        let Some(mut snap) = self.host.snapshot(sid) else {
            return;
        };
        if let Some(slot) = reset_to_slot {
            let target_page = (usize::from(slot).saturating_sub(1)) / snap.config.page_size.max(1);
            while snap.page_index > target_page {
                if let Some(prev) = self.host.process_key(sid, TigerKeyAction::PagePrev, secure) {
                    snap = prev;
                } else {
                    break;
                }
            }
        }
        let mut st = self.lock_state();
        if st.ime_active && st.active_session_id == sid && st.should_apply_snapshot(&snap) {
            let old_preedit = st.last_snapshot.as_ref().map(Self::format_preedit);
            let new_has_preedit = Self::has_preedit(&Some(snap.clone()));
            let new_preedit = new_has_preedit.then(|| Self::format_preedit(&snap));
            st.last_revision = snap.revision;
            st.clear_staged_refined();
            if reset_selection || st.selected >= snap.candidates.len() {
                st.selected = 0;
            }
            if reset_selection {
                st.hover = -1;
            }
            st.last_snapshot = if new_has_preedit { Some(snap) } else { None };
            if !new_has_preedit {
                let frame = encode_clear_composition();
                self.push_composition_to_client(st.active_client, &frame);
            } else if !st.uses_window_preedit()
                && old_preedit != new_preedit
                && let Some(text) = new_preedit.as_deref()
            {
                let frame = encode_update_composition(text, text.encode_utf16().count() as u32);
                self.push_composition_to_client(st.active_client, &frame);
            }
            self.emit_candidates_ui(&mut st);
        }
    }

    fn resolve_candidate_target(
        st: &CoordState,
        page_local: usize,
    ) -> Option<CandidateOverrideTarget> {
        let snap = st.last_snapshot.as_ref()?;
        let cand = snap.candidates.get(page_local)?;
        Some(CandidateOverrideTarget::from_snapshot(
            snap,
            cand,
            snap.candidates.len(),
        ))
    }

    fn apply_candidate_op(&self, op: CandidateOp, target: CandidateOverrideTarget) {
        let scheme = self.active_scheme();
        let (menu_op, reset_to_slot) = match op {
            CandidateOp::MoveTop => (OverrideMenuOp::PinAt(1), Some(1)),
            CandidateOp::PinAt(slot) => (OverrideMenuOp::PinAt(slot), Some(slot)),
            CandidateOp::Reset => {
                let plan = plan_override_menu(&self.host.engine(), scheme, &target, 1);
                let mop = if plan.can_unpin {
                    OverrideMenuOp::Unpin
                } else {
                    OverrideMenuOp::ForgetHabit
                };
                (mop, None)
            }
            CandidateOp::Delete => {
                let mop = if target.in_amend {
                    OverrideMenuOp::HideAtCode
                } else if target.is_mohu_multichar(scheme) {
                    OverrideMenuOp::HideGlobal
                } else if target.bare_code.is_some() {
                    OverrideMenuOp::HideAtCode
                } else {
                    OverrideMenuOp::ForgetHabit
                };
                (mop, None)
            }
            CandidateOp::HideHere => (OverrideMenuOp::HideAtCode, None),
            CandidateOp::MoveUp | CandidateOp::MoveDown | CandidateOp::ToggleCommon => return,
        };

        match self.host.execute_override_op(scheme, &target, menu_op) {
            Ok(outcome) => {
                if outcome.changed {
                    self.refresh_active_candidates_after_override(reset_to_slot, true);
                }
                self.show_toast(&outcome.message, ToastKind::Info);
            }
            Err(e) => {
                warn!("execute_override_op({op:?}) failed: {e}");
                self.show_toast(&format!("操作失败：{e}"), ToastKind::Error);
            }
        }
    }

    fn switch_input_scheme(&self, scheme: InputScheme) {
        if !self.host.engine().has_scheme(scheme) {
            self.show_toast(
                &format!("输入方案不可用：{}", scheme_display_name(scheme)),
                ToastKind::Error,
            );
            return;
        }
        let mut cfg = self.host.default_config();
        let scheme_changed = cfg.input_scheme != scheme;
        if scheme_changed {
            cfg.input_scheme = scheme;
            if let Err(e) = self.host.update_default_config(cfg) {
                warn!("Failed to switch input_scheme to {}: {e}", scheme.as_str());
                self.show_toast(&format!("切换方案失败: {e}"), ToastKind::Error);
                return;
            }
        }
        {
            let mut st = self.lock_state();
            st.chinese_mode = true;
            self.broadcast_state(&st);
        }
        if scheme_changed {
            self.refresh_active_candidates();
        }
        self.show_toast(
            &format!("已切换方案：{}", scheme_display_name(scheme)),
            ToastKind::Info,
        );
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
            st.to_prefs()
        };
        save_ui_prefs(&self.user_dir, &prefs);
        self.apply_current_theme();
        let display = BUILTIN_THEMES
            .iter()
            .find(|&&(id, _)| id == name)
            .map_or(name, |&(_, label)| label);
        self.show_toast(&format!("已切换主题：{display}"), ToastKind::Info);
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
            if !st.vertical_layout {
                st.candidates_flipped = false;
            }
            let vertical = st.vertical_layout;
            let prefs = st.to_prefs();
            self.ui_tx.send(UiCommand::SetCandidateLayout { vertical });
            if Self::has_preedit(&st.last_snapshot) {
                self.emit_candidates_ui(&mut st);
            }
            (vertical, prefs)
        };
        save_ui_prefs(&self.user_dir, &prefs);
        self.show_toast(
            if vertical { "候选窗：竖排" } else { "候选窗：横排" },
            ToastKind::Info,
        );
    }

    fn toggle_preedit_in_window(&self) {
        let (show, prefs) = {
            let mut st = self.lock_state();
            st.show_preedit_in_window = !st.show_preedit_in_window;
            let show = st.show_preedit_in_window;
            let prefs = st.to_prefs();
            if let Some(snap) = st.last_snapshot.clone()
                && Self::has_preedit(&Some(snap.clone()))
            {
                let raw = Self::format_preedit(&snap);
                let (comp_text, caret_utf16) = Self::host_composition_text(&st, &raw);
                let frame = encode_update_composition(&comp_text, caret_utf16);
                self.push_composition_to_client(st.active_client, &frame);
                self.emit_candidates_ui(&mut st);
            }
            (show, prefs)
        };
        save_ui_prefs(&self.user_dir, &prefs);
        self.show_toast(
            if show { "已显示编码栏" } else { "已隐藏编码栏" },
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

    fn reset_ui_composition(
        &self,
        st: &mut CoordState,
        clear_recent: bool,
        deactivate: bool,
    ) -> u64 {
        if deactivate {
            st.ime_active = false;
        }
        st.clear_staged_refined();
        st.last_snapshot = None;
        st.selected = 0;
        st.hover = -1;
        if clear_recent {
            st.recent_commit_chars = 0;
        }
        self.dismiss_menu_if_open(st);
        self.hide_candidates(st);
        st.active_session_id
    }

    fn step_candidate_page(
        &self,
        action: TigerKeyAction,
        prev_page: Option<usize>,
        select_last_on_change: bool,
    ) {
        let (sid, blocked) = {
            let mut st = self.lock_state();
            if !Self::has_preedit(&st.last_snapshot) {
                return;
            }
            st.clear_staged_refined();
            (st.active_session_id, st.input_blocked)
        };
        let Some(snap) = self.host.process_key_fast(sid, action, blocked) else {
            return;
        };
        let mut st = self.lock_state();
        if st.ime_active && st.active_session_id == sid && st.should_apply_snapshot(&snap) {
            let last_idx = snap.candidates.len().saturating_sub(1);
            let next_sel = match prev_page {
                Some(p) if snap.page_index == p => st.selected.min(last_idx),
                Some(_) if select_last_on_change => last_idx,
                _ => 0,
            };
            st.last_revision = snap.revision;
            st.clear_staged_refined();
            st.last_snapshot = Some(snap);
            st.selected = next_sel;
            self.emit_candidates_ui(&mut st);
        }
    }

    fn execute_menu_cmd(&self, cmd: MenuCmd) {
        match cmd {
            MenuCmd::SchemaEnglish => {
                let _ = self.handle_toggle_mode();
            }
            MenuCmd::ToggleS2t => self.toggle_traditional(),
            MenuCmd::SchemaSelect(CUSTOM_SCHEMA_TOGGLE_VERTICAL) => self.toggle_vertical_layout(),
            MenuCmd::SchemaSelect(CUSTOM_SCHEMA_TOGGLE_PREEDIT_BAR) => {
                self.toggle_preedit_in_window()
            }
            MenuCmd::SchemaSelect(CUSTOM_SCHEMA_SCHEME_TIGER) => {
                self.switch_input_scheme(InputScheme::Tiger)
            }
            MenuCmd::SchemaSelect(CUSTOM_SCHEMA_SCHEME_MOHU_ZRM) => {
                self.switch_input_scheme(InputScheme::MohuZrm)
            }
            MenuCmd::SchemaSelect(n) if n >= CUSTOM_SCHEMA_PACK_OFFSET => {
                self.toggle_pack(n - CUSTOM_SCHEMA_PACK_OFFSET)
            }
            MenuCmd::ThemeSelect(idx) => {
                if let Some(&(name, _)) = BUILTIN_THEMES.get(idx) {
                    self.switch_theme(name);
                }
            }
            MenuCmd::ReloadConfig => match self.host.reload_engine() {
                Ok(stats) => {
                    {
                        let st = self.lock_state();
                        self.broadcast_state(&st);
                    }
                    self.refresh_active_candidates();
                    self.show_toast(
                        &format!(
                            "已重载词库 ({} 字 / 5g={} / nn={})",
                            stats.tiger_char_count, stats.has_fivegram, stats.has_neural
                        ),
                        ToastKind::Info,
                    );
                }
                Err(e) => self.show_toast(&format!("重载失败: {e}"), ToastKind::Error),
            },
            MenuCmd::OpenConfigDir => self.open_data_dir(),
            MenuCmd::RestartService => {
                if let Some(tx) = &self.restart_tx {
                    let _ = tx.send(());
                }
            }
            _ => {}
        }
    }

    fn commit_pending_on_deactivate(&self) -> String {
        let (sid, secure, action) = {
            let mut st = self.lock_state();
            if !Self::has_preedit(&st.last_snapshot) {
                self.dismiss_menu_if_open(&mut st);
                return String::new();
            }
            let sid = st.active_session_id;
            let secure = st.input_blocked;
            let in_amend = Self::in_amend_mode(&st.last_snapshot);
            let sel = st.selected;
            st.clear_staged_refined();
            let action = if !in_amend && sel > 0 {
                TigerKeyAction::SelectCandidate { index: sel + 1 }
            } else {
                TigerKeyAction::Space
            };
            (sid, secure, action)
        };

        let (committed, mut latest_rev) = if secure {
            (String::new(), 0u64)
        } else {
            match self.host.process_key(sid, action, secure) {
                Some(snap) => (snap.committed.unwrap_or_default(), snap.revision),
                None => (String::new(), 0),
            }
        };
        if let Some(reset_snap) = self.host.reset_session(sid, false) {
            latest_rev = latest_rev.max(reset_snap.revision);
        }

        {
            let mut st = self.lock_state();
            if st.active_session_id == sid {
                if !committed.is_empty() {
                    st.recent_commit_chars = committed.chars().count();
                }
                if latest_rev >= st.last_revision {
                    st.last_revision = latest_rev;
                    self.reset_ui_composition(&mut st, false, false);
                }
            }
        }
        committed
    }

    /// Updates `st.input_blocked` and UI state under `CoordState`, returning `Some(sid)` when the
    /// caller should call `self.host.reset_session(sid, false)` AFTER releasing `CoordState`.
    fn apply_input_block_state(&self, st: &mut CoordState, blocked: bool) -> Option<u64> {
        if st.input_blocked == blocked {
            return None;
        }
        st.input_blocked = blocked;
        let reset_sid = blocked.then(|| self.reset_ui_composition(st, true, false));
        self.broadcast_state(st);
        reset_sid
    }

    fn build_self_drawn_main_menu(&self, st: &CoordState) -> Vec<MenuItemSpec> {
        let traditional = self.host.default_config().traditional_output;
        let active_scheme = self.active_scheme();
        let available_schemes = self.host.engine().available_schemes();
        let chinese_mode = st.chinese_mode;
        let vertical = st.vertical_layout;
        let show_preedit_in_window = st.show_preedit_in_window;
        let current_theme = st.theme_name.clone();

        let mut items = vec![
            MenuItemSpec::leaf(
                if chinese_mode {
                    format!("中/英切换 (当前：{})", scheme_mode_name(active_scheme))
                } else {
                    "中/英切换 (当前：纯英文)".to_string()
                },
                MenuKind::Command(MenuCmd::SchemaEnglish),
                true,
                chinese_mode,
            ),
        ];
        if available_schemes.len() > 1 {
            let scheme_children = available_schemes
                .iter()
                .map(|&scheme| {
                    let custom_idx = match scheme {
                        InputScheme::Tiger => CUSTOM_SCHEMA_SCHEME_TIGER,
                        InputScheme::MohuZrm => CUSTOM_SCHEMA_SCHEME_MOHU_ZRM,
                    };
                    MenuItemSpec::leaf(
                        scheme_display_name(scheme),
                        MenuKind::Command(MenuCmd::SchemaSelect(custom_idx)),
                        true,
                        scheme == active_scheme,
                    )
                })
                .collect();
            items.push(MenuItemSpec::submenu("输入方案", scheme_children));
        }
        items.extend([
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
            MenuItemSpec::leaf(
                "显示编码栏",
                MenuKind::Command(MenuCmd::SchemaSelect(CUSTOM_SCHEMA_TOGGLE_PREEDIT_BAR)),
                true,
                show_preedit_in_window,
            ),
        ]);
        items.push(MenuItemSpec::separator());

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
        let (target, page_size) = {
            let st = self.lock_state();
            let Some(target) = Self::resolve_candidate_target(&st, page_local) else {
                return;
            };
            let ps = st.last_snapshot.as_ref().map_or(8, |s| s.config.page_size);
            (target, ps)
        };

        let plan = plan_override_menu(&self.host.engine(), self.active_scheme(), &target, page_size);
        let mut items = vec![MenuItemSpec::leaf(
            format!("复制「{}」", target.raw_text),
            MenuKind::Copy,
            true,
            false,
        )];

        if !target.in_amend {
            if plan.can_pin {
                items.push(MenuItemSpec::separator());
                items.push(MenuItemSpec::leaf(
                    "置顶到第 1 位",
                    MenuKind::Op(CandidateOp::MoveTop),
                    true,
                    plan.existing_pin_slot == Some(1),
                ));
                let pin_children = plan
                    .pin_slots
                    .iter()
                    .map(|&slot| {
                        MenuItemSpec::leaf(
                            format!("第 {slot} 位"),
                            MenuKind::Op(CandidateOp::PinAt(slot)),
                            true,
                            plan.existing_pin_slot == Some(slot),
                        )
                    })
                    .collect();
                items.push(MenuItemSpec::submenu("固定到第 N 位", pin_children));
                if let Some(slot) = plan.existing_pin_slot {
                    items.push(MenuItemSpec::leaf(
                        format!("取消固顶（第 {slot} 位）"),
                        MenuKind::Op(CandidateOp::Reset),
                        true,
                        false,
                    ));
                }
            }

            items.push(MenuItemSpec::separator());
            if plan.can_hide_global {
                items.push(MenuItemSpec::leaf(
                    format!("屏蔽「{}」（全局）", target.raw_text),
                    MenuKind::Op(CandidateOp::Delete),
                    plan.hide_enabled,
                    false,
                ));
                if plan.can_hide_at_code {
                    items.push(MenuItemSpec::leaf(
                        "仅在此编码下隐藏",
                        MenuKind::Op(CandidateOp::HideHere),
                        plan.hide_enabled,
                        false,
                    ));
                }
            } else if plan.can_hide_at_code {
                items.push(MenuItemSpec::leaf(
                    format!("隐藏「{}」", target.raw_text),
                    MenuKind::Op(CandidateOp::Delete),
                    plan.hide_enabled,
                    false,
                ));
            }
            if !plan.can_unpin && plan.can_forget_habit {
                let op = if plan.can_hide_global || plan.can_hide_at_code {
                    CandidateOp::Reset
                } else {
                    CandidateOp::Delete
                };
                items.push(MenuItemSpec::leaf(
                    format!("忘记「{}」习惯", target.raw_text),
                    MenuKind::Op(op),
                    true,
                    false,
                ));
            }
        }

        {
            let mut st = self.lock_state();
            if !Self::has_preedit(&st.last_snapshot) {
                return;
            }
            st.menu_open = true;
            st.menu_candidate_target = Some(target);
        }
        self.ui_tx.send(UiCommand::ShowCandidateMenu {
            items,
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
    fn preedit_uses_placeholder(&self) -> bool {
        self.lock_state().uses_window_preedit()
    }

    fn handle_key_event(&self, data: &KeyEventData) -> BridgeKeyAction {
        let mut st = self.lock_state();

        if !st.ime_active {
            st.ime_active = true;
        }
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
            if matches!(
                data.key_code,
                keymap::VK_SHIFT | keymap::VK_LSHIFT | keymap::VK_RSHIFT
            ) && !was_interrupted
                && !is_shortcut_held(data.modifiers)
            {
                let had_preedit = Self::has_preedit(&st.last_snapshot);
                drop(st);
                let committed = self.commit_pending_on_deactivate();
                let mut st = self.lock_state();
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

        if matches!(
            data.key_code,
            keymap::VK_SHIFT | keymap::VK_LSHIFT | keymap::VK_RSHIFT
        ) {
            st.shift_down_pending = true;
            st.shift_interrupted = is_shortcut_held(data.modifiers);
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
        if caps_now && !had_preedit {
            // Under CapsLock from Idle, pass keys straight through as uppercase English
            // (matching Windows KeyEventSink.cpp and the "A" / "大写锁定" status indicator).
            self.note_idle_passthrough(&mut st, data);
            return BridgeKeyAction::PassThrough;
        }
        let mode = st
            .last_snapshot
            .as_ref()
            .map_or(InputMode::Idle, |s| s.mode);
        let in_amend_mode = Self::in_amend_mode(&st.last_snapshot);
        let in_non_cjk_slot_draft = Self::in_non_cjk_slot_draft(&st.last_snapshot);

        // Idle Backspace notifies engine for multi-char undo-commit / negative-feedback retype
        // bookkeeping across all characters of the most recent commit without consuming the key.
        if !had_preedit && data.key_code == keymap::VK_BACK {
            if st.recent_commit_chars > 0 {
                let sid = st.active_session_id;
                let blocked = st.input_blocked;
                drop(st);
                let _ = self
                    .host
                    .process_key_fast(sid, TigerKeyAction::Backspace, blocked);
                let mut st = self.lock_state();
                if st.active_session_id == sid && st.recent_commit_chars > 0 {
                    st.recent_commit_chars -= 1;
                }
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

        match map_key_down(
            data,
            had_preedit,
            mode,
            in_amend_mode,
            in_non_cjk_slot_draft,
            st.selected,
        ) {
            MappedKey::PassThrough => {
                if !had_preedit {
                    self.note_idle_passthrough(&mut st, data);
                }
                BridgeKeyAction::PassThrough
            }
            MappedKey::CommitAndPassThrough => {
                drop(st);
                let committed = self.commit_pending_on_deactivate();
                if !committed.is_empty() {
                    let chinese_mode = self.lock_state().chinese_mode;
                    BridgeKeyAction::InsertText {
                        text: committed,
                        new_composition: None,
                        mode_changed: false,
                        chinese_mode,
                        has_new_composition: false,
                    }
                } else {
                    BridgeKeyAction::ClearComposition
                }
            }
            MappedKey::MoveHighlight(raw_delta) => {
                let delta = if st.candidates_flipped
                    && matches!(data.key_code, keymap::VK_UP | keymap::VK_DOWN)
                {
                    -raw_delta
                } else {
                    raw_delta
                };
                let (sel, count, cur_page, total_pages) =
                    st.last_snapshot.as_ref().map_or((0, 0, 0, 1), |s| {
                        (
                            st.selected,
                            s.candidates.len(),
                            s.page_index,
                            s.total_pages.max(1),
                        )
                    });
                if count == 0 {
                    return BridgeKeyAction::Consumed;
                }
                if delta > 0 {
                    if sel + 1 < count {
                        st.selected += 1;
                        self.emit_candidates_ui(&mut st);
                    } else if cur_page + 1 < total_pages {
                        drop(st);
                        self.step_candidate_page(TigerKeyAction::PageNext, Some(cur_page), false);
                    }
                } else if sel > 0 {
                    st.selected -= 1;
                    self.emit_candidates_ui(&mut st);
                } else if cur_page > 0 {
                    drop(st);
                    self.step_candidate_page(TigerKeyAction::PagePrev, Some(cur_page), true);
                }
                BridgeKeyAction::Consumed
            }
            MappedKey::Engine(action) => {
                let sid = st.active_session_id;
                let blocked = st.input_blocked;
                st.clear_staged_refined();
                drop(st);
                let Some(snap) = self.host.process_key_fast(sid, action, blocked) else {
                    return BridgeKeyAction::PassThrough;
                };
                self.apply_snapshot_to_bridge_action(sid, had_preedit, snap)
            }
        }
    }

    fn handle_focus_gained(&self, data: &FocusData) -> Option<StatusUpdateData> {
        let (status, _traditional, _input_blocked, reset_sid) = {
            let mut st = self.lock_state();
            st.ime_active = true;
            if let Some(caps) = query_caps_lock_state() {
                st.caps_lock = caps;
            }
            self.ensure_session_for_client(&mut st, data.client_token);
            let blocked = data.disabled || (data.input_scope_mask & INPUT_SCOPE_PASSWORD_BIT) != 0;
            let reset_sid = self.apply_input_block_state(&mut st, blocked);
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
                reset_sid,
            )
        };
        if let Some(sid) = reset_sid {
            let _ = self.host.reset_session(sid, false);
        }
        #[cfg(windows)]
        self.push_activation_status_data(
            data.client_token,
            &status,
            _traditional,
            _input_blocked,
        );
        Some(status)
    }

    fn handle_input_state_report(&self, pid: u32, disabled: bool, _reason: u8, mask: u64) {
        let reset_sid = {
            let mut st = self.lock_state();
            let active_pid = (st.active_client >> 32) as u32;
            if pid != 0 && active_pid != 0 && pid != active_pid {
                return;
            }
            let blocked = disabled || (mask & INPUT_SCOPE_PASSWORD_BIT) != 0;
            self.apply_input_block_state(&mut st, blocked)
        };
        if let Some(sid) = reset_sid {
            let _ = self.host.reset_session(sid, false);
        }
    }

    fn handle_focus_lost(&self, client_token: u64, reason: FocusLostReason) {
        if matches!(reason, FocusLostReason::CtxLost) {
            return;
        }
        let sid = {
            let mut st = self.lock_state();
            if client_token != 0 && st.active_client != 0 && client_token != st.active_client {
                return;
            }
            self.reset_ui_composition(&mut st, true, true)
        };
        let _ = self.host.reset_session(sid, false);
    }

    fn handle_ime_activated(&self, client_token: u64) -> Option<StatusUpdateData> {
        let (status, _traditional, _input_blocked) = {
            let mut st = self.lock_state();
            st.ime_active = true;
            if let Some(caps) = query_caps_lock_state() {
                st.caps_lock = caps;
            }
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
        let sid = {
            let mut st = self.lock_state();
            if client_token != 0 && st.active_client != 0 && client_token != st.active_client {
                return;
            }
            self.reset_ui_composition(&mut st, true, true)
        };
        let _ = self.host.reset_session(sid, false);
    }

    fn handle_mode_notify(&self, _flags: u32) {}

    fn handle_toggle_mode(&self) -> (Option<StatusUpdateData>, String) {
        let committed = self.commit_pending_on_deactivate();
        let mut st = self.lock_state();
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
        let committed = if !chinese_mode {
            self.commit_pending_on_deactivate()
        } else {
            String::new()
        };
        let mut st = self.lock_state();
        st.chinese_mode = chinese_mode;
        let status = self.build_status(&st);
        self.broadcast_state(&st);
        (Some(status), committed)
    }

    fn handle_menu_command(&self, command: &str) -> Option<StatusUpdateData> {
        match command {
            "toggle_mode" => return self.handle_toggle_mode().0,
            "toggle_s2t" => self.toggle_traditional(),
            "scheme_tiger" => self.switch_input_scheme(InputScheme::Tiger),
            "scheme_mohu_zrm" => self.switch_input_scheme(InputScheme::MohuZrm),
            "toggle_scheme" => {
                let next = match self.active_scheme() {
                    InputScheme::Tiger if self.host.engine().has_scheme(InputScheme::MohuZrm) => {
                        InputScheme::MohuZrm
                    }
                    _ => InputScheme::Tiger,
                };
                self.switch_input_scheme(next);
            }
            "open_settings" | "settings" => self.open_data_dir(),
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
        let sid = {
            let mut st = self.lock_state();
            self.reset_ui_composition(&mut st, false, false)
        };
        let _ = self.host.reset_session(sid, false);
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
        let (sid, blocked, action) = {
            let mut st = self.lock_state();
            self.dismiss_menu_if_open(&mut st);
            let sid = st.active_session_id;
            let blocked = st.input_blocked;
            let in_amend = Self::in_amend_mode(&st.last_snapshot);
            let sel = st.selected;
            st.clear_staged_refined();
            let vk = data.trigger_key as u32;
            let shift = is_shift_held(data.modifiers);
            let shortcut = is_shortcut_held(data.modifiers);
            let action = match vk {
                keymap::VK_RETURN => TigerKeyAction::Enter,
                keymap::VK_ESCAPE => TigerKeyAction::Escape,
                keymap::VK_SPACE => {
                    if !in_amend && sel > 0 {
                        TigerKeyAction::SelectCandidate { index: sel + 1 }
                    } else {
                        TigerKeyAction::Space
                    }
                }
                _ => {
                    if !shortcut
                        && let Some(ch) = vk_to_ascii(vk, shift, st.caps_lock)
                    {
                        TigerKeyAction::Char { ch }
                    } else if !in_amend && sel > 0 {
                        TigerKeyAction::SelectCandidate { index: sel + 1 }
                    } else {
                        TigerKeyAction::Space
                    }
                }
            };
            (sid, blocked, action)
        };

        let snap = self.host.process_key(sid, action, blocked)?;
        let committed = snap.committed.clone().unwrap_or_default();
        let raw_comp = if !snap.preedit_segments.is_empty() || !snap.raw_display.is_empty() {
            Self::format_preedit(&snap)
        } else {
            String::new()
        };

        let mut st = self.lock_state();
        let (new_comp, _) = Self::host_composition_text(&st, &raw_comp);
        if st.active_session_id == sid {
            if !committed.is_empty() {
                st.recent_commit_chars = committed.chars().count();
            }
            if st.ime_active && st.should_apply_snapshot(&snap) {
                st.last_revision = snap.revision;
                st.clear_staged_refined();
                st.last_snapshot = Some(snap);
                st.selected = 0;
                st.hover = -1;
                self.emit_candidates_ui(&mut st);
            }
        }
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
        let (sid, active_client, blocked) = {
            let mut st = self.lock_state();
            st.clear_staged_refined();
            self.dismiss_menu_if_open(&mut st);
            (st.active_session_id, st.active_client, st.input_blocked)
        };
        if blocked {
            return;
        }
        let idx_1based = (page_local_index as usize) + 1;
        let Some(snap) = self.host.process_key(
            sid,
            TigerKeyAction::SelectCandidate { index: idx_1based },
            false,
        ) else {
            return;
        };
        let committed = snap.committed.clone().unwrap_or_default();
        let has_new = !snap.preedit_segments.is_empty() || !snap.raw_display.is_empty();
        let raw_comp = has_new.then(|| Self::format_preedit(&snap));

        let commit_frame = {
            let mut st = self.lock_state();
            let old_preedit = st.last_snapshot.as_ref().map(Self::format_preedit);
            let new_comp = raw_comp
                .as_deref()
                .map(|raw| Self::host_composition_text(&st, raw).0);
            let mut applied = false;
            if st.active_session_id == sid {
                if !committed.is_empty() {
                    st.recent_commit_chars = committed.chars().count();
                }
                if st.ime_active && st.should_apply_snapshot(&snap) {
                    st.last_revision = snap.revision;
                    st.clear_staged_refined();
                    st.last_snapshot = Some(snap);
                    st.selected = 0;
                    st.hover = -1;
                    applied = true;
                    self.emit_candidates_ui(&mut st);
                }
            }
            // Only push to the globally active client if focus has NOT moved to another window
            // or a password/disabled field while `process_key` ran unlocked (fixes P0-2).
            let same_live_target = st.ime_active
                && !st.input_blocked
                && st.active_session_id == sid
                && st.active_client == active_client;
            let commit_frame = (same_live_target && !committed.is_empty()).then(|| {
                encode_commit_text(
                    &committed,
                    new_comp.as_deref(),
                    false,
                    st.chinese_mode,
                    has_new,
                )
            });
            // In Amend mode (`digit_pins_only`), clicking a candidate pins the character without
            // committing: sync host inline composition ONLY when the snapshot was accepted
            // (`applied == true`), serialized under `CoordState` and targeted strictly to the
            // active client so a stale pin can neither resurrect committed preedit nor leak to
            // unrelated Windows clients.
            if applied
                && same_live_target
                && committed.is_empty()
                && has_new
                && !st.uses_window_preedit()
                && old_preedit != raw_comp
                && let Some(raw) = raw_comp.as_deref()
            {
                let frame = encode_update_composition(raw, raw.encode_utf16().count() as u32);
                self.push_composition_to_client(active_client, &frame);
            }
            commit_frame
        };
        if let Some(frame) = commit_frame {
            self.push_server.push_commit_to_active(&frame);
        }
    }

    fn handle_candidate_scroll(&self, delta: i32) {
        let action = if delta > 0 {
            TigerKeyAction::PagePrev
        } else {
            TigerKeyAction::PageNext
        };
        self.step_candidate_page(action, None, false);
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

    fn handle_client_disconnected(&self) {
        let mut st = self.lock_state();
        st.host_inline_preedit = true;
        self.dismiss_menu_if_open(&mut st);
    }

    fn handle_ext(&self, kind: &str, body: &[u8]) {
        match kind {
            "host.surrounding_left" => {
                if let Ok(text) = std::str::from_utf8(body) {
                    let mut st = self.lock_state();
                    if !st.input_blocked && !Self::has_preedit(&st.last_snapshot) {
                        st.recent_commit_chars = 0;
                        let _ = self.host.sync_context(st.active_session_id, text);
                    }
                }
            }
            "host.display" => {
                #[derive(Deserialize)]
                struct HostDisplayReq {
                    #[serde(default)]
                    inline_preedit: Option<bool>,
                    #[serde(default)]
                    work: Option<[i32; 4]>,
                }
                let Ok(req) = serde_json::from_slice::<HostDisplayReq>(body) else {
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
                if let Some(inline) = req.inline_preedit {
                    let mut st = self.lock_state();
                    if st.host_inline_preedit != inline {
                        st.host_inline_preedit = inline;
                        if Self::has_preedit(&st.last_snapshot) {
                            self.emit_candidates_ui(&mut st);
                        }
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
        let items = {
            let st = self.lock_state();
            self.build_self_drawn_main_menu(&st)
        };
        let nodes: Vec<MenuNode> = items.into_iter().map(menu_spec_to_node).collect();
        encode_menu_show(&nodes)
    }

    fn handle_menu_action_id(&self, id: i32) {
        if let Some(MenuKind::Command(cmd)) = MenuKind::from_menu_id(id) {
            self.execute_menu_cmd(cmd);
        } else {
            debug!("Unknown menu action id: {id}");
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

fn menu_spec_to_node(spec: MenuItemSpec) -> MenuNode {
    MenuNode {
        id: spec.kind.to_menu_id(),
        separator: spec.kind == MenuKind::Separator,
        checked: spec.checked,
        disabled: !spec.enabled,
        label: spec.label,
        children: spec.children.into_iter().map(menu_spec_to_node).collect(),
    }
}

fn clean_comment(raw: &str) -> String {
    raw.trim().to_string()
}

/// Build the `wind_ui::langbar_icon::IconSpec` for Windows taskbar / language-bar SHM rendering.
#[cfg(any(windows, test))]
fn build_icon_spec(status: &StatusUpdateData) -> IconSpec {
    let effective_chinese = status.chinese_mode && !status.caps_lock;
    IconSpec {
        label: status.icon_label.clone(),
        punct: if effective_chinese {
            PunctBadge::Chinese
        } else {
            PunctBadge::None
        },
        full_width: status.full_width,
        dimmed: false,
        frame: 0,
        english: !effective_chinese,
    }
}

fn scheme_display_name(scheme: InputScheme) -> &'static str {
    match scheme {
        InputScheme::Tiger => "虎码整句混输",
        InputScheme::MohuZrm => "魔虎·自然码",
    }
}

fn scheme_mode_name(scheme: InputScheme) -> &'static str {
    match scheme {
        InputScheme::Tiger => "虎码中英混输",
        InputScheme::MohuZrm => "魔虎·自然码混输",
    }
}

fn scheme_icon_label(scheme: InputScheme) -> &'static str {
    match scheme {
        InputScheme::Tiger => "虎",
        InputScheme::MohuZrm => "魔",
    }
}

fn build_langbar_tooltip(
    status: &StatusUpdateData,
    scheme: InputScheme,
    traditional: bool,
    input_blocked: bool,
) -> String {
    let prefix = match scheme {
        InputScheme::Tiger => "虎码整句输入法",
        InputScheme::MohuZrm => "魔虎·自然码输入法",
    };
    if input_blocked {
        format!("{prefix} (安全输入/已禁用)")
    } else if status.caps_lock {
        format!("{prefix} (大写锁定)")
    } else if !status.chinese_mode {
        format!("{prefix} (英文)")
    } else if traditional {
        format!("{prefix} (繁体)")
    } else {
        format!("{prefix} (中文)")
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
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::mpsc;
    use tiger_core::neural::test_helpers::{build_deterministic_tgrnn03_for_chars, fusion_params};
    use tiger_core::neural::TinyTransformerLm;
    use tiger_core::{Engine, ModelSelection};
    use tiger_types::CandidateOverrideKind;
    use wind_bridge::push::PushConfig;
    use wind_ipc::protocol::{MOD_ALT, MOD_LCTRL, MOD_RCTRL, MOD_SHORTCUT};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn vk(ch: u8) -> u32 {
        keymap::VK_A + (ch.to_ascii_uppercase() - b'A') as u32
    }

    fn key_down(vk: u32) -> KeyEventData {
        key_down_with_mods(vk, 0)
    }

    fn key_down_with_mods(vk: u32, modifiers: u32) -> KeyEventData {
        KeyEventData {
            key_code: vk,
            scan_code: 0,
            modifiers,
            event_type: EVENT_KEY_DOWN,
            toggles: 0,
            event_seq: 1,
            prev_char: 0,
            seq_char: 0,
        }
    }

    fn type_keys(coord: &TigerCoordinator, keys: &str) {
        for b in keys.bytes() {
            let _ = coord.handle_key_event(&key_down(vk(b)));
        }
    }

    fn focus_data(client_token: u64, input_scope_mask: u64) -> FocusData {
        FocusData {
            x: 100,
            y: 100,
            height: 20,
            composition_start_x: 0,
            composition_start_y: 0,
            client_token,
            input_scope_mask,
            disabled: false,
            reason: 0,
            caret_source: 0,
            bundle_id: String::new(),
            window_class: String::new(),
            window_title: String::new(),
        }
    }

    fn menu_id(cmd: MenuCmd) -> i32 {
        MenuKind::Command(cmd).to_menu_id()
    }

    fn load_repo_engine() -> Arc<Engine> {
        let data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../data");
        Arc::new(
            Engine::load_from_dir_with_options(
                &data_dir,
                None,
                ModelSelection::Disabled,
                &[],
                ModelSelection::Disabled,
                &[],
            )
            .expect("load core.tigerdict from repo data/"),
        )
    }

    type TestCoordTuple = (
        Arc<TigerCoordinator>,
        mpsc::Receiver<UiCommand>,
        Option<mpsc::Receiver<Vec<u8>>>,
        TempDirGuard,
    );

    fn make_coordinator_with_engine(
        engine: Arc<Engine>,
        focus_token: Option<u64>,
    ) -> TestCoordTuple {
        let host = Arc::new(AsyncEngineHost::new(engine));
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let push = Arc::new(PushServer::new(PushConfig {
            suffix: format!("_test_{seq}"),
            write_timeout_ms: 1000,
        }));
        let push_rx = focus_token.map(|tok| push.attach_capture_client(tok));
        let (tx, rx) = mpsc::channel();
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
            UiSender::new(tx, None),
            test_dir,
            Vec::new(),
            None,
            false,
            None,
        );
        if let Some(tok) = focus_token {
            let _ = coord.handle_focus_gained(&focus_data(tok, 0));
            while rx.try_recv().is_ok() {}
            if let Some(ref prx) = push_rx {
                while prx.try_recv().is_ok() {}
            }
        }
        (coord, rx, push_rx, guard)
    }

    fn make_test_coordinator() -> (Arc<TigerCoordinator>, mpsc::Receiver<UiCommand>, TempDirGuard) {
        let (coord, rx, _, guard) = make_coordinator_with_engine(load_repo_engine(), None);
        while rx.try_recv().is_ok() {}
        (coord, rx, guard)
    }

    fn make_synthetic_coordinator(
        engine: Arc<Engine>,
    ) -> (
        Arc<TigerCoordinator>,
        mpsc::Receiver<UiCommand>,
        mpsc::Receiver<Vec<u8>>,
        TempDirGuard,
    ) {
        let (coord, rx, push_rx, guard) = make_coordinator_with_engine(engine, Some(1));
        (coord, rx, push_rx.unwrap(), guard)
    }

    fn drain_latest_update(
        rx: &mpsc::Receiver<UiCommand>,
    ) -> Option<(Vec<CandidateItem>, Option<PreeditView>, usize, usize)> {
        let mut latest = None;
        while let Ok(cmd) = rx.try_recv() {
            if let UiCommand::UpdateCandidates {
                candidates,
                preedit_view,
                page,
                total_pages,
                ..
            } = cmd
            {
                latest = Some((candidates, preedit_view.map(|b| *b), page, total_pages));
            }
        }
        latest
    }

    fn drain_latest_cands(rx: &mpsc::Receiver<UiCommand>) -> Option<Vec<String>> {
        drain_latest_update(rx).map(|(c, _, _, _)| c.into_iter().map(|i| i.text).collect())
    }

    fn drain_menu(rx: &mpsc::Receiver<UiCommand>) -> Option<Vec<MenuItemSpec>> {
        let mut last = None;
        while let Ok(cmd) = rx.try_recv() {
            if let UiCommand::ShowCandidateMenu { items, .. } = cmd {
                last = Some(items);
            }
        }
        last
    }

    fn wait_refined_cmd(
        rx: &mpsc::Receiver<UiCommand>,
        min_rev: u64,
    ) -> (Vec<CandidateItem>, usize, RefinedAckToken) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            match rx.recv_timeout(std::time::Duration::from_millis(50)) {
                Ok(UiCommand::UpdateCandidates {
                    candidates,
                    selected,
                    refined_ack: Some(token),
                    ..
                }) if token.revision >= min_rev => return (candidates, selected, token),
                Ok(_) => continue,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        panic!("timed out waiting for UpdateCandidates with refined_ack >= {min_rev}");
    }

    fn wait_ready_rev(ready_rev: &AtomicU64, min_rev: u64) -> u64 {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let r = ready_rev.load(Ordering::Acquire);
            if r >= min_rev {
                return r;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for Stage-2 worker readiness >= {min_rev}"
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    #[test]
    fn typing_emits_composition_and_candidates_then_space_commits() {
        let (coord, rx, _dir) = make_test_coordinator();
        assert!(matches!(
            coord.handle_key_event(&key_down(vk(b'j'))),
            BridgeKeyAction::UpdateComposition { .. }
        ));
        assert!(matches!(
            coord.handle_key_event(&key_down(vk(b'x'))),
            BridgeKeyAction::UpdateComposition { .. }
        ));
        let cands = drain_latest_cands(&rx).expect("UpdateCandidates");
        assert_eq!(cands[0], "你", "expected 'jx' to decode to '你'");

        let commit = coord.handle_key_event(&key_down(keymap::VK_SPACE));
        assert!(matches!(commit, BridgeKeyAction::InsertText { ref text, .. } if text == "你"));
        assert!(
            rx.try_iter().any(|cmd| matches!(cmd, UiCommand::HideCandidates)),
            "expected HideCandidates after commit"
        );
    }

    #[test]
    fn reverse_lookup_and_host_inline_preedit_placeholder_contracts() {
        let (coord, rx, _dir) = make_test_coordinator();

        // Reverse lookup keeps raw ASCII composition (no WYSIWYG), including `'` separator.
        let mut expected = String::new();
        for (k, ch) in [
            (keymap::VK_BACKTICK, '`'),
            (vk(b't'), 't'),
            (vk(b'a'), 'a'),
            (vk(b'o'), 'o'),
            (keymap::VK_QUOTE, '\''),
            (vk(b't'), 't'),
            (vk(b'i'), 'i'),
            (vk(b'e'), 'e'),
        ] {
            expected.push(ch);
            let act = coord.handle_key_event_policed(&key_down(k));
            assert!(matches!(act, BridgeKeyAction::UpdateComposition { ref text, .. } if *text == expected));
        }
        let mut last = None;
        while let Ok(cmd) = rx.try_recv() {
            if let UiCommand::UpdateCandidates { preedit, preedit_host_owned, candidates, .. } = cmd {
                let top1 = candidates.first().map(|c| c.text.clone()).unwrap_or_default();
                last = Some((preedit, preedit_host_owned, top1));
            }
        }
        let (pre, host_owned, top1) = last.unwrap();
        assert_eq!(pre, "`tao'tie");
        assert!(host_owned);
        assert!(top1.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)));

        // `;` in reverse lookup commits `#1` and appends `；`.
        let semi = coord.handle_key_event_policed(&key_down(keymap::VK_SEMICOLON));
        assert!(matches!(semi, BridgeKeyAction::InsertText { ref text, .. } if text.ends_with('；')));

        // `host.display` with `inline_preedit: false` moves preedit into candidate window + placeholder.
        coord.handle_ext("host.display", br#"{"inline_preedit":false}"#);
        assert!(coord.preedit_uses_placeholder());
        for k in [keymap::VK_BACKTICK, vk(b't')] {
            let act = coord.handle_key_event_policed(&key_down(k));
            assert!(matches!(
                act,
                BridgeKeyAction::UpdateComposition { ref text, caret_pos: 0 }
                    if text == COMPOSITION_PLACEHOLDER
            ));
        }
        let mut saw_window_preedit = false;
        while let Ok(cmd) = rx.try_recv() {
            if let UiCommand::UpdateCandidates { preedit, preedit_host_owned: false, .. } = cmd
                && preedit == "`t"
            {
                saw_window_preedit = true;
            }
        }
        assert!(saw_window_preedit);

        // Escape clears, then `;` + barrier `Shift+A` returns placeholder new_composition.
        let _ = coord.handle_key_event_policed(&key_down(keymap::VK_ESCAPE));
        let _ = coord.handle_key_event_policed(&key_down(keymap::VK_SEMICOLON));
        let res = coord
            .handle_commit_request(&CommitRequestData {
                barrier_seq: 99,
                trigger_key: keymap::VK_A as u16,
                modifiers: MOD_SHIFT,
                input_buffer: String::new(),
            })
            .unwrap();
        assert_eq!(res.new_composition, COMPOSITION_PLACEHOLDER);

        coord.handle_client_disconnected();
        assert!(!coord.preedit_uses_placeholder());
    }

    #[test]
    fn mode_toggles_shift_tap_password_and_shortcut_boundaries() {
        let (coord, _rx, _dir) = make_test_coordinator();

        // Mode toggle -> English passthrough -> back to Chinese.
        assert!(!coord.handle_toggle_mode().0.unwrap().chinese_mode);
        assert!(matches!(
            coord.handle_key_event(&key_down(keymap::VK_A)),
            BridgeKeyAction::PassThrough
        ));
        assert!(coord.handle_toggle_mode().0.unwrap().chinese_mode);

        // Empty verbatim quote capsule `'` cleared on solitary Shift key-up.
        assert!(matches!(
            coord.handle_key_event(&key_down(keymap::VK_QUOTE)),
            BridgeKeyAction::UpdateComposition { .. }
        ));
        let shift_up = |vk_code: u32, mods: u32| KeyEventData {
            key_code: vk_code,
            scan_code: 0,
            modifiers: mods,
            event_type: EVENT_KEY_UP,
            toggles: 0,
            event_seq: 2,
            prev_char: 0,
            seq_char: 0,
        };
        assert!(matches!(
            coord.handle_key_event(&shift_up(keymap::VK_LSHIFT, 0)),
            BridgeKeyAction::ClearComposition
        ));
        // Generic VK_SHIFT with MOD_LCTRL must NOT toggle; clean generic VK_SHIFT restores Chinese.
        assert!(matches!(
            coord.handle_key_event(&shift_up(keymap::VK_SHIFT, MOD_SHIFT | MOD_LCTRL)),
            BridgeKeyAction::PassThrough
        ));
        assert!(!coord.lock_state().chinese_mode);
        assert!(matches!(
            coord.handle_key_event(&shift_up(keymap::VK_SHIFT, MOD_SHIFT)),
            BridgeKeyAction::StatusUpdate(ref s) if s.chinese_mode
        ));

        // Password field blocks interception and clears preedit; leaving restores decoding.
        let _ = coord.handle_key_event(&key_down(vk(b'j')));
        coord.handle_input_state_report(1, false, 0, INPUT_SCOPE_PASSWORD_BIT);
        assert!(matches!(
            coord.handle_key_event(&key_down(vk(b'x'))),
            BridgeKeyAction::PassThrough
        ));
        coord.handle_input_state_report(1, false, 0, 0);
        assert!(matches!(
            coord.handle_key_event(&key_down(vk(b'j'))),
            BridgeKeyAction::UpdateComposition { .. }
        ));
        let _ = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));

        // Shift+/ commits `？` from Idle and during composition; bare `/` enters QuickSymbol.
        let q = key_down_with_mods(keymap::VK_SLASH, MOD_SHIFT | MOD_LSHIFT);
        assert!(matches!(
            coord.handle_key_event_policed(&q),
            BridgeKeyAction::InsertText { ref text, new_composition: None, .. } if text == "？"
        ));
        type_keys(&coord, "jx");
        assert!(matches!(
            coord.handle_key_event_policed(&q),
            BridgeKeyAction::InsertText { ref text, new_composition: None, .. } if text == "你？"
        ));
        assert!(matches!(
            coord.handle_key_event_policed(&key_down(keymap::VK_SLASH)),
            BridgeKeyAction::UpdateComposition { ref text, .. } if text == "/"
        ));
        let _ = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));

        // Bare Option preserves preedit; real host shortcut commits top-1.
        type_keys(&coord, "jx");
        assert!(matches!(
            coord.handle_key_event(&key_down_with_mods(0xA4, MOD_ALT)),
            BridgeKeyAction::PassThrough
        ));
        assert!(TigerCoordinator::has_preedit(&coord.lock_state().last_snapshot));
        assert!(matches!(
            coord.handle_key_event(&key_down_with_mods(vk(b'v'), MOD_SHORTCUT)),
            BridgeKeyAction::InsertText { ref text, .. } if text == "你"
        ));

        // Barrier commit respects L/R Shift and ignores shortcut VK letters.
        for mods in [MOD_LSHIFT, MOD_RSHIFT] {
            type_keys(&coord, "jx");
            let res = coord
                .handle_commit_request(&CommitRequestData {
                    barrier_seq: 1,
                    trigger_key: keymap::VK_SLASH as u16,
                    modifiers: mods,
                    input_buffer: String::new(),
                })
                .unwrap();
            assert_eq!(res.text, "你？");
        }
        for mods in [MOD_SHORTCUT, MOD_LCTRL, MOD_RCTRL] {
            type_keys(&coord, "jx");
            let res = coord
                .handle_commit_request(&CommitRequestData {
                    barrier_seq: 2,
                    trigger_key: vk(b'v') as u16,
                    modifiers: mods,
                    input_buffer: String::new(),
                })
                .unwrap();
            assert_eq!(res.text, "你");
            assert!(res.new_composition.is_empty());
        }
    }

    #[test]
    fn wire_hotkeys_idle_passthrough_punct_and_empty_preedit_keys() {
        let (coord, rx, _dir) = make_test_coordinator();

        let frames = TigerCoordinator::idle_passthrough_punct_sync_frames();
        let expected_val = encode_custom_en_punct_value(IDLE_PASSTHROUGH_PUNCT_CHARS);
        assert_eq!(expected_val[0] as usize, IDLE_PASSTHROUGH_PUNCT_CHARS.len());
        assert_eq!(frames[0], encode_sync_config(CONFIG_KEY_CN_PASSTHROUGH_PUNCT, &expected_val));
        assert_eq!(frames[1], encode_sync_config(CONFIG_KEY_EN_PASSTHROUGH_PUNCT, &expected_val));

        let status = coord.build_status(&coord.lock_state());
        for expected in [
            0x0011_00A0, 0x0021_00A1, 0x0001_00A0, 0x0001_00A1, 0x0001_0010,
            keymap::VK_LSHIFT, keymap::VK_RSHIFT,
        ] {
            assert!(status.key_up_hotkeys.contains(&expected));
        }

        for (vk_code, mods) in [
            (keymap::VK_TAB, 0),
            (keymap::VK_TAB, MOD_SHIFT | MOD_LSHIFT),
            (keymap::VK_LEFT, 0),
            (keymap::VK_LEFT, MOD_SHIFT | MOD_LSHIFT),
            (keymap::VK_RIGHT, 0),
            (keymap::VK_RIGHT, MOD_SHIFT | MOD_LSHIFT),
            (keymap::VK_UP, 0),
            (keymap::VK_DOWN, 0),
            (keymap::VK_HOME, 0),
            (keymap::VK_END, 0),
            (keymap::VK_SPACE, 0),
            (keymap::VK_RETURN, 0),
            (keymap::VK_ESCAPE, 0),
            (keymap::VK_MINUS, 0),
            (keymap::VK_EQUAL, 0),
            (keymap::VK_1, 0),
            (keymap::VK_9, 0),
        ] {
            assert!(matches!(
                coord.handle_key_event(&key_down_with_mods(vk_code, mods)),
                BridgeKeyAction::PassThrough
            ));
        }
        assert!(!rx.try_iter().any(|c| matches!(c, UiCommand::UpdateCandidates { .. })));
    }

    #[test]
    fn quote_pairing_history_and_multi_char_backspace_undo() {
        let (coord, _rx, _dir) = make_test_coordinator();
        let dbl_quote = key_down_with_mods(keymap::VK_QUOTE, MOD_SHIFT);

        assert!(matches!(
            coord.handle_key_event(&dbl_quote),
            BridgeKeyAction::InsertText { ref text, .. } if text == "“"
        ));
        type_keys(&coord, "jxbh");
        let _ = coord.handle_key_event(&key_down(keymap::VK_SPACE));
        let _ = coord.handle_key_event(&key_down(keymap::VK_SPACE));
        let _ = coord.handle_key_event(&key_down(keymap::VK_0 + 3));
        let mut dot = key_down(keymap::VK_PERIOD);
        dot.prev_char = b'3' as u16;
        assert!(matches!(
            coord.handle_key_event(&dot),
            BridgeKeyAction::InsertText { ref text, .. } if text == "."
        ));
        let _ = coord.handle_key_event(&key_down(keymap::VK_0 + 1));
        let _ = coord.handle_key_event(&key_down(keymap::VK_0 + 4));
        assert!(matches!(
            coord.handle_key_event(&dbl_quote),
            BridgeKeyAction::InsertText { ref text, .. } if text == "”"
        ));
        let sid = coord.lock_state().active_session_id;
        let hist = coord.host.snapshot(sid).unwrap().committed_history;
        assert!(hist.contains("你好") && hist.ends_with("3.14”"), "hist={hist}");

        // Multi-char barrier commit + idle Backspace undo + digit barrier commit.
        let _ = coord.host.reset_session(sid, true);
        type_keys(&coord, "jxbh");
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
        let _ = coord.handle_key_event(&key_down(keymap::VK_BACK));
        let _ = coord.handle_key_event(&key_down(keymap::VK_BACK));
        assert!(coord.host.snapshot(sid).unwrap().committed_history.is_empty());

        type_keys(&coord, "jx");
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
    fn menu_escape_prefs_packs_langbar_and_unified_menu_ids() {
        let (coord, rx, _dir) = make_test_coordinator();

        // Candidate menu opens via ext, first Esc closes menu only, second Esc clears preedit.
        type_keys(&coord, "jx");
        while rx.try_recv().is_ok() {}
        coord.handle_ext("menu.open", br#"{"target":0,"x":100,"y":120}"#);
        assert!(coord.lock_state().menu_open);
        assert!(matches!(rx.try_recv(), Ok(UiCommand::ShowCandidateMenu { .. })));
        assert!(matches!(
            coord.handle_key_event(&key_down(keymap::VK_ESCAPE)),
            BridgeKeyAction::Consumed
        ));
        assert!(!coord.lock_state().menu_open);
        assert!(matches!(rx.try_recv(), Ok(UiCommand::HideMenu)));
        assert!(matches!(
            coord.handle_key_event(&key_down(keymap::VK_ESCAPE)),
            BridgeKeyAction::ClearComposition
        ));

        // Right-clicking blank background or taskbar opens main menu; MenuAction toggles mode.
        while rx.try_recv().is_ok() {}
        coord.handle_show_context_menu(500, 1020);
        assert!(coord.lock_state().menu_open);
        assert!(matches!(rx.try_recv(), Ok(UiCommand::ShowCandidateMenu { .. })));
        coord.handle_ui_event(UiEvent::MenuAction(MenuKind::Command(MenuCmd::SchemaEnglish)));
        assert!(!coord.lock_state().chinese_mode);
        let _ = coord.handle_toggle_mode();

        // Unified MenuKind::to_menu_id() drives theme, layout, traditional, and pack toggles.
        assert!(!coord.query_menu_encoded(false).is_empty());
        coord.handle_menu_action_id(menu_id(MenuCmd::ThemeSelect(2))); // jade
        coord.handle_menu_action_id(menu_id(MenuCmd::SchemaSelect(CUSTOM_SCHEMA_TOGGLE_VERTICAL)));
        let loaded = load_ui_prefs(&coord.user_dir);
        assert_eq!(loaded.theme, "jade");
        assert!(loaded.vertical_layout);

        let packs = coord.host.engine().list_packs();
        if let Some(first) = packs.first() {
            let was = first.enabled;
            let pid = menu_id(MenuCmd::SchemaSelect(CUSTOM_SCHEMA_PACK_OFFSET));
            coord.handle_menu_action_id(pid);
            assert_eq!(coord.host.engine().enabled_packs().contains(&first.id), !was);
            coord.handle_menu_action_id(pid);
            assert_eq!(coord.host.engine().enabled_packs().contains(&first.id), was);
        }

        // LangBar IconSpec & tooltip track Chinese / Traditional / English modes.
        let check_status = |label: &str, english: bool, tip: &str| {
            let st = coord.lock_state();
            let s = coord.build_status(&st);
            let spec = build_icon_spec(&s);
            assert_eq!(spec.label, label);
            assert_eq!(spec.english, english);
            assert_eq!(
                build_langbar_tooltip(
                    &s,
                    InputScheme::Tiger,
                    coord.host.default_config().traditional_output,
                    false
                ),
                tip
            );
        };
        check_status("虎", false, "虎码整句输入法 (中文)");
        coord.handle_menu_action_id(menu_id(MenuCmd::ToggleS2t));
        check_status("繁", false, "虎码整句输入法 (繁体)");
        let _ = coord.handle_toggle_mode();
        check_status("英", true, "虎码整句输入法 (英文)");
    }

    #[test]
    fn input_state_report_ignores_background_pid() {
        let (coord, _rx, _dir) = make_test_coordinator();
        let (fg_pid, bg_pid) = (4242u32, 9999u32);
        let fg_token = (u64::from(fg_pid) << 32) | 1;

        let _ = coord.handle_focus_gained(&focus_data(fg_token, INPUT_SCOPE_PASSWORD_BIT));
        assert!(coord.lock_state().input_blocked);
        coord.handle_input_state_report(bg_pid, false, 0, 0);
        assert!(coord.lock_state().input_blocked);

        coord.handle_input_state_report(fg_pid, false, 0, 0);
        assert!(!coord.lock_state().input_blocked);
        type_keys(&coord, "jx");
        coord.handle_input_state_report(bg_pid, true, 1, 0);
        assert!(!coord.lock_state().input_blocked);
        assert!(TigerCoordinator::has_preedit(&coord.lock_state().last_snapshot));
    }

    #[test]
    fn startup_layout_preedit_bar_flip_and_capslock_contracts() {
        let (coord, rx, _, _dir) = make_coordinator_with_engine(load_repo_engine(), None);
        let cmds: Vec<UiCommand> = rx.try_iter().collect();
        assert!(cmds.iter().any(|c| matches!(c, UiCommand::SetTheme(_))));
        assert!(cmds.iter().any(|c| matches!(c, UiCommand::SetCandidateFlipWhenAbove(true))));
        assert!(cmds.iter().any(|c| matches!(c, UiCommand::SetCandidateSwapWhenAbove(true))));
        assert!(!coord.lock_state().ime_active);
        assert!(!coord.build_status(&coord.lock_state()).toolbar_visible);

        // Focus loss clears ime_active; typing recovers it.
        coord.handle_focus_lost(0, FocusLostReason::Thread);
        assert!(!coord.lock_state().ime_active);
        let act1 = coord.handle_key_event_policed(&key_down(vk(b'j')));
        assert!(coord.lock_state().ime_active);
        assert!(matches!(
            act1,
            BridgeKeyAction::UpdateComposition { ref text, caret_pos }
                if text != COMPOSITION_PLACEHOLDER && caret_pos > 0
        ));
        let _ = coord.handle_key_event_policed(&key_down(vk(b'x')));

        // Preedit bar toggle switches to placeholder + persists; vertical flip inverts Up/Down.
        coord.handle_menu_action_id(menu_id(MenuCmd::SchemaSelect(CUSTOM_SCHEMA_TOGGLE_PREEDIT_BAR)));
        assert!(load_ui_prefs(&coord.user_dir).show_preedit_in_window);
        assert!(coord.preedit_uses_placeholder());
        assert!(matches!(
            coord.handle_key_event_policed(&key_down(vk(b'b'))),
            BridgeKeyAction::UpdateComposition { ref text, caret_pos: 0 }
                if text == COMPOSITION_PLACEHOLDER
        ));
        let _ = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));

        coord.handle_menu_action_id(menu_id(MenuCmd::SchemaSelect(CUSTOM_SCHEMA_TOGGLE_VERTICAL)));
        type_keys(&coord, "jx");
        coord.handle_ui_event(UiEvent::CandidateFlipped(true));
        let _ = coord.handle_key_event(&key_down(keymap::VK_UP));
        assert_eq!(coord.lock_state().selected, 1);
        let _ = coord.handle_key_event(&key_down(keymap::VK_DOWN));
        assert_eq!(coord.lock_state().selected, 0);
        coord.handle_menu_action_id(menu_id(MenuCmd::SchemaSelect(CUSTOM_SCHEMA_TOGGLE_VERTICAL)));
        assert!(!coord.lock_state().candidates_flipped);

        // Teardown paths clear `candidates_flipped`.
        for reset in [
            |c: &TigerCoordinator| c.handle_composition_terminated(),
            |c: &TigerCoordinator| c.handle_focus_lost(0, FocusLostReason::Thread),
            |c: &TigerCoordinator| c.handle_ime_deactivated(0),
        ] {
            coord.handle_ui_event(UiEvent::CandidateFlipped(true));
            reset(&coord);
            assert!(!coord.lock_state().candidates_flipped);
        }

        // CapsLock from Idle passes through and shows "A" / "大写锁定".
        let mut caps_a = key_down(keymap::VK_A);
        caps_a.toggles = TOGGLE_CAPSLOCK;
        assert!(matches!(coord.handle_key_event(&caps_a), BridgeKeyAction::PassThrough));
        let status = coord.build_status(&coord.lock_state());
        assert_eq!(status.icon_label, "A");
        assert!(!status.chinese_punct);
        assert_eq!(
            build_langbar_tooltip(&status, InputScheme::Tiger, false, false),
            "虎码整句输入法 (大写锁定)"
        );

        // Theme switch toast uses Chinese display label.
        while rx.try_recv().is_ok() {}
        coord.handle_menu_action_id(menu_id(MenuCmd::ThemeSelect(3)));
        assert!(rx
            .try_iter()
            .any(|c| matches!(c, UiCommand::ShowToast { text, .. } if text.contains("现代简白"))));
    }

    #[test]
    fn concurrent_on_neural_refined_and_phase3_focus_loss_safety() {
        let (coord, rx, _dir) = make_test_coordinator();
        let sid = coord.lock_state().active_session_id;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let coord_bg = Arc::clone(&coord);

        let bg = std::thread::spawn(move || {
            let mut rev = 1u64;
            while !stop_bg.load(Ordering::Relaxed) {
                coord_bg.on_neural_refined(sid, rev);
                rev = rev.wrapping_add(1);
                std::thread::yield_now();
            }
        });

        let (done_tx, done_rx) = mpsc::channel();
        let coord_fg = Arc::clone(&coord);
        let fg = std::thread::spawn(move || {
            for round in 0..6u16 {
                type_keys(&coord_fg, "jx");
                assert!(matches!(
                    coord_fg.handle_key_event(&key_down(keymap::VK_SPACE)),
                    BridgeKeyAction::InsertText { ref text, .. } if text == "你"
                ));

                type_keys(&coord_fg, "jx");
                let res = coord_fg
                    .handle_commit_request(&CommitRequestData {
                        barrier_seq: 100 + round,
                        trigger_key: keymap::VK_SPACE as u16,
                        modifiers: 0,
                        input_buffer: String::new(),
                    })
                    .unwrap();
                assert_eq!(res.text, "你");

                type_keys(&coord_fg, "jx");
                coord_fg.handle_candidate_scroll(-120);
                coord_fg.handle_candidate_scroll(120);
                coord_fg.handle_candidate_select(0);
                assert!(coord_fg.host.snapshot(sid).unwrap().committed_history.ends_with('你'));
            }
            let _ = done_tx.send(());
        });

        done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("deadlock while committing concurrently with on_neural_refined");
        stop.store(true, Ordering::Relaxed);
        fg.join().unwrap();
        bg.join().unwrap();

        // Phase-3 concurrent focus loss never swallows commit; stale revision never regresses UI.
        type_keys(&coord, "jx");
        let commit_snap = coord.host.process_key_fast(sid, TigerKeyAction::Space, false).unwrap();
        coord.handle_focus_lost(0, FocusLostReason::Thread);
        coord.lock_state().chinese_mode = false;
        while rx.try_recv().is_ok() {}
        let action = coord.apply_snapshot_to_bridge_action(sid, true, commit_snap);
        assert!(matches!(
            action,
            BridgeKeyAction::InsertText { ref text, chinese_mode: false, .. } if text == "你"
        ));
        assert!(coord.lock_state().last_snapshot.is_none());
        assert!(!rx.try_iter().any(|c| matches!(c, UiCommand::UpdateCandidates { .. })));

        // Blocked input suppresses candidate click commit.
        coord.lock_state().chinese_mode = true;
        let _ = coord.host.reset_session(sid, true);
        type_keys(&coord, "jx");
        coord.refresh_active_candidates();
        coord.lock_state().input_blocked = true;
        coord.handle_candidate_select(0);
        assert!(coord.host.snapshot(sid).unwrap().committed_history.is_empty());
    }

    #[test]
    fn input_scheme_menu_and_mid_preedit_reload_sync() {
        let (coord, _rx, _dir) = make_test_coordinator();
        assert!(coord.host.engine().has_scheme(InputScheme::MohuZrm));

        let main_menu = coord.build_self_drawn_main_menu(&coord.lock_state());
        let scheme_sub = main_menu.iter().find(|i| i.label == "输入方案").unwrap();
        assert_eq!(scheme_sub.children.len(), 2);

        coord.handle_menu_action_id(menu_id(MenuCmd::SchemaSelect(CUSTOM_SCHEMA_SCHEME_MOHU_ZRM)));
        assert_eq!(coord.active_scheme(), InputScheme::MohuZrm);
        assert_eq!(coord.build_status(&coord.lock_state()).icon_label, "魔");
        type_keys(&coord, "ni");
        assert!(matches!(
            coord.handle_key_event(&key_down(keymap::VK_SPACE)),
            BridgeKeyAction::InsertText { ref text, .. } if text == "你"
        ));

        coord.handle_ui_event(UiEvent::MenuAction(MenuKind::Command(MenuCmd::SchemaSelect(
            CUSTOM_SCHEMA_SCHEME_TIGER,
        ))));
        assert_eq!(coord.active_scheme(), InputScheme::Tiger);
        assert_eq!(coord.handle_menu_command("toggle_scheme").unwrap().icon_label, "魔");
        assert_eq!(coord.handle_menu_command("scheme_tiger").unwrap().icon_label, "虎");

        // Mid-preedit scheme switch pushes updated inline composition; reload clamps missing scheme.
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let base_dir = std::env::temp_dir().join(format!("tiger_wind_reload_{}_{}", std::process::id(), seq));
        let (data_dir, user_dir) = (base_dir.join("data"), base_dir.join("user"));
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&user_dir).unwrap();
        let _guard = TempDirGuard(base_dir);
        std::fs::write(data_dir.join("tigress.dict.yaml"), "...\n甲\t100000\tab\n乙\t100000\tcd\n").unwrap();
        std::fs::write(data_dir.join("mohu_zrm.dict.yaml"), "...\n丙\t100000\tabcd\n").unwrap();
        std::fs::write(data_dir.join("en_lexicon.tsv"), "rust\trust\t-5.0\t1\n").unwrap();
        std::fs::write(data_dir.join("zh_lm.tsv"), "U\t甲\t-4.0\nU\t乙\t-4.0\nU\t丙\t-4.0\nB\t甲乙\t-2.0\n").unwrap();

        let host = Arc::new(AsyncEngineHost::from_dirs(data_dir.clone(), Some(user_dir.clone())).unwrap());
        let push = Arc::new(PushServer::new(PushConfig { suffix: format!("_rl_{seq}"), write_timeout_ms: 1000 }));
        let push_rx = push.attach_capture_client(1);
        let (tx, _rx2) = mpsc::channel();
        let c2 = TigerCoordinator::new(host, push, UiSender::new(tx, None), user_dir, Vec::new(), None, false, None);
        let _ = c2.handle_focus_gained(&focus_data(1, 0));
        type_keys(&c2, "abcd");
        assert_eq!(TigerCoordinator::format_preedit(c2.lock_state().last_snapshot.as_ref().unwrap()), "ab cd");
        while push_rx.try_recv().is_ok() {}

        c2.handle_menu_action_id(menu_id(MenuCmd::SchemaSelect(CUSTOM_SCHEMA_SCHEME_MOHU_ZRM)));
        assert!(push_rx.try_iter().any(|f| f == encode_update_composition("abcd", 4)));

        std::fs::remove_file(data_dir.join("mohu_zrm.dict.yaml")).unwrap();
        while push_rx.try_recv().is_ok() {}
        c2.handle_menu_action_id(menu_id(MenuCmd::ReloadConfig));
        assert_eq!(c2.active_scheme(), InputScheme::Tiger);
        let expected_tip = encode_sync_config(
            CONFIG_KEY_LANGBAR_TOOLTIP,
            &encode_utf16_le("虎码整句输入法 (中文)"),
        );
        assert!(push_rx.try_iter().any(|f| f == expected_tip));
    }

    #[test]
    fn smart_amend_slot_magnifier_preedit_view_chunks_editing_raw_relay_and_linux_panel() {
        let yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "开\t500000\tka\n开\t500000\tkafq\n",
            "卡\t200000\tka\n卡\t200000\tkabg\n",
            "发\t450000\tfa\n发\t450000\tfabg\n",
            "设\t400000\tfa\n设\t400000\tfas\n设\t400000\tfasw\n",
            "社\t350000\tfa\n社\t350000\tfas\n社\t350000\tfasq\n",
            "𠀀\t320000\tfa\n𠀀\t320000\tfam\n",
            "法\t300000\tfa\n法\t300000\tfab\n",
            "罚\t250000\tfa\n罚\t250000\tfac\n",
            "账\t420000\tzh\n账\t420000\tzhbg\n",
            "号\t410000\tho\n号\t410000\thofq\n",
            "好\t380000\tho\n好\t380000\thosw\n",
            "猫\t390000\tmz\n猫\t390000\tmzfq\n",
            "发\t220000\tfz\n",
        );
        let lm = concat!(
            "U\t开\t-4.0\nU\t卡\t-5.2\nU\t发\t-4.1\nU\t设\t-4.3\nU\t社\t-4.5\nU\t𠀀\t-4.6\nU\t法\t-4.7\nU\t罚\t-4.8\n",
            "U\t账\t-4.2\nU\t号\t-4.2\nU\t好\t-4.4\nU\t猫\t-4.5\n",
            "B\t开发\t-1.1\nW\t开发\t2.2\nB\t开设\t-1.3\nW\t开设\t1.9\nB\t开社\t-1.8\nB\t开𠀀\t-1.9\n",
            "B\t发账\t-2.4\nB\t设账\t-2.4\nB\t账号\t-1.0\nW\t账号\t2.5\n",
        );
        let engine = Arc::new(Engine::from_parts(yaml, "rust\trust\t-7.6\t1\n", lm).unwrap());
        let (coord, rx, push_rx, _dir) = make_synthetic_coordinator(engine);
        let mut cfg = coord.host.default_config();
        cfg.page_size = 4;
        cfg.enable_user_learning = false;
        coord.host.update_default_config(cfg).unwrap();

        // 1. Layer-0 diff_ranges (including 4-byte CJK Ext B scalar `𠀀`).
        type_keys(&coord, "kafa");
        let (cands, _, _, _) = drain_latest_update(&rx).unwrap();
        assert_eq!(cands[0].text, "开发");
        assert!(cands[0].diff_ranges.is_empty());
        for expected_text in ["开设", "开𠀀"] {
            let item = cands.iter().find(|c| c.text == expected_text).unwrap();
            assert_eq!(item.diff_ranges, vec![DiffCharRange { char_start: 1, char_end: 2 }]);
        }

        // 2. Tab -> SlotFocus with Chinese sentence context + `[字·码|]` + aux `+s` + Space commit.
        let _ = coord.handle_key_event(&key_down(keymap::VK_TAB));
        let (slot_cands, pv_slot, _, _) = drain_latest_update(&rx).unwrap();
        let pv_slot = pv_slot.unwrap();
        assert!(pv_slot.is_slot_focus);
        assert!(pv_slot.force_show_in_window);
        assert_eq!(pv_slot.capsule.as_deref(), Some("改字"));
        assert_eq!(pv_slot.status_hint.as_deref(), Some("1-9选字 · ⌫改码 · Space上屏"));
        assert_eq!(pv_slot.segments[0].surface, "开");
        assert_eq!(pv_slot.segments[1].surface, "发");
        assert_eq!(pv_slot.segments[1].focus_kind, PreeditSegFocus::SlotFocus);

        // Verify Linux Fcitx5 native panel renders Chinese sentence context in SlotFocus.
        let linux_slot = TigerCoordinator::build_native_panel_data(
            "ka fa",
            Some(&pv_slot),
            "",
            &slot_cands,
            0,
            1,
            2,
            false,
        );
        assert!(linux_slot.in_amend);
        assert_eq!(linux_slot.preedit, "开 [发·fa|]");
        assert_eq!(linux_slot.aux_up, "[改字]");
        assert!(linux_slot.aux_down.contains("1-9选字 · ⌫改码 · Space上屏"));

        let _ = coord.handle_key_event(&key_down(vk(b's')));
        let (_, pv_aux1, _, _) = drain_latest_update(&rx).unwrap();
        let pv_aux1 = pv_aux1.unwrap();
        assert!(pv_aux1.is_slot_focus);
        assert_eq!(pv_aux1.capsule.as_deref(), Some("+s"));
        assert_eq!(pv_aux1.segments[1].display, "fas");
        assert_eq!(pv_aux1.segments[1].surface, "设");

        // Space in SlotFocus commits whole sentence even with Down highlight moved (`selected == 1`).
        let _ = coord.handle_key_event(&key_down(keymap::VK_DOWN));
        assert_eq!(coord.lock_state().selected, 1);
        assert!(matches!(
            coord.handle_key_event(&key_down(keymap::VK_SPACE)),
            BridgeKeyAction::InsertText { ref text, .. } if text == "开设"
        ));

        // 3. Normal Shift+Tab still pages backward (`PagePrev`) when on page 2.
        while rx.try_recv().is_ok() {}
        type_keys(&coord, "kafa");
        let _ = drain_latest_update(&rx);
        let _ = coord.handle_key_event(&key_down(keymap::VK_EQUAL));
        let (_, _, p_next, _) = drain_latest_update(&rx).unwrap();
        assert_eq!(p_next, 2);
        let _ = coord.handle_key_event(&key_down_with_mods(keymap::VK_TAB, MOD_SHIFT | MOD_LSHIFT));
        let (_, _, p_back, _) = drain_latest_update(&rx).unwrap();
        assert_eq!(p_back, 1);
        let _ = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));

        // 4. Multi-chunk sentence `kafazhho` ("开发账号"): clear committed_history so Cache-LM from
        //    step 2 ("开设") does not bias `开发` -> `开设`, then verify Shift+Left enters rightmost
        //    chunk (`账`), Shift+Tab / Shift+Left jumps backward by chunk (`开`), Shift+Right jumps
        //    forward (`账`), paging (`=`/`-`) works inside SlotFocus, Backspace enters EditingRaw.
        let sid = coord.lock_state().active_session_id;
        let _ = coord.host.reset_session(sid, true);
        while rx.try_recv().is_ok() {}
        type_keys(&coord, "kafazhho");
        let (full_cands, _, _, _) = drain_latest_update(&rx).unwrap();
        assert_eq!(full_cands[0].text, "开发账号");

        let _ = coord.handle_key_event(&key_down_with_mods(keymap::VK_LEFT, MOD_SHIFT | MOD_LSHIFT));
        let (_, pv_chunk_r, _, _) = drain_latest_update(&rx).unwrap();
        let pv_chunk_r = pv_chunk_r.unwrap();
        assert!(pv_chunk_r.is_slot_focus);
        assert_eq!(pv_chunk_r.segments[2].focus_kind, PreeditSegFocus::SlotFocus);
        assert_eq!(pv_chunk_r.segments[2].surface, "账");

        // Shift+Tab jumps backward to previous word chunk (`开`, span 0).
        let _ = coord.handle_key_event(&key_down_with_mods(keymap::VK_TAB, MOD_SHIFT | MOD_LSHIFT));
        let (_, pv_chunk_l, _, _) = drain_latest_update(&rx).unwrap();
        let pv_chunk_l = pv_chunk_l.unwrap();
        assert_eq!(pv_chunk_l.segments[0].focus_kind, PreeditSegFocus::SlotFocus);
        assert_eq!(pv_chunk_l.segments[0].surface, "开");

        // Shift+Right jumps forward to next word chunk (`账`, span 2).
        let _ = coord.handle_key_event(&key_down_with_mods(keymap::VK_RIGHT, MOD_SHIFT | MOD_RSHIFT));
        let (_, pv_chunk_fwd, _, _) = drain_latest_update(&rx).unwrap();
        assert_eq!(pv_chunk_fwd.unwrap().segments[2].focus_kind, PreeditSegFocus::SlotFocus);

        // Move left to span 1 (`发`), test paging (`=` / `-`) and EditingRaw (`Backspace`).
        let _ = coord.handle_key_event(&key_down(keymap::VK_LEFT));
        let (fa_cands, pv_fa, page1, total_pages) = drain_latest_update(&rx).unwrap();
        assert_eq!(pv_fa.unwrap().segments[1].focus_kind, PreeditSegFocus::SlotFocus);
        assert_eq!(page1, 1);
        assert!(total_pages >= 2);
        let _ = coord.handle_key_event(&key_down(keymap::VK_EQUAL));
        assert_eq!(drain_latest_update(&rx).unwrap().2, 2);
        let _ = coord.handle_key_event(&key_down(keymap::VK_MINUS));
        assert_eq!(drain_latest_update(&rx).unwrap().2, 1);

        // Backspace enters EditingRaw (`fa` -> `f`), updates capsule/hint/Linux panel; Esc restores.
        let _ = coord.handle_key_event(&key_down(keymap::VK_BACK));
        let (edit_cands, pv_edit, _, _) = drain_latest_update(&rx).unwrap();
        let pv_edit = pv_edit.unwrap();
        assert!(pv_edit.is_slot_focus);
        assert_eq!(pv_edit.capsule.as_deref(), Some("改码"));
        assert_eq!(pv_edit.status_hint.as_deref(), Some("敲字母补码 · 再⌫删字 · Esc还原"));
        assert_eq!(pv_edit.segments[1].focus_kind, PreeditSegFocus::EditingRaw);
        assert_eq!(pv_edit.segments[1].display, "f");

        let linux_edit = TigerCoordinator::build_native_panel_data(
            "ka f zh ho",
            Some(&pv_edit),
            "",
            &edit_cands,
            0,
            1,
            1,
            false,
        );
        assert_eq!(linux_edit.preedit, "开 [✎ f|] 账 号");
        assert_eq!(linux_edit.aux_up, "[改码]");
        assert_eq!(linux_edit.aux_down, "敲字母补码 · 再⌫删字 · Esc还原");

        // Escape cancels EditingRaw back to Normal; re-enter span 1 and click candidate #3 to pin
        // and verify `resume_next_surface` hot-relay (`→ 改「账」`) + `Shift+Right` relay.
        let _ = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));
        let _ = coord.handle_key_event(&key_down_with_mods(keymap::VK_LEFT, MOD_SHIFT | MOD_LSHIFT));
        let _ = coord.handle_key_event(&key_down(keymap::VK_LEFT));
        let _ = drain_latest_update(&rx);

        // `[` / `]` in SlotFocus stays in composition (boundary nudge path, NOT punctuation commit).
        let bracket_act = coord.handle_key_event(&key_down(keymap::VK_LBRACKET));
        assert!(
            !matches!(bracket_act, BridgeKeyAction::InsertText { .. }),
            "`[` in SlotFocus must not commit punctuation"
        );
        let _ = drain_latest_update(&rx);

        let expected_click_char = fa_cands[2].text.clone();
        while push_rx.try_recv().is_ok() {}
        coord.handle_candidate_select(2);
        let (post_click, pv_pinned, _, _) = drain_latest_update(&rx).unwrap();
        let pv_pinned = pv_pinned.unwrap();
        assert!(!pv_pinned.is_slot_focus);
        assert!(pv_pinned.force_show_in_window);
        assert_eq!(post_click[0].text, format!("开{expected_click_char}账号"));
        assert!(pv_pinned.segments.iter().any(|s| s.focus_kind == PreeditSegFocus::Pinned));
        assert!(
            pv_pinned
                .status_hint
                .as_deref()
                .is_some_and(|h| h.contains("→ 改「账」") && h.contains("已钉死 1 处")),
            "expected resume_next_surface + pinned hint, got {:?}",
            pv_pinned.status_hint
        );
        assert!(!push_rx
            .try_iter()
            .any(|f| f.len() >= 4 && u16::from_le_bytes([f[2], f[3]]) == wind_ipc::protocol::CMD_COMMIT_TEXT));

        let linux_normal_pinned = TigerCoordinator::build_native_panel_data(
            "ka fa zh ho",
            Some(&pv_pinned),
            "",
            &post_click,
            0,
            1,
            1,
            false,
        );
        assert!(linux_normal_pinned.in_amend);
        assert_eq!(linux_normal_pinned.preedit, "ka fa✓ zh ho");
        assert!(linux_normal_pinned.aux_down.contains("→ 改「账」"));

        // Shift+Right in Normal hot-relays directly into SlotFocus on `账` (span 2),
        // showing pinned `Pinned` char with ✓ in Linux panel!
        let _ = coord.handle_key_event(&key_down_with_mods(keymap::VK_RIGHT, MOD_SHIFT | MOD_RSHIFT));
        let (relay_cands, pv_relay, _, _) = drain_latest_update(&rx).unwrap();
        let pv_relay = pv_relay.unwrap();
        assert!(pv_relay.is_slot_focus);
        assert_eq!(pv_relay.segments[1].focus_kind, PreeditSegFocus::Pinned);
        assert_eq!(pv_relay.segments[2].focus_kind, PreeditSegFocus::SlotFocus);
        assert_eq!(pv_relay.segments[2].surface, "账");

        let linux_relay = TigerCoordinator::build_native_panel_data(
            "ka fa zh ho",
            Some(&pv_relay),
            "",
            &relay_cands,
            0,
            1,
            1,
            false,
        );
        assert_eq!(
            linux_relay.preedit,
            format!("开 {expected_click_char}✓ [账·zh|] 号")
        );

        let expected_final = format!("开{expected_click_char}账号");
        assert!(matches!(
            coord.handle_key_event(&key_down(keymap::VK_SPACE)),
            BridgeKeyAction::InsertText { ref text, .. } if *text == expected_final
        ));
    }

    #[test]
    fn non_cjk_slot_draft_allows_hyphen_while_cjk_slot_focus_and_mohu_draft_keep_paging() {
        let yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "写\t500000\twf\n",
            "开\t500000\tka\n",
            "发\t450000\tfa\n",
            "设\t400000\tfa\n",
            "社\t350000\tfa\n",
            "法\t300000\tfa\n",
            "罚\t250000\tfa\n",
            "伐\t200000\tfa\n",
        );
        let lm = concat!(
            "U\t写\t-4.0\nU\t开\t-4.0\nU\t发\t-4.1\nU\t设\t-4.3\nU\t社\t-4.5\nU\t法\t-4.7\nU\t罚\t-4.8\nU\t伐\t-4.9\n",
            "B\t开发\t-1.1\nW\t开发\t2.2\n",
        );
        let engine = Arc::new(Engine::from_parts(yaml, "rust\trust\t-7.6\t1\n", lm).unwrap());
        let (coord, rx, _push_rx, _dir) = make_synthetic_coordinator(engine);
        let mut cfg = coord.host.default_config();
        cfg.page_size = 4;
        cfg.enable_user_learning = false;
        coord.host.update_default_config(cfg).unwrap();

        // 1. Verbatim English span `'foo'` in `wf'foo'`: Backspace enters non-CJK SlotDraft,
        //    `-` (`VK_MINUS`) inserts literal `-` to edit into `foo-bar`, Space commits `写 foo-bar`.
        type_keys(&coord, "wf");
        let _ = coord.handle_key_event(&key_down(keymap::VK_QUOTE));
        type_keys(&coord, "foo");
        let _ = coord.handle_key_event(&key_down(keymap::VK_QUOTE));
        let _ = drain_latest_update(&rx);

        let _ = coord.handle_key_event(&key_down(keymap::VK_LEFT)); // focus `'foo'`
        let _ = drain_latest_update(&rx);
        assert!(!TigerCoordinator::in_non_cjk_slot_draft(
            &coord.lock_state().last_snapshot
        ));

        let _ = coord.handle_key_event(&key_down(keymap::VK_BACK)); // SlotDraft `fo`
        let _ = drain_latest_update(&rx);
        assert!(TigerCoordinator::in_non_cjk_slot_draft(
            &coord.lock_state().last_snapshot
        ));
        let _ = coord.handle_key_event(&key_down(vk(b'o')));
        let _ = coord.handle_key_event(&key_down(keymap::VK_MINUS));
        type_keys(&coord, "bar");
        let (_, pv_foo, _, _) = drain_latest_update(&rx).unwrap();
        let pv_foo = pv_foo.unwrap();
        assert_eq!(pv_foo.segments[1].focus_kind, PreeditSegFocus::EditingRaw);
        assert_eq!(pv_foo.segments[1].display, "foo-bar");
        assert!(matches!(
            coord.handle_key_event(&key_down(keymap::VK_SPACE)),
            BridgeKeyAction::InsertText { ref text, .. } if text == "写 foo-bar"
        ));

        // 2. Auto-English span `rust` in `wfrust`: Backspace -> SlotDraft (`rus`), type `t-lang`,
        //    Space commits `写 rust-lang`.
        let sid = coord.lock_state().active_session_id;
        let _ = coord.host.reset_session(sid, true);
        while rx.try_recv().is_ok() {}
        type_keys(&coord, "wfrust");
        let _ = drain_latest_update(&rx);
        let _ = coord.handle_key_event(&key_down(keymap::VK_LEFT)); // focus `rust`
        let _ = coord.handle_key_event(&key_down(keymap::VK_BACK)); // SlotDraft `rus`
        let _ = drain_latest_update(&rx);
        assert!(TigerCoordinator::in_non_cjk_slot_draft(
            &coord.lock_state().last_snapshot
        ));
        let _ = coord.handle_key_event(&key_down(vk(b't')));
        let _ = coord.handle_key_event(&key_down(keymap::VK_MINUS));
        type_keys(&coord, "lang");
        let (_, pv_rust, _, _) = drain_latest_update(&rx).unwrap();
        let pv_rust = pv_rust.unwrap();
        assert_eq!(pv_rust.segments[1].focus_kind, PreeditSegFocus::EditingRaw);
        assert_eq!(pv_rust.segments[1].display, "rust-lang");
        match coord.handle_key_event(&key_down(keymap::VK_SPACE)) {
            BridgeKeyAction::InsertText { text, .. } => assert_eq!(text, "写 rust-lang"),
            other => panic!("expected InsertText(\"写 rust-lang\"), got {other:?}"),
        }

        // 3. Empty non-CJK SlotDraft (`'a'` -> Backspace -> `""`) still stays non-CJK so `-` is literal.
        while rx.try_recv().is_ok() {}
        type_keys(&coord, "wf");
        let _ = coord.handle_key_event(&key_down(keymap::VK_QUOTE));
        type_keys(&coord, "a");
        let _ = coord.handle_key_event(&key_down(keymap::VK_QUOTE));
        let _ = coord.handle_key_event(&key_down(keymap::VK_LEFT));
        let _ = coord.handle_key_event(&key_down(keymap::VK_BACK));
        let _ = drain_latest_update(&rx);
        assert!(TigerCoordinator::in_non_cjk_slot_draft(
            &coord.lock_state().last_snapshot
        ));
        let _ = coord.handle_key_event(&key_down(keymap::VK_MINUS));
        let _ = coord.handle_key_event(&key_down(vk(b'x')));
        let (_, pv_flag, _, _) = drain_latest_update(&rx).unwrap();
        assert_eq!(pv_flag.unwrap().segments[1].display, "-x");
        let _ = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));

        // 4. Normal CJK SlotFocus (`kafa`) still maps `=` / `-` to `PageNext` / `PagePrev`.
        while rx.try_recv().is_ok() {}
        type_keys(&coord, "kafa");
        let _ = coord.handle_key_event(&key_down(keymap::VK_LEFT));
        let (_, _, p1, total_pages) = drain_latest_update(&rx).unwrap();
        assert_eq!(p1, 1);
        assert!(total_pages >= 2);
        assert!(!TigerCoordinator::in_non_cjk_slot_draft(
            &coord.lock_state().last_snapshot
        ));
        let _ = coord.handle_key_event(&key_down(keymap::VK_EQUAL));
        assert_eq!(drain_latest_update(&rx).unwrap().2, 2);
        let _ = coord.handle_key_event(&key_down(keymap::VK_MINUS));
        assert_eq!(drain_latest_update(&rx).unwrap().2, 1);
        let _ = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));

        // 5. MohuZrm 1-key CJK SlotDraft (`candidates.is_empty() == true`) must NOT be treated
        //    as non-CJK SlotDraft: `in_non_cjk_slot_draft` stays false and `-` must not append.
        let (mcoord, mrx, _mdir) = make_test_coordinator();
        mcoord.handle_menu_action_id(menu_id(MenuCmd::SchemaSelect(CUSTOM_SCHEMA_SCHEME_MOHU_ZRM)));
        type_keys(&mcoord, "kffa");
        let _ = mcoord.handle_key_event(&key_down(keymap::VK_LEFT));
        let _ = mcoord.handle_key_event(&key_down(keymap::VK_BACK));
        let (mcands, mpv, _, _) = drain_latest_update(&mrx).unwrap();
        assert!(mcands.is_empty());
        assert_eq!(mpv.unwrap().capsule.as_deref(), Some("改码"));
        assert!(!TigerCoordinator::in_non_cjk_slot_draft(
            &mcoord.lock_state().last_snapshot
        ));
        let _ = mcoord.handle_key_event(&key_down(keymap::VK_MINUS));
        let (_, mpv_after, _, _) = drain_latest_update(&mrx).unwrap();
        assert_eq!(
            mpv_after
                .unwrap()
                .segments
                .iter()
                .find(|s| s.focus_kind == PreeditSegFocus::EditingRaw)
                .map(|s| s.display.as_str()),
            Some("f")
        );
    }

    #[test]
    fn two_phase_refined_ack_staged_selection_and_pre_ack_invariants() {
        // Stage-1 ranks `["写人", "写仅", "写件"]`; TGRNN03 strongly biases `件` > `人` > `仅`,
        // reordering Stage-2 to `["写件", "写人", "写仅"]`.
        let yaml = "...\n人\t2289348\tjr\n仅\t500000\tjr\n件\t100000\tjr\n写\t109315\twf\n";
        let lm = concat!(
            "U\t人\t-4.5\nU\t仅\t-5.0\nU\t件\t-5.6\nU\t写\t-7.0\n",
            "B\t写人\t-1.5\nB\t写仅\t-2.0\nB\t写件\t-2.6\n",
        );
        let mut engine = Engine::from_parts(yaml, "rust\trust\t-7.6\t1\n", lm).unwrap();
        let nn_bytes = build_deterministic_tgrnn03_for_chars(
            [fusion_params(1.0, 0.0, 20.0); 4],
            &['写', '人', '仅', '件'],
            &[('件', 12.0), ('人', 4.0), ('仅', -2.0)],
        );
        engine.set_neural(TinyTransformerLm::from_bytes(nn_bytes).unwrap());
        let (coord, rx, _push_rx, _dir) = make_synthetic_coordinator(Arc::new(engine));
        let mut cfg = coord.host.default_config();
        cfg.enable_user_learning = false;
        coord.host.update_default_config(cfg).unwrap();

        // 1. Auto-callback stages Stage-2 without overwriting `last_snapshot`; stale ack is ignored;
        //    matching `RefinedRendered` promotes Stage-2 and clears `staged_refined`.
        type_keys(&coord, "wfjr");
        let rev1 = coord.lock_state().last_revision;
        let (s2_cands, _sel, tok1) = wait_refined_cmd(&rx, rev1);
        assert_eq!(s2_cands[0].text, "写件");
        assert_eq!(coord.lock_state().pending_refined_ack(), Some(tok1));
        assert_eq!(
            coord.lock_state().last_snapshot.as_ref().unwrap().candidates[0].text,
            "写人",
            "last_snapshot must stay on Stage-1 until RefinedRendered arrives"
        );
        coord.handle_ui_event(UiEvent::RefinedRendered(RefinedAckToken {
            session_id: tok1.session_id,
            revision: tok1.revision + 99,
        }));
        assert_eq!(coord.lock_state().pending_refined_ack(), Some(tok1));
        coord.handle_ui_event(UiEvent::RefinedRendered(tok1));
        assert_eq!(coord.lock_state().pending_refined_ack(), None);
        assert_eq!(coord.lock_state().last_snapshot.as_ref().unwrap().candidates[0].text, "写件");

        // 2. Continuation key before RefinedRendered clears staged refinement cleanly.
        let _ = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));
        while rx.try_recv().is_ok() {}
        type_keys(&coord, "wfjr");
        let rev2 = coord.lock_state().last_revision;
        let (_, _, tok2) = wait_refined_cmd(&rx, rev2);
        assert!(matches!(
            coord.handle_key_event(&key_down(vk(b'j'))),
            BridgeKeyAction::UpdateComposition { .. }
        ));
        assert_eq!(coord.lock_state().pending_refined_ack(), None);
        coord.handle_ui_event(UiEvent::RefinedRendered(tok2));
        assert_eq!(coord.lock_state().pending_refined_ack(), None);

        // 3. Deterministic pre-ack selection, boundary Up, Up->Space, barrier commit, hover clamp,
        //    and late Stage-1 same-revision protection.
        let _ = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));
        let ready_rev = Arc::new(AtomicU64::new(0));
        let ready_rev_cb = Arc::clone(&ready_rev);
        coord.host.set_refined_callback(Some(Arc::new(move |_sid, rev| {
            ready_rev_cb.store(rev, Ordering::Release);
        })));
        let sid = coord.lock_state().active_session_id;
        let arm_stage2 = |coord: &TigerCoordinator| -> u64 {
            let _ = coord.host.reset_session(sid, true);
            ready_rev.store(0, Ordering::Release);
            while rx.try_recv().is_ok() {}
            type_keys(coord, "wfjr");
            let target = coord.lock_state().last_revision;
            wait_ready_rev(&ready_rev, target)
        };

        // 3a. Highlight Stage-1 #2 ("写仅"), stage Stage-2 (moves "写仅" -> idx 2):
        //     UI tracks idx 2, hover clamps, late Stage-1 doesn't clobber, pre-ack Space commits "写仅".
        let r_a = arm_stage2(&coord);
        let _ = coord.handle_key_event(&key_down(keymap::VK_DOWN));
        coord.lock_state().hover = 99;
        while rx.try_recv().is_ok() {}
        coord.on_neural_refined(sid, r_a);
        let (reordered, tracked_sel, tok_a) = wait_refined_cmd(&rx, r_a);
        assert_eq!(reordered[0].text, "写件");
        assert_eq!(tracked_sel, 2);
        assert_eq!(coord.lock_state().selected, 1, "st.selected stays on Stage-1 index 1 pre-ack");
        let mut late_s1 = coord.lock_state().last_snapshot.clone().unwrap();
        late_s1.neural_pending = true;
        let _ = coord.apply_snapshot_to_bridge_action(sid, true, late_s1);
        assert_eq!(coord.lock_state().pending_refined_ack(), Some(tok_a));
        assert!(matches!(
            coord.handle_key_event(&key_down(keymap::VK_SPACE)),
            BridgeKeyAction::InsertText { ref text, .. } if text == "写仅"
        ));

        // 3b. Boundary Up at page 0, selected 0 preserves staged ack without paging core.
        let r_b = arm_stage2(&coord);
        coord.on_neural_refined(sid, r_b);
        let tok_b = coord.lock_state().pending_refined_ack().unwrap();
        assert!(matches!(coord.handle_key_event(&key_down(keymap::VK_UP)), BridgeKeyAction::Consumed));
        assert_eq!(coord.lock_state().pending_refined_ack(), Some(tok_b));
        coord.handle_ui_event(UiEvent::RefinedRendered(tok_b));
        assert_eq!(coord.lock_state().hover, -1);

        // 3c. Highlight Stage-1 idx 2 ("写件"), stage Stage-2, press Up (2 -> 1 "写仅") pre-ack,
        //     then Space commits "写仅" (NOT "写件").
        let r_c = arm_stage2(&coord);
        let _ = coord.handle_key_event(&key_down(keymap::VK_DOWN));
        let _ = coord.handle_key_event(&key_down(keymap::VK_DOWN));
        coord.on_neural_refined(sid, r_c);
        let _ = coord.handle_key_event(&key_down(keymap::VK_UP));
        assert_eq!(coord.lock_state().selected, 1);
        assert!(matches!(
            coord.handle_key_event(&key_down(keymap::VK_SPACE)),
            BridgeKeyAction::InsertText { ref text, .. } if text == "写仅"
        ));

        // 3d. Barrier fallback pre-ack also commits Stage-1 highlighted "写仅".
        let r_d = arm_stage2(&coord);
        let _ = coord.handle_key_event(&key_down(keymap::VK_DOWN));
        coord.on_neural_refined(sid, r_d);
        let barrier = coord
            .handle_commit_request(&CommitRequestData {
                trigger_key: 0,
                modifiers: 0,
                barrier_seq: 99,
                input_buffer: String::new(),
            })
            .unwrap();
        assert_eq!(barrier.text, "写仅");
    }

    #[test]
    fn staged_refined_ui_repaints_preserve_stage2_frame_and_refined_ack() {
        let yaml = "...\n人\t2289348\tjr\n仅\t500000\tjr\n件\t100000\tjr\n写\t109315\twf\n";
        let lm = concat!(
            "U\t人\t-4.5\nU\t仅\t-5.0\nU\t件\t-5.6\nU\t写\t-7.0\n",
            "B\t写人\t-1.5\nB\t写仅\t-2.0\nB\t写件\t-2.6\n",
        );
        let mut engine = Engine::from_parts(yaml, "rust\trust\t-7.6\t1\n", lm).unwrap();
        let nn_bytes = build_deterministic_tgrnn03_for_chars(
            [fusion_params(1.0, 0.0, 20.0); 4],
            &['写', '人', '仅', '件'],
            &[('件', 12.0), ('人', 4.0), ('仅', -2.0)],
        );
        engine.set_neural(TinyTransformerLm::from_bytes(nn_bytes).unwrap());
        let (coord, rx, _push_rx, _dir) = make_synthetic_coordinator(Arc::new(engine));
        let mut cfg = coord.host.default_config();
        cfg.enable_user_learning = false;
        coord.host.update_default_config(cfg).unwrap();

        type_keys(&coord, "wfjr");
        let rev = coord.lock_state().last_revision;
        let (s2_cands, _, tok) = wait_refined_cmd(&rx, rev);
        assert_eq!(s2_cands[0].text, "写件");
        assert_eq!(coord.lock_state().pending_refined_ack(), Some(tok));
        while rx.try_recv().is_ok() {}

        // Caret update while staged must re-emit Stage-2 + Some(tok), never Stage-1 + None.
        coord.handle_caret_update(&CaretData {
            x: 320,
            y: 440,
            height: 28,
            composition_start_x: 0,
            composition_start_y: 0,
            source: 0,
            composition_rect: None,
        });
        match rx.try_recv().expect("UpdateCandidates after caret_update") {
            UiCommand::UpdateCandidates {
                candidates,
                refined_ack,
                caret_x,
                caret_y,
                caret_height,
                ..
            } => {
                assert_eq!(candidates[0].text, "写件");
                assert_eq!(refined_ack, Some(tok));
                assert_eq!((caret_x, caret_y, caret_height), (320, 440, 28));
            }
            other => panic!("unexpected UiCommand: {other:?}"),
        }

        // MoveHighlight while staged keeps st.selected/last_snapshot on Stage-1 while emitting
        // the text-mapped Stage-2 selection with Some(tok).
        assert!(matches!(
            coord.handle_key_event(&key_down(keymap::VK_DOWN)),
            BridgeKeyAction::Consumed
        ));
        assert_eq!(coord.lock_state().selected, 1);
        assert_eq!(
            coord.lock_state().last_snapshot.as_ref().unwrap().candidates[0].text,
            "写人"
        );
        match rx.try_recv().expect("UpdateCandidates after VK_DOWN") {
            UiCommand::UpdateCandidates {
                candidates,
                selected,
                refined_ack,
                ..
            } => {
                assert_eq!(candidates[0].text, "写件");
                assert_eq!(selected, 2, "Stage-1 #2 ('写仅') maps to Stage-2 index 2");
                assert_eq!(refined_ack, Some(tok));
            }
            other => panic!("unexpected UiCommand: {other:?}"),
        }

        // Out-of-bounds hover while staged clamps hover and still keeps Stage-2 + Some(tok).
        coord.handle_candidate_hover(99);
        match rx.try_recv().expect("UpdateCandidates after hover") {
            UiCommand::UpdateCandidates {
                candidates,
                hover,
                refined_ack,
                ..
            } => {
                assert_eq!(candidates[0].text, "写件");
                assert_eq!(hover, -1);
                assert_eq!(refined_ack, Some(tok));
            }
            other => panic!("unexpected UiCommand: {other:?}"),
        }

        // Delivering RefinedRendered(tok) promotes Stage-2 and resyncs via needs_resync.
        coord.handle_ui_event(UiEvent::RefinedRendered(tok));
        assert_eq!(coord.lock_state().pending_refined_ack(), None);
        assert_eq!(
            coord.lock_state().last_snapshot.as_ref().unwrap().candidates[0].text,
            "写件"
        );
        assert_eq!(coord.lock_state().selected, 2);
        assert_eq!(coord.lock_state().hover, -1);
        match rx.try_recv().expect("resync UpdateCandidates after RefinedRendered") {
            UiCommand::UpdateCandidates {
                candidates,
                selected,
                refined_ack,
                ..
            } => {
                assert_eq!(candidates[0].text, "写件");
                assert_eq!(selected, 2);
                assert_eq!(refined_ack, None);
            }
            other => panic!("unexpected UiCommand: {other:?}"),
        }
    }

    #[test]
    fn staged_refined_racing_first_key_preserves_last_snapshot_and_rejected_ack_drops_stale_stage2()
    {
        let yaml = "...\n人\t2289348\tjr\n仅\t500000\tjr\n件\t100000\tjr\n写\t109315\twf\n";
        let lm = concat!(
            "U\t人\t-4.5\nU\t仅\t-5.0\nU\t件\t-5.6\nU\t写\t-7.0\n",
            "B\t写人\t-1.5\nB\t写仅\t-2.0\nB\t写件\t-2.6\n",
        );
        let mut engine = Engine::from_parts(yaml, "rust\trust\t-7.6\t1\n", lm).unwrap();
        let nn_bytes = build_deterministic_tgrnn03_for_chars(
            [fusion_params(1.0, 0.0, 20.0); 4],
            &['写', '人', '仅', '件'],
            &[('件', 12.0), ('人', 4.0), ('仅', -2.0)],
        );
        engine.set_neural(TinyTransformerLm::from_bytes(nn_bytes).unwrap());
        let (coord, rx, push_rx, _dir) = make_synthetic_coordinator(Arc::new(engine));
        let mut cfg = coord.host.default_config();
        cfg.enable_user_learning = false;
        coord.host.update_default_config(cfg).unwrap();

        let ready_rev = Arc::new(AtomicU64::new(0));
        let ready_rev_cb = Arc::clone(&ready_rev);
        coord
            .host
            .set_refined_callback(Some(Arc::new(move |_sid, rev| {
                ready_rev_cb.store(rev, Ordering::Release);
            })));
        let sid = coord.lock_state().active_session_id;

        // 2a. Simulate on_neural_refined racing ahead of apply_snapshot_to_bridge_action on the
        //     first key from Idle (`last_snapshot == None`, `last_revision == 0`).
        assert!(coord.lock_state().last_snapshot.is_none());
        let first_snap = coord
            .host
            .process_key_fast(sid, TigerKeyAction::Char { ch: 'w' }, false)
            .unwrap();
        assert!(first_snap.neural_pending);
        let r1 = wait_ready_rev(&ready_rev, first_snap.revision);
        coord.on_neural_refined(sid, r1);
        let tok1 = RefinedAckToken {
            session_id: sid,
            revision: first_snap.revision,
        };
        assert_eq!(coord.lock_state().pending_refined_ack(), Some(tok1));
        assert!(coord.lock_state().last_snapshot.is_none());
        while rx.try_recv().is_ok() {}

        let action = coord.apply_snapshot_to_bridge_action(sid, false, first_snap.clone());
        assert!(matches!(action, BridgeKeyAction::UpdateComposition { .. }));
        assert_eq!(coord.lock_state().last_revision, first_snap.revision);
        assert!(TigerCoordinator::has_preedit(&coord.lock_state().last_snapshot));
        assert_eq!(
            coord.lock_state().pending_refined_ack(),
            Some(tok1),
            "raced first-key sync must not clear staged_refined"
        );
        assert!(
            rx.try_recv().is_err(),
            "raced first-key sync must not emit a duplicate UpdateCandidates"
        );

        // Immediately pressing Escape before RefinedRendered must clear composition, not PassThrough.
        assert!(matches!(
            coord.handle_key_event(&key_down(keymap::VK_ESCAPE)),
            BridgeKeyAction::ClearComposition
        ));

        // 2b. When host.ack_refined returns false (e.g. preempted by an override/key_gen advance),
        //     RefinedRendered must drop staged_refined without promoting stale Stage-2.
        ready_rev.store(0, Ordering::Release);
        type_keys(&coord, "wfjr");
        let r2 = wait_ready_rev(&ready_rev, coord.lock_state().last_revision);
        coord.on_neural_refined(sid, r2);
        let tok2 = coord.lock_state().pending_refined_ack().unwrap();
        assert_eq!(
            coord.lock_state().last_snapshot.as_ref().unwrap().candidates[0].text,
            "写人"
        );

        // Preempt session in host (`key_gen` advances -> `ack_refined` returns false).
        coord
            .host
            .pin_candidate_at(InputScheme::Tiger, "wfjr", "写仅", 1)
            .unwrap();
        while rx.try_recv().is_ok() {}
        while push_rx.try_recv().is_ok() {}

        coord.handle_ui_event(UiEvent::RefinedRendered(tok2));
        assert_eq!(coord.lock_state().pending_refined_ack(), None);
        assert_eq!(
            coord.lock_state().last_snapshot.as_ref().unwrap().candidates[0].text,
            "写人",
            "rejected ack_refined must not promote stale Stage-2 snapshot"
        );
        assert!(rx.try_recv().is_err());
        assert!(push_rx.try_recv().is_err());
    }

    #[test]
    fn p1_private_composition_update_targets_active_client_only_and_stale_mouse_pin_cannot_resurrect() {
        let yaml = "...\n甲\t100000\tab\n乙\t100000\tcd\n";
        let lm = "U\t甲\t-4.0\nU\t乙\t-4.0\nB\t甲乙\t-2.0\n";
        let engine = Arc::new(Engine::from_parts(yaml, "rust\trust\t-7.6\t1\n", lm).unwrap());
        let host = Arc::new(AsyncEngineHost::new(engine));
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let push = Arc::new(PushServer::new(PushConfig {
            suffix: format!("_p1_priv_{seq}"),
            write_timeout_ms: 1000,
        }));
        let client_focus: u64 = (1001u64 << 32) | 1;
        let rx_stale = push.attach_capture_client(1);
        #[cfg(windows)]
        let rx_live = push.attach_capture_client(client_focus);
        #[cfg(not(windows))]
        let rx_live = {
            let rx = push.attach_capture_client(2);
            push.set_active_token(0);
            rx
        };
        let (tx, _ui_rx) = mpsc::channel();
        let test_dir = std::env::temp_dir().join(format!(
            "tiger_wind_p1_priv_{}_{}",
            std::process::id(),
            seq
        ));
        let _guard = TempDirGuard(test_dir.clone());
        let coord = TigerCoordinator::new(
            host,
            push,
            UiSender::new(tx, None),
            test_dir,
            Vec::new(),
            None,
            false,
            None,
        );
        let _ = coord.handle_focus_gained(&focus_data(client_focus, 0));
        while rx_stale.try_recv().is_ok() {}
        while rx_live.try_recv().is_ok() {}

        let frame = encode_update_composition("ab cd", 5);
        #[cfg(windows)]
        {
            coord.push_composition_to_client(0, &frame);
            assert!(rx_live.try_recv().is_err() && rx_stale.try_recv().is_err());
            coord.push_composition_to_client((9999u64 << 32) | 1, &frame);
            assert!(rx_live.try_recv().is_err() && rx_stale.try_recv().is_err());
            coord.push_composition_to_client(client_focus, &frame);
            assert_eq!(rx_live.try_recv().ok(), Some(frame));
            assert!(rx_stale.try_recv().is_err());
        }
        #[cfg(not(windows))]
        {
            coord.push_composition_to_client(client_focus, &frame);
            assert_eq!(rx_live.try_recv().ok(), Some(frame));
            assert!(rx_stale.try_recv().is_err());
        }

        // Stale mouse pin rejected by `should_apply_snapshot` must never resurrect preedit.
        type_keys(&coord, "ab");
        let _ = coord.handle_key_event(&key_down(keymap::VK_LEFT));
        while rx_live.try_recv().is_ok() {}
        {
            let mut st = coord.lock_state();
            st.last_revision += 50;
            st.last_snapshot = None;
        }
        coord.handle_candidate_select(0);
        assert!(rx_live.try_recv().is_err());
        assert!(coord.lock_state().last_snapshot.is_none());
    }

    #[test]
    fn pin_hide_desktop_context_menu_tiger_mohu_traditional_amend_and_exact_pin_preservation() {
        let yaml = "...\n人\t2289348\tjr\n仅\t500000\tjr\n件\t100000\tjr\n写\t109315\twf\n";
        let lm = concat!(
            "U\t人\t-4.5\nU\t仅\t-5.0\nU\t件\t-5.6\nU\t写\t-7.0\n",
            "B\t写人\t-1.5\nB\t写仅\t-2.0\nB\t写件\t-2.6\n",
        );
        let engine = Arc::new(Engine::from_parts(yaml, "rust\trust\t-7.6\t1\n", lm).unwrap());
        let (coord, rx, _push_rx, _dir) = make_synthetic_coordinator(engine);

        type_keys(&coord, "wfjr");
        assert_eq!(&drain_latest_cands(&rx).unwrap()[..3], &["写人", "写仅", "写件"]);

        // 1. Tiger Pin/Unpin/PinAt(2) + Traditional normalization + Hide + Amend safety.
        coord.handle_ui_event(UiEvent::RequestCandidateMenu { page_local: 1, x: 100, y: 120 });
        let menu = drain_menu(&rx).unwrap();
        assert!(menu.iter().any(|m| m.kind == MenuKind::Op(CandidateOp::MoveTop) && !m.checked));
        assert!(menu.iter().any(|m| m.kind == MenuKind::Op(CandidateOp::Delete) && m.enabled));
        coord.handle_ui_event(UiEvent::MenuAction(MenuKind::Op(CandidateOp::MoveTop)));
        assert_eq!(drain_latest_cands(&rx).unwrap()[0], "写仅");

        coord.handle_ui_event(UiEvent::RequestCandidateMenu { page_local: 0, x: 100, y: 120 });
        let pinned_menu = drain_menu(&rx).unwrap();
        assert!(pinned_menu.iter().any(|m| m.kind == MenuKind::Op(CandidateOp::Reset) && m.label.contains("取消固顶")));
        coord.handle_ui_event(UiEvent::MenuAction(MenuKind::Op(CandidateOp::Reset)));
        assert_eq!(drain_latest_cands(&rx).unwrap()[0], "写人");

        coord.handle_ui_event(UiEvent::CandidateOp { op: CandidateOp::PinAt(2), page_local: 2 });
        assert_eq!(&drain_latest_cands(&rx).unwrap()[..3], &["写人", "写件", "写仅"]);

        coord.handle_menu_action_id(menu_id(MenuCmd::ToggleS2t));
        assert_eq!(&drain_latest_cands(&rx).unwrap()[..3], &["寫人", "寫件", "寫僅"]);
        coord.handle_ui_event(UiEvent::RequestCandidateMenu { page_local: 1, x: 100, y: 120 });
        assert!(drain_menu(&rx)
            .unwrap()
            .iter()
            .any(|m| m.kind == MenuKind::Op(CandidateOp::Reset) && m.label.contains("取消固顶（第 2 位）")));
        coord.handle_ui_event(UiEvent::MenuAction(MenuKind::Op(CandidateOp::Reset)));
        let _ = drain_latest_cands(&rx);
        coord.handle_ui_event(UiEvent::CandidateOp { op: CandidateOp::Delete, page_local: 1 });
        assert!(!drain_latest_cands(&rx).unwrap().iter().any(|c| c == "寫僅"));

        // Amend mode only exposes Copy and rejects direct Pin/Hide ops.
        let ov_before = coord.host.list_candidate_overrides(None).len();
        let _ = coord.handle_key_event(&key_down(keymap::VK_LEFT));
        let _ = drain_latest_cands(&rx);
        coord.handle_ui_event(UiEvent::RequestCandidateMenu { page_local: 0, x: 100, y: 120 });
        let amend_menu = drain_menu(&rx).unwrap();
        assert_eq!(amend_menu.len(), 1);
        assert_eq!(amend_menu[0].kind, MenuKind::Copy);
        for op in [CandidateOp::MoveTop, CandidateOp::Delete, CandidateOp::HideHere, CandidateOp::PinAt(0)] {
            coord.handle_ui_event(UiEvent::CandidateOp { op, page_local: 0 });
        }
        assert_eq!(coord.host.list_candidate_overrides(None).len(), ov_before);

        // 2. MohuZrm global Hide vs HideHere AND regression check: global Hide on a phrase
        //    must NOT clobber an exact-code Pin habit (previously wiped by redundant forget_habits).
        let (mcoord, mrx, _mdir) = make_test_coordinator();
        mcoord.handle_menu_action_id(menu_id(MenuCmd::SchemaSelect(CUSTOM_SCHEMA_SCHEME_MOHU_ZRM)));
        type_keys(&mcoord, "kffa");
        let cands = drain_latest_cands(&mrx).unwrap();
        let multi_idx = cands
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, t)| t.chars().count() >= 2)
            .map(|(i, _)| i)
            .unwrap();
        let target_word = cands[multi_idx].clone();
        // Seed habit on kffa AND an exact-code Pin on a distinct code ("kffz").
        mcoord.handle_candidate_select(multi_idx as i32);
        mcoord
            .host
            .pin_candidate_at(InputScheme::MohuZrm, "kffz", &target_word, 1)
            .unwrap();
        type_keys(&mcoord, "kffa");
        let cur_idx = drain_latest_cands(&mrx)
            .unwrap()
            .iter()
            .position(|c| *c == target_word)
            .unwrap();

        mcoord.handle_ui_event(UiEvent::RequestCandidateMenu { page_local: cur_idx, x: 100, y: 120 });
        let mmenu = drain_menu(&mrx).unwrap();
        assert!(mmenu.iter().any(|m| m.kind == MenuKind::Op(CandidateOp::Delete) && m.label.contains("全局")));
        assert!(mmenu.iter().any(|m| m.kind == MenuKind::Op(CandidateOp::HideHere)));

        // Global Delete hides on kffa (`*`), purges unpinned kffa habit, preserves exact Pin on kffz.
        mcoord.handle_ui_event(UiEvent::MenuAction(MenuKind::Op(CandidateOp::Delete)));
        assert!(!drain_latest_cands(&mrx).unwrap().contains(&target_word));
        let ovs = mcoord.host.list_candidate_overrides(Some(InputScheme::MohuZrm));
        assert!(ovs.iter().any(|o| o.kind == CandidateOverrideKind::Hide && o.code == "*" && o.surface == target_word));
        assert!(ovs.iter().any(|o| o.kind == CandidateOverrideKind::Pin && o.code == "kffz" && o.surface == target_word));
        assert!(!mcoord.host.engine().user_store_summary().top_habits.iter().any(|h| h.surface == target_word));

        // Unhide `*`, then HideHere stores code-scoped `"kffa"` Hide; single-char `ni` omits HideHere.
        assert!(mcoord.host.unhide_candidate(InputScheme::MohuZrm, None, &target_word).unwrap());
        mcoord.refresh_active_candidates();
        let idx_r = drain_latest_cands(&mrx).unwrap().iter().position(|c| *c == target_word).unwrap();
        mcoord.handle_ui_event(UiEvent::CandidateOp { op: CandidateOp::HideHere, page_local: idx_r });
        assert!(!drain_latest_cands(&mrx).unwrap().contains(&target_word));
        let ovs_here = mcoord.host.list_candidate_overrides(Some(InputScheme::MohuZrm));
        assert!(ovs_here.iter().any(|o| o.kind == CandidateOverrideKind::Hide && o.code == "kffa" && o.surface == target_word));

        let _ = mcoord.handle_key_event(&key_down(keymap::VK_ESCAPE));
        type_keys(&mcoord, "ni");
        let ni_cands = drain_latest_cands(&mrx).unwrap();
        let s_idx = ni_cands.iter().enumerate().skip(1).find(|(_, t)| t.chars().count() == 1).unwrap().0;
        let s_ch = ni_cands[s_idx].clone();
        mcoord.handle_ui_event(UiEvent::RequestCandidateMenu { page_local: s_idx, x: 100, y: 120 });
        assert!(!drain_menu(&mrx).unwrap().iter().any(|m| m.kind == MenuKind::Op(CandidateOp::HideHere)));
        mcoord.handle_ui_event(UiEvent::MenuAction(MenuKind::Op(CandidateOp::Delete)));
        assert!(!drain_latest_cands(&mrx).unwrap().contains(&s_ch));
    }
}
