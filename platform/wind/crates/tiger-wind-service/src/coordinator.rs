//! `TigerCoordinator`: implements `wind_bridge::handler::MessageHandler` backed by
//! `tiger_core::AsyncEngineHost` and drives `wind-ui` via `UiCommand`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
#[cfg(windows)]
use std::sync::Condvar;
use std::sync::{Arc, Mutex, Weak};

use serde::{Deserialize, Serialize};
use tiger_core::AsyncEngineHost;
use tiger_types::{
    AmendPhase, CandidateOverrideKind, CandidateView, InputMode, InputScheme,
    KeyAction as TigerKeyAction, PreeditFocusKind, SessionSnapshot, SpanKind,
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
#[cfg(windows)]
use wind_keys::foreground::{FullscreenKind, foreground_fullscreen_kind};
use wind_keys::key_inject::query_caps_lock_state;
use wind_keys::keymap;
#[cfg(any(windows, test))]
use wind_ui::langbar_icon::{IconSpec, PunctBadge};
use wind_ui_types::candidate::{
    CandidateItem, DiffCharRange, PreeditSegFocus, PreeditSegView, PreeditView, TooltipDoc,
};
use wind_ui_types::command::RefinedAckToken;
use wind_ui_types::menu::{
    CandidateOp, MenuAnchor, MenuCmd, MenuItemSpec, MenuKind, MenuPointerEvent, PIN_AT_MAX,
    ToolbarAction,
};
use wind_ui_types::styled::StyledText;
use wind_ui_types::toast::{ToastKind, ToastPosition};
#[cfg(any(windows, test))]
use wind_ui_types::toolbar::ToolbarItem;
use wind_ui_types::toolbar::ToolbarState;
use wind_ui_types::{HOVER_PAGE_NEXT, HOVER_PAGE_PREV, UiCommand, UiEvent};

#[cfg(any(windows, test))]
use crate::key_map::IDLE_PASSTHROUGH_PUNCT_CHARS;
use crate::key_map::{
    MappedKey, is_bare_modifier_or_function_vk, is_shift_held, is_shortcut_held, map_key_down,
    passthrough_char_for, vk_to_ascii,
};

const MENU_ID_TOGGLE_MODE: i32 = 1001;
const MENU_ID_TOGGLE_TRADITIONAL: i32 = 1002;
const MENU_ID_TOGGLE_VERTICAL: i32 = 1003;
const MENU_ID_RELOAD_ENGINE: i32 = 1004;
const MENU_ID_OPEN_DATA_DIR: i32 = 1005;
const MENU_ID_RESTART: i32 = 1006;
const MENU_ID_TOGGLE_TOOLBAR: i32 = 1007;
const MENU_ID_TOGGLE_PREEDIT_BAR: i32 = 1008;
const MENU_ID_SCHEME_TIGER: i32 = 1009;
const MENU_ID_SCHEME_MOHU_ZRM: i32 = 1010;
const MENU_ID_THEME_BASE: i32 = 1100;
const MENU_ID_PACK_BASE: i32 = 1200;

const CUSTOM_SCHEMA_TOGGLE_VERTICAL: usize = 1;
const CUSTOM_SCHEMA_TOGGLE_PREEDIT_BAR: usize = 2;
const CUSTOM_SCHEMA_SCHEME_TIGER: usize = 3;
const CUSTOM_SCHEMA_SCHEME_MOHU_ZRM: usize = 4;
const CUSTOM_SCHEMA_PACK_OFFSET: usize = 100;

/// Floating toolbar layout restricted to controls actually implemented by `tiger-wind-service`.
/// Excludes unimplemented WindInput slots (`Punct`, `FullWidth`, `T2s`, `SoftKeyboard`).
#[cfg(any(windows, test))]
const TIGER_TOOLBAR_ITEMS: [ToolbarItem; 3] = [
    ToolbarItem::Mode,
    ToolbarItem::S2t,
    ToolbarItem::Settings,
];

const UI_PREFS_FILE: &str = "ui.json";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct UiPrefs {
    #[serde(default = "default_theme_name")]
    theme: String,
    #[serde(default)]
    vertical_layout: bool,
    /// Desktop floating toolbar visibility (Windows/Linux; hidden by default because the
    /// taskbar / tray icon already shows input mode and opens the main menu).
    #[serde(default)]
    toolbar_visible: bool,
    /// Persisted bottom-right anchor `(right, bottom)` after dragging the floating toolbar.
    #[serde(default)]
    toolbar_anchor: Option<(i32, i32)>,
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
            toolbar_visible: false,
            toolbar_anchor: None,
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

/// Pre-ack Stage-1 candidate list snapshot preserved while `pending_refined_ack` has not yet
/// been acknowledged via `UiEvent::RefinedRendered`, so navigation boundaries and explicit
/// selections stay aligned with the Stage-1 list visible to the user and held by `tiger-core`.
struct PreAckStage1 {
    selected: usize,
    candidates: Vec<String>,
    page_index: usize,
    total_pages: usize,
}

/// Captured candidate target when opening the candidate context menu or invoking a `CandidateOp`,
/// so asynchronous Stage-2 reordering cannot shift the target to a different candidate.
#[derive(Debug, Clone)]
struct CandidateMenuTarget {
    raw_text: String,
    surface: String,
    canon_surface: String,
    bare_code: Option<String>,
    is_full_dual: bool,
    mode: InputMode,
    in_amend: bool,
    has_multiple_candidates: bool,
}

impl CandidateMenuTarget {
    fn from_snapshot(snap: &SessionSnapshot, cand: &CandidateView) -> Self {
        let in_amend = snap
            .amend_ui
            .as_ref()
            .is_some_and(|a| a.phase != AmendPhase::Normal);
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
                let joined: String = cand
                    .spans
                    .iter()
                    .map(|sp| sp.raw_code.trim())
                    .collect();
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
        let has_multiple_candidates = snap.total_pages > 1 || snap.candidates.len() > 1;
        Self {
            raw_text,
            surface,
            canon_surface,
            bare_code,
            is_full_dual,
            mode: snap.mode,
            in_amend,
            has_multiple_candidates,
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

struct CoordState {
    chinese_mode: bool,
    input_blocked: bool,
    caps_lock: bool,
    vertical_layout: bool,
    toolbar_visible: bool,
    toolbar_anchor: Option<(i32, i32)>,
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
    pending_refined_ack: Option<RefinedAckToken>,
    pre_ack_stage1: Option<PreAckStage1>,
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
    menu_candidate_target: Option<CandidateMenuTarget>,
}

impl CoordState {
    fn to_prefs(&self) -> UiPrefs {
        UiPrefs {
            theme: self.persisted_theme.clone(),
            vertical_layout: self.vertical_layout,
            toolbar_visible: self.toolbar_visible,
            toolbar_anchor: self.toolbar_anchor,
            show_preedit_in_window: self.show_preedit_in_window,
        }
    }

    /// True when the candidate window (rather than host inline composition) owns the preedit text.
    fn uses_window_preedit(&self) -> bool {
        self.show_preedit_in_window || !self.host_inline_preedit
    }

    /// Displayed selection index matching the candidate list `tiger-core` currently indexes:
    /// while a Stage-2 refinement has not yet been acknowledged via `UiEvent::RefinedRendered`,
    /// keep using the pre-ack Stage-1 index so explicit selections never commit the wrong item.
    fn effective_selected(&self) -> usize {
        self.pre_ack_stage1
            .as_ref()
            .map_or(self.selected, |s1| s1.selected)
    }

    fn clear_pending_refined(&mut self) {
        self.pending_refined_ack = None;
        self.pre_ack_stage1 = None;
    }

    /// Advances or retreats the visible pre-ack Stage-1 highlight by 1 within the current page,
    /// keeping `self.selected` synced to the same candidate text in the pending Stage-2 snapshot.
    fn step_pre_ack_stage1(&mut self, next_s1_sel: usize) {
        let Some(s1) = self.pre_ack_stage1.as_mut() else {
            return;
        };
        s1.selected = next_s1_sel;
        let target_text = s1.candidates.get(next_s1_sel).map(|s| s.as_str());
        let s2_len = self.last_snapshot.as_ref().map_or(0, |s| s.candidates.len());
        self.selected = target_text
            .and_then(|t| {
                self.last_snapshot
                    .as_ref()
                    .and_then(|s| s.candidates.iter().position(|c| c.text == t))
            })
            .unwrap_or_else(|| next_s1_sel.min(s2_len.saturating_sub(1)));
    }

    /// Returns true if `snap` may advance UI state without regressing revision or clobbering an
    /// already-applied Stage-2 refined snapshot (`neural_pending == false`) with a late Stage-1
    /// fast snapshot (`neural_pending == true`) at the same revision.
    fn should_apply_snapshot(&self, snap: &SessionSnapshot) -> bool {
        if snap.revision < self.last_revision {
            return false;
        }
        if snap.revision == self.last_revision
            && snap.neural_pending
            && self
                .last_snapshot
                .as_ref()
                .is_some_and(|cur| cur.revision == snap.revision && !cur.neural_pending)
        {
            return false;
        }
        true
    }
}

pub struct TigerCoordinator {
    host: Arc<AsyncEngineHost>,
    push_server: Arc<PushServer>,
    ui_tx: UiSender,
    user_dir: PathBuf,
    theme_dirs: Vec<PathBuf>,
    restart_tx: Option<Sender<()>>,
    state: Mutex<CoordState>,
    fullscreen_cached: Arc<AtomicBool>,
    #[cfg(windows)]
    fullscreen_wake: Arc<(Mutex<(bool, bool)>, Condvar)>,
    #[cfg(windows)]
    icon_publisher: Mutex<Option<wind_ui::langbar_icon::LangBarIconPublisher>>,
    #[cfg(windows)]
    host_render: Mutex<Option<Arc<wind_bridge::host_render_windows::HostRenderManager>>>,
}

#[cfg(windows)]
impl Drop for TigerCoordinator {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.fullscreen_wake;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        guard.1 = true; // shutdown
        cvar.notify_all();
    }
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
        let toolbar_visible = prefs.toolbar_visible;
        let toolbar_anchor = prefs.toolbar_anchor;
        let show_preedit_in_window = prefs.show_preedit_in_window;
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
        let initial_caps_lock = query_caps_lock_state().unwrap_or(false);
        let fullscreen_cached = Arc::new(AtomicBool::new(false));
        #[cfg(windows)]
        let fullscreen_wake = Arc::new((Mutex::new((toolbar_visible, false)), Condvar::new()));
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
                caps_lock: initial_caps_lock,
                vertical_layout,
                toolbar_visible,
                toolbar_anchor,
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
                pending_refined_ack: None,
                pre_ack_stage1: None,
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
            fullscreen_cached,
            #[cfg(windows)]
            fullscreen_wake,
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

        #[cfg(windows)]
        coord.spawn_fullscreen_watcher();

        coord.apply_current_theme();
        #[cfg(any(windows, test))]
        {
            coord
                .ui_tx
                .send(UiCommand::SetToolbarLayout(TIGER_TOOLBAR_ITEMS.to_vec()));
            if let Some((right, bottom)) = toolbar_anchor {
                coord
                    .ui_tx
                    .send(UiCommand::SetToolbarAnchor { right, bottom });
            }
        }
        coord.ui_tx.send(UiCommand::SetCandidateLayout {
            vertical: vertical_layout,
            rotated: false,
            upright: false,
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
    fn spawn_fullscreen_watcher(self: &Arc<Self>) {
        let weak = Arc::downgrade(self);
        let wake = Arc::clone(&self.fullscreen_wake);
        let _ = std::thread::Builder::new()
            .name("tiger-fullscreen-watch".into())
            .spawn(move || {
                use std::time::Duration;
                loop {
                    let enabled = {
                        let (lock, cvar) = &*wake;
                        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                        while !guard.0 && !guard.1 {
                            let (g, _) = cvar
                                .wait_timeout(guard, Duration::from_secs(2))
                                .unwrap_or_else(|p| p.into_inner());
                            guard = g;
                            if weak.strong_count() == 0 {
                                return;
                            }
                        }
                        if guard.1 {
                            return;
                        }
                        guard.0
                    };
                    let Some(coord) = weak.upgrade() else {
                        return;
                    };
                    if enabled {
                        let now_fs = foreground_fullscreen_kind() != FullscreenKind::None;
                        let prev = coord.fullscreen_cached.swap(now_fs, Ordering::Relaxed);
                        if prev != now_fs {
                            let st = coord.lock_state();
                            let status = coord.build_status(&st);
                            let traditional = coord.host.default_config().traditional_output;
                            coord.sync_toolbar_ui(&st, &status, traditional);
                        }
                    }
                    drop(coord);
                    let (lock, cvar) = &*wake;
                    let guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                    if guard.1 {
                        return;
                    }
                    let _ = cvar.wait_timeout(guard, Duration::from_millis(500));
                }
            });
    }

    #[cfg(windows)]
    fn notify_fullscreen_watcher(&self, toolbar_enabled: bool) {
        let (lock, cvar) = &*self.fullscreen_wake;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        guard.0 = toolbar_enabled;
        cvar.notify_one();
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
            UiEvent::ToolbarMoved { right, bottom } => {
                self.save_toolbar_anchor(right, bottom);
            }
            UiEvent::CandidateFlipped(flipped) => {
                self.lock_state().candidates_flipped = flipped;
            }
            UiEvent::RefinedRendered(token) => {
                // Hold `CoordState` across leaf-only `ack_refined` (strict DAG: CoordState ->
                // sessions -> entry.session; never touches worker/full_slot) so clearing
                // `pre_ack_stage1` is atomic with advancing `last_polled_gen` in `tiger-core`.
                let mut st = self.lock_state();
                if st.pending_refined_ack == Some(token)
                    && st.active_session_id == token.session_id
                    && st.last_revision == token.revision
                {
                    let _ = self.host.ack_refined(token.session_id, token.revision);
                    st.clear_pending_refined();
                }
            }
            UiEvent::RequestCandidateMenu { page_local, x, y } => {
                self.open_candidate_context_menu(page_local, x, y);
            }
            UiEvent::RequestMainMenu(anchor) | UiEvent::RequestToolbarMenu { anchor, .. } => {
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
                    MenuKind::Command(cmd) => match cmd {
                        MenuCmd::SchemaEnglish => {
                            let _ = self.handle_toggle_mode();
                        }
                        MenuCmd::ToggleS2t => self.toggle_traditional(),
                        MenuCmd::ToggleToolbar => self.toggle_toolbar_visible(),
                        MenuCmd::SchemaSelect(CUSTOM_SCHEMA_TOGGLE_VERTICAL) => {
                            self.toggle_vertical_layout();
                        }
                        MenuCmd::SchemaSelect(CUSTOM_SCHEMA_TOGGLE_PREEDIT_BAR) => {
                            self.toggle_preedit_in_window();
                        }
                        MenuCmd::SchemaSelect(CUSTOM_SCHEMA_SCHEME_TIGER) => {
                            self.switch_input_scheme(InputScheme::Tiger);
                        }
                        MenuCmd::SchemaSelect(CUSTOM_SCHEMA_SCHEME_MOHU_ZRM) => {
                            self.switch_input_scheme(InputScheme::MohuZrm);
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

    fn hide_candidates(&self, st: &mut CoordState) {
        st.candidates_flipped = false;
        self.ui_tx.send(UiCommand::HideCandidates);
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
            st.clear_pending_refined();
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
            toolbar_visible: st.toolbar_visible,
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

    #[cfg(any(windows, test))]
    fn floating_toolbar_should_show(
        toolbar_visible: bool,
        ime_active: bool,
        fullscreen: bool,
    ) -> bool {
        toolbar_visible && ime_active && !fullscreen
    }

    fn sync_toolbar_ui(&self, st: &CoordState, status: &StatusUpdateData, traditional: bool) {
        let toolbar_state = ToolbarState {
            chinese_mode: status.chinese_mode,
            icon_label: status.icon_label.clone(),
            caps_lock: status.caps_lock,
            full_width: status.full_width,
            chinese_punct: status.chinese_punct,
            s2t_enabled: traditional,
            t2s_enabled: false,
            s2t_shown: true,
            soft_keyboard_on: false,
            input_blocked: st.input_blocked,
        };
        #[cfg(target_os = "macos")]
        {
            // macOS renders no floating toolbar; `UpdateToolbar` updates the system menu-bar icon.
            self.ui_tx.send(UiCommand::UpdateToolbar(toolbar_state));
        }
        #[cfg(windows)]
        {
            let fullscreen = self.fullscreen_cached.load(Ordering::Relaxed);
            if Self::floating_toolbar_should_show(st.toolbar_visible, st.ime_active, fullscreen) {
                self.ui_tx.send(UiCommand::UpdateToolbar(toolbar_state));
            } else {
                self.ui_tx.send(UiCommand::HideToolbar);
            }
        }
        #[cfg(all(not(windows), not(target_os = "macos")))]
        {
            // Linux floating toolbar panel pointer IPC is not wired; avoid allocating toolbar SHM.
            let _ = toolbar_state;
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
        let is_amend_active = amend.is_some_and(|a| a.phase != AmendPhase::Normal);
        let warning = amend
            .and_then(|a| a.warning.clone())
            .filter(|w| !w.is_empty());
        let pinned_count = amend.map_or(0, |a| a.pinned_count);
        let show_suspect =
            snap.config.enable_smart_amend && snap.config.enable_suspect_underline;
        let has_segment_decor = snap.preedit_segments.iter().any(|seg| {
            (show_suspect && seg.suspect_level > 0) || seg.focus_kind != PreeditFocusKind::None
        });
        if !is_amend_active && warning.is_none() && pinned_count == 0 && !has_segment_decor {
            return None;
        }

        let segments = snap
            .preedit_segments
            .iter()
            .map(|seg| PreeditSegView {
                display: seg.display.clone(),
                suspect_level: if show_suspect { seg.suspect_level } else { 0 },
                focus_kind: match seg.focus_kind {
                    PreeditFocusKind::None => PreeditSegFocus::None,
                    PreeditFocusKind::SoftSuspect => PreeditSegFocus::SoftSuspect,
                    PreeditFocusKind::LockedSolid => PreeditSegFocus::LockedSolid,
                    PreeditFocusKind::AmendPreview => PreeditSegFocus::AmendPreview,
                    PreeditFocusKind::Pinned => PreeditSegFocus::Pinned,
                },
            })
            .collect();

        let capsule = amend.and_then(|a| match a.phase {
            AmendPhase::Normal => None,
            AmendPhase::SlotEmpty => Some("+补码 __".to_string()),
            AmendPhase::CapsuleAux1 => Some(format!("+补码 {}_", a.aux_keys)),
            AmendPhase::CapsuleAux2Hold => {
                let mut chars = a.aux_keys.chars();
                match (chars.next(), chars.next()) {
                    (Some(c1), Some(c2)) => Some(format!("+补码 {c1}·{c2}?")),
                    _ => Some(format!("+补码 {}?", a.aux_keys)),
                }
            }
            AmendPhase::LockedFocus => {
                if a.aux_keys.is_empty() {
                    Some("锁格".to_string())
                } else {
                    Some(format!("锁格 +{}_", a.aux_keys))
                }
            }
        });

        let status_hint = amend.and_then(|a| match a.phase {
            AmendPhase::CapsuleAux2Hold => Some("1 留原补码 · 2 选撞码 · Space 上屏".to_string()),
            AmendPhase::SlotEmpty | AmendPhase::CapsuleAux1 | AmendPhase::LockedFocus
                if a.digit_pins_only =>
            {
                Some("选字钉死 · Space 上屏".to_string())
            }
            AmendPhase::Normal if a.pinned_count > 0 => {
                Some(format!("已钉死 {} 处", a.pinned_count))
            }
            _ => None,
        });

        Some(PreeditView {
            segments,
            capsule,
            status_hint,
            warning: warning.clone(),
            force_show_in_window: is_amend_active || warning.is_some() || pinned_count > 0,
        })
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
                    text_styled: StyledText::default(),
                    code: String::new(),
                    label: (i + 1).to_string(),
                    tooltip: Arc::clone(&empty_tip),
                    comment: StyledText::from(comment),
                    comment_above: StyledText::default(),
                    no_index: false,
                    diff_ranges,
                }
            })
            .collect()
    }

    fn emit_candidates_ui(&self, st: &mut CoordState) {
        if !Self::has_preedit(&st.last_snapshot) {
            st.clear_pending_refined();
            self.dismiss_menu_if_open(st);
            self.hide_candidates(st);
            return;
        }
        let Some(snap) = st.last_snapshot.as_ref() else {
            st.clear_pending_refined();
            self.dismiss_menu_if_open(st);
            self.hide_candidates(st);
            return;
        };
        let preedit = Self::format_preedit(snap);
        let preedit_caret = preedit.len();
        let preedit_view = Self::build_preedit_view(snap);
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
            preedit_host_owned: !st.uses_window_preedit(),
            preedit_view,
            refined_ack: st.pending_refined_ack,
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
    /// Uses `poll_refined_unacked` and defers `ack_refined` until `wind-ui` emits
    /// `UiEvent::RefinedRendered` so unrendered Layer-2 holds cannot reject continuation keys.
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
            "Stage-2 async neural refinement queued for UI render-ack"
        );
        let stage1 = st.pre_ack_stage1.take().unwrap_or_else(|| {
            let (candidates, page_index, total_pages) = st
                .last_snapshot
                .as_ref()
                .map_or((Vec::new(), 0, 1), |s| {
                    (
                        s.candidates.iter().map(|c| c.text.clone()).collect(),
                        s.page_index,
                        s.total_pages.max(1),
                    )
                });
            PreAckStage1 {
                selected: st.selected.min(candidates.len().saturating_sub(1)),
                candidates,
                page_index,
                total_pages,
            }
        });
        let prev_selected_text = if stage1.selected > 0 {
            stage1.candidates.get(stage1.selected).cloned()
        } else {
            None
        };
        let old_preedit = st.last_snapshot.as_ref().map(Self::format_preedit);
        let new_preedit = Self::format_preedit(&refined);
        st.last_revision = refined.revision;
        st.pending_refined_ack = Some(RefinedAckToken {
            session_id,
            revision: refined.revision,
        });
        st.pre_ack_stage1 = Some(stage1);
        if let Some(sel_text) = prev_selected_text {
            st.selected = refined
                .candidates
                .iter()
                .position(|c| c.text == sel_text)
                .unwrap_or(0);
        } else {
            st.selected = 0;
        }
        if st.hover >= 0 && (st.hover as usize) >= refined.candidates.len() {
            st.hover = -1;
        }
        st.last_snapshot = Some(refined);
        if !st.uses_window_preedit() && old_preedit.as_deref() != Some(new_preedit.as_str()) {
            let caret_utf16 = new_preedit.encode_utf16().count() as u32;
            let frame = encode_update_composition(&new_preedit, caret_utf16);
            self.push_composition_to_client(st.active_client, &frame);
        }
        self.emit_candidates_ui(&mut st);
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
                    st.clear_pending_refined();
                    st.last_snapshot = Some(snap);
                    st.selected = 0;
                    st.hover = -1;
                    self.emit_candidates_ui(&mut st);
                } else if committed.is_none()
                    && let Some(cur) = st.last_snapshot.as_ref()
                    && cur.revision == snap.revision
                    && !cur.neural_pending
                {
                    new_comp = Self::has_preedit(&st.last_snapshot)
                        .then(|| Self::format_preedit(cur));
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
            st.clear_pending_refined();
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

    fn resolve_candidate_target(st: &CoordState, page_local: usize) -> Option<CandidateMenuTarget> {
        let snap = st.last_snapshot.as_ref()?;
        let cand = if let Some(s1) = st.pre_ack_stage1.as_ref() {
            s1.candidates
                .get(page_local)
                .and_then(|txt| snap.candidates.iter().find(|c| c.text == *txt))
                .or_else(|| snap.candidates.get(page_local))
        } else {
            snap.candidates.get(page_local)
        }?;
        Some(CandidateMenuTarget::from_snapshot(snap, cand))
    }

    fn forget_habits_for_target(
        &self,
        target: &CandidateMenuTarget,
        scheme: InputScheme,
    ) -> Result<usize, String> {
        let mut total = 0usize;
        if !target.canon_surface.is_empty() {
            total += self
                .host
                .engine()
                .forget_user_habit_for_scheme(&target.canon_surface, Some(scheme))?;
        }
        if !target.surface.is_empty() && target.surface != target.canon_surface {
            total += self
                .host
                .engine()
                .forget_user_habit_for_scheme(&target.surface, Some(scheme))?;
        }
        Ok(total)
    }

    fn pin_candidate_target(&self, target: &CandidateMenuTarget, slot: u8) {
        if !(1..=PIN_AT_MAX).contains(&slot) {
            self.show_toast(&format!("固顶位次无效：{slot}"), ToastKind::Error);
            return;
        }
        if target.in_amend || !target.is_full_dual {
            self.show_toast("当前候选不支持固顶", ToastKind::Info);
            return;
        }
        let Some(code) = target.bare_code.as_deref() else {
            self.show_toast("当前候选不支持固顶", ToastKind::Info);
            return;
        };
        let scheme = self.active_scheme();
        match self.host.pin_candidate_at(scheme, code, &target.surface, slot) {
            Ok(_) => {
                self.refresh_active_candidates_after_override(Some(slot), true);
                let msg = if slot == 1 {
                    format!("已置顶「{}」到第 1 位", target.raw_text)
                } else {
                    format!("已固顶「{}」到第 {slot} 位", target.raw_text)
                };
                self.show_toast(&msg, ToastKind::Info);
            }
            Err(e) => {
                warn!("pin_candidate_at failed: {e}");
                self.show_toast(&format!("固顶失败：{e}"), ToastKind::Error);
            }
        }
    }

    fn apply_candidate_op(&self, op: CandidateOp, target: CandidateMenuTarget) {
        let scheme = self.active_scheme();
        match op {
            CandidateOp::MoveTop => self.pin_candidate_target(&target, 1),
            CandidateOp::PinAt(slot) => self.pin_candidate_target(&target, slot),
            CandidateOp::Reset => {
                if !target.in_amend
                    && target.is_full_dual
                    && let Some(code) = target.bare_code.as_deref()
                {
                    match self.host.unpin_candidate(scheme, code, &target.surface) {
                        Ok(true) => {
                            self.refresh_active_candidates_after_override(None, true);
                            self.show_toast(
                                &format!("已取消固顶「{}」", target.raw_text),
                                ToastKind::Info,
                            );
                            return;
                        }
                        Ok(false) => {}
                        Err(e) => {
                            warn!("unpin_candidate failed: {e}");
                            self.show_toast(&format!("取消固顶失败：{e}"), ToastKind::Error);
                            return;
                        }
                    }
                }
                match self.forget_habits_for_target(&target, scheme) {
                    Ok(deleted) => {
                        self.refresh_active_candidates_after_override(None, true);
                        let msg = if deleted > 0 {
                            format!("已遗忘「{}」习惯 ({deleted} 条)", target.raw_text)
                        } else {
                            format!("「{}」暂无个人学习记录", target.raw_text)
                        };
                        self.show_toast(&msg, ToastKind::Info);
                    }
                    Err(e) => {
                        warn!("forget_user_habit failed: {e}");
                        self.show_toast(&format!("重置失败：{e}"), ToastKind::Error);
                    }
                }
            }
            CandidateOp::Delete => {
                if target.in_amend {
                    self.show_toast("补码态不支持隐藏候选", ToastKind::Info);
                    return;
                }
                let hide_code: Option<Option<&str>> = if target.is_mohu_multichar(scheme) {
                    Some(None)
                } else if let Some(code) = target.bare_code.as_deref() {
                    Some(Some(code))
                } else {
                    None
                };
                if let Some(code_opt) = hide_code {
                    match self.host.hide_candidate(scheme, code_opt, &target.surface) {
                        Ok(_) => {
                            let _ = self.forget_habits_for_target(&target, scheme);
                            self.refresh_active_candidates_after_override(None, true);
                            let msg = if code_opt.is_none() {
                                format!("已全局屏蔽「{}」", target.raw_text)
                            } else {
                                format!("已隐藏「{}」", target.raw_text)
                            };
                            self.show_toast(&msg, ToastKind::Info);
                        }
                        Err(e) => {
                            warn!("hide_candidate failed: {e}");
                            self.show_toast(&format!("隐藏失败：{e}"), ToastKind::Error);
                        }
                    }
                } else {
                    match self.forget_habits_for_target(&target, scheme) {
                        Ok(deleted) => {
                            self.refresh_active_candidates_after_override(None, true);
                            self.show_toast(
                                &format!("已遗忘「{}」习惯 ({deleted} 条)", target.raw_text),
                                ToastKind::Info,
                            );
                        }
                        Err(e) => {
                            warn!("forget_user_habit failed: {e}");
                        }
                    }
                }
            }
            CandidateOp::HideHere => {
                if target.in_amend {
                    self.show_toast("补码态不支持隐藏候选", ToastKind::Info);
                    return;
                }
                let Some(code) = target.bare_code.as_deref() else {
                    self.show_toast("当前候选不支持按编码隐藏", ToastKind::Info);
                    return;
                };
                match self.host.hide_candidate(scheme, Some(code), &target.surface) {
                    Ok(_) => {
                        self.refresh_active_candidates_after_override(None, true);
                        self.show_toast(
                            &format!("已在此编码下隐藏「{}」", target.raw_text),
                            ToastKind::Info,
                        );
                    }
                    Err(e) => {
                        warn!("hide_candidate (HideHere) failed: {e}");
                        self.show_toast(&format!("隐藏失败：{e}"), ToastKind::Error);
                    }
                }
            }
            CandidateOp::MoveUp | CandidateOp::MoveDown | CandidateOp::ToggleCommon => {}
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
            self.ui_tx.send(UiCommand::SetCandidateLayout {
                vertical,
                rotated: false,
                upright: false,
            });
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

    fn toggle_toolbar_visible(&self) {
        let (visible, fullscreen, prefs) = {
            let mut st = self.lock_state();
            st.toolbar_visible = !st.toolbar_visible;
            let visible = st.toolbar_visible;
            if visible {
                // Keep toolbar active after opting in from the taskbar menu so clicking
                // buttons on it does not immediately hide it before the next focus event.
                st.ime_active = true;
            }
            let prefs = st.to_prefs();
            let fullscreen = self.fullscreen_cached.load(Ordering::Relaxed);
            self.broadcast_state(&st);
            (visible, fullscreen, prefs)
        };
        #[cfg(windows)]
        self.notify_fullscreen_watcher(visible);
        save_ui_prefs(&self.user_dir, &prefs);
        let msg = if !visible {
            "已隐藏悬浮工具栏"
        } else if fullscreen {
            "已开启悬浮工具栏，退出全屏后显示"
        } else {
            "已显示悬浮工具栏"
        };
        self.show_toast(msg, ToastKind::Info);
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

    fn save_toolbar_anchor(&self, right: i32, bottom: i32) {
        let prefs = {
            let mut st = self.lock_state();
            if st.toolbar_anchor == Some((right, bottom)) {
                return;
            }
            st.toolbar_anchor = Some((right, bottom));
            st.to_prefs()
        };
        save_ui_prefs(&self.user_dir, &prefs);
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
            let effective_sel = st.effective_selected();
            st.clear_pending_refined();
            let action = if !in_amend && effective_sel > 0 {
                TigerKeyAction::SelectCandidate {
                    index: effective_sel + 1,
                }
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
                    st.clear_pending_refined();
                    st.last_snapshot = None;
                    st.selected = 0;
                    st.hover = -1;
                    self.dismiss_menu_if_open(&mut st);
                    self.hide_candidates(&mut st);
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
        let reset_sid = if blocked {
            let sid = st.active_session_id;
            st.clear_pending_refined();
            st.last_snapshot = None;
            st.selected = 0;
            st.hover = -1;
            st.recent_commit_chars = 0;
            self.dismiss_menu_if_open(st);
            self.hide_candidates(st);
            Some(sid)
        } else {
            None
        };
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
        #[cfg(windows)]
        let toolbar_visible = st.toolbar_visible;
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
        #[cfg(windows)]
        items.push(MenuItemSpec::leaf(
            "显示悬浮工具栏",
            MenuKind::Command(MenuCmd::ToggleToolbar),
            true,
            toolbar_visible,
        ));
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
            let ps = st
                .last_snapshot
                .as_ref()
                .map_or(8, |s| s.config.page_size)
                .clamp(1, PIN_AT_MAX as usize) as u8;
            (target, ps)
        };

        let scheme = self.active_scheme();
        let existing_pin_slot = if target.is_full_dual {
            target.bare_code.as_deref().and_then(|code| {
                self.host
                    .list_candidate_overrides(Some(scheme))
                    .into_iter()
                    .find(|ov| {
                        ov.kind == CandidateOverrideKind::Pin
                            && ov.code == code
                            && ov.surface == target.canon_surface
                    })
                    .map(|ov| ov.pin_slot)
            })
        } else {
            None
        };

        let mut items = vec![MenuItemSpec::leaf(
            format!("复制「{}」", target.raw_text),
            MenuKind::Copy,
            true,
            false,
        )];

        if !target.in_amend {
            if target.is_full_dual && target.bare_code.is_some() {
                items.push(MenuItemSpec::separator());
                items.push(MenuItemSpec::leaf(
                    "置顶到第 1 位",
                    MenuKind::Op(CandidateOp::MoveTop),
                    true,
                    existing_pin_slot == Some(1),
                ));
                let pin_children = (1..=page_size)
                    .map(|slot| {
                        MenuItemSpec::leaf(
                            format!("第 {slot} 位"),
                            MenuKind::Op(CandidateOp::PinAt(slot)),
                            true,
                            existing_pin_slot == Some(slot),
                        )
                    })
                    .collect();
                items.push(MenuItemSpec::submenu("固定到第 N 位", pin_children));
                if let Some(slot) = existing_pin_slot {
                    items.push(MenuItemSpec::leaf(
                        format!("取消固顶（第 {slot} 位）"),
                        MenuKind::Op(CandidateOp::Reset),
                        true,
                        false,
                    ));
                }
            }

            items.push(MenuItemSpec::separator());
            let can_hide = target.has_multiple_candidates;
            if target.is_mohu_multichar(scheme) {
                items.push(MenuItemSpec::leaf(
                    format!("屏蔽「{}」（全局）", target.raw_text),
                    MenuKind::Op(CandidateOp::Delete),
                    can_hide,
                    false,
                ));
                if target.bare_code.is_some() {
                    items.push(MenuItemSpec::leaf(
                        "仅在此编码下隐藏",
                        MenuKind::Op(CandidateOp::HideHere),
                        can_hide,
                        false,
                    ));
                }
                if existing_pin_slot.is_none() {
                    items.push(MenuItemSpec::leaf(
                        format!("忘记「{}」习惯", target.raw_text),
                        MenuKind::Op(CandidateOp::Reset),
                        true,
                        false,
                    ));
                }
            } else if target.bare_code.is_some() {
                items.push(MenuItemSpec::leaf(
                    format!("隐藏「{}」", target.raw_text),
                    MenuKind::Op(CandidateOp::Delete),
                    can_hide,
                    false,
                ));
                if existing_pin_slot.is_none() {
                    items.push(MenuItemSpec::leaf(
                        format!("忘记「{}」习惯", target.raw_text),
                        MenuKind::Op(CandidateOp::Reset),
                        true,
                        false,
                    ));
                }
            } else {
                items.push(MenuItemSpec::leaf(
                    format!("忘记「{}」习惯", target.raw_text),
                    MenuKind::Op(CandidateOp::Delete),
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

        let mut need_broadcast = false;
        if !st.ime_active {
            st.ime_active = true;
            if st.toolbar_visible {
                need_broadcast = true;
            }
        }
        let caps_now = (data.toggles & TOGGLE_CAPSLOCK) != 0;
        if st.caps_lock != caps_now {
            st.caps_lock = caps_now;
            need_broadcast = true;
        }
        if need_broadcast {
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
            st.effective_selected(),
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
                    if let Some(ref s1) = st.pre_ack_stage1 {
                        (s1.selected, s1.candidates.len(), s1.page_index, s1.total_pages)
                    } else {
                        st.last_snapshot.as_ref().map_or((0, 0, 0, 1), |s| {
                            (st.selected, s.candidates.len(), s.page_index, s.total_pages.max(1))
                        })
                    };
                if count == 0 {
                    return BridgeKeyAction::Consumed;
                }
                if delta > 0 {
                    if sel + 1 < count {
                        if st.pre_ack_stage1.is_some() {
                            st.step_pre_ack_stage1(sel + 1);
                        } else {
                            st.selected += 1;
                        }
                        self.emit_candidates_ui(&mut st);
                    } else if cur_page + 1 < total_pages {
                        let sid = st.active_session_id;
                        let blocked = st.input_blocked;
                        st.clear_pending_refined();
                        drop(st);
                        if let Some(snap) = self.host.process_key_fast(
                            sid,
                            TigerKeyAction::PageNext,
                            blocked,
                        ) {
                            let mut st = self.lock_state();
                            if st.ime_active
                                && st.active_session_id == sid
                                && st.should_apply_snapshot(&snap)
                            {
                                let next_sel = if snap.page_index != cur_page {
                                    0
                                } else {
                                    st.selected.min(snap.candidates.len().saturating_sub(1))
                                };
                                st.last_revision = snap.revision;
                                st.clear_pending_refined();
                                st.last_snapshot = Some(snap);
                                st.selected = next_sel;
                                self.emit_candidates_ui(&mut st);
                            }
                        }
                    }
                } else if sel > 0 {
                    if st.pre_ack_stage1.is_some() {
                        st.step_pre_ack_stage1(sel - 1);
                    } else {
                        st.selected -= 1;
                    }
                    self.emit_candidates_ui(&mut st);
                } else if cur_page > 0 {
                    let sid = st.active_session_id;
                    let blocked = st.input_blocked;
                    st.clear_pending_refined();
                    drop(st);
                    if let Some(snap) = self.host.process_key_fast(
                        sid,
                        TigerKeyAction::PagePrev,
                        blocked,
                    ) {
                        let mut st = self.lock_state();
                        if st.ime_active
                            && st.active_session_id == sid
                            && st.should_apply_snapshot(&snap)
                        {
                            let last_idx = snap.candidates.len().saturating_sub(1);
                            let next_sel = if snap.page_index != cur_page {
                                last_idx
                            } else {
                                st.selected.min(last_idx)
                            };
                            st.last_revision = snap.revision;
                            st.clear_pending_refined();
                            st.last_snapshot = Some(snap);
                            st.selected = next_sel;
                            self.emit_candidates_ui(&mut st);
                        }
                    }
                }
                BridgeKeyAction::Consumed
            }
            MappedKey::Engine(action) => {
                let sid = st.active_session_id;
                let blocked = st.input_blocked;
                st.clear_pending_refined();
                drop(st);
                let Some(snap) = self.host.process_key_fast(sid, action, blocked) else {
                    return BridgeKeyAction::PassThrough;
                };
                self.apply_snapshot_to_bridge_action(sid, had_preedit, snap)
            }
        }
    }

    fn handle_focus_gained(&self, data: &FocusData) -> Option<StatusUpdateData> {
        let (status, _traditional, _input_blocked, _toolbar_visible, reset_sid) = {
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
                st.toolbar_visible,
                reset_sid,
            )
        };
        if let Some(sid) = reset_sid {
            let _ = self.host.reset_session(sid, false);
        }
        #[cfg(windows)]
        {
            if _toolbar_visible {
                self.notify_fullscreen_watcher(true);
            }
            self.push_activation_status_data(
                data.client_token,
                &status,
                _traditional,
                _input_blocked,
            );
        }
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
            st.ime_active = false;
            let sid = st.active_session_id;
            st.clear_pending_refined();
            st.last_snapshot = None;
            st.selected = 0;
            st.hover = -1;
            st.recent_commit_chars = 0;
            self.dismiss_menu_if_open(&mut st);
            self.hide_candidates(&mut st);
            #[cfg(windows)]
            self.ui_tx.send(UiCommand::HideToolbar);
            sid
        };
        let _ = self.host.reset_session(sid, false);
    }

    fn handle_ime_activated(&self, client_token: u64) -> Option<StatusUpdateData> {
        let (status, _traditional, _input_blocked, _toolbar_visible) = {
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
                st.toolbar_visible,
            )
        };
        #[cfg(windows)]
        {
            if _toolbar_visible {
                self.notify_fullscreen_watcher(true);
            }
            self.push_activation_status_data(client_token, &status, _traditional, _input_blocked);
        }
        Some(status)
    }

    fn handle_ime_deactivated(&self, client_token: u64) {
        let sid = {
            let mut st = self.lock_state();
            if client_token != 0 && st.active_client != 0 && client_token != st.active_client {
                return;
            }
            st.ime_active = false;
            let sid = st.active_session_id;
            st.clear_pending_refined();
            st.last_snapshot = None;
            st.selected = 0;
            st.hover = -1;
            st.recent_commit_chars = 0;
            self.dismiss_menu_if_open(&mut st);
            self.hide_candidates(&mut st);
            #[cfg(windows)]
            self.ui_tx.send(UiCommand::HideToolbar);
            sid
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
            "toggle_toolbar" => self.toggle_toolbar_visible(),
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
            let sid = st.active_session_id;
            st.clear_pending_refined();
            st.last_snapshot = None;
            st.selected = 0;
            st.hover = -1;
            self.dismiss_menu_if_open(&mut st);
            self.hide_candidates(&mut st);
            sid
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
            let effective_sel = st.effective_selected();
            st.clear_pending_refined();
            let vk = data.trigger_key as u32;
            let shift = is_shift_held(data.modifiers);
            let shortcut = is_shortcut_held(data.modifiers);
            let action = match vk {
                keymap::VK_RETURN => TigerKeyAction::Enter,
                keymap::VK_ESCAPE => TigerKeyAction::Escape,
                keymap::VK_SPACE => {
                    if !in_amend && effective_sel > 0 {
                        TigerKeyAction::SelectCandidate {
                            index: effective_sel + 1,
                        }
                    } else {
                        TigerKeyAction::Space
                    }
                }
                _ => {
                    if !shortcut
                        && let Some(ch) = vk_to_ascii(vk, shift, st.caps_lock)
                    {
                        TigerKeyAction::Char { ch }
                    } else if !in_amend && effective_sel > 0 {
                        TigerKeyAction::SelectCandidate {
                            index: effective_sel + 1,
                        }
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
                st.clear_pending_refined();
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
            st.clear_pending_refined();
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
                    st.clear_pending_refined();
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
        let (sid, blocked) = {
            let mut st = self.lock_state();
            if !Self::has_preedit(&st.last_snapshot) {
                return;
            }
            st.clear_pending_refined();
            (st.active_session_id, st.input_blocked)
        };
        let action = if delta > 0 {
            TigerKeyAction::PagePrev
        } else {
            TigerKeyAction::PageNext
        };
        let Some(snap) = self.host.process_key_fast(sid, action, blocked) else {
            return;
        };
        let mut st = self.lock_state();
        if st.ime_active && st.active_session_id == sid && st.should_apply_snapshot(&snap) {
            st.last_revision = snap.revision;
            st.clear_pending_refined();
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
        let active_scheme = self.active_scheme();
        let available_schemes = self.host.engine().available_schemes();
        let chinese_mode = st.chinese_mode;
        let vertical = st.vertical_layout;
        let show_preedit_in_window = st.show_preedit_in_window;
        #[cfg(windows)]
        let toolbar_visible = st.toolbar_visible;
        let current_theme = st.theme_name.clone();
        drop(st);

        let mut items = vec![
            MenuNode {
                id: MENU_ID_TOGGLE_MODE,
                separator: false,
                checked: chinese_mode,
                disabled: false,
                label: if chinese_mode {
                    format!("中/英切换 (当前：{})", scheme_mode_name(active_scheme))
                } else {
                    "中/英切换 (当前：纯英文)".into()
                },
                children: Vec::new(),
            },
        ];
        if available_schemes.len() > 1 {
            let scheme_children = available_schemes
                .iter()
                .map(|&scheme| MenuNode {
                    id: match scheme {
                        InputScheme::Tiger => MENU_ID_SCHEME_TIGER,
                        InputScheme::MohuZrm => MENU_ID_SCHEME_MOHU_ZRM,
                    },
                    separator: false,
                    checked: scheme == active_scheme,
                    disabled: false,
                    label: scheme_display_name(scheme).into(),
                    children: Vec::new(),
                })
                .collect();
            items.push(MenuNode {
                id: 0,
                separator: false,
                checked: false,
                disabled: false,
                label: "输入方案".into(),
                children: scheme_children,
            });
        }
        items.extend([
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
            MenuNode {
                id: MENU_ID_TOGGLE_PREEDIT_BAR,
                separator: false,
                checked: show_preedit_in_window,
                disabled: false,
                label: "显示编码栏".into(),
                children: Vec::new(),
            },
        ]);
        #[cfg(windows)]
        items.push(MenuNode {
            id: MENU_ID_TOGGLE_TOOLBAR,
            separator: false,
            checked: toolbar_visible,
            disabled: false,
            label: "显示悬浮工具栏".into(),
            children: Vec::new(),
        });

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
            MENU_ID_TOGGLE_TOOLBAR => self.toggle_toolbar_visible(),
            MENU_ID_TOGGLE_PREEDIT_BAR => self.toggle_preedit_in_window(),
            MENU_ID_SCHEME_TIGER => self.switch_input_scheme(InputScheme::Tiger),
            MENU_ID_SCHEME_MOHU_ZRM => self.switch_input_scheme(InputScheme::MohuZrm),
            MENU_ID_RELOAD_ENGINE => match self.host.reload_engine() {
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
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::mpsc;
    use tiger_core::{Engine, ModelSelection};
    use wind_bridge::push::PushConfig;
    use wind_ipc::protocol::{MOD_ALT, MOD_LCTRL, MOD_RCTRL, MOD_SHORTCUT};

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

        // Syllable separator `'` keeps raw ASCII composition without WYSIWYG.
        let act_sep = coord.handle_key_event_policed(&key_down(keymap::VK_QUOTE));
        assert!(matches!(act_sep, BridgeKeyAction::UpdateComposition { ref text, .. } if text == "`tao'"));
        let _ = coord.handle_key_event_policed(&key_down(VK_T));
        let _ = coord.handle_key_event_policed(&key_down(VK_I));
        let act_tie = coord.handle_key_event_policed(&key_down(VK_E));
        assert!(matches!(act_tie, BridgeKeyAction::UpdateComposition { ref text, .. } if text == "`tao'tie"));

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

        // `;` in reverse lookup commits `#1` candidate and appends `；`.
        let act_semi = coord.handle_key_event_policed(&key_down(keymap::VK_SEMICOLON));
        assert!(matches!(act_semi, BridgeKeyAction::InsertText { ref text, .. } if text.ends_with('；')));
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
    fn shift_slash_commits_question_mark_while_bare_slash_enters_quick_symbol() {
        let (coord, _rx, _dir) = make_test_coordinator();

        // Shift + / from Idle commits fullwidth `？` instead of opening `/` QuickSymbol mode.
        let mut q = key_down(keymap::VK_SLASH);
        q.modifiers = MOD_SHIFT | MOD_LSHIFT;
        let act_idle = coord.handle_key_event_policed(&q);
        assert!(
            matches!(act_idle, BridgeKeyAction::InsertText { ref text, new_composition: None, .. } if text == "？"),
            "expected Shift+/ from Idle to commit '？', got {act_idle:?}"
        );

        // Shift + / while composing commits `#1` candidate + `？`.
        assert!(matches!(
            coord.handle_key_event_policed(&key_down(VK_J)),
            BridgeKeyAction::UpdateComposition { .. }
        ));
        assert!(matches!(
            coord.handle_key_event_policed(&key_down(VK_X)),
            BridgeKeyAction::UpdateComposition { .. }
        ));
        let act_comp = coord.handle_key_event_policed(&q);
        assert!(
            matches!(act_comp, BridgeKeyAction::InsertText { ref text, new_composition: None, .. } if text == "你？"),
            "expected Shift+/ during composition to commit '你？', got {act_comp:?}"
        );

        // Unshifted `/` from Idle still opens `/` QuickSymbol mode.
        let act_slash = coord.handle_key_event_policed(&key_down(keymap::VK_SLASH));
        assert!(
            matches!(act_slash, BridgeKeyAction::UpdateComposition { ref text, .. } if text == "/"),
            "expected bare '/' from Idle to enter QuickSymbol, got {act_slash:?}"
        );
    }

    #[test]
    fn commit_request_respects_lr_shift_and_ignores_shortcut_vk_text() {
        let (coord, _rx, _dir) = make_test_coordinator();

        for mods in [MOD_LSHIFT, MOD_RSHIFT] {
            let _ = coord.handle_key_event(&key_down(VK_J));
            let _ = coord.handle_key_event(&key_down(VK_X));
            let res = coord
                .handle_commit_request(&CommitRequestData {
                    barrier_seq: 1,
                    trigger_key: keymap::VK_SLASH as u16,
                    modifiers: mods,
                    input_buffer: String::new(),
                })
                .expect("commit result");
            assert_eq!(
                res.text, "你？",
                "expected handle_commit_request with mods={mods:#x} to commit '你？'"
            );
        }

        // Shortcut modifiers (including bare MOD_LCTRL / MOD_RCTRL) must commit pending
        // composition rather than feeding the letter key into the engine.
        for mods in [MOD_SHORTCUT, MOD_LCTRL, MOD_RCTRL] {
            let _ = coord.handle_key_event(&key_down(VK_J));
            let _ = coord.handle_key_event(&key_down(VK_X));
            let res = coord
                .handle_commit_request(&CommitRequestData {
                    barrier_seq: 2,
                    trigger_key: VK_V as u16,
                    modifiers: mods,
                    input_buffer: String::new(),
                })
                .expect("commit result");
            assert_eq!(
                res.text, "你",
                "expected shortcut commit request mods={mods:#x} to commit top-1 '你'"
            );
            assert!(res.new_composition.is_empty());
        }
    }

    #[test]
    fn generic_vk_shift_tap_toggles_mode_and_lctrl_blocks_toggle() {
        let (coord, _rx, _dir) = make_test_coordinator();

        // Generic VK_SHIFT (0x10) with MOD_SHIFT (WebView2/Chromium/synthetic path) toggles mode.
        let generic_shift_up = KeyEventData {
            key_code: keymap::VK_SHIFT,
            scan_code: 0,
            modifiers: MOD_SHIFT,
            event_type: EVENT_KEY_UP,
            toggles: 0,
            event_seq: 1,
            prev_char: 0,
            seq_char: 0,
        };
        let resp = coord.handle_key_event(&generic_shift_up);
        assert!(matches!(resp, BridgeKeyAction::StatusUpdate(ref s) if !s.chinese_mode));

        // MOD_LCTRL on Shift key-up must prevent toggling mode.
        let mut ctrl_shift_up = generic_shift_up.clone();
        ctrl_shift_up.modifiers = MOD_SHIFT | MOD_LCTRL;
        let blocked = coord.handle_key_event(&ctrl_shift_up);
        assert!(matches!(blocked, BridgeKeyAction::PassThrough));
        assert!(!coord.lock_state().chinese_mode);

        // Clean generic VK_SHIFT key-up toggles back to Chinese mode.
        let resp2 = coord.handle_key_event(&generic_shift_up);
        assert!(matches!(resp2, BridgeKeyAction::StatusUpdate(ref s) if s.chinese_mode));
    }

    #[test]
    fn idle_passthrough_punct_sync_frames_match_tsf_wire_format() {
        let frames = TigerCoordinator::idle_passthrough_punct_sync_frames();
        let expected_val = encode_custom_en_punct_value(IDLE_PASSTHROUGH_PUNCT_CHARS);
        assert_eq!(expected_val[0] as usize, IDLE_PASSTHROUGH_PUNCT_CHARS.len());
        assert_eq!(
            frames[0],
            encode_sync_config(CONFIG_KEY_CN_PASSTHROUGH_PUNCT, &expected_val)
        );
        assert_eq!(
            frames[1],
            encode_sync_config(CONFIG_KEY_EN_PASSTHROUGH_PUNCT, &expected_val)
        );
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
            build_langbar_tooltip(&status_zh, InputScheme::Tiger, false, false),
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
            build_langbar_tooltip(&status_trad, InputScheme::Tiger, true, false),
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
            build_langbar_tooltip(&status_en, InputScheme::Tiger, true, false),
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

    #[test]
    fn toolbar_defaults_hidden_with_real_controls_only_and_persists_toggle_and_anchor() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../data");
        let engine = Arc::new(
            tiger_core::Engine::load_from_dir_with_options(
                &data_dir,
                None,
                ModelSelection::Disabled,
                &[],
                ModelSelection::Disabled,
                &[],
            )
            .expect("load core.tigerdict"),
        );
        let host = Arc::new(AsyncEngineHost::new(engine));
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let push = Arc::new(PushServer::new(PushConfig {
            suffix: format!("_tb_test_{seq}"),
            write_timeout_ms: 1000,
        }));
        let (tx, rx) = mpsc::channel();
        let test_dir = std::env::temp_dir().join(format!(
            "tiger_wind_tb_test_{}_{}",
            std::process::id(),
            seq
        ));
        let _guard = TempDirGuard(test_dir.clone());
        let coord = TigerCoordinator::new(
            host.clone(),
            push.clone(),
            UiSender::new(tx, None),
            test_dir.clone(),
            Vec::new(),
            None,
            false,
            None,
        );

        // Startup must restrict toolbar layout to the 3 working controls (no dead placeholders)
        // and enable above-caret flipping + preedit swap so `CandidateFlipped` actually fires.
        let mut saw_layout = None;
        let mut saw_flip_above = false;
        let mut saw_swap_above = false;
        while let Ok(cmd) = rx.try_recv() {
            match cmd {
                UiCommand::SetToolbarLayout(items) => saw_layout = Some(items),
                UiCommand::SetCandidateFlipWhenAbove(true) => saw_flip_above = true,
                UiCommand::SetCandidateSwapWhenAbove(true) => saw_swap_above = true,
                _ => {}
            }
        }
        assert_eq!(
            saw_layout,
            Some(vec![
                ToolbarItem::Mode,
                ToolbarItem::S2t,
                ToolbarItem::Settings
            ])
        );
        assert!(saw_flip_above, "expected SetCandidateFlipWhenAbove(true)");
        assert!(saw_swap_above, "expected SetCandidateSwapWhenAbove(true)");
        // Floating toolbar defaults to hidden, ime_active starts false.
        assert!(!coord.lock_state().toolbar_visible);
        assert!(!coord.lock_state().ime_active);
        assert!(!coord.build_status(&coord.lock_state()).toolbar_visible);

        // Toggling toolbar ON while unfocused (`ime_active == false`, e.g. from taskbar menu)
        // must activate `ime_active` so subsequent toolbar clicks do not hide it under the cursor.
        let status = coord.handle_menu_command("toggle_toolbar").unwrap();
        assert!(status.toolbar_visible);
        assert!(coord.lock_state().ime_active);
        coord.handle_ui_event(UiEvent::Toolbar(ToolbarAction::ToggleMode));
        assert!(coord.lock_state().ime_active);
        coord.handle_ui_event(UiEvent::Toolbar(ToolbarAction::ToggleS2t));
        assert!(coord.lock_state().ime_active);

        // Losing focus clears `ime_active`; typing in a transient host recovers it.
        coord.handle_focus_lost(0, FocusLostReason::Thread);
        assert!(!coord.lock_state().ime_active);
        let _ = coord.handle_key_event(&key_down(VK_J));
        assert!(coord.lock_state().ime_active);

        coord.handle_ui_event(UiEvent::ToolbarMoved {
            right: 1440,
            bottom: 900,
        });
        let loaded = load_ui_prefs(&test_dir);
        assert!(loaded.toolbar_visible);
        assert_eq!(loaded.toolbar_anchor, Some((1440, 900)));

        // Re-instantiating replays the persisted toolbar anchor.
        let (tx2, rx2) = mpsc::channel();
        let coord2 = TigerCoordinator::new(
            host,
            push,
            UiSender::new(tx2, None),
            test_dir,
            Vec::new(),
            None,
            false,
            None,
        );
        assert!(coord2.lock_state().toolbar_visible);
        let mut replayed_anchor = None;
        while let Ok(cmd) = rx2.try_recv() {
            if let UiCommand::SetToolbarAnchor { right, bottom } = cmd {
                replayed_anchor = Some((right, bottom));
            }
        }
        assert_eq!(replayed_anchor, Some((1440, 900)));

        // Floating toolbar visibility gate requires opt-in, active focus, and non-fullscreen.
        assert!(!TigerCoordinator::floating_toolbar_should_show(
            false, true, false
        ));
        assert!(!TigerCoordinator::floating_toolbar_should_show(
            true, false, false
        ));
        assert!(!TigerCoordinator::floating_toolbar_should_show(
            true, true, true
        ));
        assert!(TigerCoordinator::floating_toolbar_should_show(
            true, true, false
        ));
    }

    #[test]
    fn normal_typing_omits_mode_label_and_preedit_bar_toggle_uses_host_placeholder() {
        let (coord, rx, _dir) = make_test_coordinator();

        // Default inline mode: host gets real preedit text and candidate bar omits '虎'/'繁'.
        let act1 = coord.handle_key_event_policed(&key_down(VK_J));
        assert!(
            matches!(act1, BridgeKeyAction::UpdateComposition { ref text, caret_pos } if text != COMPOSITION_PLACEHOLDER && caret_pos > 0),
            "default inline mode should send real preedit to host: {act1:?}"
        );
        let _ = coord.handle_key_event_policed(&key_down(VK_X));
        let mut last_label = None;
        let mut last_host_owned = None;
        while let Ok(cmd) = rx.try_recv() {
            if let UiCommand::UpdateCandidates {
                mode_label,
                preedit_host_owned,
                ..
            } = cmd
            {
                last_label = Some(mode_label);
                last_host_owned = Some(preedit_host_owned);
            }
        }
        assert_eq!(
            last_label.as_deref(),
            Some(""),
            "normal DualTrack typing must not clutter candidate bar with '虎'/'繁'"
        );
        assert_eq!(last_host_owned, Some(true));

        // Toggling "候选窗显示编码栏" switches preedit_host_owned to false, persists,
        // and causes subsequent policed key events to send COMPOSITION_PLACEHOLDER (no duplicate text).
        coord.handle_menu_action_id(MENU_ID_TOGGLE_PREEDIT_BAR);
        let mut toggled_host_owned = None;
        while let Ok(cmd) = rx.try_recv() {
            if let UiCommand::UpdateCandidates {
                preedit_host_owned, ..
            } = cmd
            {
                toggled_host_owned = Some(preedit_host_owned);
            }
        }
        assert_eq!(toggled_host_owned, Some(false));
        assert!(load_ui_prefs(&coord.user_dir).show_preedit_in_window);
        assert!(coord.preedit_uses_placeholder());
        let act_placeholder = coord.handle_key_event_policed(&key_down(VK_B));
        assert!(
            matches!(act_placeholder, BridgeKeyAction::UpdateComposition { ref text, caret_pos: 0 } if text == COMPOSITION_PLACEHOLDER),
            "window-preedit mode must replace host inline composition with placeholder: {act_placeholder:?}"
        );

        // Turning off show_preedit_in_window but reporting host.display inline_preedit=false
        // still forces window preedit + placeholder for non-inline hosts (e.g., XIM apps).
        coord.handle_menu_action_id(MENU_ID_TOGGLE_PREEDIT_BAR);
        assert!(!coord.preedit_uses_placeholder());
        coord.handle_ext("host.display", br#"{"inline_preedit":false}"#);
        assert!(coord.preedit_uses_placeholder());

        // Special temporary mode (verbatim `'`) still renders its mode chip ("英").
        let _ = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));
        while rx.try_recv().is_ok() {}
        let _ = coord.handle_key_event(&key_down(keymap::VK_QUOTE));
        let mut special_label = None;
        while let Ok(cmd) = rx.try_recv() {
            if let UiCommand::UpdateCandidates { mode_label, .. } = cmd {
                special_label = Some(mode_label);
            }
        }
        assert_eq!(special_label.as_deref(), Some("英"));
    }

    #[test]
    fn candidate_flipped_inverts_up_down_resets_cleanly_and_capslock_passes_through() {
        let (coord, rx, _dir) = make_test_coordinator();

        // Enable vertical layout so switching back to horizontal exercises flip clearing.
        coord.handle_menu_action_id(MENU_ID_TOGGLE_VERTICAL);
        let _ = coord.handle_key_event(&key_down(VK_J));
        let _ = coord.handle_key_event(&key_down(VK_X));
        assert_eq!(coord.lock_state().selected, 0);

        // When candidate list is flipped above caret, VK_UP moves to next candidate (#2, idx 1).
        coord.handle_ui_event(UiEvent::CandidateFlipped(true));
        let _ = coord.handle_key_event(&key_down(keymap::VK_UP));
        assert_eq!(coord.lock_state().selected, 1);
        let _ = coord.handle_key_event(&key_down(keymap::VK_DOWN));
        assert_eq!(coord.lock_state().selected, 0);
        // Horizontal arrow keys route to preedit Amend focus rather than moving candidate highlight.
        let _ = coord.handle_key_event(&key_down(keymap::VK_RIGHT));
        assert_eq!(coord.lock_state().selected, 0);

        // Toggling vertical -> horizontal immediately clears `candidates_flipped` and re-emits UI.
        while rx.try_recv().is_ok() {}
        coord.handle_menu_action_id(MENU_ID_TOGGLE_VERTICAL);
        assert!(!coord.lock_state().candidates_flipped);
        let mut saw_relayout = false;
        while let Ok(cmd) = rx.try_recv() {
            if matches!(cmd, UiCommand::UpdateCandidates { .. }) {
                saw_relayout = true;
            }
        }
        assert!(saw_relayout, "expected immediate UpdateCandidates on layout toggle");

        // Synchronous teardown paths clear `candidates_flipped`.
        coord.handle_ui_event(UiEvent::CandidateFlipped(true));
        coord.handle_composition_terminated();
        assert!(!coord.lock_state().candidates_flipped);

        coord.handle_ui_event(UiEvent::CandidateFlipped(true));
        coord.handle_focus_lost(0, FocusLostReason::Thread);
        assert!(!coord.lock_state().candidates_flipped);

        coord.handle_ui_event(UiEvent::CandidateFlipped(true));
        coord.handle_ime_deactivated(0);
        assert!(!coord.lock_state().candidates_flipped);

        // CapsLock from Idle passes letters straight through (no CapSpan composition),
        // clears `chinese_punct`, and sets icon_label = "A" + CapsLock tooltip.
        let mut caps_a = key_down(keymap::VK_A);
        caps_a.toggles = TOGGLE_CAPSLOCK;
        let caps_act = coord.handle_key_event(&caps_a);
        assert!(
            matches!(caps_act, BridgeKeyAction::PassThrough),
            "CapsLock letter from Idle must pass through as uppercase English: {caps_act:?}"
        );
        {
            let st = coord.lock_state();
            let status = coord.build_status(&st);
            assert_eq!(status.icon_label, "A");
            assert!(!status.chinese_punct, "CapsLock must clear chinese_punct");
            let spec = build_icon_spec(&status);
            assert_eq!(spec.label, "A");
            assert!(spec.english);
            assert_eq!(spec.punct, PunctBadge::None);
            assert_eq!(
                build_langbar_tooltip(&status, InputScheme::Tiger, false, false),
                "虎码整句输入法 (大写锁定)"
            );
        }

        // Theme switch toast uses Chinese display label rather than raw internal ID.
        while rx.try_recv().is_ok() {}
        coord.handle_menu_action_id(MENU_ID_THEME_BASE + 3); // "msime" -> "现代简白"
        let mut saw_cn_toast = false;
        while let Ok(cmd) = rx.try_recv() {
            if let UiCommand::ShowToast { text, .. } = cmd
                && text.contains("现代简白")
            {
                saw_cn_toast = true;
            }
        }
        assert!(saw_cn_toast, "expected Chinese theme label in toast");
    }

    #[test]
    fn concurrent_on_neural_refined_commits_without_deadlock_or_dropped_text() {
        let (coord, _rx, _dir) = make_test_coordinator();
        let sid = coord.lock_state().active_session_id;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let coord_bg = Arc::clone(&coord);

        // Background thread continuously contends for CoordState via `on_neural_refined`,
        // mirroring the async Stage-2 worker callback racing with foreground commits.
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
            for round in 0..8u16 {
                // 1. handle_key_event(Space)
                let _ = coord_fg.handle_key_event(&key_down(VK_J));
                let _ = coord_fg.handle_key_event(&key_down(VK_X));
                let space_act = coord_fg.handle_key_event(&key_down(keymap::VK_SPACE));
                assert!(
                    matches!(space_act, BridgeKeyAction::InsertText { ref text, .. } if text == "你"),
                    "round {round}: handle_key_event(Space) dropped or mismatched commit: {space_act:?}"
                );

                // 2. handle_commit_request(Space)
                let _ = coord_fg.handle_key_event(&key_down(VK_J));
                let _ = coord_fg.handle_key_event(&key_down(VK_X));
                let req = CommitRequestData {
                    barrier_seq: 100 + round,
                    trigger_key: keymap::VK_SPACE as u16,
                    modifiers: 0,
                    input_buffer: String::new(),
                };
                let res = coord_fg
                    .handle_commit_request(&req)
                    .expect("expected CommitResultData");
                assert_eq!(res.text, "你", "round {round}: handle_commit_request mismatched");

                // 3. handle_candidate_scroll + handle_candidate_select(0)
                let _ = coord_fg.handle_key_event(&key_down(VK_J));
                let _ = coord_fg.handle_key_event(&key_down(VK_X));
                coord_fg.handle_candidate_scroll(-120);
                coord_fg.handle_candidate_scroll(120);
                coord_fg.handle_candidate_select(0);
                assert_eq!(coord_fg.lock_state().recent_commit_chars, 1);
                let hist = coord_fg.host.snapshot(sid).unwrap().committed_history;
                assert!(
                    hist.ends_with('你'),
                    "round {round}: handle_candidate_select lost commit, hist={hist:?}"
                );

                // 4. Shift tap commit_pending_on_deactivate + toggle back
                let _ = coord_fg.handle_key_event(&key_down(VK_J));
                let _ = coord_fg.handle_key_event(&key_down(VK_X));
                let shift_up = KeyEventData {
                    key_code: keymap::VK_LSHIFT,
                    scan_code: 0,
                    modifiers: 0,
                    event_type: EVENT_KEY_UP,
                    toggles: 0,
                    event_seq: 200 + round,
                    prev_char: 0,
                    seq_char: 0,
                };
                let shift_act = coord_fg.handle_key_event(&shift_up);
                assert!(
                    matches!(
                        shift_act,
                        BridgeKeyAction::InsertText {
                            ref text,
                            mode_changed: true,
                            chinese_mode: false,
                            ..
                        } if text == "你"
                    ),
                    "round {round}: Shift tap commit mismatch: {shift_act:?}"
                );
                let restore = coord_fg.handle_key_event(&shift_up);
                assert!(matches!(restore, BridgeKeyAction::StatusUpdate(ref s) if s.chinese_mode));
            }
            let _ = done_tx.send(());
        });

        done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("deadlock detected while committing concurrently with on_neural_refined");
        stop.store(true, Ordering::Relaxed);
        fg.join().expect("foreground test thread panicked");
        bg.join().expect("background refinement thread panicked");
    }

    #[test]
    fn phase3_concurrent_focus_loss_and_stale_revision_never_swallow_commit() {
        let (coord, rx, _dir) = make_test_coordinator();
        let _ = coord.handle_key_event(&key_down(VK_J));
        let _ = coord.handle_key_event(&key_down(VK_X));
        let sid = coord.lock_state().active_session_id;

        // Simulate Phase 2 completing Space commit while unlocked.
        let commit_snap = coord
            .host
            .process_key_fast(sid, TigerKeyAction::Space, false)
            .expect("expected Space snapshot");
        assert_eq!(commit_snap.committed.as_deref(), Some("你"));

        // Interleave concurrent focus loss and mode flip before Phase 3 relocks CoordState.
        coord.handle_focus_lost(0, FocusLostReason::Thread);
        coord.lock_state().chinese_mode = false;
        while rx.try_recv().is_ok() {}

        let action = coord.apply_snapshot_to_bridge_action(sid, true, commit_snap);
        assert!(
            matches!(
                action,
                BridgeKeyAction::InsertText {
                    ref text,
                    chinese_mode: false,
                    ..
                } if text == "你"
            ),
            "concurrent focus loss must never swallow commit and must reflect latest chinese_mode: {action:?}"
        );
        {
            let st = coord.lock_state();
            assert_eq!(
                st.recent_commit_chars, 1,
                "recent_commit_chars must still record committed text for same session"
            );
            assert!(
                st.last_snapshot.is_none(),
                "inactive focus must not overwrite cleared last_snapshot"
            );
        }
        while let Ok(cmd) = rx.try_recv() {
            assert!(
                !matches!(cmd, UiCommand::UpdateCandidates { .. }),
                "inactive focus must not re-emit candidates UI"
            );
        }

        // Stale revision guard: a snapshot older than `last_revision` must not regress UI state.
        coord.lock_state().chinese_mode = true;
        let _ = coord.handle_key_event(&key_down(VK_J));
        let stale_snap = coord
            .lock_state()
            .last_snapshot
            .clone()
            .expect("expected active snapshot");
        let newer_rev = stale_snap.revision + 50;
        coord.lock_state().last_revision = newer_rev;
        let _ = coord.apply_snapshot_to_bridge_action(sid, true, stale_snap);
        assert_eq!(coord.lock_state().last_revision, newer_rev);
    }

    #[test]
    fn p0_2_candidate_select_blocked_never_commits_and_refresh_unlocks_cleanly() {
        let (coord, _rx, _dir) = make_test_coordinator();
        let _ = coord.handle_key_event(&key_down(VK_J));
        let _ = coord.handle_key_event(&key_down(VK_X));
        let sid = coord.lock_state().active_session_id;
        assert!(TigerCoordinator::has_preedit(&coord.lock_state().last_snapshot));

        // Verify refresh_active_candidates runs unlocked without dropping preedit.
        coord.refresh_active_candidates();
        assert!(TigerCoordinator::has_preedit(&coord.lock_state().last_snapshot));

        // If input becomes blocked (e.g. password field) before click dispatch, candidate select
        // must return early without mutating or pushing a commit.
        coord.lock_state().input_blocked = true;
        coord.handle_candidate_select(0);
        assert!(
            coord.host.snapshot(sid).unwrap().committed_history.is_empty(),
            "blocked input must not commit candidate on click"
        );
    }

    #[test]
    fn input_scheme_menu_switches_between_tiger_and_mohu_zrm() {
        let (coord, rx, _dir) = make_test_coordinator();
        assert!(
            coord.host.engine().has_scheme(InputScheme::MohuZrm),
            "repo data/ should include mohu_zrm.dict.yaml"
        );

        // Self-drawn main menu exposes "输入方案" submenu with both schemes.
        let main_menu = {
            let st = coord.lock_state();
            coord.build_self_drawn_main_menu(&st)
        };
        let scheme_sub = main_menu
            .iter()
            .find(|item| item.label == "输入方案")
            .expect("expected 输入方案 submenu");
        assert_eq!(scheme_sub.children.len(), 2);
        assert!(scheme_sub.children[0].checked);
        assert!(!scheme_sub.children[1].checked);

        // Encoded menu for macOS/native hosts also carries the scheme submenu.
        let encoded = coord.query_menu_encoded(false);
        assert!(!encoded.is_empty());

        // Switch to MohuZrm via menu action ID (macOS menu bar / IMK menu path).
        coord.handle_menu_action_id(MENU_ID_SCHEME_MOHU_ZRM);
        assert_eq!(coord.active_scheme(), InputScheme::MohuZrm);
        {
            let st = coord.lock_state();
            let status = coord.build_status(&st);
            assert_eq!(status.icon_label, "魔");
            assert_eq!(
                build_langbar_tooltip(&status, InputScheme::MohuZrm, false, false),
                "魔虎·自然码输入法 (中文)"
            );
        }

        // Type `ni` (`N`, `I`) under MohuZrm -> decodes to `你`.
        let vk_n = keymap::VK_A + (b'N' - b'A') as u32;
        while rx.try_recv().is_ok() {}
        let _ = coord.handle_key_event(&key_down(vk_n));
        let _ = coord.handle_key_event(&key_down(VK_I));
        let commit = coord.handle_key_event(&key_down(keymap::VK_SPACE));
        assert!(
            matches!(commit, BridgeKeyAction::InsertText { ref text, .. } if text == "你"),
            "expected MohuZrm 'ni' to commit '你', got {commit:?}"
        );

        // Switch back to Tiger via self-drawn MenuAction (Windows/Linux popup menu path).
        coord.handle_ui_event(UiEvent::MenuAction(MenuKind::Command(
            MenuCmd::SchemaSelect(CUSTOM_SCHEMA_SCHEME_TIGER),
        )));
        assert_eq!(coord.active_scheme(), InputScheme::Tiger);
        assert_eq!(coord.build_status(&coord.lock_state()).icon_label, "虎");

        // Switch via string menu command `toggle_scheme` / `scheme_tiger`.
        let st_mohu = coord.handle_menu_command("toggle_scheme").unwrap();
        assert_eq!(st_mohu.icon_label, "魔");
        let st_tiger = coord.handle_menu_command("scheme_tiger").unwrap();
        assert_eq!(st_tiger.icon_label, "虎");
    }

    #[test]
    fn mid_preedit_scheme_switch_pushes_inline_preedit_and_reload_broadcasts_scheme() {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let base_dir = std::env::temp_dir().join(format!(
            "tiger_wind_reload_test_{}_{}",
            std::process::id(),
            seq
        ));
        let data_dir = base_dir.join("data");
        let user_dir = base_dir.join("user");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&user_dir).unwrap();
        let _guard = TempDirGuard(base_dir);

        // Tiger segments `abcd` as 2-char `ab cd`; MohuZrm segments `abcd` as single 4-code `abcd`.
        std::fs::write(
            data_dir.join("tigress.dict.yaml"),
            "...\n甲\t100000\tab\n乙\t100000\tcd\n",
        )
        .unwrap();
        std::fs::write(
            data_dir.join("mohu_zrm.dict.yaml"),
            "...\n丙\t100000\tabcd\n",
        )
        .unwrap();
        std::fs::write(data_dir.join("en_lexicon.tsv"), "rust\trust\t-5.0\t1\n").unwrap();
        std::fs::write(
            data_dir.join("zh_lm.tsv"),
            "U\t甲\t-4.0\nU\t乙\t-4.0\nU\t丙\t-4.0\nB\t甲乙\t-2.0\n",
        )
        .unwrap();

        let host = Arc::new(AsyncEngineHost::from_dirs(data_dir.clone(), Some(user_dir.clone())).unwrap());
        let push = Arc::new(PushServer::new(PushConfig {
            suffix: format!("_reload_{seq}"),
            write_timeout_ms: 1000,
        }));
        let client_token: u64 = 1;
        let push_rx = push.attach_capture_client(client_token);
        let (tx, rx) = mpsc::channel();
        let coord = TigerCoordinator::new(
            host,
            push,
            UiSender::new(tx, None),
            user_dir,
            Vec::new(),
            None,
            false,
            None,
        );
        let _ = coord.handle_focus_gained(&FocusData {
            x: 100,
            y: 100,
            height: 20,
            composition_start_x: 0,
            composition_start_y: 0,
            client_token,
            input_scope_mask: 0,
            disabled: false,
            reason: 0,
            caret_source: 0,
            bundle_id: String::new(),
            window_class: String::new(),
            window_title: String::new(),
        });

        // Type `abcd` under Tiger inline preedit -> `"ab cd"`.
        let vk_c = keymap::VK_A + (b'C' - b'A') as u32;
        let vk_d = keymap::VK_A + (b'D' - b'A') as u32;
        for vk in [keymap::VK_A, VK_B, vk_c, vk_d] {
            let _ = coord.handle_key_event(&key_down(vk));
        }
        assert_eq!(
            TigerCoordinator::format_preedit(coord.lock_state().last_snapshot.as_ref().unwrap()),
            "ab cd"
        );
        while push_rx.try_recv().is_ok() {}
        while rx.try_recv().is_ok() {}

        // Mid-preedit scheme switch to MohuZrm must push updated inline composition `"abcd"`.
        coord.handle_menu_action_id(MENU_ID_SCHEME_MOHU_ZRM);
        let expected_comp = encode_update_composition("abcd", 4);
        let mut pushed_frames = Vec::new();
        while let Ok(frame) = push_rx.try_recv() {
            pushed_frames.push(frame);
        }
        assert!(
            pushed_frames.contains(&expected_comp),
            "expected mid-preedit scheme switch to push inline composition update 'abcd'"
        );
        assert_eq!(coord.build_status(&coord.lock_state()).icon_label, "魔");

        // Remove mohu_zrm.dict.yaml and trigger MENU_ID_RELOAD_ENGINE -> must clamp to Tiger
        // and broadcast updated state/tooltip frames to active host!
        std::fs::remove_file(data_dir.join("mohu_zrm.dict.yaml")).unwrap();
        while push_rx.try_recv().is_ok() {}
        coord.handle_menu_action_id(MENU_ID_RELOAD_ENGINE);
        assert_eq!(coord.active_scheme(), InputScheme::Tiger);
        let expected_tip = encode_sync_config(
            CONFIG_KEY_LANGBAR_TOOLTIP,
            &encode_utf16_le("虎码整句输入法 (中文)"),
        );
        let mut reload_frames = Vec::new();
        while let Ok(frame) = push_rx.try_recv() {
            reload_frames.push(frame);
        }
        assert!(
            reload_frames.contains(&expected_tip),
            "expected MENU_ID_RELOAD_ENGINE to broadcast updated scheme tooltip/status"
        );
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

    fn build_synthetic_tgrnn01_for_test(
        extra_chars: &[char],
        lm_bias_overrides: &[(usize, f32)],
    ) -> Vec<u8> {
        const HEADER_SIZE: usize = 256;
        const SPECIAL_TOKENS: [&str; 6] = ["<pad>", "<unk>", "<bos>", "<eos>", "<en>", "<num>"];
        let d_model: usize = 16;
        let n_layers: usize = 1;
        let n_heads: usize = 4;
        let n_kv_heads: usize = 2;
        let head_dim: usize = d_model / n_heads;
        let kv_dim: usize = n_kv_heads * head_dim;
        let d_ff: usize = 24;
        let max_seq_len: usize = 32;
        let top_k_rerank: usize = 8;

        let mut buf = vec![0u8; HEADER_SIZE];
        let vocab_size = SPECIAL_TOKENS.len() + extra_chars.len();
        let vocab_offset = buf.len() as u64;
        for tok in SPECIAL_TOKENS {
            buf.extend_from_slice(&(tok.len() as u16).to_le_bytes());
            buf.extend_from_slice(tok.as_bytes());
        }
        for &ch in extra_chars {
            let mut tmp = [0u8; 4];
            let b = ch.encode_utf8(&mut tmp).as_bytes();
            buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
            buf.extend_from_slice(b);
        }
        let vocab_bytes = (buf.len() as u64) - vocab_offset;

        let align4 = |out: &mut Vec<u8>| {
            while !out.len().is_multiple_of(4) {
                out.push(0);
            }
        };
        let push_f32s = |out: &mut Vec<u8>, vals: &[f32]| {
            align4(out);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        };
        let push_zero_i8 = |out: &mut Vec<u8>, rows: usize, cols: usize| {
            push_f32s(out, &vec![0.0f32; rows]);
            out.resize(out.len() + rows * cols, 0);
        };

        align4(&mut buf);
        let weights_offset = buf.len() as u64;
        push_zero_i8(&mut buf, vocab_size, d_model);
        for _ in 0..n_layers {
            push_f32s(&mut buf, &vec![1.0f32; d_model]);
            push_zero_i8(&mut buf, d_model, d_model);
            push_zero_i8(&mut buf, kv_dim, d_model);
            push_zero_i8(&mut buf, kv_dim, d_model);
            push_zero_i8(&mut buf, d_model, d_model);
            push_f32s(&mut buf, &vec![1.0f32; d_model]);
            push_zero_i8(&mut buf, d_ff, d_model);
            push_zero_i8(&mut buf, d_ff, d_model);
            push_zero_i8(&mut buf, d_model, d_ff);
        }
        push_f32s(&mut buf, &vec![1.0f32; d_model]);
        push_zero_i8(&mut buf, vocab_size, d_model);
        let mut lm_bias = vec![-2.0f32; vocab_size];
        for &(id, val) in lm_bias_overrides {
            if id < vocab_size {
                lm_bias[id] = val;
            }
        }
        push_f32s(&mut buf, &lm_bias);
        push_f32s(&mut buf, &vec![0.0f32; d_model]);
        push_f32s(&mut buf, &[0.25f32]);
        let weights_bytes = (buf.len() as u64) - weights_offset;

        let total = buf.len() as u64;
        buf[0..8].copy_from_slice(b"TGRNN01\0");
        for (off, v) in [
            (8usize, 1u32),
            (12, HEADER_SIZE as u32),
            (24, vocab_size as u32),
            (28, d_model as u32),
            (32, n_layers as u32),
            (36, n_heads as u32),
            (40, n_kv_heads as u32),
            (44, d_ff as u32),
            (48, max_seq_len as u32),
            (60, top_k_rerank as u32),
        ] {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (off, v) in [
            (16usize, total),
            (88, vocab_offset),
            (96, vocab_bytes),
            (104, weights_offset),
            (112, weights_bytes),
        ] {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
        for (off, v) in [
            (52usize, 10_000.0f32),
            (56, 1e-5f32),
            (64, 1.0f32),  // alpha_3g
            (68, 0.0f32),  // eos_w_3g
            (72, 20.0f32), // gate_tau_3g
            (76, 1.0f32),  // alpha_5g
            (80, 0.0f32),  // eos_w_5g
            (84, 20.0f32), // gate_tau_5g
        ] {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        buf
    }

    fn make_synthetic_coordinator(
        engine: Arc<Engine>,
    ) -> (
        Arc<TigerCoordinator>,
        mpsc::Receiver<UiCommand>,
        mpsc::Receiver<Vec<u8>>,
        TempDirGuard,
    ) {
        let host = Arc::new(AsyncEngineHost::new(engine));
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let push = Arc::new(PushServer::new(PushConfig {
            suffix: format!("_synth_{seq}"),
            write_timeout_ms: 1000,
        }));
        let client_token: u64 = 1;
        let push_rx = push.attach_capture_client(client_token);
        let (tx, rx) = mpsc::channel();
        let test_dir = std::env::temp_dir().join(format!(
            "tiger_wind_synth_{}_{}",
            std::process::id(),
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
        let _ = coord.handle_focus_gained(&FocusData {
            x: 100,
            y: 100,
            height: 20,
            composition_start_x: 0,
            composition_start_y: 0,
            client_token,
            input_scope_mask: 0,
            disabled: false,
            reason: 0,
            caret_source: 0,
            bundle_id: String::new(),
            window_class: String::new(),
            window_title: String::new(),
        });
        while rx.try_recv().is_ok() {}
        while push_rx.try_recv().is_ok() {}
        (coord, rx, push_rx, guard)
    }

    #[test]
    fn empty_preedit_navigation_and_selection_keys_pass_through() {
        let (coord, rx, _dir) = make_test_coordinator();
        let idle_vks = [
            (keymap::VK_TAB, 0),
            (
                keymap::VK_TAB,
                wind_ipc::protocol::MOD_SHIFT | wind_ipc::protocol::MOD_LSHIFT,
            ),
            (keymap::VK_LEFT, 0),
            (keymap::VK_RIGHT, 0),
            (keymap::VK_UP, 0),
            (keymap::VK_DOWN, 0),
            (keymap::VK_SPACE, 0),
            (keymap::VK_RETURN, 0),
            (keymap::VK_ESCAPE, 0),
            (keymap::VK_MINUS, 0),
            (keymap::VK_EQUAL, 0),
            (keymap::VK_1, 0),
            (keymap::VK_0 + 5, 0),
            (keymap::VK_9, 0),
        ];
        for (vk, mods) in idle_vks {
            let act = coord.handle_key_event(&key_down_with_mods(vk, mods));
            assert!(
                matches!(act, BridgeKeyAction::PassThrough),
                "idle key vk=0x{vk:X} mods=0x{mods:X} must PassThrough, got {act:?}"
            );
        }
        while let Ok(cmd) = rx.try_recv() {
            assert!(
                !matches!(cmd, UiCommand::UpdateCandidates { .. }),
                "idle passthrough keys must never emit UpdateCandidates: {cmd:?}"
            );
        }
    }

    #[test]
    fn smart_amend_e2e_navigation_aux_capsule_pin_and_space_commit_invariants() {
        // Synthetic Tiger dict with homocodes on `fa` (including a 4-byte CJK Ext B scalar `𠀀`
        // for UTF-8 scalar diff_ranges verification) and enough candidates on `fa` to span 2 pages.
        let yaml = concat!(
            "---\ncolumns:\n  - text\n  - weight\n  - code\n...\n",
            "开\t500000\tka\n开\t500000\tkafq\n",
            "发\t450000\tfa\n发\t450000\tfabg\n",
            "设\t400000\tfa\n设\t400000\tfas\n设\t400000\tfasw\n",
            "社\t350000\tfa\n社\t350000\tfas\n社\t350000\tfasq\n",
            "𠀀\t320000\tfa\n𠀀\t320000\tfam\n",
            "法\t300000\tfa\n法\t300000\tfab\n",
            "罚\t250000\tfa\n罚\t250000\tfac\n",
            "乏\t200000\tfa\n乏\t200000\tfad\n",
            "伐\t150000\tfa\n伐\t150000\tfae\n",
            "阀\t100000\tfa\n阀\t100000\tfaf\n",
        );
        let lm = concat!(
            "U\t开\t-4.0\nU\t发\t-4.1\nU\t设\t-4.3\nU\t社\t-4.5\n",
            "U\t𠀀\t-4.6\nU\t法\t-4.7\nU\t罚\t-4.8\nU\t乏\t-4.9\nU\t伐\t-5.0\nU\t阀\t-5.1\n",
            "B\t开发\t-1.1\nW\t开发\t2.2\n",
            "B\t开设\t-1.3\nW\t开设\t1.9\n",
            "B\t开社\t-1.8\nB\t开𠀀\t-1.9\n",
        );
        let engine = Arc::new(Engine::from_parts(yaml, "rust\trust\t-7.6\t1\n", lm).unwrap());
        let (coord, rx, push_rx, _dir) = make_synthetic_coordinator(engine);
        let mut cfg = coord.host.default_config();
        cfg.page_size = 4;
        cfg.enable_user_learning = false;
        coord.host.update_default_config(cfg).unwrap();

        let vk = |ch: u8| keymap::VK_A + (ch.to_ascii_uppercase() - b'A') as u32;
        let drain_latest_update = |rx: &mpsc::Receiver<UiCommand>| {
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
                    latest = Some((candidates, preedit_view, page, total_pages));
                }
            }
            latest
        };

        // 1. Type `kafa` -> verify Layer-0 diff_ranges (including 4-byte CJK Ext B scalar `𠀀`).
        for ch in [b'k', b'a', b'f', b'a'] {
            let act = coord.handle_key_event(&key_down(vk(ch)));
            assert!(matches!(act, BridgeKeyAction::UpdateComposition { .. }));
        }
        let (cands, _, _, _) = drain_latest_update(&rx).expect("expected UpdateCandidates");
        assert_eq!(cands[0].text, "开发");
        assert!(cands[0].diff_ranges.is_empty());
        let she = cands
            .iter()
            .find(|c| c.text == "开设")
            .expect("expected 开设 candidate");
        assert_eq!(
            she.diff_ranges,
            vec![DiffCharRange {
                char_start: 1,
                char_end: 2,
            }]
        );
        let ext_b = cands
            .iter()
            .find(|c| c.text == "开𠀀")
            .expect("expected 4-byte CJK Ext B candidate 开𠀀");
        assert_eq!(
            ext_b.diff_ranges,
            vec![DiffCharRange {
                char_start: 1,
                char_end: 2,
            }]
        );

        // 2. Press Tab -> enters AmendPhase::SlotEmpty with SoftSuspect focus + `+补码 __` capsule.
        let tab_act = coord.handle_key_event(&key_down(keymap::VK_TAB));
        assert!(matches!(tab_act, BridgeKeyAction::UpdateComposition { .. }));
        let (_, pv_slot, _, _) = drain_latest_update(&rx).expect("expected Amend SlotEmpty UI");
        let pv_slot = pv_slot.expect("Amend SlotEmpty must emit structured PreeditView");
        assert!(pv_slot.force_show_in_window);
        assert_eq!(pv_slot.capsule.as_deref(), Some("+补码 __"));
        assert!(
            pv_slot
                .segments
                .iter()
                .any(|s| s.focus_kind == PreeditSegFocus::SoftSuspect),
            "SlotEmpty must mark target segment SoftSuspect: {:?}",
            pv_slot.segments
        );

        // 3. Press `s` (aux1) -> CapsuleAux1 (`+补码 s_`) with `AmendPreview` focus.
        let aux1_act = coord.handle_key_event(&key_down(vk(b's')));
        assert!(matches!(aux1_act, BridgeKeyAction::UpdateComposition { .. }));
        let (aux1_cands, pv_aux1, _, _) = drain_latest_update(&rx).expect("expected CapsuleAux1 UI");
        let pv_aux1 = pv_aux1.expect("CapsuleAux1 must emit structured PreeditView");
        assert_eq!(pv_aux1.capsule.as_deref(), Some("+补码 s_"));
        assert!(
            pv_aux1
                .segments
                .iter()
                .any(|s| s.focus_kind == PreeditSegFocus::AmendPreview),
            "CapsuleAux1 must mark preview segment AmendPreview: {:?}",
            pv_aux1.segments
        );
        assert!(aux1_cands.len() >= 2, "expected 设 and 社 under aux1 's'");

        // 4. Move highlight Down (`selected == 1`) then press Space -> MUST commit full sentence
        //    (`KeyAction::Space`), NEVER degrade into single-char pin selection!
        let _ = coord.handle_key_event(&key_down(keymap::VK_DOWN));
        assert_eq!(coord.lock_state().selected, 1);
        let space_commit = coord.handle_key_event(&key_down(keymap::VK_SPACE));
        assert!(
            matches!(space_commit, BridgeKeyAction::InsertText { ref text, .. } if text == "开设"),
            "Amend Space with selected=1 must commit whole sentence 开设, got {space_commit:?}"
        );

        // 5. Left -> LockedFocus (`锁格`, `LockedSolid`), `=` / `-` / `Shift+Tab` paging in Amend,
        //    and digit `2` pins without committing (`Pinned` + `force_show_in_window`).
        while rx.try_recv().is_ok() {}
        for ch in [b'k', b'a', b'f', b'a'] {
            let _ = coord.handle_key_event(&key_down(vk(ch)));
        }
        while rx.try_recv().is_ok() {}
        let left_act = coord.handle_key_event(&key_down(keymap::VK_LEFT));
        assert!(matches!(left_act, BridgeKeyAction::UpdateComposition { .. }));
        let (locked_cands, pv_locked, page1, total_pages) =
            drain_latest_update(&rx).expect("expected LockedFocus UI");
        let pv_locked = pv_locked.expect("LockedFocus must emit PreeditView");
        assert!(pv_locked.force_show_in_window);
        assert_eq!(pv_locked.capsule.as_deref(), Some("锁格"));
        assert!(
            pv_locked
                .segments
                .iter()
                .any(|s| s.focus_kind == PreeditSegFocus::LockedSolid),
            "LockedFocus must mark focused segment LockedSolid: {:?}",
            pv_locked.segments
        );
        assert_eq!(page1, 1);
        assert!(total_pages >= 2, "expected >= 2 pages on `fa` homocodes");
        let expected_pin_char = locked_cands[1].text.clone();

        // `=` advances page in Amend; `Shift+Tab` and `-` reverse page without exiting Amend.
        let _ = coord.handle_key_event(&key_down(keymap::VK_EQUAL));
        let (_, _, page_next, _) = drain_latest_update(&rx).expect("expected page 2");
        assert_eq!(page_next, 2);
        let _ = coord.handle_key_event(&key_down_with_mods(
            keymap::VK_TAB,
            wind_ipc::protocol::MOD_SHIFT | wind_ipc::protocol::MOD_LSHIFT,
        ));
        let (_, _, page_back, _) = drain_latest_update(&rx).expect("expected Shift+Tab page 1");
        assert_eq!(page_back, 1);
        let _ = coord.handle_key_event(&key_down(keymap::VK_EQUAL));
        let _ = drain_latest_update(&rx);
        let _ = coord.handle_key_event(&key_down(keymap::VK_MINUS));
        let (_, _, page_minus, _) = drain_latest_update(&rx).expect("expected `-` page 1");
        assert_eq!(page_minus, 1);

        // Digit `2` in LockedFocus pins `#2` without committing, returning to Normal with Pinned badge.
        let pin_act = coord.handle_key_event(&key_down(keymap::VK_0 + 2));
        assert!(
            matches!(pin_act, BridgeKeyAction::UpdateComposition { .. }),
            "digit in Amend mode must pin without committing, got {pin_act:?}"
        );
        let (post_pin_cands, pv_pinned, _, _) =
            drain_latest_update(&rx).expect("expected post-pin UI");
        assert_eq!(post_pin_cands[0].text, format!("开{expected_pin_char}"));
        let pv_pinned = pv_pinned.expect("pinned state must keep PreeditView visible");
        assert!(pv_pinned.force_show_in_window);
        assert!(
            pv_pinned
                .segments
                .iter()
                .any(|s| s.focus_kind == PreeditSegFocus::Pinned),
            "pinned segment must carry PreeditSegFocus::Pinned: {:?}",
            pv_pinned.segments
        );

        // 6. Mouse click in Amend mode pins without committing, updates UI to Pinned, and does not push commit.
        let _ = coord.handle_key_event(&key_down(keymap::VK_LEFT));
        let (locked_cands2, _, _, _) =
            drain_latest_update(&rx).expect("expected LockedFocus UI before mouse click");
        let expected_click_char = locked_cands2[2].text.clone();
        while push_rx.try_recv().is_ok() {}
        coord.handle_candidate_select(2);
        assert!(
            TigerCoordinator::has_preedit(&coord.lock_state().last_snapshot),
            "mouse click in Amend mode must pin, not commit"
        );
        let (post_click_cands, pv_post_click, _, _) =
            drain_latest_update(&rx).expect("expected UI refresh after Amend mouse pin");
        let expected_final = format!("开{expected_click_char}");
        assert_eq!(post_click_cands[0].text, expected_final);
        assert!(
            pv_post_click
                .expect("expected PreeditView after Amend mouse pin")
                .segments
                .iter()
                .any(|s| s.focus_kind == PreeditSegFocus::Pinned)
        );
        let pushed: Vec<Vec<u8>> = push_rx.try_iter().collect();
        assert!(
            !pushed.iter().any(|f| f.len() >= 4
                && u16::from_le_bytes([f[2], f[3]]) == wind_ipc::protocol::CMD_COMMIT_TEXT),
            "Amend mouse pin must NOT push CMD_COMMIT_TEXT"
        );
        let final_commit = coord.handle_key_event(&key_down(keymap::VK_SPACE));
        assert!(
            matches!(final_commit, BridgeKeyAction::InsertText { ref text, .. } if *text == expected_final),
            "Space after mouse pin must commit pinned sentence {expected_final}, got {final_commit:?}"
        );
    }

    #[test]
    fn two_phase_refined_ack_prevents_unrendered_hold_race_and_tracks_selection() {
        use tiger_core::neural::TinyTransformerLm;

        let yaml = "...\n人\t2289348\tjr\n仅\t92355\tjr\n写\t109315\twf\n个\t1485568\tjg\n";
        let lm = "U\t人\t-4.7\nU\t仅\t-6.0\nU\t写\t-7.3\nU\t个\t-5.1\nB\t写人\t-2.0\nB\t写仅\t-2.4\n";
        let mut engine = Engine::from_parts(yaml, "rust\trust\t-7.6\t1\n", lm).unwrap();
        // Token ids: 6='写', 7='人', 8='仅' -> strong bias on '仅' flips Stage-2 #1 from `写人` to `写仅`.
        let nn_bytes = build_synthetic_tgrnn01_for_test(&['写', '人', '仅'], &[(8, 8.0)]);
        engine.set_neural(TinyTransformerLm::from_bytes(nn_bytes).unwrap());
        let (coord, rx, _push_rx, _dir) = make_synthetic_coordinator(Arc::new(engine));

        let vk = |ch: u8| keymap::VK_A + (ch.to_ascii_uppercase() - b'A') as u32;
        let wait_refined_cmd = |rx: &mpsc::Receiver<UiCommand>, min_rev: u64| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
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
        };

        // Case 1: Type `wfjr` -> Stage-2 refines `写人 -> 写仅`, queues `refined_ack` token,
        // ignores stale ack revision, and clears + acks on matching `UiEvent::RefinedRendered`.
        for ch in [b'w', b'f', b'j', b'r'] {
            let _ = coord.handle_key_event(&key_down(vk(ch)));
        }
        let rev1 = coord.lock_state().last_revision;
        let (cands, _sel, token) = wait_refined_cmd(&rx, rev1);
        assert_eq!(cands[0].text, "写仅", "Stage-2 must promote 写仅 to #1");
        assert_eq!(coord.lock_state().pending_refined_ack, Some(token));

        // Stale revision ack must be rejected and leave `pending_refined_ack` intact.
        coord.handle_ui_event(UiEvent::RefinedRendered(RefinedAckToken {
            session_id: token.session_id,
            revision: token.revision.saturating_add(99),
        }));
        assert_eq!(coord.lock_state().pending_refined_ack, Some(token));

        // Matching render ack clears `pending_refined_ack` and acknowledges the host.
        coord.handle_ui_event(UiEvent::RefinedRendered(token));
        assert_eq!(coord.lock_state().pending_refined_ack, None);
        // Duplicate ack after completion is a clean no-op.
        coord.handle_ui_event(UiEvent::RefinedRendered(token));
        assert_eq!(coord.lock_state().pending_refined_ack, None);

        // Clear via Escape before Case 2.
        let _ = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));
        while rx.try_recv().is_ok() {}

        // Case 2: Continuation key arrives BEFORE `UiEvent::RefinedRendered` -> clears
        // `pending_refined_ack`, accepts the continuation key cleanly, and late ack is ignored.
        for ch in [b'w', b'f', b'j', b'r'] {
            let _ = coord.handle_key_event(&key_down(vk(ch)));
        }
        let rev2 = coord.lock_state().last_revision;
        let (_, _, token2) = wait_refined_cmd(&rx, rev2);
        assert_eq!(coord.lock_state().pending_refined_ack, Some(token2));

        let cont = coord.handle_key_event(&key_down(vk(b'j')));
        assert!(
            matches!(cont, BridgeKeyAction::UpdateComposition { .. }),
            "continuation key before RefinedRendered must be accepted cleanly: {cont:?}"
        );
        assert_eq!(coord.lock_state().pending_refined_ack, None);
        coord.handle_ui_event(UiEvent::RefinedRendered(token2));
        assert_eq!(coord.lock_state().pending_refined_ack, None);

        // Case 3: Deterministic selection tracking + hover clamp when `on_neural_refined` reorders
        // Stage-1 `["写人", "写仅"]` -> Stage-2 `["写仅", "写人"]`.
        let _ = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));
        while rx.try_recv().is_ok() {}
        // Suppress automatic worker callback briefly so we can set Stage-1 highlight (`selected=1`
        // on `"写仅"`) and out-of-range `hover=99` deterministically before invoking `on_neural_refined`.
        let ready_rev = Arc::new(AtomicU64::new(0));
        let ready_rev_cb = Arc::clone(&ready_rev);
        coord
            .host
            .set_refined_callback(Some(Arc::new(move |_sid, rev| {
                ready_rev_cb.store(rev, Ordering::Release);
            })));
        for ch in [b'w', b'f', b'j', b'r'] {
            let _ = coord.handle_key_event(&key_down(vk(ch)));
        }
        let (sid, rev3_target) = {
            let st = coord.lock_state();
            (st.active_session_id, st.last_revision)
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        let rev = loop {
            let r = ready_rev.load(Ordering::Acquire);
            if r >= rev3_target {
                break r;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for Stage-2 worker readiness >= {rev3_target}"
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        // Stage-1 still holds `["写人", "写仅"]`; highlight `#2` (`"写仅"`) and out-of-range hover.
        assert_eq!(
            coord.lock_state().last_snapshot.as_ref().unwrap().candidates[0].text,
            "写人"
        );
        let _ = coord.handle_key_event(&key_down(keymap::VK_DOWN));
        assert_eq!(coord.lock_state().selected, 1);
        coord.lock_state().hover = 99;
        while rx.try_recv().is_ok() {}

        coord.on_neural_refined(sid, rev);
        let (reordered, tracked_sel, tok3) = wait_refined_cmd(&rx, rev);
        assert_eq!(reordered[0].text, "写仅");
        assert_eq!(
            tracked_sel, 0,
            "selection must track highlighted candidate text '写仅' across neural reorder"
        );
        assert_eq!(
            coord.lock_state().hover,
            -1,
            "out-of-range hover must clamp to -1 on neural refine"
        );
        // Simulate a late-arriving Stage-1 fast snapshot (`neural_pending = true`) at the exact
        // same revision AFTER Stage-2 already won the CoordState lock: must NOT clobber Stage-2
        // candidates or clear `pending_refined_ack`.
        let mut late_stage1 = coord.lock_state().last_snapshot.clone().unwrap();
        late_stage1.neural_pending = true;
        late_stage1.candidates[0].text = "写人".into();
        let _ = coord.apply_snapshot_to_bridge_action(sid, true, late_stage1);
        assert_eq!(
            coord.lock_state().last_snapshot.as_ref().unwrap().candidates[0].text,
            "写仅",
            "late Stage-1 snapshot at same revision must never clobber Stage-2 top-1"
        );
        assert_eq!(
            coord.lock_state().pending_refined_ack,
            Some(tok3),
            "late Stage-1 snapshot at same revision must never clobber pending_refined_ack"
        );
        coord.handle_ui_event(UiEvent::RefinedRendered(tok3));
        assert_eq!(coord.lock_state().pending_refined_ack, None);
    }

    #[test]
    fn p1_pre_ack_selected_commits_stage1_highlighted_candidate_and_boundary_up_keeps_hold() {
        use tiger_core::neural::TinyTransformerLm;

        // 3 candidates on `jr`: Stage-1 ranks `["写人", "写仅", "写件"]` (indices 0, 1, 2);
        // Stage-2 strongly biases `件` (tok 9) and `人` (tok 7), reordering to `["写件", "写人", "写仅"]`
        // so `"写仅"` moves from Stage-1 index 1 to Stage-2 index 2!
        let yaml = "...\n人\t2289348\tjr\n仅\t500000\tjr\n件\t100000\tjr\n写\t109315\twf\n";
        let lm = concat!(
            "U\t人\t-4.5\nU\t仅\t-5.0\nU\t件\t-5.6\nU\t写\t-7.0\n",
            "B\t写人\t-1.5\nB\t写仅\t-2.0\nB\t写件\t-2.6\n",
        );
        let mut engine = Engine::from_parts(yaml, "rust\trust\t-7.6\t1\n", lm).unwrap();
        // Token ids: 6='写', 7='人', 8='仅', 9='件'. Promote '件' to #1, '人' to #2, '仅' to #3.
        let nn_bytes = build_synthetic_tgrnn01_for_test(&['写', '人', '仅', '件'], &[(9, 9.0), (7, 4.0), (8, 0.0)]);
        engine.set_neural(TinyTransformerLm::from_bytes(nn_bytes).unwrap());
        let (coord, rx, _push_rx, _dir) = make_synthetic_coordinator(Arc::new(engine));
        let mut cfg = coord.host.default_config();
        cfg.enable_user_learning = false;
        coord.host.update_default_config(cfg).unwrap();

        let vk = |ch: u8| keymap::VK_A + (ch.to_ascii_uppercase() - b'A') as u32;

        // Suppress auto-callback so we deterministically highlight Stage-1 index 1 (`"写仅"`)
        // before `on_neural_refined` runs.
        let ready_rev = Arc::new(AtomicU64::new(0));
        let ready_rev_cb = Arc::clone(&ready_rev);
        coord
            .host
            .set_refined_callback(Some(Arc::new(move |_sid, rev| {
                ready_rev_cb.store(rev, Ordering::Release);
            })));
        for ch in [b'w', b'f', b'j', b'r'] {
            let _ = coord.handle_key_event(&key_down(vk(ch)));
        }
        let (sid, target_rev) = {
            let st = coord.lock_state();
            (st.active_session_id, st.last_revision)
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        let rev = loop {
            let r = ready_rev.load(Ordering::Acquire);
            if r >= target_rev {
                break r;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(2));
        };

        // Highlight Stage-1 #2 (`"写仅"` at index 1).
        let stage1_cands: Vec<String> = coord
            .lock_state()
            .last_snapshot
            .as_ref()
            .unwrap()
            .candidates
            .iter()
            .map(|c| c.text.clone())
            .collect();
        assert_eq!(&stage1_cands[..3], &["写人", "写仅", "写件"]);
        let _ = coord.handle_key_event(&key_down(keymap::VK_DOWN));
        assert_eq!(coord.lock_state().selected, 1);

        // Invoke unacked Stage-2 refinement: reorders to `["写件", "写人", "写仅"]`.
        // `st.selected` tracks `"写仅"` at index 2 for UI painting, while `effective_selected()`
        // stays at Stage-1 index 1 until `UiEvent::RefinedRendered` acks!
        coord.on_neural_refined(sid, rev);
        {
            let st = coord.lock_state();
            let s2: Vec<&str> = st
                .last_snapshot
                .as_ref()
                .unwrap()
                .candidates
                .iter()
                .map(|c| c.text.as_str())
                .collect();
            assert_eq!(&s2[..3], &["写件", "写人", "写仅"]);
            assert_eq!(st.selected, 2, "UI selection must track '写仅' in Stage-2");
            assert_eq!(
                st.effective_selected(),
                1,
                "pre-ack selection must stay at Stage-1 index 1"
            );
        }

        // Pressing Space BEFORE `UiEvent::RefinedRendered` must commit `"写仅"` (NOT `"写件"`!).
        let commit_pre_ack = coord.handle_key_event(&key_down(keymap::VK_SPACE));
        assert!(
            matches!(commit_pre_ack, BridgeKeyAction::InsertText { ref text, .. } if text == "写仅"),
            "pre-ack Space must commit highlighted Stage-1 candidate '写仅', got {commit_pre_ack:?}"
        );

        // Finding 2 regression: pressing Up at page 0, selected 0 while an unacked refinement is
        // pending MUST be consumed locally without clearing `pending_refined_ack` or dispatching
        // `PagePrev` to core.
        ready_rev.store(0, Ordering::Release);
        while rx.try_recv().is_ok() {}
        for ch in [b'w', b'f', b'j', b'r'] {
            let _ = coord.handle_key_event(&key_down(vk(ch)));
        }
        let target_rev2 = coord.lock_state().last_revision;
        let deadline2 = std::time::Instant::now() + std::time::Duration::from_secs(3);
        let rev2 = loop {
            let r = ready_rev.load(Ordering::Acquire);
            if r >= target_rev2 {
                break r;
            }
            assert!(std::time::Instant::now() < deadline2);
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        coord.on_neural_refined(sid, rev2);
        let pending_tok = coord
            .lock_state()
            .pending_refined_ack
            .expect("expected pending_refined_ack");
        assert_eq!(coord.lock_state().selected, 0);

        let up_act = coord.handle_key_event(&key_down(keymap::VK_UP));
        assert!(matches!(up_act, BridgeKeyAction::Consumed));
        assert_eq!(
            coord.lock_state().pending_refined_ack,
            Some(pending_tok),
            "boundary Up at page 0, selected 0 must consume locally and preserve pending_refined_ack"
        );

        // Round 2 P1 #1 regression: highlight Stage-1 index 2 ("写件"), then Stage-2 reorders
        // "写件" to index 0. Before `RefinedRendered`, pressing Up must navigate the visible
        // Stage-1 list (index 2 -> index 1 "写仅") rather than being swallowed at Stage-2 index 0,
        // and Space must commit "写仅" (NOT "写件").
        let _ = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));
        // Clear `committed_history` so Cache-LM from the earlier "写仅" commit does not alter
        // the deterministic Stage-1 `["写人", "写仅", "写件"]` ordering.
        let _ = coord.host.reset_session(sid, true);
        ready_rev.store(0, Ordering::Release);
        while rx.try_recv().is_ok() {}
        for ch in [b'w', b'f', b'j', b'r'] {
            let _ = coord.handle_key_event(&key_down(vk(ch)));
        }
        let target_rev3 = coord.lock_state().last_revision;
        let deadline3 = std::time::Instant::now() + std::time::Duration::from_secs(3);
        let rev3 = loop {
            let r = ready_rev.load(Ordering::Acquire);
            if r >= target_rev3 {
                break r;
            }
            assert!(std::time::Instant::now() < deadline3);
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        let stage1_cands3: Vec<String> = coord
            .lock_state()
            .last_snapshot
            .as_ref()
            .unwrap()
            .candidates
            .iter()
            .map(|c| c.text.clone())
            .collect();
        assert_eq!(&stage1_cands3[..3], &["写人", "写仅", "写件"]);
        // Navigate to Stage-1 index 2 ("写件").
        let _ = coord.handle_key_event(&key_down(keymap::VK_DOWN));
        let _ = coord.handle_key_event(&key_down(keymap::VK_DOWN));
        assert_eq!(coord.lock_state().selected, 2);

        coord.on_neural_refined(sid, rev3);
        {
            let st = coord.lock_state();
            let s2: Vec<&str> = st
                .last_snapshot
                .as_ref()
                .unwrap()
                .candidates
                .iter()
                .map(|c| c.text.as_str())
                .collect();
            assert_eq!(&s2[..3], &["写件", "写人", "写仅"]);
            assert_eq!(st.selected, 0, "Stage-2 moves '写件' to index 0");
            assert_eq!(st.effective_selected(), 2, "pre-ack Stage-1 stays at index 2");
        }
        let _ = coord.handle_key_event(&key_down(keymap::VK_UP));
        {
            let st = coord.lock_state();
            assert_eq!(
                st.effective_selected(),
                1,
                "pre-ack Up from Stage-1 index 2 must move to Stage-1 index 1 ('写仅')"
            );
            assert_eq!(
                st.selected, 2,
                "Stage-2 pending highlight must track '写仅' at Stage-2 index 2"
            );
        }
        // Pressing Space before `RefinedRendered` after Up from Stage-1 index 2 -> 1 must commit
        // "写仅" (NOT "写件").
        let commit_after_up = coord.handle_key_event(&key_down(keymap::VK_SPACE));
        assert!(
            matches!(commit_after_up, BridgeKeyAction::InsertText { ref text, .. } if text == "写仅"),
            "pre-ack Up + Space must commit Stage-1 '写仅', got {commit_after_up:?}"
        );

        // Barrier fallback (`handle_commit_request` with non-Space/non-ASCII trigger key) must
        // also use `effective_selected()` (`1` -> "写仅"), NOT `st.selected` (`2` -> "写件").
        let _ = coord.host.reset_session(sid, true);
        ready_rev.store(0, Ordering::Release);
        for ch in [b'w', b'f', b'j', b'r'] {
            let _ = coord.handle_key_event(&key_down(vk(ch)));
        }
        let target_rev4 = coord.lock_state().last_revision;
        let deadline4 = std::time::Instant::now() + std::time::Duration::from_secs(3);
        let rev4 = loop {
            let r = ready_rev.load(Ordering::Acquire);
            if r >= target_rev4 {
                break r;
            }
            assert!(std::time::Instant::now() < deadline4);
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        let _ = coord.handle_key_event(&key_down(keymap::VK_DOWN)); // Stage-1 index 1 ("写仅")
        coord.on_neural_refined(sid, rev4); // Stage-2 moves "写仅" to index 2
        assert_eq!(coord.lock_state().selected, 2);
        assert_eq!(coord.lock_state().effective_selected(), 1);
        let barrier_res = coord
            .handle_commit_request(&CommitRequestData {
                trigger_key: 0,
                modifiers: 0,
                barrier_seq: 99,
                input_buffer: String::new(),
            })
            .expect("commit request result");
        assert_eq!(
            barrier_res.text, "写仅",
            "pre-ack barrier fallback must commit Stage-1 highlighted '写仅', got {:?}",
            barrier_res.text
        );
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
            // Simulate Unix UDS push: server assigns sequential tokens (1, 2) with
            // `active_token == 0`, while macOS/Linux `handle_focus_gained` supplies a
            // nonzero IC focus token `(1001<<32)|1`.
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
        // Focus client with nonzero focus token.
        let _ = coord.handle_focus_gained(&FocusData {
            x: 100,
            y: 100,
            height: 20,
            composition_start_x: 0,
            composition_start_y: 0,
            client_token: client_focus,
            input_scope_mask: 0,
            disabled: false,
            reason: 0,
            caret_source: 0,
            bundle_id: String::new(),
            window_class: String::new(),
            window_title: String::new(),
        });
        while rx_stale.try_recv().is_ok() {}
        while rx_live.try_recv().is_ok() {}

        let frame = encode_update_composition("ab cd", 5);
        #[cfg(windows)]
        {
            // Windows TSF clients handshake their exact `client_token`: private composition
            // updates route exclusively via `push_to_token(active_client, frame)` (skipping
            // `active_client == 0` and unmatched tokens, never broadcasting to stale clients).
            coord.push_composition_to_client(0, &frame);
            assert!(
                rx_live.try_recv().is_err() && rx_stale.try_recv().is_err(),
                "Windows private composition update with zero token must be skipped"
            );
            coord.push_composition_to_client((9999u64 << 32) | 1, &frame);
            assert!(
                rx_live.try_recv().is_err() && rx_stale.try_recv().is_err(),
                "Windows private composition update with unknown token must not fallback/broadcast"
            );
            coord.push_composition_to_client(client_focus, &frame);
            assert_eq!(
                rx_live.try_recv().ok(),
                Some(frame),
                "Windows private composition update must reach exact matched TSF client_token"
            );
            assert!(
                rx_stale.try_recv().is_err(),
                "stale/unrelated client must NEVER receive private composition updates"
            );
        }
        #[cfg(not(windows))]
        {
            // Round 2 P1 #2: on Unix, nonzero focus tokens must deliver via single-recipient routing
            // to the active UDS connection (never silently dropped, never broadcast to stale clients).
            coord.push_composition_to_client(client_focus, &frame);
            assert_eq!(
                rx_live.try_recv().ok(),
                Some(frame),
                "Unix private composition update must reach active UDS client even with nonzero IC token"
            );
            assert!(
                rx_stale.try_recv().is_err(),
                "stale/unrelated client must NEVER receive private composition updates"
            );
        }

        // Finding 4: stale mouse pin rejected by `should_apply_snapshot` (even when `process_key`
        // returns an Amend pin snapshot with `committed == ""`, `has_new == true`, and
        // `old_preedit != raw_comp`) must NEVER push a composition frame resurrecting committed preedit.
        let _ = coord.handle_key_event(&key_down(keymap::VK_A));
        let _ = coord.handle_key_event(&key_down(VK_B));
        let _ = coord.handle_key_event(&key_down(keymap::VK_LEFT)); // enter LockedFocus so click pins
        while rx_live.try_recv().is_ok() {}
        // Simulate a concurrent Space commit that already cleared `last_snapshot` and bumped
        // `last_revision` before the paused mouse-pin handler relocks `CoordState`.
        {
            let mut st = coord.lock_state();
            st.last_revision += 50;
            st.last_snapshot = None;
        }
        coord.handle_candidate_select(0);
        assert!(
            rx_live.try_recv().is_err(),
            "stale mouse pin rejected by should_apply_snapshot must never resurrect preedit"
        );
        assert!(
            coord.lock_state().last_snapshot.is_none(),
            "stale mouse pin must not overwrite cleared last_snapshot"
        );
    }

    #[test]
    fn pin_hide_desktop_context_menu_tiger_traditional_and_amend_safety() {
        let yaml = "...\n人\t2289348\tjr\n仅\t500000\tjr\n件\t100000\tjr\n写\t109315\twf\n";
        let lm = concat!(
            "U\t人\t-4.5\nU\t仅\t-5.0\nU\t件\t-5.6\nU\t写\t-7.0\n",
            "B\t写人\t-1.5\nB\t写仅\t-2.0\nB\t写件\t-2.6\n",
        );
        let engine = Arc::new(Engine::from_parts(yaml, "rust\trust\t-7.6\t1\n", lm).unwrap());
        let (coord, rx, _push_rx, _dir) = make_synthetic_coordinator(engine);
        let vk = |ch: u8| keymap::VK_A + (ch.to_ascii_uppercase() - b'A') as u32;

        let drain_latest_cands = |rx: &mpsc::Receiver<UiCommand>| -> Option<Vec<String>> {
            let mut last = None;
            while let Ok(cmd) = rx.try_recv() {
                if let UiCommand::UpdateCandidates { candidates, .. } = cmd {
                    last = Some(candidates.into_iter().map(|c| c.text).collect());
                }
            }
            last
        };
        let drain_menu = |rx: &mpsc::Receiver<UiCommand>| -> Option<Vec<MenuItemSpec>> {
            let mut last = None;
            while let Ok(cmd) = rx.try_recv() {
                if let UiCommand::ShowCandidateMenu { items, .. } = cmd {
                    last = Some(items);
                }
            }
            last
        };

        for ch in [b'w', b'f', b'j', b'r'] {
            let _ = coord.handle_key_event(&key_down(vk(ch)));
        }
        let init_cands = drain_latest_cands(&rx).expect("initial candidates");
        assert_eq!(&init_cands[..3], &["写人", "写仅", "写件"]);

        // 1. Right-click #2 ("写仅") -> menu includes Copy, MoveTop, PinAt submenu, Delete, Reset.
        coord.handle_ui_event(UiEvent::RequestCandidateMenu {
            page_local: 1,
            x: 100,
            y: 120,
        });
        let menu = drain_menu(&rx).expect("candidate context menu");
        assert!(menu.iter().any(|m| m.kind == MenuKind::Copy));
        assert!(menu.iter().any(|m| m.kind == MenuKind::Op(CandidateOp::MoveTop) && !m.checked));
        let pin_sub = menu
            .iter()
            .find(|m| m.kind == MenuKind::Submenu && m.label == "固定到第 N 位")
            .expect("PinAt submenu");
        assert!(pin_sub.children.iter().any(|c| c.kind == MenuKind::Op(CandidateOp::PinAt(2))));
        assert!(menu.iter().any(|m| m.kind == MenuKind::Op(CandidateOp::Delete) && m.enabled));
        assert!(menu.iter().any(|m| m.kind == MenuKind::Op(CandidateOp::Reset)));

        // 2. Click MoveTop -> immediately refreshes active candidates with "写仅" at #1 and resets selection/hover.
        coord.lock_state().selected = 2;
        coord.lock_state().hover = 1;
        coord.handle_ui_event(UiEvent::MenuAction(MenuKind::Op(CandidateOp::MoveTop)));
        let after_top = drain_latest_cands(&rx).expect("refreshed candidates after MoveTop");
        assert_eq!(after_top[0], "写仅");
        assert_eq!(coord.lock_state().selected, 0);
        assert_eq!(coord.lock_state().hover, -1);
        let ovs = coord.host.list_candidate_overrides(Some(InputScheme::Tiger));
        assert!(ovs.iter().any(|o| {
            o.kind == CandidateOverrideKind::Pin
                && o.code == "wfjr"
                && o.surface == "写仅"
                && o.pin_slot == 1
        }));

        // 3. Reopen context menu on #1 ("写仅") -> MoveTop checked & Reset shows unpin; click Reset to unpin.
        coord.handle_ui_event(UiEvent::RequestCandidateMenu {
            page_local: 0,
            x: 100,
            y: 120,
        });
        let menu_pinned = drain_menu(&rx).expect("pinned candidate menu");
        assert!(menu_pinned
            .iter()
            .any(|m| m.kind == MenuKind::Op(CandidateOp::MoveTop) && m.checked));
        assert!(menu_pinned
            .iter()
            .any(|m| m.kind == MenuKind::Op(CandidateOp::Reset) && m.label.contains("取消固顶")));
        coord.handle_ui_event(UiEvent::MenuAction(MenuKind::Op(CandidateOp::Reset)));
        let after_unpin = drain_latest_cands(&rx).expect("refreshed candidates after unpin");
        assert_eq!(after_unpin[0], "写人");

        // 4. PinAt(2) on "写件" (index 2) moves "写件" to slot #2 immediately.
        coord.handle_ui_event(UiEvent::CandidateOp {
            op: CandidateOp::PinAt(2),
            page_local: 2,
        });
        let after_pin2 = drain_latest_cands(&rx).expect("refreshed candidates after PinAt(2)");
        assert_eq!(&after_pin2[..3], &["写人", "写件", "写仅"]);

        // 5. Traditional output mode: Pin detection, Unpin, MoveTop, and Hide normalize Simplified<->Traditional.
        coord.handle_menu_action_id(MENU_ID_TOGGLE_TRADITIONAL);
        let trad_cands = drain_latest_cands(&rx).expect("traditional candidates");
        assert_eq!(&trad_cands[..3], &["寫人", "寫件", "寫僅"]);
        coord.handle_ui_event(UiEvent::RequestCandidateMenu {
            page_local: 1,
            x: 100,
            y: 120,
        });
        let trad_menu = drain_menu(&rx).expect("traditional candidate menu");
        assert!(
            trad_menu
                .iter()
                .any(|m| m.kind == MenuKind::Op(CandidateOp::Reset) && m.label.contains("取消固顶（第 2 位）")),
            "traditional candidate menu must recognize canonical Simplified pin: {trad_menu:?}"
        );
        coord.handle_ui_event(UiEvent::MenuAction(MenuKind::Op(CandidateOp::Reset)));
        let trad_after_unpin = drain_latest_cands(&rx).expect("traditional after unpin");
        assert_eq!(&trad_after_unpin[..3], &["寫人", "寫僅", "寫件"]);

        // Hide "寫僅" via Delete -> stores canonical Simplified Hide under bare_code "wfjr" and removes immediately.
        coord.handle_ui_event(UiEvent::CandidateOp {
            op: CandidateOp::Delete,
            page_local: 1,
        });
        let trad_after_hide = drain_latest_cands(&rx).expect("traditional after hide");
        assert!(
            !trad_after_hide.iter().any(|c| c == "寫僅"),
            "hidden candidate must vanish immediately: {trad_after_hide:?}"
        );
        let ovs_after_hide = coord.host.list_candidate_overrides(Some(InputScheme::Tiger));
        assert!(ovs_after_hide.iter().any(|o| {
            o.kind == CandidateOverrideKind::Hide && o.code == "wfjr" && o.surface == "写仅"
        }));

        // 6. Amend mode safety: context menu only exposes Copy, and direct Pin/Hide ops are no-ops.
        let ov_count_before_amend = coord.host.list_candidate_overrides(None).len();
        let _ = coord.handle_key_event(&key_down(keymap::VK_LEFT));
        let _ = drain_latest_cands(&rx);
        coord.handle_ui_event(UiEvent::RequestCandidateMenu {
            page_local: 0,
            x: 100,
            y: 120,
        });
        let amend_menu = drain_menu(&rx).expect("amend candidate menu");
        assert_eq!(amend_menu.len(), 1);
        assert_eq!(amend_menu[0].kind, MenuKind::Copy);
        coord.handle_ui_event(UiEvent::CandidateOp {
            op: CandidateOp::MoveTop,
            page_local: 0,
        });
        coord.handle_ui_event(UiEvent::CandidateOp {
            op: CandidateOp::Delete,
            page_local: 0,
        });
        coord.handle_ui_event(UiEvent::CandidateOp {
            op: CandidateOp::HideHere,
            page_local: 0,
        });
        assert_eq!(
            coord.host.list_candidate_overrides(None).len(),
            ov_count_before_amend,
            "amend mode must never write Pin/Hide overrides"
        );

        // 7. Boundary safety: invalid slot (0 / 99) and out-of-bounds page_local never panic.
        let _ = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));
        coord.handle_ui_event(UiEvent::CandidateOp {
            op: CandidateOp::PinAt(0),
            page_local: 0,
        });
        coord.handle_ui_event(UiEvent::CandidateOp {
            op: CandidateOp::PinAt(99),
            page_local: 0,
        });
        coord.handle_ui_event(UiEvent::CandidateOp {
            op: CandidateOp::Delete,
            page_local: 999,
        });
    }

    #[test]
    fn pin_hide_desktop_mohu_zrm_global_vs_code_scoped_and_habit_cleanup() {
        let (coord, rx, _dir) = make_test_coordinator();
        assert!(coord.host.engine().has_scheme(InputScheme::MohuZrm));
        coord.handle_menu_action_id(MENU_ID_SCHEME_MOHU_ZRM);
        assert_eq!(coord.active_scheme(), InputScheme::MohuZrm);

        let vk = |ch: u8| keymap::VK_A + (ch.to_ascii_uppercase() - b'A') as u32;
        let drain_latest_cands = |rx: &mpsc::Receiver<UiCommand>| -> Option<Vec<String>> {
            let mut last = None;
            while let Ok(cmd) = rx.try_recv() {
                if let UiCommand::UpdateCandidates { candidates, .. } = cmd {
                    last = Some(candidates.into_iter().map(|c| c.text).collect());
                }
            }
            last
        };
        let drain_menu = |rx: &mpsc::Receiver<UiCommand>| -> Option<Vec<MenuItemSpec>> {
            let mut last = None;
            while let Ok(cmd) = rx.try_recv() {
                if let UiCommand::ShowCandidateMenu { items, .. } = cmd {
                    last = Some(items);
                }
            }
            last
        };

        // 1. Multi-char MohuZrm phrase on `kffa`: first commit #2 to create a learned habit, then retype.
        for ch in [b'k', b'f', b'f', b'a'] {
            let _ = coord.handle_key_event(&key_down(vk(ch)));
        }
        let cands = drain_latest_cands(&rx).expect("MohuZrm kffa candidates");
        assert!(cands.len() >= 2, "expected multiple candidates on kffa: {cands:?}");
        let multi_idx = cands
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, t)| t.chars().count() >= 2)
            .map(|(i, _)| i)
            .expect("expected a >=2-char candidate on MohuZrm kffa");
        let target_word = cands[multi_idx].clone();
        // Commit it to seed a user habit, then retype `kffa`.
        coord.handle_candidate_select(multi_idx as i32);
        for ch in [b'k', b'f', b'f', b'a'] {
            let _ = coord.handle_key_event(&key_down(vk(ch)));
        }
        let cands_after_learn = drain_latest_cands(&rx).expect("kffa after learn");
        let cur_idx = cands_after_learn
            .iter()
            .position(|c| *c == target_word)
            .expect("target word present");

        // Context menu on MohuZrm multi-char must offer BOTH global Delete and code-scoped HideHere.
        coord.handle_ui_event(UiEvent::RequestCandidateMenu {
            page_local: cur_idx,
            x: 100,
            y: 120,
        });
        let menu = drain_menu(&rx).expect("MohuZrm multi-char menu");
        assert!(menu.iter().any(|m| {
            m.kind == MenuKind::Op(CandidateOp::Delete) && m.label.contains("全局") && m.enabled
        }));
        assert!(menu
            .iter()
            .any(|m| m.kind == MenuKind::Op(CandidateOp::HideHere) && m.enabled));

        // Delete -> writes wildcard "*" global Hide + cleans habits + refreshes candidates immediately.
        coord.handle_ui_event(UiEvent::MenuAction(MenuKind::Op(CandidateOp::Delete)));
        let after_global_hide = drain_latest_cands(&rx).expect("kffa after global hide");
        assert!(!after_global_hide.contains(&target_word));
        let ovs = coord.host.list_candidate_overrides(Some(InputScheme::MohuZrm));
        assert!(ovs.iter().any(|o| {
            o.kind == CandidateOverrideKind::Hide && o.code == "*" && o.surface == target_word
        }));
        let summary = coord.host.engine().user_store_summary();
        assert!(
            !summary.top_habits.iter().any(|h| h.surface == target_word),
            "Delete must purge learned habit for hidden surface"
        );

        // Unhide global "*" and verify HideHere writes code-scoped ("kffa") Hide instead.
        assert!(coord
            .host
            .unhide_candidate(InputScheme::MohuZrm, None, &target_word)
            .unwrap());
        coord.refresh_active_candidates();
        let restored = drain_latest_cands(&rx).expect("kffa restored");
        let idx_restored = restored
            .iter()
            .position(|c| *c == target_word)
            .expect("restored word present");
        coord.handle_ui_event(UiEvent::CandidateOp {
            op: CandidateOp::HideHere,
            page_local: idx_restored,
        });
        let after_here_hide = drain_latest_cands(&rx).expect("kffa after HideHere");
        assert!(!after_here_hide.contains(&target_word));
        let ovs_here = coord.host.list_candidate_overrides(Some(InputScheme::MohuZrm));
        assert!(ovs_here.iter().any(|o| {
            o.kind == CandidateOverrideKind::Hide && o.code == "kffa" && o.surface == target_word
        }));
        assert!(!ovs_here.iter().any(|o| o.code == "*" && o.surface == target_word));

        // 2. Single-char MohuZrm candidate (`ni`) must use code-scoped Hide (NEVER "*") and omit HideHere.
        let _ = coord.handle_key_event(&key_down(keymap::VK_ESCAPE));
        for ch in [b'n', b'i'] {
            let _ = coord.handle_key_event(&key_down(vk(ch)));
        }
        let single_cands = drain_latest_cands(&rx).expect("MohuZrm ni candidates");
        assert!(single_cands.len() >= 2);
        let single_idx = single_cands
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, t)| t.chars().count() == 1)
            .map(|(i, _)| i)
            .expect("single-char MohuZrm candidate");
        let single_ch = single_cands[single_idx].clone();
        coord.handle_ui_event(UiEvent::RequestCandidateMenu {
            page_local: single_idx,
            x: 100,
            y: 120,
        });
        let single_menu = drain_menu(&rx).expect("MohuZrm single-char menu");
        assert!(
            !single_menu
                .iter()
                .any(|m| m.kind == MenuKind::Op(CandidateOp::HideHere)),
            "single-char MohuZrm menu must not offer HideHere"
        );
        coord.handle_ui_event(UiEvent::MenuAction(MenuKind::Op(CandidateOp::Delete)));
        let after_single_hide = drain_latest_cands(&rx).expect("ni after single hide");
        assert!(!after_single_hide.contains(&single_ch));
        let ovs_single = coord.host.list_candidate_overrides(Some(InputScheme::MohuZrm));
        assert!(ovs_single.iter().any(|o| {
            o.kind == CandidateOverrideKind::Hide && o.code == "ni" && o.surface == single_ch
        }));
    }
}
