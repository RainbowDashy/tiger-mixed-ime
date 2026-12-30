//! UI 管理器 + 消息循环（独立线程运行 Win32 消息循环并消费 UiCommand）。

use crate::candidate_window::{CandidateWindow, CandidateWindowConfig};
use std::sync::mpsc;
use tracing::{debug, error, info};
#[cfg(windows)]
use windows::Win32::Foundation::HWND;
#[cfg(windows)]
use windows::Win32::UI::WindowsAndMessaging::*;

#[cfg(windows)]
pub use wind_ui_types::HostRenderArc;

pub use wind_ui_types::{
    CandidateOp, DiffCharRange, HOVER_PAGE_NEXT, HOVER_PAGE_PREV, MenuAnchor, MenuCmd,
    MenuItemSpec, MenuKind, MenuPlacement, MenuPointerEvent, PreeditSegFocus, PreeditSegView,
    PreeditView, RefinedAckToken, UiCommand, UiEvent,
};

fn blocked_by_exclusive_fullscreen(what: &str) -> bool {
    let blocked = wind_keys::foreground::exclusive_fullscreen_recent();
    if blocked {
        debug!("UI: {what} 不显示——前台是 D3D 独占全屏");
    }
    blocked
}

/// 统一 `manager` 与 `manager_macos` 的结构化/宿主接管预编辑归一口径。
pub(crate) fn normalize_candidate_preedit(
    preedit: String,
    preedit_host_owned: bool,
    preedit_view: Option<Box<PreeditView>>,
) -> (String, Option<PreeditView>) {
    let show_structured = preedit_view
        .as_deref()
        .is_some_and(|pv| !pv.is_empty() && (!preedit_host_owned || pv.force_show_in_window));
    let eff_view = show_structured.then_some(preedit_view).flatten().map(|b| *b);
    let eff_preedit = if preedit_host_owned && !show_structured { String::new() } else { preedit };
    (eff_preedit, eff_view)
}

pub struct UiManager {
    cmd_tx: mpsc::Sender<UiCommand>,
    waker: crate::wake::UiWaker,
    event_rx: Option<mpsc::Receiver<UiEvent>>,
    _thread: Option<std::thread::JoinHandle<()>>,
}

impl UiManager {
    pub fn new() -> anyhow::Result<Self> {
        let (tx, rx) = mpsc::channel();
        let (ev_tx, ev_rx) = mpsc::channel();
        let (waker, wait_port) = crate::wake::channel();
        let thread = std::thread::Builder::new()
            .name("ui-manager".into())
            .spawn(move || Self::ui_thread(rx, ev_tx, wait_port))?;
        Ok(Self { cmd_tx: tx, waker, event_rx: Some(ev_rx), _thread: Some(thread) })
    }

    pub fn sender(&self) -> mpsc::Sender<UiCommand> { self.cmd_tx.clone() }
    pub fn waker(&self) -> crate::wake::UiWaker { self.waker.clone() }
    pub fn take_event_rx(&mut self) -> Option<mpsc::Receiver<UiEvent>> { self.event_rx.take() }

    fn ui_thread(rx: mpsc::Receiver<UiCommand>, event_tx: mpsc::Sender<UiEvent>, wait_port: crate::wake::UiWaitPort) {
        let mut candidate_window = match CandidateWindow::new(CandidateWindowConfig::default(), event_tx.clone()) {
            Ok(w) => { info!("Candidate window created"); w }
            Err(e) => { error!("Failed to create candidate window: {e}"); return; }
        };
        let mut toast = crate::toast::Toast::new().map_err(|e| error!("Failed to create toast: {e}")).ok();
        let mut toast_hide_at: Option<std::time::Instant> = None;
        #[cfg(windows)]
        let mut last_theme: Option<wind_theme::Resolved> = None;
        let mut popup_menu = crate::popup_menu::PopupMenu::new(event_tx.clone()).map_err(|e| error!("Failed to create popup menu: {e}")).ok();
        #[cfg(windows)]
        let mut host_menu: Option<crate::host_menu::HostMenu> = None;
        #[cfg(windows)]
        let mut host_render: Option<std::sync::Arc<wind_bridge::host_render_windows::HostRenderManager>> = None;

        let mut pending: std::collections::VecDeque<UiCommand> = std::collections::VecDeque::new();
        'main: loop {
            let now = std::time::Instant::now();
            if toast_hide_at.is_some_and(|d| now >= d) {
                if let Some(t) = &toast { t.hide(); }
                toast_hide_at = None;
            }
            let _ = crate::view::paint_cache_evict_if_idle(now);
            #[cfg(windows)]
            unsafe {
                let mut msg = MSG::default();
                while PeekMessageW(&mut msg, HWND::default(), 0, 0, PM_REMOVE).as_bool() {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
                if crate::window::take_system_color_changed() {
                    let _ = event_tx.send(UiEvent::SystemThemeChanged);
                }
            }

            candidate_window.tick();
            #[cfg(windows)]
            if let (Some(hm), Some(hr)) = (&mut host_menu, &host_render) {
                hm.tick(hr.as_ref());
            }
            if let Some(m) = &mut popup_menu {
                m.tick();
                if let Some(p) = m.take_outside_press() {
                    candidate_window.menu_outside_press(p.x, p.y, p.right);
                }
            }

            let mut disconnected = false;
            loop {
                match rx.try_recv() {
                    Ok(cmd) => {
                        if matches!(cmd, UiCommand::UpdateCandidates { .. })
                            && matches!(pending.back(), Some(UiCommand::UpdateCandidates { .. }))
                        {
                            pending.pop_back();
                        }
                        pending.push_back(cmd);
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => { disconnected = true; break; }
                }
            }
            let had_cmd = !pending.is_empty();
            while let Some(cmd) = pending.pop_front() {
                match cmd {
                    UiCommand::UpdateCandidates {
                        preedit, preedit_caret, preedit_host_owned, preedit_view, refined_ack,
                        composing: _, mode_label, candidates, selected, hover, page, total_pages,
                        caret_x, caret_y, caret_height, caret_valid, fixed, fixed_x, fixed_y,
                    } => {
                        let (preedit, eff_view) = normalize_candidate_preedit(preedit, preedit_host_owned, preedit_view);
                        candidate_window.set_preedit_view(eff_view);
                        candidate_window.update(&preedit, preedit_caret, &mode_label, candidates, selected, hover, page, total_pages);
                        candidate_window.set_position(caret_x, caret_y, caret_height, caret_valid);
                        candidate_window.set_fixed_position(fixed.then_some((fixed_x, fixed_y)));
                        #[cfg(windows)]
                        if let Some(hr) = &host_render {
                            match try_host_render_candidates(hr, &mut candidate_window) {
                                HostRenderOutcome::Presented => {
                                    if let Some(token) = refined_ack {
                                        let _ = event_tx.send(UiEvent::RefinedRendered(token));
                                    }
                                    continue;
                                }
                                HostRenderOutcome::Hidden => continue,
                                HostRenderOutcome::FallbackLocal => {}
                            }
                        }
                        if blocked_by_exclusive_fullscreen("candidate") {
                            candidate_window.hide();
                        } else {
                            candidate_window.show();
                            if candidate_window.did_present() && let Some(token) = refined_ack {
                                let _ = event_tx.send(UiEvent::RefinedRendered(token));
                            }
                        }
                    }
                    UiCommand::HideCandidates => {
                        #[cfg(windows)]
                        if let Some(hr) = &host_render {
                            hr.hide_kind(wind_ipc::protocol::HOST_WINDOW_CANDIDATE);
                        }
                        candidate_window.hide();
                        hide_popup_menu(&mut popup_menu);
                        #[cfg(windows)]
                        hide_host_menu(&mut host_menu, host_render.as_ref());
                    }
                    UiCommand::ShowCandidateMenu { items, anchor } => {
                        #[cfg(windows)]
                        let in_band = match &host_render {
                            Some(hr) => {
                                if host_menu.is_none() {
                                    host_menu = crate::host_menu::HostMenu::new(event_tx.clone());
                                    if let (Some(hm), Some(t)) = (&mut host_menu, &last_theme) {
                                        hm.set_theme(hr.as_ref(), t);
                                    }
                                }
                                host_menu.as_mut().is_some_and(|hm| hm.show(hr.as_ref(), items.clone(), anchor))
                            }
                            None => false,
                        };
                        #[cfg(not(windows))]
                        let in_band = false;
                        if !in_band && let Some(m) = &mut popup_menu { m.show(items, anchor); }
                    }
                    UiCommand::MenuKey(key) => {
                        #[cfg(windows)]
                        let in_band = match (&mut host_menu, &host_render) {
                            (Some(hm), Some(hr)) if hm.is_visible() => { hm.key(hr.as_ref(), key); true }
                            _ => false,
                        };
                        #[cfg(not(windows))]
                        let in_band = false;
                        if !in_band && let Some(m) = &mut popup_menu { m.on_key(key); }
                    }
                    UiCommand::HideMenu => {
                        hide_popup_menu(&mut popup_menu);
                        #[cfg(windows)]
                        hide_host_menu(&mut host_menu, host_render.as_ref());
                    }
                    UiCommand::MenuPointer { .. } | UiCommand::SetWorkArea { .. }
                    | UiCommand::UpdateToolbar(_) | UiCommand::HideToolbar => {}
                    UiCommand::CopyToClipboard(text) => crate::popup_menu::set_clipboard_text(&text),
                    UiCommand::OpenPath(path) => open_path(&path),
                    UiCommand::ShowToast { text, position, kind, duration_ms, accent } => {
                        if let Some(t) = &mut toast {
                            t.show(&text, position, kind, accent);
                            toast_hide_at = Some(std::time::Instant::now() + std::time::Duration::from_millis(duration_ms.max(1)));
                        }
                    }
                    UiCommand::SetTheme(theme) => {
                        let t = *theme;
                        #[cfg(windows)] { last_theme = Some(t.clone()); }
                        if let Some(m) = &mut popup_menu { m.set_theme(&t); }
                        #[cfg(windows)]
                        if let (Some(hm), Some(hr)) = (&mut host_menu, &host_render) { hm.set_theme(hr.as_ref(), &t); }
                        if let Some(to) = &mut toast { to.set_theme(&t); }
                        candidate_window.set_theme(t);
                        if candidate_window.is_visible() {
                            #[cfg(windows)]
                            let handled = host_render.as_ref().is_some_and(|hr| try_host_render_candidates(hr, &mut candidate_window).handled());
                            #[cfg(not(windows))]
                            let handled = false;
                            if !handled {
                                if blocked_by_exclusive_fullscreen("candidate") { candidate_window.hide(); } else { candidate_window.show(); }
                            }
                        }
                    }
                    UiCommand::SetCandidateLayout { vertical } => candidate_window.set_orientation(vertical),
                    UiCommand::SetPreeditEmbedded(embedded) => candidate_window.set_preedit_embedded(embedded),
                    UiCommand::SetCandidateFlipWhenAbove(flip) => candidate_window.set_flip_when_above(flip),
                    UiCommand::SetCandidateSwapWhenAbove(swap) => candidate_window.set_swap_preedit_when_above(swap),
                    #[cfg(windows)]
                    UiCommand::SetHostRender(hr) => { host_render = Some(hr.0); }
                    UiCommand::Shutdown => {
                        #[cfg(windows)]
                        if let Some(hr) = &host_render { hr.hide_all(); }
                        candidate_window.hide();
                        if let Some(t) = &toast { t.hide(); }
                        break 'main;
                    }
                }
            }
            if disconnected { break 'main; }
            if !had_cmd {
                let now = std::time::Instant::now();
                #[cfg(windows)]
                let host_menu_deadline = host_menu.as_ref().and_then(|m| m.next_deadline(now));
                #[cfg(not(windows))]
                let host_menu_deadline: Option<std::time::Instant> = None;
                let next_deadline = [
                    toast_hide_at,
                    candidate_window.next_deadline(),
                    popup_menu.as_ref().and_then(|m| m.next_deadline(now)),
                    host_menu_deadline,
                    crate::view::paint_cache_next_deadline(),
                ]
                .into_iter()
                .flatten()
                .min();
                wait_port.wait(next_deadline.map(|d| d.saturating_duration_since(now)));
            }
        }
    }
}

impl Drop for UiManager {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(UiCommand::Shutdown);
        self.waker.wake();
        if let Some(thread) = self._thread.take() { let _ = thread.join(); }
    }
}

fn hide_popup_menu(popup_menu: &mut Option<crate::popup_menu::PopupMenu>) {
    if let Some(m) = popup_menu && m.is_visible() { m.hide(); }
}

#[cfg(windows)]
fn hide_host_menu(
    host_menu: &mut Option<crate::host_menu::HostMenu>,
    host_render: Option<&std::sync::Arc<wind_bridge::host_render_windows::HostRenderManager>>,
) {
    if let (Some(hm), Some(hr)) = (host_menu, host_render) { let _ = hm.hide(hr.as_ref()); }
}

#[cfg(windows)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HostRenderOutcome { Presented, Hidden, FallbackLocal }

#[cfg(windows)]
impl HostRenderOutcome {
    fn handled(self) -> bool { !matches!(self, Self::FallbackLocal) }
}

#[cfg(windows)]
fn try_host_render_candidates(
    hr: &std::sync::Arc<wind_bridge::host_render_windows::HostRenderManager>,
    candidate_window: &mut CandidateWindow,
) -> HostRenderOutcome {
    use wind_bridge::shared_render_frame::FrameParams;
    use wind_ipc::protocol::{HOST_WINDOW_CANDIDATE, HostRenderHitRect};
    let Some(target) = hr.active_target() else { return HostRenderOutcome::FallbackLocal };
    match candidate_window.render_frame() {
        Some(frame) => {
            let rects: Vec<HostRenderHitRect> = frame.hit_rects.iter().map(|(idx, r)| HostRenderHitRect {
                index: if *idx == HOVER_PAGE_PREV { -1 } else if *idx == HOVER_PAGE_NEXT { -2 } else { *idx },
                x: r.x as i32, y: r.y as i32, w: r.w as i32, h: r.h as i32,
            }).collect();
            let hover = candidate_window.hover();
            let rendered_hover_index = if hover == HOVER_PAGE_PREV { -2 } else if hover == HOVER_PAGE_NEXT { -3 } else { hover };
            let params = FrameParams {
                sequence: 0, x: frame.screen_x, y: frame.screen_y, width: frame.width, height: frame.height,
                bgra: &frame.buf, rects: &rects, rendered_hover_index, target_instance_id: 0,
                software_shadow: frame.software_shadow, pass: None,
            };
            match hr.write_frame_for_kind(HOST_WINDOW_CANDIDATE, &target, &params) {
                Ok(()) => { candidate_window.hide_local_window_only(); HostRenderOutcome::Presented }
                Err(e) => { tracing::warn!("host render 写帧失败，回退本地窗口: {e:#}"); HostRenderOutcome::FallbackLocal }
            }
        }
        None => { hr.hide_kind(HOST_WINDOW_CANDIDATE); candidate_window.hide(); HostRenderOutcome::Hidden }
    }
}

#[cfg(windows)]
pub(crate) fn open_path(path: &str) {
    use windows::Win32::UI::Shell::ShellExecuteW;
    use windows::core::PCWSTR;
    let verb: Vec<u16> = "open\0".encode_utf16().collect();
    let file: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
    unsafe { ShellExecuteW(HWND::default(), PCWSTR(verb.as_ptr()), PCWSTR(file.as_ptr()), PCWSTR::null(), PCWSTR::null(), SW_SHOWNORMAL); }
}

#[cfg(target_os = "macos")]
pub(crate) fn open_path(path: &str) {
    if let Ok(mut child) = std::process::Command::new("/usr/bin/open").arg(path).spawn() {
        let _ = std::thread::Builder::new().name("wind-reap".into()).stack_size(64 * 1024).spawn(move || { let _ = child.wait(); });
    }
}

#[cfg(not(any(windows, target_os = "macos")))]
pub(crate) fn open_path(_path: &str) {}

#[cfg(test)]
mod wakeup_registration_tests {
    #[test]
    fn every_timer_source_is_registered_for_wakeup() {
        let (_, rest) = include_str!("manager.rs").split_once("let next_deadline = [").unwrap();
        let (list, _) = rest.split_once(']').unwrap();
        for src in ["toast_hide_at", "candidate_window.next_deadline()", "paint_cache_next_deadline()", "host_menu_deadline"] {
            assert!(list.contains(src), "{src} missing from next_deadline");
        }
    }
}
