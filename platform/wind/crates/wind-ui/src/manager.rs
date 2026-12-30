//! UI 管理器 + 消息循环
//!
//! 在独立线程中运行 Win32 消息循环，通过通道接收 UI 更新命令。

use crate::candidate_window::{CandidateWindow, CandidateWindowConfig};
use std::sync::mpsc;
use tracing::{debug, error, info};
#[cfg(windows)]
use windows::Win32::Foundation::HWND;
#[cfg(windows)]
use windows::Win32::UI::WindowsAndMessaging::*;

#[cfg(windows)]
pub use wind_ui_types::HostRenderArc;

/// 显示任何浮窗前的最后一道闸：前台此刻是 D3D 独占全屏就不显示（改为 hide）。
fn blocked_by_exclusive_fullscreen(what: &str) -> bool {
    let blocked = wind_keys::foreground::exclusive_fullscreen_recent();
    if blocked {
        debug!("UI: {what} 不显示——前台是 D3D 独占全屏");
    }
    blocked
}

/// 再导出表现层协议类型以保持 `wind_ui::manager::*` 路径成立。
pub use wind_ui_types::{
    CandidateOp, DiffCharRange, HOVER_PAGE_NEXT, HOVER_PAGE_PREV, MenuAnchor, MenuCmd,
    MenuItemSpec, MenuKind, MenuPlacement, MenuPointerEvent, PreeditSegFocus, PreeditSegView,
    PreeditView, RefinedAckToken, UiCommand, UiEvent,
};

/// UI 管理器（在独立线程中运行）
pub struct UiManager {
    cmd_tx: mpsc::Sender<UiCommand>,
    waker: crate::wake::UiWaker,
    event_rx: Option<mpsc::Receiver<UiEvent>>,
    _thread: Option<std::thread::JoinHandle<()>>,
}

impl UiManager {
    pub fn new() -> anyhow::Result<Self> {
        let (tx, rx) = mpsc::channel::<UiCommand>();
        let (ev_tx, ev_rx) = mpsc::channel::<UiEvent>();
        let (waker, wait_port) = crate::wake::channel();

        let thread = std::thread::Builder::new()
            .name("ui-manager".into())
            .spawn(move || {
                Self::ui_thread(rx, ev_tx, wait_port);
            })?;

        Ok(Self {
            cmd_tx: tx,
            waker,
            event_rx: Some(ev_rx),
            _thread: Some(thread),
        })
    }

    pub fn sender(&self) -> mpsc::Sender<UiCommand> {
        self.cmd_tx.clone()
    }

    pub fn waker(&self) -> crate::wake::UiWaker {
        self.waker.clone()
    }

    pub fn take_event_rx(&mut self) -> Option<mpsc::Receiver<UiEvent>> {
        self.event_rx.take()
    }

    fn ui_thread(
        rx: mpsc::Receiver<UiCommand>,
        event_tx: mpsc::Sender<UiEvent>,
        wait_port: crate::wake::UiWaitPort,
    ) {
        tracing::debug!(stage = "ui-thread-begin", "ui startup stage");

        let config = CandidateWindowConfig::default();
        let mut candidate_window = match CandidateWindow::new(config, event_tx.clone()) {
            Ok(w) => {
                info!("Candidate window created");
                tracing::debug!(stage = "ui-candidate-window-ok", "ui startup stage");
                w
            }
            Err(e) => {
                error!("Failed to create candidate window: {}", e);
                tracing::warn!("ui-candidate-window-FAILED: {e}");
                return;
            }
        };

        let mut toast = match crate::toast::Toast::new() {
            Ok(t) => Some(t),
            Err(e) => {
                error!("Failed to create toast: {}", e);
                None
            }
        };
        let mut toast_hide_at: Option<std::time::Instant> = None;
        #[cfg(windows)]
        let mut last_theme: Option<wind_theme::Resolved> = None;

        let mut popup_menu = match crate::popup_menu::PopupMenu::new(event_tx.clone()) {
            Ok(m) => Some(m),
            Err(e) => {
                error!("Failed to create popup menu: {}", e);
                None
            }
        };

        #[cfg(windows)]
        let mut host_menu: Option<crate::host_menu::HostMenu> = None;

        #[cfg(windows)]
        let mut host_render: Option<
            std::sync::Arc<wind_bridge::host_render_windows::HostRenderManager>,
        > = None;

        tracing::debug!(stage = "ui-thread-loop", "ui startup stage");

        let mut pending: std::collections::VecDeque<UiCommand> = std::collections::VecDeque::new();
        'main: loop {
            if let Some(deadline) = toast_hide_at
                && std::time::Instant::now() >= deadline
            {
                if let Some(t) = &toast {
                    t.hide();
                }
                toast_hide_at = None;
            }
            if crate::view::paint_cache_evict_if_idle(std::time::Instant::now()) {
                debug!("UI: 绘制缓存闲置回收");
            }
            #[cfg(windows)]
            unsafe {
                let mut msg = MSG::default();
                while PeekMessageW(&mut msg, HWND::default(), 0, 0, PM_REMOVE).as_bool() {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
                if crate::window::take_system_color_changed() {
                    debug!("UI: 系统明暗设置变更 → 通知协调器");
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
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
            let had_cmd = !pending.is_empty();
            while let Some(cmd) = pending.pop_front() {
                match cmd {
                    UiCommand::UpdateCandidates {
                        preedit,
                        preedit_caret,
                        preedit_host_owned,
                        preedit_view,
                        refined_ack,
                        composing: _,
                        mode_label,
                        candidates,
                        selected,
                        hover,
                        page,
                        total_pages,
                        caret_x,
                        caret_y,
                        caret_height,
                        caret_valid,
                        fixed,
                        fixed_x,
                        fixed_y,
                    } => {
                        debug!(
                            "UI: UpdateCandidates ({} items, selected={}, hover={}, page={}/{}, pos={},{})",
                            candidates.len(),
                            selected,
                            hover,
                            page,
                            total_pages,
                            caret_x,
                            caret_y
                        );
                        let show_structured_preedit = preedit_view.as_ref().is_some_and(|pv| {
                            !pv.is_empty() && (!preedit_host_owned || pv.force_show_in_window)
                        });
                        let effective_preedit_view = if show_structured_preedit {
                            preedit_view
                        } else {
                            None
                        };
                        let preedit = if preedit_host_owned && !show_structured_preedit {
                            String::new()
                        } else {
                            preedit
                        };
                        candidate_window.set_preedit_view(effective_preedit_view);
                        candidate_window.update(
                            &preedit,
                            preedit_caret,
                            &mode_label,
                            candidates,
                            selected,
                            hover,
                            page,
                            total_pages,
                        );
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
                            if candidate_window.did_present()
                                && let Some(token) = refined_ack
                            {
                                let _ = event_tx.send(UiEvent::RefinedRendered(token));
                            }
                        }
                    }
                    UiCommand::HideCandidates => {
                        debug!("UI: HideCandidates");
                        #[cfg(windows)]
                        if let Some(hr) = &host_render {
                            use wind_ipc::protocol::HOST_WINDOW_CANDIDATE;
                            hr.hide_kind(HOST_WINDOW_CANDIDATE);
                        }
                        candidate_window.hide();
                        hide_popup_menu(&mut popup_menu);
                        #[cfg(windows)]
                        hide_host_menu(&mut host_menu, host_render.as_ref());
                    }
                    UiCommand::ShowCandidateMenu { items, anchor } => {
                        debug!(
                            "UI: ShowMenu ({} items) at ({},{}) {:?}",
                            items.len(),
                            anchor.x,
                            anchor.y,
                            anchor.placement
                        );
                        #[cfg(windows)]
                        let in_band = match &host_render {
                            Some(hr) => {
                                if host_menu.is_none() {
                                    host_menu = crate::host_menu::HostMenu::new(event_tx.clone());
                                    if let (Some(hm), Some(t)) = (&mut host_menu, &last_theme) {
                                        hm.set_theme(hr.as_ref(), t);
                                    }
                                }
                                host_menu
                                    .as_mut()
                                    .is_some_and(|hm| hm.show(hr.as_ref(), items.clone(), anchor))
                            }
                            None => false,
                        };
                        #[cfg(not(windows))]
                        let in_band = false;
                        if !in_band && let Some(m) = &mut popup_menu {
                            m.show(items, anchor);
                        }
                    }
                    UiCommand::MenuKey(key) => {
                        #[cfg(windows)]
                        let in_band = match (&mut host_menu, &host_render) {
                            (Some(hm), Some(hr)) if hm.is_visible() => {
                                hm.key(hr.as_ref(), key);
                                true
                            }
                            _ => false,
                        };
                        #[cfg(not(windows))]
                        let in_band = false;
                        if !in_band && let Some(m) = &mut popup_menu {
                            m.on_key(key);
                        }
                    }
                    UiCommand::HideMenu => {
                        hide_popup_menu(&mut popup_menu);
                        #[cfg(windows)]
                        hide_host_menu(&mut host_menu, host_render.as_ref());
                    }
                    UiCommand::MenuPointer { .. }
                    | UiCommand::SetWorkArea { .. }
                    | UiCommand::UpdateToolbar(_)
                    | UiCommand::HideToolbar => {}
                    UiCommand::CopyToClipboard(text) => {
                        crate::popup_menu::set_clipboard_text(&text);
                    }
                    UiCommand::OpenPath(path) => {
                        open_path(&path);
                    }
                    UiCommand::ShowToast {
                        text,
                        position,
                        kind,
                        duration_ms,
                        accent,
                    } => {
                        debug!(
                            "UI: ShowToast {} 字 ({:?},{:?})",
                            text.chars().count(),
                            position,
                            kind
                        );
                        if let Some(t) = &mut toast {
                            t.show(&text, position, kind, accent);
                            toast_hide_at = Some(
                                std::time::Instant::now()
                                    + std::time::Duration::from_millis(duration_ms.max(1)),
                            );
                        }
                    }
                    UiCommand::SetTheme(theme) => {
                        debug!("UI: SetTheme (dark={})", theme.is_dark);
                        let t = *theme;
                        #[cfg(windows)]
                        {
                            last_theme = Some(t.clone());
                        }
                        if let Some(m) = &mut popup_menu {
                            m.set_theme(&t);
                        }
                        #[cfg(windows)]
                        if let (Some(hm), Some(hr)) = (&mut host_menu, &host_render) {
                            hm.set_theme(hr.as_ref(), &t);
                        }
                        if let Some(to) = &mut toast {
                            to.set_theme(&t);
                        }
                        candidate_window.set_theme(t);
                        if candidate_window.is_visible() {
                            #[cfg(windows)]
                            let host_handled = match &host_render {
                                Some(hr) => {
                                    try_host_render_candidates(hr, &mut candidate_window).handled()
                                }
                                None => false,
                            };
                            #[cfg(not(windows))]
                            let host_handled = false;
                            if !host_handled {
                                if blocked_by_exclusive_fullscreen("candidate") {
                                    candidate_window.hide();
                                } else {
                                    candidate_window.show();
                                }
                            }
                        }
                    }
                    UiCommand::SetCandidateLayout { vertical } => {
                        candidate_window.set_orientation(vertical);
                    }
                    UiCommand::SetPreeditEmbedded(embedded) => {
                        candidate_window.set_preedit_embedded(embedded);
                    }
                    UiCommand::SetCandidateFlipWhenAbove(flip) => {
                        candidate_window.set_flip_when_above(flip);
                    }
                    UiCommand::SetCandidateSwapWhenAbove(swap) => {
                        candidate_window.set_swap_preedit_when_above(swap);
                    }
                    #[cfg(windows)]
                    UiCommand::SetHostRender(hr) => {
                        debug!("UI: SetHostRender");
                        host_render = Some(hr.0);
                    }
                    UiCommand::Shutdown => {
                        info!("UI: Shutdown");
                        #[cfg(windows)]
                        if let Some(hr) = &host_render {
                            hr.hide_all();
                        }
                        candidate_window.hide();
                        if let Some(t) = &toast {
                            t.hide();
                        }
                        break 'main;
                    }
                }
            }
            if disconnected {
                info!("UI: Channel disconnected, shutting down");
                break 'main;
            }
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

        tracing::debug!(stage = "ui-thread-EXIT", "ui startup stage");
    }
}

impl Drop for UiManager {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(UiCommand::Shutdown);
        self.waker.wake();
        if let Some(thread) = self._thread.take() {
            let _ = thread.join();
        }
    }
}

fn hide_popup_menu(popup_menu: &mut Option<crate::popup_menu::PopupMenu>) {
    if let Some(m) = popup_menu
        && m.is_visible()
    {
        m.hide();
    }
}

#[cfg(windows)]
fn hide_host_menu(
    host_menu: &mut Option<crate::host_menu::HostMenu>,
    host_render: Option<&std::sync::Arc<wind_bridge::host_render_windows::HostRenderManager>>,
) {
    if let (Some(hm), Some(hr)) = (host_menu, host_render) {
        let _ = hm.hide(hr.as_ref());
    }
}

#[cfg(windows)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HostRenderOutcome {
    Presented,
    Hidden,
    FallbackLocal,
}

#[cfg(windows)]
impl HostRenderOutcome {
    fn handled(self) -> bool {
        !matches!(self, Self::FallbackLocal)
    }
}

#[cfg(windows)]
fn try_host_render_candidates(
    hr: &std::sync::Arc<wind_bridge::host_render_windows::HostRenderManager>,
    candidate_window: &mut CandidateWindow,
) -> HostRenderOutcome {
    use wind_bridge::shared_render_frame::FrameParams;
    use wind_ipc::protocol::{HOST_WINDOW_CANDIDATE, HostRenderHitRect};
    let Some(target) = hr.active_target() else {
        return HostRenderOutcome::FallbackLocal;
    };
    match candidate_window.render_frame() {
        Some(frame) => {
            let rects: Vec<HostRenderHitRect> = frame
                .hit_rects
                .iter()
                .map(|(idx, r)| HostRenderHitRect {
                    index: match *idx {
                        i if i == HOVER_PAGE_PREV => -1,
                        i if i == HOVER_PAGE_NEXT => -2,
                        i => i,
                    },
                    x: r.x as i32,
                    y: r.y as i32,
                    w: r.w as i32,
                    h: r.h as i32,
                })
                .collect();
            let rendered_hover_index = match candidate_window.hover() {
                i if i == HOVER_PAGE_PREV => -2,
                i if i == HOVER_PAGE_NEXT => -3,
                i => i,
            };
            let params = FrameParams {
                sequence: 0,
                x: frame.screen_x,
                y: frame.screen_y,
                width: frame.width,
                height: frame.height,
                bgra: &frame.buf,
                rects: &rects,
                rendered_hover_index,
                target_instance_id: 0,
                software_shadow: frame.software_shadow,
                pass: None,
            };
            match hr.write_frame_for_kind(HOST_WINDOW_CANDIDATE, &target, &params) {
                Ok(()) => {
                    candidate_window.hide_local_window_only();
                    HostRenderOutcome::Presented
                }
                Err(e) => {
                    tracing::warn!("host render 写帧失败，回退本地窗口: {e:#}");
                    HostRenderOutcome::FallbackLocal
                }
            }
        }
        None => {
            hr.hide_kind(HOST_WINDOW_CANDIDATE);
            candidate_window.hide();
            HostRenderOutcome::Hidden
        }
    }
}

/// 用资源管理器打开路径（best-effort）
#[cfg(windows)]
pub(crate) fn open_path(path: &str) {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::Shell::ShellExecuteW;
    use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
    use windows::core::PCWSTR;
    let verb: Vec<u16> = "open\0".encode_utf16().collect();
    let file: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
    unsafe {
        ShellExecuteW(
            HWND::default(),
            PCWSTR(verb.as_ptr()),
            PCWSTR(file.as_ptr()),
            PCWSTR::null(),
            PCWSTR::null(),
            SW_SHOWNORMAL,
        );
    }
}

/// macOS：交给 LaunchServices（`/usr/bin/open`）。
#[cfg(target_os = "macos")]
pub(crate) fn open_path(path: &str) {
    match spawn_reaped(std::process::Command::new("/usr/bin/open").arg(path)) {
        Ok(_) => debug!("open_path: {path}"),
        Err(e) => tracing::warn!("open_path 失败 {path}: {e}"),
    }
}

/// 启动外部程序、不等它结束，另起一个线程 `wait` 回收避免僵尸进程。
#[cfg(ext_presenter)]
pub(crate) fn spawn_reaped(cmd: &mut std::process::Command) -> std::io::Result<u32> {
    let mut child = cmd.spawn()?;
    let pid = child.id();
    if let Err(e) = std::thread::Builder::new()
        .name("wind-reap".into())
        .stack_size(64 * 1024)
        .spawn(move || {
            let _ = child.wait();
        })
    {
        tracing::warn!("回收线程起不来，子进程 {pid} 退出后会留下僵尸: {e}");
    }
    Ok(pid)
}

/// Linux 外部宿主形态：交给 xdg-open。
#[cfg(all(target_os = "linux", ext_presenter))]
pub(crate) fn open_path(path: &str) {
    match crate::linux_host::open(path) {
        Ok(()) => debug!("open_path: {path}"),
        Err(e) => tracing::warn!("open_path 失败 {path}: {e}"),
    }
}

#[cfg(not(any(windows, ext_presenter)))]
pub(crate) fn open_path(_path: &str) {}

#[cfg(test)]
mod wakeup_registration_tests {
    #[test]
    fn every_timer_source_is_registered_for_wakeup() {
        let src = include_str!("manager.rs");
        let (_, list) = src
            .split_once("let next_deadline = [")
            .expect("next_deadline 清单还在原地");
        let (list, _) = list.split_once(']').expect("清单的右括号");
        for source in [
            "toast_hide_at",
            "candidate_window.next_deadline()",
            "paint_cache_next_deadline()",
            "host_menu_deadline",
        ] {
            assert!(
                list.contains(source),
                "{source} 没有登记进 next_deadline，UI 线程会睡过它"
            );
        }
    }
}

#[cfg(all(test, target_os = "linux", ext_presenter))]
mod reap_tests {
    use super::spawn_reaped;
    use std::process::Command;
    use std::time::{Duration, Instant};

    fn still_my_child(pid: u32) -> Option<char> {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let mut f = stat.rsplit_once(')')?.1.split_whitespace();
        let state = f.next()?.chars().next()?;
        let ppid: u32 = f.next()?.parse().ok()?;
        (ppid == std::process::id()).then_some(state)
    }

    #[test]
    fn exited_child_is_reaped_not_left_as_zombie() {
        let pid = spawn_reaped(&mut Command::new("true")).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut last = still_my_child(pid);
        while last.is_some() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
            last = still_my_child(pid);
        }
        assert_eq!(
            last, None,
            "子进程 {pid} 退出 5 秒后仍挂在本进程名下（状态 {last:?}）"
        );
    }
}
