//! macOS / Linux host-render forwarder：把协调器下发的 `UiCommand` 转成 push 帧。
//!
//! 本模块在 `ext_presenter` 下编译：macOS，以及 Linux 的 `linux-host` 形态（宿主是 Fcitx5 addon）。
//! 候选窗 / Toast / 自绘菜单在本进程光栅化进 POSIX SHM，再经 push 管道通知宿主取帧呈现。

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};

use crate::candidate_window::{CandidateWindow, CandidateWindowConfig};
use crate::manager::{UiCommand, UiEvent};
use crate::toast::{ToastKind, ToastPosition};
use wind_bridge::HostRenderSink;
use wind_bridge::shared_memory_posix::PosixSharedMemory;
use wind_ipc::codec::*;
use wind_ipc::protocol::*;

const SHM_MAX: usize = MAX_SHARED_RENDER_SIZE;

pub struct Forwarder {
    win: CandidateWindow,
    shm: Option<PosixSharedMemory>,
    sink: Arc<dyn HostRenderSink>,
    suffix: String,
    ev_tx: Sender<UiEvent>,
    /// 候选窗当前是否有帧在显示。外观类命令只在显示中才重推帧。
    visible: bool,
    /// Toast 光栅浮层。
    overlays: crate::overlay_host::Overlays,
    /// 自绘菜单（主菜单 / 候选右键菜单）。
    menu: crate::menu_host::MenuHost,
}

impl Forwarder {
    pub fn new(ev_tx: Sender<UiEvent>, sink: Arc<dyn HostRenderSink>, suffix: String) -> Self {
        let win = CandidateWindow::new(CandidateWindowConfig::default(), ev_tx.clone())
            .expect("create candidate window (mock/raster host)");
        let overlays = crate::overlay_host::Overlays::new(suffix.clone());
        let menu = crate::menu_host::MenuHost::new(ev_tx.clone(), suffix.clone());
        Self {
            win,
            shm: None,
            sink,
            suffix,
            ev_tx,
            visible: false,
            overlays,
            menu,
        }
    }

    fn ensure_shm(&mut self) -> Option<&mut PosixSharedMemory> {
        if self.shm.is_none() {
            match PosixSharedMemory::create(&wind_bridge::endpoint::shm_name(&self.suffix), SHM_MAX)
            {
                Ok(s) => self.shm = Some(s),
                Err(e) => {
                    tracing::warn!("create SHM failed: {}", e);
                    return None;
                }
            }
        }
        self.shm.as_mut()
    }

    fn affects_appearance(cmd: &UiCommand) -> bool {
        matches!(
            cmd,
            UiCommand::SetTheme(_)
                | UiCommand::SetCandidateLayout { .. }
                | UiCommand::SetPreeditEmbedded(_)
                | UiCommand::SetCandidateFlipWhenAbove(_)
                | UiCommand::SetCandidateSwapWhenAbove(_)
        )
    }

    pub fn handle(&mut self, cmd: UiCommand) {
        let repaint = Self::affects_appearance(&cmd);
        self.handle_inner(cmd);
        if repaint && self.visible {
            self.push_current_frame();
        }
    }

    fn handle_inner(&mut self, cmd: UiCommand) {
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
                tracing::debug!(
                    "forwarder UpdateCandidates: n={} preedit={:?} caret=({},{},{}) valid={}",
                    candidates.len(),
                    preedit,
                    caret_x,
                    caret_y,
                    caret_height,
                    caret_valid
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
                self.win.set_preedit_view(effective_preedit_view);
                self.win.update(
                    &preedit,
                    preedit_caret,
                    &mode_label,
                    candidates,
                    selected,
                    hover,
                    page,
                    total_pages,
                );
                self.win
                    .set_position(caret_x, caret_y, caret_height, caret_valid);
                self.win
                    .set_fixed_position(fixed.then_some((fixed_x, fixed_y)));
                if self.push_current_frame()
                    && let Some(token) = refined_ack
                {
                    let _ = self.ev_tx.send(UiEvent::RefinedRendered(token));
                }
            }
            UiCommand::HideCandidates => self.hide_frame(),
            // macOS 菜单栏状态图标（`CMD_MODE_STATUS`）
            #[cfg(target_os = "macos")]
            UiCommand::UpdateToolbar(s) => {
                let mut flags = STATUS_TOOLBAR_VISIBLE;
                if s.chinese_mode {
                    flags |= STATUS_CHINESE_MODE;
                }
                if s.full_width {
                    flags |= STATUS_FULL_WIDTH;
                }
                if s.chinese_punct {
                    flags |= STATUS_CHINESE_PUNCT;
                }
                let mode = if s.chinese_mode { 1 } else { 0 };
                self.sink
                    .push_frame(&encode_mode_status(flags, mode, &s.icon_label));
            }
            #[cfg(target_os = "macos")]
            UiCommand::HideToolbar => {
                self.sink.push_frame(&encode_mode_status(0, 0, ""));
            }
            #[cfg(not(target_os = "macos"))]
            UiCommand::UpdateToolbar(_) | UiCommand::HideToolbar => {}
            UiCommand::ShowToast {
                text,
                position,
                kind,
                duration_ms,
                accent,
            } => self.push_toast(&text, position, kind, duration_ms as i32, accent),
            UiCommand::SetTheme(t) => {
                self.overlays.set_theme(&t);
                self.menu.set_theme(&*self.sink, &t);
                self.win.set_theme(*t);
            }
            UiCommand::SetCandidateLayout { vertical } => self.win.set_orientation(vertical),
            UiCommand::SetPreeditEmbedded(v) => self.win.set_preedit_embedded(v),
            UiCommand::SetCandidateFlipWhenAbove(v) => self.win.set_flip_when_above(v),
            UiCommand::SetCandidateSwapWhenAbove(v) => self.win.set_swap_preedit_when_above(v),
            UiCommand::OpenPath(path) => crate::manager::open_path(&path),
            UiCommand::Shutdown => {}
            #[cfg(target_os = "macos")]
            UiCommand::CopyToClipboard(text) => crate::popup_menu::set_clipboard_text(&text),
            #[cfg(all(target_os = "linux", ext_presenter))]
            UiCommand::CopyToClipboard(text) => {
                if let Err(e) = crate::popup_menu::try_set_clipboard_text(&text) {
                    tracing::warn!("写剪贴板失败: {e}");
                    self.push_toast(
                        &format!("复制失败：{e}"),
                        ToastPosition::BottomRight,
                        ToastKind::Error,
                        3000,
                        None,
                    );
                }
            }
            UiCommand::ShowCandidateMenu { items, anchor } => {
                self.menu.show(&*self.sink, items, anchor)
            }
            UiCommand::MenuKey(vk) => self.menu.key(&*self.sink, vk),
            UiCommand::HideMenu => self.menu.hide(&*self.sink),
            UiCommand::MenuPointer { event, x, y } => self.menu.pointer(&*self.sink, event, x, y),
            UiCommand::SetWorkArea {
                left,
                top,
                right,
                bottom,
            } => self.menu.set_work_area(left, top, right, bottom),
        }
    }

    fn tick(&mut self) {
        self.win.tick();
    }

    fn next_deadline(&self) -> Option<std::time::Instant> {
        self.win.next_deadline()
    }

    fn push_toast(
        &mut self,
        text: &str,
        position: ToastPosition,
        kind: ToastKind,
        duration_ms: i32,
        accent: Option<[u8; 4]>,
    ) {
        self.overlays
            .show_toast(&*self.sink, text, position, kind, duration_ms, accent);
    }

    fn push_current_frame(&mut self) -> bool {
        let f = self.win.render_frame();
        self.push_frame_out(f)
    }

    fn push_frame_out(&mut self, f: Option<crate::candidate_window::RenderedFrame>) -> bool {
        match f {
            Some(f) => {
                let (sx, sy, w, h, scale, soft, absolute, content) = (
                    f.screen_x,
                    f.screen_y,
                    f.width,
                    f.height,
                    f.scale,
                    f.software_shadow,
                    f.absolute_pos,
                    f.content_offset,
                );
                let (above, place_box) = (f.above_pos, f.place_box);
                let rects: Vec<(i32, i32, i32, i32, i32)> = f
                    .hit_rects
                    .iter()
                    .map(|(i, r)| {
                        let wire = if *i == crate::manager::HOVER_PAGE_PREV {
                            -1
                        } else if *i == crate::manager::HOVER_PAGE_NEXT {
                            -2
                        } else {
                            *i
                        };
                        (wire, r.x as i32, r.y as i32, r.w as i32, r.h as i32)
                    })
                    .collect();
                let seq = match self.ensure_shm() {
                    Some(shm) => match shm.try_write_frame(sx, sy, w, h, &f.buf) {
                        Ok(seq) => seq,
                        Err(e) => {
                            tracing::warn!("forwarder SHM 写帧失败，放弃本帧: {e}");
                            return false;
                        }
                    },
                    None => return false,
                };
                let mut flags =
                    SharedRenderHeader::FLAG_VISIBLE | SharedRenderHeader::FLAG_CONTENT_READY;
                if soft {
                    flags |= SharedRenderHeader::FLAG_SOFTWARE_SHADOW;
                }
                if absolute {
                    flags |= SharedRenderHeader::FLAG_ABSOLUTE_POS;
                }
                let frame_delivered = self.sink.try_push_frame(&encode_host_render_frame(
                    seq,
                    sx,
                    sy,
                    w,
                    h,
                    flags,
                    scale.round().max(1.0) as u32,
                    content,
                    above,
                    place_box,
                ));
                self.sink.push_frame(&encode_candidate_rects(&rects));
                self.visible = true;
                tracing::debug!(
                    "forwarder pushed host-render frame seq={} {}x{} at ({},{}) scale={} delivered={}",
                    seq,
                    w,
                    h,
                    sx,
                    sy,
                    scale,
                    frame_delivered
                );
                frame_delivered
            }
            None => {
                tracing::debug!("forwarder render_frame=None → hide");
                self.hide_frame();
                false
            }
        }
    }

    fn hide_frame(&mut self) {
        self.visible = false;
        self.win.hide();
        if let Some(shm) = self.shm.as_mut() {
            let seq = shm.write_hidden();
            self.sink.push_frame(&encode_host_render_frame(
                seq,
                0,
                0,
                0,
                0,
                0,
                1,
                (0, 0),
                (0, 0),
                (0, 0, 0, 0),
            ));
        }
    }
}

pub fn forwarder_thread(
    rx: Receiver<UiCommand>,
    ev_tx: Sender<UiEvent>,
    sink: Arc<dyn HostRenderSink>,
    suffix: String,
) {
    let mut fwd = Forwarder::new(ev_tx, sink, suffix);
    tracing::info!("host-render forwarder started");
    run_loop(&mut fwd, &rx);
}

fn run_loop(fwd: &mut Forwarder, rx: &Receiver<UiCommand>) {
    use crate::view::Recv;
    loop {
        fwd.tick();
        match crate::view::recv_evicting_idle_until(rx, fwd.next_deadline()) {
            Recv::Cmd(UiCommand::Shutdown) | Recv::Disconnected => break,
            Recv::Cmd(cmd) => fwd.handle(cmd),
            Recv::Timeout => {}
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::candidate_window::CandidateItem;
    use std::sync::{Arc, Mutex};

    struct CapSink(Arc<Mutex<Vec<Vec<u8>>>>);
    impl wind_bridge::HostRenderSink for CapSink {
        fn push_frame(&self, f: &[u8]) {
            self.0.lock().unwrap().push(f.to_vec());
        }
    }
    fn cmd_of(f: &[u8]) -> u16 {
        u16::from_le_bytes([f[2], f[3]])
    }
    fn item(t: &str) -> CandidateItem {
        CandidateItem {
            text: t.into(),
            ..Default::default()
        }
    }
    fn mk(
        cap: Arc<Mutex<Vec<Vec<u8>>>>,
        suffix: &str,
    ) -> (Forwarder, std::sync::mpsc::Receiver<UiEvent>) {
        let (ev_tx, ev_rx) = std::sync::mpsc::channel();
        (
            Forwarder::new(ev_tx, Arc::new(CapSink(cap)), suffix.into()),
            ev_rx,
        )
    }

    #[test]
    fn update_candidates_emits_frame_and_rects() {
        let cap = Arc::new(Mutex::new(Vec::new()));
        let (mut f, _ev) = mk(cap.clone(), "_t1");
        f.handle(UiCommand::UpdateCandidates {
            preedit: "a".into(),
            preedit_caret: 1,
            preedit_host_owned: false,
            preedit_view: None,
            refined_ack: None,
            composing: false,
            mode_label: "".into(),
            candidates: vec![item("中"), item("国")],
            selected: 0,
            hover: -1,
            page: 1,
            total_pages: 1,
            caret_x: 100,
            caret_y: 200,
            caret_height: 20,
            caret_valid: true,
            fixed: false,
            fixed_x: 0,
            fixed_y: 0,
        });
        let v = cap.lock().unwrap();
        assert!(
            v.iter()
                .any(|x| cmd_of(x) == wind_ipc::protocol::CMD_HOST_RENDER_FRAME)
        );
        assert!(
            v.iter()
                .any(|x| cmd_of(x) == wind_ipc::protocol::CMD_CANDIDATE_RECTS)
        );
    }

    #[test]
    fn update_candidates_emits_refined_rendered_only_after_frame_push() {
        use wind_ui_types::RefinedAckToken;

        let cap = Arc::new(Mutex::new(Vec::new()));
        let (mut f, ev) = mk(cap.clone(), "_t_refined_ack");
        let tok_ok = RefinedAckToken {
            session_id: 7,
            revision: 42,
        };
        f.handle(UiCommand::UpdateCandidates {
            preedit: "wfjr".into(),
            preedit_caret: 4,
            preedit_host_owned: false,
            preedit_view: None,
            refined_ack: Some(tok_ok),
            composing: true,
            mode_label: String::new(),
            candidates: vec![item("写仅"), item("写人")],
            selected: 0,
            hover: -1,
            page: 1,
            total_pages: 1,
            caret_x: 100,
            caret_y: 200,
            caret_height: 20,
            caret_valid: true,
            fixed: false,
            fixed_x: 0,
            fixed_y: 0,
        });
        let events: Vec<UiEvent> = ev.try_iter().collect();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, UiEvent::RefinedRendered(t) if *t == tok_ok)),
            "visible frame push must emit UiEvent::RefinedRendered, got {events:?}"
        );

        cap.lock().unwrap().clear();
        let tok_empty = RefinedAckToken {
            session_id: 7,
            revision: 43,
        };
        f.handle(UiCommand::UpdateCandidates {
            preedit: String::new(),
            preedit_caret: 0,
            preedit_host_owned: true,
            preedit_view: None,
            refined_ack: Some(tok_empty),
            composing: false,
            mode_label: String::new(),
            candidates: Vec::new(),
            selected: 0,
            hover: -1,
            page: 1,
            total_pages: 1,
            caret_x: 100,
            caret_y: 200,
            caret_height: 20,
            caret_valid: true,
            fixed: false,
            fixed_x: 0,
            fixed_y: 0,
        });
        let empty_events: Vec<UiEvent> = ev.try_iter().collect();
        assert!(
            !empty_events
                .iter()
                .any(|e| matches!(e, UiEvent::RefinedRendered(t) if *t == tok_empty)),
            "hidden/empty update must never emit UiEvent::RefinedRendered: {empty_events:?}"
        );

        struct DisconnectedSink;
        impl wind_bridge::HostRenderSink for DisconnectedSink {
            fn push_frame(&self, _f: &[u8]) {}
            fn try_push_frame(&self, _f: &[u8]) -> bool {
                false
            }
        }
        let (ev_tx_disc, ev_rx_disc) = std::sync::mpsc::channel();
        let mut f_disc = Forwarder::new(
            ev_tx_disc,
            Arc::new(DisconnectedSink),
            "_t_refined_disc".into(),
        );
        let tok_disc = RefinedAckToken {
            session_id: 7,
            revision: 44,
        };
        f_disc.handle(UiCommand::UpdateCandidates {
            preedit: "wfjr".into(),
            preedit_caret: 4,
            preedit_host_owned: false,
            preedit_view: None,
            refined_ack: Some(tok_disc),
            composing: true,
            mode_label: String::new(),
            candidates: vec![item("写仅")],
            selected: 0,
            hover: -1,
            page: 1,
            total_pages: 1,
            caret_x: 100,
            caret_y: 200,
            caret_height: 20,
            caret_valid: true,
            fixed: false,
            fixed_x: 0,
            fixed_y: 0,
        });
        let disc_events: Vec<UiEvent> = ev_rx_disc.try_iter().collect();
        assert!(
            !disc_events
                .iter()
                .any(|e| matches!(e, UiEvent::RefinedRendered(t) if *t == tok_disc)),
            "undelivered frame must suppress UiEvent::RefinedRendered: {disc_events:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn uds_disconnected_host_suppresses_refined_rendered_ack() {
        use std::io::Read;
        use std::os::unix::net::UnixStream;
        use std::time::Duration;
        use wind_bridge::push::{PushConfig, PushServer};
        use wind_ui_types::RefinedAckToken;

        let suffix = format!("_t_uds_ack_{}", std::process::id());
        let server = Arc::new(PushServer::new(PushConfig {
            suffix: suffix.clone(),
            write_timeout_ms: 1000,
        }));
        server.start().expect("start UDS push server");
        let sock_path = wind_bridge::endpoint::push_socket_path(&suffix);

        let mut client = UnixStream::connect(&sock_path).expect("connect UDS push client");
        let mut ready = [0u8; 8];
        client.read_exact(&mut ready).expect("read SERVICE_READY");
        for _ in 0..100 {
            if server.client_count() == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(server.client_count(), 1);

        let (ev_tx, ev_rx) = std::sync::mpsc::channel();
        let mut fwd = Forwarder::new(ev_tx, server.clone(), suffix.clone());

        let tok_live = RefinedAckToken {
            session_id: 9,
            revision: 1,
        };
        fwd.handle(UiCommand::UpdateCandidates {
            preedit: "wfjr".into(),
            preedit_caret: 4,
            preedit_host_owned: false,
            preedit_view: None,
            refined_ack: Some(tok_live),
            composing: true,
            mode_label: String::new(),
            candidates: vec![item("写仅")],
            selected: 0,
            hover: -1,
            page: 1,
            total_pages: 1,
            caret_x: 100,
            caret_y: 200,
            caret_height: 20,
            caret_valid: true,
            fixed: false,
            fixed_x: 0,
            fixed_y: 0,
        });
        let live_events: Vec<UiEvent> = ev_rx.try_iter().collect();
        assert!(
            live_events
                .iter()
                .any(|e| matches!(e, UiEvent::RefinedRendered(t) if *t == tok_live)),
            "live UDS client must emit RefinedRendered: {live_events:?}"
        );

        drop(client);
        assert_eq!(server.client_count(), 1);

        let tok_dead = RefinedAckToken {
            session_id: 9,
            revision: 2,
        };
        fwd.handle(UiCommand::UpdateCandidates {
            preedit: "wfjr".into(),
            preedit_caret: 4,
            preedit_host_owned: false,
            preedit_view: None,
            refined_ack: Some(tok_dead),
            composing: true,
            mode_label: String::new(),
            candidates: vec![item("写人")],
            selected: 0,
            hover: -1,
            page: 1,
            total_pages: 1,
            caret_x: 100,
            caret_y: 200,
            caret_height: 20,
            caret_valid: true,
            fixed: false,
            fixed_x: 0,
            fixed_y: 0,
        });
        let dead_events: Vec<UiEvent> = ev_rx.try_iter().collect();
        assert!(
            !dead_events
                .iter()
                .any(|e| matches!(e, UiEvent::RefinedRendered(t) if *t == tok_dead)),
            "closed UDS peer must suppress RefinedRendered: {dead_events:?}"
        );

        let _ = std::fs::remove_file(&sock_path);
    }

    #[test]
    fn preedit_view_force_show_in_window_overrides_host_owned_preedit() {
        use wind_ui_types::{PreeditSegFocus, PreeditSegView, PreeditView};

        let frame_height = |cap: &Arc<Mutex<Vec<Vec<u8>>>>| -> u32 {
            let v = cap.lock().unwrap();
            let f = v
                .iter()
                .rev()
                .find(|x| cmd_of(x) == CMD_HOST_RENDER_FRAME)
                .expect("expected CMD_HOST_RENDER_FRAME");
            let p = &f[8..];
            u32::from_le_bytes(p[16..20].try_into().unwrap())
        };

        let cap = Arc::new(Mutex::new(Vec::new()));
        let (mut f, _ev) = mk(cap.clone(), "_t_force_pv");

        let regular_pv = PreeditView {
            segments: vec![PreeditSegView {
                display: "开发".into(),
                suspect_level: 1,
                focus_kind: PreeditSegFocus::None,
            }],
            capsule: None,
            status_hint: None,
            warning: None,
            force_show_in_window: false,
        };
        f.handle(UiCommand::UpdateCandidates {
            preedit: "ka fa".into(),
            preedit_caret: 5,
            preedit_host_owned: true,
            preedit_view: Some(regular_pv),
            refined_ack: None,
            composing: true,
            mode_label: String::new(),
            candidates: vec![item("开发"), item("开设")],
            selected: 0,
            hover: -1,
            page: 1,
            total_pages: 1,
            caret_x: 100,
            caret_y: 200,
            caret_height: 20,
            caret_valid: true,
            fixed: false,
            fixed_x: 0,
            fixed_y: 0,
        });
        let h_suppressed = frame_height(&cap);

        cap.lock().unwrap().clear();
        let amend_pv = PreeditView {
            segments: vec![
                PreeditSegView {
                    display: "开".into(),
                    suspect_level: 0,
                    focus_kind: PreeditSegFocus::None,
                },
                PreeditSegView {
                    display: "发".into(),
                    suspect_level: 2,
                    focus_kind: PreeditSegFocus::SoftSuspect,
                },
            ],
            capsule: Some("+补码 __".into()),
            status_hint: Some("选字钉死 · Space 上屏".into()),
            warning: None,
            force_show_in_window: true,
        };
        f.handle(UiCommand::UpdateCandidates {
            preedit: "ka fa".into(),
            preedit_caret: 5,
            preedit_host_owned: true,
            preedit_view: Some(amend_pv),
            refined_ack: None,
            composing: true,
            mode_label: String::new(),
            candidates: vec![item("开发"), item("开设")],
            selected: 0,
            hover: -1,
            page: 1,
            total_pages: 1,
            caret_x: 100,
            caret_y: 200,
            caret_height: 20,
            caret_valid: true,
            fixed: false,
            fixed_x: 0,
            fixed_y: 0,
        });
        let h_forced = frame_height(&cap);
        assert!(
            h_forced > h_suppressed,
            "force_show_in_window must render preedit bar even when preedit_host_owned=true (suppressed={h_suppressed}, forced={h_forced})"
        );
    }

    fn last_render_frame(cap: &Arc<Mutex<Vec<Vec<u8>>>>) -> Option<(i32, i32, u32)> {
        let v = cap.lock().unwrap();
        let f = v
            .iter()
            .rev()
            .find(|f| cmd_of(f) == CMD_HOST_RENDER_FRAME)?;
        let p = &f[8..];
        Some((
            i32::from_le_bytes(p[4..8].try_into().unwrap()),
            i32::from_le_bytes(p[8..12].try_into().unwrap()),
            u32::from_le_bytes(p[20..24].try_into().unwrap()),
        ))
    }

    fn show_two_fixed(f: &mut Forwarder, fixed: bool, fx: i32, fy: i32) {
        f.handle(UiCommand::UpdateCandidates {
            preedit: "a".into(),
            preedit_caret: 1,
            preedit_host_owned: false,
            preedit_view: None,
            refined_ack: None,
            composing: false,
            mode_label: "".into(),
            candidates: vec![item("中"), item("国")],
            selected: 0,
            hover: -1,
            page: 1,
            total_pages: 1,
            caret_x: 100,
            caret_y: 200,
            caret_height: 20,
            caret_valid: true,
            fixed,
            fixed_x: fx,
            fixed_y: fy,
        });
    }

    fn show_two(f: &mut Forwarder) {
        show_two_fixed(f, false, 0, 0);
    }

    #[test]
    fn fixed_position_frame_carries_absolute_flag_and_coords() {
        let cap = Arc::new(Mutex::new(Vec::new()));
        let (mut f, _ev) = mk(cap.clone(), "_t_fixed");
        show_two_fixed(&mut f, true, 640, 480);

        let (x, y, flags) = last_render_frame(&cap).expect("应推出 host render frame");
        assert_eq!((x, y), (640, 480), "固定位置必须原样下发，不再按光标推算");
        let v = cap.lock().unwrap();
        let p = &v
            .iter()
            .rev()
            .find(|f| cmd_of(f) == CMD_HOST_RENDER_FRAME)
            .unwrap()[8..];
        assert_eq!(p.len(), 60, "帧末尾带内容偏移、上方点与落位框");
        assert_eq!(&p[28..36], &[0u8; 8], "窗口左上即内容左上，偏移为 0");
        drop(v);
        assert_ne!(
            flags & SharedRenderHeader::FLAG_ABSOLUTE_POS,
            0,
            "缺 FLAG_ABSOLUTE_POS，宿主会对固定位置套用光标翻转逻辑"
        );
    }

    #[test]
    fn follow_caret_frame_has_no_absolute_flag() {
        let cap = Arc::new(Mutex::new(Vec::new()));
        let (mut f, _ev) = mk(cap.clone(), "_t_follow");
        show_two_fixed(&mut f, false, 640, 480);

        let (_, _, flags) = last_render_frame(&cap).expect("应推出 host render frame");
        assert_eq!(flags & SharedRenderHeader::FLAG_ABSOLUTE_POS, 0);
    }

    #[test]
    fn theme_change_repaints_visible_candidates() {
        let cap = Arc::new(Mutex::new(Vec::new()));
        let (mut f, _ev) = mk(cap.clone(), "_t_theme");
        show_two(&mut f);
        cap.lock().unwrap().clear();

        f.handle(UiCommand::SetTheme(Box::default()));
        let v = cap.lock().unwrap();
        assert!(
            v.iter()
                .any(|x| cmd_of(x) == wind_ipc::protocol::CMD_HOST_RENDER_FRAME),
            "换主题后必须重推一帧"
        );
    }

    #[test]
    fn theme_change_does_not_resurrect_hidden_candidates() {
        let cap = Arc::new(Mutex::new(Vec::new()));
        let (mut f, _ev) = mk(cap.clone(), "_t_theme2");
        show_two(&mut f);
        f.handle(UiCommand::HideCandidates);
        cap.lock().unwrap().clear();

        f.handle(UiCommand::SetTheme(Box::default()));
        assert!(
            cap.lock().unwrap().is_empty(),
            "隐藏状态下换主题不该推任何帧"
        );
    }

    #[test]
    fn hide_emits_hidden_frame() {
        let cap = Arc::new(Mutex::new(Vec::new()));
        let (mut f, _ev) = mk(cap.clone(), "_t2");
        show_two(&mut f);
        cap.lock().unwrap().clear();
        f.handle(UiCommand::HideCandidates);
        let v = cap.lock().unwrap();
        let hr = v
            .iter()
            .find(|x| cmd_of(x) == wind_ipc::protocol::CMD_HOST_RENDER_FRAME)
            .expect("hidden frame");
        assert_eq!(u32::from_le_bytes(hr[28..32].try_into().unwrap()) & 0x1, 0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn hide_toolbar_emits_mode_status() {
        let cap = Arc::new(Mutex::new(Vec::new()));
        let (mut f, _ev) = mk(cap.clone(), "_t6");
        f.handle(UiCommand::HideToolbar);
        assert!(
            cap.lock()
                .unwrap()
                .iter()
                .any(|x| cmd_of(x) == wind_ipc::protocol::CMD_MODE_STATUS)
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn update_toolbar_emits_mode_status() {
        let cap = Arc::new(Mutex::new(Vec::new()));
        let (mut f, _ev) = mk(cap.clone(), "_t3");
        f.handle(UiCommand::UpdateToolbar(
            wind_ui_types::ToolbarState::default(),
        ));
        assert!(
            cap.lock()
                .unwrap()
                .iter()
                .any(|x| cmd_of(x) == wind_ipc::protocol::CMD_MODE_STATUS)
        );
    }

    #[test]
    fn toast_is_rasterized_with_anchor() {
        use wind_ipc::protocol::overlay::*;

        let cap = Arc::new(Mutex::new(Vec::new()));
        let (mut f, _ev) = mk(cap.clone(), "_lo4");
        f.handle(UiCommand::ShowToast {
            text: "ok".into(),
            position: crate::toast::ToastPosition::BottomCenter,
            kind: crate::toast::ToastKind::Success,
            duration_ms: 2000,
            accent: None,
        });
        let v = cap.lock().unwrap();
        let toasts: Vec<&[u8]> = v
            .iter()
            .filter(|f| cmd_of(f) == CMD_OVERLAY_FRAME)
            .map(|f| &f[8..])
            .filter(|p| u32::from_le_bytes(p[0..4].try_into().unwrap()) == OVERLAY_KIND_TOAST)
            .collect();
        assert_eq!(toasts.len(), 1);
        let p = toasts[0];
        let u = |o: usize| u32::from_le_bytes(p[o..o + 4].try_into().unwrap());
        let i = |o: usize| i32::from_le_bytes(p[o..o + 4].try_into().unwrap());
        assert_ne!(u(16) & SharedRenderHeader::FLAG_VISIBLE, 0);
        assert_eq!(u(20), OVERLAY_PLACE_ANCHOR);
        assert_eq!(u(40), OVERLAY_ANCHOR_BOTTOM_CENTER);
        assert_eq!((i(44), i(64)), (12, 2000));
    }
}
