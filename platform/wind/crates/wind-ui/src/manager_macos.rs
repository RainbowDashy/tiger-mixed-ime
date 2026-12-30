//! macOS host-render forwarder：把协调器下发的 `UiCommand` 转成 SHM + push 帧给 `.app`。

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};

use crate::candidate_window::{CandidateWindow, CandidateWindowConfig};
use crate::manager::{UiCommand, UiEvent, normalize_candidate_preedit};
use wind_bridge::HostRenderSink;
use wind_bridge::shared_memory_posix::PosixSharedMemory;
use wind_ipc::codec::*;
use wind_ipc::protocol::*;

pub struct Forwarder {
    win: CandidateWindow,
    shm: Option<PosixSharedMemory>,
    sink: Arc<dyn HostRenderSink>,
    suffix: String,
    ev_tx: Sender<UiEvent>,
    visible: bool,
    overlays: crate::overlay_host::Overlays,
    menu: crate::menu_host::MenuHost,
}

impl Forwarder {
    pub fn new(ev_tx: Sender<UiEvent>, sink: Arc<dyn HostRenderSink>, suffix: String) -> Self {
        let win = CandidateWindow::new(CandidateWindowConfig::default(), ev_tx.clone())
            .expect("create candidate window");
        Self {
            win,
            shm: None,
            sink,
            overlays: crate::overlay_host::Overlays::new(suffix.clone()),
            menu: crate::menu_host::MenuHost::new(ev_tx.clone(), suffix.clone()),
            suffix,
            ev_tx,
            visible: false,
        }
    }

    fn ensure_shm(&mut self) -> Option<&mut PosixSharedMemory> {
        if self.shm.is_none() {
            match PosixSharedMemory::create(&wind_bridge::endpoint::shm_name(&self.suffix), MAX_SHARED_RENDER_SIZE) {
                Ok(s) => self.shm = Some(s),
                Err(e) => { tracing::warn!("create SHM failed: {e}"); return None; }
            }
        }
        self.shm.as_mut()
    }

    pub fn handle(&mut self, cmd: UiCommand) {
        let repaint = matches!(
            cmd,
            UiCommand::SetTheme(_)
                | UiCommand::SetCandidateLayout { .. }
                | UiCommand::SetPreeditEmbedded(_)
                | UiCommand::SetCandidateFlipWhenAbove(_)
                | UiCommand::SetCandidateSwapWhenAbove(_)
        );
        self.handle_inner(cmd);
        if repaint && self.visible {
            let _ = self.push_current_frame();
        }
    }

    fn handle_inner(&mut self, cmd: UiCommand) {
        match cmd {
            UiCommand::UpdateCandidates {
                preedit, preedit_caret, preedit_host_owned, preedit_view, refined_ack,
                composing: _, mode_label, candidates, selected, hover, page, total_pages,
                caret_x, caret_y, caret_height, caret_valid, fixed, fixed_x, fixed_y,
            } => {
                let (preedit, eff_view) = normalize_candidate_preedit(preedit, preedit_host_owned, preedit_view);
                self.win.set_preedit_view(eff_view);
                self.win.update(&preedit, preedit_caret, &mode_label, candidates, selected, hover, page, total_pages);
                self.win.set_position(caret_x, caret_y, caret_height, caret_valid);
                self.win.set_fixed_position(fixed.then_some((fixed_x, fixed_y)));
                if self.push_current_frame() && let Some(token) = refined_ack {
                    let _ = self.ev_tx.send(UiEvent::RefinedRendered(token));
                }
            }
            UiCommand::HideCandidates => self.hide_frame(),
            UiCommand::UpdateToolbar(s) => {
                let mut flags = STATUS_TOOLBAR_VISIBLE;
                if s.chinese_mode { flags |= STATUS_CHINESE_MODE; }
                if s.full_width { flags |= STATUS_FULL_WIDTH; }
                if s.chinese_punct { flags |= STATUS_CHINESE_PUNCT; }
                self.sink.push_frame(&encode_mode_status(flags, u32::from(s.chinese_mode), &s.icon_label));
            }
            UiCommand::HideToolbar => self.sink.push_frame(&encode_mode_status(0, 0, "")),
            UiCommand::ShowToast { text, position, kind, duration_ms, accent } => {
                self.overlays.show_toast(&*self.sink, &text, position, kind, duration_ms as i32, accent);
            }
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
            UiCommand::CopyToClipboard(text) => crate::popup_menu::set_clipboard_text(&text),
            UiCommand::ShowCandidateMenu { items, anchor } => self.menu.show(&*self.sink, items, anchor),
            UiCommand::MenuKey(vk) => self.menu.key(&*self.sink, vk),
            UiCommand::HideMenu => self.menu.hide(&*self.sink),
            UiCommand::MenuPointer { event, x, y } => self.menu.pointer(&*self.sink, event, x, y),
            UiCommand::SetWorkArea { left, top, right, bottom } => self.menu.set_work_area(left, top, right, bottom),
        }
    }

    fn push_current_frame(&mut self) -> bool {
        let Some(f) = self.win.render_frame() else {
            self.hide_frame();
            return false;
        };
        let rects: Vec<(i32, i32, i32, i32, i32)> = f.hit_rects.iter().map(|(i, r)| {
            let wire = if *i == crate::manager::HOVER_PAGE_PREV { -1 } else if *i == crate::manager::HOVER_PAGE_NEXT { -2 } else { *i };
            (wire, r.x as i32, r.y as i32, r.w as i32, r.h as i32)
        }).collect();
        let seq = match self.ensure_shm() {
            Some(shm) => match shm.try_write_frame(f.screen_x, f.screen_y, f.width, f.height, &f.buf) {
                Ok(seq) => seq,
                Err(e) => { tracing::warn!("forwarder SHM 写帧失败: {e}"); return false; }
            },
            None => return false,
        };
        let mut flags = SharedRenderHeader::FLAG_VISIBLE | SharedRenderHeader::FLAG_CONTENT_READY;
        if f.software_shadow { flags |= SharedRenderHeader::FLAG_SOFTWARE_SHADOW; }
        if f.absolute_pos { flags |= SharedRenderHeader::FLAG_ABSOLUTE_POS; }
        let delivered = self.sink.try_push_frame(&encode_host_render_frame(
            seq, f.screen_x, f.screen_y, f.width, f.height, flags,
            f.scale.round().max(1.0) as u32, f.content_offset, f.above_pos, f.place_box,
        ));
        self.sink.push_frame(&encode_candidate_rects(&rects));
        self.visible = true;
        delivered
    }

    fn hide_frame(&mut self) {
        self.visible = false;
        self.win.hide();
        if let Some(shm) = self.shm.as_mut() {
            let seq = shm.write_hidden();
            self.sink.push_frame(&encode_host_render_frame(seq, 0, 0, 0, 0, 0, 1, (0, 0), (0, 0), (0, 0, 0, 0)));
        }
    }
}

pub fn forwarder_thread(rx: Receiver<UiCommand>, ev_tx: Sender<UiEvent>, sink: Arc<dyn HostRenderSink>, suffix: String) {
    let mut fwd = Forwarder::new(ev_tx, sink, suffix);
    tracing::info!("host-render forwarder started");
    loop {
        fwd.win.tick();
        match crate::view::recv_evicting_idle_until(&rx, fwd.win.next_deadline()) {
            crate::view::Recv::Cmd(UiCommand::Shutdown) | crate::view::Recv::Disconnected => break,
            crate::view::Recv::Cmd(cmd) => fwd.handle(cmd),
            crate::view::Recv::Timeout => {}
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::test_fixtures::{CapSink, update_candidates_cmd};
    use std::sync::Mutex;
    use wind_ui_types::{PreeditSegFocus, PreeditSegView, PreeditView, RefinedAckToken};

    type CapturedFrames = Arc<Mutex<Vec<Vec<u8>>>>;

    fn cmd_of(f: &[u8]) -> u16 { u16::from_le_bytes([f[2], f[3]]) }
    fn mk(suffix: &str) -> (Forwarder, Receiver<UiEvent>, CapturedFrames) {
        let cap = CapSink::new();
        let buf = cap.0.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        (Forwarder::new(tx, Arc::new(cap), suffix.into()), rx, buf)
    }

    #[test]
    fn frame_rects_fixed_pos_theme_hide_and_toast() {
        let (mut f, _ev, cap) = mk("_t1");
        f.handle(update_candidates_cmd("a", &["中", "国"]));
        {
            let v = cap.lock().unwrap();
            assert!(v.iter().any(|x| cmd_of(x) == CMD_HOST_RENDER_FRAME));
            assert!(v.iter().any(|x| cmd_of(x) == CMD_CANDIDATE_RECTS));
            let p = &v.iter().rev().find(|x| cmd_of(x) == CMD_HOST_RENDER_FRAME).unwrap()[8..];
            assert_eq!(u32::from_le_bytes(p[20..24].try_into().unwrap()) & SharedRenderHeader::FLAG_ABSOLUTE_POS, 0);
        }

        // Fixed position sets FLAG_ABSOLUTE_POS and preserves exact coords.
        cap.lock().unwrap().clear();
        let mut fixed_cmd = update_candidates_cmd("a", &["中", "国"]);
        if let UiCommand::UpdateCandidates { fixed, fixed_x, fixed_y, .. } = &mut fixed_cmd {
            (*fixed, *fixed_x, *fixed_y) = (true, 640, 480);
        }
        f.handle(fixed_cmd);
        {
            let v = cap.lock().unwrap();
            let p = &v.iter().rev().find(|x| cmd_of(x) == CMD_HOST_RENDER_FRAME).unwrap()[8..];
            assert_eq!((i32::from_le_bytes(p[4..8].try_into().unwrap()), i32::from_le_bytes(p[8..12].try_into().unwrap())), (640, 480));
            assert_eq!((p.len(), &p[28..36]), (60, &[0u8; 8][..]));
            assert_ne!(u32::from_le_bytes(p[20..24].try_into().unwrap()) & SharedRenderHeader::FLAG_ABSOLUTE_POS, 0);
        }

        // Theme repaints when visible, not when hidden.
        cap.lock().unwrap().clear();
        f.handle(UiCommand::SetTheme(Box::default()));
        assert!(cap.lock().unwrap().iter().any(|x| cmd_of(x) == CMD_HOST_RENDER_FRAME));

        cap.lock().unwrap().clear();
        f.handle(UiCommand::HideCandidates);
        {
            let v = cap.lock().unwrap();
            let hr = v.iter().find(|x| cmd_of(x) == CMD_HOST_RENDER_FRAME).unwrap();
            assert_eq!(u32::from_le_bytes(hr[28..32].try_into().unwrap()) & 1, 0);
        }
        cap.lock().unwrap().clear();
        f.handle(UiCommand::SetTheme(Box::default()));
        assert!(cap.lock().unwrap().is_empty());

        // Toast rasterized with anchor.
        f.handle(UiCommand::ShowToast {
            text: "ok".into(), position: crate::toast::ToastPosition::BottomCenter,
            kind: crate::toast::ToastKind::Success, duration_ms: 2000, accent: None,
        });
        let v = cap.lock().unwrap();
        let p = &v.iter().find(|x| cmd_of(x) == CMD_OVERLAY_FRAME).unwrap()[8..];
        let u = |o: usize| u32::from_le_bytes(p[o..o + 4].try_into().unwrap());
        let i = |o: usize| i32::from_le_bytes(p[o..o + 4].try_into().unwrap());
        assert!(u(0) == overlay::OVERLAY_KIND_TOAST && u(16) & SharedRenderHeader::FLAG_VISIBLE != 0);
        assert_eq!((u(20), u(40), i(44), i(64)), (overlay::OVERLAY_PLACE_ANCHOR, overlay::OVERLAY_ANCHOR_BOTTOM_CENTER, 12, 2000));
    }

    #[test]
    fn refined_rendered_emits_only_on_delivered_visible_frame() {
        let (mut f, ev, _) = mk("_t_refined");
        let tok_ok = RefinedAckToken { session_id: 7, revision: 42 };
        let mut cmd = update_candidates_cmd("wfjr", &["写仅", "写人"]);
        if let UiCommand::UpdateCandidates { refined_ack, .. } = &mut cmd { *refined_ack = Some(tok_ok); }
        f.handle(cmd);
        assert!(ev.try_iter().any(|e| matches!(e, UiEvent::RefinedRendered(t) if t == tok_ok)));

        let tok_empty = RefinedAckToken { session_id: 7, revision: 43 };
        let mut empty = update_candidates_cmd("", &[]);
        if let UiCommand::UpdateCandidates { preedit_host_owned, refined_ack, .. } = &mut empty {
            (*preedit_host_owned, *refined_ack) = (true, Some(tok_empty));
        }
        f.handle(empty);
        assert!(!ev.try_iter().any(|e| matches!(e, UiEvent::RefinedRendered(t) if t == tok_empty)));

        struct DeadSink;
        impl HostRenderSink for DeadSink {
            fn push_frame(&self, _: &[u8]) {}
            fn try_push_frame(&self, _: &[u8]) -> bool { false }
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let mut fd = Forwarder::new(tx, Arc::new(DeadSink), "_t_refined_disc".into());
        let tok_disc = RefinedAckToken { session_id: 7, revision: 44 };
        let mut cmd = update_candidates_cmd("wfjr", &["写仅"]);
        if let UiCommand::UpdateCandidates { refined_ack, .. } = &mut cmd { *refined_ack = Some(tok_disc); }
        fd.handle(cmd);
        assert!(!rx.try_iter().any(|e| matches!(e, UiEvent::RefinedRendered(t) if t == tok_disc)));
    }

    #[test]
    fn uds_disconnected_host_suppresses_refined_rendered_ack() {
        use std::io::Read;
        use std::os::unix::net::UnixStream;
        use wind_bridge::push::{PushConfig, PushServer};

        let suffix = format!("_t_uds_ack_{}", std::process::id());
        let server = Arc::new(PushServer::new(PushConfig { suffix: suffix.clone(), write_timeout_ms: 1000 }));
        server.start().unwrap();
        let sock_path = wind_bridge::endpoint::push_socket_path(&suffix);
        let mut client = UnixStream::connect(&sock_path).unwrap();
        client.read_exact(&mut [0u8; 8]).unwrap();
        for _ in 0..100 {
            if server.client_count() == 1 { break; }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let mut fwd = Forwarder::new(tx, server.clone(), suffix);

        let tok_live = RefinedAckToken { session_id: 9, revision: 1 };
        let mut cmd = update_candidates_cmd("wfjr", &["写仅"]);
        if let UiCommand::UpdateCandidates { refined_ack, .. } = &mut cmd { *refined_ack = Some(tok_live); }
        fwd.handle(cmd);
        assert!(rx.try_iter().any(|e| matches!(e, UiEvent::RefinedRendered(t) if t == tok_live)));

        drop(client);
        let tok_dead = RefinedAckToken { session_id: 9, revision: 2 };
        let mut cmd2 = update_candidates_cmd("wfjr", &["写人"]);
        if let UiCommand::UpdateCandidates { refined_ack, .. } = &mut cmd2 { *refined_ack = Some(tok_dead); }
        fwd.handle(cmd2);
        assert!(!rx.try_iter().any(|e| matches!(e, UiEvent::RefinedRendered(t) if t == tok_dead)));
        let _ = std::fs::remove_file(&sock_path);
    }

    #[test]
    fn preedit_view_force_show_in_window_overrides_host_owned_preedit() {
        let frame_h = |cap: &Arc<Mutex<Vec<Vec<u8>>>>| {
            let v = cap.lock().unwrap();
            let p = &v.iter().rev().find(|x| cmd_of(x) == CMD_HOST_RENDER_FRAME).unwrap()[8..];
            u32::from_le_bytes(p[16..20].try_into().unwrap())
        };
        let (mut f, _ev, cap) = mk("_t_force_pv");
        let send_pv = |f: &mut Forwarder, force: bool| {
            let mut cmd = update_candidates_cmd("ka fa", &["开发", "开设"]);
            if let UiCommand::UpdateCandidates { preedit_host_owned, preedit_view, .. } = &mut cmd {
                *preedit_host_owned = true;
                *preedit_view = Some(Box::new(PreeditView {
                    segments: vec![PreeditSegView {
                        display: "ka fa".into(),
                        surface: "开发".into(),
                        suspect_level: 1,
                        focus_kind: if force { PreeditSegFocus::SlotFocus } else { PreeditSegFocus::None },
                    }],
                    is_slot_focus: force,
                    capsule: force.then(|| "改字".into()),
                    status_hint: None,
                    warning: None,
                    force_show_in_window: force,
                }));
            }
            f.handle(cmd);
        };
        send_pv(&mut f, false);
        let h_sup = frame_h(&cap);
        cap.lock().unwrap().clear();
        send_pv(&mut f, true);
        assert!(frame_h(&cap) > h_sup);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn toolbar_commands_emit_mode_status() {
        let (mut f, _ev, cap) = mk("_t_tb");
        f.handle(UiCommand::UpdateToolbar(wind_ui_types::ToolbarState::default()));
        f.handle(UiCommand::HideToolbar);
        assert_eq!(cap.lock().unwrap().iter().filter(|x| cmd_of(x) == CMD_MODE_STATUS).count(), 2);
    }
}
