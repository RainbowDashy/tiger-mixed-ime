//! 外部宿主（macOS `.app`）的自绘菜单：复用 `PopupMenu`，像素写 SHM + `CMD_OVERLAY_FRAME`。

use wind_bridge::HostRenderSink;
use wind_bridge::shared_memory_posix::PosixSharedMemory;
use wind_ipc::codec::{OverlayFrameMeta, encode_overlay_frame};
use wind_ipc::protocol::overlay::{OVERLAY_KIND_MENU, OVERLAY_MENU_LEVELS, OVERLAY_PLACE_EXACT};
use wind_ipc::protocol::{MAX_SHARED_RENDER_SIZE, SharedRenderHeader};

use crate::manager::{MenuAnchor, MenuItemSpec, MenuPointerEvent, UiEvent};
use crate::popup_menu::{LevelKey, PopupMenu, set_host_menu_scale, set_host_work_area};

const LEVELS: usize = OVERLAY_MENU_LEVELS as usize;
type CreateShm = fn(&str, usize) -> std::io::Result<PosixSharedMemory>;

pub(crate) struct MenuHost {
    menu: Option<PopupMenu>,
    events: std::sync::mpsc::Sender<UiEvent>,
    suffix: String,
    shms: Vec<Option<PosixSharedMemory>>,
    pushed: Vec<Option<LevelKey>>,
    last_pointer: Option<(i32, i32)>,
    create_shm: CreateShm,
    ppu: f32,
}

impl MenuHost {
    pub(crate) fn new(events: std::sync::mpsc::Sender<UiEvent>, suffix: String) -> Self {
        let menu = PopupMenu::new(events.clone()).map_err(|e| tracing::warn!("菜单渲染器创建失败: {e}")).ok();
        Self {
            menu, events, suffix,
            shms: (0..LEVELS).map(|_| None).collect(),
            pushed: vec![None; LEVELS],
            last_pointer: None,
            create_shm: PosixSharedMemory::create,
            ppu: 1.0,
        }
    }

    pub(crate) fn set_theme(&mut self, sink: &dyn HostRenderSink, t: &wind_theme::Resolved) {
        if let Some(m) = &mut self.menu { m.set_theme(t); m.repaint(); }
        self.sync(sink);
    }

    fn px(&self, v: i32) -> i32 { (v as f32 * self.ppu).round() as i32 }

    pub(crate) fn set_work_area(&mut self, left: i32, top: i32, right: i32, bottom: i32) {
        let scale = if right > left && bottom > top {
            crate::dpi::scale_for_point((left + right) / 2, (top + bottom) / 2)
        } else {
            crate::dpi::scale_for_point(0, 0)
        };
        self.set_work_area_scaled((left, top, right, bottom), scale, crate::overlay_host::px_per_unit(scale));
    }

    fn set_work_area_scaled(&mut self, (l, t, r, b): (i32, i32, i32, i32), scale: f32, ppu: f32) {
        self.ppu = ppu;
        set_host_menu_scale((ppu != 1.0).then_some(scale));
        set_host_work_area((r > l && b > t).then_some((self.px(l), self.px(t), self.px(r), self.px(b))));
    }

    pub(crate) fn show(&mut self, sink: &dyn HostRenderSink, items: Vec<MenuItemSpec>, anchor: MenuAnchor) {
        let anchor = if anchor.x == i32::MIN || anchor.y == i32::MIN {
            let (x, y) = self.last_pointer.unwrap_or((0, 0));
            MenuAnchor::at_point(self.px(x), self.px(y))
        } else {
            MenuAnchor { x: self.px(anchor.x), y: self.px(anchor.y), right: self.px(anchor.right), bottom: self.px(anchor.bottom), placement: anchor.placement }
        };
        let Some(m) = &mut self.menu else { let _ = self.events.send(UiEvent::MenuClose); return };
        m.show(items, anchor);
        self.sync(sink);
    }

    pub(crate) fn key(&mut self, sink: &dyn HostRenderSink, vk: u32) {
        match &mut self.menu {
            Some(m) if m.is_visible() => m.on_key(vk),
            _ => { let _ = self.events.send(UiEvent::MenuClose); return; }
        }
        self.sync(sink);
    }

    pub(crate) fn pointer(&mut self, sink: &dyn HostRenderSink, event: MenuPointerEvent, x: i32, y: i32) {
        self.last_pointer = Some((x, y));
        let (px, py) = (self.px(x), self.px(y));
        match &mut self.menu {
            Some(m) if m.is_visible() => m.on_pointer(event, px, py),
            _ => { let _ = self.events.send(UiEvent::MenuClose); self.sync(sink); return; }
        }
        self.sync(sink);
    }

    pub(crate) fn hide(&mut self, sink: &dyn HostRenderSink) {
        if let Some(m) = &mut self.menu && m.is_visible() {
            m.hide();
            let _ = self.events.send(UiEvent::MenuClose);
        }
        self.sync(sink);
    }

    fn sync(&mut self, sink: &dyn HostRenderSink) {
        if self.push_levels(sink) { return; }
        tracing::warn!("菜单顶层推不出帧，收起菜单");
        if let Some(m) = &mut self.menu { m.hide(); }
        let _ = self.events.send(UiEvent::MenuClose);
        self.push_levels(sink);
    }

    fn push_levels(&mut self, sink: &dyn HostRenderSink) -> bool {
        let ppu = self.ppu;
        let mut top_ok = true;
        let frames = self.menu.as_ref().map(|m| m.level_frames()).unwrap_or_default();
        for k in 0..LEVELS {
            let kind = OVERLAY_KIND_MENU + k as u32;
            match frames.get(k) {
                Some(f) if self.pushed[k].as_ref() == Some(&f.key) => {}
                Some(f) => {
                    let (x, y, w, h) = f.geom;
                    let bytes = (w * h * 4) as usize;
                    if f.buf.len() < bytes || bytes > MAX_SHARED_RENDER_SIZE - SharedRenderHeader::SIZE {
                        top_ok &= k != 0;
                        continue;
                    }
                    let Some(shm) = ensure_shm(&mut self.shms[k], &self.suffix, kind, self.create_shm) else {
                        top_ok &= k != 0;
                        continue;
                    };
                    let seq = shm.write_frame(0, 0, w, h, &f.buf[..bytes]);
                    let mut flags = SharedRenderHeader::FLAG_VISIBLE | SharedRenderHeader::FLAG_CONTENT_READY;
                    if f.software_shadow { flags |= SharedRenderHeader::FLAG_SOFTWARE_SHADOW; }
                    let (hx, hy) = ((x as f32 / ppu).round() as i32, (y as f32 / ppu).round() as i32);
                    sink.push_frame(&encode_overlay_frame(&OverlayFrameMeta {
                        kind, seq, width: w, height: h, flags, place: OVERLAY_PLACE_EXACT,
                        x: hx, y: hy, alt_x: hx, alt_y: hy, content_w: w, content_h: h, scale: ppu,
                        ..Default::default()
                    }));
                    self.pushed[k] = Some(f.key.clone());
                }
                None if self.pushed[k].take().is_some() => {
                    let seq = self.shms[k].as_mut().map_or(0, |s| s.write_hidden());
                    sink.push_frame(&encode_overlay_frame(&OverlayFrameMeta { kind, seq, ..Default::default() }));
                }
                None => {}
            }
        }
        top_ok
    }
}

fn ensure_shm<'a>(slot: &'a mut Option<PosixSharedMemory>, suffix: &str, kind: u32, create: CreateShm) -> Option<&'a mut PosixSharedMemory> {
    if slot.is_none() {
        let name = wind_bridge::endpoint::overlay_shm_name(suffix, kind)?;
        *slot = create(&name, MAX_SHARED_RENDER_SIZE).map_err(|e| tracing::warn!("create menu SHM {name} failed: {e}")).ok();
    }
    slot.as_mut()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixtures::{CapSink, drain_event_debug, sample_menu_items};
    use std::sync::mpsc::Receiver;

    fn mk_host() -> (MenuHost, Receiver<UiEvent>, CapSink) {
        let (tx, rx) = std::sync::mpsc::channel();
        let suffix = format!("_tm{}_{:?}", std::process::id(), std::thread::current().id()).replace(['(', ')', ' '], "").replace("ThreadId", "");
        let mut h = MenuHost::new(tx, suffix);
        h.set_work_area_scaled((0, 0, 1280, 800), 1.0, 1.0);
        set_host_menu_scale(Some(1.0));
        (h, rx, CapSink::new())
    }

    #[test]
    fn menu_host_scale_clamp_hover_click_keys_and_recovery() {
        let (mut h2, _, c2) = mk_host();
        h2.set_work_area_scaled((0, 0, 640, 400), 2.0, 2.0);
        h2.show(&c2, sample_menu_items(), MenuAnchor::at_point(50, 100));
        let f2 = c2.take_overlay_headers();
        assert_eq!((f2.len(), f2[0].1, f2[0].2, f2[0].3), (1, true, 50, 100));

        let (mut h, rx, cap) = mk_host();
        h.show(&cap, sample_menu_items(), MenuAnchor::at_point(50, 100));
        assert!(f2[0].4 > cap.take_overlay_headers()[0].4);
        set_host_menu_scale(None);
        h.hide(&cap);
        assert_eq!(drain_event_debug(&rx), vec!["MenuClose"]);
        assert_eq!(cap.take_overlay_headers()[0].1, false);
        h.hide(&cap);
        assert!(cap.take_overlay_headers().is_empty());

        // Clamp near bottom-right, hover submenu, click leaf, keyboard nav & Esc.
        h.show(&cap, sample_menu_items(), MenuAnchor::at_point(1270, 790));
        let (_, _, x, y, w, hh) = cap.take_overlay_headers()[0];
        assert!(x + w as i32 <= 1280 && y + hh as i32 <= 800);
        h.hide(&cap); cap.take_overlay_headers(); drain_event_debug(&rx);

        h.show(&cap, sample_menu_items(), MenuAnchor::at_point(100, 100));
        let (_, _, x, y, w, hh) = cap.take_overlay_headers()[0];
        let row = |y: i32, hh: u32, i: i32| y + 4 + (hh as i32 - 8) * (2 * i + 1) / 4;
        h.pointer(&cap, MenuPointerEvent::Move, x + 20, row(y, hh, 0));
        assert_eq!(cap.take_overlay_headers().len(), 1);
        h.pointer(&cap, MenuPointerEvent::Move, x + 20, row(y, hh, 0));
        assert!(cap.take_overlay_headers().is_empty());
        h.pointer(&cap, MenuPointerEvent::Move, x + 20, row(y, hh, 1));
        let sub = cap.take_overlay_headers().into_iter().find(|t| t.0 == OVERLAY_KIND_MENU + 1).unwrap();
        assert!(sub.1 && sub.2 >= x + w as i32 - 10);
        h.pointer(&cap, MenuPointerEvent::LeftPress, x + 20, row(y, hh, 0));
        assert!(drain_event_debug(&rx).iter().any(|e| e.contains("ToggleS2t")));
        assert!(cap.take_overlay_headers().iter().any(|t| !t.1));

        // Self-heal on invisible input & SHM failure + sentinel anchor + extreme coords.
        h.key(&cap, 0x28);
        assert_eq!(drain_event_debug(&rx), vec!["MenuClose"]);
        h.pointer(&cap, MenuPointerEvent::Move, 300, 400);
        drain_event_debug(&rx);
        h.show(&cap, sample_menu_items(), MenuAnchor::at_point(i32::MIN, i32::MIN));
        let sent = cap.take_overlay_headers();
        assert_eq!((sent[0].2, sent[0].3), (300, 400));
        h.shms[0] = None;
        h.create_shm = |_, _| Err(std::io::Error::other("fail"));
        h.key(&cap, 0x28);
        assert_eq!(drain_event_debug(&rx), vec!["MenuClose"]);
        assert_eq!(cap.take_overlay_headers().iter().map(|t| (t.0, t.1)).collect::<Vec<_>>(), vec![(OVERLAY_KIND_MENU, false)]);

        const L: i32 = 1 << 24;
        let (mut hx, _, capx) = mk_host();
        hx.set_work_area(-L, -L, L, L);
        hx.show(&capx, sample_menu_items(), MenuAnchor::at_point(L, -L));
        hx.key(&capx, 0x28); hx.key(&capx, 0x28); hx.key(&capx, 0x27);
        hx.pointer(&capx, MenuPointerEvent::OtherPress, L, L);
        assert!(!capx.take_overlay_headers().is_empty());
    }
}
