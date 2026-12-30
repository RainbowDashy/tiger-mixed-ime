//! HostRender（Windows）带内自绘菜单：主菜单 / 候选右键菜单。
#![cfg_attr(not(windows), allow(dead_code))]

use wind_ipc::protocol::{HOST_MENU_LEVELS, HOST_WINDOW_MENU};

use crate::manager::{MenuAnchor, MenuItemSpec, UiEvent};
use crate::popup_menu::{LevelKey, PopupMenu};

pub(crate) struct BandFrame<'a> {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub bgra: &'a [u8],
    pub software_shadow: bool,
}

pub(crate) trait BandPresenter {
    fn has_target(&self) -> bool;
    fn present(&self, kind: u32, frame: &BandFrame) -> anyhow::Result<()>;
    fn hide(&self, kind: u32);
}

#[cfg(windows)]
impl BandPresenter for wind_bridge::host_render_windows::HostRenderManager {
    fn has_target(&self) -> bool { self.active_target().is_some() }

    fn present(&self, kind: u32, f: &BandFrame) -> anyhow::Result<()> {
        use wind_bridge::shared_render_frame::FrameParams;
        let target = self.active_target().ok_or_else(|| anyhow::anyhow!("没有带内目标"))?;
        let params = FrameParams {
            sequence: 0, x: f.x, y: f.y, width: f.width, height: f.height, bgra: f.bgra,
            rects: &[], rendered_hover_index: -1, target_instance_id: 0,
            software_shadow: f.software_shadow, pass: None,
        };
        self.write_frame_for_kind(kind, &target, &params)
    }

    fn hide(&self, kind: u32) { self.hide_kind(kind); }
}

pub(crate) struct HostMenu {
    menu: PopupMenu,
    pushed: Vec<Option<LevelKey>>,
}

impl HostMenu {
    pub(crate) fn new(events: std::sync::mpsc::Sender<UiEvent>) -> Option<Self> {
        PopupMenu::new_host(events)
            .map_err(|e| tracing::warn!("带内菜单渲染器创建失败: {e}"))
            .ok()
            .map(|menu| Self { menu, pushed: vec![None; HOST_MENU_LEVELS] })
    }

    pub(crate) fn is_visible(&self) -> bool { self.menu.is_visible() }

    pub(crate) fn set_theme(&mut self, p: &dyn BandPresenter, t: &wind_theme::Resolved) {
        self.menu.set_theme(t);
        self.menu.repaint();
        self.sync(p);
    }

    pub(crate) fn show(&mut self, p: &dyn BandPresenter, items: Vec<MenuItemSpec>, anchor: MenuAnchor) -> bool {
        if items.is_empty() || !p.has_target() { return false; }
        self.menu.show(items, anchor);
        if !self.menu.is_visible() { return false; }
        if self.sync(p) { return true; }
        tracing::warn!("带内菜单顶层写帧失败，回退本地菜单");
        self.menu.hide();
        self.sync(p);
        false
    }

    pub(crate) fn key(&mut self, p: &dyn BandPresenter, vk: u32) {
        self.menu.on_key(vk);
        self.sync(p);
    }

    pub(crate) fn tick(&mut self, p: &dyn BandPresenter) {
        self.menu.tick();
        self.sync(p);
    }

    pub(crate) fn next_deadline(&self, now: std::time::Instant) -> Option<std::time::Instant> {
        self.menu.next_deadline(now)
    }

    pub(crate) fn hide(&mut self, p: &dyn BandPresenter) -> bool {
        let was_visible = self.menu.is_visible();
        self.menu.hide();
        self.sync(p);
        was_visible
    }

    fn sync(&mut self, p: &dyn BandPresenter) -> bool {
        let frames = self.menu.level_frames();
        let mut top_ok = true;
        for (k, pushed) in self.pushed.iter_mut().enumerate() {
            let kind = HOST_WINDOW_MENU + k as u32;
            match frames.get(k) {
                Some(f) if pushed.as_ref() == Some(&f.key) => {}
                Some(f) => {
                    let (x, y, w, h) = f.geom;
                    let bytes = (w as usize) * (h as usize) * 4;
                    if bytes == 0 || f.buf.len() < bytes {
                        top_ok &= k != 0;
                        continue;
                    }
                    let bf = BandFrame { x, y, width: w, height: h, bgra: &f.buf[..bytes], software_shadow: f.software_shadow };
                    match p.present(kind, &bf) {
                        Ok(()) => *pushed = Some(f.key.clone()),
                        Err(e) => { tracing::warn!("带内菜单第 {k} 级写帧失败: {e:#}"); top_ok &= k != 0; }
                    }
                }
                None => if pushed.take().is_some() { p.hide(kind); },
            }
        }
        top_ok
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixtures::sample_menu_items;
    use std::cell::RefCell;

    type FrameRecord = (u32, i32, i32, u32, u32);

    struct Mock {
        target: bool,
        fail_kind: Option<u32>,
        frames: RefCell<Vec<FrameRecord>>,
        hidden: RefCell<Vec<u32>>,
    }
    impl Mock {
        fn new() -> Self { Self { target: true, fail_kind: None, frames: RefCell::new(Vec::new()), hidden: RefCell::new(Vec::new()) } }
    }
    impl BandPresenter for Mock {
        fn has_target(&self) -> bool { self.target }
        fn present(&self, kind: u32, f: &BandFrame) -> anyhow::Result<()> {
            if self.fail_kind == Some(kind) { anyhow::bail!("injected"); }
            self.frames.borrow_mut().push((kind, f.x, f.y, f.width, f.height));
            Ok(())
        }
        fn hide(&self, kind: u32) { self.hidden.borrow_mut().push(kind); }
    }

    #[test]
    fn band_menu_show_submenu_dedup_and_failures() {
        let mk = || HostMenu::new(std::sync::mpsc::channel().0).unwrap();
        let (mut h, p) = (mk(), Mock::new());
        assert!(h.show(&p, sample_menu_items(), MenuAnchor::at_point(100, 200)));
        assert_eq!(p.frames.borrow().len(), 1);
        assert_eq!((p.frames.borrow()[0].0, p.frames.borrow()[0].1, p.frames.borrow()[0].2), (HOST_WINDOW_MENU, 100, 200));
        h.tick(&p);
        assert_eq!(p.frames.borrow().len(), 1);
        h.key(&p, 0x28); h.key(&p, 0x28); h.key(&p, 0x27);
        assert!(p.frames.borrow().iter().any(|f| f.0 == HOST_WINDOW_MENU + 1));
        h.key(&p, 0x25);
        assert_eq!(*p.hidden.borrow(), vec![HOST_WINDOW_MENU + 1]);
        assert!(h.hide(&p) && !h.hide(&p));

        let mut p_no = Mock::new();
        p_no.target = false;
        assert!(!h.show(&p_no, sample_menu_items(), MenuAnchor::at_point(10, 10)) && !h.is_visible());

        let mut p_fail0 = Mock::new();
        p_fail0.fail_kind = Some(HOST_WINDOW_MENU);
        assert!(!h.show(&p_fail0, sample_menu_items(), MenuAnchor::at_point(10, 10)) && !h.is_visible());

        let mut p_fail1 = Mock::new();
        p_fail1.fail_kind = Some(HOST_WINDOW_MENU + 1);
        assert!(h.show(&p_fail1, sample_menu_items(), MenuAnchor::at_point(100, 100)));
        h.key(&p_fail1, 0x28); h.key(&p_fail1, 0x28); h.key(&p_fail1, 0x27);
        assert!(h.is_visible());
    }
}
