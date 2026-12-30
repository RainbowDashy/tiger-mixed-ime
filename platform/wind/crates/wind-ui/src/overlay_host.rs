//! 外部宿主（macOS `.app`）的光栅浮层（Toast → SHM + `CMD_OVERLAY_FRAME`）。

use wind_bridge::HostRenderSink;
use wind_bridge::shared_memory_posix::PosixSharedMemory;
use wind_ipc::codec::{OverlayFrameMeta, encode_overlay_frame};
use wind_ipc::protocol::overlay::*;
use wind_ipc::protocol::{MAX_SHARED_RENDER_SIZE, SharedRenderHeader};
use wind_ui_types::{ToastKind, ToastPosition};

use crate::toast::Toast;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Place {
    Anchor { anchor: u32, margin: i32 },
}

pub(crate) fn px_per_unit(scale: f32) -> f32 {
    if cfg!(target_os = "macos") { scale.max(1.0) } else { 1.0 }
}

pub(crate) fn to_host(px: f32, scale: f32) -> i32 {
    (px / px_per_unit(scale)).round() as i32
}

pub(crate) struct Overlay {
    pub buf: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub content_x: u32,
    pub content_y: u32,
    pub content_w: u32,
    pub content_h: u32,
    pub software_shadow: bool,
    pub place: Place,
    pub scale: f32,
}

impl Overlay {
    fn meta(&self, kind: u32, seq: u32, duration_ms: i32) -> OverlayFrameMeta {
        let mut flags = SharedRenderHeader::FLAG_VISIBLE | SharedRenderHeader::FLAG_CONTENT_READY;
        if self.software_shadow { flags |= SharedRenderHeader::FLAG_SOFTWARE_SHADOW; }
        let Place::Anchor { anchor, margin } = self.place;
        OverlayFrameMeta {
            kind, seq, width: self.width, height: self.height, flags,
            place: OVERLAY_PLACE_ANCHOR, anchor, margin,
            content_x: self.content_x as i32, content_y: self.content_y as i32,
            content_w: self.content_w, content_h: self.content_h, duration_ms, scale: self.scale,
            ..Default::default()
        }
    }
}

pub(crate) fn toast_anchor_code(p: ToastPosition) -> u32 {
    match p {
        ToastPosition::Center => OVERLAY_ANCHOR_CENTER,
        ToastPosition::TopCenter => OVERLAY_ANCHOR_TOP_CENTER,
        ToastPosition::BottomCenter => OVERLAY_ANCHOR_BOTTOM_CENTER,
        ToastPosition::TopLeft => OVERLAY_ANCHOR_TOP_LEFT,
        ToastPosition::TopRight => OVERLAY_ANCHOR_TOP_RIGHT,
        ToastPosition::BottomLeft => OVERLAY_ANCHOR_BOTTOM_LEFT,
        ToastPosition::BottomRight => OVERLAY_ANCHOR_BOTTOM_RIGHT,
    }
}

pub(crate) struct OverlayShms {
    suffix: String,
    toast_shm: Option<PosixSharedMemory>,
    toast_shown: bool,
}

impl OverlayShms {
    pub(crate) fn new(suffix: String) -> Self { Self { suffix, toast_shm: None, toast_shown: false } }

    pub(crate) fn show_toast(&mut self, sink: &dyn HostRenderSink, ov: &Overlay, duration_ms: i32) {
        if ov.buf.len() > MAX_SHARED_RENDER_SIZE - SharedRenderHeader::SIZE { return; }
        if self.toast_shm.is_none() {
            self.toast_shm = wind_bridge::endpoint::overlay_shm_name(&self.suffix, OVERLAY_KIND_TOAST)
                .and_then(|name| PosixSharedMemory::create(&name, MAX_SHARED_RENDER_SIZE).map_err(|e| tracing::warn!("create overlay SHM {name}: {e}")).ok());
        }
        let Some(shm) = self.toast_shm.as_mut() else { return };
        let seq = shm.write_frame(0, 0, ov.width, ov.height, &ov.buf);
        sink.push_frame(&encode_overlay_frame(&ov.meta(OVERLAY_KIND_TOAST, seq, duration_ms)));
        self.toast_shown = true;
    }

    pub(crate) fn hide_toast(&mut self, sink: &dyn HostRenderSink) {
        if !self.toast_shown { return; }
        self.toast_shown = false;
        let seq = self.toast_shm.as_mut().map_or(0, |s| s.write_hidden());
        sink.push_frame(&encode_overlay_frame(&OverlayFrameMeta { kind: OVERLAY_KIND_TOAST, seq, ..Default::default() }));
    }
}

pub(crate) struct Overlays {
    shms: OverlayShms,
    toast: Option<Toast>,
}

impl Overlays {
    pub(crate) fn new(suffix: String) -> Self {
        Self {
            shms: OverlayShms::new(suffix),
            toast: Toast::new().map_err(|e| tracing::warn!("Toast 渲染器创建失败: {e}")).ok(),
        }
    }

    pub(crate) fn set_theme(&mut self, t: &wind_theme::Resolved) {
        if let Some(toast) = &mut self.toast { toast.set_theme(t); }
    }

    pub(crate) fn show_toast(&mut self, sink: &dyn HostRenderSink, text: &str, position: ToastPosition, kind: ToastKind, duration_ms: i32, accent: Option<[u8; 4]>) {
        match self.toast.as_mut().and_then(|t| t.render_overlay(text, position, kind, accent)) {
            Some(ov) => self.shms.show_toast(sink, &ov, duration_ms.max(1)),
            None => self.shms.hide_toast(sink),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixtures::CapSink;

    #[test]
    fn anchors_and_toast_shm_lifecycle() {
        let mut codes: Vec<u32> = [
            ToastPosition::Center, ToastPosition::TopCenter, ToastPosition::BottomCenter,
            ToastPosition::TopLeft, ToastPosition::TopRight, ToastPosition::BottomLeft, ToastPosition::BottomRight,
        ].iter().map(|p| toast_anchor_code(*p)).collect();
        codes.sort(); codes.dedup();
        assert_eq!(codes.len(), 7);

        let cap = CapSink::new();
        let mut shms = OverlayShms::new(format!("_t{}", std::process::id()));
        shms.hide_toast(&cap);
        assert!(cap.0.lock().unwrap().is_empty());
        let ov = Overlay {
            buf: vec![255; 32], width: 4, height: 2, content_x: 0, content_y: 0, content_w: 4, content_h: 2,
            software_shadow: false, place: Place::Anchor { anchor: OVERLAY_ANCHOR_CENTER, margin: 16 }, scale: 1.0,
        };
        shms.show_toast(&cap, &ov, 1200);
        shms.hide_toast(&cap);
        let frames = cap.0.lock().unwrap().clone();
        let u = |f: &[u8], o: usize| u32::from_le_bytes(f[8 + o..12 + o].try_into().unwrap());
        assert_eq!(frames.len(), 2);
        assert!(u(&frames[0], 0) == OVERLAY_KIND_TOAST && u(&frames[0], 16) & SharedRenderHeader::FLAG_VISIBLE != 0);
        assert!(u(&frames[1], 16) & SharedRenderHeader::FLAG_VISIBLE == 0 && u(&frames[1], 4) > u(&frames[0], 4));
    }
}
