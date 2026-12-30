//! 外部宿主（Linux Fcitx5 addon / macOS `.app`）的光栅浮层：Toast。
//!
//! 宿主不排字，Toast 与候选窗同构——在服务进程按主题光栅化，像素写进 SHM 段，
//! 再推一帧 `CMD_OVERLAY_FRAME` 通知。宿主坐标单位在 Linux 是像素、macOS 是点，见 [`px_per_unit`]。

use wind_bridge::HostRenderSink;
use wind_bridge::shared_memory_posix::PosixSharedMemory;
use wind_ipc::codec::{OverlayFrameMeta, encode_overlay_frame};
use wind_ipc::protocol::overlay::*;
use wind_ipc::protocol::{MAX_SHARED_RENDER_SIZE, SharedRenderHeader};
use wind_ui_types::{ToastKind, ToastPosition};

use crate::toast::Toast;

/// 浮层落位（锚点 + 留白）。语义见 `protocol::overlay::OVERLAY_PLACE_ANCHOR`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Place {
    Anchor { anchor: u32, margin: i32 },
}

/// 宿主坐标单位对应多少位图像素。Linux 宿主是 1.0；macOS 宿主坐标是点，位图是 `scale` 倍像素。
pub(crate) fn px_per_unit(scale: f32) -> f32 {
    px_per_unit_for(scale, cfg!(target_os = "macos"))
}

fn px_per_unit_for(scale: f32, host_uses_points: bool) -> f32 {
    if host_uses_points {
        scale.max(1.0)
    } else {
        1.0
    }
}

/// 位图像素长度 → 宿主坐标单位（四舍五入）。
pub(crate) fn to_host(px: f32, scale: f32) -> i32 {
    (px / px_per_unit(scale)).round() as i32
}

/// Toast 浮层的一帧：位图 + 内容盒 + 落位规则。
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
        if self.software_shadow {
            flags |= SharedRenderHeader::FLAG_SOFTWARE_SHADOW;
        }
        let Place::Anchor { anchor, margin } = self.place;
        OverlayFrameMeta {
            kind,
            seq,
            width: self.width,
            height: self.height,
            flags,
            place: OVERLAY_PLACE_ANCHOR,
            anchor,
            margin,
            content_x: self.content_x as i32,
            content_y: self.content_y as i32,
            content_w: self.content_w,
            content_h: self.content_h,
            duration_ms,
            scale: self.scale,
            ..Default::default()
        }
    }
}

/// Toast 位置 → wire 锚点（Windows `toast::place_on_work_area` 的七个位置）。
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

/// 建某一层的 SHM 段（段名见 `endpoint::overlay_shm_name`）。
pub(crate) fn create_layer_shm(suffix: &str, kind: u32) -> Option<PosixSharedMemory> {
    let name = wind_bridge::endpoint::overlay_shm_name(suffix, kind)?;
    PosixSharedMemory::create(&name, MAX_SHARED_RENDER_SIZE)
        .map_err(|e| tracing::warn!("create overlay SHM {name} failed: {e}"))
        .ok()
}

/// Toast 浮层的 SHM 段与显示态。
pub(crate) struct OverlayShms {
    suffix: String,
    toast_shm: Option<PosixSharedMemory>,
    toast_shown: bool,
}

impl OverlayShms {
    pub(crate) fn new(suffix: String) -> Self {
        Self {
            suffix,
            toast_shm: None,
            toast_shown: false,
        }
    }

    pub(crate) fn show_toast(
        &mut self,
        sink: &dyn HostRenderSink,
        ov: &Overlay,
        duration_ms: i32,
    ) {
        if ov.buf.len() > MAX_SHARED_RENDER_SIZE - SharedRenderHeader::SIZE {
            tracing::warn!("浮层 toast 位图过大 {}x{}，丢弃", ov.width, ov.height);
            return;
        }
        if self.toast_shm.is_none() {
            self.toast_shm = create_layer_shm(&self.suffix, OVERLAY_KIND_TOAST);
        }
        let Some(shm) = self.toast_shm.as_mut() else {
            return;
        };
        let seq = shm.write_frame(0, 0, ov.width, ov.height, &ov.buf);
        sink.push_frame(&encode_overlay_frame(&ov.meta(
            OVERLAY_KIND_TOAST,
            seq,
            duration_ms,
        )));
        self.toast_shown = true;
    }

    pub(crate) fn hide_toast(&mut self, sink: &dyn HostRenderSink) {
        if !self.toast_shown {
            return;
        }
        self.toast_shown = false;
        let seq = self
            .toast_shm
            .as_mut()
            .map(|s| s.write_hidden())
            .unwrap_or(0);
        sink.push_frame(&encode_overlay_frame(&OverlayFrameMeta {
            kind: OVERLAY_KIND_TOAST,
            seq,
            ..Default::default()
        }));
    }
}

/// Toast 渲染器 + SHM。
pub(crate) struct Overlays {
    shms: OverlayShms,
    toast: Option<Toast>,
}

impl Overlays {
    pub(crate) fn new(suffix: String) -> Self {
        let toast = Toast::new()
            .map_err(|e| tracing::warn!("Toast 渲染器创建失败: {e}"))
            .ok();
        Self {
            shms: OverlayShms::new(suffix),
            toast,
        }
    }

    pub(crate) fn set_theme(&mut self, t: &wind_theme::Resolved) {
        if let Some(toast) = &mut self.toast {
            toast.set_theme(t);
        }
    }

    pub(crate) fn show_toast(
        &mut self,
        sink: &dyn HostRenderSink,
        text: &str,
        position: ToastPosition,
        kind: ToastKind,
        duration_ms: i32,
        accent: Option<[u8; 4]>,
    ) {
        let ov = self
            .toast
            .as_mut()
            .and_then(|t| t.render_overlay(text, position, kind, accent));
        match ov {
            Some(ov) => self.shms.show_toast(sink, &ov, duration_ms.max(1)),
            None => self.shms.hide_toast(sink),
        }
    }
}

#[cfg(test)]
#[path = "overlay_host_tests.rs"]
mod tests;
