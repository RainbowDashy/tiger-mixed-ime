//! Toast 通知窗口
//!
//! 一次性通知（方案切换/词库就绪/错误等）：独立 layered 窗口，按屏幕位置摆放，
//! 类型区分配色，约数秒后由 UI 循环自动隐藏。尺寸跟随主题（theme.views.toast）。

use crate::text::dwrite::TextRenderer;
use crate::view::{Align, Edges, Layout, View};
use crate::window::LayeredWindow;

/// 位置/类型枚举已下沉至 wind-ui-types；再导出保持 `wind_ui::toast::*` 原路径成立。
pub use wind_ui_types::{ToastKind, ToastPosition};

/// 左侧强调条颜色（RGBA）。
fn accent(kind: ToastKind) -> [u8; 4] {
    match kind {
        ToastKind::Info => [64, 158, 255, 255],
        ToastKind::Success => [82, 196, 110, 255],
        ToastKind::Error => [245, 108, 108, 255],
    }
}

/// Toast 通知窗口
pub struct Toast {
    window: LayeredWindow,
    renderer: TextRenderer,
    scale: f32,
    bg: [u8; 4],
    fg: [u8; 4],
    shadow: Option<crate::view::SoftShadow>,
    radius: Option<f32>,
    /// 主题配的边框（色, 宽 dp）。None=未配，回退按提示等级取色的内置默认。
    border: Option<([u8; 4], Option<f32>)>,
    theme: Option<wind_theme::Resolved>,
    /// 基准字号（逻辑像素）：跟随主题 behavior.font_size（+ toast 节点偏移）。
    base_logical: f32,
}

impl Toast {
    const DEFAULT_FONT_PX: f32 = 15.0;

    pub fn new() -> Result<Self, String> {
        let scale = crate::dpi::scale_for_point(0, 0);
        let window = LayeredWindow::create(None, 240, 60, "WindInputToast")?;
        let renderer = TextRenderer::new("Microsoft YaHei UI", Self::DEFAULT_FONT_PX * scale)?;
        Ok(Self {
            window,
            renderer,
            scale,
            bg: [44, 44, 48, 240],
            fg: [240, 240, 245, 255],
            shadow: None,
            radius: None,
            border: None,
            theme: None,
            base_logical: Self::DEFAULT_FONT_PX,
        })
    }

    /// 应用主题（toast 底色/文字色/边框/阴影；尺寸跟随主题）。
    pub fn set_theme(&mut self, theme: &wind_theme::Resolved) {
        self.theme = Some(theme.clone());
        self.bg = theme.color("toast_bg", self.bg);
        self.fg = theme.color("toast_text", self.fg);
        let node_off = theme
            .views
            .toast
            .as_ref()
            .map(|n| n.font_size)
            .unwrap_or(0.0);
        self.base_logical = (theme.behavior.font_size as f32 + node_off).max(8.0);
        self.renderer.set_base_size(self.base_logical * self.scale);
        if let Some(node) = &theme.views.toast {
            let s = self.scale;
            self.shadow = crate::view::SoftShadow::build(
                node.shadow_offset_x,
                node.shadow_offset_y,
                node.shadow_blur,
                node.shadow_spread,
                node.shadow_spread_offset_x,
                node.shadow_spread_offset_y,
                node.shadow_color,
                s,
            );
            self.radius = node.border_radius.map(|d| d.resolve(s, 0.0));
            if let Some(c) = node.bg_color {
                self.bg = c;
            }
            if let Some(c) = node.text_color {
                self.fg = c;
            }
            self.border = node
                .border_color
                .map(|c| (c, node.border_width.map(|d| d.resolve(s, 0.0))));
        } else {
            self.shadow = None;
            self.border = None;
            self.radius = None;
        }
    }

    /// 显示 toast：`pos` 决定屏幕位置，`kind` 决定强调色，`accent_override` 给了则压过 kind 与主题边框色。
    pub fn show(
        &mut self,
        text: &str,
        pos: ToastPosition,
        kind: ToastKind,
        accent_override: Option<[u8; 4]>,
    ) {
        if text.is_empty() {
            self.hide();
            return;
        }
        let (buf, w, h, cw, ch, ml, mt, _) = self.render_card(text, kind, accent_override);
        self.window.resize(w, h);
        self.window.buffer_mut()[..buf.len()].copy_from_slice(&buf);
        if let Err(e) = self.window.update() {
            tracing::warn!("Toast update failed: {}", e);
        }

        let (px, py) = place_on_work_area(pos, cw, ch, (12.0 * self.scale).round() as i32);
        self.window.show(px - ml as i32, py - mt as i32);
    }

    /// 外部宿主（macOS / Linux）：渲染位图 + 锚点，落位由宿主按工作区做。
    #[cfg(ext_presenter)]
    pub(crate) fn render_overlay(
        &mut self,
        text: &str,
        pos: ToastPosition,
        kind: ToastKind,
        accent_override: Option<[u8; 4]>,
    ) -> Option<crate::overlay_host::Overlay> {
        use crate::overlay_host as ol;
        if text.is_empty() {
            return None;
        }
        let (buf, w, h, cw, ch, ml, mt, has_shadow) = self.render_card(text, kind, accent_override);
        Some(ol::Overlay {
            buf,
            width: w,
            height: h,
            content_x: ml,
            content_y: mt,
            content_w: cw,
            content_h: ch,
            software_shadow: has_shadow,
            place: ol::Place::Anchor {
                anchor: ol::toast_anchor_code(pos),
                margin: ol::to_host(12.0 * self.scale, self.scale),
            },
            scale: self.scale,
        })
    }

    /// 渲染卡片到 BGRA Vec（离屏，不碰窗口）。返回 `(bgra, w, h, cw, ch, ml, mt, has_shadow)`。
    #[allow(clippy::type_complexity)]
    fn render_card(
        &mut self,
        text: &str,
        kind: ToastKind,
        accent_override: Option<[u8; 4]>,
    ) -> (Vec<u8>, u32, u32, u32, u32, u32, u32, bool) {
        self.ensure_scale();
        let s = self.scale;
        let label = View::leaf(text, self.fg).text_align(Align::Center);
        let (border_color, border_width) = match (accent_override, self.border) {
            (Some(c), b) => (c, b.and_then(|(_, w)| w).unwrap_or(2.0 * s).max(1.0)),
            (None, Some((c, w))) => (c, w.unwrap_or(2.0 * s).max(1.0)),
            (None, None) => (accent(kind), (2.0 * s).max(1.0)),
        };
        let mut card = View::container(Layout::Row)
            .cross(Align::Center)
            .bg(self.bg)
            .pad(Edges::xy(14.0 * s, 10.0 * s))
            .child(label)
            .border(border_color, border_width);
        card.corner_radius = self.radius.unwrap_or(6.0 * s);

        let (ml, mt, mr, mb) = self
            .shadow
            .as_ref()
            .map(|sh| sh.margins())
            .unwrap_or((0, 0, 0, 0));
        card.layout(ml as f32, mt as f32, &self.renderer);
        let (w_f, h_f) = card.measured_size();
        let cw = (w_f.ceil() as u32).max(48);
        let ch = (h_f.ceil() as u32).max(28);
        let w = cw + ml + mr;
        let h = ch + mt + mb;
        let mut buf = vec![0u8; (w * h * 4) as usize];
        if let Some(sh) = &self.shadow {
            sh.paint(
                &mut buf,
                w,
                h,
                ml as f32,
                mt as f32,
                cw as f32,
                ch as f32,
                card.corner_radius,
            );
        }
        card.paint(&mut buf, w, h, &self.renderer);
        (buf, w, h, cw, ch, ml, mt, self.shadow.is_some())
    }

    pub fn hide(&self) {
        self.window.hide();
    }

    fn ensure_scale(&mut self) {
        let sc = crate::dpi::scale_for_point(0, 0);
        if (sc - self.scale).abs() > 0.01 {
            self.scale = sc;
            self.renderer.set_base_size(self.base_logical * sc);
            if let Some(t) = self.theme.clone() {
                self.set_theme(&t);
            }
        }
    }
}

/// 按 `pos` 在光标所在显示器工作区内摆放内容盒，返回内容盒左上屏幕坐标。`margin` 为离边距。
#[cfg_attr(not(windows), allow(unused_variables))]
fn place_on_work_area(pos: ToastPosition, w: u32, h: u32, margin: i32) -> (i32, i32) {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::POINT;
        use windows::Win32::Graphics::Gdi::{
            GetMonitorInfoW, MONITOR_DEFAULTTOPRIMARY, MONITORINFO, MonitorFromPoint,
        };
        use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;
        unsafe {
            let mut cur = POINT::default();
            let _ = GetCursorPos(&mut cur);
            let mon = MonitorFromPoint(cur, MONITOR_DEFAULTTOPRIMARY);
            let mut mi = MONITORINFO {
                cbSize: std::mem::size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            if GetMonitorInfoW(mon, &mut mi).as_bool() {
                let wa = mi.rcWork;
                let (wi, hi) = (w as i32, h as i32);
                let cx = (wa.left + wa.right) / 2 - wi / 2;
                let cy = (wa.top + wa.bottom) / 2 - hi / 2;
                let left = wa.left + margin;
                let right = wa.right - wi - margin;
                let top = wa.top + margin;
                let bottom = wa.bottom - hi - margin;
                let (x, y) = match pos {
                    ToastPosition::Center => (cx, cy),
                    ToastPosition::TopCenter => (cx, top),
                    ToastPosition::BottomCenter => (cx, bottom),
                    ToastPosition::TopLeft => (left, top),
                    ToastPosition::TopRight => (right, top),
                    ToastPosition::BottomLeft => (left, bottom),
                    ToastPosition::BottomRight => (right, bottom),
                };
                return (x.max(wa.left), y.max(wa.top));
            }
        }
    }
    (0, 0)
}
