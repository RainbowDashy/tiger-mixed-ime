//! Toast 通知窗口（一次性浮层通知，尺寸与配色跟随主题）。

use crate::text::dwrite::TextRenderer;
use crate::view::{Align, Edges, Layout, View};
use crate::window::LayeredWindow;

pub use wind_ui_types::{ToastKind, ToastPosition};

fn accent(kind: ToastKind) -> [u8; 4] {
    match kind {
        ToastKind::Info => [64, 158, 255, 255],
        ToastKind::Success => [82, 196, 110, 255],
        ToastKind::Error => [245, 108, 108, 255],
    }
}

pub struct Toast {
    window: LayeredWindow,
    renderer: TextRenderer,
    scale: f32,
    bg: [u8; 4],
    fg: [u8; 4],
    shadow: Option<crate::view::SoftShadow>,
    radius: Option<f32>,
    border: Option<([u8; 4], Option<f32>)>,
    theme: Option<wind_theme::Resolved>,
    base_logical: f32,
}

impl Toast {
    const DEFAULT_FONT_PX: f32 = 15.0;

    pub fn new() -> Result<Self, String> {
        let scale = crate::dpi::scale_for_point(0, 0);
        Ok(Self {
            window: LayeredWindow::create(None, 240, 60, "WindInputToast")?,
            renderer: TextRenderer::new("Microsoft YaHei UI", Self::DEFAULT_FONT_PX * scale)?,
            scale, bg: [44, 44, 48, 240], fg: [240, 240, 245, 255],
            shadow: None, radius: None, border: None, theme: None, base_logical: Self::DEFAULT_FONT_PX,
        })
    }

    pub fn set_theme(&mut self, theme: &wind_theme::Resolved) {
        self.theme = Some(theme.clone());
        self.bg = theme.color("toast_bg", self.bg);
        self.fg = theme.color("toast_text", self.fg);
        let off = theme.views.toast.as_ref().map_or(0.0, |n| n.font_size);
        self.base_logical = (theme.behavior.font_size as f32 + off).max(8.0);
        self.renderer.set_base_size(self.base_logical * self.scale);
        if let Some(node) = &theme.views.toast {
            let s = self.scale;
            self.shadow = crate::view::SoftShadow::build(
                node.shadow_offset_x, node.shadow_offset_y, node.shadow_blur, node.shadow_spread,
                node.shadow_spread_offset_x, node.shadow_spread_offset_y, node.shadow_color, s,
            );
            self.radius = node.border_radius.map(|d| d.resolve(s, 0.0));
            if let Some(c) = node.bg_color { self.bg = c; }
            if let Some(c) = node.text_color { self.fg = c; }
            self.border = node.border_color.map(|c| (c, node.border_width.map(|d| d.resolve(s, 0.0))));
        } else {
            (self.shadow, self.border, self.radius) = (None, None, None);
        }
    }

    pub fn show(&mut self, text: &str, pos: ToastPosition, kind: ToastKind, accent_override: Option<[u8; 4]>) {
        if text.is_empty() { self.hide(); return; }
        let (buf, w, h, cw, ch, ml, mt, _) = self.render_card(text, kind, accent_override);
        self.window.resize(w, h);
        self.window.buffer_mut()[..buf.len()].copy_from_slice(&buf);
        if let Err(e) = self.window.update() { tracing::warn!("Toast update failed: {e}"); }
        let (px, py) = place_on_work_area(pos, cw, ch, (12.0 * self.scale).round() as i32);
        self.window.show(px - ml as i32, py - mt as i32);
    }

    #[cfg(ext_presenter)]
    pub(crate) fn render_overlay(&mut self, text: &str, pos: ToastPosition, kind: ToastKind, accent_override: Option<[u8; 4]>) -> Option<crate::overlay_host::Overlay> {
        use crate::overlay_host as ol;
        if text.is_empty() { return None; }
        let (buf, width, height, content_w, content_h, content_x, content_y, software_shadow) = self.render_card(text, kind, accent_override);
        Some(ol::Overlay {
            buf, width, height, content_x, content_y, content_w, content_h, software_shadow,
            place: ol::Place::Anchor { anchor: ol::toast_anchor_code(pos), margin: ol::to_host(12.0 * self.scale, self.scale) },
            scale: self.scale,
        })
    }

    #[allow(clippy::type_complexity)]
    fn render_card(&mut self, text: &str, kind: ToastKind, accent_override: Option<[u8; 4]>) -> (Vec<u8>, u32, u32, u32, u32, u32, u32, bool) {
        let sc = crate::dpi::scale_for_point(0, 0);
        if (sc - self.scale).abs() > 0.01 {
            self.scale = sc;
            self.renderer.set_base_size(self.base_logical * sc);
            if let Some(t) = self.theme.clone() { self.set_theme(&t); }
        }
        let s = self.scale;
        let (bc, bw) = match (accent_override, self.border) {
            (Some(c), b) => (c, b.and_then(|(_, w)| w).unwrap_or(2.0 * s).max(1.0)),
            (None, Some((c, w))) => (c, w.unwrap_or(2.0 * s).max(1.0)),
            (None, None) => (accent(kind), (2.0 * s).max(1.0)),
        };
        let mut card = View::container(Layout::Row)
            .cross(Align::Center).bg(self.bg).pad(Edges::xy(14.0 * s, 10.0 * s))
            .child(View::leaf(text, self.fg).text_align(Align::Center))
            .border(bc, bw).radius(self.radius.unwrap_or(6.0 * s));

        let (ml, mt, mr, mb) = self.shadow.as_ref().map_or((0, 0, 0, 0), |sh| sh.margins());
        card.layout(ml as f32, mt as f32, &self.renderer);
        let (w_f, h_f) = card.measured_size();
        let (cw, ch) = ((w_f.ceil() as u32).max(48), (h_f.ceil() as u32).max(28));
        let (w, h) = (cw + ml + mr, ch + mt + mb);
        let mut buf = vec![0u8; (w * h * 4) as usize];
        if let Some(sh) = &self.shadow {
            sh.paint(&mut buf, w, h, ml as f32, mt as f32, cw as f32, ch as f32, card.corner_radius);
        }
        card.paint(&mut buf, w, h, &self.renderer);
        (buf, w, h, cw, ch, ml, mt, self.shadow.is_some())
    }

    pub fn hide(&self) { self.window.hide(); }
}

#[cfg_attr(not(windows), allow(unused_variables))]
fn place_on_work_area(pos: ToastPosition, w: u32, h: u32, margin: i32) -> (i32, i32) {
    #[cfg(windows)]
    {
        use crate::sys::{GetCursorPos, POINT};
        let mut cur = POINT::default();
        unsafe { let _ = GetCursorPos(&mut cur); }
        if let Some((l, t, r, b)) = crate::sys::work_area_at(cur.x, cur.y) {
            let (wi, hi) = (w as i32, h as i32);
            let (cx, cy) = ((l + r) / 2 - wi / 2, (t + b) / 2 - hi / 2);
            let (x, y) = match pos {
                ToastPosition::Center => (cx, cy),
                ToastPosition::TopCenter => (cx, t + margin),
                ToastPosition::BottomCenter => (cx, b - hi - margin),
                ToastPosition::TopLeft => (l + margin, t + margin),
                ToastPosition::TopRight => (r - wi - margin, t + margin),
                ToastPosition::BottomLeft => (l + margin, b - hi - margin),
                ToastPosition::BottomRight => (r - wi - margin, b - hi - margin),
            };
            return (x.max(l), y.max(t));
        }
    }
    (0, 0)
}
