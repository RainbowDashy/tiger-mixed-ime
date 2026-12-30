//! 候选窗口：View 盒模型布局 + DirectWrite / CoreText / mock 文本 + Win32 Layered Window。

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

use crate::manager::{
    HOVER_PAGE_NEXT as TAG_PAGE_NEXT, HOVER_PAGE_PREV as TAG_PAGE_PREV, MenuAnchor, UiEvent,
};
use crate::sys::{
    GetCursorPos, GetWindowRect, HWND, HWND_TOPMOST, IDC_ARROW, IDC_SIZEALL, LPARAM, LRESULT,
    LoadCursorW, POINT, RECT, ReleaseCapture, SWP_NOACTIVATE, SWP_NOSIZE, SWP_NOZORDER, SetCapture,
    SetCursor, SetWindowPos, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_MOUSEWHEEL,
    WM_RBUTTONDOWN, WM_SETCURSOR, WPARAM, clamp_content_to_monitor,
};
use crate::text::dwrite::TextRenderer;
use crate::text::font_resolve::resolve_font_name;
use crate::view::Rect;
use crate::window::{LayeredWindow, WindowMouse};
use wind_scene::candidate as scene;
use scene::{CandidateScene, CandidateSceneInput, CandidateSceneOptions};

pub const DEFAULT_FONT_FAMILY: &str = "Microsoft YaHei UI";
pub use wind_ui_types::CandidateItem;

#[cfg_attr(not(windows), allow(dead_code))]
fn plan_present(prev: Option<(i32, i32, u32, u32)>, want: (i32, i32, u32, u32), same_pixels: bool) -> (bool, bool) {
    match prev {
        None => (true, true),
        Some(p) => (!same_pixels || (p.2, p.3) != (want.2, want.3), p != want),
    }
}

#[cfg(any(windows, ext_presenter))]
pub struct RenderedFrame {
    pub screen_x: i32,
    pub screen_y: i32,
    pub width: u32,
    pub height: u32,
    pub scale: f32,
    pub software_shadow: bool,
    #[cfg(ext_presenter)]
    pub absolute_pos: bool,
    pub hit_rects: Vec<(i32, Rect)>,
    pub buf: Vec<u8>,
    #[cfg(ext_presenter)]
    pub content_offset: (i32, i32),
    #[cfg(ext_presenter)]
    pub above_pos: (i32, i32),
    #[cfg(ext_presenter)]
    pub place_box: (i32, i32, i32, i32),
}

pub struct CandidateWindowConfig {
    pub font_size: f32,
    pub per_page: usize,
    pub bg_color: [u8; 4],
    pub text_color: [u8; 4],
    pub highlight_color: [u8; 4],
    pub border_color: [u8; 4],
    pub selected_bg: [u8; 4],
    pub hover_bg: [u8; 4],
    pub padding_x: f32,
    pub padding_y: f32,
    pub item_spacing: f32,
}

impl Default for CandidateWindowConfig {
    fn default() -> Self {
        let s = crate::dpi::scale_for_point(0, 0);
        Self {
            font_size: 24.0 * s,
            per_page: 5,
            bg_color: [255, 255, 255, 245],
            text_color: [51, 51, 51, 255],
            highlight_color: [0, 120, 215, 255],
            border_color: [200, 200, 200, 200],
            selected_bg: [230, 240, 255, 255],
            hover_bg: [238, 242, 247, 255],
            padding_x: 12.0 * s,
            padding_y: 8.0 * s,
            item_spacing: 4.0 * s,
        }
    }
}

pub struct CandidateWindow {
    window: LayeredWindow,
    #[allow(dead_code)]
    config: CandidateWindowConfig,
    candidates: Vec<CandidateItem>,
    preedit: String,
    preedit_caret: usize,
    preedit_view: Option<wind_ui_types::PreeditView>,
    mode_label: String,
    selected: usize,
    hover: i32,
    page: usize,
    total_pages: usize,
    visible: bool,
    pixel_release: crate::window::HiddenRelease,
    x: i32,
    y: i32,
    caret_height: i32,
    caret_valid: bool,
    last_content_pos: Option<(i32, i32)>,
    #[cfg(windows)]
    presented: Option<(i32, i32, u32, u32)>,
    #[cfg(not(windows))]
    last_present_ok: bool,
    text_renderer: TextRenderer,
    hit_rects: Vec<(i32, Rect)>,
    mouse: Rc<RefCell<CandidateMouse>>,
    window_at: fn(HWND, i32, i32) -> bool,
    theme: wind_theme::Resolved,
    theme_source: wind_theme::Resolved,
    screen_extent: Option<(u32, u32)>,
    scene: CandidateScene,
    scene_opts: CandidateSceneOptions,
    base_font_logical: f32,
    scale: f32,
    vertical: bool,
    preedit_embedded: bool,
    placed_above: bool,
    events: Sender<UiEvent>,
    reported_flip: bool,
    fixed_pos: Option<(i32, i32)>,
}

impl CandidateWindow {
    pub fn new(config: CandidateWindowConfig, events: Sender<UiEvent>) -> Result<Self, String> {
        let window = LayeredWindow::create(None, 400, 200, "WindInputCandidate")?;
        let text_renderer = TextRenderer::new(DEFAULT_FONT_FAMILY, config.font_size)?;
        let self_events = events.clone();
        let mouse = Rc::new(RefCell::new(CandidateMouse {
            hit_rects: Vec::new(),
            events,
            last_hover: -1,
            last_cursor: (i32::MIN, i32::MIN),
            engaged: false,
            engage_at: None,
            pending_raw: -1,
            engage_delay_ms: 60,
            hwnd: window.hwnd(),
            dragging: false,
            pressed: None,
            drag_anchor: (0, 0),
            drag_origin: (0, 0),
            drag_pin: None,
            drag_pin_margin: (0, 0),
            margin: (0, 0, 0, 0),
        }));
        window.register_mouse(mouse.clone());
        let default_theme = wind_theme::Resolved::default();
        let base_font_logical = scene::effective_base_font_size(0.0, default_theme.behavior.font_size);
        Ok(Self {
            window, config,
            candidates: Vec::new(), preedit: String::new(), preedit_caret: 0, preedit_view: None,
            mode_label: String::new(), selected: 0, hover: -1, page: 1, total_pages: 1,
            visible: false, pixel_release: Default::default(),
            x: 0, y: 0, caret_height: 0, caret_valid: false, last_content_pos: None,
            #[cfg(windows)] presented: None,
            #[cfg(not(windows))] last_present_ok: false,
            text_renderer, hit_rects: Vec::new(), mouse,
            window_at: crate::window::window_at,
            theme: default_theme.clone(), theme_source: default_theme,
            screen_extent: None, scene: CandidateScene, scene_opts: CandidateSceneOptions::default(),
            base_font_logical, scale: crate::dpi::scale_for_point(0, 0),
            vertical: false, preedit_embedded: false, placed_above: false,
            events: self_events, reported_flip: false, fixed_pos: None,
        })
    }

    pub fn set_orientation(&mut self, vertical: bool) {
        let changed = self.vertical != vertical;
        self.vertical = vertical;
        if changed && self.theme_source.views_vertical.is_some() {
            self.refresh_effective_theme();
        }
    }

    pub fn set_preedit_embedded(&mut self, embedded: bool) { self.preedit_embedded = embedded; }
    pub fn set_flip_when_above(&mut self, flip: bool) { self.scene_opts.flip_when_above = flip; }
    pub fn set_swap_preedit_when_above(&mut self, swap: bool) { self.scene_opts.swap_preedit_when_above = swap; }

    fn query_screen_extent(&self) -> Option<(u32, u32)> {
        #[cfg(windows)]
        {
            let (px, py) = self.dpi_probe_point();
            crate::sys::monitor_work_area_width_at(px, py).zip(crate::sys::monitor_work_area_height_at(px, py))
        }
        #[cfg(not(windows))]
        None
    }

    #[cfg(any(windows, ext_presenter))]
    fn dpi_probe_point(&self) -> (i32, i32) {
        match self.fixed_pos {
            Some(f) if f != (0, 0) => f,
            _ => (self.x, self.y),
        }
    }

    fn sync_scale(&mut self, px: i32, py: i32) {
        let sc = crate::dpi::scale_for_point(px, py);
        if (sc - self.scale).abs() > 0.01 {
            self.scale = sc;
            self.text_renderer.set_base_size(self.base_font_logical * sc);
        }
    }

    fn stabilize_content_pos(&mut self, px0: i32, py0: i32) -> (i32, i32) {
        let pos = match self.last_content_pos {
            Some((lx, ly)) if self.visible => {
                let thr = (4.0 * self.scale).round().max(1.0) as i32;
                if (px0 - lx).abs() < thr && (py0 - ly).abs() < thr { (lx, ly) } else { (px0, py0) }
            }
            _ => (px0, py0),
        };
        self.last_content_pos = Some(pos);
        pos
    }

    fn layout_frame(&mut self, soft_shadow: bool) -> scene::SceneFrame {
        self.screen_extent = self.query_screen_extent();
        let mut scene = CandidateScene;
        let frame = scene.layout(&self.scene_input(false), soft_shadow);
        self.scene = scene;
        frame
    }

    fn sync_hits(&mut self, frame: &scene::SceneFrame) {
        self.hit_rects = self.scene.hits(frame);
        let mut m = self.mouse.borrow_mut();
        m.hit_rects = self.hit_rects.clone();
        m.last_hover = -1;
    }

    fn scene_input(&self, above: bool) -> CandidateSceneInput<'_> {
        CandidateSceneInput {
            candidates: &self.candidates, preedit: &self.preedit, preedit_caret: self.preedit_caret,
            preedit_view: self.preedit_view.as_ref(), mode_label: &self.mode_label,
            selected: self.selected, hover: self.hover, page: self.page, total_pages: self.total_pages,
            vertical: self.vertical, preedit_embedded: self.preedit_embedded, above,
            theme: &self.theme, base_font_logical: self.base_font_logical, scale: self.scale,
            screen_extent_px: self.screen_extent, text_renderer: &self.text_renderer, opts: &self.scene_opts,
        }
    }

    fn report_flip_state(&mut self) {
        let (flip, _) = CandidateScene::above_layout(
            self.placed_above, self.vertical, self.scene_opts.flip_when_above, self.scene_opts.swap_preedit_when_above,
        );
        if flip != self.reported_flip {
            self.reported_flip = flip;
            let _ = self.events.send(UiEvent::CandidateFlipped(flip));
        }
    }

    fn mark_visible(&mut self) {
        if !self.visible {
            self.mouse.borrow_mut().reset_hover();
        }
        self.visible = true;
        self.pixel_release.shown();
    }

    #[cfg(any(windows, ext_presenter))]
    fn finish_frame_buf(&mut self, frame: &mut scene::SceneFrame) -> Vec<u8> {
        self.report_flip_state();
        self.scene.relayout_above(&self.scene_input(self.placed_above), frame);
        self.sync_hits(frame);
        let (w, h) = frame.size();
        let mut buf = vec![0u8; (w * h * 4) as usize];
        self.scene.paint(frame, &mut buf, &self.text_renderer);
        self.mark_visible();
        buf
    }

    pub fn menu_outside_press(&mut self, x: i32, y: i32, right: bool) {
        if !right || !self.visible || !(self.window_at)(self.window.hwnd(), x, y) {
            return;
        }
        let (ox, oy) = self.mouse.borrow().window_origin().unwrap_or((0, 0));
        self.mouse.borrow_mut().right_click((x - ox) as f32, (y - oy) as f32, (x, y));
    }

    pub fn set_theme(&mut self, theme: wind_theme::Resolved) {
        self.theme_source = theme;
        self.refresh_effective_theme();
    }

    fn refresh_effective_theme(&mut self) {
        let o = scene::ThemeOverrides { vertical: self.vertical, shadow: true, ..Default::default() };
        let eff = scene::effective_theme(&self.theme_source, &o, |f| {
            let r = resolve_font_name(f, |n| self.text_renderer.family_exists(n), |n| self.text_renderer.find_face(n));
            (r.family, r.weight)
        });
        self.base_font_logical = eff.base_font_logical;
        self.text_renderer.set_base_size(self.base_font_logical * self.scale);
        self.theme = eff.theme;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update(&mut self, preedit: &str, preedit_caret: usize, mode_label: &str, candidates: Vec<CandidateItem>, selected: usize, hover: i32, page: usize, total_pages: usize) {
        self.preedit = preedit.to_string();
        self.preedit_caret = Self::clamp_caret(preedit, preedit_caret);
        self.mode_label = mode_label.to_string();
        self.candidates = candidates;
        self.selected = selected;
        self.hover = hover;
        self.page = page.max(1);
        self.total_pages = total_pages.max(1);
    }

    pub fn set_preedit_view(&mut self, view: Option<wind_ui_types::PreeditView>) { self.preedit_view = view; }

    fn has_visible_content(&self) -> bool {
        !self.candidates.is_empty()
            || !self.preedit.is_empty()
            || !self.mode_label.is_empty()
            || self.preedit_view.as_ref().is_some_and(|pv| !pv.is_empty())
    }

    pub fn set_position(&mut self, x: i32, y: i32, caret_height: i32, caret_valid: bool) {
        (self.x, self.y, self.caret_height, self.caret_valid) = (x, y, caret_height, caret_valid);
    }

    pub fn set_fixed_position(&mut self, pos: Option<(i32, i32)>) { self.fixed_pos = pos; }
    pub fn hit_rects(&self) -> &[(i32, Rect)] { &self.hit_rects }

    #[cfg(windows)]
    pub fn show(&mut self) {
        let Some(frame) = self.render_frame() else { self.hide(); return };
        let len = (frame.width * frame.height * 4) as usize;
        let want = (frame.screen_x, frame.screen_y, frame.width, frame.height);
        let (repaint, reposition) = plan_present(self.presented, want, self.window.buffer() == &frame.buf[..len]);
        let mut ok = true;
        if repaint {
            self.window.resize(frame.width, frame.height);
            self.window.buffer_mut()[..len].copy_from_slice(&frame.buf[..len]);
            if let Err(e) = self.window.update() {
                tracing::warn!("CandidateWindow update failed: {e}");
                ok = false;
            }
        }
        if reposition {
            self.window.show(frame.screen_x, frame.screen_y);
        }
        self.presented = ok.then_some(want);
    }

    #[cfg(not(windows))]
    pub fn show(&mut self) {
        if !self.has_visible_content() {
            self.hide();
            return;
        }
        self.sync_scale(self.x, self.y);
        let mut frame = self.layout_frame(true);
        let (ml, mt, _, _) = frame.margins;
        let (width, height) = frame.size();
        let (px0, py0, above) = Self::place_window(
            self.x, self.y, self.caret_height, frame.content_w, frame.content_h,
            self.placed_above, self.position_offset_px(),
        );
        self.placed_above = above;
        let (px, py) = self.stabilize_content_pos(px0, py0);
        self.report_flip_state();
        self.scene.relayout_above(&self.scene_input(self.placed_above), &mut frame);
        self.sync_hits(&frame);
        self.window.resize(width, height);
        {
            let buf = self.window.buffer_mut();
            buf[..(width * height * 4) as usize].fill(0);
            self.scene.paint(&frame, buf, &self.text_renderer);
        }
        let ok = self.window.update().map_err(|e| tracing::warn!("CandidateWindow update failed: {e}")).is_ok();
        self.mark_visible();
        self.last_present_ok = ok;
        self.window.show(px - ml as i32, py - mt as i32);
    }

    #[cfg(ext_presenter)]
    pub fn render_frame(&mut self) -> Option<RenderedFrame> {
        if !self.has_visible_content() { return None; }
        let (dx, dy) = self.dpi_probe_point();
        self.sync_scale(dx, dy);
        let mut frame = self.layout_frame(false);
        let (ml, mt, mr, mb) = frame.margins;
        let (width, height) = frame.size();
        let s = self.scale.max(1.0);
        let (px, py, absolute, above_xy) = match self.fixed_pos {
            Some(f) => {
                self.placed_above = false;
                self.last_content_pos = None;
                let lg = |v: u32| (v as f32 / s).round() as i32;
                let (wx, wy) = Self::place_fixed(f, self.x, self.y, lg(width) as u32, lg(height) as u32, (lg(ml), lg(mt), lg(mr), lg(mb)));
                let c = (wx + lg(ml), wy + lg(mt));
                (c.0, c.1, true, c)
            }
            None => {
                let offset = self.position_offset_px();
                let (px0, py0, above) = Self::place_window(self.x, self.y + self.caret_height, self.caret_height, frame.content_w, frame.content_h, self.placed_above, offset);
                self.placed_above = above;
                let (px, py) = self.stabilize_content_pos(px0, py0);
                let (ax, ay) = Self::place_above(self.x, self.y + self.caret_height, self.caret_height, (frame.content_h as f32 / s).round() as u32, offset);
                (px, py, false, (ax + px - px0, ay + py - py0))
            }
        };
        let buf = self.finish_frame_buf(&mut frame);
        let (ml_l, mt_l) = ((ml as f32 / s).round() as i32, (mt as f32 / s).round() as i32);
        let clear_l = if self.placed_above { 0 } else { (frame.shadow.as_ref().map_or(0.0, |sh| sh.blur) / s).round() as i32 };
        let content_offset = (ml_l, mt_l - clear_l);
        let place_box = (content_offset.0, content_offset.1, ((width - ml - mr) as f32 / s).round() as i32, ((height - mt - mb) as f32 / s).round() as i32);
        Some(RenderedFrame {
            screen_x: px - ml_l, screen_y: py - mt_l + clear_l, width, height,
            scale: self.scale, software_shadow: frame.shadow.is_some(), absolute_pos: absolute,
            hit_rects: self.hit_rects.clone(), buf, content_offset,
            above_pos: (above_xy.0 - content_offset.0, above_xy.1 - content_offset.1), place_box,
        })
    }

    #[cfg(windows)]
    pub fn render_frame(&mut self) -> Option<RenderedFrame> {
        if !self.has_visible_content() { return None; }
        let (dx, dy) = self.dpi_probe_point();
        self.sync_scale(dx, dy);
        let mut frame = self.layout_frame(true);
        let (ml, mt, mr, mb) = frame.margins;
        let (width, height) = frame.size();
        let drag_pin = {
            let m = self.mouse.borrow();
            m.drag_pin.map(|(x, y)| (x + m.drag_pin_margin.0 - ml as i32, y + m.drag_pin_margin.1 - mt as i32))
        };
        let (screen_x, screen_y) = match (drag_pin, self.fixed_pos) {
            (Some(p), _) => p,
            (None, Some(f)) => {
                self.placed_above = false;
                self.last_content_pos = None;
                Self::place_fixed(f, self.x, self.y, width, height, (ml as i32, mt as i32, mr as i32, mb as i32))
            }
            (None, None) => {
                let (px0, py0, above) = Self::place_window(self.x, self.y, self.caret_height, frame.content_w, frame.content_h, self.placed_above, self.position_offset_px());
                self.placed_above = above;
                let (px, py) = self.stabilize_content_pos(px0, py0);
                (px - ml as i32, py - mt as i32)
            }
        };
        let buf = self.finish_frame_buf(&mut frame);
        self.mouse.borrow_mut().margin = (ml as i32, mt as i32, mr as i32, mb as i32);
        Some(RenderedFrame {
            screen_x, screen_y, width, height, scale: self.scale,
            software_shadow: frame.shadow.is_some(), hit_rects: self.hit_rects.clone(), buf,
        })
    }

    #[cfg_attr(not(any(windows, ext_presenter)), allow(dead_code))]
    fn content_to_window(content: (i32, i32), ml: u32, mt: u32) -> (i32, i32) {
        (content.0 - ml as i32, content.1 - mt as i32)
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    fn window_to_content(window: (i32, i32), ml: i32, mt: i32) -> (i32, i32) {
        (window.0 + ml, window.1 + mt)
    }

    #[cfg_attr(not(any(windows, ext_presenter)), allow(dead_code))]
    fn place_fixed(fixed: (i32, i32), caret_x: i32, caret_y: i32, width: u32, height: u32, margin: (i32, i32, i32, i32)) -> (i32, i32) {
        let (ml, mt, mr, _) = margin;
        let (wx, wy) = if fixed == (0, 0) {
            let cw = (width as i32 - ml - mr).max(1) as u32;
            let (cx, cy) = Self::default_fixed_anchor(caret_x, caret_y, cw);
            (cx - ml, cy - mt)
        } else {
            Self::content_to_window(fixed, ml as u32, mt as u32)
        };
        clamp_content_to_monitor(wx, wy, width, height, margin)
    }

    #[cfg_attr(not(windows), allow(unused_variables))]
    fn default_fixed_anchor(caret_x: i32, caret_y: i32, width: u32) -> (i32, i32) {
        #[cfg(windows)]
        if let Some(wa) = crate::sys::work_area_at(caret_x, caret_y) {
            return (wa.0 + ((wa.2 - wa.0) - width as i32) / 2, wa.1 + ((wa.3 - wa.1) * 3) / 4);
        }
        (caret_x, caret_y)
    }

    fn caret_anchors(caret_x: i32, caret_y: i32, caret_h: i32, window_h: i32, off_x: i32) -> (i32, i32, i32) {
        (caret_x + off_x, caret_y + 2, caret_y - caret_h.max(0) - window_h - 2)
    }

    fn apply_offset_y(y: i32, above: bool, off_y: i32) -> i32 {
        if above { y - off_y } else { y + off_y }
    }

    #[cfg_attr(not(any(windows, ext_presenter)), allow(dead_code))]
    fn place_above(caret_x: i32, caret_y: i32, caret_h: i32, h: u32, offset: (i32, i32)) -> (i32, i32) {
        let (ax, _, above_y) = Self::caret_anchors(caret_x, caret_y, caret_h, h as i32, offset.0);
        (ax, Self::apply_offset_y(above_y, true, offset.1))
    }

    #[cfg_attr(not(windows), allow(unused_variables, unused_mut))]
    fn place_window(caret_x: i32, caret_y: i32, caret_h: i32, w: u32, h: u32, sticky_above: bool, offset: (i32, i32)) -> (i32, i32, bool) {
        let (wi, hi) = (w as i32, h as i32);
        let (ax, below_y, above_y) = Self::caret_anchors(caret_x, caret_y, caret_h, hi, offset.0);
        let (mut x, mut y, mut above) = (ax, Self::apply_offset_y(below_y, false, offset.1), false);
        #[cfg(windows)]
        if let Some(mi) = crate::sys::monitor_info_at(caret_x, caret_y) {
            let wa = if wind_keys::foreground::foreground_covers_monitor(&mi.rcMonitor) { mi.rcMonitor } else { mi.rcWork };
            let (below_ok, above_ok) = (below_y + hi <= wa.bottom, above_y >= wa.top);
            above = if sticky_above { above_ok } else { !below_ok && above_ok };
            if above {
                (x, y) = Self::place_above(caret_x, caret_y, caret_h, h, offset);
                y = y.max(wa.top);
            } else if y + hi > wa.bottom {
                y = (wa.bottom - hi).max(wa.top);
            }
            x = x.min(wa.right - wi).max(wa.left);
        }
        (x, y, above)
    }

    fn position_offset_px(&self) -> (i32, i32) {
        let v = &self.theme.views;
        let px = |d: Option<wind_theme::schema::Dim>| d.map_or(0.0, |x| x.resolve(self.scale, 0.0)).round() as i32;
        (px(v.window_offset_x), px(v.window_offset_y))
    }

    fn clamp_caret(text: &str, caret: usize) -> usize {
        let mut c = caret.min(text.len());
        while c > 0 && !text.is_char_boundary(c) { c -= 1; }
        c
    }

    pub fn hide(&mut self) {
        self.window.hide();
        #[cfg(windows)] { self.presented = None; }
        if self.visible { self.pixel_release.hidden(Instant::now()); }
        self.preedit_view = None;
        self.visible = false;
        #[cfg(not(windows))] { self.last_present_ok = false; }
        self.last_content_pos = None;
        self.placed_above = false;
        self.report_flip_state();
        let mut m = self.mouse.borrow_mut();
        m.reset_hover();
        m.reset_drag();
    }

    #[cfg(windows)]
    pub fn hide_local_window_only(&mut self) {
        self.window.hide();
        self.presented = None;
    }

    pub fn tick(&mut self) {
        let now = Instant::now();
        let _ = self.release_idle_pixels_at(now);
        self.mouse.borrow_mut().flush(now);
    }

    pub(crate) fn release_idle_pixels_at(&mut self, now: Instant) -> bool {
        if !self.pixel_release.take_due(now) { return false; }
        self.window.release_buffer();
        #[cfg(windows)]
        self.text_renderer.release_surface();
        true
    }

    pub fn next_deadline(&self) -> Option<Instant> {
        [self.mouse.borrow().engage_deadline(), self.pixel_release.deadline()].into_iter().flatten().min()
    }

    pub fn is_visible(&self) -> bool { self.visible }
    pub fn did_present(&self) -> bool {
        #[cfg(windows)] { self.visible && self.presented.is_some() }
        #[cfg(not(windows))] { self.visible && self.last_present_ok }
    }
    #[cfg(windows)]
    pub fn hover(&self) -> i32 { self.hover }
    pub fn candidates(&self) -> &[CandidateItem] { &self.candidates }
    pub fn hwnd(&self) -> HWND { self.window.hwnd() }
}

pub struct CandidateMouse {
    hit_rects: Vec<(i32, Rect)>,
    events: Sender<UiEvent>,
    last_hover: i32,
    last_cursor: (i32, i32),
    engaged: bool,
    engage_at: Option<Instant>,
    pending_raw: i32,
    engage_delay_ms: u64,
    hwnd: HWND,
    dragging: bool,
    pressed: Option<i32>,
    drag_anchor: (i32, i32),
    drag_origin: (i32, i32),
    drag_pin: Option<(i32, i32)>,
    drag_pin_margin: (i32, i32),
    margin: (i32, i32, i32, i32),
}

impl CandidateMouse {
    fn engage_deadline(&self) -> Option<Instant> { (!self.engaged).then_some(self.engage_at).flatten() }

    fn flush(&mut self, now: Instant) {
        if !self.engaged && self.engage_at.is_some_and(|at| now >= at) {
            self.engaged = true;
            self.engage_at = None;
            if self.pending_raw != self.last_hover {
                self.last_hover = self.pending_raw;
                let _ = self.events.send(UiEvent::Hover(self.pending_raw));
            }
        }
    }

    fn right_click(&mut self, x: f32, y: f32, (sx, sy): (i32, i32)) {
        let i = self.hit(x, y);
        let ev = if (0..TAG_PAGE_PREV).contains(&i) {
            UiEvent::RequestCandidateMenu { page_local: i as usize, x: sx, y: sy }
        } else {
            UiEvent::RequestMainMenu(MenuAnchor::at_point(sx, sy))
        };
        let _ = self.events.send(ev);
    }

    fn reset_hover(&mut self) {
        (self.last_hover, self.engaged, self.engage_at, self.pending_raw) = (-1, false, None, -1);
        self.last_cursor = cursor_pos();
    }

    fn window_rect(&self) -> Option<RECT> {
        let mut r = RECT::default();
        unsafe { GetWindowRect(self.hwnd, &mut r).ok().map(|_| r) }
    }
    fn window_origin(&self) -> Option<(i32, i32)> { self.window_rect().map(|r| (r.left, r.top)) }
    fn window_size(&self) -> (u32, u32) { self.window_rect().map_or((0, 0), |r| ((r.right - r.left) as u32, (r.bottom - r.top) as u32)) }
    fn reset_drag(&mut self) { (self.dragging, self.drag_pin, self.pressed) = (false, None, None); }
    fn hit(&self, x: f32, y: f32) -> i32 { self.hit_rects.iter().find(|(_, r)| r.contains(x, y)).map_or(-1, |(t, _)| *t) }
}

fn cursor_pos() -> (i32, i32) {
    let mut p = POINT::default();
    unsafe { let _ = GetCursorPos(&mut p); }
    (p.x, p.y)
}

fn mouse_pos(lparam: LPARAM) -> (f32, f32) {
    let v = lparam.0 as u32;
    ((v & 0xFFFF) as i16 as f32, ((v >> 16) & 0xFFFF) as i16 as f32)
}

impl WindowMouse for CandidateMouse {
    fn on_message(&mut self, _hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> Option<LRESULT> {
        match msg {
            WM_LBUTTONDOWN => {
                let (x, y) = mouse_pos(lparam);
                let i = self.hit(x, y);
                if i >= 0 || i == TAG_PAGE_PREV || i == TAG_PAGE_NEXT {
                    self.pressed = Some(i);
                } else {
                    let p = cursor_pos();
                    self.drag_anchor = p;
                    self.drag_origin = self.window_origin().unwrap_or(p);
                    self.dragging = true;
                }
                unsafe { SetCapture(self.hwnd); }
                Some(LRESULT(0))
            }
            WM_LBUTTONUP => {
                unsafe { let _ = ReleaseCapture(); }
                if self.dragging {
                    self.dragging = false;
                    if let Some(pos) = self.window_origin() {
                        self.drag_pin = Some(pos);
                        self.drag_pin_margin = (self.margin.0, self.margin.1);
                    }
                } else {
                    let (x, y) = mouse_pos(lparam);
                    if let Some(p) = self.pressed.take().filter(|&p| p == self.hit(x, y)) {
                        let ev = match p {
                            TAG_PAGE_PREV => UiEvent::PageClick(-1),
                            TAG_PAGE_NEXT => UiEvent::PageClick(1),
                            i => UiEvent::CandidateSelect(i as usize),
                        };
                        let _ = self.events.send(ev);
                    }
                }
                Some(LRESULT(0))
            }
            WM_MOUSEMOVE if self.dragging => {
                let p = cursor_pos();
                let (nx, ny) = (self.drag_origin.0 + p.0 - self.drag_anchor.0, self.drag_origin.1 + p.1 - self.drag_anchor.1);
                let (w, h) = self.window_size();
                let (cx, cy) = clamp_content_to_monitor(nx, ny, w, h, self.margin);
                self.drag_pin = Some((cx, cy));
                self.drag_pin_margin = (self.margin.0, self.margin.1);
                unsafe { let _ = SetWindowPos(self.hwnd, HWND_TOPMOST, cx, cy, 0, 0, SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOZORDER); }
                Some(LRESULT(0))
            }
            WM_MOUSEMOVE => {
                let screen = cursor_pos();
                if screen == self.last_cursor { return Some(LRESULT(0)); }
                self.last_cursor = screen;
                let (x, y) = mouse_pos(lparam);
                let raw = self.hit(x, y);
                self.pending_raw = raw;
                if crate::popup_menu::menu_visible() { return Some(LRESULT(0)); }
                if self.engaged {
                    if raw != self.last_hover {
                        self.last_hover = raw;
                        let _ = self.events.send(UiEvent::Hover(raw));
                    }
                } else if self.engage_at.is_none() {
                    self.engage_at = Some(Instant::now() + Duration::from_millis(self.engage_delay_ms));
                }
                Some(LRESULT(0))
            }
            WM_RBUTTONDOWN => {
                if !crate::popup_menu::menu_visible() {
                    let (x, y) = mouse_pos(lparam);
                    self.right_click(x, y, cursor_pos());
                }
                Some(LRESULT(0))
            }
            WM_MOUSEWHEEL => {
                let delta = ((wparam.0 >> 16) & 0xFFFF) as u16 as i16;
                let _ = self.events.send(UiEvent::Page(if delta > 0 { -1 } else { 1 }));
                Some(LRESULT(0))
            }
            WM_SETCURSOR => {
                unsafe {
                    if let Ok(c) = LoadCursorW(None, if self.dragging { IDC_SIZEALL } else { IDC_ARROW }) {
                        SetCursor(c);
                    }
                }
                Some(LRESULT(1))
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixtures::cand;
    use crate::view::View;

    fn mk_win() -> CandidateWindow {
        let (tx, _rx) = std::sync::mpsc::channel();
        CandidateWindow::new(CandidateWindowConfig::default(), tx).unwrap()
    }

    fn collect_texts(v: &View, out: &mut Vec<String>) {
        if let Some(t) = &v.text { out.push(t.clone()); }
        for c in &v.children { collect_texts(c, out); }
    }

    #[test]
    fn present_plan_offsets_flip_and_caret_clamp() {
        let g = (10, 20, 300, 100);
        assert_eq!(plan_present(None, g, true), (true, true));
        assert_eq!(plan_present(Some(g), g, true), (false, false));
        assert_eq!(plan_present(Some(g), (40, 20, 300, 100), true), (false, true));
        assert_eq!(plan_present(Some(g), g, false), (true, false));
        assert_eq!(plan_present(Some(g), (10, 20, 100, 300), true), (true, true));

        assert_eq!((CandidateWindow::apply_offset_y(300, false, 12), CandidateWindow::apply_offset_y(300, true, 12)), (312, 288));
        let a = CandidateWindow::caret_anchors(100, 200, 20, 80, 0);
        assert_eq!((a.1, a.2), (202, 98));
        let b = CandidateWindow::caret_anchors(100, 200, 20, 80, 5);
        assert_eq!((b.0 - a.0, b.1, b.2), (5, a.1, a.2));

        let f = CandidateScene::above_layout;
        assert_eq!((f(true, true, true, false), f(true, false, true, false), f(false, true, true, false)), ((true, false), (false, false), (false, false)));
        assert_eq!((f(true, false, false, true), f(true, true, true, true), f(true, false, true, true)), ((false, true), (true, true), (false, true)));

        assert_eq!((CandidateWindow::clamp_caret("你hao", 1), CandidateWindow::clamp_caret("你hao", 3), CandidateWindow::clamp_caret("你hao", 99)), (0, 3, 6));
        for text in ["", "nihao", "你好hao", "·ni'hao"] {
            for caret in 0..=text.len() + 2 {
                let c = CandidateWindow::clamp_caret(text, caret);
                let (h, t) = text.split_at(c);
                assert_eq!(format!("{h}{t}"), text);
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn content_window_coord_roundtrip() {
        for (content, ml, mt) in [((100, 200), 12u32, 10u32), ((0, 0), 0, 0), ((-1920, 40), 8, 8)] {
            let w = CandidateWindow::content_to_window(content, ml, mt);
            assert_eq!(CandidateWindow::window_to_content(w, ml as i32, mt as i32), content);
        }
        assert_eq!(CandidateWindow::content_to_window((100, 200), 12, 10), (88, 190));
    }

    #[test]
    fn width_budget_caps_long_candidates_and_keeps_short_ones() {
        let build = |vertical: bool, texts: &[&str]| {
            let mut w = mk_win();
            w.scale = 1.0;
            w.set_orientation(vertical);
            w.update("", 0, "", texts.iter().map(|t| cand(t)).collect(), 0, -1, 1, 1);
            let mut root = w.scene.build_tree(&w.scene_input(false));
            root.layout(0.0, 0.0, &w.text_renderer);
            (w, root)
        };
        let long = "超长候选".repeat(200);
        for n in [1usize, 5, 12] {
            let texts: Vec<&str> = vec![long.as_str(); n];
            let (w, root) = build(false, &texts);
            assert!(root.measured_size().0 <= w.scene_input(false).screen_safety_max_width_px() as f32 + 0.5);
        }
        let (w, root) = build(true, &vec![long.as_str(); 9]);
        assert!(root.measured_size().0 <= w.scene_input(false).screen_safety_max_width_px() as f32 + 0.5);

        let long500 = "长".repeat(500);
        let (w, root) = build(false, &[long500.as_str(), "你好", "世界", "输入", "法"]);
        assert!(root.measured_size().0 <= w.scene_input(false).screen_safety_max_width_px() as f32 + 0.5);
        let mut texts = Vec::new();
        collect_texts(&root, &mut texts);
        for short in ["你好", "世界", "输入", "法"] {
            assert!(texts.iter().any(|t| t == short));
        }
    }

    #[cfg(mock_text)]
    #[test]
    fn pixel_release_and_truncate_text_edges() {
        use crate::text::dwrite::TextStyle;
        use crate::window::HIDDEN_RELEASE_AFTER;

        let mut w = mk_win();
        w.update("abc", 3, "", ["一", "二", "三"].iter().map(|t| cand(t)).collect(), 0, -1, 1, 1);
        w.show();
        let (before, size) = (w.window.buffer().to_vec(), w.window.size());
        w.hide();
        assert!(w.next_deadline().is_some());
        assert!(w.release_idle_pixels_at(Instant::now() + HIDDEN_RELEASE_AFTER));
        assert!(w.window.buffer().is_empty() && w.next_deadline().is_none());
        w.show();
        assert_eq!((w.window.size(), w.window.buffer()), (size, &before[..]));

        let ts = TextStyle::new(10.0);
        let inp = w.scene_input(false);
        assert_eq!(inp.truncate_text_for_width("abcde", &ts, 30.0), "abcde");
        assert_eq!(inp.truncate_text_for_width("abcdefghij", &ts, 25.0), "abc…");
        assert_eq!(inp.truncate_text_for_width("abcdefghij", &ts, 0.0), "a…");
        assert_eq!(inp.truncate_text_for_width("一二三四五六", &ts, 25.0), "一二三…");
        assert_eq!(inp.truncate_text_for_width("", &ts, 25.0), "");
        assert_eq!(CandidateScene::measure_style(10.0, -1, Some("  ")).weight, 0);
        assert_eq!(CandidateScene::measure_style(10.0, 700, Some("宋体")).family, Some("宋体"));
    }
}
