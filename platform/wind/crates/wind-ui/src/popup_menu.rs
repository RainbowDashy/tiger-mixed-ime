//! 弹出菜单（右键候选菜单 + 功能主菜单），支持多级级联、增量重绘、带内/外部宿主呈现。

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::mpsc::Sender;

use crate::manager::{MenuAnchor, MenuItemSpec, MenuKind, MenuPlacement, UiEvent};
use crate::sys::{
    GetAsyncKeyState, GetCursorPos, HWND, IDC_ARROW, LPARAM, LRESULT, LoadCursorW, POINT,
    ReleaseCapture, SW_HIDE, SetCapture, SetCursor, ShowWindow, VK_LBUTTON, VK_MBUTTON, VK_RBUTTON,
    WM_LBUTTONDOWN, WM_MOUSEMOVE, WM_RBUTTONDOWN, WM_SETCURSOR, WPARAM,
};
use crate::text::dwrite::TextRenderer;
use crate::view::{Align, Edges, Layout, Rect, View};
use crate::window::{LayeredWindow, WindowMouse};
use wind_theme::schema::Dim;

const FONT_PX: f32 = 14.0;
const BG: [u8; 4] = [250, 250, 250, 252];
const FG: [u8; 4] = [40, 40, 40, 255];
const DISABLED: [u8; 4] = [175, 175, 178, 255];
const BORDER: [u8; 4] = [205, 205, 208, 230];
const SEP: [u8; 4] = [228, 228, 230, 255];
const HL_BG: [u8; 4] = [225, 236, 252, 255];
const HL_FG: [u8; 4] = FG;
const NONE_SEL: usize = usize::MAX;
const CHECK_MARK: &str = "✓";
const SUBMENU_ARROW: &str = "▸";
const SIDE_GAP_DP: f32 = 6.0;

type LayerGeom = (i32, i32, u32, u32, Vec<(usize, Rect)>);

struct Level {
    items: Vec<MenuItemSpec>,
    selected: usize,
    origin: (i32, i32),
    size: (u32, u32),
    item_rects: Vec<(usize, Rect)>,
}

impl Level {
    fn new(items: Vec<MenuItemSpec>, selected: usize) -> Self {
        Self { items, selected, origin: (0, 0), size: (0, 0), item_rects: Vec::new() }
    }
}

#[derive(Clone, PartialEq)]
struct LevelRender {
    items: Vec<MenuItemSpec>,
    selected: usize,
    geom: (i32, i32, u32, u32),
}

fn plan_render(prev: Option<&LevelRender>, want: &LevelRender) -> (bool, bool) {
    match prev {
        None => (true, true),
        Some(p) => (
            p.items != want.items || p.selected != want.selected || (p.geom.2, p.geom.3) != (want.geom.2, want.geom.3),
            p.geom != want.geom,
        ),
    }
}

fn is_separator(it: &MenuItemSpec) -> bool { matches!(it.kind, MenuKind::Separator) }
fn is_submenu(it: &MenuItemSpec) -> bool { matches!(it.kind, MenuKind::Submenu) }
fn selectable(it: &MenuItemSpec) -> bool { !is_separator(it) && it.enabled }
fn first_selectable(items: &[MenuItemSpec]) -> usize { items.iter().position(selectable).unwrap_or(NONE_SEL) }
fn press_edge(was_down: bool, now_down: bool) -> bool { now_down && !was_down }

fn host_pointer_step(
    was_down: bool,
    now_down: bool,
    (left, right, middle): (bool, bool, bool),
    swapped: bool,
    cursor: (i32, i32),
    last_cursor: Option<(i32, i32)>,
) -> Option<crate::manager::MenuPointerEvent> {
    use crate::manager::MenuPointerEvent as E;
    if press_edge(was_down, now_down) {
        return Some(if is_right_press(left, right, swapped) {
            E::RightPress
        } else if middle && !left && !right {
            E::OtherPress
        } else {
            E::LeftPress
        });
    }
    last_cursor.is_some_and(|last| last != cursor).then_some(E::Move)
}

fn key_down(vk: i32) -> bool { unsafe { (GetAsyncKeyState(vk) as u16 & 0x8000) != 0 } }
fn any_mouse_button_down() -> bool { [VK_LBUTTON, VK_MBUTTON, VK_RBUTTON].iter().any(|vk| key_down(vk.0 as i32)) }
fn is_right_press(phys_left: bool, phys_right: bool, swapped: bool) -> bool {
    let (l, r) = if swapped { (phys_right, phys_left) } else { (phys_left, phys_right) };
    r && !l
}

fn mouse_buttons_swapped() -> bool {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_SWAPBUTTON};
        GetSystemMetrics(SM_SWAPBUTTON) != 0
    }
    #[cfg(not(windows))]
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutsidePress {
    pub x: i32,
    pub y: i32,
    pub right: bool,
}

thread_local! {
    static MENU_VISIBLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn menu_visible() -> bool { MENU_VISIBLE.with(|v| v.get()) }
pub(crate) fn set_menu_visible(visible: bool) { MENU_VISIBLE.with(|v| v.set(visible)); }

struct MenuState {
    levels: Vec<Level>,
    capture_origin: (i32, i32),
    dirty: bool,
    closed: bool,
    events: Sender<UiEvent>,
}

impl MenuState {
    fn find_hit(&self, sx: i32, sy: i32) -> Option<(usize, Option<usize>)> {
        for k in (0..self.levels.len()).rev() {
            let lv = &self.levels[k];
            let ((ox, oy), (w, h)) = (lv.origin, lv.size);
            if sx >= ox && sx < ox + w as i32 && sy >= oy && sy < oy + h as i32 {
                let (lx, ly) = ((sx - ox) as f32, (sy - oy) as f32);
                let row = lv.item_rects.iter().find(|(_, r)| r.contains(lx, ly)).map(|(i, _)| *i);
                return Some((k, row));
            }
        }
        None
    }

    fn open_child(&mut self, k: usize, focus: bool) {
        let sel = self.levels[k].selected;
        if sel == NONE_SEL { return; }
        let Some(it) = self.levels[k].items.get(sel).filter(|it| is_submenu(it)) else { return };
        let children = it.children.clone();
        let child_sel = if focus { first_selectable(&children) } else { NONE_SEL };
        self.levels.push(Level::new(children, child_sel));
        self.dirty = true;
    }

    fn clear_hover(&mut self, k: usize) {
        if k + 1 == self.levels.len() && self.levels[k].selected != NONE_SEL {
            self.levels[k].selected = NONE_SEL;
            self.dirty = true;
        }
    }

    fn hover(&mut self, k: usize, r: usize) {
        let Some(it) = self.levels[k].items.get(r) else { self.clear_hover(k); return };
        if !selectable(it) { self.clear_hover(k); return; }
        let sub = is_submenu(it);
        if self.levels[k].selected != r {
            self.levels[k].selected = r;
            self.levels.truncate(k + 1);
            self.dirty = true;
        }
        if sub && self.levels.len() == k + 1 { self.open_child(k, false); }
    }

    fn click(&mut self, k: usize, r: usize) {
        let Some(it) = self.levels[k].items.get(r) else { return };
        if !selectable(it) { return; }
        let (sub, kind) = (is_submenu(it), it.kind);
        if self.levels[k].selected != r {
            self.levels[k].selected = r;
            self.levels.truncate(k + 1);
        }
        if sub {
            if self.levels.len() == k + 1 { self.open_child(k, false); }
        } else {
            let _ = self.events.send(UiEvent::MenuAction(kind));
            self.closed = true;
        }
    }

    fn move_sel(&mut self, k: usize, dir: i32) {
        let n = self.levels[k].items.len();
        if n == 0 { return; }
        let cur = self.levels[k].selected;
        let mut i = if cur == NONE_SEL { if dir > 0 { -1 } else { 0 } } else { cur as i32 };
        for _ in 0..n {
            i = (i + dir).rem_euclid(n as i32);
            if selectable(&self.levels[k].items[i as usize]) {
                self.levels[k].selected = i as usize;
                self.dirty = true;
                return;
            }
        }
    }

    fn deepest(&self) -> usize { self.levels.len().saturating_sub(1) }

    fn key_right(&mut self) {
        let k = self.deepest();
        let sel = self.levels[k].selected;
        if sel != NONE_SEL && self.levels[k].items.get(sel).is_some_and(is_submenu) && self.levels.len() == k + 1 {
            self.open_child(k, true);
        }
    }

    fn key_left(&mut self) {
        if self.levels.len() > 1 {
            self.levels.pop();
            self.dirty = true;
        } else {
            self.close();
        }
    }

    fn key_enter(&mut self) {
        let k = self.deepest();
        let sel = self.levels[k].selected;
        let Some(it) = (sel != NONE_SEL).then(|| self.levels[k].items.get(sel)).flatten() else { return };
        if is_submenu(it) {
            if self.levels.len() == k + 1 { self.open_child(k, true); }
        } else if selectable(it) {
            let _ = self.events.send(UiEvent::MenuAction(it.kind));
            self.closed = true;
        }
    }

    fn close(&mut self) {
        self.closed = true;
        let _ = self.events.send(UiEvent::MenuClose);
    }

    fn pointer_move(&mut self, sx: i32, sy: i32) {
        match self.find_hit(sx, sy) {
            Some((k, Some(r))) => self.hover(k, r),
            Some((k, None)) => self.clear_hover(k),
            None => self.clear_hover(self.deepest()),
        }
    }

    fn pointer_left_press(&mut self, sx: i32, sy: i32) {
        match self.find_hit(sx, sy) {
            Some((k, Some(r))) => self.click(k, r),
            Some((_, None)) => {}
            None => self.close(),
        }
    }
}

pub struct PopupMenu {
    windows: Vec<LayeredWindow>,
    renderer: TextRenderer,
    scale: f32,
    state: Rc<RefCell<MenuState>>,
    visible: bool,
    rendered: Vec<Option<LevelRender>>,
    anchor: (i32, i32),
    bg: [u8; 4],
    fg: [u8; 4],
    disabled: [u8; 4],
    border: [u8; 4],
    sep: [u8; 4],
    hl_bg: [u8; 4],
    hl_fg: [u8; 4],
    font_px: f32,
    border_w: f32,
    radius: f32,
    shadow: Option<crate::view::SoftShadow>,
    theme: Option<wind_theme::Resolved>,
    mouse_was_down: bool,
    outside_press: Option<OutsidePress>,
    host: bool,
    last_cursor: Option<(i32, i32)>,
}

impl PopupMenu {
    pub fn new(events: Sender<UiEvent>) -> Result<Self, String> { Self::new_with(events, false) }
    pub fn new_host(events: Sender<UiEvent>) -> Result<Self, String> { Self::new_with(events, true) }

    fn new_with(events: Sender<UiEvent>, host: bool) -> Result<Self, String> {
        let scale = crate::dpi::scale_for_point(0, 0);
        let renderer = TextRenderer::new("Microsoft YaHei UI", FONT_PX * scale)?;
        let state = Rc::new(RefCell::new(MenuState {
            levels: Vec::new(), capture_origin: (0, 0), dirty: false, closed: false, events,
        }));
        let mut menu = Self {
            windows: Vec::new(), renderer, scale, state, visible: false, rendered: Vec::new(),
            anchor: (0, 0), bg: BG, fg: FG, disabled: DISABLED, border: BORDER, sep: SEP,
            hl_bg: HL_BG, hl_fg: HL_FG, font_px: FONT_PX, border_w: scale, radius: 6.0 * scale,
            shadow: None, theme: None, mouse_was_down: false, outside_press: None, host, last_cursor: None,
        };
        menu.ensure_windows(1)?;
        Ok(menu)
    }

    fn ensure_windows(&mut self, n: usize) -> Result<(), String> {
        while self.windows.len() < n {
            let w = if self.host {
                LayeredWindow::create_headless(160, 120)
            } else {
                let w = LayeredWindow::create(None, 160, 120, "WindInputPopupMenu")?;
                w.register_mouse(self.state.clone());
                w
            };
            self.windows.push(w);
        }
        if self.rendered.len() < self.windows.len() {
            self.rendered.resize(self.windows.len(), None);
        }
        Ok(())
    }

    fn ensure_scale(&mut self, x: i32, y: i32) {
        #[cfg(ext_presenter)]
        let sc = HOST_MENU_SCALE.with(|c| c.get()).unwrap_or_else(|| crate::dpi::scale_for_point(x, y));
        #[cfg(not(ext_presenter))]
        let sc = crate::dpi::scale_for_point(x, y);
        if (sc - self.scale).abs() > 0.01 {
            self.scale = sc;
            self.renderer.set_base_size(self.font_px * sc);
            if let Some(t) = self.theme.clone() { self.set_theme(&t); }
        }
    }

    pub fn set_theme(&mut self, theme: &wind_theme::Resolved) {
        self.theme = Some(theme.clone());
        self.bg = theme.color("menu_bg", BG);
        self.fg = theme.color("menu_text", FG);
        self.disabled = theme.color("menu_disabled", DISABLED);
        self.border = theme.color("menu_border", BORDER);
        self.sep = theme.color("menu_separator", SEP);
        self.hl_bg = theme.color("menu_hover_bg", HL_BG);
        self.hl_fg = theme.color("menu_hover_text", self.fg);
        self.font_px = FONT_PX;
        if let Some(item) = &theme.views.menu_item {
            if item.font_size != 0.0 { self.font_px = (FONT_PX + item.font_size).max(6.0); }
            if let Some(c) = item.text_color { self.fg = c; }
            if let Some(h) = &item.hover {
                if let Some(c) = h.bg_color { self.hl_bg = c; }
                self.hl_fg = h.text_color.unwrap_or(self.fg);
            }
            if let Some(c) = item.disabled.as_ref().and_then(|d| d.text_color) { self.disabled = c; }
        }
        if let Some(c) = theme.views.menu_separator.as_ref().and_then(|s| s.bg_color) { self.sep = c; }
        self.renderer.set_base_size(self.font_px * self.scale);
        let s = self.scale;
        if let Some(node) = &theme.views.menu_root {
            if let Some(c) = node.bg_color { self.bg = c; }
            if let Some(c) = node.border_color { self.border = c; }
            self.border_w = node.border_width.map_or(s, |d| d.resolve(s, 0.0)).max(1.0);
            self.radius = node.border_radius.map_or(6.0 * s, |d| d.resolve(s, 0.0));
            self.shadow = crate::view::SoftShadow::build(
                node.shadow_offset_x, node.shadow_offset_y, node.shadow_blur, node.shadow_spread,
                node.shadow_spread_offset_x, node.shadow_spread_offset_y, node.shadow_color, s,
            );
        } else {
            (self.border_w, self.radius, self.shadow) = (s, 6.0 * s, None);
        }
        self.rendered.fill(None);
    }

    pub fn show(&mut self, items: Vec<MenuItemSpec>, anchor: MenuAnchor) {
        if items.is_empty() || self.ensure_windows(1).is_err() { return; }
        let (ax, ay) = if anchor.x == i32::MIN || anchor.y == i32::MIN {
            let mut p = POINT::default();
            unsafe { let _ = GetCursorPos(&mut p); }
            (p.x, p.y)
        } else {
            (anchor.x, anchor.y)
        };
        self.ensure_scale(ax, ay);
        let (_, w, h, _) = self.build_view(&items, NONE_SEL);
        let (px, py) = place_menu(&anchor, ax, ay, w, h, work_area_of(ax, ay), self.scale);
        self.anchor = clamp_to_work_area(px, py, w, h);
        {
            let mut st = self.state.borrow_mut();
            st.levels = vec![Level::new(items, NONE_SEL)];
            st.dirty = false;
            st.closed = false;
        }
        self.reconcile();
        self.visible = true;
        set_menu_visible(true);
        if !self.host {
            unsafe {
                if let Ok(c) = LoadCursorW(None, IDC_ARROW) { SetCursor(c); }
                SetCapture(self.windows[0].hwnd());
            }
        }
        self.mouse_was_down = any_mouse_button_down();
        self.outside_press = None;
        self.last_cursor = None;
    }

    pub fn next_deadline(&self, now: std::time::Instant) -> Option<std::time::Instant> {
        self.visible.then(|| now + std::time::Duration::from_millis(8))
    }

    pub fn tick(&mut self) {
        if !self.visible { return; }
        if self.host { self.poll_host_pointer(); } else { self.poll_outside_press(); }
        let (dirty, closed) = { let st = self.state.borrow(); (st.dirty, st.closed) };
        if closed {
            self.hide();
        } else if dirty {
            self.state.borrow_mut().dirty = false;
            self.reconcile();
        }
    }

    fn poll_outside_press(&mut self) {
        let now_down = any_mouse_button_down();
        let was_down = std::mem::replace(&mut self.mouse_was_down, now_down);
        if !press_edge(was_down, now_down) { return; }
        let mut p = POINT::default();
        if unsafe { GetCursorPos(&mut p) }.is_err() || self.state.borrow().find_hit(p.x, p.y).is_some() {
            return;
        }
        self.outside_press = Some(OutsidePress {
            x: p.x,
            y: p.y,
            right: is_right_press(key_down(VK_LBUTTON.0 as i32), key_down(VK_RBUTTON.0 as i32), mouse_buttons_swapped()),
        });
        self.state.borrow_mut().close();
    }

    pub fn take_outside_press(&mut self) -> Option<OutsidePress> { self.outside_press.take() }

    pub fn on_key(&mut self, key: u32) {
        if !self.visible { return; }
        {
            let mut st = self.state.borrow_mut();
            let k = st.deepest();
            match key {
                0x26 => st.move_sel(k, -1),
                0x28 => st.move_sel(k, 1),
                0x27 => st.key_right(),
                0x25 => st.key_left(),
                0x1B => st.close(),
                0x0D | 0x20 => st.key_enter(),
                _ => {}
            }
        }
        self.tick();
    }

    fn reconcile(&mut self) {
        let snap: Vec<(Vec<MenuItemSpec>, usize)> = self.state.borrow().levels.iter().map(|l| (l.items.clone(), l.selected)).collect();
        if snap.is_empty() || self.ensure_windows(snap.len()).is_err() { return; }

        let (ml, mt, mr, mb) = self.shadow.as_ref().map_or((0, 0, 0, 0), |s| s.margins());
        let (mut geom, mut wgeom): (Vec<LayerGeom>, Vec<LayerGeom>) = (Vec::with_capacity(snap.len()), Vec::with_capacity(snap.len()));
        let mut prefer_left = false;
        for (k, (items, selected)) in snap.iter().enumerate() {
            let (mut root, cw, ch, content_hits) = self.build_view(items, *selected);
            let (cox, coy) = if k == 0 {
                self.anchor
            } else {
                let (pox, poy, pw, ph, prects) = &geom[k - 1];
                let prect = prects.iter().find(|(i, _)| *i == snap[k - 1].1).map(|(_, r)| *r);
                let (x, y, went_left) = place_child((*pox, *poy), (*pw, *ph), prect, (cw, ch), self.scale, prefer_left);
                prefer_left = went_left;
                (x, y)
            };
            let (win_w, win_h, wox, woy) = (cw + ml + mr, ch + mt + mb, cox - ml as i32, coy - mt as i32);
            let whits: Vec<(usize, Rect)> = if ml > 0 || mt > 0 {
                root.layout(ml as f32, mt as f32, &self.renderer);
                let mut raw = Vec::new();
                root.collect_hits(&mut raw);
                raw.iter().map(|(t, r)| (*t as usize, *r)).collect()
            } else {
                content_hits.clone()
            };
            let want = LevelRender { items: items.clone(), selected: *selected, geom: (wox, woy, win_w, win_h) };
            let (repaint, replace) = plan_render(self.rendered[k].as_ref(), &want);
            if repaint {
                let win = &mut self.windows[k];
                win.resize(win_w, win_h);
                let buf = win.buffer_mut();
                buf[..(win_w * win_h * 4) as usize].fill(0);
                if let Some(s) = &self.shadow {
                    s.paint(buf, win_w, win_h, ml as f32, mt as f32, cw as f32, ch as f32, root.corner_radius);
                }
                root.paint(buf, win_w, win_h, &self.renderer);
                let _ = win.update();
            }
            if replace { self.windows[k].show(wox, woy); }
            self.rendered[k] = Some(want);
            geom.push((cox, coy, cw, ch, content_hits));
            wgeom.push((wox, woy, win_w, win_h, whits));
        }

        for k in snap.len()..self.windows.len() {
            self.windows[k].hide();
            self.rendered[k] = None;
        }
        let mut st = self.state.borrow_mut();
        for (k, (ox, oy, w, h, rects)) in wgeom.into_iter().enumerate() {
            if let Some(l) = st.levels.get_mut(k) {
                (l.origin, l.size, l.item_rects) = ((ox, oy), (w, h), rects);
            }
        }
        st.capture_origin = st.levels.first().map_or((0, 0), |l| l.origin);
    }

    fn build_view(&self, items: &[MenuItemSpec], selected: usize) -> (View, u32, u32, Vec<(usize, Rect)>) {
        let s = self.scale;
        let views = self.theme.as_ref().map(|t| &t.views);
        let (mi, mroot) = (views.and_then(|v| v.menu_item.as_ref()), views.and_then(|v| v.menu_root.as_ref()));
        let rdim = |o: Option<Dim>, def: f32| o.map_or(def * s, |x| x.resolve(s, 0.0));
        let item_h = (self.font_px * 1.9 * s).ceil();
        let (pad_l, pad_t) = (rdim(mi.and_then(|n| n.padding.left), 12.0), rdim(mi.and_then(|n| n.padding.top), 4.0));
        let pad = Edges {
            l: pad_l, t: pad_t,
            r: mi.and_then(|n| n.padding.right).map_or(pad_l, |x| x.resolve(s, 0.0)),
            b: mi.and_then(|n| n.padding.bottom).map_or(pad_t, |x| x.resolve(s, 0.0)),
        };
        let hover_radius = rdim(mi.and_then(|n| n.border_radius), 4.0);
        let rp_l = rdim(mroot.and_then(|n| n.padding.left), 4.0);
        let root_pad = Edges {
            l: rp_l,
            t: mroot.and_then(|n| n.padding.top).map_or(rp_l, |x| x.resolve(s, 0.0)),
            r: mroot.and_then(|n| n.padding.right).map_or(rp_l, |x| x.resolve(s, 0.0)),
            b: mroot.and_then(|n| n.padding.bottom).map_or(rp_l, |x| x.resolve(s, 0.0)),
        };
        let min_w = rdim(views.and_then(|v| v.menu_min_width), 90.0);
        let arrow_w = self.renderer.measure_text(SUBMENU_ARROW).width;
        let has_check = items.iter().any(|it| it.checked);
        let check_col = if has_check { self.renderer.measure_text(CHECK_MARK).width + 6.0 * s } else { 0.0 };
        let max_label = items.iter().filter(|it| !is_separator(it)).map(|it| {
            check_col + self.renderer.measure_text(&it.label).width + if is_submenu(it) { 12.0 * s + arrow_w } else { 0.0 }
        }).fold(0.0f32, f32::max);
        let item_w = (max_label + pad.l + pad.r).max(min_w);

        let mut root = View::container(Layout::Column)
            .bg(self.bg).border(self.border, self.border_w).radius(self.radius).pad(root_pad);
        for (i, it) in items.iter().enumerate() {
            if is_separator(it) {
                root = root.child(View::container(Layout::Row).fixed_w(item_w).fixed_h(1.0_f32.max(s)).margin(Edges::xy(0.0, 3.0 * s)).bg(self.sep));
                continue;
            }
            let is_hl = i == selected && it.enabled;
            let color = if !it.enabled { self.disabled } else if is_hl { self.hl_fg } else { self.fg };
            let mut item = View::container(Layout::Row)
                .fixed_w(item_w).fixed_h(item_h).pad(pad).radius(hover_radius).cross(Align::Center).tag(i as i32);
            if has_check {
                item = item.child(View::leaf(if it.checked { CHECK_MARK } else { "" }, color).fixed_w(check_col).text_align(Align::Start));
            }
            item = item.child(View::leaf(it.label.clone(), color));
            if is_submenu(it) {
                item = item.child(View::spacer()).child(View::leaf(SUBMENU_ARROW, color));
            }
            if is_hl { item = item.bg(self.hl_bg); }
            root = root.child(item);
        }

        root.layout(0.0, 0.0, &self.renderer);
        let (w_f, h_f) = root.measured_size();
        let mut hits = Vec::new();
        root.collect_hits(&mut hits);
        (root, (w_f.ceil() as u32).max(80), (h_f.ceil() as u32).max(24), hits.iter().map(|(t, r)| (*t as usize, *r)).collect())
    }

    pub fn hide(&mut self) {
        if !self.visible { return; }
        if !self.host {
            unsafe { let _ = ReleaseCapture(); }
            for w in &self.windows { unsafe { let _ = ShowWindow(w.hwnd(), SW_HIDE); } }
        }
        self.visible = false;
        set_menu_visible(false);
        self.rendered.fill(None);
        let mut st = self.state.borrow_mut();
        st.levels.clear();
        (st.closed, st.dirty) = (false, false);
    }

    pub fn is_visible(&self) -> bool { self.visible }

    #[cfg_attr(not(any(ext_presenter, test)), allow(dead_code))]
    pub(crate) fn on_pointer(&mut self, event: crate::manager::MenuPointerEvent, x: i32, y: i32) {
        if !self.visible { return; }
        self.apply_pointer(event, x, y);
        self.tick();
    }

    fn apply_pointer(&mut self, event: crate::manager::MenuPointerEvent, x: i32, y: i32) {
        use crate::manager::MenuPointerEvent as E;
        let mut st = self.state.borrow_mut();
        match event {
            E::Move => st.pointer_move(x, y),
            E::LeftPress => st.pointer_left_press(x, y),
            E::RightPress => st.close(),
            E::OtherPress if st.find_hit(x, y).is_none() => st.close(),
            E::OtherPress => {}
        }
    }

    fn poll_host_pointer(&mut self) {
        let mut p = POINT::default();
        if unsafe { GetCursorPos(&mut p) }.is_err() { return; }
        let now_down = any_mouse_button_down();
        let was_down = std::mem::replace(&mut self.mouse_was_down, now_down);
        let buttons = (key_down(VK_LBUTTON.0 as i32), key_down(VK_RBUTTON.0 as i32), key_down(VK_MBUTTON.0 as i32));
        let cursor = (p.x, p.y);
        if let Some(ev) = host_pointer_step(was_down, now_down, buttons, mouse_buttons_swapped(), cursor, self.last_cursor) {
            self.apply_pointer(ev, cursor.0, cursor.1);
        }
        self.last_cursor = Some(cursor);
    }

    #[cfg_attr(not(any(ext_presenter, windows)), allow(dead_code))]
    pub(crate) fn repaint(&mut self) {
        if self.visible { self.reconcile(); }
    }

    pub(crate) fn level_frames(&self) -> Vec<LevelFrame<'_>> {
        if !self.visible { return Vec::new(); }
        let n = self.state.borrow().levels.len();
        self.rendered
            .iter()
            .zip(&self.windows)
            .take(n)
            .map_while(|(r, w)| {
                let r = r.as_ref()?;
                Some(LevelFrame { geom: r.geom, key: LevelKey(r.clone()), buf: w.buffer(), software_shadow: self.shadow.is_some() })
            })
            .collect()
    }
}

pub(crate) struct LevelFrame<'a> {
    pub geom: (i32, i32, u32, u32),
    pub key: LevelKey,
    pub buf: &'a [u8],
    pub software_shadow: bool,
}

#[derive(Clone, PartialEq)]
pub(crate) struct LevelKey(LevelRender);

#[cfg(ext_presenter)]
thread_local! {
    static HOST_WORK_AREA: std::cell::Cell<Option<(i32, i32, i32, i32)>> = const { std::cell::Cell::new(None) };
    static HOST_MENU_SCALE: std::cell::Cell<Option<f32>> = const { std::cell::Cell::new(None) };
}

#[cfg(ext_presenter)]
pub(crate) fn set_host_menu_scale(scale: Option<f32>) { HOST_MENU_SCALE.with(|c| c.set(scale)); }

#[cfg(ext_presenter)]
pub(crate) fn set_host_work_area(area: Option<(i32, i32, i32, i32)>) { HOST_WORK_AREA.with(|c| c.set(area)); }

impl WindowMouse for MenuState {
    fn on_message(&mut self, _hwnd: HWND, msg: u32, _wparam: WPARAM, lparam: LPARAM) -> Option<LRESULT> {
        let v = lparam.0 as u32;
        let (sx, sy) = (self.capture_origin.0 + (v & 0xFFFF) as i16 as i32, self.capture_origin.1 + ((v >> 16) & 0xFFFF) as i16 as i32);
        match msg {
            WM_MOUSEMOVE => { self.pointer_move(sx, sy); Some(LRESULT(0)) }
            WM_LBUTTONDOWN => { self.pointer_left_press(sx, sy); Some(LRESULT(0)) }
            WM_RBUTTONDOWN => { self.close(); Some(LRESULT(0)) }
            WM_SETCURSOR => {
                unsafe { if let Ok(c) = LoadCursorW(None, IDC_ARROW) { SetCursor(c); } }
                Some(LRESULT(1))
            }
            _ => None,
        }
    }
}

#[cfg(windows)]
pub fn set_clipboard_text(text: &str) {
    if let Err(e) = try_set_clipboard_text(text) { tracing::warn!("写剪贴板失败: {e}"); }
}

#[cfg(windows)]
pub fn try_set_clipboard_text(text: &str) -> anyhow::Result<()> {
    use windows::Win32::Foundation::{GlobalFree, HANDLE};
    use windows::Win32::System::DataExchange::{CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData};
    use windows::Win32::System::Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock};
    use windows::Win32::System::Ole::CF_UNICODETEXT;
    if text.is_empty() { return Ok(()); }
    let mut opened = false;
    for i in 0..5 {
        if unsafe { OpenClipboard(HWND::default()) }.is_ok() { opened = true; break; }
        if i < 4 { std::thread::sleep(std::time::Duration::from_millis(10)); }
    }
    if !opened { anyhow::bail!("OpenClipboard 失败"); }
    let res = unsafe {
        let _ = EmptyClipboard();
        let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
        match GlobalAlloc(GMEM_MOVEABLE, wide.len() * 2) {
            Ok(hmem) => {
                let ptr = GlobalLock(hmem) as *mut u16;
                if ptr.is_null() {
                    let _ = GlobalFree(hmem);
                    Err(anyhow::anyhow!("GlobalLock 失败"))
                } else {
                    std::ptr::copy_nonoverlapping(wide.as_ptr(), ptr, wide.len());
                    let _ = GlobalUnlock(hmem);
                    SetClipboardData(CF_UNICODETEXT.0 as u32, HANDLE(hmem.0))
                        .map(|_| ())
                        .map_err(|e| { let _ = GlobalFree(hmem); anyhow::anyhow!("SetClipboardData 失败: {e}") })
                }
            }
            Err(e) => Err(anyhow::anyhow!("GlobalAlloc 失败: {e}")),
        }
    };
    unsafe { let _ = CloseClipboard(); }
    res
}

#[cfg(target_os = "macos")]
pub fn set_clipboard_text(text: &str) {
    if let Err(e) = try_set_clipboard_text(text) { tracing::warn!("写剪贴板失败: {e}"); }
}

#[cfg(target_os = "macos")]
pub fn try_set_clipboard_text(text: &str) -> anyhow::Result<()> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new("/usr/bin/pbcopy")
        .env("LANG", "en_US.UTF-8")
        .env("LC_ALL", "en_US.UTF-8")
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| anyhow::anyhow!("pbcopy 启动失败: {e}"))?;
    if let Some(stdin) = child.stdin.as_mut() {
        stdin.write_all(text.as_bytes()).map_err(|e| anyhow::anyhow!("pbcopy 写入失败: {e}"))?;
    }
    let status = child.wait()?;
    if !status.success() { anyhow::bail!("pbcopy 退出码非零: {status}"); }
    Ok(())
}

#[cfg(not(any(windows, target_os = "macos")))]
pub fn set_clipboard_text(_text: &str) {}

#[cfg(not(any(windows, target_os = "macos")))]
pub fn try_set_clipboard_text(_text: &str) -> anyhow::Result<()> {
    anyhow::bail!("写剪贴板：当前平台暂未支持")
}

fn place_menu(anchor: &MenuAnchor, ax: i32, ay: i32, w: u32, h: u32, wa: Option<(i32, i32, i32, i32)>, scale: f32) -> (i32, i32) {
    match anchor.placement {
        MenuPlacement::Below => (ax, ay),
        MenuPlacement::Above => {
            let up = ay - h as i32;
            (ax, if wa.is_none_or(|(_, top, _, _)| up >= top) { up } else { anchor.bottom })
        }
        MenuPlacement::Side => {
            let gap = (SIDE_GAP_DP * scale).round() as i32;
            let fits_r = wa.is_none_or(|(_, _, right, _)| anchor.right + gap + w as i32 <= right);
            let fits_l = wa.is_none_or(|(left, _, _, _)| ax - gap - w as i32 >= left);
            let x = if fits_r || !fits_l { anchor.right + gap } else { ax - gap - w as i32 };
            let up = anchor.bottom - h as i32;
            (x, if wa.is_none_or(|(_, top, _, _)| up >= top) { up } else { ay })
        }
    }
}

fn work_area_of(x: i32, y: i32) -> Option<(i32, i32, i32, i32)> {
    #[cfg(windows)]
    if let Some(wa) = crate::sys::work_area_at(x, y) { return Some(wa); }
    #[cfg(ext_presenter)]
    if let Some(wa) = HOST_WORK_AREA.with(|c| c.get()) { return Some(wa); }
    let _ = (x, y);
    None
}

fn clamp_to_work_area(x: i32, y: i32, w: u32, h: u32) -> (i32, i32) {
    let Some((left, top, right, bottom)) = work_area_of(x, y) else { return (x, y) };
    let (wi, hi) = (w as i32, h as i32);
    let nx = x.min(right - wi).max(left);
    let ny = (if y + hi > bottom { (y - hi).max(top) } else { y }).max(top);
    (nx, ny)
}

fn place_child(parent_origin: (i32, i32), parent_size: (u32, u32), parent_item: Option<Rect>, child_size: (u32, u32), scale: f32, prefer_left: bool) -> (i32, i32, bool) {
    place_child_in_area(parent_origin, parent_size, parent_item, child_size, scale, prefer_left, work_area_of(parent_origin.0, parent_origin.1))
}

fn place_child_in_area(parent_origin: (i32, i32), parent_size: (u32, u32), parent_item: Option<Rect>, child_size: (u32, u32), scale: f32, prefer_left: bool, work_area: Option<(i32, i32, i32, i32)>) -> (i32, i32, bool) {
    let ((pox, poy), (pw, _), (cw, ch)) = (parent_origin, parent_size, (child_size.0 as i32, child_size.1 as i32));
    let (overlap, pad_top) = ((3.0 * scale) as i32, (4.0 * scale) as i32);
    let (x_right, x_left) = (pox + pw as i32 - overlap, pox - cw + overlap);
    let mut y = poy + parent_item.map_or(0, |r| r.y as i32) - pad_top;
    let (x, went_left) = match work_area {
        Some((left, top, right, bottom)) => {
            let (fits_r, fits_l) = (x_right + cw <= right, x_left >= left);
            let (x, went_left) = if prefer_left {
                if fits_l { (x_left, true) } else { (x_right, false) }
            } else if fits_r {
                (x_right, false)
            } else {
                (x_left, true)
            };
            y = y.min(bottom - ch).max(top);
            (x.max(left), went_left)
        }
        None => (if prefer_left { x_left } else { x_right }, prefer_left),
    };
    (x, y, went_left)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manager::MenuPointerEvent as E;
    use std::sync::mpsc::channel;

    const WA: Option<(i32, i32, i32, i32)> = Some((0, 0, 1920, 1040));
    const GAP: i32 = SIDE_GAP_DP as i32;

    fn leaf(label: &str) -> MenuItemSpec { MenuItemSpec::leaf(label, MenuKind::Copy, true, false) }

    #[test]
    fn placement_child_flip_and_render_plan() {
        assert_eq!(place_menu(&MenuAnchor::at_point(500, 400), 500, 400, 200, 300, WA, 1.0), (500, 400));
        assert_eq!(place_menu(&MenuAnchor::above_rect(1700, 900, 930), 1700, 900, 200, 300, WA, 1.0), (1700, 600));
        assert_eq!(place_menu(&MenuAnchor::above_rect(100, 10, 40), 100, 10, 200, 300, WA, 1.0), (100, 40));
        assert_eq!(place_menu(&MenuAnchor::beside_rect(20, 500, 50, 700), 20, 500, 200, 300, WA, 1.0), (50 + GAP, 400));
        assert_eq!(place_menu(&MenuAnchor::beside_rect(1870, 600, 1900, 800), 1870, 600, 200, 300, WA, 1.0), (1870 - GAP - 200, 500));
        assert_eq!(place_menu(&MenuAnchor::beside_rect(100, 300, 130, 500), 100, 300, 200, 300, Some((0, 0, 150, 1040)), 1.0), (130 + GAP, 200));
        assert_eq!(place_menu(&MenuAnchor::beside_rect(20, 12, 50, 144), 20, 12, 200, 300, WA, 1.0), (50 + GAP, 12));
        let (x2, _) = place_menu(&MenuAnchor::beside_rect(400, 500, 430, 700), 400, 500, 200, 300, WA, 2.0);
        assert_eq!(x2 - 430, GAP * 2);

        let (x, _, wl) = place_child_in_area((1800, 100), (150, 400), None, (200, 300), 1.0, false, WA);
        assert!(wl && x + 200 <= 1920);
        assert_eq!(place_child_in_area((1000, 100), (150, 400), None, (200, 300), 1.0, true, WA), (803, 96, true));
        assert_eq!(place_child_in_area((50, 100), (150, 400), None, (200, 300), 1.0, true, WA), (197, 96, false));

        let base = LevelRender { items: vec![leaf("a"), leaf("b")], selected: 0, geom: (100, 200, 80, 40) };
        assert_eq!(plan_render(None, &base), (true, true));
        assert_eq!(plan_render(Some(&base), &base), (false, false));
        assert_eq!(plan_render(Some(&base), &LevelRender { selected: 1, ..base.clone() }), (true, false));
        assert_eq!(plan_render(Some(&base), &LevelRender { items: vec![leaf("x")], ..base.clone() }), (true, false));
        assert_eq!(plan_render(Some(&base), &LevelRender { geom: (150, 200, 80, 40), ..base.clone() }), (false, true));
        assert_eq!(plan_render(Some(&base), &LevelRender { geom: (100, 200, 120, 40), ..base.clone() }), (true, true));
    }

    #[test]
    fn outside_press_host_pointer_and_hover_clearing() {
        assert!(!press_edge(true, true) && !press_edge(true, false) && press_edge(false, true) && !press_edge(false, false));
        assert!(is_right_press(false, true, false) && !is_right_press(true, true, false) && is_right_press(true, false, true));

        assert_eq!(host_pointer_step(false, true, (true, false, false), false, (5, 5), Some((5, 5))), Some(E::LeftPress));
        assert_eq!(host_pointer_step(false, true, (false, true, false), false, (5, 5), Some((5, 5))), Some(E::RightPress));
        assert_eq!(host_pointer_step(false, true, (false, false, true), false, (5, 5), Some((5, 5))), Some(E::OtherPress));
        assert_eq!(host_pointer_step(false, true, (true, false, false), true, (5, 5), Some((5, 5))), Some(E::RightPress));
        assert_eq!(host_pointer_step(true, true, (true, false, false), false, (5, 5), Some((5, 5))), None);
        assert_eq!(host_pointer_step(true, true, (true, false, false), false, (9, 5), Some((5, 5))), Some(E::Move));
        assert_eq!(host_pointer_step(false, false, (false, false, false), false, (5, 5), None), None);

        let (tx, rx) = channel();
        let mut m = PopupMenu::new_host(tx).unwrap();
        set_menu_visible(false);
        m.show(vec![leaf("x")], MenuAnchor::at_point(30, 40));
        assert!(menu_visible() && m.level_frames().len() == 1 && (m.level_frames()[0].geom.0, m.level_frames()[0].geom.1) == (30, 40));
        m.on_pointer(E::RightPress, 0, 0);
        assert!(!m.is_visible() && !menu_visible() && format!("{:?}", rx.try_iter().collect::<Vec<_>>()).contains("MenuClose"));

        // Two-level hover clearing never touches parent highlight or closes submenu.
        let (tx2, _rx2) = channel();
        let child = vec![leaf("c0"), leaf("c1")];
        let mut lv0 = Level::new(vec![MenuItemSpec::submenu("s", child.clone()), leaf("other")], 0);
        (lv0.origin, lv0.size) = ((0, 0), (100, 100));
        lv0.item_rects = vec![(0, Rect { x: 0.0, y: 0.0, w: 100.0, h: 20.0 }), (1, Rect { x: 0.0, y: 20.0, w: 100.0, h: 20.0 })];
        let mut lv1 = Level::new(child, 1);
        (lv1.origin, lv1.size) = ((200, 0), (100, 100));
        lv1.item_rects = vec![(0, Rect { x: 0.0, y: 10.0, w: 100.0, h: 20.0 }), (1, Rect { x: 0.0, y: 30.0, w: 100.0, h: 20.0 })];
        let mut st = MenuState { levels: vec![lv0, lv1], capture_origin: (0, 0), dirty: false, closed: false, events: tx2 };
        let mv = |st: &mut MenuState, x: i32, y: i32| {
            st.on_message(HWND::default(), WM_MOUSEMOVE, WPARAM(0), LPARAM((((y & 0xFFFF) << 16) | (x & 0xFFFF)) as isize));
        };
        mv(&mut st, 50, 50);
        assert_eq!((st.levels[0].selected, st.levels[1].selected, st.levels.len()), (0, 1, 2));
        mv(&mut st, 250, 5);
        assert_eq!((st.levels[0].selected, st.levels[1].selected, st.levels.len()), (0, NONE_SEL, 2));
        st.levels[1].selected = 1;
        mv(&mut st, 500, 500);
        assert_eq!((st.levels[0].selected, st.levels[1].selected), (0, NONE_SEL));
        st.levels.truncate(1);
        st.levels[0].selected = 1;
        mv(&mut st, 500, 500);
        assert_eq!(st.levels[0].selected, NONE_SEL);
    }
}
