//! 精简 View 盒模型（measure → arrange → paint + 命中矩形提取）。

use crate::text::{ColorRun, TextBackend, TextStyle};
use std::cell::RefCell;
use std::collections::HashMap;
use std::time::{Duration, Instant};
use tiny_skia::{
    Color, FillRule, LineCap, Paint, PathBuilder, PixmapMut, Stroke, StrokeDash, Transform,
};
use wind_theme::schema::Dim;

type ShadowKey = (i32, i32, i32, i32, i32, i32);
const SHADOW_Q: f32 = 4.0;
const SHADOW_CACHE_CAP: usize = 32;
pub const SHADOW_IDLE_EVICT_AFTER: Duration = Duration::from_secs(30);

#[derive(Default)]
struct ShadowCache {
    masks: HashMap<ShadowKey, ShadowMask>,
    last_use: Option<Instant>,
}

struct ShadowMask {
    alpha: Vec<u8>,
    w: i32,
    h: i32,
    pad: i32,
}

thread_local! {
    static SHADOW_CACHE: RefCell<ShadowCache> = RefCell::new(ShadowCache::default());
}

fn with_shadow_mask<R>(
    bw: f32,
    bh: f32,
    radius: f32,
    blur: f32,
    phase_x: f32,
    phase_y: f32,
    f: impl FnOnce(&ShadowMask) -> R,
) -> Option<R> {
    let q = |v: f32| (v * SHADOW_Q).round() as i32;
    let key = (q(bw), q(bh), q(radius), q(blur), q(phase_x), q(phase_y));
    SHADOW_CACHE.with(|c| {
        let mut cache = c.borrow_mut();
        if let Some(m) = cache.masks.get(&key) {
            let r = f(m);
            cache.last_use = Some(Instant::now());
            return Some(r);
        }
        let mask = build_shadow_mask(bw, bh, radius, blur, phase_x, phase_y)?;
        if cache.masks.len() >= SHADOW_CACHE_CAP {
            cache.masks.clear();
        }
        cache.last_use = Some(Instant::now());
        Some(f(cache.masks.entry(key).or_insert(mask)))
    })
}

pub fn paint_cache_next_deadline() -> Option<Instant> {
    SHADOW_CACHE.with(|c| c.borrow().last_use.map(|t| t + SHADOW_IDLE_EVICT_AFTER))
}

pub fn paint_cache_evict_if_idle(now: Instant) -> bool {
    SHADOW_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.last_use.is_some_and(|t| now.saturating_duration_since(t) >= SHADOW_IDLE_EVICT_AFTER) {
            *c = ShadowCache::default();
            return true;
        }
        false
    })
}

fn build_shadow_mask(bw: f32, bh: f32, radius: f32, blur: f32, px: f32, py: f32) -> Option<ShadowMask> {
    let sigma = (blur * (blur + 2.0)).max(0.0).sqrt();
    let pad = (3.0 * sigma).ceil() as i32 + 2;
    let (tw, th) = (bw.ceil() as i32 + 2 * pad, bh.ceil() as i32 + 2 * pad);
    if tw < 1 || th < 1 {
        return None;
    }
    let mut tmp = vec![0u8; (tw * th * 4) as usize];
    {
        let mut pm = PixmapMut::from_bytes(&mut tmp, tw as u32, th as u32)?;
        let path = round_rect_path(pad as f32 + px, pad as f32 + py, bw, bh, radius.max(0.0))?;
        pm.fill_path(&path, &aa_paint([0, 0, 0, 255]), FillRule::Winding, Transform::identity(), None);
    }
    let mut alpha: Vec<u8> = tmp.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
    let r = blur.round() as i32;
    if r > 0 {
        for _ in 0..3 {
            box_blur_alpha(&mut alpha, tw, th, r);
        }
    }
    Some(ShadowMask { alpha, w: tw, h: th, pad })
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Edges {
    pub l: f32,
    pub t: f32,
    pub r: f32,
    pub b: f32,
}

impl Edges {
    pub fn all(v: f32) -> Self { Self { l: v, t: v, r: v, b: v } }
    pub fn xy(x: f32, y: f32) -> Self { Self { l: x, t: y, r: x, b: y } }
    fn w(&self) -> f32 { self.l + self.r }
    fn h(&self) -> f32 { self.t + self.b }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layout {
    Row,
    Column,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Align {
    Start,
    Center,
    End,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }

    pub fn intersect(&self, o: &Rect) -> Option<Rect> {
        let (x0, y0) = (self.x.max(o.x), self.y.max(o.y));
        let (x1, y1) = ((self.x + self.w).min(o.x + o.w), (self.y + self.h).min(o.y + o.h));
        (x1 > x0 && y1 > y0).then_some(Rect { x: x0, y: y0, w: x1 - x0, h: y1 - y0 })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LeftBar {
    pub color: [u8; 4],
    pub width: f32,
    pub height_ratio: f32,
    pub offset: f32,
}

pub struct View {
    pub layout: Layout,
    pub margin: Edges,
    pub padding: Edges,
    pub gap: f32,
    pub cross_align: Align,
    pub main_align: Align,
    pub fixed_w: Option<f32>,
    pub fixed_h: Option<f32>,
    pub min_w: Option<f32>,
    pub min_h: Option<f32>,
    pub bg: Option<[u8; 4]>,
    pub corner_radius: f32,
    pub border: Option<([u8; 4], f32)>,
    pub dashed_border: bool,
    pub dotted_underline: Option<([u8; 4], f32)>,
    pub text: Option<String>,
    pub text_color: [u8; 4],
    pub color_runs: Vec<ColorRun>,
    pub font_size: Option<f32>,
    pub font_weight: Option<i32>,
    pub font_family: Option<String>,
    pub text_align: Align,
    pub caret_at: Option<usize>,
    pub caret_w: f32,
    pub left_bar: Option<LeftBar>,
    pub circle_bg: Option<[u8; 4]>,
    pub children: Vec<View>,
    pub grow: bool,
    pub fill_cross: bool,
    pub clip_corners: bool,
    pub tag: i32,
    mw: f32,
    mh: f32,
    rect: Rect,
}

impl Default for View {
    fn default() -> Self {
        Self {
            layout: Layout::Row,
            margin: Edges::default(),
            padding: Edges::default(),
            gap: 0.0,
            cross_align: Align::Start,
            main_align: Align::Start,
            fixed_w: None,
            fixed_h: None,
            min_w: None,
            min_h: None,
            bg: None,
            corner_radius: 0.0,
            border: None,
            dashed_border: false,
            dotted_underline: None,
            text: None,
            text_color: [0, 0, 0, 255],
            color_runs: Vec::new(),
            font_size: None,
            font_weight: None,
            font_family: None,
            text_align: Align::Start,
            caret_at: None,
            caret_w: 1.0,
            left_bar: None,
            circle_bg: None,
            children: Vec::new(),
            grow: false,
            fill_cross: false,
            clip_corners: false,
            tag: -1,
            mw: 0.0,
            mh: 0.0,
            rect: Rect::default(),
        }
    }
}

impl View {
    pub fn leaf(text: impl Into<String>, color: [u8; 4]) -> Self {
        Self { text: Some(text.into()), text_color: color, ..Default::default() }
    }
    pub fn container(layout: Layout) -> Self { Self { layout, ..Default::default() } }
    pub fn spacer() -> Self { Self { grow: true, ..Default::default() } }
    pub fn grow(mut self) -> Self { self.grow = true; self }
    pub fn clip_to_corners(mut self) -> Self { self.clip_corners = true; self }
    pub fn fill_cross(mut self) -> Self { self.fill_cross = true; self }
    pub fn pad(mut self, e: Edges) -> Self { self.padding = e; self }
    pub fn margin(mut self, e: Edges) -> Self { self.margin = e; self }
    pub fn gap(mut self, g: f32) -> Self { self.gap = g; self }
    pub fn cross(mut self, a: Align) -> Self { self.cross_align = a; self }
    pub fn main(mut self, a: Align) -> Self { self.main_align = a; self }
    pub fn bg(mut self, c: [u8; 4]) -> Self { self.bg = Some(c); self }
    pub fn radius(mut self, r: f32) -> Self { self.corner_radius = r; self }
    pub fn border(mut self, c: [u8; 4], w: f32) -> Self { self.border = Some((c, w)); self }
    pub fn dashed_border(mut self, dashed: bool) -> Self { self.dashed_border = dashed; self }
    pub fn dotted_underline(mut self, c: [u8; 4], w: f32) -> Self { self.dotted_underline = Some((c, w)); self }
    pub fn color_runs(mut self, runs: Vec<ColorRun>) -> Self { self.color_runs = runs; self }
    pub fn text_align(mut self, a: Align) -> Self { self.text_align = a; self }
    pub fn font_size(mut self, px: f32) -> Self { self.font_size = Some(px); self }
    pub fn font_weight(mut self, w: i32) -> Self { self.font_weight = (w > 0).then_some(w); self }
    pub fn font_family(mut self, f: Option<String>) -> Self {
        self.font_family = f.filter(|s| !s.trim().is_empty());
        self
    }
    pub fn left_bar(mut self, bar: LeftBar) -> Self { self.left_bar = Some(bar); self }
    pub fn circle_bg(mut self, color: [u8; 4]) -> Self { self.circle_bg = Some(color); self }
    pub fn tag(mut self, t: i32) -> Self { self.tag = t; self }
    pub fn fixed_h(mut self, h: f32) -> Self { self.fixed_h = Some(h); self }
    pub fn fixed_w(mut self, w: f32) -> Self { self.fixed_w = Some(w); self }
    pub fn min_w(mut self, w: f32) -> Self { self.min_w = (w > 0.0).then_some(w); self }
    pub fn min_h(mut self, h: f32) -> Self { self.min_h = (h > 0.0).then_some(h); self }
    pub fn child(mut self, c: View) -> Self { self.children.push(c); self }

    pub fn caret_at(mut self, byte_pos: usize, width: f32) -> Self {
        self.caret_at = Some(match &self.text {
            Some(t) => {
                let mut p = byte_pos.min(t.len());
                while p > 0 && !t.is_char_boundary(p) {
                    p -= 1;
                }
                p
            }
            None => 0,
        });
        self.caret_w = width.round().max(1.0);
        self
    }

    fn margin_box(&self) -> (f32, f32) {
        (self.mw + self.margin.w(), self.mh + self.margin.h())
    }

    pub fn layout(&mut self, x: f32, y: f32, tr: &dyn TextBackend) {
        self.measure(tr);
        self.arrange(x, y);
    }

    fn text_style(&self, tr: &dyn TextBackend) -> TextStyle<'_> {
        TextStyle {
            family: self.font_family.as_deref(),
            size: self.font_size.unwrap_or(tr.base_size()),
            weight: self.font_weight.unwrap_or(0),
        }
    }

    fn measure(&mut self, tr: &dyn TextBackend) {
        let (cw, ch) = if let Some(t) = &self.text {
            let m = tr.measure(t, &self.text_style(tr));
            (m.width, m.height)
        } else {
            let (mut main, mut cross) = (0.0f32, 0.0f32);
            let horiz = self.layout == Layout::Row;
            for c in &mut self.children {
                c.measure(tr);
                let (mw, mh) = c.margin_box();
                let (cm, cc) = if horiz { (mw, mh) } else { (mh, mw) };
                main += cm;
                cross = cross.max(cc);
            }
            if self.children.len() > 1 {
                main += self.gap * (self.children.len() - 1) as f32;
            }
            if horiz { (main, cross) } else { (cross, main) }
        };
        let mut w = self.fixed_w.unwrap_or(cw + self.padding.w());
        let mut h = self.fixed_h.unwrap_or(ch + self.padding.h());
        if let Some(minw) = self.min_w { w = w.max(minw); }
        if let Some(minh) = self.min_h { h = h.max(minh); }
        self.mw = w;
        self.mh = h;
    }

    fn arrange(&mut self, x: f32, y: f32) {
        self.rect = Rect { x, y, w: self.mw, h: self.mh };
        if self.children.is_empty() {
            return;
        }
        let (cx0, cy0) = (x + self.padding.l, y + self.padding.t);
        let (content_w, content_h) = (self.mw - self.padding.w(), self.mh - self.padding.h());
        let horiz = self.layout == Layout::Row;
        let gap_total = self.gap * self.children.len().saturating_sub(1) as f32;
        let growers = self.children.iter().filter(|c| c.grow).count();
        let used: f32 = self
            .children
            .iter()
            .map(|c| {
                let (mw, mh) = c.margin_box();
                if horiz { mw } else { mh }
            })
            .sum::<f32>()
            + gap_total;
        let content_main = if horiz { content_w } else { content_h };
        let content_cross = if horiz { content_h } else { content_w };

        if growers > 0 {
            let extra = (content_main - used).max(0.0) / growers as f32;
            for c in self.children.iter_mut().filter(|c| c.grow) {
                if horiz { c.mw += extra; } else { c.mh += extra; }
            }
        }
        if !horiz {
            for c in self.children.iter_mut().filter(|c| c.fill_cross) {
                c.mw = (content_w - c.margin.w()).max(c.mw);
            }
        }
        let start_slack = if growers > 0 {
            0.0
        } else {
            let slack = content_main - used;
            match self.main_align {
                Align::Start => 0.0,
                Align::Center => (slack * 0.5).max(0.0),
                Align::End => slack.max(0.0),
            }
        };
        let mut cursor = (if horiz { cx0 } else { cy0 }) + start_slack;
        for c in &mut self.children {
            let (cmw, cmh) = c.margin_box();
            let (c_main, c_cross) = if horiz { (cmw, cmh) } else { (cmh, cmw) };
            let cross_off = match self.cross_align {
                Align::Start => 0.0,
                Align::Center => (content_cross - c_cross) * 0.5,
                Align::End => content_cross - c_cross,
            };
            if horiz {
                c.arrange(cursor + c.margin.l, cy0 + cross_off + c.margin.t);
            } else {
                c.arrange(cx0 + cross_off + c.margin.l, cursor + c.margin.t);
            }
            cursor += c_main + self.gap;
        }
    }

    pub fn measured_size(&self) -> (f32, f32) {
        (self.mw, self.mh)
    }

    pub fn collect_hits(&self, out: &mut Vec<(i32, Rect)>) {
        if self.tag >= 0 {
            out.push((self.tag, self.rect));
        }
        for c in &self.children {
            c.collect_hits(out);
        }
    }

    fn paint_border(&self, buf: &mut [u8], buf_w: u32, buf_h: u32, bc: [u8; 4], bw: f32) {
        let r = self.rect;
        if self.dashed_border {
            stroke_dashed_rounded(buf, buf_w, buf_h, r.x, r.y, r.w, r.h, bc, self.corner_radius, bw);
        } else {
            fill_ring(buf, buf_w, buf_h, r.x, r.y, r.w, r.h, bc, self.corner_radius, bw);
        }
    }

    pub fn paint(&self, buf: &mut [u8], buf_w: u32, buf_h: u32, tr: &dyn TextBackend) {
        let r = self.rect;
        if let Some(bg) = self.bg {
            fill_rounded(buf, buf_w, buf_h, r.x, r.y, r.w, r.h, bg, self.corner_radius);
        }
        if let Some(bar) = self.left_bar {
            let bh = (r.h * bar.height_ratio).max(2.0);
            fill_rounded(
                buf, buf_w, buf_h, r.x + bar.offset, r.y + (r.h - bh) * 0.5,
                bar.width, bh, bar.color, bar.width * 0.5,
            );
        }
        if let Some(color) = self.circle_bg {
            fill_circle(buf, buf_w, buf_h, r.x + r.w * 0.5, r.y + r.h * 0.5, r.w.min(r.h) * 0.5, color);
        }
        let round_clip = self.clip_corners && self.corner_radius > 0.0;
        let corner_saved = round_clip.then(|| CornerSave::take(buf, buf_w, buf_h, r, self.corner_radius)).flatten();
        if !round_clip && let Some((bc, bw)) = self.border {
            self.paint_border(buf, buf_w, buf_h, bc, bw);
        }
        if let Some((uc, uw)) = self.dotted_underline {
            paint_dotted_underline(buf, buf_w, buf_h, r.x, r.y + r.h, r.w, uc, uw);
        }
        if let Some(t) = &self.text {
            let ts = self.text_style(tr);
            let m = tr.measure(t, &ts);
            let cx0 = r.x + self.padding.l;
            let tx = match self.text_align {
                Align::Start => cx0,
                Align::Center => cx0 + (r.w - self.padding.w() - m.width) * 0.5,
                Align::End => cx0 + r.w - self.padding.w() - m.width,
            }
            .max(r.x);
            let ty = (r.y + self.padding.t + (r.h - self.padding.h() - m.height) * 0.5).max(r.y);
            let _ = if self.color_runs.is_empty() {
                tr.draw(buf, buf_w, buf_h, tx, ty, t, &ts, self.text_color)
            } else {
                tr.draw_runs(buf, buf_w, buf_h, tx, ty, t, &ts, self.text_color, &self.color_runs)
            };
            if let Some(cp) = self.caret_at {
                let hw = if cp == 0 { 0.0 } else { tr.measure(&t[..cp], &ts).width };
                fill_rounded(buf, buf_w, buf_h, tx + hw, ty, self.caret_w, m.height, self.text_color, 0.0);
            }
        }
        for c in &self.children {
            c.paint(buf, buf_w, buf_h, tr);
        }
        if let Some(saved) = corner_saved {
            saved.restore(buf, buf_w);
        }
        if round_clip && let Some((bc, bw)) = self.border {
            self.paint_border(buf, buf_w, buf_h, bc, bw);
        }
    }
}

struct SavedCornerBlock {
    right: bool,
    bottom: bool,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    saved: Vec<u8>,
}

struct CornerSave {
    sx: f32,
    sy: f32,
    sw: f32,
    sh: f32,
    radius: f32,
    k: u32,
    blocks: Vec<SavedCornerBlock>,
}

impl CornerSave {
    fn take(buf: &[u8], buf_w: u32, buf_h: u32, rect: Rect, radius: f32) -> Option<Self> {
        let (sx, sy, sw, sh) = snap_to_pixels(rect.x, rect.y, rect.w, rect.h);
        if sw < 1.0 || sh < 1.0 {
            return None;
        }
        let (mw, mh) = (sw as u32, sh as u32);
        let k = (radius.round().max(0.0) as u32).min(mw / 2).min(mh / 2).saturating_add(1);
        let cols = [(0, k.min(mw)), (k.max(mw.saturating_sub(k)), mw)];
        let rows = [(0, k.min(mh)), (k.max(mh.saturating_sub(k)), mh)];
        let mut blocks = Vec::with_capacity(4);
        for (ri, &(ya, yb)) in rows.iter().enumerate() {
            for (ci, &(xa, xb)) in cols.iter().enumerate() {
                if xb <= xa || yb <= ya {
                    continue;
                }
                let block = Rect { x: sx + xa as f32, y: sy + ya as f32, w: (xb - xa) as f32, h: (yb - ya) as f32 };
                let Some((x0, y0, x1, y1)) = clamp_px(block, buf_w, buf_h) else { continue };
                let row = ((x1 - x0) * 4) as usize;
                let mut saved = Vec::with_capacity(row * (y1 - y0) as usize);
                for y in y0..y1 {
                    let off = ((y * buf_w + x0) * 4) as usize;
                    saved.extend_from_slice(&buf[off..off + row]);
                }
                blocks.push(SavedCornerBlock {
                    right: ci == 1,
                    bottom: ri == 1,
                    x0,
                    y0,
                    x1,
                    y1,
                    saved,
                });
            }
        }
        (!blocks.is_empty()).then_some(Self { sx, sy, sw, sh, radius, k, blocks })
    }

    fn restore(&self, buf: &mut [u8], buf_w: u32) {
        let (mw, mh) = (self.sw as u32, self.sh as u32);
        let (mkw, mkh) = (self.k.min(mw), self.k.min(mh));
        for SavedCornerBlock { right, bottom, x0, y0, x1, y1, saved } in &self.blocks {
            let (&right, &bottom, &x0, &y0, &x1, &y1) = (right, bottom, x0, y0, x1, y1);
            let mx = self.sx + if right { (mw - mkw) as f32 } else { 0.0 };
            let my = self.sy + if bottom { (mh - mkh) as f32 } else { 0.0 };
            let mut mask = vec![0u8; (mkw * mkh * 4) as usize];
            fill_rounded(&mut mask, mkw, mkh, self.sx - mx, self.sy - my, self.sw, self.sh, [255; 4], self.radius);
            let (bw, bh) = (x1 - x0, y1 - y0);
            for y in 0..bh {
                for x in 0..bw {
                    let (ax, ay) = ((x0 + x) as f32 - mx, (y0 + y) as f32 - my);
                    let cov = if ax < 0.0 || ay < 0.0 || ax >= mkw as f32 || ay >= mkh as f32 {
                        0
                    } else {
                        mask[((ay as u32 * mkw + ax as u32) * 4 + 3) as usize] as i32
                    };
                    if cov == 255 {
                        continue;
                    }
                    let dst = (((y0 + y) * buf_w + x0 + x) * 4) as usize;
                    let src = ((y * bw + x) * 4) as usize;
                    for c in 0..4 {
                        let (cur, old) = (buf[dst + c] as i32, saved[src + c] as i32);
                        buf[dst + c] = (old + ((cur - old) * cov + 127) / 255) as u8;
                    }
                }
            }
        }
    }
}

fn clamp_px(r: Rect, buf_w: u32, buf_h: u32) -> Option<(u32, u32, u32, u32)> {
    let x0 = r.x.floor().max(0.0) as u32;
    let y0 = r.y.floor().max(0.0) as u32;
    let x1 = (r.x + r.w).ceil().max(0.0).min(buf_w as f32) as u32;
    let y1 = (r.y + r.h).ceil().max(0.0).min(buf_h as f32) as u32;
    (x1 > x0 && y1 > y0 && x0 < buf_w && y0 < buf_h).then_some((x0, y0, x1.min(buf_w), y1.min(buf_h)))
}

const KAPPA: f32 = 0.552_284_8;

#[inline]
fn aa_paint(color: [u8; 4]) -> Paint<'static> {
    let mut paint = Paint { anti_alias: true, ..Default::default() };
    paint.set_color(Color::from_rgba8(color[2], color[1], color[0], color[3]));
    paint
}

fn snap_to_pixels(x: f32, y: f32, w: f32, h: f32) -> (f32, f32, f32, f32) {
    let (x0, y0) = (x.round(), y.round());
    (x0, y0, (x + w).round() - x0, (y + h).round() - y0)
}

#[allow(clippy::too_many_arguments)]
pub fn fill_rounded(buf: &mut [u8], buf_w: u32, buf_h: u32, x: f32, y: f32, w: f32, h: f32, color: [u8; 4], radius: f32) {
    if color[3] == 0 || buf_w == 0 || buf_h == 0 {
        return;
    }
    let (x, y, w, h) = snap_to_pixels(x, y, w, h);
    if w <= 0.0 || h <= 0.0 {
        return;
    }
    if let (Some(path), Some(mut pm)) = (round_rect_path(x, y, w, h, radius.round().max(0.0)), PixmapMut::from_bytes(buf, buf_w, buf_h)) {
        pm.fill_path(&path, &aa_paint(color), FillRule::Winding, Transform::identity(), None);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn fill_circle(buf: &mut [u8], buf_w: u32, buf_h: u32, cx: f32, cy: f32, r: f32, color: [u8; 4]) {
    if color[3] == 0 || r <= 0.0 || buf_w == 0 || buf_h == 0 {
        return;
    }
    let mut pb = PathBuilder::new();
    pb.push_circle(cx, cy, r);
    if let (Some(path), Some(mut pm)) = (pb.finish(), PixmapMut::from_bytes(buf, buf_w, buf_h)) {
        pm.fill_path(&path, &aa_paint(color), FillRule::Winding, Transform::identity(), None);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn paint_blur_shadow(
    buf: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    box_x: f32,
    box_y: f32,
    box_w: f32,
    box_h: f32,
    radius: f32,
    blur: f32,
    spread: f32,
    off_x: f32,
    off_y: f32,
    color: [u8; 4],
) {
    if color[3] == 0 || buf_w == 0 || buf_h == 0 {
        return;
    }
    let (bw, bh) = (box_w + 2.0 * spread, box_h + 2.0 * spread);
    let (bx, by) = (box_x + off_x - spread, box_y + off_y - spread);
    if bw <= 0.0 || bh <= 0.0 {
        return;
    }
    let (cr, cg, cb, ca) = (color[0] as u32, color[1] as u32, color[2] as u32, color[3] as u32);
    with_shadow_mask(bw, bh, radius, blur, bx - bx.floor(), by - by.floor(), |mask| {
        let (dx0, dy0) = (bx.floor() as i32 - mask.pad, by.floor() as i32 - mask.pad);
        for ty in 0..mask.h {
            let dy = dy0 + ty;
            if dy < 0 || dy >= buf_h as i32 {
                continue;
            }
            for tx in 0..mask.w {
                let fa = mask.alpha[(ty * mask.w + tx) as usize] as u32 * ca / 255;
                if fa == 0 {
                    continue;
                }
                let dx = dx0 + tx;
                if dx < 0 || dx >= buf_w as i32 {
                    continue;
                }
                let off = ((dy * buf_w as i32 + dx) * 4) as usize;
                let inv = 255 - fa;
                let blend = |src: u32, dst: u8| ((src * 255 + dst as u32 * inv) / 255) as u8;
                buf[off] = blend(cb * fa / 255, buf[off]);
                buf[off + 1] = blend(cg * fa / 255, buf[off + 1]);
                buf[off + 2] = blend(cr * fa / 255, buf[off + 2]);
                buf[off + 3] = blend(fa, buf[off + 3]);
            }
        }
    });
}

pub struct SoftShadow {
    pub ox: f32,
    pub oy: f32,
    pub blur: f32,
    pub spread: f32,
    pub sox: f32,
    pub soy: f32,
    pub color: [u8; 4],
}

impl SoftShadow {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        offset_x: Option<Dim>,
        offset_y: Option<Dim>,
        blur: Option<Dim>,
        spread: Option<Dim>,
        spread_off_x: Option<Dim>,
        spread_off_y: Option<Dim>,
        color: Option<[u8; 4]>,
        scale: f32,
    ) -> Option<SoftShadow> {
        let color = color.filter(|c| c[3] > 0)?;
        let signed = |d: Option<Dim>| d.map(|x| x.resolve(scale, 0.0)).unwrap_or(0.0);
        let sh = SoftShadow {
            ox: signed(offset_x),
            oy: signed(offset_y),
            blur: signed(blur).max(0.0),
            spread: signed(spread).max(0.0),
            sox: signed(spread_off_x),
            soy: signed(spread_off_y),
            color,
        };
        (sh.blur > 0.0 || sh.spread > 0.0 || sh.off_x() != 0.0 || sh.off_y() != 0.0).then_some(sh)
    }

    pub fn off_x(&self) -> f32 { self.ox + self.sox }
    pub fn off_y(&self) -> f32 { self.oy + self.soy }

    pub fn margins(&self) -> (u32, u32, u32, u32) {
        let sigma = (self.blur * (self.blur + 2.0)).max(0.0).sqrt();
        let base = (3.0 * sigma).ceil() + 2.0 + self.spread;
        let (ox, oy) = (self.off_x(), self.off_y());
        (
            (base + (-ox).max(0.0)).ceil() as u32,
            (base + (-oy).max(0.0)).ceil() as u32,
            (base + ox.max(0.0)).ceil() as u32,
            (base + oy.max(0.0)).ceil() as u32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint(&self, buf: &mut [u8], buf_w: u32, buf_h: u32, bx: f32, by: f32, bw: f32, bh: f32, radius: f32) {
        paint_blur_shadow(buf, buf_w, buf_h, bx, by, bw, bh, radius, self.blur, self.spread, self.off_x(), self.off_y(), self.color);
    }
}

fn box_blur_alpha(a: &mut [u8], w: i32, h: i32, r: i32) {
    if r <= 0 || w <= 0 || h <= 0 {
        return;
    }
    let win = (2 * r + 1) as u32;
    let mut tmp = vec![0u8; a.len()];
    for y in 0..h {
        let row = (y * w) as usize;
        let mut sum: u32 = (-r..=r).map(|k| a[row + k.clamp(0, w - 1) as usize] as u32).sum();
        for x in 0..w {
            tmp[row + x as usize] = (sum / win) as u8;
            sum += a[row + (x + r + 1).clamp(0, w - 1) as usize] as u32;
            sum -= a[row + (x - r).clamp(0, w - 1) as usize] as u32;
        }
    }
    for x in 0..w {
        let xi = x as usize;
        let mut sum: u32 = (-r..=r).map(|k| tmp[(k.clamp(0, h - 1) * w) as usize + xi] as u32).sum();
        for y in 0..h {
            a[(y * w) as usize + xi] = (sum / win) as u8;
            sum += tmp[((y + r + 1).clamp(0, h - 1) * w) as usize + xi] as u32;
            sum -= tmp[((y - r).clamp(0, h - 1) * w) as usize + xi] as u32;
        }
    }
}

fn push_round_rect(pb: &mut PathBuilder, x: f32, y: f32, w: f32, h: f32, radius: f32) {
    if w <= 0.0 || h <= 0.0 {
        return;
    }
    let r = radius.min(w * 0.5).min(h * 0.5).max(0.0);
    if r <= 0.0 {
        if let Some(rect) = tiny_skia::Rect::from_xywh(x, y, w, h) {
            pb.push_rect(rect);
        }
        return;
    }
    let (l, t, rt, b, k) = (x, y, x + w, y + h, r * KAPPA);
    pb.move_to(l + r, t);
    pb.line_to(rt - r, t);
    pb.cubic_to(rt - r + k, t, rt, t + r - k, rt, t + r);
    pb.line_to(rt, b - r);
    pb.cubic_to(rt, b - r + k, rt - r + k, b, rt - r, b);
    pb.line_to(l + r, b);
    pb.cubic_to(l + r - k, b, l, b - r + k, l, b - r);
    pb.line_to(l, t + r);
    pb.cubic_to(l, t + r - k, l + r - k, t, l + r, t);
    pb.close();
}

fn round_rect_path(x: f32, y: f32, w: f32, h: f32, radius: f32) -> Option<tiny_skia::Path> {
    let mut pb = PathBuilder::new();
    push_round_rect(&mut pb, x, y, w, h, radius);
    pb.finish()
}

#[allow(clippy::too_many_arguments)]
pub fn fill_ring(buf: &mut [u8], buf_w: u32, buf_h: u32, x: f32, y: f32, w: f32, h: f32, color: [u8; 4], radius: f32, bw: f32) {
    if color[3] == 0 || bw <= 0.0 || buf_w == 0 || buf_h == 0 {
        return;
    }
    let (x, y, w, h) = snap_to_pixels(x, y, w, h);
    if w <= 0.0 || h <= 0.0 {
        return;
    }
    let radius = radius.round().max(0.0);
    let mut pb = PathBuilder::new();
    push_round_rect(&mut pb, x, y, w, h, radius);
    push_round_rect(&mut pb, x + bw, y + bw, w - 2.0 * bw, h - 2.0 * bw, (radius - bw).max(0.0));
    if let (Some(path), Some(mut pm)) = (pb.finish(), PixmapMut::from_bytes(buf, buf_w, buf_h)) {
        pm.fill_path(&path, &aa_paint(color), FillRule::EvenOdd, Transform::identity(), None);
    }
}

/// 虚线圆角矩形描边。
#[allow(clippy::too_many_arguments)]
pub fn stroke_dashed_rounded(buf: &mut [u8], buf_w: u32, buf_h: u32, x: f32, y: f32, w: f32, h: f32, color: [u8; 4], radius: f32, bw: f32) {
    if color[3] == 0 || bw <= 0.0 || buf_w == 0 || buf_h == 0 {
        return;
    }
    let (x, y, w, h) = snap_to_pixels(x, y, w, h);
    let (half, iw, ih) = (bw * 0.5, w - bw, h - bw);
    if iw <= 0.0 || ih <= 0.0 {
        return;
    }
    if let (Some(path), Some(mut pm)) = (
        round_rect_path(x + half, y + half, iw, ih, (radius.round() - half).max(0.0)),
        PixmapMut::from_bytes(buf, buf_w, buf_h),
    ) {
        let stroke = Stroke {
            width: bw,
            line_cap: LineCap::Round,
            dash: StrokeDash::new(vec![(bw * 2.8).max(3.0), (bw * 1.8).max(2.0)], 0.0),
            ..Stroke::default()
        };
        pm.stroke_path(&path, &aa_paint(color), &stroke, Transform::identity(), None);
    }
}

/// 节点底缘点状下划线（用于方案 A 稳态区低置信度预警）。
#[allow(clippy::too_many_arguments)]
pub fn paint_dotted_underline(buf: &mut [u8], buf_w: u32, buf_h: u32, x: f32, bottom_y: f32, w: f32, color: [u8; 4], thickness: f32) {
    if color[3] == 0 || thickness <= 0.0 || w <= 0.0 || buf_w == 0 || buf_h == 0 {
        return;
    }
    let (r, step) = ((thickness * 0.55).max(0.75), (thickness * 2.6).max(3.5));
    let mut cx = x + r;
    while cx <= x + w - r + 0.25 {
        fill_circle(buf, buf_w, buf_h, cx, bottom_y - r, r, color);
        cx += step;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::MockText;

    fn tr() -> MockText { MockText::new("test", 20.0).unwrap() }
    fn fixed(w: f32, h: f32, tag: i32) -> View { View::container(Layout::Row).fixed_w(w).fixed_h(h).tag(tag) }
    fn px_a(buf: &[u8], stride: usize, x: usize, y: usize) -> u8 { buf[(y * stride + x) * 4 + 3] }
    fn hit(root: &View, tag: i32) -> Rect {
        let mut out = Vec::new();
        root.collect_hits(&mut out);
        out.into_iter().find(|(t, _)| *t == tag).unwrap().1
    }

    #[test]
    fn geom_primitives_snap_and_left_bar() {
        let r = Rect { x: 10.0, y: 10.0, w: 20.0, h: 20.0 };
        assert!(r.contains(10.0, 10.0) && r.contains(30.0, 30.0) && !r.contains(9.9, 20.0) && !r.contains(30.1, 20.0));
        assert_eq!((Edges::all(5.0).w(), Edges::xy(3.0, 4.0).h()), (10.0, 8.0));

        // Fractional rows leave no gap, and snap shares neighbour boundaries.
        let (w, h) = (24u32, 200u32);
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for (y, rh) in [(9.0f32, 53.4f32), (62.4, 53.4), (115.8, 53.4)] {
            fill_rounded(&mut buf, w, h, 0.0, y, w as f32, rh, [255, 0, 0, 255], 0.0);
        }
        assert!((9..169).all(|row| px_a(&buf, w as usize, 12, row) > 0));
        assert_eq!(px_a(&buf, w as usize, 12, 7), 0);
        assert_eq!(px_a(&buf, w as usize, 12, 171), 0);
        for (y0, h0, y1) in [(9.0f32, 53.4f32, 62.4f32), (7.5, 44.5, 52.0), (0.3, 10.4, 10.7)] {
            let (_, ya, _, ha) = snap_to_pixels(0.0, y0, 1.0, h0);
            let (_, yb, _, _) = snap_to_pixels(0.0, y1, 1.0, h0);
            assert_eq!(ya + ha, yb);
        }
        for n in [1.0f32, 2.0, 3.0] {
            for x in [0.0f32, 0.4, 0.6, 10.7] {
                assert_eq!(snap_to_pixels(x, 0.0, n, 1.0).2, n);
            }
        }
        for (g, want) in [(1.0f32, 1.0f32), (1.25, 1.0), (1.5, 2.0), (0.4, 1.0)] {
            assert_eq!(View::leaf("ab", [0; 4]).caret_at(1, g).caret_w, want);
        }

        let mut b = vec![0u8; 20 * 20 * 4];
        fill_rounded(&mut b, 20, 20, 0.0, 0.0, 20.0, 20.0, [255, 0, 0, 0], 0.0);
        assert!(b.iter().all(|&v| v == 0));
        fill_circle(&mut b, 20, 20, 10.0, 10.0, 8.0, [0, 255, 0, 255]);
        assert!(px_a(&b, 20, 10, 10) > 0 && px_a(&b, 20, 0, 0) == 0);
        b.fill(0);
        fill_ring(&mut b, 20, 20, 0.0, 0.0, 20.0, 20.0, [0, 0, 255, 255], 0.0, 2.0);
        assert!(px_a(&b, 20, 10, 0) > 0 && px_a(&b, 20, 10, 10) == 0);

        let paint_bar = |ratio: f32, offset: f32| {
            let mut v = View::container(Layout::Row)
                .fixed_w(40.0).fixed_h(40.0)
                .left_bar(LeftBar { color: [255, 0, 0, 255], width: 4.0, height_ratio: ratio, offset });
            v.layout(0.0, 0.0, &tr());
            let mut out = vec![0u8; 40 * 40 * 4];
            v.paint(&mut out, 40, 40, &tr());
            out
        };
        let half = paint_bar(0.5, 0.0);
        assert!(px_a(&half, 40, 1, 20) > 0 && px_a(&half, 40, 1, 1) == 0);
        let shifted = paint_bar(1.0, 10.0);
        assert!(px_a(&shifted, 40, 1, 20) == 0 && px_a(&shifted, 40, 11, 20) > 0);
        assert!(px_a(&paint_bar(0.001, 0.0), 40, 1, 20) > 0);
    }

    #[test]
    fn layout_measure_arrange_caret_and_hits() {
        let t = tr();
        let mut row = View::container(Layout::Row).gap(10.0).pad(Edges::all(8.0))
            .child(fixed(50.0, 20.0, -1)).child(fixed(50.0, 20.0, -1));
        row.layout(0.0, 0.0, &t);
        assert_eq!(row.measured_size(), (126.0, 36.0));

        let mut col = View::container(Layout::Column).gap(10.0)
            .child(fixed(50.0, 20.0, -1)).child(fixed(50.0, 20.0, -1));
        col.layout(0.0, 0.0, &t);
        assert_eq!(col.measured_size(), (50.0, 50.0));

        let mut min_prop = View::container(Layout::Column).pad(Edges::all(8.0)).child(
            View::container(Layout::Row).child(fixed(10.0, 20.0, -1)).child(fixed(30.0, 20.0, -1).min_w(120.0)),
        );
        min_prop.layout(0.0, 0.0, &t);
        assert_eq!(min_prop.measured_size().0, 146.0);

        let mut root = View::container(Layout::Column)
            .child(fixed(200.0, 10.0, 9))
            .child(View::container(Layout::Row).fill_cross().child(fixed(20.0, 10.0, 0)).child(View::spacer()).child(fixed(30.0, 10.0, 2)));
        root.layout(0.0, 0.0, &t);
        assert_eq!((hit(&root, 0).x, hit(&root, 2).x), (0.0, 170.0));

        let mut base = View::leaf("nihao", [0, 0, 0, 255]).font_size(20.0);
        base.layout(0.0, 0.0, &t);
        for cp in 0..=5 {
            let mut v = View::leaf("nihao", [0, 0, 0, 255]).font_size(20.0).caret_at(cp, 1.0);
            v.layout(0.0, 0.0, &t);
            assert_eq!(v.measured_size(), base.measured_size());
        }
        assert_eq!(View::leaf("你hao", [0; 4]).caret_at(2, 1.0).caret_at, Some(0));
        assert_eq!(View::leaf("你hao", [0; 4]).caret_at(3, 1.0).caret_at, Some(3));
        assert_eq!(View::leaf("你hao", [0; 4]).caret_at(99, 1.0).caret_at, Some(6));
    }

    #[test]
    fn shadow_cache_reuse_key_and_idle_eviction() {
        let draw = |bw: f32, r: f32, blur: f32, col: [u8; 4]| {
            let mut buf = vec![0u8; 64 * 64 * 4];
            paint_blur_shadow(&mut buf, 64, 64, 16.0, 16.0, bw, 20.0, r, blur, 0.0, 0.0, 0.0, col);
            buf
        };
        let len = || SHADOW_CACHE.with(|c| c.borrow().masks.len());
        SHADOW_CACHE.with(|c| *c.borrow_mut() = ShadowCache::default());

        let black = draw(20.0, 4.0, 3.0, [0, 0, 0, 200]);
        assert_eq!(len(), 1);
        assert_eq!(draw(20.0, 4.0, 3.0, [0, 0, 0, 200]), black);
        assert_ne!(draw(20.0, 4.0, 3.0, [255, 0, 0, 200]), black);
        assert_eq!(len(), 1);
        assert_ne!(draw(28.0, 4.0, 3.0, [0, 0, 0, 200]), black);
        assert_ne!(draw(20.0, 9.0, 3.0, [0, 0, 0, 200]), black);
        assert_ne!(draw(20.0, 4.0, 6.0, [0, 0, 0, 200]), black);

        // Idle eviction & rebuild parity.
        let stale = Instant::now() - (SHADOW_IDLE_EVICT_AFTER + Duration::from_secs(1));
        SHADOW_CACHE.with(|c| c.borrow_mut().last_use = Some(stale));
        assert!(paint_cache_next_deadline().is_some());
        assert!(paint_cache_evict_if_idle(Instant::now()));
        assert_eq!(len(), 0);
        assert_eq!(paint_cache_next_deadline(), None);
        assert_eq!(draw(20.0, 4.0, 3.0, [0, 0, 0, 200]), black);
    }

    #[test]
    fn color_runs_route_to_draw_runs_without_affecting_layout() {
        let run = ColorRun { start: 0, end: 1, rgba: [255, 0, 0, 255] };
        let mut colored = View::leaf("ab", [0, 0, 0, 255]).color_runs(vec![run]);
        let mut plain = View::leaf("ab", [0, 0, 0, 255]);
        let log = |v: &mut View| {
            let t = tr();
            v.layout(0.0, 0.0, &t);
            v.paint(&mut vec![0u8; 200 * 50 * 4], 200, 50, &t);
            t.take_draw_log()
        };
        let (c, p) = (log(&mut colored), log(&mut plain));
        assert!(c.len() == 1 && c[0].starts_with("draw_runs ") && c[0].contains("runs=[ColorRun"));
        assert!(p.len() == 1 && p[0].starts_with("draw "));
        assert_eq!(colored.measured_size(), plain.measured_size());
    }
}
