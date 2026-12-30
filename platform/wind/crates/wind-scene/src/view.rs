//! 精简 View 盒模型（measure → arrange → paint + 命中矩形提取）。

use crate::text::{ColorRun, TextBackend, TextStyle};
use std::cell::RefCell;
use std::collections::HashMap;
use std::time::{Duration, Instant};
use tiny_skia::{
    Color, FillRule, LineCap, Paint, PathBuilder, PixmapMut, Stroke, StrokeDash, Transform,
};
use wind_theme::schema::Dim;

/// 阴影蒙版缓存键：(盒宽, 盒高, 圆角, 模糊, 亚像素相位 x, 亚像素相位 y)。
type ShadowKey = (i32, i32, i32, i32, i32, i32);

/// 蒙版量化因子（1/4 px）。
const SHADOW_Q: f32 = 4.0;

/// 蒙版缓存条数上限。
const SHADOW_CACHE_CAP: usize = 32;

/// 阴影蒙版闲置回收时长。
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

/// 阴影蒙版缓存闲置回收的最早到期时刻。
pub fn paint_cache_next_deadline() -> Option<Instant> {
    SHADOW_CACHE.with(|c| c.borrow().last_use.map(|t| t + SHADOW_IDLE_EVICT_AFTER))
}

/// 闲置够久就把阴影蒙版缓存整个丢掉。
pub fn paint_cache_evict_if_idle(now: Instant) -> bool {
    SHADOW_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        match c.last_use {
            Some(t) if now.saturating_duration_since(t) >= SHADOW_IDLE_EVICT_AFTER => {
                *c = ShadowCache::default();
                true
            }
            _ => false,
        }
    })
}

#[cfg(test)]
fn shadow_cache_len() -> usize {
    SHADOW_CACHE.with(|c| c.borrow().masks.len())
}

#[cfg(test)]
fn shadow_cache_clear() {
    SHADOW_CACHE.with(|c| *c.borrow_mut() = ShadowCache::default());
}

fn build_shadow_mask(
    bw: f32,
    bh: f32,
    radius: f32,
    blur: f32,
    phase_x: f32,
    phase_y: f32,
) -> Option<ShadowMask> {
    let sigma = (blur * (blur + 2.0)).max(0.0).sqrt();
    let pad = (3.0 * sigma).ceil() as i32 + 2;
    let tmp_w = bw.ceil() as i32 + 2 * pad;
    let tmp_h = bh.ceil() as i32 + 2 * pad;
    if tmp_w < 1 || tmp_h < 1 {
        return None;
    }
    let local_x = pad as f32 + phase_x;
    let local_y = pad as f32 + phase_y;

    let mut tmp = vec![0u8; (tmp_w * tmp_h * 4) as usize];
    {
        let mut pm = PixmapMut::from_bytes(&mut tmp, tmp_w as u32, tmp_h as u32)?;
        let path = round_rect_path(local_x, local_y, bw, bh, radius.max(0.0))?;
        let paint = aa_paint([0, 0, 0, 255]);
        pm.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
    }

    let n = (tmp_w * tmp_h) as usize;
    let mut alpha = vec![0u8; n];
    for (i, a) in alpha.iter_mut().enumerate() {
        *a = tmp[i * 4 + 3];
    }
    let r = blur.round() as i32;
    if r > 0 {
        for _ in 0..3 {
            box_blur_alpha(&mut alpha, tmp_w, tmp_h, r);
        }
    }
    Some(ShadowMask {
        alpha,
        w: tmp_w,
        h: tmp_h,
        pad,
    })
}

/// 四边内/外边距。
#[derive(Clone, Copy, Default, Debug)]
pub struct Edges {
    pub l: f32,
    pub t: f32,
    pub r: f32,
    pub b: f32,
}

impl Edges {
    pub fn all(v: f32) -> Self {
        Self {
            l: v,
            t: v,
            r: v,
            b: v,
        }
    }
    pub fn xy(x: f32, y: f32) -> Self {
        Self {
            l: x,
            t: y,
            r: x,
            b: y,
        }
    }
    fn w(&self) -> f32 {
        self.l + self.r
    }
    fn h(&self) -> f32 {
        self.t + self.b
    }
}

/// 主轴方向。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layout {
    Row,
    Column,
}

/// 对齐方式（交叉轴 / 文本水平）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Align {
    Start,
    Center,
    End,
}

/// 绝对矩形（arrange 后填充）。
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
        let x0 = self.x.max(o.x);
        let y0 = self.y.max(o.y);
        let x1 = (self.x + self.w).min(o.x + o.w);
        let y1 = (self.y + self.h).min(o.y + o.h);
        (x1 > x0 && y1 > y0).then_some(Rect {
            x: x0,
            y: y0,
            w: x1 - x0,
            h: y1 - y0,
        })
    }

    fn union(&self, o: &Rect) -> Rect {
        let x0 = self.x.min(o.x);
        let y0 = self.y.min(o.y);
        let x1 = (self.x + self.w).max(o.x + o.w);
        let y1 = (self.y + self.h).max(o.y + o.h);
        Rect {
            x: x0,
            y: y0,
            w: x1 - x0,
            h: y1 - y0,
        }
    }
}

/// 左侧强调条参数（选中候选的竖条）。
#[derive(Clone, Copy, Debug)]
pub struct LeftBar {
    pub color: [u8; 4],
    pub width: f32,
    pub height_ratio: f32,
    pub offset: f32,
}

/// 一个视图节点（容器或文本叶子）。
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
    /// 为 true 且 `border` 存在时以虚线描边（用于 `PreeditSegFocus::SoftSuspect` 浅虚框）。
    pub dashed_border: bool,
    /// 底缘点状下划线 (颜色, 线宽)（用于方案 A 稳态区不确定性预警）。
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
    pub clip: bool,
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
            caret_at: None,
            caret_w: 1.0,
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
            left_bar: None,
            circle_bg: None,
            children: Vec::new(),
            grow: false,
            fill_cross: false,
            clip: false,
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
        Self {
            text: Some(text.into()),
            text_color: color,
            ..Default::default()
        }
    }

    pub fn container(layout: Layout) -> Self {
        Self {
            layout,
            ..Default::default()
        }
    }

    pub fn spacer() -> Self {
        Self {
            grow: true,
            ..Default::default()
        }
    }

    pub fn grow(mut self) -> Self {
        self.grow = true;
        self
    }

    pub fn clipped(mut self) -> Self {
        self.clip = true;
        self
    }

    pub fn clip_to_corners(mut self) -> Self {
        self.clip_corners = true;
        self
    }

    pub fn fill_cross(mut self) -> Self {
        self.fill_cross = true;
        self
    }

    pub fn pad(mut self, e: Edges) -> Self {
        self.padding = e;
        self
    }
    pub fn margin(mut self, e: Edges) -> Self {
        self.margin = e;
        self
    }
    pub fn gap(mut self, g: f32) -> Self {
        self.gap = g;
        self
    }
    pub fn cross(mut self, a: Align) -> Self {
        self.cross_align = a;
        self
    }
    pub fn main(mut self, a: Align) -> Self {
        self.main_align = a;
        self
    }
    pub fn bg(mut self, c: [u8; 4]) -> Self {
        self.bg = Some(c);
        self
    }
    pub fn radius(mut self, r: f32) -> Self {
        self.corner_radius = r;
        self
    }
    pub fn border(mut self, c: [u8; 4], w: f32) -> Self {
        self.border = Some((c, w));
        self
    }
    pub fn dashed_border(mut self, dashed: bool) -> Self {
        self.dashed_border = dashed;
        self
    }
    pub fn dotted_underline(mut self, c: [u8; 4], w: f32) -> Self {
        self.dotted_underline = Some((c, w));
        self
    }
    pub fn color_runs(mut self, runs: Vec<ColorRun>) -> Self {
        self.color_runs = runs;
        self
    }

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

    pub fn text_align(mut self, a: Align) -> Self {
        self.text_align = a;
        self
    }
    pub fn font_size(mut self, px: f32) -> Self {
        self.font_size = Some(px);
        self
    }
    pub fn font_weight(mut self, w: i32) -> Self {
        self.font_weight = if w > 0 { Some(w) } else { None };
        self
    }
    pub fn font_family(mut self, f: Option<String>) -> Self {
        self.font_family = f.filter(|s| !s.trim().is_empty());
        self
    }
    pub fn left_bar(mut self, bar: LeftBar) -> Self {
        self.left_bar = Some(bar);
        self
    }
    pub fn circle_bg(mut self, color: [u8; 4]) -> Self {
        self.circle_bg = Some(color);
        self
    }
    pub fn tag(mut self, t: i32) -> Self {
        self.tag = t;
        self
    }
    pub fn fixed_h(mut self, h: f32) -> Self {
        self.fixed_h = Some(h);
        self
    }
    pub fn min_w(mut self, w: f32) -> Self {
        self.min_w = (w > 0.0).then_some(w);
        self
    }
    pub fn min_h(mut self, h: f32) -> Self {
        self.min_h = (h > 0.0).then_some(h);
        self
    }
    pub fn fixed_w(mut self, w: f32) -> Self {
        self.fixed_w = Some(w);
        self
    }
    pub fn child(mut self, c: View) -> Self {
        self.children.push(c);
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
            let mut main = 0.0f32;
            let mut cross = 0.0f32;
            let n = self.children.len();
            for c in &mut self.children {
                c.measure(tr);
                let (mw, mh) = c.margin_box();
                match self.layout {
                    Layout::Row => {
                        main += mw;
                        cross = cross.max(mh);
                    }
                    Layout::Column => {
                        main += mh;
                        cross = cross.max(mw);
                    }
                }
            }
            if n > 1 {
                main += self.gap * (n - 1) as f32;
            }
            match self.layout {
                Layout::Row => (main, cross),
                Layout::Column => (cross, main),
            }
        };
        let mut w = cw + self.padding.w();
        let mut h = ch + self.padding.h();
        if let Some(fw) = self.fixed_w {
            w = fw;
        }
        if let Some(fh) = self.fixed_h {
            h = fh;
        }
        if let Some(minw) = self.min_w {
            w = w.max(minw);
        }
        if let Some(minh) = self.min_h {
            h = h.max(minh);
        }
        self.mw = w;
        self.mh = h;
    }

    fn arrange(&mut self, x: f32, y: f32) {
        self.rect = Rect {
            x,
            y,
            w: self.mw,
            h: self.mh,
        };
        if self.children.is_empty() {
            return;
        }
        let cx0 = x + self.padding.l;
        let cy0 = y + self.padding.t;
        let content_w = self.mw - self.padding.w();
        let content_h = self.mh - self.padding.h();

        let n = self.children.len();
        let gap_total = if n > 1 {
            self.gap * (n - 1) as f32
        } else {
            0.0
        };
        let growers = self.children.iter().filter(|c| c.grow).count();

        let main_used = |v: &Self, horizontal: bool| -> f32 {
            v.children
                .iter()
                .map(|c| {
                    let (mw, mh) = c.margin_box();
                    if horizontal { mw } else { mh }
                })
                .sum::<f32>()
                + gap_total
        };
        let main_offset = |slack: f32, align: Align| -> f32 {
            match align {
                Align::Start => 0.0,
                Align::Center => (slack * 0.5).max(0.0),
                Align::End => slack.max(0.0),
            }
        };
        match self.layout {
            Layout::Row => {
                let used = main_used(self, true);
                if growers > 0 {
                    let extra = (content_w - used).max(0.0) / growers as f32;
                    for c in self.children.iter_mut().filter(|c| c.grow) {
                        c.mw += extra;
                    }
                }
                let mut cx = cx0
                    + if growers > 0 {
                        0.0
                    } else {
                        main_offset(content_w - used, self.main_align)
                    };
                for c in &mut self.children {
                    let (cmw, cmh) = c.margin_box();
                    let cy = match self.cross_align {
                        Align::Start => cy0,
                        Align::Center => cy0 + (content_h - cmh) * 0.5,
                        Align::End => cy0 + content_h - cmh,
                    };
                    c.arrange(cx + c.margin.l, cy + c.margin.t);
                    cx += cmw + self.gap;
                }
            }
            Layout::Column => {
                let used = main_used(self, false);
                if growers > 0 {
                    let extra = (content_h - used).max(0.0) / growers as f32;
                    for c in self.children.iter_mut().filter(|c| c.grow) {
                        c.mh += extra;
                    }
                }
                for c in self.children.iter_mut().filter(|c| c.fill_cross) {
                    c.mw = (content_w - c.margin.w()).max(c.mw);
                }
                let mut cy = cy0
                    + if growers > 0 {
                        0.0
                    } else {
                        main_offset(content_h - used, self.main_align)
                    };
                for c in &mut self.children {
                    let (cmw, cmh) = c.margin_box();
                    let cx = match self.cross_align {
                        Align::Start => cx0,
                        Align::Center => cx0 + (content_w - cmw) * 0.5,
                        Align::End => cx0 + content_w - cmw,
                    };
                    c.arrange(cx + c.margin.l, cy + c.margin.t);
                    cy += cmh + self.gap;
                }
            }
        }
    }

    fn subtree_bbox(&self) -> Rect {
        let mut r = self.rect;
        for c in &self.children {
            r = r.union(&c.subtree_bbox());
        }
        r
    }

    pub fn measured_size(&self) -> (f32, f32) {
        (self.mw, self.mh)
    }

    #[cfg(any(test, feature = "test-util"))]
    pub fn debug_dump(&self) -> String {
        let mut out = String::new();
        self.dump_into(&mut out, 0, &View::default());
        out
    }

    #[cfg(any(test, feature = "test-util"))]
    fn dump_into(&self, out: &mut String, depth: usize, d: &View) {
        let mut line = format!("{:indent$}{:?}", "", self.layout, indent = depth * 2);
        let mut field = |name: &str, v: String, dv: String| {
            if v != dv {
                line.push_str(&format!(" {name}={v}"));
            }
        };
        macro_rules! f {
            ($name:literal, $($field:tt)+) => {
                field($name, format!("{:?}", self.$($field)+), format!("{:?}", d.$($field)+))
            };
        }
        f!("margin", margin);
        f!("padding", padding);
        f!("gap", gap);
        f!("cross", cross_align);
        f!("main", main_align);
        f!("fixed_w", fixed_w);
        f!("fixed_h", fixed_h);
        f!("min_w", min_w);
        f!("min_h", min_h);
        f!("bg", bg);
        f!("radius", corner_radius);
        f!("border", border);
        f!("dashed_border", dashed_border);
        f!("dotted_underline", dotted_underline);
        f!("text", text);
        f!("color", text_color);
        f!("runs", color_runs);
        f!("size", font_size);
        f!("weight", font_weight);
        f!("family", font_family);
        f!("align", text_align);
        f!("caret", caret_at);
        f!("caret_w", caret_w);
        f!("bar", left_bar);
        f!("circle", circle_bg);
        f!("grow", grow);
        f!("fill", fill_cross);
        f!("clip", clip);
        f!("tag", tag);
        line.push_str(&format!(
            " m=({:?},{:?}) rect={:?}\n",
            self.mw, self.mh, self.rect
        ));
        out.push_str(&line);
        for c in &self.children {
            c.dump_into(out, depth + 1, d);
        }
    }

    #[cfg(any(test, feature = "test-util"))]
    pub fn laid_rect(&self) -> Rect {
        self.rect
    }

    pub fn collect_hits(&self, out: &mut Vec<(i32, Rect)>) {
        self.collect_hits_clipped(out, None);
    }

    fn collect_hits_clipped(&self, out: &mut Vec<(i32, Rect)>, clip: Option<Rect>) {
        let visible = match clip {
            Some(c) => self.rect.intersect(&c),
            None => Some(self.rect),
        };
        if self.tag >= 0
            && let Some(r) = visible
        {
            out.push((self.tag, r));
        }
        if clip.is_some() && visible.is_none() {
            return;
        }
        let child_clip = if self.clip { visible } else { clip };
        for c in &self.children {
            c.collect_hits_clipped(out, child_clip);
        }
    }

    pub fn paint(&self, buf: &mut [u8], buf_w: u32, buf_h: u32, tr: &dyn TextBackend) {
        let r = self.rect;
        if let Some(bg) = self.bg {
            fill_rounded(
                buf,
                buf_w,
                buf_h,
                r.x,
                r.y,
                r.w,
                r.h,
                bg,
                self.corner_radius,
            );
        }
        if let Some(bar) = self.left_bar {
            let bh = (r.h * bar.height_ratio).max(2.0);
            let by = r.y + (r.h - bh) * 0.5;
            fill_rounded(
                buf,
                buf_w,
                buf_h,
                r.x + bar.offset,
                by,
                bar.width,
                bh,
                bar.color,
                bar.width * 0.5,
            );
        }
        if let Some(color) = self.circle_bg {
            let cx = r.x + r.w * 0.5;
            let cy = r.y + r.h * 0.5;
            fill_circle(buf, buf_w, buf_h, cx, cy, r.w.min(r.h) * 0.5, color);
        }
        let round_clip = self.clip_corners && self.corner_radius > 0.0;
        let corner_saved = if round_clip {
            CornerSave::take(buf, buf_w, buf_h, r, self.corner_radius)
        } else {
            None
        };
        if let Some((bc, bw)) = self.border.filter(|_| !round_clip) {
            if self.dashed_border {
                stroke_dashed_rounded(
                    buf,
                    buf_w,
                    buf_h,
                    r.x,
                    r.y,
                    r.w,
                    r.h,
                    bc,
                    self.corner_radius,
                    bw,
                );
            } else {
                fill_ring(
                    buf,
                    buf_w,
                    buf_h,
                    r.x,
                    r.y,
                    r.w,
                    r.h,
                    bc,
                    self.corner_radius,
                    bw,
                );
            }
        }
        if let Some((uc, uw)) = self.dotted_underline {
            paint_dotted_underline(buf, buf_w, buf_h, r.x, r.y + r.h, r.w, uc, uw);
        }
        if let Some(t) = &self.text {
            let ts = self.text_style(tr);
            let m = tr.measure(t, &ts);
            let cx0 = r.x + self.padding.l;
            let content_w = r.w - self.padding.w();
            let content_h = r.h - self.padding.h();
            let tx = match self.text_align {
                Align::Start => cx0,
                Align::Center => cx0 + (content_w - m.width) * 0.5,
                Align::End => cx0 + content_w - m.width,
            };
            let ty = r.y + self.padding.t + (content_h - m.height) * 0.5;
            let _ = if self.color_runs.is_empty() {
                tr.draw(
                    buf,
                    buf_w,
                    buf_h,
                    tx.max(r.x),
                    ty.max(r.y),
                    t,
                    &ts,
                    self.text_color,
                )
            } else {
                tr.draw_runs(
                    buf,
                    buf_w,
                    buf_h,
                    tx.max(r.x),
                    ty.max(r.y),
                    t,
                    &ts,
                    self.text_color,
                    &self.color_runs,
                )
            };
            if let Some(cp) = self.caret_at {
                let hw = if cp == 0 {
                    0.0
                } else {
                    tr.measure(&t[..cp], &ts).width
                };
                fill_rounded(
                    buf,
                    buf_w,
                    buf_h,
                    tx.max(r.x) + hw,
                    ty.max(r.y),
                    self.caret_w,
                    m.height,
                    self.text_color,
                    0.0,
                );
            }
        }
        if self.clip {
            let bbox = self.subtree_bbox();
            match snapshot(buf, buf_w, buf_h, bbox) {
                Some(saved) if !contains_rect(&self.rect, &bbox) => {
                    for c in &self.children {
                        c.paint(buf, buf_w, buf_h, tr);
                    }
                    restore_outside(buf, buf_w, buf_h, bbox, self.rect, &saved);
                }
                _ => {
                    for c in &self.children {
                        c.paint(buf, buf_w, buf_h, tr);
                    }
                }
            }
        } else {
            for c in &self.children {
                c.paint(buf, buf_w, buf_h, tr);
            }
        }
        if let Some(saved) = corner_saved {
            saved.restore(buf, buf_w, buf_h);
        }
        if round_clip && let Some((bc, bw)) = self.border {
            if self.dashed_border {
                stroke_dashed_rounded(
                    buf,
                    buf_w,
                    buf_h,
                    r.x,
                    r.y,
                    r.w,
                    r.h,
                    bc,
                    self.corner_radius,
                    bw,
                );
            } else {
                fill_ring(
                    buf,
                    buf_w,
                    buf_h,
                    r.x,
                    r.y,
                    r.w,
                    r.h,
                    bc,
                    self.corner_radius,
                    bw,
                );
            }
        }
    }
}

struct CornerSave {
    sx: f32,
    sy: f32,
    sw: f32,
    sh: f32,
    radius: f32,
    k: u32,
    blocks: Vec<CornerBlock>,
}

struct CornerBlock {
    right: bool,
    bottom: bool,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    saved: Vec<u8>,
}

impl CornerSave {
    fn take(buf: &[u8], buf_w: u32, buf_h: u32, rect: Rect, radius: f32) -> Option<Self> {
        let (sx, sy, sw, sh) = snap_to_pixels(rect.x, rect.y, rect.w, rect.h);
        if sw < 1.0 || sh < 1.0 {
            return None;
        }
        let (mw, mh) = (sw as u32, sh as u32);
        let k = (radius.round().max(0.0) as u32)
            .min(mw / 2)
            .min(mh / 2)
            .saturating_add(1);
        let cols = [(0, k.min(mw)), (k.max(mw.saturating_sub(k)), mw)];
        let rows = [(0, k.min(mh)), (k.max(mh.saturating_sub(k)), mh)];
        let mut blocks = Vec::with_capacity(4);
        for (ri, &(ya, yb)) in rows.iter().enumerate() {
            for (ci, &(xa, xb)) in cols.iter().enumerate() {
                if xb <= xa || yb <= ya {
                    continue;
                }
                let block = Rect {
                    x: sx + xa as f32,
                    y: sy + ya as f32,
                    w: (xb - xa) as f32,
                    h: (yb - ya) as f32,
                };
                let Some((x0, y0, x1, y1)) = clamp_px(block, buf_w, buf_h) else {
                    continue;
                };
                let rect = Rect {
                    x: x0 as f32,
                    y: y0 as f32,
                    w: (x1 - x0) as f32,
                    h: (y1 - y0) as f32,
                };
                if let Some(saved) = snapshot(buf, buf_w, buf_h, rect) {
                    blocks.push(CornerBlock {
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
        }
        (!blocks.is_empty()).then_some(Self {
            sx,
            sy,
            sw,
            sh,
            radius,
            k,
            blocks,
        })
    }

    fn restore(&self, buf: &mut [u8], buf_w: u32, _buf_h: u32) {
        let (mw, mh) = (self.sw as u32, self.sh as u32);
        let k = self.k;
        for b in &self.blocks {
            let mx = self.sx
                + if b.right {
                    (mw - k.min(mw)) as f32
                } else {
                    0.0
                };
            let my = self.sy
                + if b.bottom {
                    (mh - k.min(mh)) as f32
                } else {
                    0.0
                };
            let (mkw, mkh) = (k.min(mw), k.min(mh));
            let mut mask = vec![0u8; (mkw * mkh * 4) as usize];
            fill_rounded(
                &mut mask,
                mkw,
                mkh,
                self.sx - mx,
                self.sy - my,
                self.sw,
                self.sh,
                [255, 255, 255, 255],
                self.radius,
            );
            let (bw, bh) = (b.x1 - b.x0, b.y1 - b.y0);
            for y in 0..bh {
                for x in 0..bw {
                    let (ax, ay) = ((b.x0 + x) as f32 - mx, (b.y0 + y) as f32 - my);
                    let cov = if ax < 0.0 || ay < 0.0 || ax >= mkw as f32 || ay >= mkh as f32 {
                        0
                    } else {
                        mask[((ay as u32 * mkw + ax as u32) * 4 + 3) as usize] as i32
                    };
                    if cov == 255 {
                        continue;
                    }
                    let dst = (((b.y0 + y) * buf_w + b.x0 + x) * 4) as usize;
                    let src = ((y * bw + x) * 4) as usize;
                    for c in 0..4 {
                        let (cur, old) = (buf[dst + c] as i32, b.saved[src + c] as i32);
                        buf[dst + c] = (old + ((cur - old) * cov + 127) / 255) as u8;
                    }
                }
            }
        }
    }
}

fn contains_rect(outer: &Rect, inner: &Rect) -> bool {
    inner.x >= outer.x
        && inner.y >= outer.y
        && inner.x + inner.w <= outer.x + outer.w
        && inner.y + inner.h <= outer.y + outer.h
}

fn clamp_px(r: Rect, buf_w: u32, buf_h: u32) -> Option<(u32, u32, u32, u32)> {
    let x0 = r.x.floor().max(0.0) as u32;
    let y0 = r.y.floor().max(0.0) as u32;
    let x1 = (r.x + r.w).ceil().max(0.0).min(buf_w as f32) as u32;
    let y1 = (r.y + r.h).ceil().max(0.0).min(buf_h as f32) as u32;
    (x1 > x0 && y1 > y0 && x0 < buf_w && y0 < buf_h).then_some((
        x0,
        y0,
        x1.min(buf_w),
        y1.min(buf_h),
    ))
}

fn snapshot(buf: &[u8], buf_w: u32, buf_h: u32, r: Rect) -> Option<Vec<u8>> {
    let (x0, y0, x1, y1) = clamp_px(r, buf_w, buf_h)?;
    let row = ((x1 - x0) * 4) as usize;
    let mut out = Vec::with_capacity(row * (y1 - y0) as usize);
    for y in y0..y1 {
        let off = ((y * buf_w + x0) * 4) as usize;
        out.extend_from_slice(&buf[off..off + row]);
    }
    Some(out)
}

fn restore_outside(buf: &mut [u8], buf_w: u32, buf_h: u32, bbox: Rect, keep: Rect, saved: &[u8]) {
    let Some((x0, y0, x1, y1)) = clamp_px(bbox, buf_w, buf_h) else {
        return;
    };
    let row = ((x1 - x0) * 4) as usize;
    let keep_px = clamp_px(keep, buf_w, buf_h);
    for y in y0..y1 {
        let src_row = (y - y0) as usize * row;
        for x in x0..x1 {
            let inside = keep_px
                .is_some_and(|(kx0, ky0, kx1, ky1)| x >= kx0 && x < kx1 && y >= ky0 && y < ky1);
            if inside {
                continue;
            }
            let dst = ((y * buf_w + x) * 4) as usize;
            let src = src_row + ((x - x0) * 4) as usize;
            buf[dst..dst + 4].copy_from_slice(&saved[src..src + 4]);
        }
    }
}

const KAPPA: f32 = 0.552_284_8;

#[inline]
fn aa_paint(color: [u8; 4]) -> Paint<'static> {
    let mut paint = Paint {
        anti_alias: true,
        ..Default::default()
    };
    paint.set_color(Color::from_rgba8(color[2], color[1], color[0], color[3]));
    paint
}

fn snap_to_pixels(x: f32, y: f32, w: f32, h: f32) -> (f32, f32, f32, f32) {
    let x0 = x.round();
    let y0 = y.round();
    (x0, y0, (x + w).round() - x0, (y + h).round() - y0)
}

#[allow(clippy::too_many_arguments)]
pub fn fill_rounded(
    buf: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    color: [u8; 4],
    radius: f32,
) {
    if color[3] == 0 {
        return;
    }
    let (x, y, w, h) = snap_to_pixels(x, y, w, h);
    if w <= 0.0 || h <= 0.0 || buf_w == 0 || buf_h == 0 {
        return;
    }
    let Some(path) = round_rect_path(x, y, w, h, radius.round().max(0.0)) else {
        return;
    };
    let Some(mut pm) = PixmapMut::from_bytes(buf, buf_w, buf_h) else {
        return;
    };
    let paint = aa_paint(color);
    pm.fill_path(
        &path,
        &paint,
        FillRule::Winding,
        Transform::identity(),
        None,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn fill_circle(
    buf: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    cx: f32,
    cy: f32,
    r: f32,
    color: [u8; 4],
) {
    if color[3] == 0 || r <= 0.0 || buf_w == 0 || buf_h == 0 {
        return;
    }
    let mut pb = PathBuilder::new();
    pb.push_circle(cx, cy, r);
    let Some(path) = pb.finish() else {
        return;
    };
    let Some(mut pm) = PixmapMut::from_bytes(buf, buf_w, buf_h) else {
        return;
    };
    let paint = aa_paint(color);
    pm.fill_path(
        &path,
        &paint,
        FillRule::Winding,
        Transform::identity(),
        None,
    );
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
    let bw = box_w + 2.0 * spread;
    let bh = box_h + 2.0 * spread;
    let bx = box_x + off_x - spread;
    let by = box_y + off_y - spread;
    if bw <= 0.0 || bh <= 0.0 {
        return;
    }
    let phase_x = bx - bx.floor();
    let phase_y = by - by.floor();
    let (cr, cg, cb, ca) = (
        color[0] as u32,
        color[1] as u32,
        color[2] as u32,
        color[3] as u32,
    );
    with_shadow_mask(bw, bh, radius, blur, phase_x, phase_y, |mask| {
        let dst_x0 = bx.floor() as i32 - mask.pad;
        let dst_y0 = by.floor() as i32 - mask.pad;
        for ty in 0..mask.h {
            for tx in 0..mask.w {
                let ma = mask.alpha[(ty * mask.w + tx) as usize] as u32;
                if ma == 0 {
                    continue;
                }
                let fa = ma * ca / 255;
                if fa == 0 {
                    continue;
                }
                let dx = dst_x0 + tx;
                let dy = dst_y0 + ty;
                if dx < 0 || dx >= buf_w as i32 || dy < 0 || dy >= buf_h as i32 {
                    continue;
                }
                let off = ((dy * buf_w as i32 + dx) * 4) as usize;
                let inv = 255 - fa;
                let sb = cb * fa / 255;
                let sg = cg * fa / 255;
                let sr = cr * fa / 255;
                buf[off] = ((sb * 255 + buf[off] as u32 * inv) / 255) as u8;
                buf[off + 1] = ((sg * 255 + buf[off + 1] as u32 * inv) / 255) as u8;
                buf[off + 2] = ((sr * 255 + buf[off + 2] as u32 * inv) / 255) as u8;
                buf[off + 3] = ((fa * 255 + buf[off + 3] as u32 * inv) / 255) as u8;
            }
        }
    });
}

/// 窗口软投影参数（设备像素，已 ×scale）。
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
        let color = color?;
        if color[3] == 0 {
            return None;
        }
        let signed = |d: Option<Dim>| d.map(|x| x.resolve(scale, 0.0)).unwrap_or(0.0);
        let nonneg = |d: Option<Dim>| signed(d).max(0.0);
        let sh = SoftShadow {
            ox: signed(offset_x),
            oy: signed(offset_y),
            blur: nonneg(blur),
            spread: nonneg(spread),
            sox: signed(spread_off_x),
            soy: signed(spread_off_y),
            color,
        };
        if sh.blur <= 0.0 && sh.spread <= 0.0 && sh.off_x() == 0.0 && sh.off_y() == 0.0 {
            return None;
        }
        Some(sh)
    }

    pub fn off_x(&self) -> f32 {
        self.ox + self.sox
    }
    pub fn off_y(&self) -> f32 {
        self.oy + self.soy
    }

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
    pub fn paint(
        &self,
        buf: &mut [u8],
        buf_w: u32,
        buf_h: u32,
        bx: f32,
        by: f32,
        bw: f32,
        bh: f32,
        radius: f32,
    ) {
        paint_blur_shadow(
            buf,
            buf_w,
            buf_h,
            bx,
            by,
            bw,
            bh,
            radius,
            self.blur,
            self.spread,
            self.off_x(),
            self.off_y(),
            self.color,
        );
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
        let mut sum: u32 = 0;
        for k in -r..=r {
            let xi = k.clamp(0, w - 1) as usize;
            sum += a[row + xi] as u32;
        }
        for x in 0..w {
            tmp[row + x as usize] = (sum / win) as u8;
            let x_in = (x + r + 1).clamp(0, w - 1) as usize;
            let x_out = (x - r).clamp(0, w - 1) as usize;
            sum += a[row + x_in] as u32;
            sum -= a[row + x_out] as u32;
        }
    }
    for x in 0..w {
        let xi = x as usize;
        let mut sum: u32 = 0;
        for k in -r..=r {
            let yi = k.clamp(0, h - 1);
            sum += tmp[(yi * w) as usize + xi] as u32;
        }
        for y in 0..h {
            a[(y * w) as usize + xi] = (sum / win) as u8;
            let y_in = (y + r + 1).clamp(0, h - 1);
            let y_out = (y - r).clamp(0, h - 1);
            sum += tmp[(y_in * w) as usize + xi] as u32;
            sum -= tmp[(y_out * w) as usize + xi] as u32;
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
    let (l, t, rt, b) = (x, y, x + w, y + h);
    let k = r * KAPPA;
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
pub fn fill_ring(
    buf: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    color: [u8; 4],
    radius: f32,
    bw: f32,
) {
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
    push_round_rect(
        &mut pb,
        x + bw,
        y + bw,
        w - 2.0 * bw,
        h - 2.0 * bw,
        (radius - bw).max(0.0),
    );
    let Some(path) = pb.finish() else {
        return;
    };
    let Some(mut pm) = PixmapMut::from_bytes(buf, buf_w, buf_h) else {
        return;
    };
    let paint = aa_paint(color);
    pm.fill_path(
        &path,
        &paint,
        FillRule::EvenOdd,
        Transform::identity(),
        None,
    );
}

/// 虚线圆角矩形描边（用于 `PreeditSegFocus::SoftSuspect` 浅虚框）。
#[allow(clippy::too_many_arguments)]
pub fn stroke_dashed_rounded(
    buf: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    color: [u8; 4],
    radius: f32,
    bw: f32,
) {
    if color[3] == 0 || bw <= 0.0 || buf_w == 0 || buf_h == 0 {
        return;
    }
    let (x, y, w, h) = snap_to_pixels(x, y, w, h);
    let half = bw * 0.5;
    let iw = w - bw;
    let ih = h - bw;
    if iw <= 0.0 || ih <= 0.0 {
        return;
    }
    let Some(path) = round_rect_path(
        x + half,
        y + half,
        iw,
        ih,
        (radius.round() - half).max(0.0),
    ) else {
        return;
    };
    let Some(mut pm) = PixmapMut::from_bytes(buf, buf_w, buf_h) else {
        return;
    };
    let paint = aa_paint(color);
    let dash_on = (bw * 2.8).max(3.0);
    let dash_off = (bw * 1.8).max(2.0);
    let stroke = Stroke {
        width: bw,
        line_cap: LineCap::Round,
        dash: StrokeDash::new(vec![dash_on, dash_off], 0.0),
        ..Stroke::default()
    };
    pm.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

/// 节点底缘点状下划线（用于方案 A 稳态区低置信度预警）。
#[allow(clippy::too_many_arguments)]
pub fn paint_dotted_underline(
    buf: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    x: f32,
    bottom_y: f32,
    w: f32,
    color: [u8; 4],
    thickness: f32,
) {
    if color[3] == 0 || thickness <= 0.0 || w <= 0.0 || buf_w == 0 || buf_h == 0 {
        return;
    }
    let r = (thickness * 0.55).max(0.75);
    let step = (thickness * 2.6).max(3.5);
    let cy = bottom_y - r;
    let mut cx = x + r;
    let end = x + w - r;
    while cx <= end + 0.25 {
        fill_circle(buf, buf_w, buf_h, cx, cy, r, color);
        cx += step;
    }
}

#[cfg(test)]
#[path = "view_geom_tests.rs"]
mod geom_tests;

#[cfg(test)]
#[path = "view_shadow_cache_tests.rs"]
mod shadow_cache_tests;

#[cfg(test)]
#[path = "view_layout_tests.rs"]
mod layout_tests;

#[cfg(test)]
mod color_runs_paint_tests {
    use super::*;
    use crate::text::MockText as TextRenderer;

    fn paint_log(v: &mut View) -> Vec<String> {
        let tr = TextRenderer::new("test", 20.0).unwrap();
        v.layout(0.0, 0.0, &tr);
        let mut buf = vec![0u8; 200 * 50 * 4];
        v.paint(&mut buf, 200, 50, &tr);
        tr.take_draw_log()
    }

    #[test]
    fn runs_route_to_draw_runs_and_plain_stays_on_draw() {
        let run = ColorRun {
            start: 0,
            end: 1,
            rgba: [255, 0, 0, 255],
        };
        let mut colored = View::leaf("ab", [0, 0, 0, 255]).color_runs(vec![run]);
        let mut plain = View::leaf("ab", [0, 0, 0, 255]);
        let c = paint_log(&mut colored);
        let p = paint_log(&mut plain);
        assert_eq!(c.len(), 1);
        assert!(c[0].starts_with("draw_runs ") && c[0].contains("runs=[ColorRun"));
        assert_eq!(p.len(), 1);
        assert!(p[0].starts_with("draw "), "无区间必须仍走 draw：{}", p[0]);
        assert_eq!(
            colored.measured_size(),
            plain.measured_size(),
            "颜色不参与布局"
        );
    }
}
