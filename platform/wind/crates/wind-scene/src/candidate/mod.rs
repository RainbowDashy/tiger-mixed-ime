//! 候选窗场景：每帧把纯数据（[`CandidateSceneInput`]）构建成 View 树、排版、出命中矩形、绘制。

mod theme;

pub use theme::{EffectiveTheme, ThemeOverrides, effective_base_font_size, effective_theme};

use std::borrow::Cow;

use crate::text::{TextBackend, TextStyle};
use crate::view::{Align, Edges, Layout, LeftBar, Rect, View};
use wind_theme::{DEFAULT_ACCENT_BAR_HEIGHT_RATIO, RvEdges, RvNode, schema::Dim};
use wind_ui_types::{
    CandidateItem, HOVER_PAGE_NEXT as TAG_PAGE_NEXT, HOVER_PAGE_PREV as TAG_PAGE_PREV,
    PreeditSegFocus, PreeditView,
};

const COMMENT_FALLBACK: [u8; 4] = wind_theme::fallback::COMMENT_TEXT;
const TEXT_FALLBACK: [u8; 4] = [30, 30, 30, 255];

fn text_state(sel: bool, hov: bool) -> wind_theme::TextState {
    if sel {
        wind_theme::TextState::Selected
    } else if hov {
        wind_theme::TextState::Hover
    } else {
        wind_theme::TextState::Normal
    }
}

fn state_patch(node: &RvNode, sel: bool, hov: bool) -> Option<&RvNode> {
    if sel {
        node.selected.as_deref()
    } else if hov {
        node.hover.as_deref()
    } else {
        None
    }
}

fn edges_or(e: &RvEdges, d: [f32; 4], s: f32) -> Edges {
    Edges {
        t: e.top.map_or(d[0] * s, |x| x.resolve(s, 0.0)),
        r: e.right.map_or(d[1] * s, |x| x.resolve(s, 0.0)),
        b: e.bottom.map_or(d[2] * s, |x| x.resolve(s, 0.0)),
        l: e.left.map_or(d[3] * s, |x| x.resolve(s, 0.0)),
    }
}

fn dim_or(o: Option<Dim>, def_logical: f32, s: f32) -> f32 {
    o.map_or(def_logical * s, |x| x.resolve(s, 0.0))
}

fn visible_whitespace(s: &str) -> Cow<'_, str> {
    if !s.contains(['\n', '\r', '\t']) {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '\r' => {
                if it.peek() == Some(&'\n') {
                    it.next();
                }
                out.push('\u{21B5}');
            }
            '\n' => out.push('\u{21B5}'),
            '\t' => out.push('\u{21E5}'),
            _ => out.push(c),
        }
    }
    Cow::Owned(out)
}

fn arrow_char<'a>(configured: &'a str, builtin: &'a str) -> &'a str {
    if configured.is_empty() { builtin } else { configured }
}

#[derive(Default)]
pub struct CandidateSceneOptions {
    pub flip_when_above: bool,
    pub swap_preedit_when_above: bool,
    pub pager_in_preedit: bool,
    pub pager_display: (String, String),
    pub page_number_display: (String, String),
    pub min_window_width_horizontal: u32,
    pub min_window_width_vertical: u32,
    pub min_window_height_horizontal: u32,
    pub min_window_height_vertical: u32,
    pub min_rows: u32,
}

pub struct CandidateSceneInput<'a> {
    pub candidates: &'a [CandidateItem],
    pub preedit: &'a str,
    pub preedit_caret: usize,
    pub preedit_view: Option<&'a PreeditView>,
    pub mode_label: &'a str,
    pub selected: usize,
    pub hover: i32,
    pub page: usize,
    pub total_pages: usize,
    pub vertical: bool,
    pub preedit_embedded: bool,
    pub above: bool,
    pub theme: &'a wind_theme::Resolved,
    pub base_font_logical: f32,
    pub scale: f32,
    pub screen_extent_px: Option<(u32, u32)>,
    pub text_renderer: &'a dyn TextBackend,
    pub opts: &'a CandidateSceneOptions,
}

#[derive(Default)]
pub struct CandidateScene;

pub struct SceneFrame {
    pub root: View,
    pub shadow: Option<crate::view::SoftShadow>,
    pub shadow_radius: f32,
    pub margins: (u32, u32, u32, u32),
    pub natural_w: f32,
    pub content_w: u32,
    pub content_h: u32,
    pub safety_clamped: Option<(u32, u32)>,
}

impl SceneFrame {
    pub fn size(&self) -> (u32, u32) {
        let (ml, mt, mr, mb) = self.margins;
        (self.content_w + ml + mr, self.content_h + mt + mb)
    }
}

impl CandidateSceneInput<'_> {
    pub fn min_window_w_px(&self) -> u32 {
        let dp = if self.vertical { self.opts.min_window_width_vertical } else { self.opts.min_window_width_horizontal };
        CandidateScene::dp_to_px(dp, self.scale)
    }

    pub fn min_window_h_px(&self) -> u32 {
        let dp = if self.vertical { self.opts.min_window_height_vertical } else { self.opts.min_window_height_horizontal };
        CandidateScene::dp_to_px(dp, self.scale)
    }

    pub fn screen_safety_max_width_px(&self) -> u32 {
        self.screen_extent_px
            .map_or_else(|| CandidateScene::dp_to_px(3000, self.scale), |(w, _)| w)
    }

    pub fn truncate_text_for_width(&self, text: &str, style: &TextStyle, max_w: f32) -> String {
        if text.is_empty() {
            return String::new();
        }
        const EPS: f32 = 0.5;
        if max_w > 0.0 && self.text_renderer.measure(text, style).width <= max_w + EPS {
            return text.to_string();
        }
        let chars: Vec<char> = text.chars().collect();
        let (mut lo, mut hi) = (0usize, if max_w > 0.0 { chars.len() } else { 0 });
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            let probe: String = chars[..mid].iter().chain(&['…']).collect();
            if self.text_renderer.measure(&probe, style).width <= max_w + EPS {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        chars[..lo.max(1).min(chars.len())].iter().chain(&['…']).collect()
    }

    pub fn truncate_lines_for_width(&self, src: &str, style: &TextStyle, max_w: f32) -> Option<String> {
        let mut changed = false;
        let parts: Vec<String> = src
            .split('\n')
            .map(|line| {
                let shown = self.truncate_text_for_width(line, style, max_w);
                changed |= shown != line;
                shown
            })
            .collect();
        changed.then(|| parts.join("\n"))
    }

    pub fn pager_display_now(&self) -> &str {
        if self.vertical { &self.opts.pager_display.1 } else { &self.opts.pager_display.0 }
    }

    pub fn page_number_display_now(&self) -> &str {
        if self.vertical { &self.opts.page_number_display.1 } else { &self.opts.page_number_display.0 }
    }

    pub fn pager_visible(&self) -> bool {
        match self.pager_display_now() {
            "hide" => false,
            "always" => true,
            "auto" => self.total_pages > 1,
            _ => !self.theme.behavior.hide_pager && (self.theme.behavior.always_show_pager || self.total_pages > 1),
        }
    }

    pub fn page_number_visible(&self) -> bool {
        match self.page_number_display_now() {
            "show" => true,
            "hide" => false,
            _ => self.theme.behavior.show_page_number,
        }
    }

    pub fn arrow_slot_w(&self, txt: &str, base_w: f32, fs: f32, footer: &RvNode) -> f32 {
        let style = CandidateScene::measure_style(fs, footer.font_weight, footer.font_family.as_deref());
        base_w.max(self.text_renderer.measure(txt, &style).width)
    }

    pub fn preedit_view(&self, fs: f32, max_w: f32) -> View {
        let pb = &self.theme.views.preedit_bar;
        let display = self.truncate_text_for_width(
            self.preedit,
            &CandidateScene::measure_style(fs, pb.font_weight, pb.font_family.as_deref()),
            max_w,
        );
        View::leaf(display, pb.text_color.unwrap_or([100, 100, 100, 255]))
            .font_size(fs)
            .font_weight(pb.font_weight)
            .font_family(pb.font_family.clone())
            .caret_at(self.preedit_caret, self.scale.max(1.0))
    }

    /// 结构化预编辑条（常规态编码 + 稳态疑点点状下划线 / `SlotFocus` 整句中文上下文 + 实心焦格 / 琥珀色改码态 / 已钉死 / 句尾胶囊 / 提示告警）。
    pub fn structured_preedit_view(&self, pv: &PreeditView, fs: f32, max_w: f32) -> View {
        let (s, t, v) = (self.scale, self.theme, &self.theme.views);
        let base_color = v.preedit_bar.text_color.unwrap_or([100, 100, 100, 255]);
        let (weight, family) = (v.preedit_bar.font_weight, v.preedit_bar.font_family.clone());
        let bg_sample = v.preedit_bar.bg_color.or(v.window.bg_color).unwrap_or(wind_theme::fallback::WINDOW_BG);
        let is_dark = crate::span_runs::rel_luma(bg_sample) < 0.35;
        let accent = v.accent_bar.bg_color.unwrap_or_else(|| t.color("accent", [0, 114, 214, 255]));
        let (amber_fg, amber_bg, pinned_bg, dim_def) = if is_dark {
            ([255, 196, 92, 255], [92, 58, 18, 210], [70, 96, 134, 130], [172, 176, 186, 255])
        } else {
            ([196, 96, 12, 255], [255, 242, 214, 255], [226, 238, 252, 255], [120, 124, 132, 255])
        };
        let focus_bg = [accent[0], accent[1], accent[2], if is_dark { 68 } else { 36 }];
        let dim_color = t.color("text_dim", dim_def);

        let seg_style = CandidateScene::measure_style(fs, weight, family.as_deref());
        let (chip_fs, hint_fs) = ((fs * 0.90).max(10.0 * s), (fs * 0.84).max(9.5 * s));
        let chip_style = CandidateScene::measure_style(chip_fs, weight, family.as_deref());
        let hint_style = CandidateScene::measure_style(hint_fs, 0, family.as_deref());
        let chip_pad = Edges::xy(5.0 * s, 1.0 * s);
        let seg_gap = if pv.is_slot_focus { 2.0 * s } else { 3.0 * s };

        let capsule = pv.capsule.as_deref().filter(|c| !c.is_empty());
        let warning = pv.warning.as_deref().filter(|w| !w.is_empty());
        let hint = pv.status_hint.as_deref().filter(|h| !h.is_empty());
        let is_editing_raw = pv.segments.iter().any(|seg| seg.focus_kind == PreeditSegFocus::EditingRaw);

        let chip_w = |txt: Option<&str>| {
            txt.map_or(0.0, |c| self.text_renderer.measure(c, &chip_style).width + chip_pad.l + chip_pad.r + 4.0 * s)
        };
        let (capsule_w, warning_w) = (chip_w(capsule), chip_w(warning));
        let raw_hint_w = hint.map_or(0.0, |h| self.text_renderer.measure(h, &hint_style).width + 6.0 * s);
        let show_hint = hint.is_some() && (capsule_w + warning_w + raw_hint_w <= max_w * 0.65 || pv.segments.is_empty());
        let seg_budget = (max_w - capsule_w - warning_w - if show_hint { raw_hint_w } else { 0.0 }).max(28.0 * s);

        let seg_texts: Vec<Cow<'_, str>> = pv
            .segments
            .iter()
            .map(|seg| {
                if !pv.is_slot_focus {
                    Cow::Borrowed(seg.display.as_str())
                } else {
                    match seg.focus_kind {
                        PreeditSegFocus::SlotFocus => {
                            if seg.surface.is_empty() || seg.surface == seg.display {
                                Cow::Owned(format!("{}|", seg.display))
                            } else {
                                Cow::Owned(format!("{}·{}|", seg.surface, seg.display))
                            }
                        }
                        PreeditSegFocus::EditingRaw => {
                            if seg.display.is_empty() {
                                Cow::Borrowed("✎ |")
                            } else {
                                Cow::Owned(format!("✎ {}|", seg.display))
                            }
                        }
                        PreeditSegFocus::None | PreeditSegFocus::Pinned => {
                            if seg.surface.is_empty() {
                                Cow::Borrowed(seg.display.as_str())
                            } else {
                                Cow::Borrowed(seg.surface.as_str())
                            }
                        }
                    }
                }
            })
            .collect();

        let seg_widths: Vec<f32> = pv
            .segments
            .iter()
            .zip(&seg_texts)
            .map(|(seg, txt)| {
                let extra = match seg.focus_kind {
                    PreeditSegFocus::SlotFocus | PreeditSegFocus::EditingRaw => 8.0 * s,
                    PreeditSegFocus::Pinned => 5.0 * s,
                    PreeditSegFocus::None => 0.0,
                };
                self.text_renderer.measure(txt.as_ref(), &seg_style).width + extra
            })
            .collect();
        let total_seg_w = seg_widths.iter().sum::<f32>() + seg_gap * pv.segments.len().saturating_sub(1) as f32;

        let (start_idx, end_idx) = if pv.segments.is_empty() || total_seg_w <= seg_budget + 0.5 {
            (0, pv.segments.len())
        } else {
            let anchor = pv
                .segments
                .iter()
                .position(|seg| matches!(seg.focus_kind, PreeditSegFocus::SlotFocus | PreeditSegFocus::EditingRaw))
                .unwrap_or_else(|| pv.segments.len().saturating_sub(1));
            let ell_w = self.text_renderer.measure("…", &seg_style).width + seg_gap;
            let (mut lo, mut hi, mut used) = (anchor, anchor + 1, seg_widths[anchor]);
            loop {
                let mut grew = false;
                if lo > 0 {
                    let need = seg_widths[lo - 1] + seg_gap + if lo > 1 { ell_w } else { 0.0 };
                    let r_ell = if hi < pv.segments.len() { ell_w } else { 0.0 };
                    if used + need + r_ell <= seg_budget {
                        lo -= 1;
                        used += seg_widths[lo] + seg_gap;
                        grew = true;
                    }
                }
                if hi < pv.segments.len() {
                    let need = seg_widths[hi] + seg_gap + if hi + 1 < pv.segments.len() { ell_w } else { 0.0 };
                    let l_ell = if lo > 0 { ell_w } else { 0.0 };
                    if used + need + l_ell <= seg_budget {
                        used += seg_widths[hi] + seg_gap;
                        hi += 1;
                        grew = true;
                    }
                }
                if !grew { break; }
            }
            (lo, hi)
        };

        let make_ell = || View::leaf("…", dim_color).font_size(fs).font_weight(weight).font_family(family.clone());
        let make_chip = |txt: &str, fg: [u8; 4], bg: [u8; 4]| {
            View::leaf(txt, fg)
                .font_size(chip_fs).font_weight(weight).font_family(family.clone())
                .bg(bg).border(fg, s.max(1.0)).radius(4.0 * s).pad(chip_pad)
                .margin(Edges { l: 4.0 * s, ..Edges::default() })
        };

        let mut row = View::container(Layout::Row).cross(Align::Center).gap(seg_gap);
        if start_idx > 0 {
            row = row.child(make_ell());
        }
        for (seg, txt) in pv.segments[start_idx..end_idx].iter().zip(&seg_texts[start_idx..end_idx]) {
            let fg = match seg.focus_kind {
                PreeditSegFocus::SlotFocus => accent,
                PreeditSegFocus::EditingRaw => amber_fg,
                PreeditSegFocus::None | PreeditSegFocus::Pinned => base_color,
            };
            let mut leaf = View::leaf(txt.as_ref().to_string(), fg)
                .font_size(fs)
                .font_weight(weight)
                .font_family(family.clone());
            leaf = match seg.focus_kind {
                PreeditSegFocus::SlotFocus => leaf
                    .pad(Edges::xy(3.5 * s, 0.5 * s))
                    .radius(3.0 * s)
                    .bg(focus_bg)
                    .border(accent, (1.5 * s).max(1.0)),
                PreeditSegFocus::EditingRaw => leaf
                    .pad(Edges::xy(3.5 * s, 0.5 * s))
                    .radius(3.0 * s)
                    .bg(amber_bg)
                    .border(amber_fg, (1.5 * s).max(1.0)),
                PreeditSegFocus::Pinned => leaf
                    .pad(Edges::xy(2.5 * s, 0.5 * s))
                    .radius(3.0 * s)
                    .bg(pinned_bg),
                PreeditSegFocus::None if seg.suspect_level > 0 => leaf
                    .pad(Edges { b: (2.0 * s).max(2.0), ..Edges::default() })
                    .dotted_underline(amber_fg, (1.5 * s).max(1.0)),
                PreeditSegFocus::None => leaf,
            };
            row = row.child(leaf);
        }
        if end_idx < pv.segments.len() {
            row = row.child(make_ell());
        }
        if let Some(cap) = capsule {
            let (fg, bg) = if is_editing_raw { (amber_fg, amber_bg) } else { (accent, focus_bg) };
            row = row.child(make_chip(cap, fg, bg));
        }
        if let Some(warn) = warning {
            row = row.child(make_chip(warn, amber_fg, amber_bg));
        }
        if show_hint && let Some(h) = hint {
            row = row.child(View::leaf(h, dim_color).font_size(hint_fs).font_family(family).margin(Edges { l: 4.0 * s, ..Edges::default() }));
        }
        row
    }
}

impl CandidateScene {
    pub fn dp_to_px(dp: u32, scale: f32) -> u32 {
        if dp == 0 { 0 } else { (dp as f32 * scale).ceil().max(1.0) as u32 }
    }

    pub fn measure_style(fs: f32, weight: i32, family: Option<&str>) -> TextStyle<'_> {
        TextStyle {
            family: family.filter(|s| !s.trim().is_empty()),
            size: fs,
            weight: weight.max(0),
        }
    }

    pub fn water_fill(demands: &[f32], total: f32, floor: f32) -> Vec<f32> {
        let n = demands.len();
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|a, b| demands[*a].total_cmp(&demands[*b]));
        let (mut out, mut rem) = (vec![0.0f32; n], total);
        for (k, &i) in idx.iter().enumerate() {
            let give = demands[i].min(rem / (n - k) as f32).max(floor);
            out[i] = give;
            rem = (rem - give).max(0.0);
        }
        out
    }

    pub fn above_layout(above: bool, vertical: bool, flip: bool, swap: bool) -> (bool, bool) {
        (above && vertical && flip, above && swap)
    }

    pub fn shadow_params(&self, inp: &CandidateSceneInput) -> Option<crate::view::SoftShadow> {
        let v = &inp.theme.views;
        crate::view::SoftShadow::build(
            v.shadow_offset_x, v.shadow_offset_y, v.shadow_blur, v.shadow_spread,
            v.shadow_spread_offset_x, v.shadow_spread_offset_y, v.shadow_color, inp.scale,
        )
    }

    pub fn layout(&mut self, inp: &CandidateSceneInput, soft_shadow: bool) -> SceneFrame {
        let mut root = self.build_tree(inp);
        let shadow = soft_shadow.then(|| self.shadow_params(inp)).flatten();
        let margins = shadow.as_ref().map_or((0, 0, 0, 0), |s| s.margins());
        root.layout(margins.0 as f32, margins.1 as f32, inp.text_renderer);

        let (w_f, h_f) = root.measured_size();
        let mut content_w = (w_f.ceil() as u32).max(40);
        if inp.vertical && !inp.candidates.is_empty() && inp.theme.behavior.vertical_max_width > 0 {
            let vmax_px = Self::dp_to_px(inp.theme.behavior.vertical_max_width as u32, inp.scale).max(40);
            content_w = content_w.min(vmax_px.max(inp.min_window_w_px()));
        }
        let safety_max_w = inp.screen_safety_max_width_px().saturating_sub(margins.0 + margins.2);
        let before_safety = content_w;
        content_w = content_w.min(safety_max_w.max(inp.min_window_w_px()));
        let shadow_radius = dim_or(inp.theme.views.window.border_radius, 8.0, inp.scale);
        SceneFrame {
            root,
            shadow,
            shadow_radius,
            margins,
            natural_w: w_f,
            content_w,
            content_h: (h_f.ceil() as u32).max(24),
            safety_clamped: (content_w < before_safety).then_some((before_safety, safety_max_w)),
        }
    }

    pub fn relayout_above(&self, inp: &CandidateSceneInput, f: &mut SceneFrame) {
        let (flip, swap) = Self::above_layout(inp.above, inp.vertical, inp.opts.flip_when_above, inp.opts.swap_preedit_when_above);
        if flip || swap {
            f.root = self.build_tree(inp);
            f.root.layout(f.margins.0 as f32, f.margins.1 as f32, inp.text_renderer);
        }
    }

    pub fn hits(&self, f: &SceneFrame) -> Vec<(i32, Rect)> {
        let mut out = Vec::new();
        f.root.collect_hits(&mut out);
        out
    }

    pub fn paint(&self, f: &SceneFrame, buf: &mut [u8], tr: &dyn TextBackend) {
        let (w, h) = f.size();
        if let Some(s) = &f.shadow {
            s.paint(buf, w, h, f.margins.0 as f32, f.margins.1 as f32, f.content_w as f32, f.content_h as f32, f.shadow_radius);
        }
        f.root.paint(buf, w, h, tr);
    }

    pub fn build_tree(&self, inp: &CandidateSceneInput) -> View {
        let (t, v, s) = (&inp.theme, &inp.theme.views, inp.scale);
        let text_family = v.text.font_family.clone();
        let (flip_cands, swap_bands) = Self::above_layout(inp.above, inp.vertical, inp.opts.flip_when_above, inp.opts.swap_preedit_when_above);
        let structured_preedit = inp.preedit_view.filter(|pv| !pv.is_empty());
        let has_preedit = !inp.preedit.is_empty() || structured_preedit.is_some();
        let pager_will_inline = inp.opts.pager_in_preedit && has_preedit && !inp.preedit_embedded && inp.pager_visible();

        let base_fs = inp.base_font_logical * s;
        let node_fs = |n: &RvNode| (base_fs + n.font_size * s).max(6.0 * s);
        let (index_fs, text_fs, preedit_fs, comment_fs) = (node_fs(&v.index), node_fs(&v.text), node_fs(&v.preedit_bar), node_fs(&v.comment));
        let col = |o: Option<[u8; 4]>, d: [u8; 4]| o.unwrap_or(d);
        let edges = |e: &RvEdges, d: [f32; 4]| edges_or(e, d, s);
        let dim = |o: Option<Dim>, d: f32| dim_or(o, d, s);
        let measure_w = |txt: &str, fs: f32, w: i32, fam: Option<&str>| {
            inp.text_renderer.measure(txt, &Self::measure_style(fs, w, fam)).width
        };

        let eff_weight = |node: &RvNode, item: &RvNode, sel: bool, hov: bool| -> i32 {
            let sw = |n: &RvNode| state_patch(n, sel, hov).map(|st| st.font_weight).filter(|&w| w != 0);
            sw(node)
                .or_else(|| sw(item))
                .or((node.font_weight != 0).then_some(node.font_weight))
                .or((item.font_weight != 0).then_some(item.font_weight))
                .unwrap_or(0)
        };
        let eff_border = |node: &RvNode, sel: bool, hov: bool| -> Option<([u8; 4], f32, f32)> {
            let st = state_patch(node, sel, hov);
            let color = st.and_then(|n| n.border_color).or(node.border_color)?;
            let width = st.and_then(|n| n.border_width).or(node.border_width).map_or(s, |d| d.resolve(s, 0.0)).max(1.0);
            let radius = st.and_then(|n| n.border_radius).or(node.border_radius).map_or(0.0, |d| d.resolve(s, 0.0));
            Some((color, width, radius))
        };
        let eff_bg = |node: &RvNode, sel: bool, hov: bool| -> Option<[u8; 4]> {
            state_patch(node, sel, hov).and_then(|n| n.bg_color).or(node.bg_color)
        };
        let decorate_box = |mut view: View, node: &RvNode| -> View {
            if let Some(c) = node.bg_color { view = view.bg(c); }
            if let Some(r) = node.border_radius { view = view.radius(r.resolve(s, 0.0)); }
            if let Some(bc) = node.border_color { view = view.border(bc, dim(node.border_width, 0.0).max(1.0)); }
            view
        };
        let decorate_mode_chip = |chip: View| -> View {
            let border = eff_border(&v.mode_label, false, false);
            if v.mode_label.bg_color.is_none() && border.is_none() {
                return chip;
            }
            let mut chip = chip
                .radius(dim(v.mode_label.border_radius.or(v.item.border_radius), 4.0))
                .pad(edges(&v.mode_label.padding, [1.0, 6.0, 1.0, 6.0]));
            if let Some(bg) = v.mode_label.bg_color { chip = chip.bg(bg); }
            if let Some((bc, bw, _)) = border { chip = chip.border(bc, bw); }
            chip
        };

        let window_pad = edges(&v.window.padding, [6.0, 8.0, 6.0, 8.0]);
        let preedit_pad = edges(&v.preedit_bar.padding, [3.0, 8.0, 3.0, 8.0]);
        let min_text_w = 20.0 * s;
        let content_budget_px = {
            let (ml, _, mr, _) = self.shadow_params(inp).map_or((0, 0, 0, 0), |sh| sh.margins());
            let mut bound = inp.screen_safety_max_width_px().saturating_sub(ml + mr);
            if inp.vertical && !inp.candidates.is_empty() && t.behavior.vertical_max_width > 0 {
                bound = bound.min(Self::dp_to_px(t.behavior.vertical_max_width as u32, s).max(40));
            }
            bound.max(inp.min_window_w_px()) as f32
        };

        let mode_chip_w = || -> f32 {
            if inp.mode_label.is_empty() {
                return 0.0;
            }
            let pad = if v.mode_label.bg_color.is_some() || eff_border(&v.mode_label, false, false).is_some() {
                let p = edges(&v.mode_label.padding, [1.0, 6.0, 1.0, 6.0]);
                p.l + p.r
            } else {
                0.0
            };
            measure_w(inp.mode_label, node_fs(&v.mode_label), v.mode_label.font_weight, v.mode_label.font_family.as_deref()) + pad
        };
        let pager_w = || -> f32 {
            let fb = &v.footer_bar;
            let ffs = node_fs(fb);
            let fpad = edges(&fb.padding, [0.0, 6.0, 0.0, 6.0]);
            let fmargin = edges(&fb.margin, [0.0, 0.0, 0.0, 8.0]);
            let num_w = if inp.page_number_visible() {
                measure_w(&format!("{}/{}", inp.page, inp.total_pages), ffs, fb.font_weight, fb.font_family.as_deref())
            } else {
                0.0
            };
            let base = ffs + fpad.l + fpad.r;
            inp.arrow_slot_w(arrow_char(&fb.prev_char, "‹"), base, ffs, fb)
                + inp.arrow_slot_w(arrow_char(&fb.next_char, "›"), base, ffs, fb)
                + num_w + fmargin.l + fmargin.r
        };

        let preedit_reserve = if inp.mode_label.is_empty() { 0.0 } else { 12.0 * s + mode_chip_w() }
            + if pager_will_inline { pager_w() } else { 0.0 };
        let preedit_budget = (content_budget_px - window_pad.l - window_pad.r - preedit_pad.l - preedit_pad.r - preedit_reserve).max(min_text_w);

        let mut root = View::container(Layout::Column)
            .bg(col(v.window.bg_color, wind_theme::fallback::WINDOW_BG))
            .border(col(v.window.border_color, [200, 200, 200, 200]), dim(v.window.border_width, 1.0).max(1.0))
            .radius(dim(v.window.border_radius, 8.0))
            .clip_to_corners()
            .pad(window_pad)
            .gap(dim(v.window_gap, 0.0))
            .min_w(inp.min_window_w_px() as f32)
            .min_h(inp.min_window_h_px() as f32)
            .main(if inp.above { Align::End } else { Align::Start });

        let (mut preedit_band, mut preedit_sep) = (None, None);
        let preedit_bar_shown = has_preedit && !inp.preedit_embedded;
        if preedit_bar_shown {
            let content = match structured_preedit {
                Some(pv) => inp.structured_preedit_view(pv, preedit_fs, preedit_budget),
                None => inp.preedit_view(preedit_fs, preedit_budget),
            };
            let mut band = View::container(Layout::Row)
                .cross(Align::Center)
                .bg(col(v.preedit_bar.bg_color, [240, 240, 240, 255]))
                .radius(dim(v.preedit_bar.border_radius.or(v.item.border_radius), 4.0))
                .pad(preedit_pad)
                .margin(edges(&v.preedit_bar.margin, [0.0; 4]))
                .fill_cross()
                .child(content);
            if let Some(bc) = v.preedit_bar.border_color {
                band = band.border(bc, dim(v.preedit_bar.border_width, 0.0).max(1.0));
            }
            if !inp.mode_label.is_empty() || pager_will_inline {
                band = band.child(View::spacer());
            }
            if !inp.mode_label.is_empty() {
                band = band.child(decorate_mode_chip(
                    View::leaf(inp.mode_label, col(v.mode_label.text_color, [120, 120, 128, 255]))
                        .font_size(node_fs(&v.mode_label))
                        .font_weight(v.mode_label.font_weight)
                        .font_family(v.mode_label.font_family.clone())
                        .margin(Edges { l: 12.0 * s, ..Edges::default() }),
                ));
            }
            preedit_band = Some(band);

            let sep_col = v.divider.bg_color.unwrap_or_else(|| t.color("separator", [0; 4]));
            if sep_col[3] > 0 && v.divider_enabled != Some(false) {
                let thick = v.divider_height.map_or(s, |d| d.resolve(s, 0.0)).round().max(1.0);
                let mut line = View::container(Layout::Row)
                    .bg(sep_col).fixed_h(thick).fill_cross()
                    .margin(edges(&v.divider.margin, [0.0, 0.0, 4.0, 0.0]));
                if let Some(r) = v.divider.border_radius { line = line.radius(r.resolve(s, 0.0)); }
                preedit_sep = Some(line);
            }
        }

        let text_color = col(v.text.text_color, TEXT_FALLBACK);
        let sel_bg = v.item.selected.as_deref().and_then(|n| n.bg_color).unwrap_or(wind_theme::fallback::SELECTED_BG);
        let hover_bg = v.item.hover.as_deref().and_then(|n| n.bg_color).unwrap_or(wind_theme::fallback::HOVER_BG);
        let index_color = col(v.index.text_color, [66, 133, 244, 255]);
        let comment_color = col(v.comment.text_color, COMMENT_FALLBACK);
        let index_circle = v.index.bg_shape == "circle";
        let index_circle_bg = col(v.index.bg_color, [66, 133, 244, 255]);
        let item_pad = edges(&v.item.padding, [7.0, 10.0, 7.0, 8.0]);
        let item_margin = edges(&v.item.margin, [0.0; 4]);
        let item_radius = dim(v.item.border_radius, 4.0);
        let box_gap = (dim(v.item_spacing, 0.0) - item_pad.l - item_pad.r).max(0.0);
        let accent_bar = v.accent_bar_enabled.then(|| LeftBar {
            color: col(v.accent_bar.bg_color, [66, 133, 244, 255]),
            width: dim(v.accent_bar_width, 3.0),
            height_ratio: if v.accent_bar_height_ratio > 0.0 { v.accent_bar_height_ratio } else { DEFAULT_ACCENT_BAR_HEIGHT_RATIO },
            offset: dim(v.accent_bar_offset, 0.0),
        });

        let list_vertical = inp.vertical && !inp.candidates.is_empty();
        let list_pad = edges(&v.candidate_list.padding, [0.0; 4]);
        let mut list = decorate_box(
            if list_vertical {
                View::container(Layout::Column).gap(dim(v.row_gap, 0.0)).fill_cross()
            } else {
                View::container(Layout::Row).gap(box_gap).cross(Align::Center)
            }
            .pad(list_pad),
            &v.candidate_list,
        );

        let text_pad = edges(&v.text.padding, [0.0; 4]);
        let idx_pad = edges(&v.index.padding, [0.0; 4]);
        let idx_margin = edges(&v.index.margin, [0.0; 4]);
        let cmt_pad = edges(&v.comment.padding, [0.0; 4]);
        let cmt_margin = edges(&v.comment.margin, [0.0, 0.0, 0.0, 6.0]);
        let mut order: Vec<(usize, &CandidateItem)> = inp.candidates.iter().enumerate().collect();
        if flip_cands {
            order.reverse();
        }
        let displays: Vec<Cow<'_, str>> = order.iter().map(|(_, c)| visible_whitespace(&c.text)).collect();
        let gap_w = if list_vertical { 0.0 } else { box_gap };

        type FloatPairVec = Vec<(f32, f32)>;
        let (cand_metrics, cand_comment_w): (FloatPairVec, FloatPairVec) = order
            .iter()
            .zip(&displays)
            .map(|((i, cand), display)| {
                let (is_sel, is_hov) = (*i == inp.selected, inp.hover >= 0 && inp.hover as usize == *i);
                let idx_w = if cand.no_index {
                    0.0
                } else {
                    let marker = if cand.label.is_empty() { (i + 1).to_string() } else { cand.label.clone() };
                    let base = if index_circle {
                        (index_fs * 1.5).round()
                    } else {
                        measure_w(&marker, index_fs, eff_weight(&v.index, &v.item, is_sel, is_hov), v.index.font_family.as_deref())
                    };
                    base + idx_pad.l + idx_pad.r + idx_margin.l + idx_margin.r
                };
                let (cw, cbox) = if cand.comment.is_empty() {
                    (0.0, 0.0)
                } else {
                    let bx = cmt_pad.l + cmt_pad.r + cmt_margin.l + cmt_margin.r;
                    let tw = measure_w(&cand.comment, comment_fs, eff_weight(&v.comment, &v.item, is_sel, is_hov), v.comment.font_family.as_deref());
                    (tw + bx, bx)
                };
                let tm = if cand.no_index { Edges::default() } else { edges(&v.text.margin, [0.0, 0.0, 0.0, 4.0]) };
                let fixed = item_pad.l + item_pad.r + idx_w + cw + text_pad.l + text_pad.r + tm.l + tm.r + gap_w;
                let natural = measure_w(display.as_ref(), text_fs, eff_weight(&v.text, &v.item, is_sel, is_hov), text_family.as_deref());
                ((fixed, natural), (cw, cbox))
            })
            .unzip();

        let row_budget = (content_budget_px - window_pad.l - window_pad.r - list_pad.l - list_pad.r).max(0.0);
        let preedit_competes = !list_vertical && inp.preedit_embedded && !inp.preedit.is_empty();
        let preedit_natural = if inp.preedit.is_empty() {
            0.0
        } else {
            measure_w(inp.preedit, preedit_fs, v.preedit_bar.font_weight, v.preedit_bar.font_family.as_deref())
        };
        let mode_label_row_w = if !list_vertical && !inp.mode_label.is_empty() && !preedit_bar_shown {
            mode_chip_w() + if inp.candidates.is_empty() { 0.0 } else { 12.0 * s } + box_gap
        } else {
            0.0
        };
        let pager_in_inline_row = inp.opts.pager_in_preedit && has_preedit && inp.preedit_embedded && list_vertical && inp.pager_visible();
        let pager_row_w = if inp.pager_visible() && ((!list_vertical && !pager_will_inline) || pager_in_inline_row) {
            pager_w() + box_gap
        } else {
            0.0
        };
        let preedit_fixed = if preedit_competes { preedit_pad.l + 16.0 * s + box_gap } else { 0.0 };

        let mut cand_comment_budgets: Vec<Option<f32>> = vec![None; cand_metrics.len()];
        let (inline_preedit_budget_px, cand_text_budgets) = if list_vertical {
            let text_budgets = cand_metrics
                .iter()
                .zip(&cand_comment_w)
                .zip(cand_comment_budgets.iter_mut())
                .map(|(((fixed, natural), &(cw, cbox)), cb)| {
                    if cw <= 0.0 {
                        return (row_budget - fixed).max(min_text_w);
                    }
                    let base = fixed - cw;
                    let text_budget = (row_budget - base - cw.min(cbox + min_text_w)).max(min_text_w);
                    *cb = Some((row_budget - base - natural.min(text_budget) - cbox).max(min_text_w));
                    text_budget
                })
                .collect();
            ((row_budget - preedit_pad.l - pager_row_w).max(min_text_w), text_budgets)
        } else {
            let fixed_sum: f32 = cand_metrics.iter().map(|(f, _)| *f).sum();
            let avail = row_budget - mode_label_row_w - pager_row_w - fixed_sum - preedit_fixed;
            let mut demands: Vec<f32> = Vec::with_capacity(cand_metrics.len() + 1);
            if preedit_competes { demands.push(preedit_natural); }
            demands.extend(cand_metrics.iter().map(|(_, n)| *n));
            let alloc = Self::water_fill(&demands, avail, min_text_w);
            if preedit_competes { (alloc[0], alloc[1..].to_vec()) } else { ((row_budget - preedit_pad.l).max(min_text_w), alloc) }
        };

        let mut pager = inp.pager_visible().then(|| {
            let fb = &v.footer_bar;
            let disabled = fb.disabled.as_ref().and_then(|d| d.text_color).unwrap_or_else(|| t.color("text_hint", [180, 180, 185, 255]));
            let marker_c = t.color("text_dim", [140, 140, 145, 255]);
            let arrow_on = col(fb.text_color, col(v.accent_bar.bg_color, [66, 133, 244, 255]));
            let ffs = node_fs(fb);
            let fpad = edges(&fb.padding, [0.0, 6.0, 0.0, 6.0]);
            let arrow_w = ffs + fpad.l + fpad.r;
            let row_h = if pager_will_inline || pager_in_inline_row {
                preedit_fs.max(ffs)
            } else {
                let line_h = if list_vertical {
                    text_fs
                } else {
                    [(text_fs, &v.text), (comment_fs, &v.comment), (index_fs, &v.index)]
                        .into_iter()
                        .map(|(fs, n)| inp.text_renderer.measure("国", &Self::measure_style(fs, n.font_weight, n.font_family.as_deref())).height)
                        .fold(text_fs, f32::max)
                };
                line_h + item_pad.t + item_pad.b
            };
            let arrow = |txt: &str, tag: i32, enabled: bool| {
                let mut node = View::leaf(txt, if enabled { arrow_on } else { disabled })
                    .font_size(ffs)
                    .fixed_w(inp.arrow_slot_w(txt, arrow_w, ffs, fb))
                    .fixed_h(row_h)
                    .text_align(Align::Center)
                    .radius(item_radius)
                    .cross(Align::Center)
                    .tag(tag);
                if enabled && inp.hover == tag { node = node.bg(hover_bg); }
                node
            };
            decorate_box(
                View::container(Layout::Row).cross(Align::Center).margin(edges(&fb.margin, [0.0, 0.0, 0.0, 8.0])),
                fb,
            )
            .child(arrow(arrow_char(&fb.prev_char, "‹"), TAG_PAGE_PREV, inp.page > 1))
            .child(
                View::leaf(
                    if inp.page_number_visible() { format!("{}/{}", inp.page, inp.total_pages) } else { String::new() },
                    col(fb.text_color, marker_c),
                )
                .font_size(ffs).font_weight(fb.font_weight).font_family(fb.font_family.clone()),
            )
            .child(arrow(arrow_char(&fb.next_char, "›"), TAG_PAGE_NEXT, inp.page < inp.total_pages))
        });

        let inline_preedit_bottom = swap_bands && list_vertical && inp.preedit_embedded && has_preedit;
        let mut inline_tail: Vec<View> = Vec::new();
        let mut push_inline = |list: &mut View, node: View| {
            if inline_preedit_bottom { inline_tail.push(node); } else { list.children.push(node); }
        };
        if inp.preedit_embedded && has_preedit {
            let sep = if list_vertical {
                let g = 6.0 * s;
                Edges { l: preedit_pad.l, t: if inline_preedit_bottom { g } else { 0.0 }, b: if inline_preedit_bottom { 0.0 } else { g }, r: 0.0 }
            } else {
                Edges { l: preedit_pad.l, r: 16.0 * s, ..Edges::default() }
            };
            let mut node = match structured_preedit {
                Some(pv) => inp.structured_preedit_view(pv, preedit_fs, inline_preedit_budget_px),
                None => inp.preedit_view(preedit_fs, inline_preedit_budget_px),
            };
            if pager_in_inline_row && let Some(p) = pager.take() {
                node = View::container(Layout::Row).cross(Align::Center).fill_cross().child(node).child(View::spacer()).child(p);
            }
            push_inline(&mut list, node.margin(sep));
        }
        if !inp.mode_label.is_empty() && !preedit_bar_shown {
            let sep = if list_vertical {
                let g = 6.0 * s;
                Edges { t: if inline_preedit_bottom { g } else { 0.0 }, b: if inline_preedit_bottom { 0.0 } else { g }, ..Edges::default() }
            } else {
                Edges { r: if inp.candidates.is_empty() { 0.0 } else { 12.0 * s }, ..Edges::default() }
            };
            let chip = decorate_mode_chip(
                View::leaf(inp.mode_label, col(v.mode_label.text_color, [120, 120, 128, 255]))
                    .font_size(node_fs(&v.mode_label))
                    .font_weight(v.mode_label.font_weight)
                    .font_family(v.mode_label.font_family.clone())
                    .margin(sep),
            );
            push_inline(&mut list, chip);
        }
        if inp.candidates.is_empty() {
            list = list.child(
                View::container(Layout::Row).cross(Align::Center).pad(item_pad).fixed_w(0.0)
                    .child(View::leaf(" ", [0; 4]).font_size(text_fs.max(index_fs))),
            );
        }
        let pad_rows = if list_vertical && inp.opts.min_rows > 0 {
            (inp.opts.min_rows as usize).saturating_sub(inp.candidates.len())
        } else {
            0
        };
        let placeholder_row = || {
            let mut idx = View::leaf(" ", [0; 4])
                .font_size(index_fs).font_weight(eff_weight(&v.index, &v.item, false, false))
                .font_family(v.index.font_family.clone()).pad(idx_pad).margin(idx_margin);
            if index_circle {
                let d = (index_fs * 1.5).round();
                idx = idx.fixed_w(d).fixed_h(d);
            }
            View::container(Layout::Row).cross(Align::Center).pad(item_pad).margin(item_margin).fill_cross()
                .child(idx)
                .child(
                    View::leaf(" ", [0; 4])
                        .font_size(text_fs).font_weight(eff_weight(&v.text, &v.item, false, false))
                        .font_family(text_family.clone()).pad(text_pad).margin(edges(&v.text.margin, [0.0, 0.0, 0.0, 4.0])),
                )
        };
        if flip_cands {
            for _ in 0..pad_rows { list = list.child(placeholder_row()); }
        }

        for (k, (i, cand)) in order.into_iter().enumerate() {
            let (is_sel, is_hov) = (i == inp.selected, inp.hover >= 0 && inp.hover as usize == i);
            let txt_state = text_state(is_sel, is_hov);
            let mut item = View::container(Layout::Row)
                .cross(Align::Center).pad(item_pad).margin(item_margin).radius(item_radius).tag(i as i32);
            if list_vertical { item = item.fill_cross(); }
            if !cand.no_index {
                let marker = if cand.label.is_empty() { (i + 1).to_string() } else { cand.label.clone() };
                let mut idx_leaf = View::leaf(marker, wind_theme::body_color(&v.index, txt_state, index_color))
                    .font_size(index_fs).font_weight(eff_weight(&v.index, &v.item, is_sel, is_hov))
                    .font_family(v.index.font_family.clone()).pad(idx_pad).margin(idx_margin);
                if index_circle {
                    let d = (index_fs * 1.5).round();
                    idx_leaf = idx_leaf.circle_bg(index_circle_bg).fixed_w(d).fixed_h(d).text_align(Align::Center);
                }
                if let Some((bc, bw, br)) = eff_border(&v.index, is_sel, is_hov) {
                    idx_leaf = idx_leaf.border(bc, bw).radius(br);
                }
                item = item.child(idx_leaf);
            }
            let text_weight = eff_weight(&v.text, &v.item, is_sel, is_hov);
            let display_text = inp.truncate_text_for_width(
                displays[k].as_ref(),
                &Self::measure_style(text_fs, text_weight, text_family.as_deref()),
                cand_text_budgets.get(k).copied().unwrap_or(min_text_w),
            );
            let was_truncated = display_text != displays[k].as_ref();
            let diff_runs = crate::span_runs::candidate_diff_runs(
                inp.theme, &v.text, txt_state, TEXT_FALLBACK,
                crate::span_runs::candidate_backdrop(v, txt_state),
                &cand.text, &display_text, was_truncated, &cand.diff_ranges,
            );
            let mut tleaf = View::leaf(display_text, wind_theme::body_color(&v.text, txt_state, text_color))
                .font_size(text_fs).font_weight(text_weight).font_family(text_family.clone())
                .color_runs(diff_runs).pad(text_pad)
                .margin(if cand.no_index { Edges::default() } else { edges(&v.text.margin, [0.0, 0.0, 0.0, 4.0]) });
            if let Some(c) = eff_bg(&v.text, is_sel, is_hov) { tleaf = tleaf.bg(c); }
            if let Some(r) = state_patch(&v.text, is_sel, is_hov).and_then(|n| n.border_radius).or(v.text.border_radius) {
                tleaf = tleaf.radius(r.resolve(s, 0.0));
            }
            if let Some((bc, bw, _)) = eff_border(&v.text, is_sel, is_hov) { tleaf = tleaf.border(bc, bw); }
            item = item.child(tleaf);

            let mut comment: Cow<'_, str> = Cow::Borrowed(&cand.comment);
            let cmt_weight = eff_weight(&v.comment, &v.item, is_sel, is_hov);
            if let Some(max_w) = cand_comment_budgets.get(k).copied().flatten()
                && let Some(cut) = inp.truncate_lines_for_width(&comment, &Self::measure_style(comment_fs, cmt_weight, v.comment.font_family.as_deref()), max_w)
            {
                comment = Cow::Owned(cut);
            }
            if !comment.is_empty() {
                let mut cleaf = View::leaf(comment.into_owned(), wind_theme::body_color(&v.comment, txt_state, comment_color))
                    .font_size(comment_fs).font_weight(cmt_weight).font_family(v.comment.font_family.clone())
                    .pad(cmt_pad).margin(cmt_margin);
                if let Some(c) = eff_bg(&v.comment, is_sel, is_hov) { cleaf = cleaf.bg(c); }
                if let Some((bc, bw, br)) = eff_border(&v.comment, is_sel, is_hov) { cleaf = cleaf.border(bc, bw).radius(br); }
                item = item.child(cleaf);
            }
            if let Some(c) = v.item.bg_color { item = item.bg(c); }
            if is_sel {
                item = item.bg(sel_bg);
                if let Some(bar) = accent_bar { item = item.left_bar(bar); }
            } else if is_hov {
                item = item.bg(hover_bg);
            }
            if let Some((bc, bw, _)) = eff_border(&v.item, is_sel, is_hov) { item = item.border(bc, bw); }
            list = list.child(item);
        }
        if !flip_cands {
            for _ in 0..pad_rows { list = list.child(placeholder_row()); }
        }
        for node in inline_tail { list = list.child(node); }

        if pager_will_inline {
            if let (Some(band), Some(p)) = (preedit_band.take(), pager.take()) {
                preedit_band = Some(band.child(p));
            }
        } else if !list_vertical && let Some(p) = pager.take() {
            list = list.child(p);
        }
        let v_pager = list_vertical.then(|| {
            pager.take().map(|p| {
                let row = View::container(Layout::Row).fill_cross().cross(Align::Center);
                match t.behavior.pager_align.as_str() {
                    "left" => row.child(p),
                    "right" => row.child(View::spacer()).child(p),
                    _ => row.child(View::spacer()).child(p).child(View::spacer()),
                }
            })
        }).flatten();

        if swap_bands {
            if let Some(p) = v_pager { root = root.child(p); }
            root = root.child(list);
            if let Some(sep) = preedit_sep { root = root.child(sep); }
            if let Some(band) = preedit_band { root = root.child(band); }
        } else {
            if let Some(band) = preedit_band { root = root.child(band); }
            if let Some(sep) = preedit_sep { root = root.child(sep); }
            root = root.child(list);
            if let Some(p) = v_pager { root = root.child(p); }
        }
        root
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::MockText;
    use wind_ui_types::{DiffCharRange, PreeditSegView};

    fn cand(text: &str, diff: &[(u32, u32)]) -> CandidateItem {
        CandidateItem {
            text: text.to_string(),
            diff_ranges: diff.iter().map(|&(char_start, char_end)| DiffCharRange { char_start, char_end }).collect(),
            ..Default::default()
        }
    }

    fn collect<'a>(v: &'a View, out: &mut Vec<&'a View>) {
        out.push(v);
        for c in &v.children { collect(c, out); }
    }

    fn base_inp<'a>(cands: &'a [CandidateItem], preedit: &'a str, pv: Option<&'a PreeditView>, theme: &'a wind_theme::Resolved, text: &'a MockText, opts: &'a CandidateSceneOptions) -> CandidateSceneInput<'a> {
        CandidateSceneInput {
            candidates: cands, preedit, preedit_caret: preedit.len(), preedit_view: pv,
            mode_label: "", selected: 0, hover: -1, page: 1, total_pages: 1,
            vertical: false, preedit_embedded: false, above: false, theme,
            base_font_logical: 16.0, scale: 1.0, screen_extent_px: Some((1920, 1080)),
            text_renderer: text, opts,
        }
    }

    #[test]
    fn arrow_char_and_visible_whitespace() {
        assert_eq!((arrow_char("", "‹"), arrow_char("$", "‹"), arrow_char("上页", "‹")), ("‹", "$", "上页"));
        assert!(matches!(visible_whitespace("你好"), Cow::Borrowed("你好")));
        assert_eq!(visible_whitespace("甲\n乙\t丙\r\n丁\r戊"), "甲↵乙⇥丙↵丁↵戊");
    }

    #[test]
    fn diff_highlighting_colors_only_diff_scalars_and_handles_cjk_ext_b() {
        let (theme, text, opts) = (wind_theme::Resolved::default(), MockText::new("", 16.0).unwrap(), CandidateSceneOptions::default());
        let cands = [cand("开发账号", &[(1, 2)]), cand("开设账号", &[(1, 2)]), cand("开𠀀账号", &[(1, 2), (2, 3)]), cand("开发账号", &[])];
        let inp = base_inp(&cands, "kafa", None, &theme, &text, &opts);
        let mut scene = CandidateScene;
        let root = scene.build_tree(&inp);
        let mut nodes = Vec::new();
        collect(&root, &mut nodes);

        let leaf1 = nodes.iter().find(|v| v.text.as_deref() == Some("开发账号") && !v.color_runs.is_empty()).unwrap();
        assert_eq!(&"开发账号"[leaf1.color_runs[0].start as usize..leaf1.color_runs[0].end as usize], "发");
        let sel_bg = theme.views.item.selected.as_deref().and_then(|s| s.bg_color).unwrap_or(wind_theme::fallback::SELECTED_BG);
        assert!(wind_theme::contrast_ratio(leaf1.color_runs[0].rgba, sel_bg) >= 3.0);

        let leaf2 = nodes.iter().find(|v| v.text.as_deref() == Some("开设账号")).unwrap();
        assert_eq!(&"开设账号"[leaf2.color_runs[0].start as usize..leaf2.color_runs[0].end as usize], "设");
        let win_bg = theme.views.window.bg_color.unwrap_or(wind_theme::fallback::WINDOW_BG);
        assert!(wind_theme::contrast_ratio(leaf2.color_runs[0].rgba, win_bg) >= 3.0);

        let leaf3 = nodes.iter().find(|v| v.text.as_deref() == Some("开𠀀账号")).unwrap();
        let covered: String = leaf3.color_runs.iter().map(|r| &"开𠀀账号"[r.start as usize..r.end as usize]).collect();
        assert_eq!(covered, "𠀀账");
        assert!(nodes.iter().any(|v| v.text.as_deref() == Some("开发账号") && v.color_runs.is_empty()));

        let frame = scene.layout(&inp, false);
        let (w, h) = frame.size();
        let mut bgra = vec![0u8; (w * h * 4) as usize];
        scene.paint(&frame, &mut bgra, &text);
        assert!(bgra.as_chunks::<4>().0.iter().any(|p| p[3] == 255));
    }

    #[test]
    fn structured_preedit_view_renders_normal_slot_focus_editing_raw_and_elision() {
        let (theme, text, opts) = (wind_theme::Resolved::default(), MockText::new("", 16.0).unwrap(), CandidateSceneOptions::default());
        let cands = [cand("开设账号", &[])];
        let seg = |d: &str, surf: &str, suspect: u8, focus: PreeditSegFocus| PreeditSegView {
            display: d.into(),
            surface: surf.into(),
            suspect_level: suspect,
            focus_kind: focus,
        };

        // 1. Normal mode (`is_slot_focus == false`): renders raw codes + dotted underline + pinned + relay hint.
        let pv_normal = PreeditView {
            segments: vec![
                seg("ka", "开", 1, PreeditSegFocus::None),
                seg("fa", "设", 0, PreeditSegFocus::Pinned),
                seg("zh", "账", 0, PreeditSegFocus::None),
            ],
            is_slot_focus: false,
            capsule: None,
            status_hint: Some("→ 改「账」 · 已钉死 1 处".into()),
            warning: None,
            force_show_in_window: true,
        };
        let mut scene = CandidateScene;
        let normal_root = scene.build_tree(&base_inp(&cands, "ka fa zh", Some(&pv_normal), &theme, &text, &opts));
        let mut normal_nodes = Vec::new();
        collect(&normal_root, &mut normal_nodes);
        assert!(normal_nodes.iter().any(|v| v.text.as_deref() == Some("ka") && v.dotted_underline.is_some()));
        assert!(normal_nodes.iter().any(|v| v.text.as_deref() == Some("fa") && v.bg.is_some()));
        assert!(normal_nodes.iter().any(|v| v.text.as_deref() == Some("zh")));
        assert!(normal_nodes.iter().any(|v| v.text.as_deref() == Some("→ 改「账」 · 已钉死 1 处")));

        // 2. SlotFocus mode (`is_slot_focus == true`): renders full Chinese sentence context + `[字·码|]`
        //    + fallback to display when surface is empty + pinned highlight.
        let pv_slot = PreeditView {
            segments: vec![
                seg("ka", "开", 0, PreeditSegFocus::Pinned),
                seg("fas", "设", 0, PreeditSegFocus::SlotFocus),
                seg("zh", "账", 1, PreeditSegFocus::None),
                seg("ho", "", 0, PreeditSegFocus::None),
            ],
            is_slot_focus: true,
            capsule: Some("+s".into()),
            status_hint: Some("1-9选字 · ⌫改码 · Space上屏".into()),
            warning: Some("该码未命中".into()),
            force_show_in_window: true,
        };
        let inp_slot = base_inp(&cands, "ka fas zh ho", Some(&pv_slot), &theme, &text, &opts);
        let slot_root = scene.build_tree(&inp_slot);
        let mut slot_nodes = Vec::new();
        collect(&slot_root, &mut slot_nodes);
        assert!(slot_nodes.iter().any(|v| v.text.as_deref() == Some("开") && v.bg.is_some()));
        assert!(slot_nodes.iter().any(|v| v.text.as_deref() == Some("设·fas|") && !v.dashed_border && v.border.is_some() && v.bg.is_some()));
        assert!(slot_nodes.iter().any(|v| v.text.as_deref() == Some("账") && v.dotted_underline.is_some()));
        assert!(slot_nodes.iter().any(|v| v.text.as_deref() == Some("ho")));
        for expected in ["+s", "该码未命中", "1-9选字 · ⌫改码 · Space上屏"] {
            assert!(slot_nodes.iter().any(|v| v.text.as_deref() == Some(expected)));
        }

        let frame = scene.layout(&inp_slot, false);
        let (w, h) = frame.size();
        let mut bgra = vec![0u8; (w * h * 4) as usize];
        scene.paint(&frame, &mut bgra, &text);
        assert!(bgra.as_chunks::<4>().0.iter().any(|p| p[3] == 255));

        // 3. EditingRaw mode: non-empty (`✎ f|`) and empty (`✎ |`) with warm amber border + fill.
        let pv_edit = PreeditView {
            segments: vec![
                seg("ka", "开", 0, PreeditSegFocus::None),
                seg("f", "", 0, PreeditSegFocus::EditingRaw),
                seg("", "", 0, PreeditSegFocus::EditingRaw),
            ],
            is_slot_focus: true,
            capsule: Some("改码".into()),
            status_hint: Some("敲字母补码 · 再⌫删字 · Esc还原".into()),
            warning: None,
            force_show_in_window: true,
        };
        let edit_root = scene.build_tree(&base_inp(&cands, "ka f", Some(&pv_edit), &theme, &text, &opts));
        let mut edit_nodes = Vec::new();
        collect(&edit_root, &mut edit_nodes);
        assert!(edit_nodes.iter().any(|v| v.text.as_deref() == Some("✎ f|") && !v.dashed_border && v.border.is_some() && v.bg.is_some()));
        assert!(edit_nodes.iter().any(|v| v.text.as_deref() == Some("✎ |") && !v.dashed_border && v.border.is_some() && v.bg.is_some()));
        assert!(edit_nodes.iter().any(|v| v.text.as_deref() == Some("改码")));

        // 4. Long-sentence ellipsization anchors `SlotFocus` / `EditingRaw` near center.
        let long_pv = PreeditView {
            segments: (0..24)
                .map(|i| {
                    seg(
                        &format!("c{i}"),
                        &format!("字{i}"),
                        0,
                        if i == 18 { PreeditSegFocus::SlotFocus } else { PreeditSegFocus::None },
                    )
                })
                .collect(),
            is_slot_focus: true,
            capsule: Some("改字".into()),
            status_hint: None,
            warning: None,
            force_show_in_window: true,
        };
        let narrow = CandidateSceneInput {
            preedit_view: Some(&long_pv),
            screen_extent_px: Some((260, 1080)),
            ..inp_slot
        };
        let narrow_root = scene.build_tree(&narrow);
        let mut narrow_nodes = Vec::new();
        collect(&narrow_root, &mut narrow_nodes);
        for expected in ["字18·c18|", "…", "改字"] {
            assert!(narrow_nodes.iter().any(|v| v.text.as_deref() == Some(expected)));
        }

        // 5. English/equal-surface span in SlotFocus avoids duplicate `rust·rust|`.
        let pv_en = PreeditView {
            segments: vec![
                seg("ka", "开", 0, PreeditSegFocus::None),
                seg("rust", "rust", 0, PreeditSegFocus::SlotFocus),
            ],
            is_slot_focus: true,
            capsule: Some("改字".into()),
            status_hint: None,
            warning: None,
            force_show_in_window: true,
        };
        let en_root = scene.build_tree(&base_inp(&cands, "ka rust", Some(&pv_en), &theme, &text, &opts));
        let mut en_nodes = Vec::new();
        collect(&en_root, &mut en_nodes);
        assert!(en_nodes.iter().any(|v| v.text.as_deref() == Some("rust|")));
        assert!(!en_nodes.iter().any(|v| v.text.as_deref() == Some("rust·rust|")));
    }
}
