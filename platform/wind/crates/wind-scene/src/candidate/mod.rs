//! 候选窗场景：每帧把纯数据（[`CandidateSceneInput`]）构建成 View 树、排版、出命中矩形、绘制。

mod theme;

pub use theme::{EffectiveTheme, ThemeOverrides, effective_base_font_size, effective_theme};

use std::borrow::Cow;

use crate::text::{TextBackend, TextStyle};
use crate::view::{Align, Edges, Layout, LeftBar, Rect, View};
use wind_theme::DEFAULT_ACCENT_BAR_HEIGHT_RATIO;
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

const NEWLINE_GLYPH: char = '\u{21B5}';
const TAB_GLYPH: char = '\u{21E5}';

/// 把候选文本里的换行/制表符替换为可见符号，仅供显示；上屏仍走原文。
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
                out.push(NEWLINE_GLYPH);
            }
            '\n' => out.push(NEWLINE_GLYPH),
            '\t' => out.push(TAB_GLYPH),
            _ => out.push(c),
        }
    }
    Cow::Owned(out)
}

fn arrow_char<'a>(configured: &'a str, builtin: &'a str) -> &'a str {
    if configured.is_empty() {
        builtin
    } else {
        configured
    }
}

/// 低频配置：随配置重载才变，与每帧内容分开存。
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

/// 构建一帧候选树所需的全部输入。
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

/// 候选窗场景：按 [`CandidateSceneInput`] 构建 View 树、排版与绘制。
#[derive(Default)]
pub struct CandidateScene;

/// 一帧排版结果：[`CandidateScene::layout`] 产出，`relayout_above` / `hits` / `paint` 消费。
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
        let dp = if self.vertical {
            self.opts.min_window_width_vertical
        } else {
            self.opts.min_window_width_horizontal
        };
        CandidateScene::dp_to_px(dp, self.scale)
    }

    pub fn min_window_h_px(&self) -> u32 {
        let dp = if self.vertical {
            self.opts.min_window_height_vertical
        } else {
            self.opts.min_window_height_horizontal
        };
        CandidateScene::dp_to_px(dp, self.scale)
    }

    pub fn screen_safety_max_width_px(&self) -> u32 {
        const FALLBACK_SAFETY_DP: u32 = 3000;
        match self.screen_extent_px {
            Some((w, _)) => w,
            None => CandidateScene::dp_to_px(FALLBACK_SAFETY_DP, self.scale),
        }
    }

    /// 按目标像素宽度截断文本：超出则截到刚好放得下「前缀+…」的最长前缀，未超出原样返回。
    pub fn truncate_text_for_width(&self, text: &str, style: &TextStyle, max_w: f32) -> String {
        if text.is_empty() {
            return String::new();
        }
        const WIDTH_EPS: f32 = 0.5;
        if max_w > 0.0 && self.text_renderer.measure(text, style).width <= max_w + WIDTH_EPS {
            return text.to_string();
        }
        let chars: Vec<char> = text.chars().collect();
        let (mut lo, mut hi) = (0usize, if max_w > 0.0 { chars.len() } else { 0 });
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            let probe: String = chars[..mid].iter().chain(['…'].iter()).collect();
            if self.text_renderer.measure(&probe, style).width <= max_w + WIDTH_EPS {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let keep = lo.max(1).min(chars.len());
        chars[..keep].iter().chain(['…'].iter()).collect()
    }

    /// 逐行按宽截断（`\n` 分行）；全部放得下返回 `None`。
    pub fn truncate_lines_for_width(
        &self,
        src: &str,
        style: &TextStyle,
        max_w: f32,
    ) -> Option<String> {
        let mut parts = Vec::new();
        let mut changed = false;
        for line in src.split('\n') {
            let shown = self.truncate_text_for_width(line, style, max_w);
            if shown != line {
                changed = true;
            }
            parts.push(shown);
        }
        changed.then(|| parts.join("\n"))
    }

    pub fn pager_display_now(&self) -> &str {
        if self.vertical {
            &self.opts.pager_display.1
        } else {
            &self.opts.pager_display.0
        }
    }

    pub fn page_number_display_now(&self) -> &str {
        if self.vertical {
            &self.opts.page_number_display.1
        } else {
            &self.opts.page_number_display.0
        }
    }

    pub fn pager_visible(&self) -> bool {
        match self.pager_display_now() {
            "hide" => false,
            "always" => true,
            "auto" => self.total_pages > 1,
            _ => {
                let b = &self.theme.behavior;
                if b.hide_pager {
                    false
                } else if b.always_show_pager {
                    true
                } else {
                    self.total_pages > 1
                }
            }
        }
    }

    pub fn page_number_visible(&self) -> bool {
        match self.page_number_display_now() {
            "show" => true,
            "hide" => false,
            _ => self.theme.behavior.show_page_number,
        }
    }

    pub fn arrow_slot_w(
        &self,
        txt: &str,
        base_w: f32,
        fs: f32,
        footer: &wind_theme::RvNode,
    ) -> f32 {
        let style =
            CandidateScene::measure_style(fs, footer.font_weight, footer.font_family.as_deref());
        base_w.max(self.text_renderer.measure(txt, &style).width)
    }

    pub fn preedit_view(&self, fs: f32, max_w: f32) -> View {
        let v = &self.theme.views;
        let display = self.truncate_text_for_width(
            self.preedit,
            &CandidateScene::measure_style(
                fs,
                v.preedit_bar.font_weight,
                v.preedit_bar.font_family.as_deref(),
            ),
            max_w,
        );
        let color = v.preedit_bar.text_color.unwrap_or([100, 100, 100, 255]);
        let caret_w = self.scale.max(1.0);
        View::leaf(display, color)
            .font_size(fs)
            .font_weight(v.preedit_bar.font_weight)
            .font_family(v.preedit_bar.font_family.clone())
            .caret_at(self.preedit_caret, caret_w)
    }

    /// 结构化预编辑条（稳态疑点虚线下划线 / 浅虚框 / 实心锁格 / 预览高亮 / 已钉死 / 句尾胶囊 / 提示告警）。
    pub fn structured_preedit_view(&self, pv: &PreeditView, fs: f32, max_w: f32) -> View {
        let s = self.scale;
        let t = self.theme;
        let v = &t.views;
        let base_color = v.preedit_bar.text_color.unwrap_or([100, 100, 100, 255]);
        let weight = v.preedit_bar.font_weight;
        let family = v.preedit_bar.font_family.clone();
        let bg_sample = v
            .preedit_bar
            .bg_color
            .or(v.window.bg_color)
            .unwrap_or(wind_theme::fallback::WINDOW_BG);
        let is_dark = crate::span_runs::rel_luma(bg_sample) < 0.35;
        let accent = v
            .accent_bar
            .bg_color
            .unwrap_or_else(|| t.color("accent", [0, 114, 214, 255]));
        let warn_fg = if is_dark {
            [255, 196, 92, 255]
        } else {
            [196, 96, 12, 255]
        };
        let warn_bg = if is_dark {
            [92, 58, 18, 210]
        } else {
            [255, 242, 214, 255]
        };
        let ok_bg = if is_dark {
            [28, 84, 52, 220]
        } else {
            [220, 246, 228, 255]
        };
        let ok_fg = if is_dark {
            [144, 242, 176, 255]
        } else {
            [20, 116, 54, 255]
        };
        let locked_bg = [accent[0], accent[1], accent[2], if is_dark { 68 } else { 36 }];
        let pinned_bg = if is_dark {
            [70, 96, 134, 130]
        } else {
            [226, 238, 252, 255]
        };
        let dim_color = t.color(
            "text_dim",
            if is_dark {
                [172, 176, 186, 255]
            } else {
                [120, 124, 132, 255]
            },
        );

        let seg_style = CandidateScene::measure_style(fs, weight, family.as_deref());
        let chip_fs = (fs * 0.90).max(10.0 * s);
        let hint_fs = (fs * 0.84).max(9.5 * s);
        let chip_style = CandidateScene::measure_style(chip_fs, weight, family.as_deref());
        let hint_style = CandidateScene::measure_style(hint_fs, 0, family.as_deref());
        let chip_pad = Edges::xy(5.0 * s, 1.0 * s);
        let seg_gap = 3.0 * s;

        let capsule_text = pv.capsule.as_deref().filter(|c| !c.is_empty());
        let warning_text = pv.warning.as_deref().filter(|w| !w.is_empty());
        let hint_text = pv.status_hint.as_deref().filter(|h| !h.is_empty());

        let measure_chip = |txt: &str, st: &TextStyle| -> f32 {
            self.text_renderer.measure(txt, st).width + chip_pad.l + chip_pad.r + 4.0 * s
        };
        let capsule_w = capsule_text.map_or(0.0, |c| measure_chip(c, &chip_style));
        let warning_w = warning_text.map_or(0.0, |w| measure_chip(w, &chip_style));
        let raw_hint_w = hint_text
            .map_or(0.0, |h| self.text_renderer.measure(h, &hint_style).width + 6.0 * s);
        let show_hint = hint_text.is_some()
            && (capsule_w + warning_w + raw_hint_w <= max_w * 0.65 || pv.segments.is_empty());
        let reserve_w = capsule_w + warning_w + if show_hint { raw_hint_w } else { 0.0 };
        let seg_budget = (max_w - reserve_w).max(28.0 * s);

        let seg_widths: Vec<f32> = pv
            .segments
            .iter()
            .map(|seg| {
                let extra_x = match seg.focus_kind {
                    PreeditSegFocus::None => 0.0,
                    _ => 5.0 * s,
                };
                self.text_renderer.measure(&seg.display, &seg_style).width + extra_x
            })
            .collect();
        let total_seg_w: f32 = seg_widths.iter().sum::<f32>()
            + seg_gap * pv.segments.len().saturating_sub(1) as f32;

        let (start_idx, end_idx) = if pv.segments.is_empty() || total_seg_w <= seg_budget + 0.5 {
            (0usize, pv.segments.len())
        } else {
            let anchor = pv
                .segments
                .iter()
                .position(|seg| {
                    matches!(
                        seg.focus_kind,
                        PreeditSegFocus::LockedSolid
                            | PreeditSegFocus::SoftSuspect
                            | PreeditSegFocus::AmendPreview
                    )
                })
                .unwrap_or_else(|| pv.segments.len().saturating_sub(1));
            let ell_w = self.text_renderer.measure("…", &seg_style).width + seg_gap;
            let mut lo = anchor;
            let mut hi = anchor + 1;
            let mut used = seg_widths[anchor];
            loop {
                let mut grew = false;
                if lo > 0 {
                    let need = seg_widths[lo - 1] + seg_gap + if lo - 1 > 0 { ell_w } else { 0.0 };
                    let right_ell = if hi < pv.segments.len() { ell_w } else { 0.0 };
                    if used + need + right_ell <= seg_budget {
                        lo -= 1;
                        used += seg_widths[lo] + seg_gap;
                        grew = true;
                    }
                }
                if hi < pv.segments.len() {
                    let need = seg_widths[hi]
                        + seg_gap
                        + if hi + 1 < pv.segments.len() {
                            ell_w
                        } else {
                            0.0
                        };
                    let left_ell = if lo > 0 { ell_w } else { 0.0 };
                    if used + need + left_ell <= seg_budget {
                        used += seg_widths[hi] + seg_gap;
                        hi += 1;
                        grew = true;
                    }
                }
                if !grew {
                    break;
                }
            }
            (lo, hi)
        };

        let mut row = View::container(Layout::Row)
            .cross(Align::Center)
            .gap(seg_gap);
        if start_idx > 0 {
            row = row.child(
                View::leaf("…".to_string(), dim_color)
                    .font_size(fs)
                    .font_weight(weight)
                    .font_family(family.clone()),
            );
        }
        for seg in &pv.segments[start_idx..end_idx] {
            let text_col = match seg.focus_kind {
                PreeditSegFocus::AmendPreview => ok_fg,
                PreeditSegFocus::LockedSolid => accent,
                _ => base_color,
            };
            let mut leaf = View::leaf(seg.display.clone(), text_col)
                .font_size(fs)
                .font_weight(weight)
                .font_family(family.clone());
            match seg.focus_kind {
                PreeditSegFocus::SoftSuspect => {
                    leaf = leaf
                        .pad(Edges::xy(2.5 * s, 0.5 * s))
                        .radius(3.0 * s)
                        .border(accent, (1.25 * s).max(1.0))
                        .dashed_border(true);
                }
                PreeditSegFocus::LockedSolid => {
                    leaf = leaf
                        .pad(Edges::xy(2.5 * s, 0.5 * s))
                        .radius(3.0 * s)
                        .bg(locked_bg)
                        .border(accent, (1.5 * s).max(1.0));
                }
                PreeditSegFocus::AmendPreview => {
                    leaf = leaf
                        .pad(Edges::xy(2.5 * s, 0.5 * s))
                        .radius(3.0 * s)
                        .bg(ok_bg);
                }
                PreeditSegFocus::Pinned => {
                    leaf = leaf
                        .pad(Edges::xy(2.5 * s, 0.5 * s))
                        .radius(3.0 * s)
                        .bg(pinned_bg);
                }
                PreeditSegFocus::None => {
                    if seg.suspect_level > 0 {
                        leaf = leaf
                            .pad(Edges {
                                b: (2.0 * s).max(2.0),
                                ..Edges::default()
                            })
                            .dotted_underline(warn_fg, (1.5 * s).max(1.0));
                    }
                }
            }
            row = row.child(leaf);
        }
        if end_idx < pv.segments.len() {
            row = row.child(
                View::leaf("…".to_string(), dim_color)
                    .font_size(fs)
                    .font_weight(weight)
                    .font_family(family.clone()),
            );
        }
        if let Some(cap) = capsule_text {
            row = row.child(
                View::leaf(cap.to_string(), accent)
                    .font_size(chip_fs)
                    .font_weight(weight)
                    .font_family(family.clone())
                    .bg(locked_bg)
                    .border(accent, (1.0 * s).max(1.0))
                    .radius(4.0 * s)
                    .pad(chip_pad)
                    .margin(Edges {
                        l: 4.0 * s,
                        ..Edges::default()
                    }),
            );
        }
        if let Some(warn) = warning_text {
            row = row.child(
                View::leaf(warn.to_string(), warn_fg)
                    .font_size(chip_fs)
                    .font_weight(weight)
                    .font_family(family.clone())
                    .bg(warn_bg)
                    .border(warn_fg, (1.0 * s).max(1.0))
                    .radius(4.0 * s)
                    .pad(chip_pad)
                    .margin(Edges {
                        l: 4.0 * s,
                        ..Edges::default()
                    }),
            );
        }
        if show_hint && let Some(hint) = hint_text {
            row = row.child(
                View::leaf(hint.to_string(), dim_color)
                    .font_size(hint_fs)
                    .font_family(family)
                    .margin(Edges {
                        l: 4.0 * s,
                        ..Edges::default()
                    }),
            );
        }
        row
    }
}

impl CandidateScene {
    pub fn dp_to_px(dp: u32, scale: f32) -> u32 {
        if dp == 0 {
            return 0;
        }
        (dp as f32 * scale).ceil().max(1.0) as u32
    }

    pub fn measure_style(fs: f32, weight: i32, family: Option<&str>) -> TextStyle<'_> {
        TextStyle {
            family: family.filter(|s| !s.trim().is_empty()),
            size: fs,
            weight: if weight > 0 { weight } else { 0 },
        }
    }

    pub fn water_fill(demands: &[f32], total: f32, floor: f32) -> Vec<f32> {
        let n = demands.len();
        if n == 0 {
            return Vec::new();
        }
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|a, b| demands[*a].total_cmp(&demands[*b]));
        let mut out = vec![0.0f32; n];
        let mut remaining = total;
        for (k, &i) in idx.iter().enumerate() {
            let share = remaining / (n - k) as f32;
            let give = demands[i].min(share).max(floor);
            out[i] = give;
            remaining = (remaining - give).max(0.0);
        }
        out
    }

    pub fn above_layout(above: bool, vertical: bool, flip: bool, swap: bool) -> (bool, bool) {
        (above && vertical && flip, above && swap)
    }

    pub fn shadow_params(&self, inp: &CandidateSceneInput) -> Option<crate::view::SoftShadow> {
        let v = &inp.theme.views;
        crate::view::SoftShadow::build(
            v.shadow_offset_x,
            v.shadow_offset_y,
            v.shadow_blur,
            v.shadow_spread,
            v.shadow_spread_offset_x,
            v.shadow_spread_offset_y,
            v.shadow_color,
            inp.scale,
        )
    }

    pub fn layout(&mut self, inp: &CandidateSceneInput, soft_shadow: bool) -> SceneFrame {
        let mut root = self.build_tree(inp);
        let shadow = if soft_shadow {
            self.shadow_params(inp)
        } else {
            None
        };
        let tr = inp.text_renderer;
        let margins = match &shadow {
            Some(s) => s.margins(),
            None => (0, 0, 0, 0),
        };
        root.layout(margins.0 as f32, margins.1 as f32, tr);

        let (ml, _, mr, _) = margins;
        let (w_f, h_f) = root.measured_size();
        let mut content_w = (w_f.ceil() as u32).max(40);
        if inp.vertical && !inp.candidates.is_empty() {
            let vmax = inp.theme.behavior.vertical_max_width;
            if vmax > 0 {
                let vmax_px = Self::dp_to_px(vmax as u32, inp.scale).max(40);
                content_w = content_w.min(vmax_px.max(inp.min_window_w_px()));
            }
        }
        let safety_max_w = inp.screen_safety_max_width_px().saturating_sub(ml + mr);
        let before_safety = content_w;
        content_w = content_w.min(safety_max_w.max(inp.min_window_w_px()));
        let content_h = (h_f.ceil() as u32).max(24);
        let shadow_radius = inp
            .theme
            .views
            .window
            .border_radius
            .map(|d| d.resolve(inp.scale, 0.0))
            .unwrap_or(8.0 * inp.scale);
        SceneFrame {
            root,
            shadow,
            shadow_radius,
            margins,
            natural_w: w_f,
            content_w,
            content_h,
            safety_clamped: (content_w < before_safety).then_some((before_safety, safety_max_w)),
        }
    }

    pub fn relayout_above(&self, inp: &CandidateSceneInput, f: &mut SceneFrame) {
        let (flip, swap) = Self::above_layout(
            inp.above,
            inp.vertical,
            inp.opts.flip_when_above,
            inp.opts.swap_preedit_when_above,
        );
        if flip || swap {
            let (ml, mt, _, _) = f.margins;
            f.root = self.build_tree(inp);
            f.root.layout(ml as f32, mt as f32, inp.text_renderer);
        }
    }

    pub fn hits(&self, f: &SceneFrame) -> Vec<(i32, Rect)> {
        let mut out = Vec::new();
        f.root.collect_hits(&mut out);
        out
    }

    pub fn paint(&self, f: &SceneFrame, buf: &mut [u8], tr: &dyn TextBackend) {
        let (width, height) = f.size();
        let (ml, mt, _, _) = f.margins;
        if let Some(s) = &f.shadow {
            s.paint(
                buf,
                width,
                height,
                ml as f32,
                mt as f32,
                f.content_w as f32,
                f.content_h as f32,
                f.shadow_radius,
            );
        }
        f.root.paint(buf, width, height, tr);
    }

    pub fn build_tree(&self, inp: &CandidateSceneInput) -> View {
        use wind_theme::rvnode::{RvEdges, RvNode};
        use wind_theme::schema::Dim;
        let above = inp.above;
        let t = &inp.theme;
        let v = &t.views;
        let text_family: Option<String> = v.text.font_family.clone();
        let (flip_cands, swap_bands) = Self::above_layout(
            above,
            inp.vertical,
            inp.opts.flip_when_above,
            inp.opts.swap_preedit_when_above,
        );
        let structured_preedit = inp.preedit_view.filter(|pv| !pv.is_empty());
        let has_preedit_content = !inp.preedit.is_empty() || structured_preedit.is_some();
        let pager_will_inline = inp.opts.pager_in_preedit
            && has_preedit_content
            && !inp.preedit_embedded
            && inp.pager_visible();
        let s = inp.scale;
        let base_fs = inp.base_font_logical * s;
        let node_fs = |n: &RvNode| (base_fs + n.font_size * s).max(6.0 * s);
        let index_fs = node_fs(&v.index);
        let text_fs = node_fs(&v.text);
        let preedit_fs = node_fs(&v.preedit_bar);
        let min_win_w = inp.min_window_w_px() as f32;
        let min_win_h = inp.min_window_h_px() as f32;

        let col = |o: Option<[u8; 4]>, d: [u8; 4]| o.unwrap_or(d);
        let dim = |o: Option<Dim>, def_logical: f32| {
            o.map(|x| x.resolve(s, 0.0)).unwrap_or(def_logical * s)
        };
        let edges_or = |e: &RvEdges, d: [f32; 4]| Edges {
            t: e.top.map(|x| x.resolve(s, 0.0)).unwrap_or(d[0] * s),
            r: e.right.map(|x| x.resolve(s, 0.0)).unwrap_or(d[1] * s),
            b: e.bottom.map(|x| x.resolve(s, 0.0)).unwrap_or(d[2] * s),
            l: e.left.map(|x| x.resolve(s, 0.0)).unwrap_or(d[3] * s),
        };
        let window_pad = edges_or(&v.window.padding, [6.0, 8.0, 6.0, 8.0]);
        let content_budget_px: f32 = {
            let (ml, _, mr, _) = match self.shadow_params(inp) {
                Some(sh) => sh.margins(),
                None => (0, 0, 0, 0),
            };
            let mut bound = inp.screen_safety_max_width_px().saturating_sub(ml + mr);
            if inp.vertical && !inp.candidates.is_empty() {
                let vmax = t.behavior.vertical_max_width;
                if vmax > 0 {
                    bound = bound.min(Self::dp_to_px(vmax as u32, s).max(40));
                }
            }
            bound.max(inp.min_window_w_px()) as f32
        };
        let preedit_pad = edges_or(&v.preedit_bar.padding, [3.0, 8.0, 3.0, 8.0]);
        let min_text_w = 20.0 * s;
        let patch_bg =
            |p: &Option<Box<RvNode>>, d: [u8; 4]| p.as_ref().and_then(|n| n.bg_color).unwrap_or(d);
        let eff_text = |node: &RvNode, base: [u8; 4], sel: bool, hov: bool| -> [u8; 4] {
            wind_theme::body_color(node, text_state(sel, hov), base)
        };
        let eff_weight = |node: &RvNode, item: &RvNode, sel: bool, hov: bool| -> i32 {
            let state = |n: &RvNode| -> Option<i32> {
                let st = if sel {
                    n.selected.as_deref()
                } else if hov {
                    n.hover.as_deref()
                } else {
                    None
                };
                st.map(|s| s.font_weight).filter(|w| *w != 0)
            };
            state(node)
                .or_else(|| state(item))
                .or_else(|| (node.font_weight != 0).then_some(node.font_weight))
                .or_else(|| (item.font_weight != 0).then_some(item.font_weight))
                .unwrap_or(0)
        };
        let eff_border = |node: &RvNode, sel: bool, hov: bool| -> Option<([u8; 4], f32, f32)> {
            let st = if sel {
                node.selected.as_deref()
            } else if hov {
                node.hover.as_deref()
            } else {
                None
            };
            let color = st.and_then(|n| n.border_color).or(node.border_color)?;
            let width = st
                .and_then(|n| n.border_width)
                .or(node.border_width)
                .map(|d| d.resolve(s, 0.0))
                .unwrap_or(s)
                .max(1.0);
            let radius = st
                .and_then(|n| n.border_radius)
                .or(node.border_radius)
                .map(|d| d.resolve(s, 0.0))
                .unwrap_or(0.0);
            Some((color, width, radius))
        };
        let eff_bg = |node: &RvNode, sel: bool, hov: bool| -> Option<[u8; 4]> {
            let st = if sel {
                node.selected.as_deref()
            } else if hov {
                node.hover.as_deref()
            } else {
                None
            };
            st.and_then(|n| n.bg_color).or(node.bg_color)
        };

        let decorate_box = |mut view: View, node: &RvNode| -> View {
            if let Some(c) = node.bg_color {
                view = view.bg(c);
            }
            if let Some(r) = node.border_radius {
                view = view.radius(r.resolve(s, 0.0));
            }
            if let Some(bc) = node.border_color {
                view = view.border(bc, dim(node.border_width, 0.0).max(1.0));
            }
            view
        };

        let decorate_mode_chip = |chip: View| -> View {
            let border = eff_border(&v.mode_label, false, false);
            if v.mode_label.bg_color.is_none() && border.is_none() {
                return chip;
            }
            let mut chip = chip
                .radius(dim(
                    v.mode_label.border_radius.or(v.item.border_radius),
                    4.0,
                ))
                .pad(edges_or(&v.mode_label.padding, [1.0, 6.0, 1.0, 6.0]));
            if let Some(bg) = v.mode_label.bg_color {
                chip = chip.bg(bg);
            }
            if let Some((bc, bw, _)) = border {
                chip = chip.border(bc, bw);
            }
            chip
        };

        let mode_chip_node_w = || -> f32 {
            if inp.mode_label.is_empty() {
                return 0.0;
            }
            let chip_pad = if v.mode_label.bg_color.is_some()
                || eff_border(&v.mode_label, false, false).is_some()
            {
                let p = edges_or(&v.mode_label.padding, [1.0, 6.0, 1.0, 6.0]);
                p.l + p.r
            } else {
                0.0
            };
            inp.text_renderer
                .measure(
                    inp.mode_label,
                    &Self::measure_style(
                        node_fs(&v.mode_label),
                        v.mode_label.font_weight,
                        v.mode_label.font_family.as_deref(),
                    ),
                )
                .width
                + chip_pad
        };
        let pager_node_w = || -> f32 {
            let footer_fs = node_fs(&v.footer_bar);
            let fpad = edges_or(&v.footer_bar.padding, [0.0, 6.0, 0.0, 6.0]);
            let fmargin = edges_or(&v.footer_bar.margin, [0.0, 0.0, 0.0, 8.0]);
            let num_w = if inp.page_number_visible() {
                inp.text_renderer
                    .measure(
                        &format!("{}/{}", inp.page, inp.total_pages),
                        &Self::measure_style(
                            footer_fs,
                            v.footer_bar.font_weight,
                            v.footer_bar.font_family.as_deref(),
                        ),
                    )
                    .width
            } else {
                0.0
            };
            let base = footer_fs + fpad.l + fpad.r;
            let fb = &v.footer_bar;
            inp.arrow_slot_w(arrow_char(&fb.prev_char, "‹"), base, footer_fs, fb)
                + inp.arrow_slot_w(arrow_char(&fb.next_char, "›"), base, footer_fs, fb)
                + num_w
                + fmargin.l
                + fmargin.r
        };

        let preedit_bar_right_reserve_px = {
            let chip = if inp.mode_label.is_empty() {
                0.0
            } else {
                12.0 * s + mode_chip_node_w()
            };
            let pager = if pager_will_inline {
                pager_node_w()
            } else {
                0.0
            };
            chip + pager
        };
        let preedit_bar_text_budget_px = (content_budget_px
            - window_pad.l
            - window_pad.r
            - preedit_pad.l
            - preedit_pad.r
            - preedit_bar_right_reserve_px)
            .max(min_text_w);

        let mut root = View::container(Layout::Column)
            .bg(col(v.window.bg_color, wind_theme::fallback::WINDOW_BG))
            .border(
                col(v.window.border_color, [200, 200, 200, 200]),
                dim(v.window.border_width, 1.0).max(1.0),
            )
            .radius(dim(v.window.border_radius, 8.0))
            .clip_to_corners()
            .pad(window_pad)
            .gap(dim(v.window_gap, 0.0))
            .min_w(min_win_w)
            .min_h(min_win_h)
            .main(if above { Align::End } else { Align::Start });

        let mut preedit_band: Option<View> = None;
        let mut preedit_sep: Option<View> = None;
        if has_preedit_content && !inp.preedit_embedded {
            let preedit_content_node = match structured_preedit {
                Some(pv) => inp.structured_preedit_view(pv, preedit_fs, preedit_bar_text_budget_px),
                None => inp.preedit_view(preedit_fs, preedit_bar_text_budget_px),
            };
            let mut band = View::container(Layout::Row)
                .cross(Align::Center)
                .bg(col(v.preedit_bar.bg_color, [240, 240, 240, 255]))
                .radius(dim(
                    v.preedit_bar.border_radius.or(v.item.border_radius),
                    4.0,
                ))
                .pad(preedit_pad)
                .margin(edges_or(&v.preedit_bar.margin, [0.0; 4]))
                .child(preedit_content_node);
            if let Some(bc) = v.preedit_bar.border_color {
                band = band.border(bc, dim(v.preedit_bar.border_width, 0.0).max(1.0));
            }
            let need_right_align = !inp.mode_label.is_empty() || pager_will_inline;
            band = band.fill_cross();
            if need_right_align {
                band = band.child(View::spacer());
            }
            if !inp.mode_label.is_empty() {
                let ml_fs = node_fs(&v.mode_label);
                let chip = decorate_mode_chip(
                    View::leaf(
                        inp.mode_label,
                        col(v.mode_label.text_color, [120, 120, 128, 255]),
                    )
                    .font_size(ml_fs)
                    .font_weight(v.mode_label.font_weight)
                    .font_family(v.mode_label.font_family.clone())
                    .margin(Edges {
                        l: 12.0 * s,
                        ..Edges::default()
                    }),
                );
                band = band.child(chip);
            }
            let sep_col = v
                .divider
                .bg_color
                .unwrap_or_else(|| t.color("separator", [0, 0, 0, 0]));
            let preedit_designed = sep_col[3] > 0 && v.divider_enabled != Some(false);
            preedit_band = Some(band);
            if preedit_designed {
                let thick = v
                    .divider_height
                    .map(|d| d.resolve(s, 0.0))
                    .unwrap_or(s)
                    .round()
                    .max(1.0);
                let mut line = View::container(Layout::Row)
                    .bg(sep_col)
                    .fixed_h(thick)
                    .fill_cross()
                    .margin(edges_or(&v.divider.margin, [0.0, 0.0, 4.0, 0.0]));
                if let Some(r) = v.divider.border_radius {
                    line = line.radius(r.resolve(s, 0.0));
                }
                preedit_sep = Some(line);
            }
        }

        let text_color = col(v.text.text_color, TEXT_FALLBACK);
        let sel_bg = patch_bg(&v.item.selected, wind_theme::fallback::SELECTED_BG);
        let hover_bg = patch_bg(&v.item.hover, wind_theme::fallback::HOVER_BG);
        let index_color = col(v.index.text_color, [66, 133, 244, 255]);
        let comment_color = col(v.comment.text_color, COMMENT_FALLBACK);
        let comment_fs = node_fs(&v.comment);
        let index_circle = v.index.bg_shape == "circle";
        let index_circle_bg = col(v.index.bg_color, [66, 133, 244, 255]);
        let item_pad = edges_or(&v.item.padding, [7.0, 10.0, 7.0, 8.0]);
        let item_radius = dim(v.item.border_radius, 4.0);
        let item_spacing = v.item_spacing.map(|d| d.resolve(s, 0.0)).unwrap_or(0.0);
        let box_gap = (item_spacing - item_pad.l - item_pad.r).max(0.0);
        let row_gap_v = dim(v.row_gap, 0.0);
        let accent_bar = v.accent_bar_enabled.then(|| LeftBar {
            color: col(v.accent_bar.bg_color, [66, 133, 244, 255]),
            width: dim(v.accent_bar_width, 3.0),
            height_ratio: if v.accent_bar_height_ratio > 0.0 {
                v.accent_bar_height_ratio
            } else {
                DEFAULT_ACCENT_BAR_HEIGHT_RATIO
            },
            offset: dim(v.accent_bar_offset, 0.0),
        });

        let list_vertical = inp.vertical && !inp.candidates.is_empty();
        let list_pad = edges_or(&v.candidate_list.padding, [0.0; 4]);
        let mut list = decorate_box(
            if list_vertical {
                View::container(Layout::Column).gap(row_gap_v).fill_cross()
            } else {
                View::container(Layout::Row)
                    .gap(box_gap)
                    .cross(Align::Center)
            }
            .pad(list_pad),
            &v.candidate_list,
        );

        let text_pad = edges_or(&v.text.padding, [0.0; 4]);
        let reversed = flip_cands;
        let mut order: Vec<(usize, &CandidateItem)> = inp.candidates.iter().enumerate().collect();
        if reversed {
            order.reverse();
        }
        let displays: Vec<Cow<'_, str>> = order
            .iter()
            .map(|(_, c)| visible_whitespace(&c.text))
            .collect();
        let gap_w = if list_vertical { 0.0 } else { box_gap };
        type WidthPairs = Vec<(f32, f32)>;
        let (cand_metrics, cand_comment_w): (WidthPairs, WidthPairs) = order
            .iter()
            .zip(&displays)
            .map(|((i, cand), display)| {
                let is_sel = *i == inp.selected;
                let is_hover = inp.hover >= 0 && inp.hover as usize == *i;
                let idx_w = if cand.no_index {
                    0.0
                } else {
                    let marker = if cand.label.is_empty() {
                        (i + 1).to_string()
                    } else {
                        cand.label.clone()
                    };
                    let ip = edges_or(&v.index.padding, [0.0; 4]);
                    let im = edges_or(&v.index.margin, [0.0; 4]);
                    let base = if index_circle {
                        (index_fs * 1.5).round()
                    } else {
                        inp.text_renderer
                            .measure(
                                &marker,
                                &Self::measure_style(
                                    index_fs,
                                    eff_weight(&v.index, &v.item, is_sel, is_hover),
                                    v.index.font_family.as_deref(),
                                ),
                            )
                            .width
                    };
                    base + ip.l + ip.r + im.l + im.r
                };
                let (comment_w, comment_box) = if cand.comment.is_empty() {
                    (0.0, 0.0)
                } else {
                    let cp = edges_or(&v.comment.padding, [0.0; 4]);
                    let cm = edges_or(&v.comment.margin, [0.0, 0.0, 0.0, 6.0]);
                    let bx = cp.l + cp.r + cm.l + cm.r;
                    let tw = inp
                        .text_renderer
                        .measure(
                            &cand.comment,
                            &Self::measure_style(
                                comment_fs,
                                eff_weight(&v.comment, &v.item, is_sel, is_hover),
                                v.comment.font_family.as_deref(),
                            ),
                        )
                        .width;
                    (tw + bx, bx)
                };
                let tm = if cand.no_index {
                    Edges::default()
                } else {
                    edges_or(&v.text.margin, [0.0, 0.0, 0.0, 4.0])
                };
                let fixed = item_pad.l
                    + item_pad.r
                    + idx_w
                    + comment_w
                    + text_pad.l
                    + text_pad.r
                    + tm.l
                    + tm.r
                    + gap_w;
                let natural = inp
                    .text_renderer
                    .measure(
                        display.as_ref(),
                        &Self::measure_style(
                            text_fs,
                            eff_weight(&v.text, &v.item, is_sel, is_hover),
                            text_family.as_deref(),
                        ),
                    )
                    .width;
                ((fixed, natural), (comment_w, comment_box))
            })
            .unzip();
        let row_budget =
            (content_budget_px - window_pad.l - window_pad.r - list_pad.l - list_pad.r).max(0.0);
        let preedit_competes = !list_vertical && inp.preedit_embedded && !inp.preedit.is_empty();
        let preedit_natural = if inp.preedit.is_empty() {
            0.0
        } else {
            inp.text_renderer
                .measure(
                    inp.preedit,
                    &Self::measure_style(
                        preedit_fs,
                        v.preedit_bar.font_weight,
                        v.preedit_bar.font_family.as_deref(),
                    ),
                )
                .width
        };
        let preedit_bar_shown_pre = has_preedit_content && !inp.preedit_embedded;
        let mode_label_row_w =
            if !list_vertical && !inp.mode_label.is_empty() && !preedit_bar_shown_pre {
                mode_chip_node_w()
                    + if inp.candidates.is_empty() {
                        0.0
                    } else {
                        12.0 * s
                    }
                    + box_gap
            } else {
                0.0
            };
        let pager_in_inline_row = inp.opts.pager_in_preedit
            && has_preedit_content
            && inp.preedit_embedded
            && list_vertical
            && inp.pager_visible();
        let pager_row_w = if inp.pager_visible()
            && ((!list_vertical && !pager_will_inline) || pager_in_inline_row)
        {
            pager_node_w() + box_gap
        } else {
            0.0
        };
        let preedit_fixed = if preedit_competes {
            preedit_pad.l + 16.0 * s + box_gap
        } else {
            0.0
        };

        let mut cand_comment_budgets: Vec<Option<f32>> = vec![None; cand_metrics.len()];
        let (inline_preedit_budget_px, cand_text_budgets) = if list_vertical {
            let text_budgets = cand_metrics
                .iter()
                .zip(&cand_comment_w)
                .zip(cand_comment_budgets.iter_mut())
                .map(|(((fixed, natural), &(c_w, c_box)), c_budget)| {
                    if c_w <= 0.0 {
                        return (row_budget - fixed).max(min_text_w);
                    }
                    let base = fixed - c_w;
                    let reserve = c_w.min(c_box + min_text_w);
                    let text_budget = (row_budget - base - reserve).max(min_text_w);
                    *c_budget = Some(
                        (row_budget - base - natural.min(text_budget) - c_box).max(min_text_w),
                    );
                    text_budget
                })
                .collect::<Vec<f32>>();
            (
                (row_budget - preedit_pad.l - pager_row_w).max(min_text_w),
                text_budgets,
            )
        } else {
            let fixed_sum: f32 = cand_metrics.iter().map(|(f, _)| *f).sum();
            let avail = row_budget - mode_label_row_w - pager_row_w - fixed_sum - preedit_fixed;
            let mut demands: Vec<f32> = Vec::with_capacity(cand_metrics.len() + 1);
            if preedit_competes {
                demands.push(preedit_natural);
            }
            demands.extend(cand_metrics.iter().map(|(_, n)| *n));
            let alloc = Self::water_fill(&demands, avail, min_text_w);
            if preedit_competes {
                (alloc[0], alloc[1..].to_vec())
            } else {
                ((row_budget - preedit_pad.l).max(min_text_w), alloc)
            }
        };

        let mut pager = if inp.pager_visible() {
            let disabled = v
                .footer_bar
                .disabled
                .as_ref()
                .and_then(|d| d.text_color)
                .unwrap_or_else(|| t.color("text_hint", [180, 180, 185, 255]));
            let marker_c = t.color("text_dim", [140, 140, 145, 255]);
            let accent = col(v.accent_bar.bg_color, [66, 133, 244, 255]);
            let arrow_on = col(v.footer_bar.text_color, accent);
            let footer_fs = node_fs(&v.footer_bar);
            let prev_on = inp.page > 1;
            let next_on = inp.page < inp.total_pages;
            let fpad = edges_or(&v.footer_bar.padding, [0.0, 6.0, 0.0, 6.0]);
            let arrow_w = footer_fs + fpad.l + fpad.r;
            let row_h = if pager_will_inline || pager_in_inline_row {
                preedit_fs.max(footer_fs)
            } else {
                let line_h = if list_vertical {
                    text_fs
                } else {
                    [
                        (text_fs, &v.text),
                        (node_fs(&v.comment), &v.comment),
                        (index_fs, &v.index),
                    ]
                    .into_iter()
                    .map(|(fs, n)| {
                        inp.text_renderer
                            .measure(
                                "国",
                                &Self::measure_style(fs, n.font_weight, n.font_family.as_deref()),
                            )
                            .height
                    })
                    .fold(text_fs, f32::max)
                };
                line_h + item_pad.t + item_pad.b
            };
            let prev_txt = arrow_char(&v.footer_bar.prev_char, "‹");
            let next_txt = arrow_char(&v.footer_bar.next_char, "›");
            let arrow = |txt: &str, tag: i32, enabled: bool, hovered: bool| {
                let mut node = View::leaf(txt, if enabled { arrow_on } else { disabled })
                    .font_size(footer_fs)
                    .fixed_w(inp.arrow_slot_w(txt, arrow_w, footer_fs, &v.footer_bar))
                    .fixed_h(row_h)
                    .text_align(Align::Center)
                    .radius(item_radius)
                    .cross(Align::Center)
                    .tag(tag);
                if enabled && hovered {
                    node = node.bg(hover_bg);
                }
                node
            };
            Some(
                decorate_box(
                    View::container(Layout::Row)
                        .cross(Align::Center)
                        .margin(edges_or(&v.footer_bar.margin, [0.0, 0.0, 0.0, 8.0])),
                    &v.footer_bar,
                )
                .child(arrow(
                    prev_txt,
                    TAG_PAGE_PREV,
                    prev_on,
                    inp.hover == TAG_PAGE_PREV,
                ))
                .child(
                    View::leaf(
                        if inp.page_number_visible() {
                            format!("{}/{}", inp.page, inp.total_pages)
                        } else {
                            String::new()
                        },
                        col(v.footer_bar.text_color, marker_c),
                    )
                    .font_size(footer_fs)
                    .font_weight(v.footer_bar.font_weight)
                    .font_family(v.footer_bar.font_family.clone()),
                )
                .child(arrow(
                    next_txt,
                    TAG_PAGE_NEXT,
                    next_on,
                    inp.hover == TAG_PAGE_NEXT,
                )),
            )
        } else {
            None
        };

        let inline_preedit_bottom =
            swap_bands && list_vertical && inp.preedit_embedded && has_preedit_content;
        let mut inline_tail: Vec<View> = Vec::new();
        if inp.preedit_embedded && has_preedit_content {
            let pe_left = preedit_pad.l;
            let sep = if list_vertical {
                let gap = 6.0 * s;
                Edges {
                    l: pe_left,
                    t: if inline_preedit_bottom { gap } else { 0.0 },
                    b: if inline_preedit_bottom { 0.0 } else { gap },
                    ..Edges::default()
                }
            } else {
                Edges {
                    l: pe_left,
                    r: 16.0 * s,
                    ..Edges::default()
                }
            };
            let node = match structured_preedit {
                Some(pv) => inp.structured_preedit_view(pv, preedit_fs, inline_preedit_budget_px),
                None => inp.preedit_view(preedit_fs, inline_preedit_budget_px),
            };
            let node = if pager_in_inline_row && let Some(p) = pager.take() {
                View::container(Layout::Row)
                    .cross(Align::Center)
                    .fill_cross()
                    .child(node)
                    .child(View::spacer())
                    .child(p)
            } else {
                node
            };
            let node = node.margin(sep);
            if inline_preedit_bottom {
                inline_tail.push(node);
            } else {
                list = list.child(node);
            }
        }
        let preedit_bar_shown = has_preedit_content && !inp.preedit_embedded;
        if !inp.mode_label.is_empty() && !preedit_bar_shown {
            let ml_fs = node_fs(&v.mode_label);
            let trailing = if inp.candidates.is_empty() {
                0.0
            } else {
                12.0 * s
            };
            let sep = if list_vertical {
                let gap = 6.0 * s;
                Edges {
                    t: if inline_preedit_bottom { gap } else { 0.0 },
                    b: if inline_preedit_bottom { 0.0 } else { gap },
                    ..Edges::default()
                }
            } else {
                Edges {
                    r: trailing,
                    ..Edges::default()
                }
            };
            let chip = decorate_mode_chip(
                View::leaf(
                    inp.mode_label.to_string(),
                    col(v.mode_label.text_color, [120, 120, 128, 255]),
                )
                .font_size(ml_fs)
                .font_weight(v.mode_label.font_weight)
                .font_family(v.mode_label.font_family.clone())
                .margin(sep),
            );
            if inline_preedit_bottom {
                inline_tail.push(chip);
            } else {
                list = list.child(chip);
            }
        }
        if inp.candidates.is_empty() {
            list = list.child(
                View::container(Layout::Row)
                    .cross(Align::Center)
                    .pad(item_pad)
                    .fixed_w(0.0)
                    .child(
                        View::leaf(" ".to_string(), [0, 0, 0, 0]).font_size(text_fs.max(index_fs)),
                    ),
            );
        }
        let pad_rows = if list_vertical && inp.opts.min_rows > 0 {
            (inp.opts.min_rows as usize).saturating_sub(inp.candidates.len())
        } else {
            0
        };
        let placeholder_row = || {
            let mut ph = View::container(Layout::Row)
                .cross(Align::Center)
                .pad(item_pad)
                .margin(edges_or(&v.item.margin, [0.0; 4]))
                .fill_cross();
            let mut idx = View::leaf(" ".to_string(), [0, 0, 0, 0])
                .font_size(index_fs)
                .font_weight(eff_weight(&v.index, &v.item, false, false))
                .font_family(v.index.font_family.clone())
                .pad(edges_or(&v.index.padding, [0.0; 4]))
                .margin(edges_or(&v.index.margin, [0.0; 4]));
            if index_circle {
                let d = (index_fs * 1.5).round();
                idx = idx.fixed_w(d).fixed_h(d);
            }
            ph = ph.child(idx);
            ph.child(
                View::leaf(" ".to_string(), [0, 0, 0, 0])
                    .font_size(text_fs)
                    .font_weight(eff_weight(&v.text, &v.item, false, false))
                    .font_family(text_family.clone())
                    .pad(edges_or(&v.text.padding, [0.0; 4]))
                    .margin(edges_or(&v.text.margin, [0.0, 0.0, 0.0, 4.0])),
            )
        };
        if reversed {
            for _ in 0..pad_rows {
                list = list.child(placeholder_row());
            }
        }

        for (k, (i, cand)) in order.into_iter().enumerate() {
            let is_sel = i == inp.selected;
            let is_hover = inp.hover >= 0 && inp.hover as usize == i;
            let txt_color = eff_text(&v.text, text_color, is_sel, is_hover);
            let cmt_color = eff_text(&v.comment, comment_color, is_sel, is_hover);

            let mut item = View::container(Layout::Row)
                .cross(Align::Center)
                .pad(item_pad)
                .margin(edges_or(&v.item.margin, [0.0; 4]))
                .radius(item_radius)
                .tag(i as i32);
            if list_vertical {
                item = item.fill_cross();
            }
            if !cand.no_index {
                let marker = if cand.label.is_empty() {
                    (i + 1).to_string()
                } else {
                    cand.label.clone()
                };
                let idx_pad = edges_or(&v.index.padding, [0.0; 4]);
                let idx_margin = edges_or(&v.index.margin, [0.0; 4]);
                let idx_color = eff_text(&v.index, index_color, is_sel, is_hover);
                let mut idx_leaf = View::leaf(marker, idx_color)
                    .font_size(index_fs)
                    .font_weight(eff_weight(&v.index, &v.item, is_sel, is_hover))
                    .font_family(v.index.font_family.clone())
                    .pad(idx_pad)
                    .margin(idx_margin);
                if index_circle {
                    let d = (index_fs * 1.5).round();
                    idx_leaf = idx_leaf
                        .circle_bg(index_circle_bg)
                        .fixed_w(d)
                        .fixed_h(d)
                        .text_align(Align::Center);
                }
                if let Some((bc, bw, br)) = eff_border(&v.index, is_sel, is_hover) {
                    idx_leaf = idx_leaf.border(bc, bw).radius(br);
                }
                item = item.child(idx_leaf);
            }
            let text_margin = if cand.no_index {
                Edges::default()
            } else {
                edges_or(&v.text.margin, [0.0, 0.0, 0.0, 4.0])
            };
            let text_weight = eff_weight(&v.text, &v.item, is_sel, is_hover);
            let display_text = inp.truncate_text_for_width(
                displays[k].as_ref(),
                &Self::measure_style(text_fs, text_weight, text_family.as_deref()),
                cand_text_budgets.get(k).copied().unwrap_or(min_text_w),
            );
            let was_truncated = display_text != displays[k].as_ref();
            if tracing::enabled!(tracing::Level::DEBUG) {
                let cps = |s: &str| {
                    s.chars()
                        .map(|c| format!("{:04X}", c as u32))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                tracing::debug!(
                    "候选[{i}]{} 原文={} 显示={} 预算={:.1} 字族={} 字号={:.1} 字重={}",
                    if is_sel { "(选中)" } else { "" },
                    cps(&cand.text),
                    cps(&display_text),
                    cand_text_budgets.get(k).copied().unwrap_or(min_text_w),
                    text_family.as_deref().unwrap_or("<全局>"),
                    text_fs,
                    text_weight,
                );
            }
            let txt_state = text_state(is_sel, is_hover);
            let backdrop = crate::span_runs::candidate_backdrop(v, txt_state);
            let diff_runs = crate::span_runs::candidate_diff_runs(
                inp.theme,
                &v.text,
                txt_state,
                TEXT_FALLBACK,
                backdrop,
                &cand.text,
                &display_text,
                was_truncated,
                &cand.diff_ranges,
            );
            let mut tleaf = View::leaf(display_text, txt_color)
                .font_size(text_fs)
                .font_weight(text_weight)
                .font_family(text_family.clone())
                .color_runs(diff_runs)
                .pad(text_pad)
                .margin(text_margin);
            if let Some(c) = eff_bg(&v.text, is_sel, is_hover) {
                tleaf = tleaf.bg(c);
            }
            let text_st = if is_sel {
                v.text.selected.as_deref()
            } else if is_hover {
                v.text.hover.as_deref()
            } else {
                None
            };
            if let Some(r) = text_st
                .and_then(|n| n.border_radius)
                .or(v.text.border_radius)
            {
                tleaf = tleaf.radius(r.resolve(s, 0.0));
            }
            if let Some((bc, bw, _)) = eff_border(&v.text, is_sel, is_hover) {
                tleaf = tleaf.border(bc, bw);
            }
            item = item.child(tleaf);

            let mut comment: Cow<'_, str> = Cow::Borrowed(&cand.comment);
            if let Some(max_w) = cand_comment_budgets.get(k).copied().flatten() {
                let style = Self::measure_style(
                    comment_fs,
                    eff_weight(&v.comment, &v.item, is_sel, is_hover),
                    v.comment.font_family.as_deref(),
                );
                if let Some(cut) = inp.truncate_lines_for_width(&comment, &style, max_w) {
                    comment = Cow::Owned(cut);
                }
            }
            if !comment.is_empty() {
                let cmt_weight = eff_weight(&v.comment, &v.item, is_sel, is_hover);
                let cmt_family = v.comment.font_family.clone();
                let mut cleaf = View::leaf(comment.into_owned(), cmt_color)
                    .font_size(comment_fs)
                    .font_weight(cmt_weight)
                    .font_family(cmt_family)
                    .pad(edges_or(&v.comment.padding, [0.0; 4]))
                    .margin(edges_or(&v.comment.margin, [0.0, 0.0, 0.0, 6.0]));
                if let Some(c) = eff_bg(&v.comment, is_sel, is_hover) {
                    cleaf = cleaf.bg(c);
                }
                if let Some((bc, bw, br)) = eff_border(&v.comment, is_sel, is_hover) {
                    cleaf = cleaf.border(bc, bw).radius(br);
                }
                item = item.child(cleaf);
            }
            if let Some(c) = v.item.bg_color {
                item = item.bg(c);
            }
            if is_sel {
                item = item.bg(sel_bg);
                if let Some(bar) = accent_bar {
                    item = item.left_bar(bar);
                }
            } else if is_hover {
                item = item.bg(hover_bg);
            }
            if let Some((bc, bw, _)) = eff_border(&v.item, is_sel, is_hover) {
                item = item.border(bc, bw);
            }
            list = list.child(item);
        }
        if !reversed {
            for _ in 0..pad_rows {
                list = list.child(placeholder_row());
            }
        }
        for node in inline_tail {
            list = list.child(node);
        }

        if pager_will_inline {
            if let (Some(band), Some(p)) = (preedit_band.take(), pager.take()) {
                preedit_band = Some(band.child(p));
            }
        } else if !list_vertical
            && let Some(p) = pager.take()
        {
            list = list.child(p);
        }
        let vertical_bottom_pager = if list_vertical {
            pager.take().map(|p| {
                let row = View::container(Layout::Row)
                    .fill_cross()
                    .cross(Align::Center);
                match inp.theme.behavior.pager_align.as_str() {
                    "left" => row.child(p),
                    "right" => row.child(View::spacer()).child(p),
                    _ => row.child(View::spacer()).child(p).child(View::spacer()),
                }
            })
        } else {
            None
        };

        if swap_bands {
            if let Some(p) = vertical_bottom_pager {
                root = root.child(p);
            }
            root = root.child(list);
            if let Some(sep) = preedit_sep {
                root = root.child(sep);
            }
            if let Some(band) = preedit_band {
                root = root.child(band);
            }
        } else {
            if let Some(band) = preedit_band {
                root = root.child(band);
            }
            if let Some(sep) = preedit_sep {
                root = root.child(sep);
            }
            root = root.child(list);
            if let Some(p) = vertical_bottom_pager {
                root = root.child(p);
            }
        }
        root
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::MockText;

    fn cand(text: &str) -> CandidateItem {
        CandidateItem {
            text: text.to_string(),
            ..Default::default()
        }
    }

    fn collect_views<'a>(v: &'a View, out: &mut Vec<&'a View>) {
        out.push(v);
        for c in &v.children {
            collect_views(c, out);
        }
    }

    fn wcag_contrast(fg: [u8; 4], bg: [u8; 4]) -> f64 {
        wind_theme::contrast_ratio(fg, bg)
    }

    #[test]
    fn arrow_char_falls_back_only_when_unset() {
        assert_eq!(arrow_char("", "‹"), "‹");
        assert_eq!(arrow_char("$", "‹"), "$");
        assert_eq!(arrow_char(")", "›"), ")");
        assert_eq!(arrow_char("◀", "‹"), "◀");
        assert_eq!(arrow_char("上页", "‹"), "上页");
        assert_eq!(arrow_char(" ", "‹"), " ");
    }

    #[test]
    fn whitespace_becomes_visible_glyphs() {
        assert!(matches!(visible_whitespace("你好"), Cow::Borrowed("你好")));
        assert_eq!(visible_whitespace("甲\n乙"), "甲↵乙");
        assert_eq!(visible_whitespace("丙\t丁"), "丙⇥丁");
        assert_eq!(visible_whitespace("戊\r\n己"), "戊↵己");
        assert_eq!(visible_whitespace("庚\r辛"), "庚↵辛");
        assert_eq!(visible_whitespace("a\n\tb"), "a↵⇥b");
        assert_eq!(visible_whitespace("甲 乙"), "甲 乙");
    }

    #[test]
    fn diff_highlighting_colors_only_diff_scalars_and_handles_cjk_ext_b() {
        use wind_ui_types::DiffCharRange;

        let theme = wind_theme::Resolved::default();
        let text = MockText::new("", 16.0).unwrap();
        let opts = CandidateSceneOptions::default();

        let mut c1 = cand("开发账号");
        c1.diff_ranges = vec![DiffCharRange {
            char_start: 1,
            char_end: 2,
        }];
        let mut c2 = cand("开设账号");
        c2.diff_ranges = vec![DiffCharRange {
            char_start: 1,
            char_end: 2,
        }];
        // 4-byte UTF-8 CJK Extension B scalar `𠀀` (U+20000) at char index 1.
        let mut c3 = cand("开𠀀账号");
        c3.diff_ranges = vec![
            DiffCharRange {
                char_start: 1,
                char_end: 2,
            },
            DiffCharRange {
                char_start: 2,
                char_end: 3,
            },
        ];
        let c4 = cand("开发账号");
        let cands = [c1, c2, c3, c4];

        let inp = CandidateSceneInput {
            candidates: &cands,
            preedit: "kafa",
            preedit_caret: 4,
            preedit_view: None,
            mode_label: "",
            selected: 0,
            hover: -1,
            page: 1,
            total_pages: 1,
            vertical: false,
            preedit_embedded: false,
            above: false,
            theme: &theme,
            base_font_logical: 16.0,
            scale: 1.0,
            screen_extent_px: Some((1920, 1080)),
            text_renderer: &text,
            opts: &opts,
        };

        let mut scene = CandidateScene;
        let root = scene.build_tree(&inp);
        let mut nodes = Vec::new();
        collect_views(&root, &mut nodes);

        let leaf1 = nodes
            .iter()
            .find(|v| v.text.as_deref() == Some("开发账号") && !v.color_runs.is_empty())
            .expect("selected candidate with diff_ranges must carry color_runs");
        assert_eq!(leaf1.color_runs.len(), 1);
        assert_eq!(
            &"开发账号"[leaf1.color_runs[0].start as usize..leaf1.color_runs[0].end as usize],
            "发"
        );
        let sel_bg = theme
            .views
            .item
            .selected
            .as_deref()
            .and_then(|s| s.bg_color)
            .unwrap_or(wind_theme::fallback::SELECTED_BG);
        assert!(
            wcag_contrast(leaf1.color_runs[0].rgba, sel_bg) >= 3.0,
            "selected diff color {:?} must maintain >= 3.0 contrast on {:?}",
            leaf1.color_runs[0].rgba,
            sel_bg
        );

        let leaf2 = nodes
            .iter()
            .find(|v| v.text.as_deref() == Some("开设账号"))
            .expect("expected candidate #2 leaf");
        assert_eq!(leaf2.color_runs.len(), 1);
        assert_eq!(
            &"开设账号"[leaf2.color_runs[0].start as usize..leaf2.color_runs[0].end as usize],
            "设"
        );
        let win_bg = theme
            .views
            .window
            .bg_color
            .unwrap_or(wind_theme::fallback::WINDOW_BG);
        assert!(
            wcag_contrast(leaf2.color_runs[0].rgba, win_bg) >= 3.0,
            "normal diff color {:?} must maintain >= 3.0 contrast on {:?}",
            leaf2.color_runs[0].rgba,
            win_bg
        );

        let leaf3 = nodes
            .iter()
            .find(|v| v.text.as_deref() == Some("开𠀀账号"))
            .expect("expected CJK Ext B candidate leaf");
        assert!(!leaf3.color_runs.is_empty());
        let mut covered = String::new();
        for run in &leaf3.color_runs {
            let (s, e) = (run.start as usize, run.end as usize);
            assert!("开𠀀账号".is_char_boundary(s));
            assert!("开𠀀账号".is_char_boundary(e));
            covered.push_str(&"开𠀀账号"[s..e]);
        }
        assert_eq!(covered, "𠀀账");

        let plain4 = nodes
            .iter()
            .find(|v| v.text.as_deref() == Some("开发账号") && v.color_runs.is_empty())
            .expect("candidate without diff_ranges must keep empty color_runs");
        assert!(plain4.color_runs.is_empty());

        let frame = scene.layout(&inp, false);
        let (w, h) = frame.size();
        assert!(w >= 40 && h >= 24);
        let mut bgra = vec![0u8; (w * h * 4) as usize];
        scene.paint(&frame, &mut bgra, &text);
        assert!(bgra.as_chunks::<4>().0.iter().any(|p| p[3] == 255));
    }

    #[test]
    fn structured_preedit_view_renders_suspect_focus_capsule_warning_and_elision() {
        use wind_ui_types::{PreeditSegFocus, PreeditSegView, PreeditView};

        let theme = wind_theme::Resolved::default();
        let text = MockText::new("", 16.0).unwrap();
        let opts = CandidateSceneOptions::default();
        let cands = [cand("开设账号")];

        let pv = PreeditView {
            segments: vec![
                PreeditSegView {
                    display: "开".into(),
                    suspect_level: 1,
                    focus_kind: PreeditSegFocus::None,
                },
                PreeditSegView {
                    display: "发".into(),
                    suspect_level: 2,
                    focus_kind: PreeditSegFocus::SoftSuspect,
                },
                PreeditSegView {
                    display: "账".into(),
                    suspect_level: 0,
                    focus_kind: PreeditSegFocus::LockedSolid,
                },
                PreeditSegView {
                    display: "号".into(),
                    suspect_level: 0,
                    focus_kind: PreeditSegFocus::AmendPreview,
                },
                PreeditSegView {
                    display: "吗".into(),
                    suspect_level: 0,
                    focus_kind: PreeditSegFocus::Pinned,
                },
            ],
            capsule: Some("+补码 s_".into()),
            status_hint: Some("选字钉死 · Space 上屏".into()),
            warning: Some("该码未命中".into()),
            force_show_in_window: true,
        };

        let inp = CandidateSceneInput {
            candidates: &cands,
            preedit: "ka fa zh ho ma",
            preedit_caret: 14,
            preedit_view: Some(&pv),
            mode_label: "",
            selected: 0,
            hover: -1,
            page: 1,
            total_pages: 1,
            vertical: false,
            preedit_embedded: false,
            above: false,
            theme: &theme,
            base_font_logical: 16.0,
            scale: 1.0,
            screen_extent_px: Some((1920, 1080)),
            text_renderer: &text,
            opts: &opts,
        };

        let mut scene = CandidateScene;
        let root = scene.build_tree(&inp);
        let mut nodes = Vec::new();
        collect_views(&root, &mut nodes);

        assert!(
            nodes
                .iter()
                .any(|v| v.text.as_deref() == Some("开") && v.dotted_underline.is_some()),
            "suspect segment must carry dotted_underline"
        );
        assert!(
            nodes
                .iter()
                .any(|v| v.text.as_deref() == Some("发") && v.dashed_border && v.border.is_some()),
            "SoftSuspect segment must render dashed border"
        );
        assert!(
            nodes.iter().any(|v| {
                v.text.as_deref() == Some("账") && !v.dashed_border && v.border.is_some()
            }),
            "LockedSolid segment must render solid border"
        );
        assert!(
            nodes
                .iter()
                .any(|v| v.text.as_deref() == Some("号") && v.bg.is_some()),
            "AmendPreview segment must render accent background"
        );
        assert!(
            nodes
                .iter()
                .any(|v| v.text.as_deref() == Some("吗") && (v.bg.is_some() || v.border.is_some())),
            "Pinned segment must render pin badge decoration"
        );
        assert!(nodes.iter().any(|v| v.text.as_deref() == Some("+补码 s_")));
        assert!(nodes.iter().any(|v| v.text.as_deref() == Some("该码未命中")));
        assert!(
            nodes
                .iter()
                .any(|v| v.text.as_deref() == Some("选字钉死 · Space 上屏"))
        );

        let frame = scene.layout(&inp, false);
        let (w, h) = frame.size();
        assert!(w >= 40 && h >= 24);
        let mut bgra = vec![0u8; (w * h * 4) as usize];
        scene.paint(&frame, &mut bgra, &text);
        assert!(bgra.as_chunks::<4>().0.iter().any(|p| p[3] == 255));

        let long_pv = PreeditView {
            segments: (0..24)
                .map(|i| PreeditSegView {
                    display: format!("字{i}"),
                    suspect_level: 0,
                    focus_kind: if i == 18 {
                        PreeditSegFocus::LockedSolid
                    } else {
                        PreeditSegFocus::None
                    },
                })
                .collect(),
            capsule: Some("锁格".into()),
            status_hint: None,
            warning: None,
            force_show_in_window: true,
        };
        let narrow_inp = CandidateSceneInput {
            preedit_view: Some(&long_pv),
            screen_extent_px: Some((260, 1080)),
            ..inp
        };
        let narrow_root = scene.build_tree(&narrow_inp);
        let mut narrow_nodes = Vec::new();
        collect_views(&narrow_root, &mut narrow_nodes);
        assert!(
            narrow_nodes
                .iter()
                .any(|v| v.text.as_deref() == Some("字18")),
            "elision must always preserve the focused segment"
        );
        assert!(
            narrow_nodes.iter().any(|v| v.text.as_deref() == Some("…")),
            "long preedit under narrow budget must elide outer segments with `…`"
        );
        assert!(
            narrow_nodes
                .iter()
                .any(|v| v.text.as_deref() == Some("锁格")),
            "capsule must stay visible even when outer segments elide"
        );
    }
}
