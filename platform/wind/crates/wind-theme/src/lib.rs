//! wind-theme: 强类型静态 5 主题表（default / amber / jade / violet / msime，各含浅色与深色）。

#![forbid(unsafe_code)]

use std::collections::HashMap;

pub mod themes;

/// 颜色 `[R, G, B, A]`，与 UI 像素缓冲约定一致。
pub type Rgba = [u8; 4];

/// 强调条条高占行高的默认比例。
pub const DEFAULT_ACCENT_BAR_HEIGHT_RATIO: f32 = 0.6;

/// WCAG 2 相对亮度对比度（1.0 – 21.0），只看 RGB、忽略 alpha。
pub fn contrast_ratio(a: Rgba, b: Rgba) -> f64 {
    fn lum(c: Rgba) -> f64 {
        let f = |v: u8| {
            let v = f64::from(v) / 255.0;
            if v <= 0.03928 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2])
    }
    let (x, y) = (lum(a), lum(b));
    (x.max(y) + 0.05) / (x.min(y) + 0.05)
}

/// `top` 按自身 alpha 叠在不透明的 `under` 上，结果不透明。
pub fn composite_over(top: Rgba, under: Rgba) -> Rgba {
    let a = f64::from(top[3]) / 255.0;
    let mix = |i: usize| (f64::from(top[i]) * a + f64::from(under[i]) * (1.0 - a)).round() as u8;
    [mix(0), mix(1), mix(2), 255]
}

pub mod fallback {
    use crate::Rgba;

    pub const WINDOW_BG: Rgba = [255, 255, 255, 255];
    pub const SELECTED_BG: Rgba = [230, 240, 255, 255];
    pub const HOVER_BG: Rgba = [238, 242, 247, 255];
    pub const COMMENT_TEXT: Rgba = [150, 150, 150, 255];
}

pub mod schema {
    /// 带单位几何尺寸（dp 随 DPI 缩放，px 设备像素）。
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum Dim {
        Dp(f32),
        Px(f32),
    }

    impl Dim {
        #[inline]
        pub fn resolve(self, scale: f32, _host: f32) -> f32 {
            match self {
                Dim::Dp(v) => v * scale,
                Dim::Px(v) => v,
            }
        }
    }
}

pub mod rvnode {
    use crate::Rgba;
    use crate::schema::Dim;

    #[inline]
    fn dim_px(d: Option<Dim>, scale: f32) -> f32 {
        d.map(|x| x.resolve(scale, 0.0)).unwrap_or(0.0)
    }

    /// 四向几何（margin/padding）。`None` = 0。
    #[derive(Clone, Debug, Default)]
    pub struct RvEdges {
        pub top: Option<Dim>,
        pub right: Option<Dim>,
        pub bottom: Option<Dim>,
        pub left: Option<Dim>,
    }

    impl RvEdges {
        pub const fn all(v: f32) -> Self {
            let d = Some(Dim::Dp(v));
            Self {
                top: d,
                right: d,
                bottom: d,
                left: d,
            }
        }

        pub const fn xy(v: f32, h: f32) -> Self {
            Self {
                top: Some(Dim::Dp(v)),
                right: Some(Dim::Dp(h)),
                bottom: Some(Dim::Dp(v)),
                left: Some(Dim::Dp(h)),
            }
        }

        /// 求值为 `[上, 右, 下, 左]` 像素（dp × scale）。
        pub fn resolve(&self, scale: f32) -> [f32; 4] {
            [
                dim_px(self.top, scale),
                dim_px(self.right, scale),
                dim_px(self.bottom, scale),
                dim_px(self.left, scale),
            ]
        }
    }

    /// 单个 View 求值后的外观。
    #[derive(Clone, Debug, Default)]
    pub struct RvNode {
        pub margin: RvEdges,
        pub padding: RvEdges,
        pub border_radius: Option<Dim>,
        pub border_width: Option<Dim>,
        pub border_color: Option<Rgba>,
        pub border_style: Option<String>,
        pub bg_color: Option<Rgba>,
        /// `"circle"` | `"none"`（空 = none），用于序号底形。
        pub bg_shape: String,
        /// 相对主候选字体的有符号偏移（逻辑 px）；0 = 同主字体。
        pub font_size: f32,
        /// 0 = 继承全局。
        pub font_weight: i32,
        /// `None` / 空 = 继承全局字体族。
        pub font_family: Option<String>,
        pub text_color: Option<Rgba>,
        pub prev_char: String,
        pub next_char: String,
        /// 窗口投影（toast / menu_root）。
        pub shadow_offset_x: Option<Dim>,
        pub shadow_offset_y: Option<Dim>,
        pub shadow_blur: Option<Dim>,
        pub shadow_spread: Option<Dim>,
        pub shadow_spread_offset_x: Option<Dim>,
        pub shadow_spread_offset_y: Option<Dim>,
        pub shadow_color: Option<Rgba>,
        /// 状态 patch（selected / hover / disabled）。
        pub selected: Option<Box<RvNode>>,
        pub hover: Option<Box<RvNode>>,
        pub disabled: Option<Box<RvNode>>,
    }

    /// 候选窗、Toast 与弹出菜单的求值后视图集。
    #[derive(Clone, Debug, Default)]
    pub struct RvViews {
        pub window: RvNode,
        pub preedit_bar: RvNode,
        pub candidate_list: RvNode,
        pub item: RvNode,
        pub index: RvNode,
        pub text: RvNode,
        pub comment: RvNode,
        pub accent_bar: RvNode,
        pub footer_bar: RvNode,
        pub mode_label: RvNode,
        pub divider: RvNode,
        pub toast: Option<RvNode>,
        pub menu_root: Option<RvNode>,
        pub menu_item: Option<RvNode>,
        pub menu_separator: Option<RvNode>,
        pub menu_min_width: Option<Dim>,

        pub item_spacing: Option<Dim>,
        pub window_gap: Option<Dim>,
        pub row_gap: Option<Dim>,
        pub divider_enabled: Option<bool>,
        pub divider_height: Option<Dim>,
        pub accent_bar_enabled: bool,
        pub accent_bar_width: Option<Dim>,
        pub accent_bar_offset: Option<Dim>,
        pub accent_bar_height_ratio: f32,
        pub shadow_offset_x: Option<Dim>,
        pub shadow_offset_y: Option<Dim>,
        pub shadow_blur: Option<Dim>,
        pub shadow_spread: Option<Dim>,
        pub shadow_spread_offset_x: Option<Dim>,
        pub shadow_spread_offset_y: Option<Dim>,
        pub shadow_color: Option<Rgba>,
        pub window_offset_x: Option<Dim>,
        pub window_offset_y: Option<Dim>,
    }

    impl RvViews {
        pub fn declared_font_families(&self) -> Vec<(String, String)> {
            let mut copy = self.clone();
            let mut out = Vec::new();
            for (path, n) in copy.font_nodes_mut() {
                collect_font_families(path, n, &mut out);
            }
            out
        }

        pub fn clear_font_families(&mut self) {
            for (_, n) in self.font_nodes_mut() {
                clear_node_font_family(n);
            }
        }

        pub fn resolve_font_families(&mut self, mut resolve: impl FnMut(&str) -> (String, i32)) {
            for (_, n) in self.font_nodes_mut() {
                resolve_node_font_family(n, &mut resolve);
            }
        }

        pub fn apply_user_font_weight(&mut self, user: i32) {
            if user <= 0 {
                return;
            }
            for (_, n) in self.font_nodes_mut() {
                apply_node_user_weight(n, user);
            }
        }

        fn font_nodes_mut(&mut self) -> Vec<(&'static str, &mut RvNode)> {
            let mut nodes: Vec<(&'static str, &mut RvNode)> = vec![
                ("views.window", &mut self.window),
                ("views.preedit_bar", &mut self.preedit_bar),
                ("views.candidate_list", &mut self.candidate_list),
                ("views.item", &mut self.item),
                ("views.index", &mut self.index),
                ("views.text", &mut self.text),
                ("views.comment", &mut self.comment),
                ("views.accent_bar", &mut self.accent_bar),
                ("views.footer_bar", &mut self.footer_bar),
                ("views.mode_label", &mut self.mode_label),
            ];
            for (path, opt) in [
                ("views.toast", &mut self.toast),
                ("views.menu.root", &mut self.menu_root),
                ("views.menu.item", &mut self.menu_item),
                ("views.menu.separator", &mut self.menu_separator),
            ] {
                if let Some(n) = opt.as_mut() {
                    nodes.push((path, n));
                }
            }
            nodes
        }
    }

    fn collect_font_families(path: &str, n: &RvNode, out: &mut Vec<(String, String)>) {
        if let Some(f) = n.font_family.as_deref().map(str::trim).filter(|f| !f.is_empty()) {
            out.push((path.to_string(), f.to_string()));
        }
        for (suffix, sub) in [
            (".selected", &n.selected),
            (".hover", &n.hover),
            (".disabled", &n.disabled),
        ] {
            if let Some(sub) = sub {
                collect_font_families(&format!("{path}{suffix}"), sub, out);
            }
        }
    }

    fn clear_node_font_family(n: &mut RvNode) {
        n.font_family = None;
        for sub in [&mut n.selected, &mut n.hover, &mut n.disabled]
            .into_iter()
            .flatten()
        {
            clear_node_font_family(sub);
        }
    }

    fn resolve_node_font_family(n: &mut RvNode, resolve: &mut dyn FnMut(&str) -> (String, i32)) {
        if let Some(f) = n.font_family.as_deref().map(str::trim).filter(|f| !f.is_empty()) {
            let (family, weight) = resolve(f);
            if weight > 0 && n.font_weight == 0 {
                n.font_weight = weight;
            }
            n.font_family = Some(family);
        }
        for sub in [&mut n.selected, &mut n.hover, &mut n.disabled]
            .into_iter()
            .flatten()
        {
            resolve_node_font_family(sub, resolve);
        }
    }

    fn apply_node_user_weight(n: &mut RvNode, user: i32) {
        if n.font_weight != 0 {
            n.font_weight = user;
        }
        for sub in [&mut n.selected, &mut n.hover, &mut n.disabled]
            .into_iter()
            .flatten()
        {
            apply_node_user_weight(sub, user);
        }
    }
}

pub mod span {
    use crate::Rgba;
    use crate::rvnode::RvNode;

    /// 文字所处的状态。选中优先于悬停。
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum TextState {
        Normal,
        Selected,
        Hover,
    }

    fn state_patch(node: &RvNode, state: TextState) -> Option<&RvNode> {
        match state {
            TextState::Normal => None,
            TextState::Selected => node.selected.as_deref(),
            TextState::Hover => node.hover.as_deref(),
        }
    }

    /// 节点在某状态下的正文色：状态 patch 的文字色，未给则回退基态色，基态也没给则用 `fallback`。
    pub fn body_color(node: &RvNode, state: TextState, fallback: Rgba) -> Rgba {
        let base = node.text_color.unwrap_or(fallback);
        state_patch(node, state)
            .and_then(|n| n.text_color)
            .unwrap_or(base)
    }
}

/// 行为配置。
#[derive(Clone, Debug)]
pub struct ResolvedBehavior {
    pub font_size: i32,
    pub always_show_pager: bool,
    pub show_page_number: bool,
    pub hide_pager: bool,
    pub vertical_max_width: i32,
    pub pager_align: String,
}

impl Default for ResolvedBehavior {
    fn default() -> Self {
        Self {
            font_size: 18,
            always_show_pager: false,
            show_page_number: true,
            hide_pager: false,
            vertical_max_width: 0,
            pager_align: String::from("center"),
        }
    }
}

/// 主题求值后的最终形态（渲染层唯一来源）。
#[derive(Clone, Debug, Default)]
pub struct Resolved {
    pub is_dark: bool,
    pub palette: HashMap<String, Rgba>,
    pub views: RvViews,
    pub views_vertical: Option<RvViews>,
    pub behavior: ResolvedBehavior,
}

impl Resolved {
    pub fn window_bg(&self) -> Option<Rgba> {
        self.views.window.bg_color
    }

    pub fn color(&self, name: &str, default: Rgba) -> Rgba {
        self.palette.get(name).copied().unwrap_or(default)
    }
}

pub use rvnode::{RvEdges, RvNode, RvViews};
pub use span::{TextState, body_color};
pub use themes::{BUILTIN_THEME_IDS, builtin, load_builtin};
