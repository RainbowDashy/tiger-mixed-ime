//! 静态内置 5 主题表（`default` / `amber` / `jade` / `violet` / `msime`，各含浅色与深色）。

use std::collections::HashMap;

use crate::schema::Dim;
use crate::{DEFAULT_ACCENT_BAR_HEIGHT_RATIO, Resolved, ResolvedBehavior, Rgba, RvEdges, RvNode, RvViews};

pub const BUILTIN_THEME_IDS: &[&str] = &["default", "amber", "jade", "violet", "msime"];

const TRANSPARENT: Rgba = [0, 0, 0, 0];

const fn rgb(r: u8, g: u8, b: u8) -> Rgba {
    [r, g, b, 255]
}

const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Rgba {
    [r, g, b, a]
}

#[inline]
const fn pick(is_dark: bool, light: Rgba, dark: Rgba) -> Rgba {
    if is_dark { dark } else { light }
}

struct QingfengAccent {
    primary: Rgba,
    accent_text: (Rgba, Rgba),
    accent_soft: (Rgba, Rgba),
    accent_menu: (Rgba, Rgba),
}

const ACCENT_DEFAULT: QingfengAccent = QingfengAccent {
    primary: rgb(0x3b, 0x82, 0xf6),
    accent_text: (rgb(0x25, 0x63, 0xeb), rgb(0x60, 0xa5, 0xfa)),
    accent_soft: (rgba(0x3b, 0x82, 0xf6, 0x1A), rgba(0x3b, 0x82, 0xf6, 0x2E)),
    accent_menu: (rgb(0x1D, 0x4E, 0xD8), rgb(0x60, 0xa5, 0xfa)),
};

const ACCENT_AMBER: QingfengAccent = QingfengAccent {
    primary: rgb(0xf5, 0x9e, 0x0b),
    accent_text: (rgb(0xd9, 0x77, 0x06), rgb(0xfb, 0xbf, 0x24)),
    accent_soft: (rgba(0xf5, 0x9e, 0x0b, 0x1A), rgba(0xf5, 0x9e, 0x0b, 0x2E)),
    accent_menu: (rgb(0xB4, 0x53, 0x09), rgb(0xfb, 0xbf, 0x24)),
};

const ACCENT_JADE: QingfengAccent = QingfengAccent {
    primary: rgb(0x10, 0xb9, 0x81),
    accent_text: (rgb(0x05, 0x96, 0x69), rgb(0x34, 0xd3, 0x99)),
    accent_soft: (rgba(0x10, 0xb9, 0x81, 0x1A), rgba(0x10, 0xb9, 0x81, 0x2E)),
    accent_menu: (rgb(0x04, 0x78, 0x57), rgb(0x34, 0xd3, 0x99)),
};

const ACCENT_VIOLET: QingfengAccent = QingfengAccent {
    primary: rgb(0x8b, 0x5c, 0xf6),
    accent_text: (rgb(0x7c, 0x3a, 0xed), rgb(0xa7, 0x8b, 0xfa)),
    accent_soft: (rgba(0x8b, 0x5c, 0xf6, 0x1A), rgba(0x8b, 0x5c, 0xf6, 0x2E)),
    accent_menu: (rgb(0x6D, 0x28, 0xD9), rgb(0xa7, 0x8b, 0xfa)),
};

/// 按主题 id 与深浅色构造静态内置主题；未知 id 返回 `None`。
pub fn builtin(id: &str, is_dark: bool) -> Option<Resolved> {
    match id {
        "default" => Some(build_qingfeng(&ACCENT_DEFAULT, is_dark)),
        "amber" => Some(build_qingfeng(&ACCENT_AMBER, is_dark)),
        "jade" => Some(build_qingfeng(&ACCENT_JADE, is_dark)),
        "violet" => Some(build_qingfeng(&ACCENT_VIOLET, is_dark)),
        "msime" => Some(build_msime(is_dark)),
        _ => None,
    }
}

/// 按主题 id 构造内置主题；未知 id 自动回落 `"default"`。
pub fn load_builtin(id: &str, is_dark: bool) -> Resolved {
    builtin(id, is_dark).unwrap_or_else(|| build_qingfeng(&ACCENT_DEFAULT, is_dark))
}

fn state_node(bg: Option<Rgba>, text: Option<Rgba>) -> Option<Box<RvNode>> {
    Some(Box::new(RvNode {
        bg_color: bg,
        text_color: text,
        ..Default::default()
    }))
}

fn build_qingfeng(acc: &QingfengAccent, d: bool) -> Resolved {
    let accent = acc.primary;
    let accent_text = pick(d, acc.accent_text.0, acc.accent_text.1);
    let accent_soft = pick(d, acc.accent_soft.0, acc.accent_soft.1);
    let accent_menu = pick(d, acc.accent_menu.0, acc.accent_menu.1);

    let bg = pick(d, rgb(0xFF, 0xFF, 0xFF), rgb(0x12, 0x18, 0x26));
    let surface = pick(d, rgb(0xF2, 0xF4, 0xF8), rgb(0x1E, 0x2A, 0x3E));
    let border = pick(d, rgb(0xE2, 0xE5, 0xEB), rgb(0x2E, 0x36, 0x50));
    let text = pick(d, rgb(0x1A, 0x1D, 0x24), rgb(0xF2, 0xF3, 0xF7));
    let text_dim = pick(d, rgb(0x5A, 0x60, 0x72), rgb(0x9A, 0xA3, 0xB4));
    let text_hint = pick(d, rgb(0x9A, 0xA0, 0xAE), rgb(0x5C, 0x63, 0x76));
    let on_accent = rgb(0xFF, 0xFF, 0xFF);
    let shadow = pick(d, rgba(0, 0, 0, 0x1F), rgba(0, 0, 0, 0x66));
    let separator = pick(d, rgba(0, 0, 0, 0x12), rgba(0xFF, 0xFF, 0xFF, 0x14));
    let hover = pick(d, rgba(0, 0, 0, 0x08), rgba(0xFF, 0xFF, 0xFF, 0x12));
    let success = pick(d, rgb(0x1E, 0x8E, 0x3E), rgb(0x81, 0xC9, 0x95));
    let warning = pick(d, rgb(0xB0, 0x60, 0x00), rgb(0xFD, 0xD6, 0x63));
    let error = pick(d, rgb(0xD9, 0x30, 0x25), rgb(0xF2, 0x8B, 0x82));
    let info = pick(d, rgb(0x1A, 0x73, 0xE8), rgb(0x8A, 0xB4, 0xF8));

    let menu_border = pick(d, rgb(0xE2, 0xE5, 0xEB), border);
    let menu_disabled = pick(d, rgb(0xA8, 0xAE, 0xBC), rgb(0x6B, 0x71, 0x80));
    let menu_separator = pick(d, rgb(0xEB, 0xED, 0xF2), border);
    let toast_bg = pick(d, rgba(0x2A, 0x2F, 0x3E, 0xF0), rgba(0x12, 0x15, 0x1F, 0xF0));
    let toast_text = pick(d, rgb(0xFF, 0xFF, 0xFF), text);
    let cand_text = pick(d, rgb(0x4A, 0x4A, 0x4A), rgb(0xC4, 0xC8, 0xD0));

    let palette = HashMap::from([
        ("primary".into(), accent),
        ("bg".into(), bg),
        ("surface".into(), surface),
        ("border".into(), border),
        ("text".into(), text),
        ("text_dim".into(), text_dim),
        ("text_hint".into(), text_hint),
        ("accent".into(), accent),
        ("on_accent".into(), on_accent),
        ("accent_text".into(), accent_text),
        ("accent_soft".into(), accent_soft),
        ("accent_menu".into(), accent_menu),
        ("shadow".into(), shadow),
        ("separator".into(), separator),
        ("selection".into(), accent_soft),
        ("selection_text".into(), accent_text),
        ("hover".into(), hover),
        ("success".into(), success),
        ("warning".into(), warning),
        ("error".into(), error),
        ("info".into(), info),
        ("menu_bg".into(), bg),
        ("menu_border".into(), menu_border),
        ("menu_text".into(), text),
        ("menu_disabled".into(), menu_disabled),
        ("menu_hover_bg".into(), accent_soft),
        ("menu_hover_text".into(), accent_menu),
        ("menu_separator".into(), menu_separator),
        ("toast_bg".into(), toast_bg),
        ("toast_text".into(), toast_text),
    ]);

    let views = RvViews {
        window: RvNode {
            padding: RvEdges::all(5.0),
            border_radius: Some(Dim::Dp(12.0)),
            border_width: Some(Dim::Px(1.0)),
            border_color: Some(border),
            bg_color: Some(bg),
            ..Default::default()
        },
        preedit_bar: RvNode {
            padding: RvEdges::xy(6.0, 8.0),
            bg_color: Some(TRANSPARENT),
            text_color: Some(text_dim),
            ..Default::default()
        },
        item: RvNode {
            padding: RvEdges::xy(7.0, 10.0),
            border_radius: Some(Dim::Dp(8.0)),
            selected: state_node(Some(accent_soft), Some(accent_text)),
            hover: state_node(Some(hover), None),
            ..Default::default()
        },
        index: RvNode {
            margin: RvEdges {
                right: Some(Dim::Dp(1.0)),
                ..Default::default()
            },
            padding: RvEdges::all(0.0),
            bg_color: Some(accent),
            bg_shape: "none".into(),
            font_size: -6.0,
            text_color: Some(text_hint),
            ..Default::default()
        },
        text: RvNode {
            margin: RvEdges {
                left: Some(Dim::Dp(3.0)),
                ..Default::default()
            },
            text_color: Some(cand_text),
            selected: state_node(None, Some(accent_text)),
            ..Default::default()
        },
        comment: RvNode {
            margin: RvEdges {
                left: Some(Dim::Dp(6.0)),
                ..Default::default()
            },
            font_size: -4.0,
            text_color: Some(text_hint),
            ..Default::default()
        },
        accent_bar: RvNode {
            bg_color: Some(accent),
            ..Default::default()
        },
        footer_bar: RvNode {
            margin: RvEdges {
                left: Some(Dim::Dp(8.0)),
                ..Default::default()
            },
            font_size: -4.0,
            ..Default::default()
        },
        mode_label: RvNode {
            text_color: Some(text_hint),
            ..Default::default()
        },
        divider: RvNode {
            bg_color: Some(separator),
            ..Default::default()
        },
        toast: Some(RvNode {
            bg_color: Some(toast_bg),
            text_color: Some(toast_text),
            ..Default::default()
        }),
        menu_root: Some(RvNode {
            padding: RvEdges::all(4.0),
            border_radius: Some(Dim::Dp(8.0)),
            border_width: Some(Dim::Dp(1.0)),
            border_color: Some(menu_border),
            bg_color: Some(bg),
            text_color: Some(text),
            ..Default::default()
        }),
        menu_item: Some(RvNode {
            padding: RvEdges::xy(4.0, 12.0),
            border_radius: Some(Dim::Dp(4.0)),
            text_color: Some(text),
            hover: state_node(Some(accent_soft), Some(accent_menu)),
            disabled: state_node(None, Some(menu_disabled)),
            ..Default::default()
        }),
        menu_separator: Some(RvNode {
            bg_color: Some(menu_separator),
            ..Default::default()
        }),
        accent_bar_enabled: false,
        accent_bar_height_ratio: DEFAULT_ACCENT_BAR_HEIGHT_RATIO,
        shadow_offset_x: Some(Dim::Dp(0.0)),
        shadow_offset_y: Some(Dim::Dp(4.0)),
        shadow_blur: Some(Dim::Dp(8.0)),
        shadow_color: Some(shadow),
        ..Default::default()
    };

    Resolved {
        is_dark: d,
        palette,
        views,
        views_vertical: None,
        behavior: ResolvedBehavior {
            always_show_pager: false,
            show_page_number: false,
            ..Default::default()
        },
    }
}

fn build_msime(d: bool) -> Resolved {
    let accent = rgb(0x00, 0x78, 0xD4);
    let bg = pick(d, rgb(0xF9, 0xF9, 0xF9), rgb(0x2B, 0x2B, 0x2B));
    let surface = pick(d, rgb(0xF0, 0xF0, 0xF0), rgb(0x3A, 0x3A, 0x3A));
    let border = pick(d, rgb(0xD9, 0xD9, 0xD9), rgb(0x46, 0x46, 0x46));
    let text = pick(d, rgb(0x1A, 0x1A, 0x1A), rgb(0xE8, 0xE8, 0xE8));
    let text_dim = pick(d, rgb(0x60, 0x5E, 0x5C), rgb(0xB3, 0xB0, 0xAD));
    let text_hint = pick(d, rgb(0x96, 0x96, 0x96), rgb(0x80, 0x80, 0x80));
    let on_accent = rgb(0xFF, 0xFF, 0xFF);
    let selection = pick(d, rgb(0xED, 0xED, 0xED), rgb(0x3D, 0x3D, 0x3D));
    let hover = pick(d, rgb(0xF3, 0xF3, 0xF3), rgb(0x35, 0x35, 0x35));
    let shadow = pick(d, rgba(0, 0, 0, 0x24), rgba(0, 0, 0, 0x59));
    let success = pick(d, rgb(0x1E, 0x8E, 0x3E), rgb(0x81, 0xC9, 0x95));
    let warning = pick(d, rgb(0xB0, 0x60, 0x00), rgb(0xFD, 0xD6, 0x63));
    let error = pick(d, rgb(0xD9, 0x30, 0x25), rgb(0xF2, 0x8B, 0x82));
    let info = pick(d, rgb(0x1A, 0x73, 0xE8), rgb(0x8A, 0xB4, 0xF8));

    let menu_border = pick(d, rgb(0xC7, 0xC7, 0xC7), border);
    let menu_disabled = pick(d, rgb(0xA1, 0xA1, 0xA1), rgb(0x70, 0x70, 0x70));
    let menu_separator = pick(d, rgb(0xDB, 0xDB, 0xDB), border);
    let toast_bg = pick(d, rgba(0x32, 0x32, 0x32, 0xE6), rgba(0x1E, 0x1E, 0x1E, 0xE6));
    let toast_text = pick(d, rgb(0xFF, 0xFF, 0xFF), text);

    let palette = HashMap::from([
        ("primary".into(), accent),
        ("bg".into(), bg),
        ("surface".into(), surface),
        ("border".into(), border),
        ("text".into(), text),
        ("text_dim".into(), text_dim),
        ("text_hint".into(), text_hint),
        ("accent".into(), accent),
        ("on_accent".into(), on_accent),
        ("accent_text".into(), accent),
        ("shadow".into(), shadow),
        ("selection".into(), selection),
        ("selection_text".into(), text),
        ("hover".into(), hover),
        ("success".into(), success),
        ("warning".into(), warning),
        ("error".into(), error),
        ("info".into(), info),
        ("menu_bg".into(), bg),
        ("menu_border".into(), menu_border),
        ("menu_text".into(), text),
        ("menu_disabled".into(), menu_disabled),
        ("menu_hover_bg".into(), accent),
        ("menu_hover_text".into(), on_accent),
        ("menu_separator".into(), menu_separator),
        ("toast_bg".into(), toast_bg),
        ("toast_text".into(), toast_text),
    ]);

    let views = RvViews {
        window: RvNode {
            padding: RvEdges::xy(4.0, 6.0),
            border_radius: Some(Dim::Dp(8.0)),
            border_width: Some(Dim::Px(1.0)),
            border_color: Some(border),
            bg_color: Some(bg),
            ..Default::default()
        },
        preedit_bar: RvNode {
            padding: RvEdges::all(3.0),
            bg_color: Some(TRANSPARENT),
            text_color: Some(text_dim),
            ..Default::default()
        },
        item: RvNode {
            padding: RvEdges::xy(4.0, 6.0),
            border_radius: Some(Dim::Dp(4.0)),
            selected: state_node(Some(selection), Some(text)),
            hover: state_node(Some(hover), None),
            ..Default::default()
        },
        index: RvNode {
            padding: RvEdges {
                left: Some(Dim::Dp(3.0)),
                right: Some(Dim::Dp(3.0)),
                ..Default::default()
            },
            bg_color: Some(accent),
            bg_shape: "none".into(),
            font_size: 0.0,
            text_color: Some(rgb(0x60, 0x5E, 0x5C)),
            ..Default::default()
        },
        text: RvNode {
            margin: RvEdges {
                left: Some(Dim::Dp(4.0)),
                ..Default::default()
            },
            text_color: Some(text),
            selected: state_node(None, Some(text)),
            ..Default::default()
        },
        comment: RvNode {
            margin: RvEdges {
                left: Some(Dim::Dp(6.0)),
                ..Default::default()
            },
            font_size: -2.0,
            text_color: Some(text_hint),
            ..Default::default()
        },
        accent_bar: RvNode {
            bg_color: Some(accent),
            ..Default::default()
        },
        footer_bar: RvNode {
            margin: RvEdges {
                left: Some(Dim::Dp(8.0)),
                ..Default::default()
            },
            font_size: -2.0,
            ..Default::default()
        },
        mode_label: RvNode {
            text_color: Some(text_hint),
            ..Default::default()
        },
        toast: Some(RvNode {
            bg_color: Some(toast_bg),
            text_color: Some(toast_text),
            ..Default::default()
        }),
        menu_root: Some(RvNode {
            padding: RvEdges::all(4.0),
            border_radius: Some(Dim::Dp(6.0)),
            border_width: Some(Dim::Dp(1.0)),
            border_color: Some(menu_border),
            bg_color: Some(bg),
            text_color: Some(text),
            ..Default::default()
        }),
        menu_item: Some(RvNode {
            padding: RvEdges::xy(4.0, 12.0),
            border_radius: Some(Dim::Dp(4.0)),
            text_color: Some(text),
            hover: state_node(Some(accent), Some(on_accent)),
            disabled: state_node(None, Some(menu_disabled)),
            ..Default::default()
        }),
        menu_separator: Some(RvNode {
            bg_color: Some(menu_separator),
            ..Default::default()
        }),
        accent_bar_enabled: true,
        accent_bar_width: Some(Dim::Dp(3.0)),
        accent_bar_height_ratio: 0.5,
        shadow_offset_x: Some(Dim::Dp(0.0)),
        shadow_offset_y: Some(Dim::Dp(1.0)),
        shadow_blur: Some(Dim::Dp(6.0)),
        shadow_color: Some(shadow),
        ..Default::default()
    };

    Resolved {
        is_dark: d,
        palette,
        views,
        views_vertical: None,
        behavior: ResolvedBehavior {
            always_show_pager: false,
            show_page_number: false,
            ..Default::default()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TextState, body_color};

    #[test]
    fn all_five_builtin_themes_resolve_in_light_and_dark() {
        for &id in BUILTIN_THEME_IDS {
            for is_dark in [false, true] {
                let t = builtin(id, is_dark).expect("builtin theme must exist");
                assert_eq!(t.is_dark, is_dark);
                assert!(t.window_bg().is_some(), "{id} dark={is_dark}");
                assert!(t.views.menu_root.is_some());
                assert!(t.views.menu_item.is_some());
                assert!(t.views.toast.is_some());
            }
        }
        assert!(builtin("nonexistent", false).is_none());
        assert_eq!(
            load_builtin("nonexistent", false).window_bg(),
            load_builtin("default", false).window_bg()
        );
    }

    #[test]
    fn msime_enables_accent_bar_and_qingfeng_uses_soft_selection() {
        let def_light = load_builtin("default", false);
        assert!(!def_light.views.accent_bar_enabled);
        assert_eq!(
            body_color(&def_light.views.text, TextState::Selected, [0; 4]),
            rgb(0x25, 0x63, 0xeb)
        );
        let ms_dark = load_builtin("msime", true);
        assert!(ms_dark.views.accent_bar_enabled);
        assert_eq!(ms_dark.views.accent_bar_height_ratio, 0.5);
        assert_eq!(ms_dark.views.accent_bar.bg_color, Some(rgb(0x00, 0x78, 0xD4)));
    }
}
