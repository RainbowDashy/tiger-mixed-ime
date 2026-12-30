//! 候选栏第 0 层 Diff 高亮颜色区间与 WCAG 对比度保底。

use crate::text::ColorRun;
use wind_theme::{Resolved, Rgba, RvNode, RvViews, TextState};
use wind_ui_types::DiffCharRange;

/// 候选正文在 `state` 下背后的实际底色（逐层按 alpha 合成到窗口底，不透明）。
pub fn candidate_backdrop(v: &RvViews, state: TextState) -> Option<Rgba> {
    fn patch(n: &RvNode, state: TextState) -> Option<&RvNode> {
        match state {
            TextState::Selected => n.selected.as_deref(),
            TextState::Hover => n.hover.as_deref(),
            TextState::Normal => None,
        }
    }
    let window = v.window.bg_color.unwrap_or(wind_theme::fallback::WINDOW_BG);
    if window[3] != 255 {
        return None;
    }
    let item = match state {
        TextState::Selected => Some(state_bg_or(
            &v.item.selected,
            wind_theme::fallback::SELECTED_BG,
        )),
        TextState::Hover => Some(state_bg_or(&v.item.hover, wind_theme::fallback::HOVER_BG)),
        TextState::Normal => v.item.bg_color,
    };
    let text = patch(&v.text, state)
        .and_then(|n| n.bg_color)
        .or(v.text.bg_color);
    Some(
        [v.candidate_list.bg_color, item, text]
            .into_iter()
            .flatten()
            .fold(window, |under, top| wind_theme::composite_over(top, under)),
    )
}

fn state_bg_or(p: &Option<Box<RvNode>>, d: Rgba) -> Rgba {
    p.as_ref().and_then(|n| n.bg_color).unwrap_or(d)
}

/// WCAG 2.1 sRGB 相对亮度（0.0 = 黑，1.0 = 白）。
pub fn rel_luma(c: Rgba) -> f32 {
    fn chan(v: u8) -> f32 {
        let s = f32::from(v) / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    }
    0.2126 * chan(c[0]) + 0.7152 * chan(c[1]) + 0.0722 * chan(c[2])
}

fn contrast_ratio(a: Rgba, b: Rgba) -> f32 {
    let la = rel_luma(a);
    let lb = rel_luma(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

fn rgb_max_diff(a: Rgba, b: Rgba) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
}

/// 候选栏第 0 层 Diff 高亮色：优先取主题强调色，按真实背景底色自动保底 WCAG ≥ 3.0 对比度
/// 与正文区分度（覆盖浅色 / 深色主题、半透明/透明主题强调色以及 `Selected` 强调底色）。
/// 返回值恒为不透明（`alpha == 255`）。
pub fn diff_highlight_color(
    theme: &Resolved,
    text_node: &RvNode,
    state: TextState,
    text_fallback: Rgba,
    state_bg: Option<Rgba>,
) -> Rgba {
    let body = wind_theme::body_color(text_node, state, text_fallback);
    let accent = theme
        .views
        .accent_bar
        .bg_color
        .filter(|c| c[3] > 0)
        .unwrap_or_else(|| theme.color("accent", [0, 114, 214, 255]));

    if let Some(bg) = state_bg {
        let eff_body = wind_theme::composite_over(body, bg);
        let distinct = |c: Rgba| rgb_max_diff(c, eff_body) >= 36;
        if accent[3] > 0 {
            let eff_accent = wind_theme::composite_over(accent, bg);
            if distinct(eff_accent) && contrast_ratio(eff_accent, bg) >= 3.0 {
                return eff_accent;
            }
        }
        const LIGHT_ACCENTS: [Rgba; 4] = [
            [255, 208, 96, 255],
            [120, 226, 255, 255],
            [255, 168, 152, 255],
            [255, 248, 220, 255],
        ];
        const DARK_ACCENTS: [Rgba; 4] = [
            [196, 68, 12, 255],
            [0, 98, 204, 255],
            [168, 32, 118, 255],
            [0, 36, 96, 255],
        ];
        const EXTREME_FALLBACKS: [Rgba; 4] = [
            [110, 24, 0, 255],
            [0, 28, 72, 255],
            [255, 255, 255, 255],
            [0, 0, 0, 255],
        ];
        let (primary, secondary) = if rel_luma(bg) < 0.18 {
            (&LIGHT_ACCENTS[..], &DARK_ACCENTS[..])
        } else {
            (&DARK_ACCENTS[..], &LIGHT_ACCENTS[..])
        };
        for pool in [primary, secondary, &EXTREME_FALLBACKS[..]] {
            if let Some(&pick) = pool
                .iter()
                .find(|&&c| distinct(c) && contrast_ratio(c, bg) >= 3.0)
            {
                return pick;
            }
        }
        return primary
            .iter()
            .chain(secondary.iter())
            .chain(EXTREME_FALLBACKS.iter())
            .copied()
            .max_by(|&a, &b| contrast_ratio(a, bg).total_cmp(&contrast_ratio(b, bg)))
            .unwrap_or([0, 0, 0, 255]);
    }

    if accent[3] == 255 && rgb_max_diff(accent, body) >= 36 {
        accent
    } else {
        const UNKNOWN_BG_FALLBACKS: [Rgba; 2] = [[212, 92, 18, 255], [0, 114, 214, 255]];
        UNKNOWN_BG_FALLBACKS
            .into_iter()
            .find(|&c| rgb_max_diff(c, body) >= 36)
            .unwrap_or(UNKNOWN_BG_FALLBACKS[0])
    }
}

/// 将 `CandidateItem::diff_ranges`（Unicode 标量区间）安全映射到显示串 `display` 的 UTF-8
/// 字节区间，生成 [`ColorRun`] 列表：
/// - `diff_ranges` 为空时直接返回空（零分配、零回归）；
/// - 同步感知 `visible_whitespace` 对 `\r\n` → `↵` 的折叠；
/// - `truncated == true` 时排除末尾截断省略号 `…`，绝不切分多字节 UTF-8 或 CJK Ext B–G。
#[allow(clippy::too_many_arguments)]
pub fn candidate_diff_runs(
    theme: &Resolved,
    text_node: &RvNode,
    state: TextState,
    text_fallback: Rgba,
    state_bg: Option<Rgba>,
    orig_text: &str,
    display: &str,
    truncated: bool,
    diff_ranges: &[DiffCharRange],
) -> Vec<ColorRun> {
    if diff_ranges.is_empty() || display.is_empty() {
        return Vec::new();
    }
    let body = wind_theme::body_color(text_node, state, text_fallback);
    let rgba = diff_highlight_color(theme, text_node, state, text_fallback, state_bg);
    if rgba == body {
        return Vec::new();
    }

    let limit_bytes = if truncated && display.ends_with('…') {
        display.len() - '…'.len_utf8()
    } else {
        display.len()
    };

    let mut orig_chars = orig_text.chars().enumerate().peekable();
    let mut runs: Vec<ColorRun> = Vec::new();
    for (byte_start, dch) in display[..limit_bytes].char_indices() {
        let Some((orig_idx, och)) = orig_chars.next() else {
            break;
        };
        let mut orig_end = orig_idx + 1;
        if och == '\r'
            && dch == '\u{21B5}'
            && orig_chars.peek().is_some_and(|(_, next)| *next == '\n')
        {
            orig_chars.next();
            orig_end = orig_idx + 2;
        }
        let hit = diff_ranges.iter().any(|r| {
            r.char_start < r.char_end
                && (orig_idx as u32) < r.char_end
                && (orig_end as u32) > r.char_start
        });
        if hit {
            let start = byte_start as u32;
            let end = (byte_start + dch.len_utf8()) as u32;
            if let Some(last) = runs.last_mut()
                && last.end == start
                && last.rgba == rgba
            {
                last.end = end;
            } else {
                runs.push(ColorRun { start, end, rgba });
            }
        }
    }
    runs
}

#[cfg(test)]
mod diff_runs_tests {
    use super::*;

    #[test]
    fn empty_diff_ranges_returns_empty() {
        let theme = Resolved::default();
        let runs = candidate_diff_runs(
            &theme,
            &theme.views.text,
            TextState::Normal,
            [30, 30, 30, 255],
            Some([255, 255, 255, 255]),
            "你好世界",
            "你好世界",
            false,
            &[],
        );
        assert!(runs.is_empty());
    }

    #[test]
    fn cjk_ext_b_four_byte_utf8_and_truncation_are_char_safe() {
        let theme = Resolved::default();
        let orig = "𠀀好世界";
        let display = "𠀀好…";
        let runs = candidate_diff_runs(
            &theme,
            &theme.views.text,
            TextState::Normal,
            [30, 30, 30, 255],
            Some([255, 255, 255, 255]),
            orig,
            display,
            true,
            &[DiffCharRange {
                char_start: 0,
                char_end: 3,
            }],
        );
        assert_eq!(runs.len(), 1);
        assert_eq!((runs[0].start, runs[0].end), (0, 7));
        assert_eq!(
            &display[runs[0].start as usize..runs[0].end as usize],
            "𠀀好"
        );
    }

    #[test]
    fn handles_crlf_collapse() {
        let theme = Resolved::default();
        let orig = "苹\r\n果";
        let display = "苹↵果";
        let runs = candidate_diff_runs(
            &theme,
            &theme.views.text,
            TextState::Normal,
            [30, 30, 30, 255],
            Some([255, 255, 255, 255]),
            orig,
            display,
            false,
            &[DiffCharRange {
                char_start: 3,
                char_end: 4,
            }],
        );
        assert_eq!(runs.len(), 1);
        assert_eq!(&display[runs[0].start as usize..runs[0].end as usize], "果");
    }

    #[test]
    fn diff_color_preserves_wcag_contrast_on_dark_and_selected_backdrops() {
        let theme = Resolved::default();
        let dark_bg = [24, 26, 32, 255];
        let dark_c = diff_highlight_color(
            &theme,
            &theme.views.text,
            TextState::Normal,
            [235, 235, 240, 255],
            Some(dark_bg),
        );
        assert!(
            contrast_ratio(dark_c, dark_bg) >= 3.0,
            "dark contrast: {dark_c:?}"
        );

        let accent_bg = [0, 114, 214, 255];
        let sel_c = diff_highlight_color(
            &theme,
            &theme.views.text,
            TextState::Selected,
            [255, 255, 255, 255],
            Some(accent_bg),
        );
        assert!(
            contrast_ratio(sel_c, accent_bg) >= 3.0,
            "selected contrast: {sel_c:?}"
        );

        let mid_gray = [0x90, 0x90, 0x90, 255];
        for body in [[0, 0, 0, 255], [255, 255, 255, 255], [30, 30, 30, 255]] {
            let c = diff_highlight_color(
                &theme,
                &theme.views.text,
                TextState::Normal,
                body,
                Some(mid_gray),
            );
            assert!(
                contrast_ratio(c, mid_gray) >= 3.0,
                "mid-gray contrast failed for body={body:?}: got {c:?} ({:.2}:1)",
                contrast_ratio(c, mid_gray)
            );
        }
        for r in (0..=255u8).step_by(32) {
            for g in (0..=255u8).step_by(32) {
                for b in (0..=255u8).step_by(32) {
                    let bg = [r, g, b, 255];
                    let c = diff_highlight_color(
                        &theme,
                        &theme.views.text,
                        TextState::Normal,
                        [24, 24, 24, 255],
                        Some(bg),
                    );
                    assert_eq!(c[3], 255, "diff highlight must always be opaque: {c:?}");
                    assert!(
                        contrast_ratio(c, bg) >= 3.0,
                        "contrast < 3.0 on bg={bg:?}: got {c:?} ({:.2}:1)",
                        contrast_ratio(c, bg)
                    );
                }
            }
        }
    }

    #[test]
    fn transparent_and_translucent_theme_accents_cannot_bypass_contrast_floor() {
        let white = [255, 255, 255, 255];

        let mut trans_theme = Resolved::default();
        trans_theme.views.accent_bar.bg_color = Some([0, 114, 214, 0]);
        trans_theme
            .palette
            .insert("accent".to_string(), [0, 114, 214, 0]);
        let c_white = diff_highlight_color(
            &trans_theme,
            &trans_theme.views.text,
            TextState::Normal,
            [30, 30, 30, 255],
            Some(white),
        );
        assert_eq!(c_white[3], 255);
        assert!(contrast_ratio(wind_theme::composite_over(c_white, white), white) >= 3.0);
        let c_unknown = diff_highlight_color(
            &trans_theme,
            &trans_theme.views.text,
            TextState::Normal,
            [30, 30, 30, 255],
            None,
        );
        assert_eq!(c_unknown[3], 255);

        let mut low_alpha_theme = Resolved::default();
        low_alpha_theme.views.accent_bar.bg_color = Some([0, 114, 214, 0x20]);
        let c_low = diff_highlight_color(
            &low_alpha_theme,
            &low_alpha_theme.views.text,
            TextState::Normal,
            [30, 30, 30, 255],
            Some(white),
        );
        assert_eq!(c_low[3], 255);
        assert!(contrast_ratio(wind_theme::composite_over(c_low, white), white) >= 3.0);
        let c_low_unknown = diff_highlight_color(
            &low_alpha_theme,
            &low_alpha_theme.views.text,
            TextState::Normal,
            [30, 30, 30, 255],
            None,
        );
        assert_eq!(c_low_unknown[3], 255);

        let mut hi_alpha_theme = Resolved::default();
        hi_alpha_theme.views.accent_bar.bg_color = Some([0, 51, 136, 0xCC]);
        let c_hi = diff_highlight_color(
            &hi_alpha_theme,
            &hi_alpha_theme.views.text,
            TextState::Normal,
            [30, 30, 30, 255],
            Some(white),
        );
        assert_eq!(c_hi[3], 255);
        assert!(contrast_ratio(c_hi, white) >= 3.0);
    }
}
