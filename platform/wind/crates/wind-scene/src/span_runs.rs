//! 候选栏第 0 层 Diff 高亮颜色区间与 WCAG 对比度保底。

use crate::text::ColorRun;
use wind_theme::{Resolved, Rgba, RvNode, RvViews, TextState};
use wind_ui_types::DiffCharRange;

/// 候选正文在 `state` 下背后的实际底色（逐层按 alpha 合成到窗口底，不透明）。
pub fn candidate_backdrop(v: &RvViews, state: TextState) -> Option<Rgba> {
    let window = v.window.bg_color.unwrap_or(wind_theme::fallback::WINDOW_BG);
    if window[3] != 255 {
        return None;
    }
    let state_bg = |p: &Option<Box<RvNode>>, d: Rgba| {
        p.as_ref().and_then(|n| n.bg_color).unwrap_or(d)
    };
    let item = match state {
        TextState::Selected => Some(state_bg(&v.item.selected, wind_theme::fallback::SELECTED_BG)),
        TextState::Hover => Some(state_bg(&v.item.hover, wind_theme::fallback::HOVER_BG)),
        TextState::Normal => v.item.bg_color,
    };
    let text = match state {
        TextState::Selected => v.text.selected.as_deref(),
        TextState::Hover => v.text.hover.as_deref(),
        TextState::Normal => None,
    }
    .and_then(|n| n.bg_color)
    .or(v.text.bg_color);
    Some(
        [v.candidate_list.bg_color, item, text]
            .into_iter()
            .flatten()
            .fold(window, |under, top| wind_theme::composite_over(top, under)),
    )
}

/// WCAG 2.1 sRGB 相对亮度（0.0 = 黑，1.0 = 白）。
pub fn rel_luma(c: Rgba) -> f32 {
    let chan = |v: u8| {
        let s = f32::from(v) / 255.0;
        if s <= 0.03928 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
    };
    0.2126 * chan(c[0]) + 0.7152 * chan(c[1]) + 0.0722 * chan(c[2])
}

fn contrast_ratio(a: Rgba, b: Rgba) -> f32 {
    let (la, lb) = (rel_luma(a), rel_luma(b));
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

fn rgb_max_diff(a: Rgba, b: Rgba) -> u8 {
    a[0].abs_diff(b[0]).max(a[1].abs_diff(b[1])).max(a[2].abs_diff(b[2]))
}

/// 候选栏第 0 层 Diff 高亮色：优先取主题强调色，按真实背景底色自动保底 WCAG ≥ 3.0 对比度
/// 与正文区分度；返回值恒为不透明（`alpha == 255`）。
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
        const LIGHT: [Rgba; 4] = [
            [255, 208, 96, 255], [120, 226, 255, 255], [255, 168, 152, 255], [255, 248, 220, 255],
        ];
        const DARK: [Rgba; 4] = [
            [196, 68, 12, 255], [0, 98, 204, 255], [168, 32, 118, 255], [0, 36, 96, 255],
        ];
        const EXTREME: [Rgba; 4] = [
            [110, 24, 0, 255], [0, 28, 72, 255], [255, 255, 255, 255], [0, 0, 0, 255],
        ];
        let (primary, secondary) = if rel_luma(bg) < 0.18 {
            (&LIGHT[..], &DARK[..])
        } else {
            (&DARK[..], &LIGHT[..])
        };
        for pool in [primary, secondary, &EXTREME[..]] {
            if let Some(&pick) = pool.iter().find(|&&c| distinct(c) && contrast_ratio(c, bg) >= 3.0) {
                return pick;
            }
        }
        return primary
            .iter()
            .chain(secondary)
            .chain(&EXTREME)
            .copied()
            .max_by(|&a, &b| contrast_ratio(a, bg).total_cmp(&contrast_ratio(b, bg)))
            .unwrap_or([0, 0, 0, 255]);
    }

    if accent[3] == 255 && rgb_max_diff(accent, body) >= 36 {
        accent
    } else {
        [[212, 92, 18, 255], [0, 114, 214, 255]]
            .into_iter()
            .find(|&c| rgb_max_diff(c, body) >= 36)
            .unwrap_or([212, 92, 18, 255])
    }
}

/// 将 `CandidateItem::diff_ranges`（Unicode 标量区间）安全映射到显示串 `display` 的 UTF-8 字节区间。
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
        if diff_ranges.iter().any(|r| {
            r.char_start < r.char_end && (orig_idx as u32) < r.char_end && (orig_end as u32) > r.char_start
        }) {
            let (start, end) = (byte_start as u32, (byte_start + dch.len_utf8()) as u32);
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

    fn runs_for(orig: &str, display: &str, truncated: bool, ranges: &[DiffCharRange]) -> Vec<ColorRun> {
        let t = Resolved::default();
        candidate_diff_runs(
            &t, &t.views.text, TextState::Normal, [30, 30, 30, 255],
            Some([255, 255, 255, 255]), orig, display, truncated, ranges,
        )
    }

    #[test]
    fn empty_cjk_ext_b_truncation_and_crlf() {
        assert!(runs_for("你好世界", "你好世界", false, &[]).is_empty());

        let r = runs_for("𠀀好世界", "𠀀好…", true, &[DiffCharRange { char_start: 0, char_end: 3 }]);
        assert_eq!(r.len(), 1);
        assert_eq!((r[0].start, r[0].end), (0, 7));
        assert_eq!(&"𠀀好…"[r[0].start as usize..r[0].end as usize], "𠀀好");

        let r = runs_for("苹\r\n果", "苹↵果", false, &[DiffCharRange { char_start: 3, char_end: 4 }]);
        assert_eq!(r.len(), 1);
        assert_eq!(&"苹↵果"[r[0].start as usize..r[0].end as usize], "果");
    }

    #[test]
    fn wcag_contrast_preserved_across_backdrops_and_accent_alphas() {
        let theme = Resolved::default();
        let check = |t: &Resolved, st: TextState, body: Rgba, bg: Option<Rgba>| {
            let c = diff_highlight_color(t, &t.views.text, st, body, bg);
            assert_eq!(c[3], 255, "diff highlight must be opaque: {c:?}");
            if let Some(bg) = bg {
                assert!(contrast_ratio(wind_theme::composite_over(c, bg), bg) >= 3.0, "bg={bg:?} got={c:?}");
            }
        };
        check(&theme, TextState::Normal, [235, 235, 240, 255], Some([24, 26, 32, 255]));
        check(&theme, TextState::Selected, [255, 255, 255, 255], Some([0, 114, 214, 255]));
        for body in [[0, 0, 0, 255], [255, 255, 255, 255], [30, 30, 30, 255]] {
            check(&theme, TextState::Normal, body, Some([0x90, 0x90, 0x90, 255]));
        }
        for r in (0..=255u8).step_by(32) {
            for g in (0..=255u8).step_by(32) {
                for b in (0..=255u8).step_by(32) {
                    check(&theme, TextState::Normal, [24, 24, 24, 255], Some([r, g, b, 255]));
                }
            }
        }
        for accent in [[0, 114, 214, 0], [0, 114, 214, 0x20], [0, 51, 136, 0xCC]] {
            let mut t = Resolved::default();
            t.views.accent_bar.bg_color = Some(accent);
            if accent[3] == 0 {
                t.palette.insert("accent".into(), accent);
            }
            check(&t, TextState::Normal, [30, 30, 30, 255], Some([255, 255, 255, 255]));
            check(&t, TextState::Normal, [30, 30, 30, 255], None);
        }
    }
}
