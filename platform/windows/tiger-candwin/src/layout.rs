//! Pure-Rust layout calculation converting `SessionSnapshot` into renderable geometry.

use tiger_types::{InputMode, PreeditSegment, SessionSnapshot};

use crate::theme::CandWinTheme;

/// One visual run in the preedit header line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreeditRun {
    pub display: String,
    pub style: String,
    pub frozen: bool,
    pub badge: Option<String>,
}

impl From<&PreeditSegment> for PreeditRun {
    fn from(seg: &PreeditSegment) -> Self {
        Self {
            display: seg.display.clone(),
            style: seg.style.clone(),
            frozen: seg.frozen,
            badge: seg.badge.clone(),
        }
    }
}

/// One positioned candidate row (`#1..#8`).
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateRow {
    /// 1-based candidate index (`1..=8`).
    pub index: usize,
    pub text: String,
    pub comment: Option<String>,
    pub is_selected: bool,
    pub y_top: f32,
    pub height: f32,
}

/// Computed layout for a `SessionSnapshot`.
#[derive(Debug, Clone)]
pub struct CandWinLayout {
    pub width: f32,
    pub height: f32,
    pub divider_y: f32,
    pub mode_label: String,
    pub raw_display: String,
    pub preedit_runs: Vec<PreeditRun>,
    pub candidates: Vec<CandidateRow>,
}

impl CandWinLayout {
    /// Whether the candidate popup should be visible for this snapshot.
    pub fn should_show(snapshot: &SessionSnapshot) -> bool {
        snapshot.mode != InputMode::Idle
            && (!snapshot.preedit_segments.is_empty()
                || !snapshot.raw_display.is_empty()
                || !snapshot.candidates.is_empty())
    }

    /// Build a complete popup layout from `snapshot` and `theme`.
    pub fn from_snapshot(snapshot: &SessionSnapshot, theme: &CandWinTheme) -> Self {
        let mode_label = match snapshot.mode {
            InputMode::Idle => "",
            InputMode::DualTrack => "虎码混输",
            InputMode::CapSpan => "EN 大写",
            InputMode::VerbatimSpan => "EN 锁定",
            InputMode::ReverseLookup => "拼音反查",
            InputMode::QuickSymbol => "快捷符号",
        }
        .to_string();

        let preedit_runs: Vec<PreeditRun> = if snapshot.preedit_segments.is_empty() {
            if snapshot.raw_display.is_empty() {
                Vec::new()
            } else {
                vec![PreeditRun {
                    display: snapshot.raw_display.clone(),
                    style: "tail_raw".to_string(),
                    frozen: false,
                    badge: None,
                }]
            }
        } else {
            snapshot.preedit_segments.iter().map(PreeditRun::from).collect()
        };

        let mut max_content_width = estimate_preedit_width(&preedit_runs, &mode_label, theme);

        let divider_y = theme.padding_y + theme.preedit_height + 4.0;
        let list_top = divider_y + 6.0;

        let mut candidates = Vec::new();
        for (idx, cand) in snapshot
            .candidates
            .iter()
            .take(theme.max_candidates)
            .enumerate()
        {
            let row_w = estimate_candidate_row_width(&cand.text, cand.comment.as_deref(), theme);
            if row_w > max_content_width {
                max_content_width = row_w;
            }
            candidates.push(CandidateRow {
                index: idx + 1,
                text: cand.text.clone(),
                comment: cand.comment.clone(),
                is_selected: idx == 0,
                y_top: list_top + (idx as f32) * theme.row_height,
                height: theme.row_height,
            });
        }

        let width = (max_content_width + theme.padding_x * 2.0)
            .clamp(theme.min_width, theme.max_width);

        let height = if candidates.is_empty() {
            theme.padding_y * 2.0 + theme.preedit_height
        } else {
            list_top + (candidates.len() as f32) * theme.row_height + theme.padding_y
        };

        Self {
            width,
            height,
            divider_y,
            mode_label,
            raw_display: snapshot.raw_display.clone(),
            preedit_runs,
            candidates,
        }
    }
}

/// Rough DIP width estimate for a string containing mixed CJK and ASCII characters.
pub fn estimate_text_width(text: &str, font_size: f32) -> f32 {
    text.chars()
        .map(|ch| {
            if ch.is_ascii() {
                font_size * 0.58
            } else {
                font_size * 1.02
            }
        })
        .sum()
}

fn estimate_preedit_width(runs: &[PreeditRun], mode_label: &str, theme: &CandWinTheme) -> f32 {
    let mut w = 0.0f32;
    for run in runs {
        w += estimate_text_width(&run.display, theme.preedit_font_size) + 4.0;
        if let Some(badge) = &run.badge {
            w += estimate_text_width(badge, theme.badge_font_size) + 12.0;
        }
    }
    if !mode_label.is_empty() {
        w += 18.0 + estimate_text_width(mode_label, theme.badge_font_size) + 12.0;
    }
    w
}

fn estimate_candidate_row_width(
    text: &str,
    comment: Option<&str>,
    theme: &CandWinTheme,
) -> f32 {
    let index_gutter = 26.0;
    let text_w = estimate_text_width(text, theme.candidate_font_size);
    let comment_w = comment
        .map(|c| 14.0 + estimate_text_width(c, theme.comment_font_size))
        .unwrap_or(0.0);
    index_gutter + text_w + comment_w + 16.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample_snapshot;

    #[test]
    fn layout_builds_from_sample_snapshot() {
        let snap = sample_snapshot();
        let theme = CandWinTheme::dark_default();
        assert!(CandWinLayout::should_show(&snap));

        let layout = CandWinLayout::from_snapshot(&snap, &theme);
        assert!(layout.width >= theme.min_width && layout.width <= theme.max_width);
        assert!(layout.height > theme.preedit_height);
        assert_eq!(layout.candidates.len(), 5);
        assert!(layout.candidates[0].is_selected);
        assert!(!layout.candidates[1].is_selected);
        assert!(layout.preedit_runs.iter().any(|r| r.frozen));
        assert!(layout.preedit_runs.iter().any(|r| !r.frozen));
    }

    #[test]
    fn idle_snapshot_hides_popup() {
        let mut snap = sample_snapshot();
        snap.mode = InputMode::Idle;
        snap.preedit_segments.clear();
        snap.raw_display.clear();
        snap.candidates.clear();
        assert!(!CandWinLayout::should_show(&snap));
    }
}
