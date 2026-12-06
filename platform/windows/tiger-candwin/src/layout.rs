//! Pure-Rust layout calculation converting `SessionSnapshot` into renderable geometry.

use tiger_types::{InputMode, PreeditSegment, SessionSnapshot};

use crate::theme::CandWinTheme;

/// Screen-coordinate rectangle (in the active window's pixel coordinate space).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScreenRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl ScreenRect {
    pub const fn new(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    pub const fn from_point(x: i32, y: i32) -> Self {
        Self {
            left: x,
            top: y,
            right: x,
            bottom: y,
        }
    }

    pub const fn is_empty(&self) -> bool {
        self.left == 0 && self.top == 0 && self.right == 0 && self.bottom == 0
    }

    pub const fn width(&self) -> i32 {
        self.right.saturating_sub(self.left)
    }

    pub const fn height(&self) -> i32 {
        self.bottom.saturating_sub(self.top)
    }
}

/// Compute an on-screen `(x, y)` popup origin given an anchor rectangle (typically the
/// caret/composition bounding box), popup pixel dimensions `(popup_w, popup_h)`, the target
/// monitor work area `work_area`, and desired vertical `gap`.
///
/// Placement policy:
/// - Horizontally aligns to `anchor.left`, clamped strictly inside `[work_area.left, work_area.right - popup_w]`.
/// - Vertically prefers below `anchor.bottom + gap`; if that overflows `work_area.bottom`, flips
///   above `anchor.top - gap - popup_h`; if neither fits cleanly, clamps inside `work_area` on the
///   side with more available vertical room.
pub fn compute_popup_position(
    anchor: ScreenRect,
    popup_w: i32,
    popup_h: i32,
    work_area: ScreenRect,
    gap: i32,
) -> (i32, i32) {
    let w = popup_w.max(1);
    let h = popup_h.max(1);
    let gap = gap.max(0);

    let a_left = anchor.left.min(anchor.right);
    let a_top = anchor.top.min(anchor.bottom);
    let a_bottom = anchor.top.max(anchor.bottom);

    let max_x = work_area.right.saturating_sub(w).max(work_area.left);
    let x = a_left.clamp(work_area.left, max_x);

    let max_y = work_area.bottom.saturating_sub(h).max(work_area.top);
    let below_y = a_bottom.saturating_add(gap);
    let above_y = a_top.saturating_sub(gap).saturating_sub(h);

    let y = if below_y.saturating_add(h) <= work_area.bottom {
        below_y.clamp(work_area.top, max_y)
    } else if above_y >= work_area.top {
        above_y.clamp(work_area.top, max_y)
    } else {
        let space_above = a_top.saturating_sub(work_area.top);
        let space_below = work_area.bottom.saturating_sub(a_bottom);
        if space_above > space_below {
            work_area.top
        } else {
            max_y
        }
    };

    (x, y)
}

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

    #[test]
    fn popup_places_below_caret_when_room_available() {
        let work = ScreenRect::new(0, 0, 1920, 1032);
        let anchor = ScreenRect::new(400, 200, 460, 224);
        assert_eq!(compute_popup_position(anchor, 320, 280, work, 4), (400, 228));
    }

    #[test]
    fn popup_flips_above_caret_near_bottom_edge() {
        let work = ScreenRect::new(0, 0, 1920, 1032);
        let anchor = ScreenRect::new(500, 980, 560, 1008);
        // Below would be 1012 + 280 = 1292 > 1032, so flip above: 980 - 4 - 280 = 696.
        assert_eq!(compute_popup_position(anchor, 320, 280, work, 4), (500, 696));
    }

    #[test]
    fn popup_clamps_right_and_left_edges() {
        let work = ScreenRect::new(0, 0, 1920, 1032);
        let near_right = ScreenRect::new(1780, 300, 1820, 324);
        assert_eq!(
            compute_popup_position(near_right, 320, 280, work, 4),
            (1600, 328)
        );

        let off_left = ScreenRect::new(-40, 300, 10, 324);
        assert_eq!(
            compute_popup_position(off_left, 320, 280, work, 4),
            (0, 328)
        );
    }

    #[test]
    fn popup_handles_taskbar_anchor_and_negative_secondary_monitor() {
        // Anchor inside taskbar below work_area.bottom: flips above and clamps into work area.
        let work = ScreenRect::new(0, 0, 1920, 1032);
        let taskbar_anchor = ScreenRect::new(700, 1044, 780, 1068);
        let (x, y) = compute_popup_position(taskbar_anchor, 320, 280, work, 4);
        assert_eq!(x, 700);
        assert!(y >= work.top && y + 280 <= work.bottom);

        // Secondary monitor to the left of primary (negative coordinates).
        let left_mon = ScreenRect::new(-1920, 0, 0, 1032);
        let anchor = ScreenRect::new(-120, 960, -80, 990);
        assert_eq!(
            compute_popup_position(anchor, 320, 280, left_mon, 4),
            (-320, 676)
        );
    }

    #[test]
    fn popup_clamps_when_taller_than_both_sides() {
        let short_work = ScreenRect::new(0, 0, 1280, 400);
        let middle_anchor = ScreenRect::new(200, 220, 260, 240);
        // Space above = 220, space below = 160; popup height = 300 -> clamps to top (0).
        assert_eq!(
            compute_popup_position(middle_anchor, 320, 300, short_work, 4),
            (200, 0)
        );

        let upper_anchor = ScreenRect::new(200, 120, 260, 140);
        // Space above = 120, space below = 260; popup height = 300 -> clamps to bottom (400 - 300 = 100).
        assert_eq!(
            compute_popup_position(upper_anchor, 320, 300, short_work, 4),
            (200, 100)
        );
    }
}
