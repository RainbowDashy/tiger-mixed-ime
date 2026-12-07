use tiger_types::{InputMode, SessionSnapshot};

use crate::theme::CandWinTheme;

pub const PAGE_FOOTER_HEIGHT: f32 = 18.0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScreenRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl ScreenRect {
    pub const fn new(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self { left, top, right, bottom }
    }

    pub const fn from_point(x: i32, y: i32) -> Self {
        Self { left: x, top: y, right: x, bottom: y }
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

/// Place popup below `anchor.bottom + gap`, flipping above `anchor.top - gap - popup_h` when
/// overflowing `work_area.bottom`, and clamping strictly inside `work_area`.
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
    } else if a_top.saturating_sub(work_area.top) > work_area.bottom.saturating_sub(a_bottom) {
        work_area.top
    } else {
        max_y
    };

    (x, y)
}

#[derive(Debug, Clone, PartialEq)]
pub struct CandidateRow {
    pub index: usize,
    pub text: String,
    pub comment: Option<String>,
    pub is_selected: bool,
    pub y_top: f32,
    pub height: f32,
}

#[derive(Debug, Clone)]
pub struct CandWinLayout {
    pub width: f32,
    pub height: f32,
    pub candidates: Vec<CandidateRow>,
    pub page_indicator: Option<String>,
}

impl CandWinLayout {
    pub fn should_show(snapshot: &SessionSnapshot) -> bool {
        snapshot.mode != InputMode::Idle && !snapshot.candidates.is_empty()
    }

    pub fn from_snapshot(snapshot: &SessionSnapshot, theme: &CandWinTheme) -> Self {
        let list_top = theme.padding_y;
        let mut max_content_width = 0.0f32;
        let mut candidates = Vec::new();

        for (idx, cand) in snapshot.candidates.iter().take(theme.max_candidates).enumerate() {
            let comment = cand
                .comment
                .as_deref()
                .map(|c| c.replace('⚡', "").trim().to_string())
                .filter(|c| !c.is_empty());
            let row_w = estimate_candidate_row_width(&cand.text, comment.as_deref(), theme);
            max_content_width = max_content_width.max(row_w);
            candidates.push(CandidateRow {
                index: idx + 1,
                text: cand.text.clone(),
                comment,
                is_selected: idx == 0,
                y_top: list_top + (idx as f32) * theme.row_height,
                height: theme.row_height,
            });
        }

        let page_indicator = (snapshot.total_pages > 1)
            .then(|| format!("{}/{}", snapshot.page_index + 1, snapshot.total_pages));
        let footer_h = if page_indicator.is_some() { PAGE_FOOTER_HEIGHT } else { 0.0 };

        let width = (max_content_width + theme.padding_x * 2.0).clamp(theme.min_width, theme.max_width);
        let rows_h = (candidates.len().max(1) as f32) * theme.row_height;
        let height = list_top + rows_h + footer_h + theme.padding_y;

        Self {
            width,
            height,
            candidates,
            page_indicator,
        }
    }
}

pub fn estimate_text_width(text: &str, font_size: f32) -> f32 {
    text.chars()
        .map(|ch| if ch.is_ascii() { font_size * 0.58 } else { font_size * 1.02 })
        .sum()
}

fn estimate_candidate_row_width(text: &str, comment: Option<&str>, theme: &CandWinTheme) -> f32 {
    let text_w = estimate_text_width(text, theme.candidate_font_size);
    let comment_w = comment
        .map(|c| 14.0 + estimate_text_width(c, theme.comment_font_size))
        .unwrap_or(0.0);
    26.0 + text_w + comment_w + 16.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample_snapshot;

    #[test]
    fn layout_builds_and_tracks_paging() {
        let mut snap = sample_snapshot();
        let theme = CandWinTheme::dark_default();
        assert!(CandWinLayout::should_show(&snap));

        let single_page = CandWinLayout::from_snapshot(&snap, &theme);
        assert!(single_page.width >= theme.min_width && single_page.width <= theme.max_width);
        assert_eq!(single_page.candidates.len(), 5);
        assert!(single_page.candidates[0].is_selected);
        assert!(!single_page.candidates[1].is_selected);
        assert_eq!(single_page.candidates[0].y_top, theme.padding_y);
        assert_eq!(single_page.page_indicator, None);

        snap.page_index = 1;
        snap.total_pages = 3;
        let multi_page = CandWinLayout::from_snapshot(&snap, &theme);
        assert_eq!(multi_page.page_indicator.as_deref(), Some("2/3"));
        assert!((multi_page.height - single_page.height - PAGE_FOOTER_HEIGHT).abs() < 0.01);
    }

    #[test]
    fn empty_or_idle_snapshot_hides_popup() {
        let mut snap = sample_snapshot();
        snap.candidates.clear();
        assert!(!CandWinLayout::should_show(&snap));

        let mut idle = sample_snapshot();
        idle.mode = InputMode::Idle;
        assert!(!CandWinLayout::should_show(&idle));
    }

    #[test]
    fn popup_positioning_clamps_and_flips() {
        let work = ScreenRect::new(0, 0, 1920, 1032);
        assert_eq!(
            compute_popup_position(ScreenRect::new(400, 200, 460, 224), 320, 280, work, 4),
            (400, 228)
        );
        assert_eq!(
            compute_popup_position(ScreenRect::new(500, 980, 560, 1008), 320, 280, work, 4),
            (500, 696)
        );
        assert_eq!(
            compute_popup_position(ScreenRect::new(1780, 300, 1820, 324), 320, 280, work, 4),
            (1600, 328)
        );
        assert_eq!(
            compute_popup_position(ScreenRect::new(-40, 300, 10, 324), 320, 280, work, 4),
            (0, 328)
        );

        let (x, y) = compute_popup_position(ScreenRect::new(700, 1044, 780, 1068), 320, 280, work, 4);
        assert_eq!(x, 700);
        assert!(y >= work.top && y + 280 <= work.bottom);

        let left_mon = ScreenRect::new(-1920, 0, 0, 1032);
        assert_eq!(
            compute_popup_position(ScreenRect::new(-120, 960, -80, 990), 320, 280, left_mon, 4),
            (-320, 676)
        );

        let short_work = ScreenRect::new(0, 0, 1280, 400);
        assert_eq!(
            compute_popup_position(ScreenRect::new(200, 220, 260, 240), 320, 300, short_work, 4),
            (200, 0)
        );
        assert_eq!(
            compute_popup_position(ScreenRect::new(200, 120, 260, 140), 320, 300, short_work, 4),
            (200, 100)
        );
    }
}
