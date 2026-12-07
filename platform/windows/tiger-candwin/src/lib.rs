pub mod layout;
pub mod popup;
pub mod theme;

pub use layout::{compute_popup_position, CandWinLayout, CandidateRow, ScreenRect};
pub use popup::{has_registered_window_class, CandidatePopup};
pub use theme::{CandWinTheme, ColorRgba};

use tiger_types::{CandidateView, DecodeConfig, InputMode, PreeditSegment, SessionSnapshot};

pub fn sample_snapshot() -> SessionSnapshot {
    let seg = |display: &str, frozen: bool, style: &str| PreeditSegment {
        display: display.to_string(),
        raw: display.to_string(),
        frozen,
        style: style.to_string(),
        badge: None,
    };
    let cand = |text: &str, score: f64, comment: &str| CandidateView {
        text: text.to_string(),
        score,
        confidence: 0.0,
        comment: Some(comment.to_string()),
        spans: Vec::new(),
        consumed_keys: 14,
    };
    SessionSnapshot {
        committed: None,
        committed_history: "今天在 Windows 上测试：".to_string(),
        raw_display: "tuyg hm xe Rust dfmq".to_string(),
        active_key_count: 16,
        mode: InputMode::DualTrack,
        preedit_segments: vec![
            seg("tu", true, "frozen_zh"),
            seg("yg", true, "frozen_zh"),
            seg("hm", true, "frozen_zh"),
            seg("xe", false, "active_zh"),
            seg("Rust", false, "en_cap"),
            seg("dfmq", false, "active_zh"),
        ],
        candidates: vec![
            cand("我用虎码写 Rust 代码", -4.12, "习惯 · 42µs"),
            cand("我用虎码写 rust 代码", -5.45, "en_auto"),
            cand("我用虎码写 Rust 代吗", -6.82, "dfmq #2"),
            cand("我用护码写 Rust 代码", -7.15, "hm #3"),
            cand("tuyghmxeRustdfmq", -9.50, "原始编码 (Enter)"),
        ],
        decode_us: 42,
        last_event_note: String::new(),
        config: DecodeConfig::default(),
        page_index: 0,
        total_pages: 1,
        revision: 0,
        neural_pending: false,
    }
}
