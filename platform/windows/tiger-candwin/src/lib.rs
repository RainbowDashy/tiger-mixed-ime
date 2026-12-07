//! Non-activating Win32/Direct2D candidate popup for `tiger-mixed-ime`.

pub mod layout;
pub mod popup;
pub mod theme;

pub use layout::{compute_popup_position, CandWinLayout, CandidateRow, PreeditRun, ScreenRect};
pub use popup::CandidatePopup;
pub use theme::{CandWinTheme, ColorRgba};

use tiger_types::{
    CandidateView, DecodeConfig, InputMode, PreeditSegment, SessionSnapshot, SpanDebug, SpanKind,
};

/// Realistic Tiger + English mixed `SessionSnapshot` (`我用虎码写 Rust 代码`)
/// used by `render-helper` and layout unit tests.
pub fn sample_snapshot() -> SessionSnapshot {
    SessionSnapshot {
        committed: None,
        committed_history: "今天在 Windows 上测试：".to_string(),
        raw_display: "tuyg hm xe Rust dfmq".to_string(),
        active_key_count: 16,
        mode: InputMode::DualTrack,
        preedit_segments: vec![
            PreeditSegment {
                display: "tu".to_string(),
                raw: "tu".to_string(),
                frozen: true,
                style: "frozen_zh".to_string(),
                badge: None,
            },
            PreeditSegment {
                display: "yg".to_string(),
                raw: "yg".to_string(),
                frozen: true,
                style: "frozen_zh".to_string(),
                badge: None,
            },
            PreeditSegment {
                display: "hm".to_string(),
                raw: "hm".to_string(),
                frozen: true,
                style: "frozen_zh".to_string(),
                badge: Some("#2".to_string()),
            },
            PreeditSegment {
                display: "xe".to_string(),
                raw: "xe".to_string(),
                frozen: false,
                style: "active_zh".to_string(),
                badge: None,
            },
            PreeditSegment {
                display: "Rust".to_string(),
                raw: "Rust".to_string(),
                frozen: false,
                style: "en_cap".to_string(),
                badge: Some("EN".to_string()),
            },
            PreeditSegment {
                display: "dfmq".to_string(),
                raw: "dfmq".to_string(),
                frozen: false,
                style: "active_zh".to_string(),
                badge: None,
            },
        ],
        candidates: vec![
            CandidateView {
                text: "我用虎码写 Rust 代码".to_string(),
                score: -4.12,
                confidence: 0.78,
                comment: Some("⚡习惯 · 42µs".to_string()),
                spans: vec![SpanDebug {
                    raw_code: "Rust".to_string(),
                    surface: "Rust".to_string(),
                    kind: SpanKind::EngCap,
                    dict_rank: 1,
                    locked_rank: None,
                    is_frozen: false,
                    lm_score: -1.1,
                    tier_delta: 0.0,
                    rank_penalty: 0.0,
                    cs_delta: 0.4,
                    user_delta: 0.6,
                    annotation: None,
                    total_span_score: -0.1,
                }],
                consumed_keys: 14,
            },
            CandidateView {
                text: "我用虎码写 rust 代码".to_string(),
                score: -5.45,
                confidence: 0.14,
                comment: Some("en_auto".to_string()),
                spans: vec![],
                consumed_keys: 14,
            },
            CandidateView {
                text: "我用虎码写 Rust 代吗".to_string(),
                score: -6.82,
                confidence: 0.04,
                comment: Some("dfmq #2".to_string()),
                spans: vec![],
                consumed_keys: 14,
            },
            CandidateView {
                text: "我用护码写 Rust 代码".to_string(),
                score: -7.15,
                confidence: 0.02,
                comment: Some("hm #3".to_string()),
                spans: vec![],
                consumed_keys: 14,
            },
            CandidateView {
                text: "tuyghmxeRustdfmq".to_string(),
                score: -9.50,
                confidence: 0.01,
                comment: Some("原始编码 (Enter)".to_string()),
                spans: vec![],
                consumed_keys: 14,
            },
        ],
        decode_us: 42,
        last_event_note: "Dual-track mixed Chinese + English preview".to_string(),
        config: DecodeConfig::default(),
        page_index: 0,
        total_pages: 1,
        revision: 0,
        neural_pending: false,
    }
}
