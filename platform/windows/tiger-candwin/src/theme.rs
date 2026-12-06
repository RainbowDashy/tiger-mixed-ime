//! Visual theme definitions for the `tiger-mixed-ime` candidate window.

#[cfg(windows)]
use windows::Win32::Graphics::Direct2D::Common::D2D1_COLOR_F;

/// Normalized RGBA color (`0.0..=1.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorRgba {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl ColorRgba {
    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    pub const fn from_hex(hex: u32, alpha: f32) -> Self {
        let r = ((hex >> 16) & 0xFF) as f32 / 255.0;
        let g = ((hex >> 8) & 0xFF) as f32 / 255.0;
        let b = (hex & 0xFF) as f32 / 255.0;
        Self { r, g, b, a: alpha }
    }

    #[cfg(windows)]
    pub const fn to_d2d(self) -> D2D1_COLOR_F {
        D2D1_COLOR_F {
            r: self.r,
            g: self.g,
            b: self.b,
            a: self.a,
        }
    }
}

/// Complete visual theme and sizing metrics for the candidate popup.
#[derive(Debug, Clone)]
pub struct CandWinTheme {
    pub background: ColorRgba,
    pub border: ColorRgba,
    pub divider: ColorRgba,
    pub highlight_bg: ColorRgba,
    pub highlight_border: ColorRgba,
    pub text_primary: ColorRgba,
    pub text_secondary: ColorRgba,
    pub text_muted: ColorRgba,
    pub index_color: ColorRgba,
    pub highlight_index_color: ColorRgba,
    // Preedit span colors
    pub frozen_zh: ColorRgba,
    pub active_zh: ColorRgba,
    pub en_auto: ColorRgba,
    pub en_cap: ColorRgba,
    pub en_verbatim: ColorRgba,
    pub py_lookup: ColorRgba,
    pub quick_sym: ColorRgba,
    pub tail_raw: ColorRgba,
    // Badge colors
    pub badge_bg: ColorRgba,
    pub badge_fg: ColorRgba,
    pub badge_en_bg: ColorRgba,
    pub badge_py_bg: ColorRgba,
    // Typography & layout metrics (DIPs)
    pub font_family: String,
    pub mono_font_family: String,
    pub preedit_font_size: f32,
    pub candidate_font_size: f32,
    pub comment_font_size: f32,
    pub badge_font_size: f32,
    pub padding_x: f32,
    pub padding_y: f32,
    pub preedit_height: f32,
    pub row_height: f32,
    pub corner_radius: f32,
    pub min_width: f32,
    pub max_width: f32,
    pub max_candidates: usize,
}

impl Default for CandWinTheme {
    fn default() -> Self {
        Self::dark_default()
    }
}

impl CandWinTheme {
    /// Modern dark Fluent-inspired theme tuned for IDEs and terminals.
    pub fn dark_default() -> Self {
        Self {
            background: ColorRgba::from_hex(0x1E1F24, 0.98),
            border: ColorRgba::from_hex(0x3B3E4A, 1.0),
            divider: ColorRgba::from_hex(0x2E313B, 1.0),
            highlight_bg: ColorRgba::from_hex(0x2B3B55, 1.0),
            highlight_border: ColorRgba::from_hex(0x528BFF, 0.85),
            text_primary: ColorRgba::from_hex(0xF3F4F6, 1.0),
            text_secondary: ColorRgba::from_hex(0xC5CBD6, 1.0),
            text_muted: ColorRgba::from_hex(0x8A93A5, 1.0),
            index_color: ColorRgba::from_hex(0x7D8799, 1.0),
            highlight_index_color: ColorRgba::from_hex(0x7CC4FA, 1.0),
            frozen_zh: ColorRgba::from_hex(0x9CA3AF, 1.0),
            active_zh: ColorRgba::from_hex(0xFFFFFF, 1.0),
            en_auto: ColorRgba::from_hex(0x6EE7B7, 1.0),
            en_cap: ColorRgba::from_hex(0x93C5FD, 1.0),
            en_verbatim: ColorRgba::from_hex(0xFCD34D, 1.0),
            py_lookup: ColorRgba::from_hex(0xF9A8D4, 1.0),
            quick_sym: ColorRgba::from_hex(0xC4B5FD, 1.0),
            tail_raw: ColorRgba::from_hex(0xFB923C, 1.0),
            badge_bg: ColorRgba::from_hex(0x374151, 1.0),
            badge_fg: ColorRgba::from_hex(0xF9FAFB, 1.0),
            badge_en_bg: ColorRgba::from_hex(0x1D4ED8, 0.9),
            badge_py_bg: ColorRgba::from_hex(0x9D174D, 0.9),
            font_family: "Microsoft YaHei UI".to_string(),
            mono_font_family: "Cascadia Mono".to_string(),
            preedit_font_size: 15.0,
            candidate_font_size: 15.0,
            comment_font_size: 12.0,
            badge_font_size: 10.5,
            padding_x: 12.0,
            padding_y: 10.0,
            preedit_height: 30.0,
            row_height: 28.0,
            corner_radius: 8.0,
            min_width: 280.0,
            max_width: 560.0,
            max_candidates: 8,
        }
    }

    /// Clean light theme for daytime Windows apps.
    pub fn light_default() -> Self {
        Self {
            background: ColorRgba::from_hex(0xFFFFFF, 0.98),
            border: ColorRgba::from_hex(0xD1D5DB, 1.0),
            divider: ColorRgba::from_hex(0xE5E7EB, 1.0),
            highlight_bg: ColorRgba::from_hex(0xEBF5FF, 1.0),
            highlight_border: ColorRgba::from_hex(0x3B82F6, 0.8),
            text_primary: ColorRgba::from_hex(0x111827, 1.0),
            text_secondary: ColorRgba::from_hex(0x374151, 1.0),
            text_muted: ColorRgba::from_hex(0x6B7280, 1.0),
            index_color: ColorRgba::from_hex(0x6B7280, 1.0),
            highlight_index_color: ColorRgba::from_hex(0x2563EB, 1.0),
            frozen_zh: ColorRgba::from_hex(0x6B7280, 1.0),
            active_zh: ColorRgba::from_hex(0x111827, 1.0),
            en_auto: ColorRgba::from_hex(0x047857, 1.0),
            en_cap: ColorRgba::from_hex(0x1D4ED8, 1.0),
            en_verbatim: ColorRgba::from_hex(0xB45309, 1.0),
            py_lookup: ColorRgba::from_hex(0xBE185D, 1.0),
            quick_sym: ColorRgba::from_hex(0x6D28D9, 1.0),
            tail_raw: ColorRgba::from_hex(0xC2410C, 1.0),
            badge_bg: ColorRgba::from_hex(0xE5E7EB, 1.0),
            badge_fg: ColorRgba::from_hex(0x111827, 1.0),
            badge_en_bg: ColorRgba::from_hex(0xDBEAFE, 1.0),
            badge_py_bg: ColorRgba::from_hex(0xFCE7F3, 1.0),
            ..Self::dark_default()
        }
    }

    /// Resolve foreground color for a `PreeditSegment::style` tag.
    pub fn color_for_style(&self, style: &str, frozen: bool) -> ColorRgba {
        match style {
            "frozen_zh" => self.frozen_zh,
            "active_zh" => self.active_zh,
            "en_auto" => self.en_auto,
            "en_cap" => self.en_cap,
            "en_verbatim" => self.en_verbatim,
            "py_lookup" => self.py_lookup,
            "quick_sym" => self.quick_sym,
            "tail_raw" => self.tail_raw,
            _ if frozen => self.frozen_zh,
            _ => self.active_zh,
        }
    }

    /// Resolve badge pill background color for a badge label (`#2`, `EN`, `拼`).
    pub fn badge_bg_for(&self, badge: &str) -> ColorRgba {
        match badge {
            "EN" => self.badge_en_bg,
            "拼" => self.badge_py_bg,
            _ => self.badge_bg,
        }
    }
}
