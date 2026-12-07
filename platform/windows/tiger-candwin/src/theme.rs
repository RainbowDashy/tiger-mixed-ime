#[cfg(windows)]
use windows::Win32::Graphics::Direct2D::Common::D2D1_COLOR_F;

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
        Self {
            r: ((hex >> 16) & 0xFF) as f32 / 255.0,
            g: ((hex >> 8) & 0xFF) as f32 / 255.0,
            b: (hex & 0xFF) as f32 / 255.0,
            a: alpha,
        }
    }

    #[cfg(windows)]
    pub const fn to_d2d(self) -> D2D1_COLOR_F {
        D2D1_COLOR_F { r: self.r, g: self.g, b: self.b, a: self.a }
    }
}

#[derive(Debug, Clone)]
pub struct CandWinTheme {
    pub background: ColorRgba,
    pub border: ColorRgba,
    pub highlight_bg: ColorRgba,
    pub highlight_border: ColorRgba,
    pub text_primary: ColorRgba,
    pub text_secondary: ColorRgba,
    pub text_muted: ColorRgba,
    pub index_color: ColorRgba,
    pub highlight_index_color: ColorRgba,
    pub font_family: String,
    pub candidate_font_size: f32,
    pub comment_font_size: f32,
    pub padding_x: f32,
    pub padding_y: f32,
    pub row_height: f32,
    pub corner_radius: f32,
    pub min_width: f32,
    pub max_width: f32,
    pub max_candidates: usize,
}

impl Default for CandWinTheme {
    fn default() -> Self {
        Self::system_default()
    }
}

impl CandWinTheme {
    pub fn system_default() -> Self {
        if system_uses_light_theme() {
            Self::light_default()
        } else {
            Self::dark_default()
        }
    }

    pub fn dark_default() -> Self {
        Self {
            background: ColorRgba::from_hex(0x1E1F24, 0.98),
            border: ColorRgba::from_hex(0x3B3E4A, 1.0),
            highlight_bg: ColorRgba::from_hex(0x2B3B55, 1.0),
            highlight_border: ColorRgba::from_hex(0x528BFF, 0.85),
            text_primary: ColorRgba::from_hex(0xF3F4F6, 1.0),
            text_secondary: ColorRgba::from_hex(0xC5CBD6, 1.0),
            text_muted: ColorRgba::from_hex(0x8A93A5, 1.0),
            index_color: ColorRgba::from_hex(0x7D8799, 1.0),
            highlight_index_color: ColorRgba::from_hex(0x7CC4FA, 1.0),
            font_family: "Microsoft YaHei UI".to_string(),
            candidate_font_size: 15.0,
            comment_font_size: 12.0,
            padding_x: 12.0,
            padding_y: 10.0,
            row_height: 28.0,
            corner_radius: 8.0,
            min_width: 280.0,
            max_width: 560.0,
            max_candidates: 9,
        }
    }

    pub fn light_default() -> Self {
        Self {
            background: ColorRgba::from_hex(0xFFFFFF, 0.98),
            border: ColorRgba::from_hex(0xD1D5DB, 1.0),
            highlight_bg: ColorRgba::from_hex(0xEBF5FF, 1.0),
            highlight_border: ColorRgba::from_hex(0x3B82F6, 0.8),
            text_primary: ColorRgba::from_hex(0x111827, 1.0),
            text_secondary: ColorRgba::from_hex(0x374151, 1.0),
            text_muted: ColorRgba::from_hex(0x6B7280, 1.0),
            index_color: ColorRgba::from_hex(0x6B7280, 1.0),
            highlight_index_color: ColorRgba::from_hex(0x2563EB, 1.0),
            ..Self::dark_default()
        }
    }
}

#[cfg(windows)]
fn system_uses_light_theme() -> bool {
    use std::ffi::c_void;
    use windows::core::w;
    use windows::Win32::System::Registry::{RegGetValueW, HKEY_CURRENT_USER, RRF_RT_REG_DWORD};

    let mut val: u32 = 0;
    let mut size = std::mem::size_of::<u32>() as u32;
    let ok = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            w!("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize"),
            w!("AppsUseLightTheme"),
            RRF_RT_REG_DWORD,
            None,
            Some(&mut val as *mut u32 as *mut c_void),
            Some(&mut size),
        )
        .is_ok()
    };
    ok && val != 0
}

#[cfg(not(windows))]
fn system_uses_light_theme() -> bool {
    false
}
