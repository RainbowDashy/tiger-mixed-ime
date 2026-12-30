//! 文本渲染后端与跨平台统一抽象（DirectWrite / CoreText / mock）。

pub mod dwrite;
pub mod font_name;
pub mod font_resolve;

#[cfg(target_os = "macos")]
pub mod coretext;

#[cfg_attr(not(windows), allow(unused_imports))]
pub(crate) use wind_scene::text::measure_key;
pub(crate) use wind_scene::text::utf16_runs;
pub use wind_scene::text::{ColorRun, TextBackend, TextMetrics, TextStyle};

/// 平台文本引擎原语（Windows DirectWrite / macOS CoreText / 非桌面 mock）。
pub trait PlatformTextEngine: Sized {
    fn new(font_family: &str, font_size: f32) -> Result<Self, String>;
    fn base_size(&self) -> f32;
    fn set_base_size(&mut self, size: f32);
    #[cfg_attr(not(windows), allow(dead_code))]
    fn set_font_family(&mut self, font_family: &str);
    fn family_exists(&self, family: &str) -> Option<bool>;
    fn find_face(&self, _name: &str) -> Option<(String, i32)> {
        None
    }
    fn release_surface(&self) {}
    fn measure(&self, text: &str, ts: &TextStyle) -> TextMetrics;
    #[allow(clippy::too_many_arguments)]
    fn draw(
        &self,
        buf: &mut [u8],
        buf_width: u32,
        buf_height: u32,
        x: f32,
        y: f32,
        text: &str,
        ts: &TextStyle,
        color: [u8; 4],
    ) -> Result<(), String>;
    #[allow(clippy::too_many_arguments)]
    fn draw_runs(
        &self,
        buf: &mut [u8],
        buf_width: u32,
        buf_height: u32,
        x: f32,
        y: f32,
        text: &str,
        ts: &TextStyle,
        color: [u8; 4],
        runs: &[ColorRun],
    ) -> Result<(), String>;
}

/// 跨平台文本渲染器薄壳：统一提供便捷方法与 [`TextBackend`] 转发。
pub struct GenericTextRenderer<E>(pub(crate) E);

impl<E: PlatformTextEngine> GenericTextRenderer<E> {
    pub fn new(font_family: &str, font_size: f32) -> Result<Self, String> {
        E::new(font_family, font_size).map(Self)
    }

    pub fn base_size(&self) -> f32 {
        self.0.base_size()
    }

    pub fn set_base_size(&mut self, size: f32) {
        self.0.set_base_size(size);
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn set_font_family(&mut self, font_family: &str) {
        self.0.set_font_family(font_family);
    }

    pub fn family_exists(&self, family: &str) -> Option<bool> {
        self.0.family_exists(family)
    }

    pub fn find_face(&self, name: &str) -> Option<(String, i32)> {
        self.0.find_face(name)
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn release_surface(&self) {
        self.0.release_surface();
    }

    pub fn measure(&self, text: &str, ts: &TextStyle) -> TextMetrics {
        self.0.measure(text, ts)
    }

    pub fn measure_text(&self, text: &str) -> TextMetrics {
        self.measure(text, &TextStyle::new(self.base_size()))
    }

    #[cfg_attr(not(any(test, target_os = "macos")), allow(dead_code))]
    pub fn measure_text_sized(&self, text: &str, size: f32) -> TextMetrics {
        self.measure(text, &TextStyle::new(size))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        buf: &mut [u8],
        buf_width: u32,
        buf_height: u32,
        x: f32,
        y: f32,
        text: &str,
        ts: &TextStyle,
        color: [u8; 4],
    ) -> Result<(), String> {
        self.0.draw(buf, buf_width, buf_height, x, y, text, ts, color)
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(any(test, target_os = "macos")), allow(dead_code))]
    pub fn draw_text(
        &self,
        buf: &mut [u8],
        buf_width: u32,
        buf_height: u32,
        x: f32,
        y: f32,
        text: &str,
        color: [u8; 4],
    ) -> Result<(), String> {
        self.draw(buf, buf_width, buf_height, x, y, text, &TextStyle::new(self.base_size()), color)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_runs(
        &self,
        buf: &mut [u8],
        buf_width: u32,
        buf_height: u32,
        x: f32,
        y: f32,
        text: &str,
        ts: &TextStyle,
        color: [u8; 4],
        runs: &[ColorRun],
    ) -> Result<(), String> {
        self.0.draw_runs(buf, buf_width, buf_height, x, y, text, ts, color, runs)
    }
}

impl<E: PlatformTextEngine> TextBackend for GenericTextRenderer<E> {
    fn base_size(&self) -> f32 {
        self.0.base_size()
    }
    fn measure(&self, text: &str, ts: &TextStyle) -> TextMetrics {
        self.0.measure(text, ts)
    }
    fn draw(
        &self,
        buf: &mut [u8],
        buf_width: u32,
        buf_height: u32,
        x: f32,
        y: f32,
        text: &str,
        ts: &TextStyle,
        color: [u8; 4],
    ) -> Result<(), String> {
        self.0.draw(buf, buf_width, buf_height, x, y, text, ts, color)
    }
    fn draw_runs(
        &self,
        buf: &mut [u8],
        buf_width: u32,
        buf_height: u32,
        x: f32,
        y: f32,
        text: &str,
        ts: &TextStyle,
        color: [u8; 4],
        runs: &[ColorRun],
    ) -> Result<(), String> {
        self.0.draw_runs(buf, buf_width, buf_height, x, y, text, ts, color, runs)
    }
}

#[cfg(windows)]
pub type TextRenderer = GenericTextRenderer<dwrite::DWriteEngine>;
#[cfg(target_os = "macos")]
pub type TextRenderer = GenericTextRenderer<coretext::CoreTextEngine>;
#[cfg(mock_text)]
pub type TextRenderer = GenericTextRenderer<dwrite::MockEngine>;
