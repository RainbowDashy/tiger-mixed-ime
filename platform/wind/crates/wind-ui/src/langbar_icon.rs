//! 语言栏图标离屏渲染（Windows TSF 任务栏输入指示器，输出非预乘 BGRA）。

use crate::text::dwrite::{TextRenderer, TextStyle};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PunctBadge {
    None,
    Chinese,
    English,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IconSpec {
    pub label: String,
    pub punct: PunctBadge,
    pub full_width: bool,
    pub dimmed: bool,
    pub frame: u32,
    pub english: bool,
}

impl Default for IconSpec {
    fn default() -> Self {
        Self { label: "中".to_string(), punct: PunctBadge::None, full_width: false, dimmed: false, frame: 0, english: false }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextColors {
    pub cn_light: [u8; 4],
    pub cn_dark: [u8; 4],
    pub en_light: [u8; 4],
    pub en_dark: [u8; 4],
}

impl TextColors {
    pub const BUILTIN_LIGHT: [u8; 4] = [0, 0, 0, 255];
    pub const BUILTIN_DARK: [u8; 4] = [255, 255, 255, 255];

    pub fn pick(&self, english: bool, dark_theme: bool) -> [u8; 4] {
        match (english, dark_theme) {
            (false, false) => self.cn_light,
            (false, true) => self.cn_dark,
            (true, false) => self.en_light,
            (true, true) => self.en_dark,
        }
    }
}

impl Default for TextColors {
    fn default() -> Self {
        Self { cn_light: Self::BUILTIN_LIGHT, cn_dark: Self::BUILTIN_DARK, en_light: Self::BUILTIN_LIGHT, en_dark: Self::BUILTIN_DARK }
    }
}

pub struct IconRenderer {
    text: TextRenderer,
    pub text_colors: TextColors,
}

impl IconRenderer {
    const FONT_WEIGHT: i32 = 300;
    const FONT_WEIGHT_LATIN: i32 = 400;

    pub fn new() -> Result<Self, String> {
        Ok(Self { text: TextRenderer::new("Microsoft YaHei UI", 16.0)?, text_colors: TextColors::default() })
    }

    pub fn render(&self, size_px: u16, dark_theme: bool, spec: &IconSpec) -> Vec<u8> {
        let n = size_px as usize;
        let [fr, fg, fb, fa] = self.text_colors.pick(spec.english, dark_theme);
        let text_alpha = fa as f32 / 255.0;
        let mask = self.render_glyph_mask(size_px, spec);
        let mut out = vec![0u8; n * n * 4];
        for (i, &mv) in mask.iter().enumerate() {
            let a = mv.min(1.0) * text_alpha;
            let mut alpha = (a * 255.0).round().clamp(0.0, 255.0) as u8;
            if spec.dimmed { alpha = ((alpha as u32 * 90) / 255) as u8; }
            if a > 0.0 { (out[i * 4], out[i * 4 + 1], out[i * 4 + 2]) = (fb, fg, fr); }
            out[i * 4 + 3] = alpha;
        }
        out
    }

    fn render_glyph_mask(&self, size_px: u16, spec: &IconSpec) -> Vec<f32> {
        let s = size_px as f32;
        let font_size = s - 2.0;
        let mut fs = font_size;
        let mut style = TextStyle::new(fs).with_weight(Self::FONT_WEIGHT);
        let mut m = self.text.measure(&spec.label, &style);
        let target = (s - if Self::has_cjk(&spec.label) { 2.0 } else { 1.0 }) * 0.94;
        let weight = Self::label_weight(&spec.label, m.width, target);
        if weight != Self::FONT_WEIGHT {
            style = TextStyle::new(fs).with_weight(weight);
            m = self.text.measure(&spec.label, &style);
        }
        let min_size = font_size * 0.4;
        while m.width > target && m.width > 0.0 && fs > min_size {
            fs = (fs * target / m.width).min(fs - 1.0).max(min_size);
            style = TextStyle::new(fs).with_weight(weight);
            m = self.text.measure(&spec.label, &style);
        }
        let (x0, y0) = (((s - m.width) * 0.5).max(0.0), ((s - m.height) * 0.5).max(0.0));
        let mut mask = self.draw_glyph_at(size_px, &style, &spec.label, x0, y0);
        let (mut ox, mut oy) = (0.0f32, 0.0f32);
        let mut err = Self::ink_center_delta(&mask, size_px as usize, s).map_or(f32::INFINITY, |(dx, dy)| dx.abs().max(dy.abs()));
        for _ in 0..3 {
            let Some((dx, dy)) = Self::ink_center_delta(&mask, size_px as usize, s) else { break };
            if dx.abs() <= 0.5 && dy.abs() <= 0.5 { break; }
            let next = self.draw_glyph_at(size_px, &style, &spec.label, x0 + ox + dx, y0 + oy + dy);
            let next_err = Self::ink_center_delta(&next, size_px as usize, s).map_or(f32::INFINITY, |(ax, ay)| ax.abs().max(ay.abs()));
            if next_err >= err { break; }
            (mask, err, ox, oy) = (next, next_err, ox + dx, oy + dy);
        }
        mask
    }

    fn label_weight(label: &str, base_width: f32, target: f32) -> i32 {
        if base_width > target && !Self::has_cjk(label) { Self::FONT_WEIGHT_LATIN } else { Self::FONT_WEIGHT }
    }

    fn has_cjk(label: &str) -> bool {
        label.chars().any(|c| matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF))
    }

    fn draw_glyph_at(&self, size_px: u16, style: &TextStyle, label: &str, x: f32, y: f32) -> Vec<f32> {
        let n = size_px as usize;
        let mut buf = vec![0u8; n * n * 4];
        for px in buf.as_chunks_mut::<4>().0 { px[3] = 255; }
        let _ = self.text.draw(&mut buf, size_px as u32, size_px as u32, x, y, label, style, [255; 4]);
        buf.as_chunks::<4>().0.iter().map(|p| p[0].max(p[1]).max(p[2]) as f32 / 255.0).collect()
    }

    fn ink_center_delta(mask: &[f32], n: usize, s: f32) -> Option<(f32, f32)> {
        let (mut x0, mut x1, mut y0, mut y1) = (usize::MAX, 0usize, usize::MAX, 0usize);
        for y in 0..n {
            for x in 0..n {
                if mask[y * n + x] >= 0.10 {
                    (x0, x1, y0, y1) = (x0.min(x), x1.max(x), y0.min(y), y1.max(y));
                }
            }
        }
        (x0 != usize::MAX).then(|| (s * 0.5 - (x0 + x1 + 1) as f32 * 0.5, s * 0.5 - (y0 + y1 + 1) as f32 * 0.5))
    }
}

#[cfg(windows)]
pub struct LangBarIconPublisher {
    renderer: IconRenderer,
    shm: wind_bridge::icon_shm_windows::IconShm,
    last: Option<IconSpec>,
}

#[cfg(windows)]
impl LangBarIconPublisher {
    pub fn new(suffix: &str) -> Result<Self, String> {
        Ok(Self {
            renderer: IconRenderer::new()?,
            shm: wind_bridge::icon_shm_windows::IconShm::create(suffix).map_err(|e| format!("创建图标共享内存失败: {e}"))?,
            last: None,
        })
    }

    pub fn publish(&mut self, spec: &IconSpec) -> Result<Option<u32>, String> {
        if self.last.as_ref() == Some(spec) { return Ok(None); }
        let bitmaps: Vec<Vec<u8>> = wind_ipc::protocol::icon_variant_table()
            .iter()
            .map(|v| self.renderer.render(v.size_px, v.theme == wind_ipc::protocol::ICON_THEME_DARK, spec))
            .collect();
        let seq = self.shm.publish(&bitmaps).map_err(|e| format!("发布图标共享内存失败: {e}"))?;
        self.last = Some(spec.clone());
        Ok(Some(seq))
    }

    pub fn shm_name(&self) -> &str { self.shm.name() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_colors_cjk_and_weight_compensation() {
        let r = IconRenderer::new().unwrap();
        for &size in &wind_ipc::protocol::ICON_SIZES {
            assert_eq!(r.render(size, false, &IconSpec::default()).len(), wind_ipc::protocol::icon_variant_bytes(size));
        }
        let c = TextColors { cn_light: [1, 2, 3, 255], cn_dark: [4, 5, 6, 255], en_light: [7, 8, 9, 255], en_dark: [10, 11, 12, 255] };
        assert_eq!((c.pick(false, false), c.pick(false, true), c.pick(true, false), c.pick(true, true)), (c.cn_light, c.cn_dark, c.en_light, c.en_dark));
        assert!(IconRenderer::has_cjk("虎") && !IconRenderer::has_cjk("En") && !IconRenderer::has_cjk("Ｅｎ"));
        assert_eq!(IconRenderer::label_weight("En", 15.65, 14.1), IconRenderer::FONT_WEIGHT_LATIN);
        assert_eq!(IconRenderer::label_weight("中文", 28.0, 13.0), IconRenderer::FONT_WEIGHT);
    }

    #[cfg(windows)]
    #[test]
    fn theme_flip_and_glyph_centering() {
        let r = IconRenderer::new().unwrap();
        let (light, dark) = (r.render(24, false, &IconSpec::default()), r.render(24, true, &IconSpec::default()));
        let mut inked = 0;
        for (l, d) in light.as_chunks::<4>().0.iter().zip(dark.as_chunks::<4>().0) {
            assert_eq!(l[3], d[3]);
            if l[3] > 0 { inked += 1; assert_eq!((l[0], d[0]), (0, 255)); }
        }
        assert!(inked > 0);
        for label in ["虎", "繁", "英", "A"] {
            for &size in &wind_ipc::protocol::ICON_SIZES {
                let mask = r.render_glyph_mask(size, &IconSpec { label: label.into(), ..Default::default() });
                let (dx, dy) = IconRenderer::ink_center_delta(&mask, size as usize, size as f32).unwrap();
                assert!(dx.abs() <= 0.75 && dy.abs() <= 0.75);
            }
        }
    }
}
