//! 语言栏图标离屏渲染（Windows TSF 输入指示器那个 16×16 图标）
//!
//! 服务端把当前状态渲染成多档位图写进共享内存，`wind_tsf.dll` 的 `GetIcon` 直接取用。
//! 输出非预乘 BGRA，即 `CreateIconIndirect` 的 32bpp `hbmColor` 约定。

use crate::text::dwrite::TextRenderer;

/// 标点状态（保留在 `IconSpec` 中用于状态变更去重与单测，当前图标只绘制主字）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PunctBadge {
    None,
    Chinese,
    English,
}

/// 一次图标渲染的输入。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IconSpec {
    /// 主字，如「虎」「繁」「英」「A」。
    pub label: String,
    pub punct: PunctBadge,
    pub full_width: bool,
    /// 整体变淡：只给线程级 KEYBOARD_DISABLED（输入法整个被禁用）。
    pub dimmed: bool,
    pub frame: u32,
    /// 主字显示的是否为英文态标签（非中文态 / 不可输入态 / CapsLock 都算）。
    pub english: bool,
}

impl Default for IconSpec {
    fn default() -> Self {
        Self {
            label: "中".to_string(),
            punct: PunctBadge::None,
            full_width: false,
            dimmed: false,
            frame: 0,
            english: false,
        }
    }
}

/// 主字色，按「中/英 × 任务栏浅/深」四格，每格 RGBA（非预乘）。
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
        Self {
            cn_light: Self::BUILTIN_LIGHT,
            cn_dark: Self::BUILTIN_DARK,
            en_light: Self::BUILTIN_LIGHT,
            en_dark: Self::BUILTIN_DARK,
        }
    }
}

#[derive(Clone)]
struct Mask {
    n: usize,
    v: Vec<f32>,
}

impl Mask {
    fn new(n: usize) -> Self {
        Self {
            n,
            v: vec![0.0; n * n],
        }
    }

    fn get(&self, i: usize) -> f32 {
        self.v[i].min(1.0)
    }
}

/// 图标渲染器。持有 [`TextRenderer`]（内含 DirectWrite 工厂与测量缓存），长期复用。
pub struct IconRenderer {
    text: TextRenderer,
    pub text_colors: TextColors,
}

impl IconRenderer {
    const FONT_FAMILY: &'static str = "Microsoft YaHei UI";
    const FONT_WEIGHT: i32 = 300;
    const FONT_WEIGHT_LATIN: i32 = 400;
    const LATIN_EDGE_INSET: f32 = 1.0;
    const FONT_SIZE_INSET: f32 = 2.0;
    const MIN_FONT_SCALE: f32 = 0.4;
    const WIDE_LABEL_SAFETY: f32 = 0.94;
    const CENTER_TOL: f32 = 0.5;
    const CENTER_MAX_PASSES: usize = 3;
    const INK_THRESHOLD: f32 = 0.10;

    pub fn new() -> Result<Self, String> {
        let text = TextRenderer::new(Self::FONT_FAMILY, 16.0)?;
        Ok(Self {
            text,
            text_colors: TextColors::default(),
        })
    }

    /// 渲染一个变体，返回 `size_px × size_px` 的**非预乘** BGRA。
    pub fn render(&self, size_px: u16, dark_theme: bool, spec: &IconSpec) -> Vec<u8> {
        let n = size_px as usize;
        let [fr, fg, fb, fa] = self.text_colors.pick(spec.english, dark_theme);
        let fg3 = [fb, fg, fr];
        let text_alpha = fa as f32 / 255.0;
        let glyph = self.render_glyph_mask(size_px, spec);

        let mut out = vec![0u8; n * n * 4];
        for i in 0..n * n {
            let a = glyph.get(i) * text_alpha;
            let mut alpha = (a * 255.0).round().clamp(0.0, 255.0) as u8;
            if spec.dimmed {
                alpha = ((alpha as u32 * 90) / 255) as u8;
            }
            if a > 0.0 {
                out[i * 4] = fg3[0];
                out[i * 4 + 1] = fg3[1];
                out[i * 4 + 2] = fg3[2];
            }
            out[i * 4 + 3] = alpha;
        }
        out
    }

    fn render_glyph_mask(&self, size_px: u16, spec: &IconSpec) -> Mask {
        let s = size_px as f32;
        let font_size = s - Self::FONT_SIZE_INSET;
        let mut fs = font_size;
        let mut style =
            crate::text::dwrite::TextStyle::new(font_size).with_weight(Self::FONT_WEIGHT);
        let mut m = self.text.measure(&spec.label, &style);

        let avail = if Self::has_cjk(&spec.label) {
            s - Self::FONT_SIZE_INSET
        } else {
            s - Self::LATIN_EDGE_INSET
        };
        let target = avail * Self::WIDE_LABEL_SAFETY;
        let min_size = font_size * Self::MIN_FONT_SCALE;

        let weight = Self::label_weight(&spec.label, m.width, target);
        if weight != Self::FONT_WEIGHT {
            style = crate::text::dwrite::TextStyle::new(font_size).with_weight(weight);
            m = self.text.measure(&spec.label, &style);
        }

        while m.width > target && m.width > 0.0 && fs > min_size {
            fs = (fs * target / m.width).min(fs - 1.0).max(min_size);
            style = crate::text::dwrite::TextStyle::new(fs).with_weight(weight);
            m = self.text.measure(&spec.label, &style);
        }
        let x0 = ((s - m.width) * 0.5).max(0.0);
        let y0 = ((s - m.height) * 0.5).max(0.0);
        let mut mask = self.draw_glyph_at(size_px, &style, &spec.label, x0, y0);

        let (mut ox, mut oy) = (0.0f32, 0.0f32);
        let mut err = Self::center_err(&mask, s);
        for _ in 0..Self::CENTER_MAX_PASSES {
            let Some((dx, dy)) = Self::ink_center_delta(&mask, s) else {
                break;
            };
            if dx.abs() <= Self::CENTER_TOL && dy.abs() <= Self::CENTER_TOL {
                break;
            }
            let (nx, ny) = (ox + dx, oy + dy);
            let next = self.draw_glyph_at(size_px, &style, &spec.label, x0 + nx, y0 + ny);
            let next_err = Self::center_err(&next, s);
            if next_err >= err {
                break;
            }
            mask = next;
            err = next_err;
            (ox, oy) = (nx, ny);
        }
        mask
    }

    fn label_weight(label: &str, base_width: f32, target: f32) -> i32 {
        if base_width > target && !Self::has_cjk(label) {
            Self::FONT_WEIGHT_LATIN
        } else {
            Self::FONT_WEIGHT
        }
    }

    fn has_cjk(label: &str) -> bool {
        label.chars().any(|c| {
            matches!(c as u32,
                0x4E00..=0x9FFF
                | 0x3400..=0x4DBF
                | 0xF900..=0xFAFF
            )
        })
    }

    fn draw_glyph_at(
        &self,
        size_px: u16,
        style: &crate::text::dwrite::TextStyle,
        label: &str,
        x: f32,
        y: f32,
    ) -> Mask {
        let n = size_px as usize;
        let mut buf = vec![0u8; n * n * 4];
        for px in buf.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        let _ = self.text.draw(
            &mut buf,
            size_px as u32,
            size_px as u32,
            x,
            y,
            label,
            style,
            [255, 255, 255, 255],
        );

        let mut mask = Mask::new(n);
        for i in 0..n * n {
            let b = buf[i * 4];
            let g = buf[i * 4 + 1];
            let r = buf[i * 4 + 2];
            mask.v[i] = r.max(g).max(b) as f32 / 255.0;
        }
        mask
    }

    fn center_err(m: &Mask, s: f32) -> f32 {
        Self::ink_center_delta(m, s).map_or(f32::INFINITY, |(dx, dy)| dx.abs().max(dy.abs()))
    }

    fn ink_center_delta(m: &Mask, s: f32) -> Option<(f32, f32)> {
        let n = m.n;
        let (mut x0, mut x1, mut y0, mut y1) = (usize::MAX, 0usize, usize::MAX, 0usize);
        for y in 0..n {
            for x in 0..n {
                if m.v[y * n + x] < Self::INK_THRESHOLD {
                    continue;
                }
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
        }
        if x0 == usize::MAX {
            return None;
        }
        let cx = (x0 + x1 + 1) as f32 * 0.5;
        let cy = (y0 + y1 + 1) as f32 * 0.5;
        Some((s * 0.5 - cx, s * 0.5 - cy))
    }
}

/// 把当前状态渲染成全部变体并投送到共享内存。
#[cfg(windows)]
pub struct LangBarIconPublisher {
    renderer: IconRenderer,
    shm: wind_bridge::icon_shm_windows::IconShm,
    last: Option<IconSpec>,
}

#[cfg(windows)]
impl LangBarIconPublisher {
    pub fn new(suffix: &str) -> Result<Self, String> {
        let renderer = IconRenderer::new()?;
        let shm = wind_bridge::icon_shm_windows::IconShm::create(suffix)
            .map_err(|e| format!("创建图标共享内存失败: {e}"))?;
        Ok(Self {
            renderer,
            shm,
            last: None,
        })
    }

    pub fn publish(&mut self, spec: &IconSpec) -> Result<Option<u32>, String> {
        if self.last.as_ref() == Some(spec) {
            return Ok(None);
        }

        let table = wind_ipc::protocol::icon_variant_table();
        let mut bitmaps = Vec::with_capacity(table.len());
        for v in &table {
            let dark = v.theme == wind_ipc::protocol::ICON_THEME_DARK;
            bitmaps.push(self.renderer.render(v.size_px, dark, spec));
        }

        let seq = self
            .shm
            .publish(&bitmaps)
            .map_err(|e| format!("发布图标共享内存失败: {e}"))?;
        self.last = Some(spec.clone());
        Ok(Some(seq))
    }

    pub fn shm_name(&self) -> &str {
        self.shm.name()
    }
}

#[cfg(test)]
#[path = "langbar_icon_tests.rs"]
mod tests;
