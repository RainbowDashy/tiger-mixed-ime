//! 文本渲染后端（CoreText 实现，macOS）。

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;

use core_foundation::array::CFArray;
use core_foundation::attributed_string::CFMutableAttributedString;
use core_foundation::base::{CFRange, TCFType};
use core_foundation::boolean::CFBoolean;
use core_foundation::dictionary::CFDictionary;
use core_foundation::string::CFString;

use core_graphics::base::{kCGBitmapByteOrder32Little, kCGImageAlphaPremultipliedFirst};
use core_graphics::color::CGColor;
use core_graphics::color_space::CGColorSpace;
use core_graphics::context::CGContext;

use core_text::font::CTFont;
use core_text::font_collection;
use core_text::font_descriptor::{CTFontDescriptor, kCTFontCascadeListAttribute};
use core_text::line::CTLine;
use core_text::run::CTRunRef;
use core_text::string_attributes::{
    kCTFontAttributeName, kCTForegroundColorAttributeName,
    kCTForegroundColorFromContextAttributeName,
};
use foreign_types::ForeignType;

use super::{ColorRun, PlatformTextEngine, TextMetrics, TextStyle, utf16_runs};

unsafe extern "C" {
    fn CTRunDraw(run: CTRunRef, context: *mut core_graphics::sys::CGContext, range: CFRange);
}

const FALLBACK_FAMILY: &str = "Helvetica";
const CJK_FALLBACK: &[&str] = &["PingFang SC", "Hiragino Sans GB", "STHeiti", "Songti SC"];
const CASCADE_FALLBACK: &[&str] = &[
    "Apple Symbols",
    "PingFang SC",
    "Hiragino Sans GB",
    "STHeiti",
    "Songti SC",
    "Apple Color Emoji",
];

/// 内置回退链里本机确实装着的族名（避免触发按需下载字体阻塞）。
fn installed_among(cands: &[&'static str]) -> Vec<&'static str> {
    let names: Vec<String> = font_collection::get_family_names()
        .iter()
        .map(|n| n.to_string().to_lowercase())
        .collect();
    cands
        .iter()
        .copied()
        .filter(|c| names.iter().any(|n| *n == c.to_lowercase()))
        .collect()
}

pub struct CoreTextEngine {
    family: String,
    font_size: f32,
    fonts: RefCell<HashMap<u32, CTFont>>,
}

impl CoreTextEngine {
    fn resolve_base(family: &str, pt: f64) -> CTFont {
        if let Ok(f) = core_text::font::new_from_name(family, pt) {
            return f;
        }
        for cand in installed_among(CJK_FALLBACK) {
            if let Ok(f) = core_text::font::new_from_name(cand, pt) {
                return f;
            }
        }
        core_text::font::new_from_name(FALLBACK_FAMILY, pt)
            .unwrap_or_else(|_| core_text::font::new_from_name("Menlo", pt).unwrap())
    }

    fn apply_cascade(&self, base: CTFont, pt: f64) -> CTFont {
        let descs: Vec<CTFontDescriptor> = installed_among(CASCADE_FALLBACK)
            .into_iter()
            .filter_map(|fam| core_text::font::new_from_name(fam, pt).ok().map(|f| f.copy_descriptor()))
            .collect();
        if descs.is_empty() {
            return base;
        }
        let cascade = CFArray::from_CFTypes(&descs).into_untyped();
        let key_attr = unsafe { CFString::wrap_under_get_rule(kCTFontCascadeListAttribute) };
        let attrs = CFDictionary::from_CFType_pairs(&[(key_attr.as_CFType(), cascade.as_CFType())]);
        base.copy_descriptor()
            .create_copy_with_attributes(attrs.into_untyped())
            .map_or(base, |merged| core_text::font::new_from_descriptor(&merged, pt))
    }

    fn font_for(&self, size: f32) -> CTFont {
        let key = size.max(1.0).round() as u32;
        if let Some(f) = self.fonts.borrow().get(&key) {
            return f.clone();
        }
        let pt = key as f64;
        let font = self.apply_cascade(Self::resolve_base(&self.family, pt), pt);
        self.fonts.borrow_mut().insert(key, font.clone());
        font
    }

    fn font_styled(&self, size: f32, _weight: i32, family: Option<&str>) -> CTFont {
        match family {
            None => self.font_for(size),
            Some(fam) => {
                let pt = size.max(1.0).round() as f64;
                self.apply_cascade(Self::resolve_base(fam, pt), pt)
            }
        }
    }

    fn lines_height(size: f32, font: &CTFont) -> f32 {
        let h = (font.ascent() + font.descent() + font.leading()) as f32;
        if h > 0.0 { h } else { size * 1.2 }
    }
}

impl PlatformTextEngine for CoreTextEngine {
    fn new(font_family: &str, font_size: f32) -> Result<Self, String> {
        Ok(Self { family: font_family.to_string(), font_size, fonts: RefCell::new(HashMap::new()) })
    }

    fn base_size(&self) -> f32 { self.font_size }
    fn set_base_size(&mut self, size: f32) { self.font_size = size; }

    fn set_font_family(&mut self, font_family: &str) {
        self.family = font_family.to_string();
        self.fonts.borrow_mut().clear();
    }

    fn family_exists(&self, family: &str) -> Option<bool> {
        let name = family.trim();
        if name.is_empty() {
            return None;
        }
        Some(font_collection::get_family_names().iter().any(|n| n.to_string().eq_ignore_ascii_case(name)))
    }

    fn measure(&self, text: &str, ts: &TextStyle) -> TextMetrics {
        if text.is_empty() {
            return TextMetrics { width: 0.0, height: ts.size * 1.2 };
        }
        let font = self.font_styled(ts.size, ts.weight, ts.family);
        let lh = Self::lines_height(ts.size, &font);
        if text.contains('\n') {
            let (mut width, mut n) = (0f32, 0u32);
            for (_, l) in line_offsets(text) {
                n += 1;
                if !l.is_empty() {
                    width = width.max(self.measure(l, ts).width);
                }
            }
            return TextMetrics { width, height: lh * n as f32 };
        }
        TextMetrics { width: make_line(text, &font, None).get_typographic_bounds().width as f32, height: lh }
    }

    fn draw(&self, buf: &mut [u8], buf_width: u32, buf_height: u32, x: f32, y: f32, text: &str, ts: &TextStyle, color: [u8; 4]) -> Result<(), String> {
        if text.is_empty() || buf_width == 0 || buf_height == 0 || ts.size <= 0.0 {
            return Ok(());
        }
        if text.contains('\n') {
            let lh = Self::lines_height(ts.size, &self.font_styled(ts.size, ts.weight, ts.family));
            for (i, (_, l)) in line_offsets(text).enumerate() {
                self.draw(buf, buf_width, buf_height, x, y + i as f32 * lh, l, ts, color)?;
            }
            return Ok(());
        }
        let font = self.font_styled(ts.size, ts.weight, ts.family);
        let cg_color = cg_rgba(color);
        let line = make_line(text, &font, Some(&cg_color));
        with_bitmap_ctx(buf, buf_width, buf_height, x, y, font.ascent(), |ctx| line.draw(ctx))
    }

    fn draw_runs(&self, buf: &mut [u8], buf_width: u32, buf_height: u32, x: f32, y: f32, text: &str, ts: &TextStyle, color: [u8; 4], runs: &[ColorRun]) -> Result<(), String> {
        if text.contains('\n') {
            let lh = Self::lines_height(ts.size, &self.font_styled(ts.size, ts.weight, ts.family));
            for (i, (off, l)) in line_offsets(text).enumerate() {
                let sub = ColorRun::slice(runs, off, off + l.len());
                self.draw_runs(buf, buf_width, buf_height, x, y + i as f32 * lh, l, ts, color, &sub)?;
            }
            return Ok(());
        }
        let spans = utf16_runs(text, runs);
        if spans.is_empty() {
            return self.draw(buf, buf_width, buf_height, x, y, text, ts, color);
        }
        if buf_width == 0 || buf_height == 0 || ts.size <= 0.0 {
            return Ok(());
        }
        let font = self.font_styled(ts.size, ts.weight, ts.family);
        let line = make_context_colored_line(text, &font);
        let color_at = |i: isize| -> [u8; 4] {
            spans
                .iter()
                .rev()
                .find(|(s, l, _)| i >= *s as isize && i < (*s + *l) as isize)
                .map_or(color, |r| r.2)
        };
        with_bitmap_ctx(buf, buf_width, buf_height, x, y, font.ascent(), |ctx| {
            for run in line.glyph_runs().iter() {
                let idx = run.string_indices();
                let mut g = 0usize;
                while g < idx.len() {
                    let c = color_at(idx[g]);
                    let mut e = g + 1;
                    while e < idx.len() && color_at(idx[e]) == c {
                        e += 1;
                    }
                    ctx.set_fill_color(&cg_rgba(c));
                    unsafe {
                        CTRunDraw(run.as_concrete_TypeRef(), ctx.as_ptr(), CFRange::init(g as isize, (e - g) as isize));
                    }
                    g = e;
                }
            }
        })
    }
}

fn with_bitmap_ctx(buf: &mut [u8], buf_width: u32, buf_height: u32, x: f32, y: f32, ascent: f64, f: impl FnOnce(&CGContext)) -> Result<(), String> {
    let (w, h) = (buf_width as usize, buf_height as usize);
    if buf.len() < w * h * 4 {
        return Err("buffer too small".into());
    }
    let space = CGColorSpace::create_device_rgb();
    let info = kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little;
    let ctx = CGContext::create_bitmap_context(Some(buf.as_mut_ptr() as *mut c_void), w, h, 8, w * 4, &space, info);
    ctx.set_text_position(x as f64, (h as f32 - (y + ascent as f32)) as f64);
    f(&ctx);
    ctx.flush();
    Ok(())
}

fn line_offsets(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut off = 0usize;
    text.split('\n').map(move |l| {
        let at = off;
        off += l.len() + 1;
        (at, l)
    })
}

fn cg_rgba(c: [u8; 4]) -> CGColor {
    CGColor::rgb(c[0] as f64 / 255.0, c[1] as f64 / 255.0, c[2] as f64 / 255.0, c[3] as f64 / 255.0)
}

fn make_line(text: &str, font: &CTFont, color: Option<&CGColor>) -> CTLine {
    let mut attr = CFMutableAttributedString::new();
    attr.replace_str(&CFString::new(text), CFRange::init(0, 0));
    let range = CFRange::init(0, attr.char_len());
    unsafe {
        attr.set_attribute(range, kCTFontAttributeName, font);
        if let Some(c) = color {
            attr.set_attribute(range, kCTForegroundColorAttributeName, c);
        }
    }
    CTLine::new_with_attributed_string(attr.as_concrete_TypeRef())
}

fn make_context_colored_line(text: &str, font: &CTFont) -> CTLine {
    let mut attr = CFMutableAttributedString::new();
    attr.replace_str(&CFString::new(text), CFRange::init(0, 0));
    let range = CFRange::init(0, attr.char_len());
    unsafe {
        attr.set_attribute(range, kCTFontAttributeName, font);
        attr.set_attribute(range, kCTForegroundColorFromContextAttributeName, &CFBoolean::true_value());
    }
    CTLine::new_with_attributed_string(attr.as_concrete_TypeRef())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::TextRenderer;

    #[test]
    fn measure_draw_and_family_queries() {
        let r = TextRenderer::new("PingFang SC", 16.0).unwrap();
        let m1 = r.measure_text("中文");
        assert!(m1.width > 0.0 && m1.height > 0.0 && r.measure_text_sized("中文", 32.0).width > m1.width);
        let empty = r.measure_text_sized("", 20.0);
        assert!(empty.width == 0.0 && (empty.height - 24.0).abs() < 0.01);

        let mut buf = vec![0u8; 64 * 32 * 4];
        r.draw_text(&mut buf, 64, 32, 2.0, 2.0, "中", [0, 0, 0, 255]).unwrap();
        assert!(buf.iter().any(|&b| b != 0));

        assert_eq!(installed_among(&["不存在 ZZZ", FALLBACK_FAMILY, "不存在 YYY"]), vec![FALLBACK_FAMILY]);
        assert!(installed_among(&[]).is_empty());
        let rf = TextRenderer::new(FALLBACK_FAMILY, 16.0).unwrap();
        assert_eq!(rf.family_exists(FALLBACK_FAMILY), Some(true));
        assert_eq!(rf.family_exists("这个字族并不存在 ZZZ"), Some(false));
        assert_eq!(rf.family_exists("   "), None);
        assert_eq!(rf.family_exists(&FALLBACK_FAMILY.to_lowercase()), Some(true));
    }

    #[test]
    fn colored_runs_preserve_width_parity_and_hues() {
        let r = TextRenderer::new("Helvetica", 16.0).unwrap();
        for text in ["office", "AVATAR", "fi AV 你好", "WAVE fifty"] {
            let font = r.0.font_for(16.0);
            let plain = make_line(text, &font, None).get_typographic_bounds().width;
            let colored = make_context_colored_line(text, &font).get_typographic_bounds().width;
            assert_eq!(plain, colored);
            assert_eq!(r.measure(text, &TextStyle::new(16.0)).width, colored as f32);
        }

        let r24 = TextRenderer::new("Helvetica", 24.0).unwrap();
        let (w, h, ts, text, black) = (240u32, 48u32, TextStyle::new(24.0), "ab 你好 😀 cd", [0, 0, 0, 255]);
        let bg = [255u8; 4].repeat((w * h) as usize);
        let (mut plain, mut colored) = (bg.clone(), bg.clone());
        r24.draw(&mut plain, w, h, 4.5, 6.0, text, &ts, black).unwrap();
        let runs: Vec<ColorRun> = [(0usize, 2usize), (3, 9), (15, text.len())]
            .iter()
            .map(|&(s, e)| ColorRun { start: s as u32, end: e as u32, rgba: black })
            .collect();
        r24.draw_runs(&mut colored, w, h, 4.5, 6.0, text, &ts, black, &runs).unwrap();
        let (mut diff, mut max_d) = (0usize, 0i32);
        for i in 0..(w * h) as usize {
            let (p, c) = (&plain[i * 4..i * 4 + 4], &colored[i * 4..i * 4 + 4]);
            if p != c {
                diff += 1;
                for k in 0..4 { max_d = max_d.max((p[k] as i32 - c[k] as i32).abs()); }
            }
        }
        assert!(plain != bg && diff * 10 <= (w * h) as usize && max_d <= 160);

        let r32 = TextRenderer::new("Helvetica", 32.0).unwrap();
        let (cw, ch, ts32) = (200u32, 60u32, TextStyle::new(32.0));
        let split = 4.0 + r32.measure("ab", &ts32).width;
        let bg32 = [255u8; 4].repeat((cw * ch) as usize);
        let mut buf32 = bg32.clone();
        r32.draw_runs(&mut buf32, cw, ch, 4.0, 4.0, "abcd", &ts32, black, &[
            ColorRun { start: 0, end: 2, rgba: [220, 0, 0, 255] },
            ColorRun { start: 2, end: 4, rgba: [0, 0, 220, 255] },
        ]).unwrap();
        let (mut left, mut right) = ((0, 0), (0, 0));
        for i in 0..(cw * ch) as usize {
            if buf32[i * 4..i * 4 + 4] == bg32[i * 4..i * 4 + 4] { continue; }
            let (b, red) = (buf32[i * 4] as i32, buf32[i * 4 + 2] as i32);
            let side = if ((i as u32 % cw) as f32) < split { &mut left } else { &mut right };
            if red > b + 30 { side.0 += 1; } else if b > red + 30 { side.1 += 1; }
        }
        assert!(left.0 > 20 && left.0 > left.1 * 4 && right.1 > 20 && right.1 > right.0 * 4);
    }

    #[test]
    fn newline_layout_and_sliced_color_runs() {
        let r = TextRenderer::new("PingFang SC", 16.0).unwrap();
        let ts = TextStyle::new(16.0);
        let one = r.measure("你好世界啊", &ts);
        let two = r.measure("你好世界啊\n你", &ts);
        let three = r.measure("你好世界啊\n你\n", &ts);
        assert!((two.height - one.height * 2.0).abs() < 0.5 && (three.height - one.height * 3.0).abs() < 0.5 && (two.width - one.width).abs() < 0.5);

        let lh = r.measure("A", &ts).height;
        let (w, h) = (96u32, (lh * 2.0).ceil() as u32 + 8);
        let mut buf = vec![0u8; (w * h * 4) as usize];
        r.draw_runs(&mut buf, w, h, 4.0, 2.0, "红\n蓝", &ts, [0, 0, 0, 255], &[
            ColorRun { start: 0, end: 3, rgba: [255, 0, 0, 255] },
            ColorRun { start: 4, end: 7, rgba: [0, 0, 255, 255] },
        ]).unwrap();
        let (mut top, mut bot) = ((0, 0), (0, 0));
        for i in 0..(w * h) as usize {
            if buf[i * 4 + 3] == 0 { continue; }
            let (b, red) = (buf[i * 4] as i32, buf[i * 4 + 2] as i32);
            let side = if ((i as u32 / w) as f32) < 2.0 + lh { &mut top } else { &mut bot };
            if red > b + 30 { side.0 += 1; } else if b > red + 30 { side.1 += 1; }
        }
        assert!(top.0 > 10 && top.1 == 0 && bot.1 > 10 && bot.0 == 0);
    }
}
