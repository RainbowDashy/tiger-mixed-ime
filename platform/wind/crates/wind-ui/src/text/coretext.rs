//! 文本渲染后端（CoreText 实现，macOS）。
//!
//! 与 Windows 版 `text/dwrite.rs` 对外契约逐方法对齐：
//! 颜色 `[u8;4]` 是 `[R, G, B, A]`（与 palette/View 叶子色一致）；`buf` 是预乘 BGRA、
//! 已含背景、原地叠加绘制（CGBitmapContext 声明 BGRA 内存序，CoreGraphics 自行落位）。
//!
//! 管线：CTFont（按取整 px 缓存，可级联拆字字根字体）
//!      → 测量：CFAttributedString + CTLine::get_typographic_bounds
//!      → 绘制：CGBitmapContext 直接绑定调用方 BGRA 缓冲区（不拷贝），翻转 CTM 后 CTLine::draw。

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

use super::dwrite::{ColorRun, TextMetrics, TextStyle, utf16_runs};

// core-text 没有包 `CTRunDraw`（按字形子区间画一个 run）；框架本身已由 core-text 链接。
unsafe extern "C" {
    fn CTRunDraw(run: CTRunRef, context: *mut core_graphics::sys::CGContext, range: CFRange);
}

/// 主字体载入失败时的系统回退字体族。
const FALLBACK_FAMILY: &str = "Helvetica";

/// CJK 字体回退链：用户/主题指定的字体在 macOS 常不可解析（如 Windows 字体名
/// "Microsoft YaHei UI"），逐一尝试本机常见含 CJK 字形的字体，绝不退到纯拉丁字体，
/// 否则汉字渲染成方框 □。与 Go `forwarder_darwin.go` 的候选链一致。
const CJK_FALLBACK: &[&str] = &["PingFang SC", "Hiragino Sans GB", "STHeiti", "Songti SC"];

/// 字形级级联回退族链：base 字体缺字时按序解析。覆盖 UI 标记符号、CJK 备选、
/// 彩色 emoji（sbix）。拆字字根字体（PUA）若已加载则置于本链之前。
/// 与 Go `font_fallback_darwin.go` 的候选链一致——尤其 Apple Color Emoji 提供 emoji
/// 词库层候选的彩色位图字形（缺它则 emoji 渲染成方框/单色）。
const CASCADE_FALLBACK: &[&str] = &[
    "Apple Symbols",     // ✓ ▸ ◂ 等 UI 标记符号（换主字体后回归的符号靠它兜底）
    "PingFang SC",       // CJK 主力（base 已是它时 CoreText 自动去重）
    "Hiragino Sans GB",  // 冬青黑简
    "STHeiti",           // 华文黑体
    "Songti SC",         // 宋体
    "Apple Color Emoji", // emoji 彩色字形（sbix）
];

/// 内置回退链里本机确实装着的族名（保持原顺序）。
///
/// 不直接逐个 `CTFontCreateWithName` 探测：「按需下载」字体（Hiragino Sans GB / STHeiti）
/// 没装时 CoreText 会请求下载并同步等应答，无 GUI 会话时能阻塞十几分钟。先查家族名表
/// （不触发下载），没装的直接跳过。
/// 只用于内置常量链——用户配置的字体名可能是 PostScript 名，不在家族名表里，不能这样筛。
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

/// 文本渲染器（CoreText）。
pub struct TextRenderer {
    /// 字体族名
    family: String,
    /// 基准字号（family 固定）；可按调用传不同字号。
    font_size: f32,
    /// CTFont 缓存：按取整 px keyed，避免每次测量/绘制重建。
    fonts: RefCell<HashMap<u32, CTFont>>,
}

impl TextRenderer {
    /// 创建文本渲染器。
    pub fn new(font_family: &str, font_size: f32) -> Result<Self, String> {
        Ok(Self {
            family: font_family.to_string(),
            font_size,
            fonts: RefCell::new(HashMap::new()),
        })
    }

    pub fn base_size(&self) -> f32 {
        self.font_size
    }

    pub fn set_base_size(&mut self, size: f32) {
        self.font_size = size;
    }

    pub fn font_family(&self) -> &str {
        &self.family
    }

    pub fn default_weight(&self) -> i32 {
        0
    }

    pub fn set_font_family(&mut self, font_family: &str) {
        self.family = font_family.to_string();
        self.fonts.borrow_mut().clear();
    }

    pub fn family_exists(&self, family: &str) -> Option<bool> {
        let name = family.trim();
        if name.is_empty() {
            return None;
        }
        let names = font_collection::get_family_names();
        Some(
            names
                .iter()
                .any(|n| n.to_string().eq_ignore_ascii_case(name)),
        )
    }

    pub fn find_face(&self, _name: &str) -> Option<(String, i32)> {
        None
    }

    pub fn set_default_weight(&mut self, _weight: i32) {}

    /// 解析字体族为 CTFont（base 字体）：依次尝试指定族 → CJK 回退链 → Helvetica → Menlo。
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

    /// 给 base 字体注入字形级级联回退（kCTFontCascadeListAttribute）：符号 → CJK 备选 → 彩色 emoji。
    fn apply_cascade(&self, base: CTFont, pt: f64) -> CTFont {
        let mut descs: Vec<CTFontDescriptor> = Vec::new();
        for fam in installed_among(CASCADE_FALLBACK) {
            if let Ok(f) = core_text::font::new_from_name(fam, pt) {
                descs.push(f.copy_descriptor());
            }
        }
        if descs.is_empty() {
            return base;
        }
        let cascade = CFArray::from_CFTypes(&descs).into_untyped();
        let key_attr = unsafe { CFString::wrap_under_get_rule(kCTFontCascadeListAttribute) };
        let attrs = CFDictionary::from_CFType_pairs(&[(key_attr.as_CFType(), cascade.as_CFType())]);
        match base
            .copy_descriptor()
            .create_copy_with_attributes(attrs.into_untyped())
        {
            Ok(merged) => core_text::font::new_from_descriptor(&merged, pt),
            Err(_) => base,
        }
    }

    /// 取得（或创建）给定字号的 CTFont（按取整 px 缓存）。
    fn font_for(&self, size: f32) -> CTFont {
        let key = size.max(1.0).round() as u32;
        if let Some(f) = self.fonts.borrow().get(&key) {
            return f.clone();
        }
        let pt = key as f64;
        let base = Self::resolve_base(&self.family, pt);
        let font = self.apply_cascade(base, pt);
        self.fonts.borrow_mut().insert(key, font.clone());
        font
    }

    /// 带字体族覆盖的 CTFont 解析（styled 路径）。family=None 时走缓存的基准族；
    /// family=Some 时按覆盖族即时构建（不入缓存，覆盖族通常少量出现）。
    ///
    /// 方案声明 `[candidate] font_family` 时「少量出现」不再成立，每个候选叶子每次测量与绘制
    /// 都走这条不缓存的路；macOS 上真用起来时应加按 (族, 字号) 的缓存。
    ///
    /// weight 当前不合成粗体（涉及 symbolic traits，留待后续）。
    fn font_styled(&self, size: f32, _weight: i32, family: Option<&str>) -> CTFont {
        match family {
            None => self.font_for(size),
            Some(fam) => {
                let pt = size.max(1.0).round() as f64;
                let base = Self::resolve_base(fam, pt);
                self.apply_cascade(base, pt)
            }
        }
    }

    /// 基准字体的自然行高：ascent + descent + leading。
    ///
    /// 行高与基线都只看基准字体，不看 `CTLine` 的 typographic bounds（取行内最大的回退字体，
    /// 含 emoji 的行会更高、候选窗高度抖动）。与 dwrite 后端的 UNIFORM 行距是同一条约定，
    /// 两端必须一致。比基准字体高的字形按溢出画，不裁切。
    fn line_height(font: &CTFont) -> f64 {
        font.ascent() + font.descent() + font.leading()
    }

    /// 单行行高（像素）；字体度量取不到时回落 `size * 1.2`。多行排版逐行按它下移。
    fn lines_height(&self, size: f32, font: &CTFont) -> f32 {
        let h = Self::line_height(font) as f32;
        if h > 0.0 { h } else { size * 1.2 }
    }

    /// 按 `\n` 硬换行的多行测量（与 DirectWrite 的 NO_WRAP、Linux 后端同口径：不自动折行，
    /// 宽取最宽一行，高为行数 × 行高）。`line_width` 量单行宽。
    fn measure_lines(
        &self,
        text: &str,
        size: f32,
        line_width: impl Fn(&str) -> f32,
        font: &CTFont,
    ) -> TextMetrics {
        let lh = self.lines_height(size, font);
        let mut width = 0f32;
        let mut n = 0u32;
        for (_, l) in line_offsets(text) {
            n += 1;
            if !l.is_empty() {
                width = width.max(line_width(l));
            }
        }
        TextMetrics {
            width,
            height: lh * n as f32,
        }
    }

    /// 测量文本。镜像 dwrite 的 `TextRenderer::measure`。
    pub fn measure(&self, text: &str, ts: &TextStyle) -> TextMetrics {
        if text.is_empty() {
            return TextMetrics {
                width: 0.0,
                height: ts.size * 1.2,
            };
        }
        let font = self.font_styled(ts.size, ts.weight, ts.family);
        if text.contains('\n') {
            return self.measure_lines(text, ts.size, |l| self.measure(l, ts).width, &font);
        }
        let line = make_line(text, &font, None);
        let b = line.get_typographic_bounds();
        // 行高取基准字体自身的度量，理由见 `line_height`。
        let height = Self::line_height(&font) as f32;
        TextMetrics {
            width: b.width as f32,
            height: if height > 0.0 { height } else { ts.size * 1.2 },
        }
    }

    /// 绘制文本。镜像 dwrite 的 `TextRenderer::draw`。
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
        if text.is_empty() || buf_width == 0 || buf_height == 0 || ts.size <= 0.0 {
            return Ok(());
        }
        let w = buf_width as usize;
        let h = buf_height as usize;
        if buf.len() < w * h * 4 {
            return Err("buffer too small".into());
        }
        if text.contains('\n') {
            let lh = self.lines_height(ts.size, &self.font_styled(ts.size, ts.weight, ts.family));
            for (i, (_, l)) in line_offsets(text).enumerate() {
                self.draw(
                    buf,
                    buf_width,
                    buf_height,
                    x,
                    y + i as f32 * lh,
                    l,
                    ts,
                    color,
                )?;
            }
            return Ok(());
        }
        let font = self.font_styled(ts.size, ts.weight, ts.family);
        // color 为 [R,G,B,A]（与 palette/View 叶子色约定一致）；给 CGColor 真 R/G/B。
        let cg_color = CGColor::rgb(
            color[0] as f64 / 255.0,
            color[1] as f64 / 255.0,
            color[2] as f64 / 255.0,
            color[3] as f64 / 255.0,
        );
        let line = make_line(text, &font, Some(&cg_color));
        // 基线按基准字体的 ascent 放，与 `measure` 取的行高同一口径：行高不再跟着
        // 行内最高的回退字体走，基线也不能跟着走，否则 emoji 行里的汉字会整体下沉。
        let ascent = font.ascent();
        let space = CGColorSpace::create_device_rgb();
        let bitmap_info = kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little;
        {
            let ctx = CGContext::create_bitmap_context(
                Some(buf.as_mut_ptr() as *mut c_void),
                w,
                h,
                8,
                w * 4,
                &space,
                bitmap_info,
            );
            // 不翻转上下文：CGBitmapContext 默认 bottom-left 原点、CTLine 字形自然朝上；
            // translate(0,h)+scale(1,-1) 会让字形上下颠倒。缓冲是 top-down
            // （row0=顶，与 tiny-skia 框同向），故把基线的 top-down 坐标 y+ascent 换成 CG 的
            // bottom-left 坐标 h-(y+ascent)，文字即正立且落在正确行。
            ctx.set_text_position(x as f64, (h as f32 - (y + ascent as f32)) as f64);
            line.draw(&ctx);
            ctx.flush();
        }
        Ok(())
    }

    /// 分段着色绘制。镜像 dwrite 的 `TextRenderer::draw_runs`：`runs` 为空（或全被判为非法
    /// 区间）时就是 [`Self::draw`]。
    ///
    /// # 为什么不按区间设 `kCTForegroundColorAttributeName`
    ///
    /// 属性不同的区间会被 CoreText 切成不同的 CTRun，跨边界的字距与连字可能因此变化——带色
    /// line 的宽度就不再等于 [`Self::measure`] 量出的宽度，布局与绘制对不上。
    ///
    /// 做法是整形只做一次：整串设 `kCTForegroundColorFromContextAttributeName`（字色取
    /// 上下文填充色），这个 line 除此之外与测量用的完全同构；绘制时逐个 CTRun，用
    /// `string_indices` 把颜色区间换算成字形子区间，逐段换填充色再 `CTRunDraw`。字形位置
    /// 来自同一次整形，度量一致由构造保证。CoreGraphics 原生处理填充色的 alpha，无需像
    /// DirectWrite 那样按 alpha 分组。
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
        if text.contains('\n') {
            let lh = self.lines_height(ts.size, &self.font_styled(ts.size, ts.weight, ts.family));
            for (i, (off, l)) in line_offsets(text).enumerate() {
                let sub = ColorRun::slice(runs, off, off + l.len());
                self.draw_runs(
                    buf,
                    buf_width,
                    buf_height,
                    x,
                    y + i as f32 * lh,
                    l,
                    ts,
                    color,
                    &sub,
                )?;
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
        let w = buf_width as usize;
        let h = buf_height as usize;
        if buf.len() < w * h * 4 {
            return Err("buffer too small".into());
        }
        let font = self.font_styled(ts.size, ts.weight, ts.family);
        let line = make_context_colored_line(text, &font);
        // 某个 UTF-16 下标的颜色：区间重叠时后者覆盖前者，与 DirectWrite 侧
        // 「后设的 SetDrawingEffect 覆盖先设的」一致。
        let color_at = |i: isize| -> [u8; 4] {
            spans
                .iter()
                .rev()
                .find(|(s, l, _)| i >= *s as isize && i < (*s + *l) as isize)
                .map_or(color, |r| r.2)
        };
        let ascent = font.ascent();
        let space = CGColorSpace::create_device_rgb();
        let bitmap_info = kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little;
        {
            let ctx = CGContext::create_bitmap_context(
                Some(buf.as_mut_ptr() as *mut c_void),
                w,
                h,
                8,
                w * 4,
                &space,
                bitmap_info,
            );
            // 定位与 `draw` 同一口径；各 run 的字形位置相对于这个行原点。
            ctx.set_text_position(x as f64, (h as f32 - (y + ascent as f32)) as f64);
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
                        CTRunDraw(
                            run.as_concrete_TypeRef(),
                            ctx.as_ptr(),
                            CFRange::init(g as isize, (e - g) as isize),
                        );
                    }
                    g = e;
                }
            }
            ctx.flush();
        }
        Ok(())
    }

    /// 测量文本尺寸（用基准字号）。
    pub fn measure_text(&self, text: &str) -> TextMetrics {
        self.measure_text_sized(text, self.font_size)
    }

    /// 测量文本尺寸（指定字号；宽为排版宽度，高为 ascent+descent+leading）。
    pub fn measure_text_sized(&self, text: &str, size: f32) -> TextMetrics {
        if text.is_empty() {
            return TextMetrics {
                width: 0.0,
                height: size * 1.2,
            };
        }
        let font = self.font_for(size);
        if text.contains('\n') {
            return self.measure_lines(
                text,
                size,
                |l| self.measure_text_sized(l, size).width,
                &font,
            );
        }
        let line = make_line(text, &font, None);
        let b = line.get_typographic_bounds();
        let height = Self::line_height(&font) as f32;
        TextMetrics {
            width: b.width as f32,
            height: if height > 0.0 { height } else { size * 1.2 },
        }
    }

    /// 绘制文本（用基准字号）。
    #[allow(clippy::too_many_arguments)]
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
        self.draw_text_sized(
            buf,
            buf_width,
            buf_height,
            x,
            y,
            text,
            self.font_size,
            color,
        )
    }

    /// 绘制文本（指定字号）到预乘 BGRA 缓冲区（已含背景，原地叠加）。
    ///
    /// - `buf`: 目标 BGRA 缓冲区（已含背景，预乘 alpha）
    /// - `x`/`y`: 文本左上角（像素坐标，顶端向下）
    /// - `color`: 文本颜色 `[B, G, R, A]`
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text_sized(
        &self,
        buf: &mut [u8],
        buf_width: u32,
        buf_height: u32,
        x: f32,
        y: f32,
        text: &str,
        size: f32,
        color: [u8; 4],
    ) -> Result<(), String> {
        if text.is_empty() || buf_width == 0 || buf_height == 0 || size <= 0.0 {
            return Ok(());
        }
        let w = buf_width as usize;
        let h = buf_height as usize;
        if buf.len() < w * h * 4 {
            return Err("buffer too small".into());
        }

        if text.contains('\n') {
            let lh = self.lines_height(size, &self.font_for(size));
            for (i, (_, l)) in line_offsets(text).enumerate() {
                self.draw_text_sized(
                    buf,
                    buf_width,
                    buf_height,
                    x,
                    y + i as f32 * lh,
                    l,
                    size,
                    color,
                )?;
            }
            return Ok(());
        }
        let font = self.font_for(size);
        // 文本前景色：入参 color 为 [R,G,B,A]（与 palette/View 叶子色约定一致，非 BGRA）。
        // CGBitmapContext 声明为 BGRA 内存序，CoreGraphics 据 bitmapInfo 自行落位，故这里给真 R/G/B。
        let cg_color = CGColor::rgb(
            color[0] as f64 / 255.0,
            color[1] as f64 / 255.0,
            color[2] as f64 / 255.0,
            color[3] as f64 / 255.0,
        );
        let line = make_line(text, &font, Some(&cg_color));

        // 基线按基准字体的 ascent 放，理由见 `draw`。
        let ascent = font.ascent();

        // CGBitmapContext 直接绑定调用方 buf（不拷贝）。
        // kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little ⇒ 内存序 BGRA、预乘。
        let space = CGColorSpace::create_device_rgb();
        let bitmap_info = kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little;
        {
            let ctx = CGContext::create_bitmap_context(
                Some(buf.as_mut_ptr() as *mut c_void),
                w,
                h,
                8,
                w * 4,
                &space,
                bitmap_info,
            );
            // CoreText 坐标系原点在左下、Y 向上；翻转使其与顶端向下的像素缓冲一致。
            ctx.translate(0.0, h as f64);
            ctx.scale(1.0, -1.0);
            // 基线 Y：文本顶部在 y，基线下移 ascent；再换算到翻转后坐标系。
            ctx.set_text_position(x as f64, (h as f32 - (y + ascent as f32)) as f64);
            line.draw(&ctx);
            ctx.flush();
            // ctx 在此 drop，释放对 buf 的裸指针借用。
        }
        Ok(())
    }
}

/// 按 `\n` 拆行，附带每行在原文里的字节起点（着色区间按它切分）。
fn line_offsets(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut off = 0usize;
    text.split('\n').map(move |l| {
        let at = off;
        off += l.len() + 1;
        (at, l)
    })
}

/// 用给定字体（可选前景色）构造单行 CTLine。
fn make_line(text: &str, font: &CTFont, color: Option<&CGColor>) -> CTLine {
    let mut attr = CFMutableAttributedString::new();
    let cf_text = CFString::new(text);
    let full = CFRange::init(0, 0);
    attr.replace_str(&cf_text, full);
    let range = CFRange::init(0, attr.char_len());
    unsafe {
        attr.set_attribute(range, kCTFontAttributeName, font);
        if let Some(c) = color {
            attr.set_attribute(range, kCTForegroundColorAttributeName, c);
        }
    }
    CTLine::new_with_attributed_string(attr.as_concrete_TypeRef())
}

/// `[R, G, B, A]` → CGColor（设备 RGB，与 `draw` 同一色彩空间）。
fn cg_rgba(c: [u8; 4]) -> CGColor {
    CGColor::rgb(
        c[0] as f64 / 255.0,
        c[1] as f64 / 255.0,
        c[2] as f64 / 255.0,
        c[3] as f64 / 255.0,
    )
}

/// 字色取上下文填充色的单行 CTLine（[`TextRenderer::draw_runs`] 用）。
///
/// 除 `kCTForegroundColorFromContextAttributeName` 外与 `make_line(text, font, None)`
/// （测量用）同构，且该属性整串统一，不切分 CTRun。
fn make_context_colored_line(text: &str, font: &CTFont) -> CTLine {
    let mut attr = CFMutableAttributedString::new();
    attr.replace_str(&CFString::new(text), CFRange::init(0, 0));
    let range = CFRange::init(0, attr.char_len());
    unsafe {
        attr.set_attribute(range, kCTFontAttributeName, font);
        attr.set_attribute(
            range,
            kCTForegroundColorFromContextAttributeName,
            &CFBoolean::true_value(),
        );
    }
    CTLine::new_with_attributed_string(attr.as_concrete_TypeRef())
}

#[cfg(test)]
#[path = "coretext_tests.rs"]
mod tests;
