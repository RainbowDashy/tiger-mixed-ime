//! 文本渲染后端（DirectWrite 实现）
//!
//! Modified 2026-12-14 for tiger-mixed-ime: qualify `crate::text::font_name` imports
//! inside `dwrite::platform` / mock submodules for clean Windows compilation.
//!
//! 管线：IDWriteFactory → IDWriteTextFormat/IDWriteTextLayout（测量）
//!      → IDWriteGdiInterop::CreateBitmapRenderTarget（内存 DC 上的 32bpp 顶端向下 DIB）
//!      → 自定义 IDWriteTextRenderer 回调里调 IDWriteBitmapRenderTarget::DrawGlyphRun
//!      → 预乘 alpha 选择性回写到调用方 BGRA 缓冲区。
//!
//! 透明度：先把目标缓冲区按不透明复制进 DIB（GDI 只对不透明背景做抗锯齿混合），渲染后
//! 逐像素对比——RGB 未变是背景，保留原 alpha；变了是文字像素，按窗口原 alpha 预乘。

// 平台无关的文字公共类型在 wind-scene，原路径再导出（调用方不改）。
#[cfg_attr(not(windows), allow(unused_imports))]
pub(crate) use wind_scene::text::measure_key;
pub(crate) use wind_scene::text::utf16_runs;
pub use wind_scene::text::{ColorRun, TextBackend, TextMetrics, TextStyle};

/// 测量缓存容量上限；超过即整体清空。
///
/// 不做 LRU：候选窗每帧的文本高度重复，命中率本就极高；整体清空的最坏情况是一帧全 miss。
#[cfg_attr(not(windows), allow(dead_code))]
const MEASURE_CACHE_CAP: usize = 4096;

#[cfg(windows)]
pub use imp::TextRenderer;

/// Windows 实现（DirectWrite）。非 Windows 平台见文件末尾的 mock。
#[cfg(windows)]
mod imp {
    use super::{ColorRun, MEASURE_CACHE_CAP, TextMetrics, TextStyle, measure_key};
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::ffi::c_void;

    use windows::Win32::Foundation::{BOOL, COLORREF, DWRITE_E_NOCOLOR, FALSE};
    use windows::Win32::Graphics::DirectWrite::*;
    use windows::Win32::Graphics::Gdi::{DIBSECTION, GetCurrentObject, GetObjectW, OBJ_BITMAP};
    use windows::core::{Interface, PCWSTR, implement};

    /// 渲染表面：尺寸绑定的位图渲染目标 + 其专属字形渲染器回调对象。
    struct Surface {
        target: IDWriteBitmapRenderTarget,
        renderer: IDWriteTextRenderer,
        width: u32,
        height: u32,
    }

    /// 读一个 `IDWriteLocalizedStrings` 的全部 `(locale, 名字)`。
    fn localized(strings: &IDWriteLocalizedStrings) -> Vec<(String, String)> {
        let mut out = Vec::new();
        unsafe {
            for i in 0..strings.GetCount() {
                let loc = strings.GetLocaleNameLength(i).ok().and_then(|len| {
                    let mut buf = vec![0u16; len as usize + 1];
                    strings
                        .GetLocaleName(i, &mut buf)
                        .ok()
                        .map(|_| String::from_utf16_lossy(&buf[..len as usize]))
                });
                let name = strings.GetStringLength(i).ok().and_then(|len| {
                    let mut buf = vec![0u16; len as usize + 1];
                    strings
                        .GetString(i, &mut buf)
                        .ok()
                        .map(|_| String::from_utf16_lossy(&buf[..len as usize]))
                });
                if let (Some(l), Some(n)) = (loc, name) {
                    out.push((l, n));
                }
            }
        }
        out
    }

    /// 读字体的某项信息串（全名 / GDI family 名等），没有就是空表。
    fn informational(
        font: &IDWriteFont,
        id: DWRITE_INFORMATIONAL_STRING_ID,
    ) -> Vec<(String, String)> {
        unsafe {
            let mut strings: Option<IDWriteLocalizedStrings> = None;
            let mut exists = BOOL(0);
            if font
                .GetInformationalStrings(id, &mut strings, &mut exists)
                .is_err()
                || !exists.as_bool()
            {
                return Vec::new();
            }
            strings.map(|s| localized(&s)).unwrap_or_default()
        }
    }

    /// 文本渲染器
    pub struct TextRenderer {
        /// 字体族（宽字符，含结尾 0）
        family: Vec<u16>,
        /// 语言区域（宽字符，含结尾 0）
        locale: Vec<u16>,
        /// 基准字号（family 固定）；可按调用传不同字号（序号/注释相对偏移）。
        font_size: f32,
        factory: IDWriteFactory,
        /// 彩色字形拆层接口（Win8.1+）；取不到则退化为单色渲染。
        factory2: Option<IDWriteFactory2>,
        gdi_interop: IDWriteGdiInterop,
        params: IDWriteRenderingParams,
        /// 文本格式缓存：按字号（取整 px）keyed，避免每帧重建 COM 对象。
        formats: RefCell<HashMap<u32, IDWriteTextFormat>>,
        /// 文本测量缓存（键见 `measure_key`）：避免每帧重建 `IDWriteTextLayout`。
        ///
        /// 盒模型对同一段文本会测两到三次（measure、paint 算对齐、caret 前半段），
        /// 没有这层缓存时每次都是一个新 COM 对象加一次完整排版。
        measure_cache: RefCell<HashMap<u64, TextMetrics>>,
        /// 当前位图渲染表面（按需重建）
        surface: RefCell<Option<Surface>>,
        /// 基准字族在各字号/字重下的自然 (行高, 基线)，供 [`Self::line_height_for`] 钉 UNIFORM
        /// 行距用。键 = (字号取整, 字重, base family)。
        line_heights: RefCell<HashMap<LineProbeKey, (f32, f32)>>,
        /// 全局默认字重；0 = 常规 400。
        default_weight: i32,
        /// 测试开关：让 [`Self::effect_key`] 恒错位（见其文档）。
        #[cfg(test)]
        pub(crate) break_effect_lookup: std::cell::Cell<bool>,
    }

    /// [`TextRenderer::line_heights`] 的键：(字号取整, 字重, base family)。
    type LineProbeKey = (u32, i32, String);

    impl TextRenderer {
        /// 创建文本渲染器
        pub fn new(font_family: &str, font_size: f32) -> Result<Self, String> {
            unsafe {
                let factory: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)
                    .map_err(|e| format!("DWriteCreateFactory: {e}"))?;
                let gdi_interop = factory
                    .GetGdiInterop()
                    .map_err(|e| format!("GetGdiInterop: {e}"))?;
                let params = factory
                    .CreateRenderingParams()
                    .map_err(|e| format!("CreateRenderingParams: {e}"))?;
                let factory2: Option<IDWriteFactory2> = factory.cast().ok();

                let family: Vec<u16> = font_family
                    .encode_utf16()
                    .chain(std::iter::once(0))
                    .collect();
                let locale: Vec<u16> = "zh-cn".encode_utf16().chain(std::iter::once(0)).collect();

                Ok(Self {
                    family,
                    locale,
                    font_size,
                    factory,
                    factory2,
                    gdi_interop,
                    params,
                    formats: RefCell::new(HashMap::new()),
                    measure_cache: RefCell::new(HashMap::new()),
                    line_heights: RefCell::new(HashMap::new()),
                    surface: RefCell::new(None),
                    default_weight: 0,
                    #[cfg(test)]
                    break_effect_lookup: std::cell::Cell::new(false),
                })
            }
        }

        /// 基准字号（View 叶子未显式指定字号时回退）。
        pub fn base_size(&self) -> f32 {
            self.font_size
        }

        /// 仅测试可见：当前测量缓存条目数。
        #[cfg(test)]
        pub fn measure_cache_len(&self) -> usize {
            self.measure_cache.borrow().len()
        }

        /// 更新基准字号（DPI 动态变化时调用）。
        pub fn set_base_size(&mut self, size: f32) {
            self.font_size = size;
        }

        /// 切换字体族。清空按字号缓存的 TextFormat 与测量缓存。
        pub fn set_font_family(&mut self, font_family: &str) {
            self.family = font_family
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();
            self.formats.borrow_mut().clear();
            self.measure_cache.borrow_mut().clear();
            self.line_heights.borrow_mut().clear();
        }

        /// 系统字体集里有没有这个字族名。`None` = 查不了（拿不到字体集），
        /// `Some(false)` = 系统里确实没有。
        ///
        /// `SetFontFamilyName` 对不存在的字族不报错、静默回落，这里给设置字体时补一个信号。
        /// 只在配置变更时调，别放进 `create_layout`（每帧每个文本叶子都走一遍）。
        pub fn family_exists(&self, family: &str) -> Option<bool> {
            let name = family.trim();
            if name.is_empty() {
                return None;
            }
            unsafe {
                let mut collection: Option<IDWriteFontCollection> = None;
                self.factory
                    .GetSystemFontCollection(&mut collection, false)
                    .ok()?;
                let collection = collection?;
                let w: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
                let mut index = 0u32;
                let mut exists = BOOL(0);
                collection
                    .FindFamilyName(PCWSTR(w.as_ptr()), &mut index, &mut exists)
                    .ok()?;
                Some(exists.as_bool())
            }
        }

        /// 按字体 face 的名字（GDI family 名 / 全名）在系统字体集里找，返回它所属的
        /// DirectWrite family 名（本地化名，zh-cn 优先）与该 face 的字重。
        ///
        /// 给存量配置里的旧 GDI face name 兜底：剥字重词就能解析的走不到这里（见
        /// `font_resolve::resolve_font_name`），这里接字重词表之外的写法与 family 名和 GDI 名不同的字体。
        /// 不用 `CreateFontFromLOGFONT`：它对查不到的名字做模糊匹配，且 `lfFaceName` 只有 31 字符。
        ///
        /// 全量遍历系统字体集（几千个 face），只在确认不是 family 名时调，调用方按名字缓存。
        pub fn find_face(&self, name: &str) -> Option<(String, i32)> {
            use crate::text::font_name::{font_name_eq, pick_localized_name};
            let name = name.trim();
            if name.is_empty() {
                return None;
            }
            unsafe {
                let mut collection: Option<IDWriteFontCollection> = None;
                self.factory
                    .GetSystemFontCollection(&mut collection, false)
                    .ok()?;
                let collection = collection?;
                // (family 名, 字重, 是否斜体)。同一个 GDI 名常对应一组 face（常规/粗/斜），
                // 取非斜体里最接近常规的那个——用户选的是「这个字体」而不是它的粗体变体。
                let mut best: Option<(String, i32, bool)> = None;
                for fi in 0..collection.GetFontFamilyCount() {
                    let Ok(family) = collection.GetFontFamily(fi) else {
                        continue;
                    };
                    let family_name = || {
                        family
                            .GetFamilyNames()
                            .ok()
                            .and_then(|n| pick_localized_name(&localized(&n)))
                    };
                    for i in 0..family.GetFontCount() {
                        let Ok(font) = family.GetFont(i) else {
                            continue;
                        };
                        if font.GetSimulations() != DWRITE_FONT_SIMULATIONS_NONE {
                            continue; // 模拟粗/斜是算出来的，不是一个真实 face
                        }
                        let weight = font.GetWeight().0;
                        let full = informational(&font, DWRITE_INFORMATIONAL_STRING_FULL_NAME);
                        if full.iter().any(|(_, n)| font_name_eq(n, name)) {
                            // 全名唯一指向一个 face，直接用。
                            return family_name().map(|f| (f, weight));
                        }
                        let gdi =
                            informational(&font, DWRITE_INFORMATIONAL_STRING_WIN32_FAMILY_NAMES);
                        if gdi.iter().any(|(_, n)| font_name_eq(n, name)) {
                            let italic = font.GetStyle() != DWRITE_FONT_STYLE_NORMAL;
                            let better = best.as_ref().is_none_or(|(_, w, it)| {
                                (italic, (weight - 400).abs()) < (*it, (*w - 400).abs())
                            });
                            if better && let Some(f) = family_name() {
                                best = Some((f, weight, italic));
                            }
                        }
                    }
                }
                best.map(|(f, w, _)| (f, w))
            }
        }

        /// 最近一次设进来的全局字族。
        pub fn font_family(&self) -> String {
            let end = self
                .family
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(self.family.len());
            String::from_utf16_lossy(&self.family[..end])
        }

        /// 最近一次设进来的全局默认字重。
        pub fn default_weight(&self) -> i32 {
            self.default_weight
        }

        /// 设全局默认字重（0 = 常规）。
        pub fn set_default_weight(&mut self, weight: i32) {
            if self.default_weight == weight {
                return;
            }
            self.default_weight = weight;
            self.formats.borrow_mut().clear();
            self.measure_cache.borrow_mut().clear();
            self.line_heights.borrow_mut().clear();
        }

        /// TextFormat 实际承载的字重。
        fn format_weight(&self) -> i32 {
            if self.default_weight > 0 {
                self.default_weight.clamp(1, 950)
            } else {
                400
            }
        }

        /// 取得（或创建）给定字号的文本格式（按取整 px 缓存）。
        fn ensure_format(&self, size: f32) -> Result<IDWriteTextFormat, String> {
            let key = size.max(1.0).round() as u32;
            if let Some(f) = self.formats.borrow().get(&key) {
                return Ok(f.clone());
            }
            unsafe {
                let fmt = self
                    .factory
                    .CreateTextFormat(
                        PCWSTR(self.family.as_ptr()),
                        None,
                        DWRITE_FONT_WEIGHT(self.format_weight()),
                        DWRITE_FONT_STYLE_NORMAL,
                        DWRITE_FONT_STRETCH_NORMAL,
                        key as f32,
                        PCWSTR(self.locale.as_ptr()),
                    )
                    .map_err(|e| format!("CreateTextFormat: {e}"))?;
                self.formats.borrow_mut().insert(key, fmt.clone());
                Ok(fmt)
            }
        }

        /// 基准字族在该字号/字重下的自然 (行高, 基线)，按 (字号, 字重, 字族) 缓存。
        ///
        /// 供 [`Self::create_layout`] 把行距钉成 UNIFORM：不钉的话 DirectWrite 取该行所有字体里
        /// 最大的 line metrics，含 emoji 的候选行更高、基线也挪，候选窗高度随 emoji 出没而抖。
        /// 探针「中a」带一个拉丁字母，使基准字族缺汉字的方案也量到与汉字行一致的值；探针走同一套
        /// 回退对象与字重设置，度量口径与正式 layout 一致。
        ///
        /// 基线必须从探针读，不能写成行高的固定比例：各字族 ascent 占比不同，写死会让字整体上下漂。
        fn line_height_for(
            &self,
            fmt: &IDWriteTextFormat,
            family: Option<&str>,
            weight: i32,
            size_key: u32,
        ) -> Option<(f32, f32)> {
            let key = (size_key, weight, family.unwrap_or("").to_string());
            if let Some(v) = self.line_heights.borrow().get(&key) {
                return Some(*v);
            }
            let probe: Vec<u16> = "中a".encode_utf16().collect();
            let (h, baseline) = unsafe {
                let layout = self
                    .factory
                    .CreateTextLayout(&probe, fmt, f32::MAX / 2.0, f32::MAX / 2.0)
                    .ok()?;
                let _ = layout.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
                let full = DWRITE_TEXT_RANGE {
                    startPosition: 0,
                    length: probe.len() as u32,
                };
                // 与 TextFormat 自带的默认字重比，而不是与 400 比：全局设了 600 时，
                // 节点显式写的 400 也得真的落下去。
                if weight > 0 && weight != self.format_weight() {
                    let _ = layout.SetFontWeight(DWRITE_FONT_WEIGHT(weight), full);
                }
                if let Some(fam) = family {
                    let famw: Vec<u16> = fam.encode_utf16().chain(std::iter::once(0)).collect();
                    let _ = layout.SetFontFamilyName(PCWSTR(famw.as_ptr()), full);
                }
                let mut lm = [DWRITE_LINE_METRICS::default()];
                let mut n = 0u32;
                layout.GetLineMetrics(Some(&mut lm), &mut n).ok()?;
                (lm[0].height, lm[0].baseline)
            };
            if h <= 0.0 || baseline <= 0.0 || baseline > h {
                return None;
            }
            self.line_heights.borrow_mut().insert(key, (h, baseline));
            Some((h, baseline))
        }

        /// 为给定文本/样式创建布局对象。
        ///
        /// 字体的三层合成，从弱到强依次覆盖：
        /// 1. TextFormat 自带的全局字族（`ui.font.family`）；
        /// 2. 方案默认链的链首 → 叶子级 `ts.family`（主题节点的 `font_family`），作用于全文；
        /// 3. 按脚本的指派（[`font_runs`] 切段）→ 最后是拆字字根的私用区段。
        ///
        /// 第 3 层赢过第 2 层是刻意的：脚本指派回答「哪些字符」用什么字体，比节点级更具体
        /// （节点配宋体、拉丁指派 Segoe UI 时，结果是汉字宋体 + 拉丁 Segoe UI）。
        fn create_layout(
            &self,
            text: &str,
            ts: &TextStyle,
            max_w: f32,
            max_h: f32,
        ) -> Result<IDWriteTextLayout, String> {
            self.create_layout_with(text, ts, max_w, max_h, true)
        }

        /// [`Self::create_layout`] 的全参版本。`uniform_spacing = false` 只给测试用（回退链测试
        /// 靠自然行高分辨字体）；生产路径恒为 `true`。
        ///
        /// layout 不缓存，[`Self::draw_runs`] 的 drawing effect 设在一次性 layout 上。将来若给绘制
        /// 加 layout 缓存，effect 必须每次重设、用后清掉，否则上一帧的颜色会残留到下一帧。
        fn create_layout_with(
            &self,
            text: &str,
            ts: &TextStyle,
            max_w: f32,
            max_h: f32,
            uniform_spacing: bool,
        ) -> Result<IDWriteTextLayout, String> {
            let (size, weight, family) = (ts.size, ts.weight, ts.family);
            let fmt = self.ensure_format(size)?;
            let wide: Vec<u16> = text.encode_utf16().collect();
            unsafe {
                let layout = self
                    .factory
                    .CreateTextLayout(&wide, &fmt, max_w.max(1.0), max_h.max(1.0))
                    .map_err(|e| format!("CreateTextLayout: {e}"))?;
                // 关闭自动换行：测量传 f32::MAX、绘制传缓冲宽度，文本宽过缓冲时布局按单行排、
                // 绘制却折成多行，画到节点框外。NO_WRAP 只关自动换行，`\n` 硬换行照旧生效
                // （candidate_window 的多行候选依赖它）。
                let _ = layout.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
                // 节点级字重/字体族覆盖（作用于全文；下方 chaizi PUA 段会再覆盖字体族）。
                let full = DWRITE_TEXT_RANGE {
                    startPosition: 0,
                    length: wide.len() as u32,
                };
                if weight > 0 && weight != self.format_weight() {
                    let _ = layout.SetFontWeight(DWRITE_FONT_WEIGHT(weight), full);
                }
                let base = family.filter(|s| !s.trim().is_empty());
                if let Some(fam) = base {
                    let famw: Vec<u16> = fam.encode_utf16().chain(std::iter::once(0)).collect();
                    let _ = layout.SetFontFamilyName(PCWSTR(famw.as_ptr()), full);
                }
                let size_key = size.max(1.0).round() as u32;
                if uniform_spacing
                    && let Some((line, baseline)) =
                        self.line_height_for(&fmt, base, weight, size_key)
                {
                    let _ =
                        layout.SetLineSpacing(DWRITE_LINE_SPACING_METHOD_UNIFORM, line, baseline);
                }
                Ok(layout)
            }
        }

        /// 测量文本尺寸（用基准字号）。
        pub fn measure_text(&self, text: &str) -> TextMetrics {
            self.measure_text_sized(text, self.font_size)
        }

        /// 测量文本尺寸（指定字号，其余取默认；宽含尾随空白，高为行高）。
        pub fn measure_text_sized(&self, text: &str, size: f32) -> TextMetrics {
            self.measure(text, &TextStyle::new(size))
        }

        /// 测量文本尺寸。结果按 `measure_key` 缓存。
        pub fn measure(&self, text: &str, ts: &TextStyle) -> TextMetrics {
            if text.is_empty() {
                return TextMetrics {
                    width: 0.0,
                    height: ts.size * 1.2,
                };
            }
            let key = measure_key(text, ts);
            if let Some(m) = self.measure_cache.borrow().get(&key) {
                return m.clone();
            }
            // 排版失败走等宽近似回退且不入缓存：失败多是暂时性的，固化后要等换字体才会清掉。
            let Some(m) = self.measure_layout(text, ts) else {
                return TextMetrics {
                    width: text.chars().count() as f32 * ts.size * 0.6,
                    height: ts.size * 1.2,
                };
            };
            let mut c = self.measure_cache.borrow_mut();
            if c.len() >= MEASURE_CACHE_CAP {
                c.clear();
            }
            c.insert(key, m.clone());
            m
        }

        /// 走一次 DirectWrite 排版取度量。任一 COM 环节失败返回 `None`
        /// （由 [`TextRenderer::measure`] 决定回退值，并跳过缓存）。
        fn measure_layout(&self, text: &str, ts: &TextStyle) -> Option<TextMetrics> {
            let layout = self
                .create_layout(text, ts, f32::MAX / 2.0, f32::MAX / 2.0)
                .ok()?;
            unsafe {
                let mut m = DWRITE_TEXT_METRICS::default();
                layout.GetMetrics(&mut m).ok()?;
                let height = if m.height > 0.0 {
                    m.height
                } else {
                    ts.size * 1.2
                };
                Some(TextMetrics {
                    width: m.widthIncludingTrailingWhitespace,
                    height,
                })
            }
        }

        /// 不钉行距的度量（测试专用，不走缓存）：高度是 DirectWrite 的自然行高，即行内
        /// 实际参与渲染的字体里最大的那个——回退链测试靠它分辨「中」落到了哪款字体。
        #[cfg(test)]
        pub(crate) fn measure_natural(&self, text: &str, ts: &TextStyle) -> TextMetrics {
            let layout = self
                .create_layout_with(text, ts, f32::MAX / 2.0, f32::MAX / 2.0, false)
                .expect("create_layout");
            let mut m = DWRITE_TEXT_METRICS::default();
            unsafe { layout.GetMetrics(&mut m).expect("GetMetrics") };
            TextMetrics {
                width: m.widthIncludingTrailingWhitespace,
                height: m.height,
            }
        }

        /// 释放离屏表面（窗口隐藏够久时，设计 §7）；下一次绘制经 [`Self::ensure_surface`]
        /// 按当时尺寸重建。
        pub fn release_surface(&self) {
            *self.surface.borrow_mut() = None;
        }

        /// 确保位图渲染表面至少为给定尺寸（只增长不重建：翻页时窗口宽度抖动，
        /// 复用最大表面可避免每帧重建 COM 渲染目标）。DIB 实际可比窗口大，
        /// draw_text 用窗口尺寸裁剪、用 DIBSECTION 的真实 stride 索引，故安全。
        fn ensure_surface(&self, w: u32, h: u32) -> Result<(), String> {
            let (cur_w, cur_h) = self
                .surface
                .borrow()
                .as_ref()
                .map_or((0, 0), |s| (s.width, s.height));
            if cur_w >= w && cur_h >= h {
                return Ok(());
            }
            let nw = w.max(cur_w);
            let nh = h.max(cur_h);
            unsafe {
                let target = self
                    .gdi_interop
                    .CreateBitmapRenderTarget(None, nw, nh)
                    .map_err(|e| format!("CreateBitmapRenderTarget: {e}"))?;
                target
                    .SetPixelsPerDip(1.0)
                    .map_err(|e| format!("SetPixelsPerDip: {e}"))?;
                let renderer: IDWriteTextRenderer = GlyphRenderer {
                    target: target.clone(),
                    params: self.params.clone(),
                    factory2: self.factory2.clone(),
                }
                .into();
                *self.surface.borrow_mut() = Some(Surface {
                    target,
                    renderer,
                    width: nw,
                    height: nh,
                });
            }
            Ok(())
        }

        /// 渲染文本到 BGRA 缓冲区（用基准字号）。
        ///
        /// - `buf`: 目标 BGRA 缓冲区（已含背景，预乘 alpha）
        /// - `buf_width`/`buf_height`: 缓冲区尺寸
        /// - `x`/`y`: 文本左上角（像素坐标）
        /// - `color`: 文本颜色 [R, G, B, A]（`A` 为文字自身不透明度，见
        ///   [`TextRenderer::draw`] 步骤 3 的二次混合）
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

        /// 绘制文本（指定字号，其余取默认）。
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
            self.draw(
                buf,
                buf_width,
                buf_height,
                x,
                y,
                text,
                &TextStyle::new(size),
                color,
            )
        }

        /// 绘制文本。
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
            if text.is_empty() || buf_width == 0 || buf_height == 0 {
                return Ok(());
            }
            let w = buf_width as usize;
            let h = buf_height as usize;
            if buf.len() < w * h * 4 {
                return Err("buffer too small".into());
            }

            self.ensure_surface(buf_width, buf_height)?;
            let surface = self.surface.borrow();
            let surface = surface.as_ref().ok_or("no surface")?;

            unsafe {
                // 取内存 DC 中 DIB 的像素指针与行距。
                let memdc = surface.target.GetMemoryDC();
                let hbmp = GetCurrentObject(memdc, OBJ_BITMAP);
                let mut ds = DIBSECTION::default();
                let n = GetObjectW(
                    hbmp,
                    std::mem::size_of::<DIBSECTION>() as i32,
                    Some(&mut ds as *mut _ as *mut c_void),
                );
                if n == 0 || ds.dsBm.bmBits.is_null() {
                    return Err("GetObjectW(DIBSECTION) failed".into());
                }
                let stride = ds.dsBm.bmWidthBytes as usize; // 32bpp 顶端向下，bmBits 指向首（顶）行
                let bits = ds.dsBm.bmBits as *mut u8;
                let dib = std::slice::from_raw_parts_mut(bits, stride * h);

                // 颜色经 clientDrawingContext 透传给字形回调（整段一色：无 effect 表）。
                let dc = DrawCtx::solid(colorref(color));
                let layout = self.create_layout(text, ts, buf_width as f32, buf_height as f32)?;

                // 逐像素操作只在文本包围盒内进行（整窗遍历一帧十余次代价很高）；抗锯齿可能外溢，留 2px。
                let mut tm = DWRITE_TEXT_METRICS::default();
                let _ = layout.GetMetrics(&mut tm);
                const MARGIN: f32 = 2.0;
                let cx0 = (x + tm.left - MARGIN).floor().max(0.0) as usize;
                let cy0 = (y + tm.top - MARGIN).floor().max(0.0) as usize;
                let cx1 = (((x + tm.left + tm.widthIncludingTrailingWhitespace + MARGIN).ceil())
                    .max(0.0) as usize)
                    .min(w);
                let cy1 = (((y + tm.top + tm.height + MARGIN).ceil()).max(0.0) as usize).min(h);
                if cx0 >= cx1 || cy0 >= cy1 {
                    return Ok(());
                }

                // 1) 背景按不透明复制进 DIB（仅包围盒；盒外 DIB 残留不会被读取）。
                for row in cy0..cy1 {
                    let src = row * w * 4;
                    let dst = row * stride;
                    for col in cx0..cx1 {
                        let s = src + col * 4;
                        let d = dst + col * 4;
                        dib[d] = buf[s];
                        dib[d + 1] = buf[s + 1];
                        dib[d + 2] = buf[s + 2];
                        dib[d + 3] = 255;
                    }
                }

                // 2) 渲染文本（绝对坐标 x,y，不受 DIB 实际尺寸影响）。
                layout
                    .Draw(
                        Some(&dc as *const DrawCtx as *const c_void),
                        &surface.renderer,
                        x,
                        y,
                    )
                    .map_err(|e| format!("TextLayout::Draw: {e}"))?;

                // 3) 选择性预乘回写：RGB 变动的像素视为文字，按窗口原 alpha 预乘（仅包围盒）。
                //
                // 文字自身的 alpha 在这一步才混进来：`DrawGlyphRun` 只接受不含 alpha 的 COLORREF。
                // (nr,ng,nb) 已含字形覆盖率，再按 fa 与原背景混一次，等效把 fa 乘进覆盖率。
                let fa = color[3] as u32;
                // 背景侧取 buf 现有值，必须与步骤 1 拷进 DIB 的口径同源，否则与混合基准错位。
                let mix = |n: u8, b: u8| ((n as u32 * fa + b as u32 * (255 - fa)) / 255) as u8;
                for row in cy0..cy1 {
                    let sbase = row * w * 4;
                    let dbase = row * stride;
                    for col in cx0..cx1 {
                        let s = sbase + col * 4;
                        let d = dbase + col * 4;
                        let nb = dib[d];
                        let ng = dib[d + 1];
                        let nr = dib[d + 2];
                        if nb == buf[s] && ng == buf[s + 1] && nr == buf[s + 2] {
                            continue; // 背景未变
                        }
                        let a = buf[s + 3] as u32;
                        // 先混合再预乘写回：mix 的背景侧必须是尚未被覆盖的原值。
                        let fb = mix(nb, buf[s]);
                        let fg = mix(ng, buf[s + 1]);
                        let fr = mix(nr, buf[s + 2]);
                        buf[s] = (fb as u32 * a / 255) as u8;
                        buf[s + 1] = (fg as u32 * a / 255) as u8;
                        buf[s + 2] = (fr as u32 * a / 255) as u8;
                        // alpha 保持窗口原值
                    }
                }
            }
            Ok(())
        }

        /// effect 在 [`DrawCtx`] 反查表里的键：它的 `IUnknown` 指针。测试可让它恒错位，
        /// 模拟「运行时换了 effect 指针、反查全部失败」。
        fn effect_key(&self, e: &windows::core::IUnknown) -> usize {
            let p = e.as_raw() as usize;
            #[cfg(test)]
            if self.break_effect_lookup.get() {
                return p ^ 1;
            }
            p
        }

        /// 分段着色绘制：`runs` 覆盖的区间改用各自的颜色，其余用 `color`。`runs` 为空（或全被
        /// 判为非法区间）时就是 [`Self::draw`]。
        ///
        /// 每种颜色建一个 effect（借 `CreateTypography` 造的轻量 `IUnknown`）`SetDrawingEffect` 到
        /// 区间，[`GlyphRenderer`] 按指针身份在 [`DrawCtx`] 表里反查颜色。effect 不参与整形，
        /// 字形位置与测量 layout 相同（`span_color_tests` 钉住）。
        ///
        /// 文字 alpha 在回写时才混（见 [`Self::draw`] 步骤 3），那一步分不出像素属于哪段，故按
        /// alpha 分组、每组一遍 `Draw`。多遍时不能每遍都预乘回写缓冲（下一遍会把预乘值当直通值，
        /// 半透明底上的字二次预乘发暗）：各遍在直通值草稿区上累积，最后统一预乘回写一次。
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
            let spans = super::utf16_runs(text, runs);
            if spans.is_empty() {
                return self.draw(buf, buf_width, buf_height, x, y, text, ts, color);
            }
            if buf_width == 0 || buf_height == 0 {
                return Ok(());
            }
            let w = buf_width as usize;
            let h = buf_height as usize;
            if buf.len() < w * h * 4 {
                return Err("buffer too small".into());
            }

            self.ensure_surface(buf_width, buf_height)?;
            let surface = self.surface.borrow();
            let surface = surface.as_ref().ok_or("no surface")?;

            unsafe {
                let memdc = surface.target.GetMemoryDC();
                let hbmp = GetCurrentObject(memdc, OBJ_BITMAP);
                let mut ds = DIBSECTION::default();
                let n = GetObjectW(
                    hbmp,
                    std::mem::size_of::<DIBSECTION>() as i32,
                    Some(&mut ds as *mut _ as *mut c_void),
                );
                if n == 0 || ds.dsBm.bmBits.is_null() {
                    return Err("GetObjectW(DIBSECTION) failed".into());
                }
                let stride = ds.dsBm.bmWidthBytes as usize;
                let dib = std::slice::from_raw_parts_mut(ds.dsBm.bmBits as *mut u8, stride * h);

                let layout = self.create_layout(text, ts, buf_width as f32, buf_height as f32)?;
                // 每种颜色一个 effect；同色区间共用，分组与反查都按颜色而非区间。
                let mut colors: Vec<[u8; 4]> = Vec::new();
                let mut effects: Vec<windows::core::IUnknown> = Vec::new();
                let total = text.encode_utf16().count();
                let mut covered = vec![false; total];
                for &(start, len, rgba) in &spans {
                    let i = match colors.iter().position(|c| *c == rgba) {
                        Some(i) => i,
                        None => {
                            let e = self
                                .factory
                                .CreateTypography()
                                .and_then(|t| t.cast::<windows::core::IUnknown>())
                                .map_err(|e| format!("CreateTypography: {e}"))?;
                            colors.push(rgba);
                            effects.push(e);
                            colors.len() - 1
                        }
                    };
                    let range = DWRITE_TEXT_RANGE {
                        startPosition: start,
                        length: len,
                    };
                    layout
                        .SetDrawingEffect(&effects[i], range)
                        .map_err(|e| format!("SetDrawingEffect: {e}"))?;
                    covered[start as usize..(start + len) as usize].fill(true);
                }
                // 没被任何区间覆盖的字形用基色；全覆盖时基色那组根本没有字形，不为它多画一遍。
                let base_used = covered.iter().any(|c| !c);
                let mut alphas: Vec<u8> = Vec::new();
                for a in base_used
                    .then_some(color[3])
                    .into_iter()
                    .chain(colors.iter().map(|c| c[3]))
                {
                    // alpha 0 的字画了也看不见：跳过，连「改动过」都不算，免得底色被预乘一次。
                    if a > 0 && !alphas.contains(&a) {
                        alphas.push(a);
                    }
                }

                let mut tm = DWRITE_TEXT_METRICS::default();
                let _ = layout.GetMetrics(&mut tm);
                const MARGIN: f32 = 2.0;
                let cx0 = (x + tm.left - MARGIN).floor().max(0.0) as usize;
                let cy0 = (y + tm.top - MARGIN).floor().max(0.0) as usize;
                let cx1 = (((x + tm.left + tm.widthIncludingTrailingWhitespace + MARGIN).ceil())
                    .max(0.0) as usize)
                    .min(w);
                let cy1 = (((y + tm.top + tm.height + MARGIN).ceil()).max(0.0) as usize).min(h);
                if cx0 >= cx1 || cy0 >= cy1 {
                    return Ok(());
                }
                let bw = cx1 - cx0;

                // 直通值草稿区（BGR）：初值取 buf 现值，与 [`Self::draw`] 步骤 1 同一口径。
                let mut scratch = vec![0u8; bw * (cy1 - cy0) * 3];
                let mut touched = vec![false; bw * (cy1 - cy0)];
                for row in cy0..cy1 {
                    for col in cx0..cx1 {
                        let s = (row * w + col) * 4;
                        let k = ((row - cy0) * bw + col - cx0) * 3;
                        scratch[k..k + 3].copy_from_slice(&buf[s..s + 3]);
                    }
                }

                for (pass, &a) in alphas.iter().enumerate() {
                    // 1) 草稿区按不透明拷进 DIB。
                    for row in cy0..cy1 {
                        for col in cx0..cx1 {
                            let d = row * stride + col * 4;
                            let k = ((row - cy0) * bw + col - cx0) * 3;
                            dib[d..d + 3].copy_from_slice(&scratch[k..k + 3]);
                            dib[d + 3] = 255;
                        }
                    }
                    // 2) 只画本组的字形。
                    let dc = DrawCtx {
                        base: colorref(color),
                        base_on: base_used && color[3] == a,
                        fallback_on: pass == 0,
                        effects: colors
                            .iter()
                            .zip(&effects)
                            .map(|(c, e)| (self.effect_key(e), colorref(*c), c[3] == a))
                            .collect(),
                    };
                    layout
                        .Draw(
                            Some(&dc as *const DrawCtx as *const c_void),
                            &surface.renderer,
                            x,
                            y,
                        )
                        .map_err(|e| format!("TextLayout::Draw: {e}"))?;
                    // 3) 按本组 fa 混进草稿区（仍是直通值），记下改动过的像素。
                    let fa = a as u32;
                    let mix = |n: u8, b: u8| ((n as u32 * fa + b as u32 * (255 - fa)) / 255) as u8;
                    for row in cy0..cy1 {
                        for col in cx0..cx1 {
                            let d = row * stride + col * 4;
                            let i = (row - cy0) * bw + col - cx0;
                            let k = i * 3;
                            if dib[d..d + 3] == scratch[k..k + 3] {
                                continue;
                            }
                            for c in 0..3 {
                                scratch[k + c] = mix(dib[d + c], scratch[k + c]);
                            }
                            touched[i] = true;
                        }
                    }
                }

                // 4) 统一按窗口 alpha 预乘、回写一次。
                for row in cy0..cy1 {
                    for col in cx0..cx1 {
                        let i = (row - cy0) * bw + col - cx0;
                        if !touched[i] {
                            continue;
                        }
                        let s = (row * w + col) * 4;
                        let a = buf[s + 3] as u32;
                        for c in 0..3 {
                            buf[s + c] = (scratch[i * 3 + c] as u32 * a / 255) as u8;
                        }
                    }
                }
            }
            Ok(())
        }
    }

    /// 入参色 `[R,G,B,A]` → GDI COLORREF（0x00BBGGRR，丢 alpha：alpha 由回写时混合处理）。
    fn colorref(c: [u8; 4]) -> u32 {
        (c[0] as u32) | ((c[1] as u32) << 8) | ((c[2] as u32) << 16)
    }

    /// 一次 `Draw` 的颜色表，经 `clientDrawingContext` 交给 [`GlyphRenderer`]。
    ///
    /// 颜色不存于渲染器对象内（它按表面尺寸缓存、跨绘制复用），而是每次绘制现传，避免可变状态。
    struct DrawCtx {
        /// 没有 drawing effect 的字形用的颜色（COLORREF）。
        base: u32,
        /// 本遍画不画基色字形（多遍绘制按 alpha 分组，见 [`TextRenderer::draw_runs`]）。
        base_on: bool,
        /// 反查不到的 effect 本遍画不画（按基色）。只在第一遍为真：区间全覆盖时基色那组
        /// 根本不存在，`base_on` 恒假，没有这一位的话反查失败的字形哪一遍都不画。
        fallback_on: bool,
        /// `(effect 的 IUnknown 指针, COLORREF, 本遍画不画)`，按指针身份反查。
        effects: Vec<(usize, u32, bool)>,
    }

    impl DrawCtx {
        /// 整段一色。
        fn solid(colorref: u32) -> Self {
            Self {
                base: colorref,
                base_on: true,
                fallback_on: true,
                effects: Vec::new(),
            }
        }

        /// 某个字形段该用的颜色；`None` = 本遍不画它。
        ///
        /// 表里查不到的 effect（运行时把 effect 包了一层、指针变了）按基色在第一遍画，宁可颜色
        /// 不对也不丢字。第一遍按首个 alpha 组混合，兜底字可能用错 alpha；本不该发生，不为它多画一遍。
        fn pick(&self, effect: Option<&windows::core::IUnknown>) -> Option<u32> {
            if let Some(e) = effect {
                let p = e.as_raw() as usize;
                return match self.effects.iter().find(|x| x.0 == p) {
                    Some(&(_, c, on)) => on.then_some(c),
                    None => self.fallback_on.then_some(self.base),
                };
            }
            self.base_on.then_some(self.base)
        }
    }

    /// DWRITE_COLOR_F（0..1 各通道）→ GDI COLORREF（0x00BBGGRR）。
    /// BitmapRenderTarget.DrawGlyphRun 只接受不含 alpha 的 COLORREF；彩色 emoji 层通常 a=1.0，可接受。
    fn color_f_to_colorref(c: DWRITE_COLOR_F) -> COLORREF {
        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
        COLORREF((q(c.b) << 16) | (q(c.g) << 8) | q(c.r))
    }

    /// 自定义字形渲染器：优先把字形拆成彩色层逐层着色（emoji），否则以文字色单色绘制。
    /// 颜色不存于对象内，而是每次 Draw 经 clientDrawingContext 透传 [`DrawCtx`]，避免可变状态；
    /// 彩色 emoji 的前景哨兵层同样取该字形段的颜色。
    #[implement(IDWriteTextRenderer)]
    struct GlyphRenderer {
        target: IDWriteBitmapRenderTarget,
        params: IDWriteRenderingParams,
        /// 彩色字形拆层接口（Win8.1+）；None 时仅单色绘制。
        factory2: Option<IDWriteFactory2>,
    }

    #[allow(non_snake_case)]
    impl IDWritePixelSnapping_Impl for GlyphRenderer_Impl {
        fn IsPixelSnappingDisabled(&self, _ctx: *const c_void) -> windows::core::Result<BOOL> {
            Ok(FALSE)
        }

        fn GetCurrentTransform(
            &self,
            _ctx: *const c_void,
            transform: *mut DWRITE_MATRIX,
        ) -> windows::core::Result<()> {
            // 单位矩阵
            unsafe {
                if !transform.is_null() {
                    *transform = DWRITE_MATRIX {
                        m11: 1.0,
                        m12: 0.0,
                        m21: 0.0,
                        m22: 1.0,
                        dx: 0.0,
                        dy: 0.0,
                    };
                }
            }
            Ok(())
        }

        fn GetPixelsPerDip(&self, _ctx: *const c_void) -> windows::core::Result<f32> {
            Ok(1.0)
        }
    }

    #[allow(non_snake_case)]
    impl IDWriteTextRenderer_Impl for GlyphRenderer_Impl {
        fn DrawGlyphRun(
            &self,
            ctx: *const c_void,
            baseline_x: f32,
            baseline_y: f32,
            measuring_mode: DWRITE_MEASURING_MODE,
            glyph_run: *const DWRITE_GLYPH_RUN,
            desc: *const DWRITE_GLYPH_RUN_DESCRIPTION,
            effect: Option<&windows::core::IUnknown>,
        ) -> windows::core::Result<()> {
            let colorref = if ctx.is_null() {
                0u32
            } else {
                // 不属于本遍的字形段直接跳过（多遍按 alpha 分组，见 `TextRenderer::draw_runs`）。
                match unsafe { &*(ctx as *const DrawCtx) }.pick(effect) {
                    Some(c) => c,
                    None => return Ok(()),
                }
            };

            // 优先：把字形拆成彩色层（COLR/CPAL，如 emoji）逐层着色叠加。
            // 字体无彩色数据时 TranslateColorGlyphRun 返回 DWRITE_E_NOCOLOR，落到下方单色路径。
            if let Some(f2) = &self.factory2 {
                let desc_opt = if desc.is_null() { None } else { Some(desc) };
                let enumr = unsafe {
                    f2.TranslateColorGlyphRun(
                        baseline_x,
                        baseline_y,
                        glyph_run,
                        desc_opt,
                        measuring_mode,
                        None, // 无世界变换（位图已按物理像素 1:1）
                        0,    // 默认调色板
                    )
                };
                match enumr {
                    Ok(en) => {
                        unsafe {
                            // 逐层绘制；枚举出错则中止彩色路径（已绘层保留）。
                            while let Ok(more) = en.MoveNext() {
                                if !more.as_bool() {
                                    break;
                                }
                                let Ok(run_ptr) = en.GetCurrentRun() else {
                                    break;
                                };
                                if run_ptr.is_null() {
                                    break;
                                }
                                let run = &*run_ptr;
                                // paletteIndex == 0xFFFF 为规范哨兵：该层用文字前景色。
                                let color = if run.paletteIndex == 0xFFFF {
                                    COLORREF(colorref)
                                } else {
                                    color_f_to_colorref(run.runColor)
                                };
                                let _ = self.target.DrawGlyphRun(
                                    run.baselineOriginX,
                                    run.baselineOriginY,
                                    measuring_mode,
                                    &run.glyphRun,
                                    &self.params,
                                    color,
                                    None,
                                );
                            }
                        }
                        return Ok(());
                    }
                    Err(e) if e.code() == DWRITE_E_NOCOLOR => {} // 无彩色数据：走单色
                    Err(_) => {}                                 // 其它失败：保守走单色
                }
            }

            // 单色：用文字颜色直接在已拷入真实背景的位图上抗锯齿混合。
            unsafe {
                self.target.DrawGlyphRun(
                    baseline_x,
                    baseline_y,
                    measuring_mode,
                    glyph_run,
                    &self.params,
                    COLORREF(colorref),
                    None,
                )?;
            }
            Ok(())
        }

        fn DrawUnderline(
            &self,
            _ctx: *const c_void,
            _x: f32,
            _y: f32,
            _underline: *const DWRITE_UNDERLINE,
            _effect: Option<&windows::core::IUnknown>,
        ) -> windows::core::Result<()> {
            Ok(())
        }

        fn DrawStrikethrough(
            &self,
            _ctx: *const c_void,
            _x: f32,
            _y: f32,
            _strikethrough: *const DWRITE_STRIKETHROUGH,
            _effect: Option<&windows::core::IUnknown>,
        ) -> windows::core::Result<()> {
            Ok(())
        }

        fn DrawInlineObject(
            &self,
            _ctx: *const c_void,
            _x: f32,
            _y: f32,
            _obj: Option<&IDWriteInlineObject>,
            _sideways: BOOL,
            _rtl: BOOL,
            _effect: Option<&windows::core::IUnknown>,
        ) -> windows::core::Result<()> {
            Ok(())
        }
    }

    /// wine 与真 Windows 的 DirectWrite 都得把 drawing effect 原样传进 `DrawGlyphRun`，
    /// 且按 effect 边界切开字形段——[`TextRenderer::draw_runs`] 整个建立在这一点上。
    ///
    /// 断言落在指针身份上：反查表按 `as_raw()` 比对，若运行时把 effect 包了一层，颜色会
    /// 整段退回基色而不报错。
    #[cfg(test)]
    mod effect_passthrough_tests {
        use super::*;

        /// 只记 `(字形数, effect 指针)` 的渲染器。
        #[implement(IDWriteTextRenderer)]
        #[derive(Default)]
        struct EffectRecorder {
            seen: std::rc::Rc<RefCell<Vec<(u32, usize)>>>,
        }

        #[allow(non_snake_case)]
        impl IDWritePixelSnapping_Impl for EffectRecorder_Impl {
            fn IsPixelSnappingDisabled(&self, _ctx: *const c_void) -> windows::core::Result<BOOL> {
                Ok(FALSE)
            }
            fn GetCurrentTransform(
                &self,
                _ctx: *const c_void,
                transform: *mut DWRITE_MATRIX,
            ) -> windows::core::Result<()> {
                unsafe {
                    if !transform.is_null() {
                        *transform = DWRITE_MATRIX {
                            m11: 1.0,
                            m22: 1.0,
                            ..Default::default()
                        };
                    }
                }
                Ok(())
            }
            fn GetPixelsPerDip(&self, _ctx: *const c_void) -> windows::core::Result<f32> {
                Ok(1.0)
            }
        }

        #[allow(non_snake_case)]
        impl IDWriteTextRenderer_Impl for EffectRecorder_Impl {
            fn DrawGlyphRun(
                &self,
                _ctx: *const c_void,
                _x: f32,
                _y: f32,
                _mode: DWRITE_MEASURING_MODE,
                glyph_run: *const DWRITE_GLYPH_RUN,
                _desc: *const DWRITE_GLYPH_RUN_DESCRIPTION,
                effect: Option<&windows::core::IUnknown>,
            ) -> windows::core::Result<()> {
                let n = unsafe { glyph_run.as_ref() }.map_or(0, |r| r.glyphCount);
                let p = effect.map_or(0, |e| e.as_raw() as usize);
                self.seen.borrow_mut().push((n, p));
                Ok(())
            }
            fn DrawUnderline(
                &self,
                _ctx: *const c_void,
                _x: f32,
                _y: f32,
                _u: *const DWRITE_UNDERLINE,
                _effect: Option<&windows::core::IUnknown>,
            ) -> windows::core::Result<()> {
                Ok(())
            }
            fn DrawStrikethrough(
                &self,
                _ctx: *const c_void,
                _x: f32,
                _y: f32,
                _s: *const DWRITE_STRIKETHROUGH,
                _effect: Option<&windows::core::IUnknown>,
            ) -> windows::core::Result<()> {
                Ok(())
            }
            fn DrawInlineObject(
                &self,
                _ctx: *const c_void,
                _x: f32,
                _y: f32,
                _obj: Option<&IDWriteInlineObject>,
                _sideways: BOOL,
                _rtl: BOOL,
                _effect: Option<&windows::core::IUnknown>,
            ) -> windows::core::Result<()> {
                Ok(())
            }
        }

        #[test]
        fn effect_reaches_draw_glyph_run_by_identity() {
            let r = TextRenderer::new("Microsoft YaHei UI", 16.0).expect("建 TextRenderer");
            let layout = r
                .create_layout("abcd", &TextStyle::new(16.0), 500.0, 100.0)
                .expect("create_layout");
            let seen = std::rc::Rc::new(RefCell::new(Vec::new()));
            let (p1, p2) = unsafe {
                let mk = || -> windows::core::IUnknown {
                    r.factory.CreateTypography().unwrap().cast().unwrap()
                };
                let (e1, e2) = (mk(), mk());
                let range = |s: u32| DWRITE_TEXT_RANGE {
                    startPosition: s,
                    length: 2,
                };
                layout.SetDrawingEffect(&e1, range(0)).unwrap();
                layout.SetDrawingEffect(&e2, range(2)).unwrap();
                let rec: IDWriteTextRenderer = EffectRecorder { seen: seen.clone() }.into();
                layout.Draw(None, &rec, 0.0, 0.0).unwrap();
                (e1.as_raw() as usize, e2.as_raw() as usize)
            };
            assert_eq!(
                *seen.borrow(),
                vec![(2, p1), (2, p2)],
                "effect 应原样（同一指针）传进 DrawGlyphRun，且在 effect 边界切开字形段"
            );
        }
    }
} // mod imp (windows)

// macOS：真字形渲染走 CoreText（text/coretext.rs），re-export 为本模块的 TextRenderer。
#[cfg(target_os = "macos")]
pub use crate::text::coretext::TextRenderer;

// Linux 外部宿主形态（linux-host）：真字形渲染走 text/linux/。
#[cfg(all(target_os = "linux", feature = "linux-host"))]
pub use crate::text::linux::TextRenderer;

// 其余平台（含不开 linux-host 的 Linux）：保留 mock 桩（仅供编译/测试，无真实字形）。
// `mock_text` 由 build.rs 给出，恰为上面三条 cfg 的补集。
#[cfg(mock_text)]
pub use imp::TextRenderer;

// 四个后端（DirectWrite / CoreText / Linux / mock）按平台只编其一，都以 `TextRenderer` 之名
// 落到本模块，故这一处转发即覆盖全部。显式写 `TextRenderer::xxx` 调固有方法，免得自递归。
impl TextBackend for TextRenderer {
    fn base_size(&self) -> f32 {
        TextRenderer::base_size(self)
    }

    fn measure(&self, text: &str, ts: &TextStyle) -> TextMetrics {
        TextRenderer::measure(self, text, ts)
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
        TextRenderer::draw(self, buf, buf_width, buf_height, x, y, text, ts, color)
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
        TextRenderer::draw_runs(
            self, buf, buf_width, buf_height, x, y, text, ts, color, runs,
        )
    }
}

/// mock 文本后端：测量用等宽近似（字符数 × 字号 × 0.6），绘制为空操作。
/// 让候选窗/工具栏/菜单等布局逻辑能在 Linux 上编译与跑测试。
#[cfg(mock_text)]
mod imp {
    use super::{ColorRun, TextMetrics, TextStyle};

    pub struct TextRenderer {
        font_size: f32,
        asked_families: std::cell::RefCell<Vec<String>>,
        mock_families: Option<Vec<String>>,
        family: String,
        default_weight: i32,
        #[cfg(test)]
        draw_log: std::cell::RefCell<Vec<String>>,
    }

    impl TextRenderer {
        pub fn new(_font_family: &str, font_size: f32) -> Result<Self, String> {
            Ok(Self {
                font_size,
                asked_families: std::cell::RefCell::new(Vec::new()),
                mock_families: None,
                family: String::new(),
                default_weight: 0,
                #[cfg(test)]
                draw_log: std::cell::RefCell::new(Vec::new()),
            })
        }

        #[cfg(test)]
        pub fn take_draw_log(&self) -> Vec<String> {
            std::mem::take(&mut *self.draw_log.borrow_mut())
        }

        pub fn set_mock_families(&mut self, families: &[&str]) {
            self.mock_families = Some(families.iter().map(|s| s.to_string()).collect());
        }

        pub fn font_family(&self) -> &str {
            &self.family
        }

        pub fn default_weight(&self) -> i32 {
            self.default_weight
        }

        pub fn set_default_weight(&mut self, weight: i32) {
            self.default_weight = weight;
        }

        pub fn find_face(&self, _name: &str) -> Option<(String, i32)> {
            None
        }

        pub fn base_size(&self) -> f32 {
            self.font_size
        }

        pub fn set_base_size(&mut self, size: f32) {
            self.font_size = size;
        }

        pub fn set_font_family(&mut self, font_family: &str) {
            self.family = font_family.to_string();
        }

        pub fn family_exists(&self, family: &str) -> Option<bool> {
            self.asked_families.borrow_mut().push(family.to_string());
            self.mock_families.as_ref().map(|fs| {
                fs.iter()
                    .any(|f| crate::text::font_name::font_name_eq(f, family))
            })
        }

        pub fn asked_families(&self) -> Vec<String> {
            self.asked_families.borrow().clone()
        }

        pub fn measure_text(&self, text: &str) -> TextMetrics {
            self.measure_text_sized(text, self.font_size)
        }

        pub fn measure_text_sized(&self, text: &str, size: f32) -> TextMetrics {
            if text.is_empty() {
                return TextMetrics {
                    width: 0.0,
                    height: size * 1.2,
                };
            }
            TextMetrics {
                width: text.chars().count() as f32 * size * 0.6,
                height: size * 1.2,
            }
        }

        /// mock：字重/字体族不影响等宽近似测量，只取字号。
        pub fn measure(&self, text: &str, ts: &TextStyle) -> TextMetrics {
            self.measure_text_sized(text, ts.size)
        }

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
            self.draw(
                buf,
                buf_width,
                buf_height,
                x,
                y,
                text,
                &TextStyle::new(size),
                color,
            )
        }

        /// mock：不出像素（样式忽略）；测试构建下记一行绘制调用。
        #[allow(clippy::too_many_arguments)]
        #[cfg_attr(not(test), allow(unused_variables))]
        pub fn draw(
            &self,
            _buf: &mut [u8],
            _buf_width: u32,
            _buf_height: u32,
            x: f32,
            y: f32,
            text: &str,
            ts: &TextStyle,
            color: [u8; 4],
        ) -> Result<(), String> {
            #[cfg(test)]
            self.draw_log.borrow_mut().push(format!(
                "draw text={text:?} at=({x:?},{y:?}) size={:?} weight={} family={:?} \
                 color={color:?}",
                ts.size, ts.weight, ts.family,
            ));
            Ok(())
        }

        /// mock：同 [`Self::draw`] 不出像素。与真实后端同一口径先过 [`super::utf16_runs`]：
        /// 没有合法区间时就是 `draw`（记录也与之逐字相同），否则记一行 `draw_runs`——golden
        /// 据此断言默认路径「没有任何调用走 runs」。
        #[allow(clippy::too_many_arguments)]
        #[cfg_attr(not(test), allow(unused_variables))]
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
            if super::utf16_runs(text, runs).is_empty() {
                return self.draw(buf, buf_width, buf_height, x, y, text, ts, color);
            }
            #[cfg(test)]
            self.draw_log.borrow_mut().push(format!(
                "draw_runs text={text:?} at=({x:?},{y:?}) size={:?} weight={} family={:?} \
                 color={color:?} runs={runs:?}",
                ts.size, ts.weight, ts.family,
            ));
            Ok(())
        }
    }
}

// 换行语义：关自动换行、留硬换行。两条缺一不可——只验前者会让多行候选静默退化成单行，
// 只验后者则放任溢出继续。需要真实 DirectWrite，gate 到 Windows。
#[cfg(all(test, windows))]
mod wrapping_tests {
    use super::{TextRenderer, TextStyle};

    fn tr() -> TextRenderer {
        TextRenderer::new("Microsoft YaHei UI", 16.0).expect("建 TextRenderer")
    }

    /// 自动换行必须关闭：宽过缓冲的文本只画一行（超出部分裁掉），不得折行。
    ///
    /// 折行会把多出来的行画到节点框外、盖住相邻候选。`vertical_max_width` 或屏幕安全钳制
    /// 钳掉窗口宽度时触发，此处直接构造窄缓冲区复现。
    #[test]
    fn long_text_clips_instead_of_wrapping() {
        let r = tr();
        let ts = TextStyle::new(16.0);
        let line_h = r.measure("中", &ts).height;

        const BW: u32 = 60; // 远窄于文本宽度
        const BH: u32 = 120;
        let mut buf = vec![255u8; (BW * BH * 4) as usize];
        r.draw(
            &mut buf,
            BW,
            BH,
            0.0,
            0.0,
            "这是一个很长的候选词条",
            &ts,
            [0, 0, 0, 255],
        )
        .expect("draw");

        let bottom = (0..BH as i32)
            .rfind(|&y| (0..BW as i32).any(|x| buf[((y * BW as i32 + x) * 4 + 2) as usize] < 128))
            .unwrap_or(-1);
        assert!(
            bottom >= 0,
            "字形应当被画出来，否则本用例测的是「什么都没画」"
        );
        assert!(
            (bottom as f32) <= line_h,
            "宽过缓冲的文本应裁切在单行内（底边 {bottom} ≤ 行高 {line_h:.0}），\
             实测溢出说明自动换行又被打开了"
        );
    }

    /// `\n` 硬换行必须保留——candidate_window 依赖它做多行候选。
    /// 这是上一条修复的边界：NO_WRAP 只该关自动换行，一起关掉硬换行就是过度修复。
    #[test]
    fn hard_newline_still_breaks_lines() {
        let r = tr();
        let ts = TextStyle::new(16.0);
        let one = r.measure("中文", &ts);
        let two = r.measure("中文\n第二行", &ts);
        assert!(
            two.height > one.height * 1.5,
            "含 \\n 的文本应约为两倍行高（实得 {:.1} vs 单行 {:.1}）",
            two.height,
            one.height
        );
    }
}

// 文字色 alpha 的像素级验证：混合公式是逐像素算术，只靠推导不算验过。
// 需要真实 DirectWrite 出字形，故 gate 到 Windows。
#[cfg(all(test, windows))]
mod alpha_text_tests {
    use super::{TextRenderer, TextStyle};

    const W: u32 = 48;
    const H: u32 = 48;

    /// 不透明白底的 BGRA 预乘缓冲（A=255 时预乘即直通）。
    fn white_buf() -> Vec<u8> {
        vec![255u8; (W * H * 4) as usize]
    }

    /// 缓冲中最暗的 R 通道值。取最暗而非固定坐标——字形的确切落点随字体/hinting 变，
    /// 但"块体最暗处"这个判据与位置无关。
    fn darkest_r(buf: &[u8]) -> u8 {
        buf.as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[2])
            .min()
            .unwrap_or(255)
    }

    /// 在白底画一个全块字符（█ U+2588，覆盖率≈1），返回缓冲。
    fn draw_block(alpha: u8) -> Vec<u8> {
        let r = TextRenderer::new("微软雅黑", 32.0).expect("建 TextRenderer");
        let mut buf = white_buf();
        r.draw(
            &mut buf,
            W,
            H,
            0.0,
            0.0,
            "\u{2588}",
            &TextStyle::new(32.0),
            [0, 0, 0, alpha],
        )
        .expect("draw");
        buf
    }

    /// alpha=255：全块应压到近黑——同时确认字形真的画出来了（否则下一条测了个寂寞）。
    #[test]
    fn opaque_text_is_near_black() {
        let d = darkest_r(&draw_block(255));
        assert!(d < 64, "不透明黑块中心应近黑，实得 {d}");
    }

    /// alpha=128：同一个全块应落在中灰，而非近黑。
    ///
    /// 丢弃 `color[3]` 的实现在此会得到近黑。区间放宽到 96..=176 以容纳覆盖率与 ClearType 差异。
    #[test]
    fn half_alpha_text_blends_to_midtone() {
        let d = darkest_r(&draw_block(128));
        assert!(
            (96..=176).contains(&d),
            "50% alpha 黑块应混成中灰（96..=176），实得 {d}——落在近黑说明 alpha 又被丢了"
        );
    }

    /// 单调性：alpha 越低，字越淡。比固定区间更稳，不受字体覆盖率影响。
    #[test]
    fn lower_alpha_yields_lighter_text() {
        let opaque = darkest_r(&draw_block(255));
        let half = darkest_r(&draw_block(128));
        let faint = darkest_r(&draw_block(48));
        assert!(
            opaque < half && half < faint,
            "alpha 越低字应越淡，实得 255→{opaque} 128→{half} 48→{faint}"
        );
    }
}

// 分段着色的像素级验证（见 docs/design/text-span-colors.md）：需要真实 DirectWrite，gate 到 Windows。
// 可在 Linux 上经 `cargo xwin test` + wine 跑，须 `--test-threads=1`（并发建 COM 工厂会让 wine 崩）。
#[cfg(all(test, windows))]
mod span_color_tests {
    use super::{ColorRun, TextRenderer, TextStyle};

    const W: u32 = 200;
    const H: u32 = 60;
    const SIZE: f32 = 32.0;
    const RED: [u8; 4] = [220, 0, 0, 255];
    const BLUE: [u8; 4] = [0, 0, 220, 255];

    fn tr() -> TextRenderer {
        TextRenderer::new("Microsoft YaHei UI", SIZE).expect("建 TextRenderer")
    }

    fn ts() -> TextStyle<'static> {
        TextStyle::new(SIZE)
    }

    /// 整块填同一个 BGRA 预乘像素。
    fn canvas(px: [u8; 4]) -> Vec<u8> {
        px.repeat((W * H) as usize)
    }

    fn run(start: u32, end: u32, rgba: [u8; 4]) -> ColorRun {
        ColorRun { start, end, rgba }
    }

    fn draw_runs(r: &TextRenderer, buf: &mut [u8], x: f32, text: &str, runs: &[ColorRun]) {
        r.draw_runs(buf, W, H, x, 4.0, text, &ts(), [0, 0, 0, 255], runs)
            .expect("draw_runs");
    }

    /// 两块缓冲里不同的像素下标。
    fn diff_px(a: &[u8], b: &[u8]) -> Vec<usize> {
        (0..(W * H) as usize)
            .filter(|&i| a[i * 4..i * 4 + 4] != b[i * 4..i * 4 + 4])
            .collect()
    }

    /// ① 非空：画了东西。后面几条「相等」断言在什么都没画时会平凡成立，先把这条钉住。
    #[test]
    fn draw_runs_changes_pixels() {
        let r = tr();
        let bg = canvas([255, 255, 255, 255]);
        let mut buf = bg.clone();
        draw_runs(
            &r,
            &mut buf,
            4.0,
            "abcd",
            &[run(0, 2, RED), run(2, 4, BLUE)],
        );
        assert!(!diff_px(&bg, &buf).is_empty(), "draw_runs 应改动像素");
    }

    /// ② 多个 effect 全取基色 ⇒ 与不带 effect 的 `draw` 逐字节相同，不透明底与半透明底都比。
    ///
    /// 区间边界落在空格上：effect 切段后相邻两字的抗锯齿边若落进同一像素可差 1，那是
    /// DirectWrite 自身的分段行为；空格隔开后墨迹互不相邻。
    #[test]
    fn base_color_effects_equal_plain_draw() {
        let r = tr();
        let text = "ab cd ef";
        let black = [0, 0, 0, 255];
        for bg_px in [[255, 255, 255, 255], [90, 90, 90, 200]] {
            let mut plain = canvas(bg_px);
            r.draw(&mut plain, W, H, 4.0, 4.0, text, &ts(), black)
                .expect("draw");
            let mut runs = canvas(bg_px);
            draw_runs(
                &r,
                &mut runs,
                4.0,
                text,
                &[run(0, 2, black), run(3, 5, black), run(6, 8, black)],
            );
            assert!(!diff_px(&canvas(bg_px), &plain).is_empty(), "应画出字形");
            assert_eq!(
                diff_px(&plain, &runs),
                Vec::<usize>::new(),
                "底色 {bg_px:?}：全取基色的 effect 必须与无 effect 逐字节相同"
            );
        }
    }

    /// ③ 色相：红 `ab` + 蓝 `cd`，各自字形的 x 区间内，改动像素以本段颜色为主。
    ///
    /// 挡「effect 设上了但颜色反查错位或全退回基色」，那种情况下①②照样绿。
    #[test]
    fn each_run_is_drawn_in_its_own_hue() {
        let r = tr();
        let x0 = 4.0;
        let split = x0 + r.measure("ab", &ts()).width;
        let bg = canvas([255, 255, 255, 255]);
        let mut buf = bg.clone();
        draw_runs(&r, &mut buf, x0, "abcd", &[run(0, 2, RED), run(2, 4, BLUE)]);
        // (偏红, 偏蓝) 像素数，按左右半分开。BGRA：[0]=B、[2]=R。
        let (mut left, mut right) = ((0, 0), (0, 0));
        for i in diff_px(&bg, &buf) {
            let (b, red) = (buf[i * 4] as i32, buf[i * 4 + 2] as i32);
            let side = if ((i as u32 % W) as f32) < split {
                &mut left
            } else {
                &mut right
            };
            if red > b + 30 {
                side.0 += 1;
            } else if b > red + 30 {
                side.1 += 1;
            }
        }
        assert!(
            left.0 > 20 && left.0 > left.1 * 4,
            "左半（红段）应以红为主：红 {} 蓝 {}",
            left.0,
            left.1
        );
        assert!(
            right.1 > 20 && right.1 > right.0 * 4,
            "右半（蓝段）应以蓝为主：红 {} 蓝 {}",
            right.0,
            right.1
        );
    }

    /// ④ 半透明底 + 两种 alpha：多遍绘制 ≡ 「逐段单独画在不透明底上、合成后再统一预乘一次」。
    ///
    /// 守 `draw_runs` 文档里的二次预乘。参照在不透明底上合成、最后一次性预乘；底取半透明黑
    /// （预乘值恒为 0），比对可逐字节。二次预乘只在后一遍碰到前一遍的像素处显形，故先断言
    /// 共同像素存在。文本取 `_j`（`j` 下伸部回勾到下划线下）；别换成两个紧挨的全块字，wine 的
    /// DirectWrite 不做抗锯齿，那样一个共同像素都没有。
    #[test]
    fn multi_pass_equals_per_run_composite() {
        let r = tr();
        let text = "_j";
        let x0 = 4.0;
        let red_half = [220, 0, 0, 128];
        let hide = |c: [u8; 4]| [c[0], c[1], c[2], 0];
        let only_a = [run(0, 1, red_half), run(1, 2, hide(BLUE))];
        let only_c = [run(0, 1, hide(red_half)), run(1, 2, BLUE)];
        let both = [run(0, 1, red_half), run(1, 2, BLUE)];

        // 参照：不透明黑底上先画 A、再在其上画 C，然后统一按 alpha 128 预乘。
        let opaque = canvas([0, 0, 0, 255]);
        let mut comp = opaque.clone();
        draw_runs(&r, &mut comp, x0, text, &only_a);
        draw_runs(&r, &mut comp, x0, text, &only_c);
        let translucent = canvas([0, 0, 0, 128]);
        let mut expected = translucent.clone();
        for i in diff_px(&opaque, &comp) {
            for c in 0..3 {
                expected[i * 4 + c] = (comp[i * 4 + c] as u32 * 128 / 255) as u8;
            }
        }

        // 前提：两段确有共同覆盖的像素。
        let mut a_alone = opaque.clone();
        draw_runs(&r, &mut a_alone, x0, text, &only_a);
        let mut c_alone = opaque.clone();
        draw_runs(&r, &mut c_alone, x0, text, &only_c);
        let a_px = diff_px(&opaque, &a_alone);
        let shared = diff_px(&opaque, &c_alone)
            .into_iter()
            .filter(|i| a_px.contains(i))
            .count();
        assert!(shared > 0, "两段应有共同覆盖的像素，否则测不出二次预乘");

        let mut got = translucent.clone();
        draw_runs(&r, &mut got, x0, text, &both);
        assert_eq!(
            diff_px(&expected, &got),
            Vec::<usize>::new(),
            "多遍绘制应等于逐段合成后统一预乘一次"
        );

        // 错误做法（每遍各自预乘回写）确实会被本用例抓到。
        let mut naive = translucent.clone();
        draw_runs(&r, &mut naive, x0, text, &only_a);
        draw_runs(&r, &mut naive, x0, text, &only_c);
        assert!(
            !diff_px(&expected, &naive).is_empty(),
            "逐遍预乘回写的错误做法应与参照不同，否则本用例没有鉴别力"
        );
    }

    /// effect 反查全部失败（运行时换了指针）且区间全覆盖时，字仍按基色画出来。
    ///
    /// 全覆盖时基色组不存在，兜底若只挂在基色组上整段文字一个像素都不画。
    #[test]
    fn failed_effect_lookup_still_draws_in_base_color() {
        let r = tr();
        let text = "ab cd";
        let black = [0, 0, 0, 255];
        let bg = canvas([255, 255, 255, 255]);
        let mut plain = bg.clone();
        r.draw(&mut plain, W, H, 4.0, 4.0, text, &ts(), black)
            .expect("draw");
        r.break_effect_lookup.set(true);
        let mut buf = bg.clone();
        // 区间边界落在空格上，理由同 `base_color_effects_equal_plain_draw`。
        draw_runs(&r, &mut buf, 4.0, text, &[run(0, 2, RED), run(2, 5, BLUE)]);
        assert!(!diff_px(&bg, &buf).is_empty(), "反查失败时字不能丢");
        // 判「按基色画」直接对拍整段基色的 draw：按色相判会被 ClearType 的彩边误伤
        // （真 Windows 上黑字边缘本就偏红偏蓝）。
        assert_eq!(
            diff_px(&plain, &buf),
            Vec::<usize>::new(),
            "反查失败应按基色画，与整段基色的 draw 逐字节相同"
        );
    }

    /// ⑤ 颜色只进绘制：`draw_runs` 不改测量结果，也不往测量缓存里塞条目。
    #[test]
    fn draw_runs_leaves_measure_untouched() {
        let r = tr();
        let text = "abcd你好";
        let before = r.measure(text, &ts());
        let entries = r.measure_cache_len();
        let mut buf = canvas([255, 255, 255, 255]);
        draw_runs(&r, &mut buf, 4.0, text, &[run(0, 2, RED), run(4, 7, BLUE)]);
        assert_eq!(r.measure_cache_len(), entries, "draw_runs 不应写测量缓存");
        let after = r.measure(text, &ts());
        assert_eq!(
            (before.width, before.height),
            (after.width, after.height),
            "draw_runs 前后测量应相同"
        );
    }
}

// 测量缓存的接线测试：从公开测量入口进，用缓存条目数确认真的被查过、写过（键本身由跨平台的
// `measure_key_tests` 守）。需要真实 DirectWrite，gate 到 Windows。
#[cfg(all(test, windows))]
mod measure_cache_tests {
    use super::{TextRenderer, TextStyle};

    fn tr() -> TextRenderer {
        TextRenderer::new("微软雅黑", 14.0).expect("建 DirectWrite TextRenderer")
    }

    /// 默认样式 + 指定字号。
    fn ts(size: f32) -> TextStyle<'static> {
        TextStyle::new(size)
    }

    /// 测量结果入缓存，重复测量命中而不新增条目。
    #[test]
    fn repeated_measure_hits_cache() {
        let r = tr();
        assert_eq!(r.measure_cache_len(), 0, "起手应为空");
        let a = r.measure("你好", &ts(14.0));
        assert_eq!(r.measure_cache_len(), 1, "首次测量应入缓存");
        let b = r.measure("你好", &ts(14.0));
        assert_eq!(r.measure_cache_len(), 1, "重复测量应命中，不得新增");
        assert_eq!(a.width, b.width, "命中值须与首次一致");
        assert_eq!(a.height, b.height);
    }

    /// 空串走的是提前返回，不该占用缓存条目。
    #[test]
    fn empty_text_does_not_populate_cache() {
        let r = tr();
        let _ = r.measure("", &ts(14.0));
        assert_eq!(r.measure_cache_len(), 0);
    }

    /// 换字体族清空缓存——键里 `None` 表示"用全局 family"，全局一换这些条目就失效了。
    #[test]
    fn set_font_family_clears_cache() {
        let mut r = tr();
        let _ = r.measure("你好", &ts(14.0));
        assert_eq!(r.measure_cache_len(), 1);
        r.set_font_family("宋体");
        assert_eq!(r.measure_cache_len(), 0, "换字体族须清空测量缓存");
    }

    /// 不同字号各占一条（键含字号），且两者宽度确有差异——顺带证明缓存没把它们混为一谈。
    #[test]
    fn distinct_sizes_are_cached_separately() {
        let r = tr();
        let small = r.measure("你好", &ts(12.0));
        let large = r.measure("你好", &ts(24.0));
        assert_eq!(r.measure_cache_len(), 2, "两种字号应各占一条");
        assert!(
            large.width > small.width,
            "24px 应宽于 12px（得 {} vs {}）",
            large.width,
            small.width
        );
    }
}

#[cfg(all(test, mock_text))]
mod tests {
    use super::TextRenderer;

    #[test]
    fn mock_measure_empty_is_zero_width() {
        let tr = TextRenderer::new("any", 20.0).unwrap();
        let m = tr.measure_text("");
        assert_eq!(m.width, 0.0);
        assert!(m.height > 0.0);
    }

    #[test]
    fn mock_measure_scales_with_char_count() {
        let tr = TextRenderer::new("any", 20.0).unwrap();
        let one = tr.measure_text("中").width;
        let three = tr.measure_text("中文字").width;
        assert!(three > one);
        assert!((three - one * 3.0).abs() < 1e-3);
    }

    #[test]
    fn mock_draw_text_is_ok() {
        let tr = TextRenderer::new("any", 16.0).unwrap();
        let mut buf = vec![0u8; 8 * 8 * 4];
        assert!(
            tr.draw_text(&mut buf, 8, 8, 0.0, 0.0, "x", [0, 0, 0, 255])
                .is_ok()
        );
    }

    #[test]
    fn mock_draw_runs_with_only_invalid_runs_is_plain_draw() {
        use super::{ColorRun, TextStyle};
        let tr = TextRenderer::new("any", 16.0).unwrap();
        let mut buf = vec![0u8; 8 * 8 * 4];
        let bad = [ColorRun {
            start: 1,
            end: 2,
            rgba: [255, 0, 0, 255],
        }];
        let ts = TextStyle::new(16.0);
        tr.draw_runs(&mut buf, 8, 8, 0.0, 0.0, "你", &ts, [0; 4], &bad)
            .unwrap();
        tr.draw(&mut buf, 8, 8, 0.0, 0.0, "你", &ts, [0; 4])
            .unwrap();
        let log = tr.take_draw_log();
        assert_eq!(log.len(), 2);
        assert_eq!(log[0], log[1], "全非法区间应与 draw 记录逐字相同");
    }
}
