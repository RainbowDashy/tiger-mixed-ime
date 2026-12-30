//! 文本渲染后端（Windows DirectWrite 与非桌面 mock 引擎）。

pub use super::{ColorRun, TextBackend, TextMetrics, TextRenderer, TextStyle};

#[cfg(windows)]
pub use imp::DWriteEngine;
#[cfg(mock_text)]
pub use mock::MockEngine;

#[cfg(windows)]
mod imp {
    use super::super::{PlatformTextEngine, measure_key, utf16_runs};
    use super::{ColorRun, TextMetrics, TextStyle};
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::ffi::c_void;

    use windows::Win32::Foundation::{BOOL, COLORREF, DWRITE_E_NOCOLOR, FALSE};
    use windows::Win32::Graphics::DirectWrite::*;
    use windows::Win32::Graphics::Gdi::{DIBSECTION, GetCurrentObject, GetObjectW, OBJ_BITMAP};
    use windows::core::{Interface, PCWSTR, implement};

    const MEASURE_CACHE_CAP: usize = 4096;

    macro_rules! impl_pixel_snapping {
        ($ty:ident) => {
            #[allow(non_snake_case)]
            impl IDWritePixelSnapping_Impl for $ty {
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
                            *transform = DWRITE_MATRIX { m11: 1.0, m22: 1.0, ..Default::default() };
                        }
                    }
                    Ok(())
                }
                fn GetPixelsPerDip(&self, _ctx: *const c_void) -> windows::core::Result<f32> {
                    Ok(1.0)
                }
            }
        };
    }

    macro_rules! dwrite_noop_draws {
        () => {
            fn DrawUnderline(&self, _: *const c_void, _: f32, _: f32, _: *const DWRITE_UNDERLINE, _: Option<&windows::core::IUnknown>) -> windows::core::Result<()> { Ok(()) }
            fn DrawStrikethrough(&self, _: *const c_void, _: f32, _: f32, _: *const DWRITE_STRIKETHROUGH, _: Option<&windows::core::IUnknown>) -> windows::core::Result<()> { Ok(()) }
            fn DrawInlineObject(&self, _: *const c_void, _: f32, _: f32, _: Option<&IDWriteInlineObject>, _: BOOL, _: BOOL, _: Option<&windows::core::IUnknown>) -> windows::core::Result<()> { Ok(()) }
        };
    }

    struct Surface {
        target: IDWriteBitmapRenderTarget,
        renderer: IDWriteTextRenderer,
        width: u32,
        height: u32,
    }

    fn localized(strings: &IDWriteLocalizedStrings) -> Vec<(String, String)> {
        let mut out = Vec::new();
        unsafe {
            for i in 0..strings.GetCount() {
                let loc = strings.GetLocaleNameLength(i).ok().and_then(|len| {
                    let mut buf = vec![0u16; len as usize + 1];
                    strings.GetLocaleName(i, &mut buf).ok().map(|_| String::from_utf16_lossy(&buf[..len as usize]))
                });
                let name = strings.GetStringLength(i).ok().and_then(|len| {
                    let mut buf = vec![0u16; len as usize + 1];
                    strings.GetString(i, &mut buf).ok().map(|_| String::from_utf16_lossy(&buf[..len as usize]))
                });
                if let (Some(l), Some(n)) = (loc, name) {
                    out.push((l, n));
                }
            }
        }
        out
    }

    fn informational(font: &IDWriteFont, id: DWRITE_INFORMATIONAL_STRING_ID) -> Vec<(String, String)> {
        unsafe {
            let (mut strings, mut exists) = (None, BOOL(0));
            if font.GetInformationalStrings(id, &mut strings, &mut exists).is_err() || !exists.as_bool() {
                return Vec::new();
            }
            strings.map(|s| localized(&s)).unwrap_or_default()
        }
    }

    fn wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    type LineProbeKey = (u32, i32, String);

    pub struct DWriteEngine {
        family: Vec<u16>,
        locale: Vec<u16>,
        font_size: f32,
        factory: IDWriteFactory,
        factory2: Option<IDWriteFactory2>,
        gdi_interop: IDWriteGdiInterop,
        params: IDWriteRenderingParams,
        formats: RefCell<HashMap<u32, IDWriteTextFormat>>,
        measure_cache: RefCell<HashMap<u64, TextMetrics>>,
        surface: RefCell<Option<Surface>>,
        line_heights: RefCell<HashMap<LineProbeKey, (f32, f32)>>,
        #[cfg(test)]
        pub(crate) break_effect_lookup: std::cell::Cell<bool>,
    }

    impl DWriteEngine {
        #[cfg(test)]
        pub(crate) fn measure_cache_len(&self) -> usize {
            self.measure_cache.borrow().len()
        }

        fn ensure_format(&self, size: f32) -> Result<IDWriteTextFormat, String> {
            let key = size.max(1.0).round() as u32;
            if let Some(f) = self.formats.borrow().get(&key) {
                return Ok(f.clone());
            }
            unsafe {
                let fmt = self
                    .factory
                    .CreateTextFormat(
                        PCWSTR(self.family.as_ptr()), None, DWRITE_FONT_WEIGHT(400),
                        DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL,
                        key as f32, PCWSTR(self.locale.as_ptr()),
                    )
                    .map_err(|e| format!("CreateTextFormat: {e}"))?;
                self.formats.borrow_mut().insert(key, fmt.clone());
                Ok(fmt)
            }
        }

        fn line_height_for(&self, fmt: &IDWriteTextFormat, family: Option<&str>, weight: i32, size_key: u32) -> Option<(f32, f32)> {
            let key = (size_key, weight, family.unwrap_or("").to_string());
            if let Some(v) = self.line_heights.borrow().get(&key) {
                return Some(*v);
            }
            let probe: Vec<u16> = "中a".encode_utf16().collect();
            let (h, baseline) = unsafe {
                let layout = self.factory.CreateTextLayout(&probe, fmt, f32::MAX / 2.0, f32::MAX / 2.0).ok()?;
                let _ = layout.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
                let full = DWRITE_TEXT_RANGE { startPosition: 0, length: probe.len() as u32 };
                if weight > 0 && weight != 400 {
                    let _ = layout.SetFontWeight(DWRITE_FONT_WEIGHT(weight), full);
                }
                if let Some(fam) = family {
                    let famw = wide_nul(fam);
                    let _ = layout.SetFontFamilyName(PCWSTR(famw.as_ptr()), full);
                }
                let (mut lm, mut n) = ([DWRITE_LINE_METRICS::default()], 0u32);
                layout.GetLineMetrics(Some(&mut lm), &mut n).ok()?;
                (lm[0].height, lm[0].baseline)
            };
            if h <= 0.0 || baseline <= 0.0 || baseline > h {
                return None;
            }
            self.line_heights.borrow_mut().insert(key, (h, baseline));
            Some((h, baseline))
        }

        fn create_layout(&self, text: &str, ts: &TextStyle, max_w: f32, max_h: f32) -> Result<IDWriteTextLayout, String> {
            let fmt = self.ensure_format(ts.size)?;
            let wide: Vec<u16> = text.encode_utf16().collect();
            unsafe {
                let layout = self
                    .factory
                    .CreateTextLayout(&wide, &fmt, max_w.max(1.0), max_h.max(1.0))
                    .map_err(|e| format!("CreateTextLayout: {e}"))?;
                let _ = layout.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
                let full = DWRITE_TEXT_RANGE { startPosition: 0, length: wide.len() as u32 };
                if ts.weight > 0 && ts.weight != 400 {
                    let _ = layout.SetFontWeight(DWRITE_FONT_WEIGHT(ts.weight), full);
                }
                let base = ts.family.filter(|s| !s.trim().is_empty());
                if let Some(fam) = base {
                    let famw = wide_nul(fam);
                    let _ = layout.SetFontFamilyName(PCWSTR(famw.as_ptr()), full);
                }
                let size_key = ts.size.max(1.0).round() as u32;
                if let Some((line, baseline)) = self.line_height_for(&fmt, base, ts.weight, size_key) {
                    let _ = layout.SetLineSpacing(DWRITE_LINE_SPACING_METHOD_UNIFORM, line, baseline);
                }
                Ok(layout)
            }
        }

        fn measure_layout(&self, text: &str, ts: &TextStyle) -> Option<TextMetrics> {
            let layout = self.create_layout(text, ts, f32::MAX / 2.0, f32::MAX / 2.0).ok()?;
            unsafe {
                let mut m = DWRITE_TEXT_METRICS::default();
                layout.GetMetrics(&mut m).ok()?;
                Some(TextMetrics {
                    width: m.widthIncludingTrailingWhitespace,
                    height: if m.height > 0.0 { m.height } else { ts.size * 1.2 },
                })
            }
        }

        fn ensure_surface(&self, w: u32, h: u32) -> Result<(), String> {
            let (cur_w, cur_h) = self.surface.borrow().as_ref().map_or((0, 0), |s| (s.width, s.height));
            if cur_w >= w && cur_h >= h {
                return Ok(());
            }
            let (nw, nh) = (w.max(cur_w), h.max(cur_h));
            unsafe {
                let target = self.gdi_interop.CreateBitmapRenderTarget(None, nw, nh)
                    .map_err(|e| format!("CreateBitmapRenderTarget: {e}"))?;
                target.SetPixelsPerDip(1.0).map_err(|e| format!("SetPixelsPerDip: {e}"))?;
                let renderer: IDWriteTextRenderer = GlyphRenderer {
                    target: target.clone(),
                    params: self.params.clone(),
                    factory2: self.factory2.clone(),
                }
                .into();
                *self.surface.borrow_mut() = Some(Surface { target, renderer, width: nw, height: nh });
            }
            Ok(())
        }

        unsafe fn dib_bits<'a>(surface: &'a Surface, h: usize) -> Result<(&'a mut [u8], usize), String> {
            unsafe {
                let memdc = surface.target.GetMemoryDC();
                let hbmp = GetCurrentObject(memdc, OBJ_BITMAP);
                let mut ds = DIBSECTION::default();
                let n = GetObjectW(hbmp, std::mem::size_of::<DIBSECTION>() as i32, Some(&mut ds as *mut _ as *mut c_void));
                if n == 0 || ds.dsBm.bmBits.is_null() {
                    return Err("GetObjectW(DIBSECTION) failed".into());
                }
                let stride = ds.dsBm.bmWidthBytes as usize;
                Ok((std::slice::from_raw_parts_mut(ds.dsBm.bmBits as *mut u8, stride * h), stride))
            }
        }

        unsafe fn text_bbox(layout: &IDWriteTextLayout, x: f32, y: f32, w: usize, h: usize) -> Option<(usize, usize, usize, usize)> {
            let mut tm = DWRITE_TEXT_METRICS::default();
            let _ = unsafe { layout.GetMetrics(&mut tm) };
            const M: f32 = 2.0;
            let cx0 = (x + tm.left - M).floor().max(0.0) as usize;
            let cy0 = (y + tm.top - M).floor().max(0.0) as usize;
            let cx1 = ((x + tm.left + tm.widthIncludingTrailingWhitespace + M).ceil().max(0.0) as usize).min(w);
            let cy1 = ((y + tm.top + tm.height + M).ceil().max(0.0) as usize).min(h);
            (cx0 < cx1 && cy0 < cy1).then_some((cx0, cy0, cx1, cy1))
        }

        fn effect_key(&self, e: &windows::core::IUnknown) -> usize {
            let p = e.as_raw() as usize;
            #[cfg(test)]
            if self.break_effect_lookup.get() {
                return p ^ 1;
            }
            p
        }
    }

    impl PlatformTextEngine for DWriteEngine {
        fn new(font_family: &str, font_size: f32) -> Result<Self, String> {
            unsafe {
                let factory: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)
                    .map_err(|e| format!("DWriteCreateFactory: {e}"))?;
                let gdi_interop = factory.GetGdiInterop().map_err(|e| format!("GetGdiInterop: {e}"))?;
                let params = factory.CreateRenderingParams().map_err(|e| format!("CreateRenderingParams: {e}"))?;
                let factory2: Option<IDWriteFactory2> = factory.cast().ok();
                Ok(Self {
                    family: wide_nul(font_family),
                    locale: wide_nul("zh-cn"),
                    font_size,
                    factory,
                    factory2,
                    gdi_interop,
                    params,
                    formats: RefCell::new(HashMap::new()),
                    measure_cache: RefCell::new(HashMap::new()),
                    line_heights: RefCell::new(HashMap::new()),
                    surface: RefCell::new(None),
                    #[cfg(test)]
                    break_effect_lookup: std::cell::Cell::new(false),
                })
            }
        }

        fn base_size(&self) -> f32 { self.font_size }
        fn set_base_size(&mut self, size: f32) { self.font_size = size; }

        fn set_font_family(&mut self, font_family: &str) {
            self.family = wide_nul(font_family);
            self.formats.borrow_mut().clear();
            self.measure_cache.borrow_mut().clear();
            self.line_heights.borrow_mut().clear();
        }

        fn family_exists(&self, family: &str) -> Option<bool> {
            let name = family.trim();
            if name.is_empty() { return None; }
            unsafe {
                let mut collection: Option<IDWriteFontCollection> = None;
                self.factory.GetSystemFontCollection(&mut collection, false).ok()?;
                let w = wide_nul(name);
                let (mut idx, mut exists) = (0u32, BOOL(0));
                collection?.FindFamilyName(PCWSTR(w.as_ptr()), &mut idx, &mut exists).ok()?;
                Some(exists.as_bool())
            }
        }

        fn find_face(&self, name: &str) -> Option<(String, i32)> {
            use crate::text::font_name::{font_name_eq, pick_localized_name};
            let name = name.trim();
            if name.is_empty() { return None; }
            unsafe {
                let mut collection: Option<IDWriteFontCollection> = None;
                self.factory.GetSystemFontCollection(&mut collection, false).ok()?;
                let collection = collection?;
                let mut best: Option<(String, i32, bool)> = None;
                for fi in 0..collection.GetFontFamilyCount() {
                    let Ok(family) = collection.GetFontFamily(fi) else { continue };
                    let family_name = || family.GetFamilyNames().ok().and_then(|n| pick_localized_name(&localized(&n)));
                    for i in 0..family.GetFontCount() {
                        let Ok(font) = family.GetFont(i) else { continue };
                        if font.GetSimulations() != DWRITE_FONT_SIMULATIONS_NONE { continue; }
                        let weight = font.GetWeight().0;
                        if informational(&font, DWRITE_INFORMATIONAL_STRING_FULL_NAME).iter().any(|(_, n)| font_name_eq(n, name)) {
                            return family_name().map(|f| (f, weight));
                        }
                        if informational(&font, DWRITE_INFORMATIONAL_STRING_WIN32_FAMILY_NAMES).iter().any(|(_, n)| font_name_eq(n, name)) {
                            let italic = font.GetStyle() != DWRITE_FONT_STYLE_NORMAL;
                            if best.as_ref().is_none_or(|(_, w, it)| (italic, (weight - 400).abs()) < (*it, (*w - 400).abs()))
                                && let Some(f) = family_name()
                            {
                                best = Some((f, weight, italic));
                            }
                        }
                    }
                }
                best.map(|(f, w, _)| (f, w))
            }
        }

        fn release_surface(&self) {
            *self.surface.borrow_mut() = None;
        }

        fn measure(&self, text: &str, ts: &TextStyle) -> TextMetrics {
            if text.is_empty() {
                return TextMetrics { width: 0.0, height: ts.size * 1.2 };
            }
            let key = measure_key(text, ts);
            if let Some(m) = self.measure_cache.borrow().get(&key) {
                return m.clone();
            }
            let Some(m) = self.measure_layout(text, ts) else {
                return TextMetrics { width: text.chars().count() as f32 * ts.size * 0.6, height: ts.size * 1.2 };
            };
            let mut c = self.measure_cache.borrow_mut();
            if c.len() >= MEASURE_CACHE_CAP { c.clear(); }
            c.insert(key, m.clone());
            m
        }

        fn draw(&self, buf: &mut [u8], buf_width: u32, buf_height: u32, x: f32, y: f32, text: &str, ts: &TextStyle, color: [u8; 4]) -> Result<(), String> {
            if text.is_empty() || buf_width == 0 || buf_height == 0 { return Ok(()); }
            let (w, h) = (buf_width as usize, buf_height as usize);
            if buf.len() < w * h * 4 { return Err("buffer too small".into()); }
            self.ensure_surface(buf_width, buf_height)?;
            let surface_ref = self.surface.borrow();
            let surface = surface_ref.as_ref().ok_or("no surface")?;

            unsafe {
                let (dib, stride) = Self::dib_bits(surface, h)?;
                let dc = DrawCtx::solid(colorref(color));
                let layout = self.create_layout(text, ts, buf_width as f32, buf_height as f32)?;
                let Some((cx0, cy0, cx1, cy1)) = Self::text_bbox(&layout, x, y, w, h) else { return Ok(()) };

                for row in cy0..cy1 {
                    for col in cx0..cx1 {
                        let (s, d) = ((row * w + col) * 4, row * stride + col * 4);
                        dib[d..d + 3].copy_from_slice(&buf[s..s + 3]);
                        dib[d + 3] = 255;
                    }
                }
                layout.Draw(Some(&dc as *const DrawCtx as *const c_void), &surface.renderer, x, y)
                    .map_err(|e| format!("TextLayout::Draw: {e}"))?;

                let fa = color[3] as u32;
                let mix = |n: u8, b: u8| ((n as u32 * fa + b as u32 * (255 - fa)) / 255) as u8;
                for row in cy0..cy1 {
                    for col in cx0..cx1 {
                        let (s, d) = ((row * w + col) * 4, row * stride + col * 4);
                        if dib[d..d + 3] == buf[s..s + 3] { continue; }
                        let a = buf[s + 3] as u32;
                        for c in 0..3 {
                            buf[s + c] = (mix(dib[d + c], buf[s + c]) as u32 * a / 255) as u8;
                        }
                    }
                }
            }
            Ok(())
        }

        fn draw_runs(&self, buf: &mut [u8], buf_width: u32, buf_height: u32, x: f32, y: f32, text: &str, ts: &TextStyle, color: [u8; 4], runs: &[ColorRun]) -> Result<(), String> {
            let spans = utf16_runs(text, runs);
            if spans.is_empty() {
                return self.draw(buf, buf_width, buf_height, x, y, text, ts, color);
            }
            if buf_width == 0 || buf_height == 0 { return Ok(()); }
            let (w, h) = (buf_width as usize, buf_height as usize);
            if buf.len() < w * h * 4 { return Err("buffer too small".into()); }
            self.ensure_surface(buf_width, buf_height)?;
            let surface_ref = self.surface.borrow();
            let surface = surface_ref.as_ref().ok_or("no surface")?;

            unsafe {
                let (dib, stride) = Self::dib_bits(surface, h)?;
                let layout = self.create_layout(text, ts, buf_width as f32, buf_height as f32)?;
                let (mut colors, mut effects): (Vec<[u8; 4]>, Vec<windows::core::IUnknown>) = (Vec::new(), Vec::new());
                let mut covered = vec![false; text.encode_utf16().count()];
                for &(start, len, rgba) in &spans {
                    let i = match colors.iter().position(|c| *c == rgba) {
                        Some(i) => i,
                        None => {
                            let e = self.factory.CreateTypography()
                                .and_then(|t| t.cast::<windows::core::IUnknown>())
                                .map_err(|e| format!("CreateTypography: {e}"))?;
                            colors.push(rgba);
                            effects.push(e);
                            colors.len() - 1
                        }
                    };
                    layout.SetDrawingEffect(&effects[i], DWRITE_TEXT_RANGE { startPosition: start, length: len })
                        .map_err(|e| format!("SetDrawingEffect: {e}"))?;
                    covered[start as usize..(start + len) as usize].fill(true);
                }
                let base_used = covered.iter().any(|c| !c);
                let mut alphas: Vec<u8> = Vec::new();
                for a in base_used.then_some(color[3]).into_iter().chain(colors.iter().map(|c| c[3])) {
                    if a > 0 && !alphas.contains(&a) { alphas.push(a); }
                }
                let Some((cx0, cy0, cx1, cy1)) = Self::text_bbox(&layout, x, y, w, h) else { return Ok(()) };
                let bw = cx1 - cx0;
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
                    for row in cy0..cy1 {
                        for col in cx0..cx1 {
                            let d = row * stride + col * 4;
                            let k = ((row - cy0) * bw + col - cx0) * 3;
                            dib[d..d + 3].copy_from_slice(&scratch[k..k + 3]);
                            dib[d + 3] = 255;
                        }
                    }
                    let dc = DrawCtx {
                        base: colorref(color),
                        base_on: base_used && color[3] == a,
                        fallback_on: pass == 0,
                        effects: colors.iter().zip(&effects).map(|(c, e)| (self.effect_key(e), colorref(*c), c[3] == a)).collect(),
                    };
                    layout.Draw(Some(&dc as *const DrawCtx as *const c_void), &surface.renderer, x, y)
                        .map_err(|e| format!("TextLayout::Draw: {e}"))?;
                    let fa = a as u32;
                    let mix = |n: u8, b: u8| ((n as u32 * fa + b as u32 * (255 - fa)) / 255) as u8;
                    for row in cy0..cy1 {
                        for col in cx0..cx1 {
                            let d = row * stride + col * 4;
                            let i = (row - cy0) * bw + col - cx0;
                            let k = i * 3;
                            if dib[d..d + 3] == scratch[k..k + 3] { continue; }
                            for c in 0..3 { scratch[k + c] = mix(dib[d + c], scratch[k + c]); }
                            touched[i] = true;
                        }
                    }
                }
                for row in cy0..cy1 {
                    for col in cx0..cx1 {
                        let i = (row - cy0) * bw + col - cx0;
                        if !touched[i] { continue; }
                        let s = (row * w + col) * 4;
                        let a = buf[s + 3] as u32;
                        for c in 0..3 { buf[s + c] = (scratch[i * 3 + c] as u32 * a / 255) as u8; }
                    }
                }
            }
            Ok(())
        }
    }

    fn colorref(c: [u8; 4]) -> u32 {
        (c[0] as u32) | ((c[1] as u32) << 8) | ((c[2] as u32) << 16)
    }

    struct DrawCtx {
        base: u32,
        base_on: bool,
        fallback_on: bool,
        effects: Vec<(usize, u32, bool)>,
    }

    impl DrawCtx {
        fn solid(colorref: u32) -> Self {
            Self { base: colorref, base_on: true, fallback_on: true, effects: Vec::new() }
        }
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

    fn color_f_to_colorref(c: DWRITE_COLOR_F) -> COLORREF {
        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
        COLORREF((q(c.b) << 16) | (q(c.g) << 8) | q(c.r))
    }

    #[implement(IDWriteTextRenderer)]
    struct GlyphRenderer {
        target: IDWriteBitmapRenderTarget,
        params: IDWriteRenderingParams,
        factory2: Option<IDWriteFactory2>,
    }

    impl_pixel_snapping!(GlyphRenderer_Impl);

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
                match unsafe { &*(ctx as *const DrawCtx) }.pick(effect) {
                    Some(c) => c,
                    None => return Ok(()),
                }
            };
            if let Some(f2) = &self.factory2 {
                let desc_opt = (!desc.is_null()).then_some(desc);
                match unsafe { f2.TranslateColorGlyphRun(baseline_x, baseline_y, glyph_run, desc_opt, measuring_mode, None, 0) } {
                    Ok(en) => {
                        unsafe {
                            while let Ok(more) = en.MoveNext() {
                                if !more.as_bool() { break; }
                                let Ok(run_ptr) = en.GetCurrentRun() else { break };
                                if run_ptr.is_null() { break; }
                                let run = &*run_ptr;
                                let color = if run.paletteIndex == 0xFFFF { COLORREF(colorref) } else { color_f_to_colorref(run.runColor) };
                                let _ = self.target.DrawGlyphRun(run.baselineOriginX, run.baselineOriginY, measuring_mode, &run.glyphRun, &self.params, color, None);
                            }
                        }
                        return Ok(());
                    }
                    Err(e) if e.code() == DWRITE_E_NOCOLOR => {}
                    Err(_) => {}
                }
            }
            unsafe {
                self.target.DrawGlyphRun(baseline_x, baseline_y, measuring_mode, glyph_run, &self.params, COLORREF(colorref), None)?;
            }
            Ok(())
        }
        dwrite_noop_draws!();
    }

    #[cfg(test)]
    mod win_tests {
        use super::*;
        use crate::text::TextRenderer;

        #[implement(IDWriteTextRenderer)]
        #[derive(Default)]
        struct EffectRecorder { seen: std::rc::Rc<RefCell<Vec<(u32, usize)>>> }
        impl_pixel_snapping!(EffectRecorder_Impl);

        #[allow(non_snake_case)]
        impl IDWriteTextRenderer_Impl for EffectRecorder_Impl {
            fn DrawGlyphRun(&self, _: *const c_void, _: f32, _: f32, _: DWRITE_MEASURING_MODE, glyph_run: *const DWRITE_GLYPH_RUN, _: *const DWRITE_GLYPH_RUN_DESCRIPTION, effect: Option<&windows::core::IUnknown>) -> windows::core::Result<()> {
                let n = unsafe { glyph_run.as_ref() }.map_or(0, |r| r.glyphCount);
                self.seen.borrow_mut().push((n, effect.map_or(0, |e| e.as_raw() as usize)));
                Ok(())
            }
            dwrite_noop_draws!();
        }

        fn tr(sz: f32) -> TextRenderer { TextRenderer::new("Microsoft YaHei UI", sz).unwrap() }
        fn diff_px(a: &[u8], b: &[u8]) -> Vec<usize> {
            (0..a.len() / 4).filter(|&i| a[i * 4..i * 4 + 4] != b[i * 4..i * 4 + 4]).collect()
        }

        #[test]
        fn effect_reaches_draw_glyph_run_by_identity() {
            let r = tr(16.0);
            let layout = r.0.create_layout("abcd", &TextStyle::new(16.0), 500.0, 100.0).unwrap();
            let seen = std::rc::Rc::new(RefCell::new(Vec::new()));
            let (p1, p2) = unsafe {
                let mk = || -> windows::core::IUnknown { r.0.factory.CreateTypography().unwrap().cast().unwrap() };
                let (e1, e2) = (mk(), mk());
                layout.SetDrawingEffect(&e1, DWRITE_TEXT_RANGE { startPosition: 0, length: 2 }).unwrap();
                layout.SetDrawingEffect(&e2, DWRITE_TEXT_RANGE { startPosition: 2, length: 2 }).unwrap();
                let rec: IDWriteTextRenderer = EffectRecorder { seen: seen.clone() }.into();
                layout.Draw(None, &rec, 0.0, 0.0).unwrap();
                (e1.as_raw() as usize, e2.as_raw() as usize)
            };
            assert_eq!(*seen.borrow(), vec![(2, p1), (2, p2)]);
        }

        #[test]
        fn wrapping_alpha_and_measure_cache() {
            let mut r = tr(16.0);
            let ts = TextStyle::new(16.0);
            let line_h = r.measure("中", &ts).height;
            let mut buf = vec![255u8; 60 * 120 * 4];
            r.draw(&mut buf, 60, 120, 0.0, 0.0, "这是一个很长的候选词条", &ts, [0, 0, 0, 255]).unwrap();
            let bottom = (0..120i32).rfind(|&y| (0..60i32).any(|x| buf[((y * 60 + x) * 4 + 2) as usize] < 128)).unwrap_or(-1);
            assert!(bottom >= 0 && (bottom as f32) <= line_h);
            assert!(r.measure("中文\n第二行", &ts).height > r.measure("中文", &ts).height * 1.5);

            let darkest = |alpha: u8| {
                let mut b = vec![255u8; 48 * 48 * 4];
                tr(32.0).draw(&mut b, 48, 48, 0.0, 0.0, "\u{2588}", &TextStyle::new(32.0), [0, 0, 0, alpha]).unwrap();
                b.as_chunks::<4>().0.iter().map(|p| p[2]).min().unwrap_or(255)
            };
            let (d255, d128, d48) = (darkest(255), darkest(128), darkest(48));
            assert!(d255 < 64 && (96..=176).contains(&d128) && d255 < d128 && d128 < d48);

            r.set_font_family("宋体");
            assert_eq!(r.0.measure_cache_len(), 0);
            let _ = r.measure("", &TextStyle::new(14.0));
            assert_eq!(r.0.measure_cache_len(), 0);
            let a = r.measure("你好", &TextStyle::new(14.0));
            let b = r.measure("你好", &TextStyle::new(14.0));
            assert_eq!((r.0.measure_cache_len(), a.width, a.height), (1, b.width, b.height));
            assert!(r.measure("你好", &TextStyle::new(24.0)).width > a.width);
            assert_eq!(r.0.measure_cache_len(), 2);
        }

        #[test]
        fn span_colors_hue_multipass_and_fallback() {
            const W: u32 = 200;
            const H: u32 = 60;
            const RED: [u8; 4] = [220, 0, 0, 255];
            const BLUE: [u8; 4] = [0, 0, 220, 255];
            let r = tr(32.0);
            let ts = TextStyle::new(32.0);
            let canvas = |px: [u8; 4]| px.repeat((W * H) as usize);
            let run = |start: u32, end: u32, rgba: [u8; 4]| ColorRun { start, end, rgba };

            // Base-color effects equal plain draw on opaque & translucent backgrounds.
            for bg_px in [[255, 255, 255, 255], [90, 90, 90, 200]] {
                let (mut plain, mut runs) = (canvas(bg_px), canvas(bg_px));
                r.draw(&mut plain, W, H, 4.0, 4.0, "ab cd ef", &ts, [0, 0, 0, 255]).unwrap();
                r.draw_runs(&mut runs, W, H, 4.0, 4.0, "ab cd ef", &ts, [0, 0, 0, 255], &[run(0, 2, [0, 0, 0, 255]), run(3, 5, [0, 0, 0, 255]), run(6, 8, [0, 0, 0, 255])]).unwrap();
                assert!(!diff_px(&canvas(bg_px), &plain).is_empty() && diff_px(&plain, &runs).is_empty());
            }

            // Each run draws in its own hue, without touching measure cache.
            let split = 4.0 + r.measure("ab", &ts).width;
            let entries = r.0.measure_cache_len();
            let bg = canvas([255, 255, 255, 255]);
            let mut buf = bg.clone();
            r.draw_runs(&mut buf, W, H, 4.0, 4.0, "abcd", &ts, [0, 0, 0, 255], &[run(0, 2, RED), run(2, 4, BLUE)]).unwrap();
            assert_eq!(r.0.measure_cache_len(), entries);
            let (mut left, mut right) = ((0, 0), (0, 0));
            for i in diff_px(&bg, &buf) {
                let (b, red) = (buf[i * 4] as i32, buf[i * 4 + 2] as i32);
                let side = if ((i as u32 % W) as f32) < split { &mut left } else { &mut right };
                if red > b + 30 { side.0 += 1; } else if b > red + 30 { side.1 += 1; }
            }
            assert!(left.0 > 20 && left.0 > left.1 * 4 && right.1 > 20 && right.1 > right.0 * 4);

            // Multi-pass translucent background equals per-run opaque composite + single premultiply.
            let red_half = [220, 0, 0, 128];
            let hide = |c: [u8; 4]| [c[0], c[1], c[2], 0];
            let opaque = canvas([0, 0, 0, 255]);
            let mut comp = opaque.clone();
            r.draw_runs(&mut comp, W, H, 4.0, 4.0, "_j", &ts, [0, 0, 0, 255], &[run(0, 1, red_half), run(1, 2, hide(BLUE))]).unwrap();
            r.draw_runs(&mut comp, W, H, 4.0, 4.0, "_j", &ts, [0, 0, 0, 255], &[run(0, 1, hide(red_half)), run(1, 2, BLUE)]).unwrap();
            let translucent = canvas([0, 0, 0, 128]);
            let mut expected = translucent.clone();
            for i in diff_px(&opaque, &comp) {
                for c in 0..3 { expected[i * 4 + c] = (comp[i * 4 + c] as u32 * 128 / 255) as u8; }
            }
            let mut got = translucent.clone();
            r.draw_runs(&mut got, W, H, 4.0, 4.0, "_j", &ts, [0, 0, 0, 255], &[run(0, 1, red_half), run(1, 2, BLUE)]).unwrap();
            assert!(diff_px(&expected, &got).is_empty());

            // Broken effect lookup falls back to base color.
            let mut plain = bg.clone();
            r.draw(&mut plain, W, H, 4.0, 4.0, "ab cd", &ts, [0, 0, 0, 255]).unwrap();
            r.0.break_effect_lookup.set(true);
            let mut fb = bg.clone();
            r.draw_runs(&mut fb, W, H, 4.0, 4.0, "ab cd", &ts, [0, 0, 0, 255], &[run(0, 2, RED), run(2, 5, BLUE)]).unwrap();
            assert!(!diff_px(&bg, &fb).is_empty() && diff_px(&plain, &fb).is_empty());
        }
    }
}

#[cfg(mock_text)]
mod mock {
    use super::super::{PlatformTextEngine, utf16_runs};
    use super::{ColorRun, TextMetrics, TextStyle};

    pub struct MockEngine {
        font_size: f32,
        #[cfg(test)]
        draw_log: std::cell::RefCell<Vec<String>>,
    }

    impl MockEngine {
        #[cfg(test)]
        pub(crate) fn take_draw_log(&self) -> Vec<String> {
            std::mem::take(&mut *self.draw_log.borrow_mut())
        }
    }

    impl PlatformTextEngine for MockEngine {
        fn new(_font_family: &str, font_size: f32) -> Result<Self, String> {
            Ok(Self {
                font_size,
                #[cfg(test)]
                draw_log: std::cell::RefCell::new(Vec::new()),
            })
        }
        fn base_size(&self) -> f32 { self.font_size }
        fn set_base_size(&mut self, size: f32) { self.font_size = size; }
        fn set_font_family(&mut self, _font_family: &str) {}
        fn family_exists(&self, _family: &str) -> Option<bool> { None }
        fn measure(&self, text: &str, ts: &TextStyle) -> TextMetrics {
            TextMetrics { width: text.chars().count() as f32 * ts.size * 0.6, height: ts.size * 1.2 }
        }
        #[cfg_attr(not(test), allow(unused_variables))]
        fn draw(&self, _: &mut [u8], _: u32, _: u32, x: f32, y: f32, text: &str, ts: &TextStyle, color: [u8; 4]) -> Result<(), String> {
            #[cfg(test)]
            self.draw_log.borrow_mut().push(format!(
                "draw text={text:?} at=({x:?},{y:?}) size={:?} weight={} family={:?} color={color:?}",
                ts.size, ts.weight, ts.family,
            ));
            Ok(())
        }
        #[cfg_attr(not(test), allow(unused_variables))]
        fn draw_runs(&self, buf: &mut [u8], w: u32, h: u32, x: f32, y: f32, text: &str, ts: &TextStyle, color: [u8; 4], runs: &[ColorRun]) -> Result<(), String> {
            if utf16_runs(text, runs).is_empty() {
                return self.draw(buf, w, h, x, y, text, ts, color);
            }
            #[cfg(test)]
            self.draw_log.borrow_mut().push(format!(
                "draw_runs text={text:?} at=({x:?},{y:?}) size={:?} weight={} family={:?} color={color:?} runs={runs:?}",
                ts.size, ts.weight, ts.family,
            ));
            Ok(())
        }
    }

    #[cfg(test)]
    mod tests {
        use super::super::{ColorRun, TextRenderer, TextStyle};

        #[test]
        fn mock_measure_draw_and_invalid_runs() {
            let tr = TextRenderer::new("any", 20.0).unwrap();
            let empty = tr.measure_text("");
            assert!(empty.width == 0.0 && empty.height > 0.0);
            assert!((tr.measure_text("中文字").width - tr.measure_text("中").width * 3.0).abs() < 1e-3);

            let mut buf = vec![0u8; 8 * 8 * 4];
            let ts = TextStyle::new(16.0);
            let bad = [ColorRun { start: 1, end: 2, rgba: [255, 0, 0, 255] }];
            tr.draw_runs(&mut buf, 8, 8, 0.0, 0.0, "你", &ts, [0; 4], &bad).unwrap();
            tr.draw(&mut buf, 8, 8, 0.0, 0.0, "你", &ts, [0; 4]).unwrap();
            let log = tr.0.take_draw_log();
            assert_eq!(log.len(), 2);
            assert_eq!(log[0], log[1]);
        }
    }
}
