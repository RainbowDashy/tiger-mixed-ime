//! 文字公共类型与文字后端抽象。
//!
//! 平台后端（DirectWrite / CoreText / Linux / mock）在 wind-ui 实现 [`TextBackend`]；
//! 本模块只放它们与 View 共用的平台无关部分。

/// 文本度量信息。
#[derive(Debug, Clone)]
pub struct TextMetrics {
    pub width: f32,
    pub height: f32,
}

/// 一次文字排版所需的全部字体属性。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextStyle<'a> {
    /// 字族名。`None` = 用渲染器的全局字体族。
    pub family: Option<&'a str>,
    /// 字号（设备像素，调用方已按 DPI 缩放）。
    pub size: f32,
    /// 字重（400=常规、700=粗）。`0` = 继承渲染器默认。
    pub weight: i32,
}

impl<'a> TextStyle<'a> {
    pub fn new(size: f32) -> Self {
        Self {
            family: None,
            size,
            weight: 0,
        }
    }

    pub fn with_weight(self, weight: i32) -> Self {
        Self { weight, ..self }
    }

    pub fn with_family(self, family: Option<&'a str>) -> Self {
        Self {
            family: family.filter(|s| !s.trim().is_empty()),
            ..self
        }
    }
}

/// 分段颜色的一段：文本里 `[start, end)` 这段字节区间改用 `rgba`（`[R, G, B, A]`）画。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorRun {
    pub start: u32,
    pub end: u32,
    pub rgba: [u8; 4],
}

impl ColorRun {
    /// 取 `runs` 落在 `[start, end)` 内的部分，并平移成以 `start` 为 0 的偏移。
    ///
    /// 多行绘制按 `\n` 拆行时（如 CoreText `draw_runs`），每行只拿属于自己的那几段颜色。
    pub fn slice(runs: &[ColorRun], start: usize, end: usize) -> Vec<ColorRun> {
        let (s, e) = (start as u32, end as u32);
        runs.iter()
            .filter_map(|r| {
                let (a, b) = (r.start.max(s), r.end.min(e));
                (a < b).then(|| ColorRun {
                    start: a - s,
                    end: b - s,
                    rgba: r.rgba,
                })
            })
            .collect()
    }
}

/// 把字节区间的 [`ColorRun`] 换算成 UTF-16 码元区间 `(起点, 长度, 颜色)`。
pub fn utf16_runs(text: &str, runs: &[ColorRun]) -> Vec<(u32, u32, [u8; 4])> {
    let u16_at = |byte: usize| text[..byte].encode_utf16().count() as u32;
    runs.iter()
        .filter(|r| {
            let (s, e) = (r.start as usize, r.end as usize);
            s < e && e <= text.len() && text.is_char_boundary(s) && text.is_char_boundary(e)
        })
        .map(|r| {
            let s = u16_at(r.start as usize);
            (s, u16_at(r.end as usize) - s, r.rgba)
        })
        .collect()
}

/// 测量缓存键：`(文本, 字号, 字重, 字体族)` 的 64 位哈希。
pub fn measure_key(text: &str, ts: &TextStyle) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut h);
    ts.size.to_bits().hash(&mut h);
    ts.weight.hash(&mut h);
    ts.family.hash(&mut h);
    h.finish()
}

/// View 树排版与绘制所需的文字能力。
pub trait TextBackend {
    /// 未指定字号的文字所用的基准字号（设备像素）。
    fn base_size(&self) -> f32;

    /// 按样式测量整串文字。
    fn measure(&self, text: &str, ts: &TextStyle) -> TextMetrics;

    /// 以 `(x, y)` 为左上角，把文字画进 BGRA 预乘缓冲。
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

    /// 同 [`Self::draw`]，`runs` 覆盖的字节区间改用各自的颜色（只作用于绘制，不参与测量）。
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

/// 本 crate 测试用的文字后端：宽 = 字符数 × 字号 × 0.6，高 = 字号 × 1.2。
#[cfg(test)]
pub(crate) struct MockText {
    font_size: f32,
    draw_log: std::cell::RefCell<Vec<String>>,
}

#[cfg(test)]
impl MockText {
    pub(crate) fn new(_font_family: &str, font_size: f32) -> Result<Self, String> {
        Ok(Self {
            font_size,
            draw_log: std::cell::RefCell::new(Vec::new()),
        })
    }

    pub(crate) fn take_draw_log(&self) -> Vec<String> {
        std::mem::take(&mut *self.draw_log.borrow_mut())
    }
}

#[cfg(test)]
impl TextBackend for MockText {
    fn base_size(&self) -> f32 {
        self.font_size
    }

    fn measure(&self, text: &str, ts: &TextStyle) -> TextMetrics {
        if text.is_empty() {
            return TextMetrics {
                width: 0.0,
                height: ts.size * 1.2,
            };
        }
        TextMetrics {
            width: text.chars().count() as f32 * ts.size * 0.6,
            height: ts.size * 1.2,
        }
    }

    fn draw(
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
        self.draw_log.borrow_mut().push(format!(
            "draw text={text:?} at=({x:?},{y:?}) size={:?} weight={} family={:?} \
             color={color:?}",
            ts.size, ts.weight, ts.family,
        ));
        Ok(())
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
        if utf16_runs(text, runs).is_empty() {
            return self.draw(buf, buf_width, buf_height, x, y, text, ts, color);
        }
        self.draw_log.borrow_mut().push(format!(
            "draw_runs text={text:?} at=({x:?},{y:?}) size={:?} weight={} family={:?} \
             color={color:?} runs={runs:?}",
            ts.size, ts.weight, ts.family,
        ));
        Ok(())
    }
}

#[cfg(test)]
#[path = "mod_measure_key_tests.rs"]
mod measure_key_tests;

#[cfg(test)]
mod color_run_tests {
    use super::{ColorRun, utf16_runs};

    fn run(start: u32, end: u32, tag: u8) -> ColorRun {
        ColorRun {
            start,
            end,
            rgba: [tag, 0, 0, 255],
        }
    }

    #[test]
    fn utf16_ranges_count_code_units() {
        let text = "你😀ab";
        let got = utf16_runs(text, &[run(0, 3, 1), run(3, 7, 2), run(7, 9, 3)]);
        assert_eq!(
            got,
            vec![
                (0, 1, [1, 0, 0, 255]),
                (1, 2, [2, 0, 0, 255]),
                (3, 2, [3, 0, 0, 255])
            ]
        );
    }

    #[test]
    fn invalid_ranges_are_dropped() {
        let text = "你好";
        let got = utf16_runs(
            text,
            &[run(0, 0, 1), run(3, 99, 2), run(1, 3, 3), run(3, 6, 4)],
        );
        assert_eq!(got, vec![(1, 1, [4, 0, 0, 255])]);
    }

    #[test]
    fn slice_clips_and_shifts() {
        let runs = [run(0, 2, 1), run(2, 7, 2)];
        assert_eq!(
            ColorRun::slice(&runs, 0, 3),
            vec![run(0, 2, 1), run(2, 3, 2)]
        );
        assert_eq!(ColorRun::slice(&runs, 3, 6), vec![run(0, 3, 2)]);
        assert_eq!(ColorRun::slice(&runs, 7, 9), vec![]);
    }
}
