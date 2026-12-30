//! 候选窗口：View 盒模型布局 + DirectWrite / CoreText / Linux 文本 + Win32 Layered Window
//!
//! 用 `wind_scene::candidate::CandidateScene` 构建候选树（预编辑行 + 候选行[序号|文本] + 翻页指示），
//! measure/arrange 算出尺寸与每候选的绝对矩形（供鼠标命中），再 paint 到 BGRA 缓冲区。

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

use crate::manager::{
    HOVER_PAGE_NEXT as TAG_PAGE_NEXT, HOVER_PAGE_PREV as TAG_PAGE_PREV, MenuAnchor, UiEvent,
};
use crate::sys::{
    GetCursorPos, GetWindowRect, HWND, HWND_TOPMOST, IDC_ARROW, IDC_SIZEALL, LPARAM, LRESULT,
    LoadCursorW, POINT, RECT, ReleaseCapture, SWP_NOACTIVATE, SWP_NOSIZE, SWP_NOZORDER, SetCapture,
    SetCursor, SetWindowPos, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_MOUSEWHEEL,
    WM_RBUTTONDOWN, WM_SETCURSOR, WPARAM, clamp_content_to_monitor,
};
use crate::text::dwrite::TextRenderer;
use crate::text::font_resolve::resolve_font_name;
use crate::view::Rect;
#[cfg(all(test, mock_text))]
use crate::text::dwrite::TextStyle;
#[cfg(test)]
use crate::view::View;
use crate::window::{LayeredWindow, WindowMouse};
use wind_scene::candidate as scene;
use scene::{CandidateScene, CandidateSceneInput, CandidateSceneOptions};

/// 内置默认字族。
pub const DEFAULT_FONT_FAMILY: &str = "Microsoft YaHei UI";

/// 本帧上屏要做什么：返回 `(推像素, 摆位)`。`prev` 为窗口当前在屏上的几何，None = 不在屏上。
#[cfg_attr(not(windows), allow(dead_code))]
fn plan_present(
    prev: Option<(i32, i32, u32, u32)>,
    want: (i32, i32, u32, u32),
    same_pixels: bool,
) -> (bool, bool) {
    match prev {
        None => (true, true),
        Some(p) => (!same_pixels || (p.2, p.3) != (want.2, want.3), p != want),
    }
}

/// macOS / Linux host-render：`render_frame()` 产出的离屏帧（forwarder 写 SHM + push 用）。
#[cfg(ext_presenter)]
pub struct RenderedFrame {
    /// 图像屏幕左上角 X（已含软影 margin 回移）
    pub screen_x: i32,
    /// 图像屏幕左上角 Y
    pub screen_y: i32,
    /// 图像宽（设备像素，已乘 scale）
    pub width: u32,
    /// 图像高（设备像素）
    pub height: u32,
    /// 渲染缩放（Retina=2）；宿主按 logical=像素/scale 显示
    pub scale: f32,
    /// 是否含软件高斯阴影
    pub software_shadow: bool,
    /// `screen_x/screen_y` 是否为用户固定位置的绝对坐标（而非按光标推算的落点）。
    pub absolute_pos: bool,
    /// 候选命中矩形（窗口缓冲坐标，内容起点 (ml,mt)）：(index, Rect)
    pub hit_rects: Vec<(i32, Rect)>,
    /// 预乘 BGRA 像素缓冲（width×height×4）
    pub buf: Vec<u8>,
    /// 窗口左上 → 内容左上的偏移，单位同 `screen_x/y`。
    pub content_offset: (i32, i32),
    /// 跟随光标时翻到光标上方的窗口左上（单位同 `screen_x/y`）。
    pub above_pos: (i32, i32),
    /// 宿主判翻转、夹边用的内容框（相对窗口左上的 x, y, w, h）。
    pub place_box: (i32, i32, i32, i32),
}

/// Windows host-render：`render_frame()` 产出的离屏帧（写 SHM + Event 触发用）。
#[cfg(windows)]
pub struct RenderedFrame {
    /// 图像屏幕左上角 X（已含软影 margin 回移）
    pub screen_x: i32,
    /// 图像屏幕左上角 Y
    pub screen_y: i32,
    /// 图像宽（设备像素）
    pub width: u32,
    /// 图像高（设备像素）
    pub height: u32,
    /// 渲染缩放（DPI/96.0）
    pub scale: f32,
    /// 是否含软件高斯阴影
    pub software_shadow: bool,
    /// 候选命中矩形（窗口缓冲坐标，内容起点 (ml,mt)）：(index, Rect)
    pub hit_rects: Vec<(i32, Rect)>,
    /// 预乘 BGRA 像素缓冲（width×height×4）
    pub buf: Vec<u8>,
}

/// 候选词数据类型再导出，保持 `wind_ui::candidate_window::CandidateItem` 路径成立。
pub use wind_ui_types::CandidateItem;

/// 候选窗口配置
pub struct CandidateWindowConfig {
    pub font_size: f32,
    pub per_page: usize,
    pub bg_color: [u8; 4],
    pub text_color: [u8; 4],
    pub highlight_color: [u8; 4],
    pub border_color: [u8; 4],
    pub selected_bg: [u8; 4],
    pub hover_bg: [u8; 4],
    pub padding_x: f32,
    pub padding_y: f32,
    pub item_spacing: f32,
}

impl Default for CandidateWindowConfig {
    fn default() -> Self {
        let dpi_scale = Self::get_dpi_scale();
        let base_font_size = 24.0;
        let font_size = base_font_size * dpi_scale;

        Self {
            font_size,
            per_page: 5,
            bg_color: [255, 255, 255, 245],
            text_color: [51, 51, 51, 255],
            highlight_color: [0, 120, 215, 255],
            border_color: [200, 200, 200, 200],
            selected_bg: [230, 240, 255, 255],
            hover_bg: [238, 242, 247, 255],
            padding_x: 12.0 * dpi_scale,
            padding_y: 8.0 * dpi_scale,
            item_spacing: 4.0 * dpi_scale,
        }
    }
}

impl CandidateWindowConfig {
    pub(crate) fn get_dpi_scale() -> f32 {
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::HWND;
            use windows::Win32::Graphics::Gdi::*;
            unsafe {
                let hdc = GetDC(HWND::default());
                let dpi = GetDeviceCaps(hdc, LOGPIXELSY);
                ReleaseDC(HWND::default(), hdc);
                dpi as f32 / 96.0
            }
        }
        #[cfg(not(windows))]
        {
            1.0
        }
    }
}

/// 候选窗口
pub struct CandidateWindow {
    window: LayeredWindow,
    #[allow(dead_code)]
    config: CandidateWindowConfig,
    candidates: Vec<CandidateItem>,
    preedit: String,
    /// 编码区插入符位置：`preedit` 内字节偏移（恒在字符边界）。
    preedit_caret: usize,
    /// 结构化预编辑与补码装饰；`None` = 纯文本路径。
    preedit_view: Option<wind_ui_types::PreeditView>,
    /// 模式指示文本；空 = 不渲染。
    mode_label: String,
    selected: usize,
    /// 鼠标悬停项（页内下标），-1 表示无。
    hover: i32,
    page: usize,
    total_pages: usize,
    visible: bool,
    /// 隐藏后释放像素缓冲的计时。
    pixel_release: crate::window::HiddenRelease,
    x: i32,
    y: i32,
    /// 光标高度（上翻定位用）
    caret_height: i32,
    /// 当前光标坐标是否有效
    caret_valid: bool,
    /// 上次内容锚点屏幕坐标 (px, py)，微移(<4px*scale)保持原位以抑制宿主 caret 抖动。
    last_content_pos: Option<(i32, i32)>,
    /// 本地窗口当前在屏上的几何 (x, y, w, h)，None = 不在屏上。
    #[cfg(windows)]
    presented: Option<(i32, i32, u32, u32)>,
    /// 非 Windows 本地窗口最近一次 `show_at` 是否成功提交位图（用于渲染确认）。
    #[cfg(not(windows))]
    last_present_ok: bool,
    text_renderer: TextRenderer,
    /// arrange 后收集的候选命中矩形：(候选页内下标, 矩形)
    hit_rects: Vec<(i32, Rect)>,
    /// 鼠标处理器（与 window 共享，wnd_proc 经注册表回调）
    mouse: Rc<RefCell<CandidateMouse>>,
    /// 「屏幕点处最上层是不是这个窗口」，默认 [`crate::window::window_at`]。
    window_at: fn(HWND, i32, i32) -> bool,
    /// 生效主题（含竖排变体与字体名解析）。
    theme: wind_theme::Resolved,
    /// 协调器下发的原始主题。
    theme_source: wind_theme::Resolved,
    /// 本帧候选窗所在显示器的工作区。
    screen_extent: Option<(u32, u32)>,
    scene: CandidateScene,
    scene_opts: CandidateSceneOptions,
    /// 生效的候选基准字号（逻辑像素）。
    base_font_logical: f32,
    /// DPI 缩放（主题几何为逻辑像素，渲染时乘此）。
    scale: f32,
    #[cfg(test)]
    scale_locked: bool,
    /// 竖排布局（候选纵向堆叠）；默认横排。
    vertical: bool,
    /// 预编辑嵌入模式（编码嵌入候选行首，不显示独立 preedit 条）。
    preedit_embedded: bool,
    /// 当前锚点是否落在光标上方（供 flip 判定）。
    placed_above: bool,
    /// 反向事件通道。
    events: Sender<UiEvent>,
    /// 上一次上报给协调器的「候选是否反转」。
    reported_flip: bool,
    /// 固定位置模式的内容左上屏幕坐标；`None` = 跟随光标。
    fixed_pos: Option<(i32, i32)>,
}

impl CandidateWindow {
    pub fn new(config: CandidateWindowConfig, events: Sender<UiEvent>) -> Result<Self, String> {
        let window = LayeredWindow::create(None, 400, 200, "WindInputCandidate")?;
        let text_renderer = TextRenderer::new(DEFAULT_FONT_FAMILY, config.font_size)?;
        let self_events = events.clone();
        let mouse = Rc::new(RefCell::new(CandidateMouse {
            hit_rects: Vec::new(),
            events,
            last_hover: -1,
            last_cursor: (i32::MIN, i32::MIN),
            engaged: false,
            engage_at: None,
            pending_raw: -1,
            engage_delay_ms: 60,
            hwnd: window.hwnd(),
            dragging: false,
            pressed: None,
            drag_anchor: (0, 0),
            drag_origin: (0, 0),
            drag_pin: None,
            drag_pin_margin: (0, 0),
            margin: (0, 0, 0, 0),
        }));
        window.register_mouse(mouse.clone());
        Ok(Self {
            window,
            config,
            candidates: Vec::new(),
            preedit: String::new(),
            preedit_caret: 0,
            preedit_view: None,
            mode_label: String::new(),
            selected: 0,
            hover: -1,
            page: 1,
            total_pages: 1,
            visible: false,
            pixel_release: Default::default(),
            x: 0,
            y: 0,
            caret_height: 0,
            caret_valid: false,
            last_content_pos: None,
            #[cfg(windows)]
            presented: None,
            #[cfg(not(windows))]
            last_present_ok: false,
            text_renderer,
            hit_rects: Vec::new(),
            mouse,
            window_at: crate::window::window_at,
            theme: wind_theme::Resolved::default(),
            theme_source: wind_theme::Resolved::default(),
            screen_extent: None,
            scene: CandidateScene,
            scene_opts: CandidateSceneOptions::default(),
            base_font_logical: scene::effective_base_font_size(
                0.0,
                wind_theme::Resolved::default().behavior.font_size,
            ),
            scale: CandidateWindowConfig::get_dpi_scale(),
            #[cfg(test)]
            scale_locked: false,
            vertical: false,
            preedit_embedded: false,
            placed_above: false,
            events: self_events,
            reported_flip: false,
            fixed_pos: None,
        })
    }

    /// 设置候选布局方向（横排 / 竖排）。
    pub fn set_orientation(&mut self, vertical: bool) {
        if vertical != self.vertical {
            tracing::info!("候选排列：vertical={vertical}");
        }
        let changed = self.vertical != vertical;
        self.vertical = vertical;
        if changed && self.theme_source.views_vertical.is_some() {
            self.refresh_effective_theme();
        }
    }

    /// 设置预编辑嵌入模式（true = 编码嵌入候选行首，不显示独立 preedit 条）。
    pub fn set_preedit_embedded(&mut self, embedded: bool) {
        self.preedit_embedded = embedded;
    }

    /// 设置"上方时反转候选顺序"。
    pub fn set_flip_when_above(&mut self, flip: bool) {
        self.scene_opts.flip_when_above = flip;
    }

    /// 设置"上方时交换编码栏与候选栏位置"。
    pub fn set_swap_preedit_when_above(&mut self, swap: bool) {
        self.scene_opts.swap_preedit_when_above = swap;
    }

    /// 内容宽度的屏幕安全上限（设备 px）。
    #[cfg(test)]
    fn screen_safety_max_width_px(&self) -> u32 {
        self.scene_input(false).screen_safety_max_width_px()
    }

    /// 候选窗所在显示器的工作区 `(宽, 高)`（设备像素）。
    fn query_screen_extent(&self) -> Option<(u32, u32)> {
        #[cfg(windows)]
        {
            let (px, py) = match self.fixed_pos {
                Some(f) if f != (0, 0) => f,
                _ => (self.x, self.y),
            };
            let extent = crate::sys::monitor_work_area_width_at(px, py)
                .zip(crate::sys::monitor_work_area_height_at(px, py));
            if extent.is_none() {
                tracing::warn!(
                    "screen_extent: monitor query failed at ({px},{py}), 退化到兜底常量"
                );
            }
            extent
        }
        #[cfg(not(windows))]
        {
            None
        }
    }

    fn layout_frame(&mut self, soft_shadow: bool) -> scene::SceneFrame {
        self.screen_extent = self.query_screen_extent();
        let mut scene = CandidateScene;
        let frame = scene.layout(&self.scene_input(false), soft_shadow);
        self.scene = scene;
        frame
    }

    fn sync_hits(&mut self, frame: &scene::SceneFrame) {
        self.hit_rects = self.scene.hits(frame);
        let mut m = self.mouse.borrow_mut();
        m.hit_rects = self.hit_rects.clone();
        m.last_hover = -1;
    }

    fn scene_input(&self, above: bool) -> CandidateSceneInput<'_> {
        CandidateSceneInput {
            candidates: &self.candidates,
            preedit: &self.preedit,
            preedit_caret: self.preedit_caret,
            preedit_view: self.preedit_view.as_ref(),
            mode_label: &self.mode_label,
            selected: self.selected,
            hover: self.hover,
            page: self.page,
            total_pages: self.total_pages,
            vertical: self.vertical,
            preedit_embedded: self.preedit_embedded,
            above,
            theme: &self.theme,
            base_font_logical: self.base_font_logical,
            scale: self.scale,
            screen_extent_px: self.screen_extent,
            text_renderer: &self.text_renderer,
            opts: &self.scene_opts,
        }
    }

    fn report_flip_state(&mut self) {
        let (flip, _) = CandidateScene::above_layout(
            self.placed_above,
            self.vertical,
            self.scene_opts.flip_when_above,
            self.scene_opts.swap_preedit_when_above,
        );
        if flip != self.reported_flip {
            self.reported_flip = flip;
            let _ = self.events.send(UiEvent::CandidateFlipped(flip));
        }
    }

    fn mark_visible(&mut self) {
        if !self.visible {
            self.mouse.borrow_mut().reset_hover();
        }
        self.visible = true;
        self.pixel_release.shown();
    }

    /// 关掉菜单的那次菜单外按下：右键落在候选窗上则合成一次候选窗右键。
    pub fn menu_outside_press(&mut self, x: i32, y: i32, right: bool) {
        if !right || !self.visible || !(self.window_at)(self.window.hwnd(), x, y) {
            return;
        }
        let origin = self.mouse.borrow().window_origin();
        let (ox, oy) = origin.unwrap_or((0, 0));
        self.mouse
            .borrow_mut()
            .right_click((x - ox) as f32, (y - oy) as f32, (x, y));
    }

    /// 应用主题（协调器下发）。
    pub fn set_theme(&mut self, theme: wind_theme::Resolved) {
        self.theme_source = theme;
        self.refresh_effective_theme();
    }

    fn refresh_effective_theme(&mut self) {
        let o = scene::ThemeOverrides {
            vertical: self.vertical,
            user_font_family: "",
            user_font_weight: 0,
            scheme_text_family: "",
            shadow: true,
            font_size: 0.0,
        };
        let eff = scene::effective_theme(&self.theme_source, &o, |f| {
            let r = resolve_font_name(
                f,
                |n| self.text_renderer.family_exists(n),
                |n| self.text_renderer.find_face(n),
            );
            (r.family, r.weight)
        });
        self.base_font_logical = eff.base_font_logical;
        self.text_renderer
            .set_base_size(self.base_font_logical * self.scale);
        self.theme = eff.theme;
    }

    /// 一帧候选窗的完整状态。
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        preedit: &str,
        preedit_caret: usize,
        mode_label: &str,
        candidates: Vec<CandidateItem>,
        selected: usize,
        hover: i32,
        page: usize,
        total_pages: usize,
    ) {
        self.preedit = preedit.to_string();
        self.preedit_caret = Self::clamp_caret(preedit, preedit_caret);
        self.mode_label = mode_label.to_string();
        self.candidates = candidates;
        self.selected = selected;
        self.hover = hover;
        self.page = page.max(1);
        self.total_pages = total_pages.max(1);
    }

    /// 设置结构化预编辑与补码装饰（`None` = 纯文本路径）。
    pub fn set_preedit_view(&mut self, view: Option<wind_ui_types::PreeditView>) {
        self.preedit_view = view;
    }

    fn has_visible_content(&self) -> bool {
        !self.candidates.is_empty()
            || !self.preedit.is_empty()
            || !self.mode_label.is_empty()
            || self
                .preedit_view
                .as_ref()
                .is_some_and(|pv| !pv.is_empty())
    }

    pub fn set_position(&mut self, x: i32, y: i32, caret_height: i32, caret_valid: bool) {
        self.x = x;
        self.y = y;
        self.caret_height = caret_height;
        self.caret_valid = caret_valid;
    }

    /// 设置固定位置模式：`Some((x, y))` = 固定在该内容左上屏幕坐标，`None` = 跟随光标。
    pub fn set_fixed_position(&mut self, pos: Option<(i32, i32)>) {
        self.fixed_pos = pos;
    }

    /// 候选页内命中矩形（绝对坐标，相对窗口左上角）
    pub fn hit_rects(&self) -> &[(i32, Rect)] {
        &self.hit_rects
    }

    /// Windows：show 直接复用 render_frame() 渲染结果，blit 到本地 LayeredWindow。
    #[cfg(windows)]
    pub fn show(&mut self) {
        let t_start = Instant::now();
        let frame = self.render_frame();
        let t_render = t_start.elapsed();
        match frame {
            None => {
                self.hide();
            }
            Some(frame) => {
                let len = (frame.width * frame.height * 4) as usize;
                let want = (frame.screen_x, frame.screen_y, frame.width, frame.height);
                let same_pixels = self.window.buffer() == &frame.buf[..len];
                let (repaint, reposition) = plan_present(self.presented, want, same_pixels);
                let t_blit0 = Instant::now();
                let mut ok = true;
                if repaint {
                    self.window.resize(frame.width, frame.height);
                    self.window.buffer_mut()[..len].copy_from_slice(&frame.buf[..len]);
                    if let Err(e) = self.window.update() {
                        tracing::warn!("CandidateWindow update failed: {}", e);
                        ok = false;
                    }
                }
                let t_blit = t_blit0.elapsed();
                let t_pos0 = Instant::now();
                if reposition {
                    self.window.show(frame.screen_x, frame.screen_y);
                }
                let t_pos = t_pos0.elapsed();
                self.presented = ok.then_some(want);
                tracing::debug!(
                    "render[{}x{} n={}] pos=({},{}) repaint={} reposition={}: render={:?} blit={:?} setpos={:?} | total={:?}",
                    frame.width,
                    frame.height,
                    self.candidates.len(),
                    frame.screen_x,
                    frame.screen_y,
                    repaint,
                    reposition,
                    t_render,
                    t_blit,
                    t_pos,
                    t_start.elapsed()
                );
            }
        }
    }

    #[cfg(not(windows))]
    pub fn show(&mut self) {
        #[cfg(test)]
        let new_scale = if self.scale_locked {
            self.scale
        } else {
            crate::dpi::scale_for_point(self.x, self.y)
        };
        #[cfg(not(test))]
        let new_scale = crate::dpi::scale_for_point(self.x, self.y);
        self.show_at(new_scale);
    }

    #[cfg(not(windows))]
    fn show_at(&mut self, new_scale: f32) {
        if !self.has_visible_content() {
            self.hide();
            return;
        }

        if (new_scale - self.scale).abs() > 0.01 {
            self.scale = new_scale;
            self.text_renderer
                .set_base_size(self.base_font_logical * new_scale);
        }

        let t_start = Instant::now();
        let mut frame = self.layout_frame(true);
        let (ml, mt, _, _) = frame.margins;
        let (content_w, content_h) = (frame.content_w, frame.content_h);
        let (width, height) = frame.size();
        let t_layout = t_start.elapsed();

        let offset = self.position_offset_px();
        let (px0, py0, above) = Self::place_window(
            self.x,
            self.y,
            self.caret_height,
            content_w,
            content_h,
            self.placed_above,
            offset,
        );
        self.placed_above = above;
        let (px, py) = match self.last_content_pos {
            Some((lx, ly)) if self.visible => {
                let thr = (4.0 * self.scale).round().max(1.0) as i32;
                if (px0 - lx).abs() < thr && (py0 - ly).abs() < thr {
                    (lx, ly)
                } else {
                    (px0, py0)
                }
            }
            _ => (px0, py0),
        };
        self.last_content_pos = Some((px, py));
        self.report_flip_state();
        self.scene
            .relayout_above(&self.scene_input(self.placed_above), &mut frame);

        self.sync_hits(&frame);
        self.window.resize(width, height);

        let t_paint0 = Instant::now();
        {
            let buf = self.window.buffer_mut();
            let buf_size = (width * height * 4) as usize;
            buf[..buf_size].fill(0);
            self.scene.paint(&frame, buf, &self.text_renderer);
        }
        let t_paint = t_paint0.elapsed();

        let t_blit0 = Instant::now();
        let mut update_ok = true;
        if let Err(e) = self.window.update() {
            tracing::warn!("CandidateWindow update failed: {}", e);
            update_ok = false;
        }
        let t_blit = t_blit0.elapsed();

        tracing::debug!(
            "render[{}x{} n={}]: layout={:?} paint={:?} blit={:?} | total={:?}",
            width,
            height,
            self.candidates.len(),
            t_layout,
            t_paint,
            t_blit,
            t_start.elapsed()
        );

        self.mark_visible();
        self.last_present_ok = update_ok;
        self.window.show(px - ml as i32, py - mt as i32);
    }

    /// macOS / Linux host-render：把当前候选状态渲染到独立 BGRA 缓冲区并返回。
    #[cfg(ext_presenter)]
    pub fn render_frame(&mut self) -> Option<RenderedFrame> {
        if !self.has_visible_content() {
            return None;
        }

        let (dpi_x, dpi_y) = match self.fixed_pos {
            Some(f) if f != (0, 0) => f,
            _ => (self.x, self.y),
        };
        #[cfg(test)]
        let new_scale = if self.scale_locked {
            self.scale
        } else {
            crate::dpi::scale_for_point(dpi_x, dpi_y)
        };
        #[cfg(not(test))]
        let new_scale = crate::dpi::scale_for_point(dpi_x, dpi_y);
        if (new_scale - self.scale).abs() > 0.01 {
            self.scale = new_scale;
            self.text_renderer
                .set_base_size(self.base_font_logical * new_scale);
        }

        let mut frame = self.layout_frame(false);
        let (ml, mt, mr, mb) = frame.margins;
        let (content_w, content_h) = (frame.content_w, frame.content_h);
        let (width, height) = frame.size();

        let (px, py, absolute, above_xy) = match self.fixed_pos {
            Some(f) => {
                self.placed_above = false;
                self.last_content_pos = None;
                let s = self.scale.max(1.0);
                let lg = |v: u32| (v as f32 / s).round() as i32;
                let (wx, wy) = Self::place_fixed(
                    f,
                    self.x,
                    self.y,
                    lg(width) as u32,
                    lg(height) as u32,
                    (lg(ml), lg(mt), lg(mr), lg(mb)),
                );
                let (cx, cy) = (wx + lg(ml), wy + lg(mt));
                (cx, cy, true, (cx, cy))
            }
            None => {
                let offset = self.position_offset_px();
                let (px0, py0, above) = Self::place_window(
                    self.x,
                    self.y + self.caret_height,
                    self.caret_height,
                    content_w,
                    content_h,
                    self.placed_above,
                    offset,
                );
                self.placed_above = above;
                let (px, py) = match self.last_content_pos {
                    Some((lx, ly)) if self.visible => {
                        let thr = (4.0 * self.scale).round().max(1.0) as i32;
                        if (px0 - lx).abs() < thr && (py0 - ly).abs() < thr {
                            (lx, ly)
                        } else {
                            (px0, py0)
                        }
                    }
                    _ => (px0, py0),
                };
                self.last_content_pos = Some((px, py));
                let s = self.scale.max(1.0);
                let (ax, ay) = Self::place_above(
                    self.x,
                    self.y + self.caret_height,
                    self.caret_height,
                    (content_h as f32 / s).round() as u32,
                    offset,
                );
                (px, py, false, (ax + px - px0, ay + py - py0))
            }
        };
        self.report_flip_state();
        self.scene
            .relayout_above(&self.scene_input(self.placed_above), &mut frame);

        self.sync_hits(&frame);

        let mut buf = vec![0u8; (width * height * 4) as usize];
        self.scene.paint(&frame, &mut buf, &self.text_renderer);
        let shadow = frame.shadow;

        self.mark_visible();
        let scale = self.scale.max(1.0);
        let ml_l = (ml as f32 / scale).round() as i32;
        let mt_l = (mt as f32 / scale).round() as i32;
        let clear_l = if self.placed_above {
            0
        } else {
            (shadow.as_ref().map(|s| s.blur).unwrap_or(0.0) / scale).round() as i32
        };
        let content_offset = (ml_l, mt_l - clear_l);
        let place_box = (
            content_offset.0,
            content_offset.1,
            ((width - ml - mr) as f32 / scale).round() as i32,
            ((height - mt - mb) as f32 / scale).round() as i32,
        );
        Some(RenderedFrame {
            screen_x: px - ml_l,
            screen_y: py - mt_l + clear_l,
            width,
            height,
            scale: self.scale,
            software_shadow: shadow.is_some(),
            absolute_pos: absolute,
            hit_rects: self.hit_rects.clone(),
            buf,
            content_offset,
            above_pos: (above_xy.0 - content_offset.0, above_xy.1 - content_offset.1),
            place_box,
        })
    }

    /// Windows host-render：把当前候选状态渲染到独立 BGRA 缓冲区并返回。
    #[cfg(windows)]
    pub fn render_frame(&mut self) -> Option<RenderedFrame> {
        if !self.has_visible_content() {
            return None;
        }

        let (dpi_x, dpi_y) = match self.fixed_pos {
            Some(f) if f != (0, 0) => f,
            _ => (self.x, self.y),
        };
        #[cfg(test)]
        let new_scale = if self.scale_locked {
            self.scale
        } else {
            crate::dpi::scale_for_point(dpi_x, dpi_y)
        };
        #[cfg(not(test))]
        let new_scale = crate::dpi::scale_for_point(dpi_x, dpi_y);
        if (new_scale - self.scale).abs() > 0.01 {
            self.scale = new_scale;
            self.text_renderer
                .set_base_size(self.base_font_logical * new_scale);
        }

        let mut frame = self.layout_frame(true);
        let (ml, mt, mr, mb) = frame.margins;
        let (content_w, content_h) = (frame.content_w, frame.content_h);
        let (width, height) = frame.size();
        if let Some((natural, safety_max_w)) = frame.safety_clamped {
            tracing::debug!(
                "candidate width safety-clamp 生效: natural={} safety_max_content={} clamped={} margin_lr={} scale={:.2} vertical={}",
                natural,
                safety_max_w,
                content_w,
                ml + mr,
                self.scale,
                self.vertical
            );
        }

        let drag_pin = {
            let m = self.mouse.borrow();
            m.drag_pin.map(|(x, y)| {
                (
                    x + m.drag_pin_margin.0 - ml as i32,
                    y + m.drag_pin_margin.1 - mt as i32,
                )
            })
        };
        let mut screen_xy: Option<(i32, i32)> = match (drag_pin, self.fixed_pos) {
            (Some(p), _) => Some(p),
            (None, Some(f)) => {
                self.placed_above = false;
                self.last_content_pos = None;
                Some(Self::place_fixed(
                    f,
                    self.x,
                    self.y,
                    width,
                    height,
                    (ml as i32, mt as i32, mr as i32, mb as i32),
                ))
            }
            (None, None) => None,
        };
        if screen_xy.is_none() {
            let offset = self.position_offset_px();
            let (px0, py0, above) = Self::place_window(
                self.x,
                self.y,
                self.caret_height,
                content_w,
                content_h,
                self.placed_above,
                offset,
            );
            self.placed_above = above;
            let (px, py) = match self.last_content_pos {
                Some((lx, ly)) if self.visible => {
                    let thr = (4.0 * self.scale).round().max(1.0) as i32;
                    if (px0 - lx).abs() < thr && (py0 - ly).abs() < thr {
                        (lx, ly)
                    } else {
                        (px0, py0)
                    }
                }
                _ => (px0, py0),
            };
            self.last_content_pos = Some((px, py));
            screen_xy = Some((px - ml as i32, py - mt as i32));
        }
        self.report_flip_state();
        self.scene
            .relayout_above(&self.scene_input(self.placed_above), &mut frame);

        self.sync_hits(&frame);

        let mut buf = vec![0u8; (width * height * 4) as usize];
        self.scene.paint(&frame, &mut buf, &self.text_renderer);
        let shadow = frame.shadow;

        self.mark_visible();
        debug_assert!(screen_xy.is_some(), "定位三分支必有其一赋值 screen_xy");
        let (screen_x, screen_y) = screen_xy.unwrap_or((self.x, self.y));
        self.mouse.borrow_mut().margin = (ml as i32, mt as i32, mr as i32, mb as i32);
        Some(RenderedFrame {
            screen_x,
            screen_y,
            width,
            height,
            scale: self.scale,
            software_shadow: shadow.is_some(),
            hit_rects: self.hit_rects.clone(),
            buf,
        })
    }

    #[cfg_attr(not(any(windows, ext_presenter)), allow(dead_code))]
    fn content_to_window(content: (i32, i32), ml: u32, mt: u32) -> (i32, i32) {
        (content.0 - ml as i32, content.1 - mt as i32)
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    fn window_to_content(window: (i32, i32), ml: i32, mt: i32) -> (i32, i32) {
        (window.0 + ml, window.1 + mt)
    }

    #[cfg_attr(not(any(windows, ext_presenter)), allow(dead_code))]
    fn place_fixed(
        fixed: (i32, i32),
        caret_x: i32,
        caret_y: i32,
        width: u32,
        height: u32,
        margin: (i32, i32, i32, i32),
    ) -> (i32, i32) {
        let (ml, mt, _, _) = margin;
        let (wx, wy) = if fixed == (0, 0) {
            let content_w = (width as i32 - ml - margin.2).max(1) as u32;
            let (cx, cy) = Self::default_fixed_anchor(caret_x, caret_y, content_w);
            (cx - ml, cy - mt)
        } else {
            Self::content_to_window(fixed, ml as u32, mt as u32)
        };
        clamp_content_to_monitor(wx, wy, width, height, margin)
    }

    #[cfg_attr(not(windows), allow(unused_variables))]
    fn default_fixed_anchor(caret_x: i32, caret_y: i32, width: u32) -> (i32, i32) {
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::POINT;
            use windows::Win32::Graphics::Gdi::{
                GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromPoint,
            };
            unsafe {
                let pt = POINT {
                    x: caret_x,
                    y: caret_y,
                };
                let mon = MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST);
                let mut mi = MONITORINFO {
                    cbSize: std::mem::size_of::<MONITORINFO>() as u32,
                    ..Default::default()
                };
                if GetMonitorInfoW(mon, &mut mi).as_bool() {
                    let wa = mi.rcWork;
                    let x = wa.left + ((wa.right - wa.left) - width as i32) / 2;
                    let y = wa.top + ((wa.bottom - wa.top) * 3) / 4;
                    return (x, y);
                }
            }
        }
        (caret_x, caret_y)
    }

    fn caret_anchors(
        caret_x: i32,
        caret_y: i32,
        caret_h: i32,
        window_h: i32,
        off_x: i32,
    ) -> (i32, i32, i32) {
        let gap = 2;
        let below_y = caret_y + gap;
        let above_y = caret_y - caret_h.max(0) - window_h - gap;
        (caret_x + off_x, below_y, above_y)
    }

    fn apply_offset_y(y: i32, above: bool, off_y: i32) -> i32 {
        if above { y - off_y } else { y + off_y }
    }

    #[cfg_attr(not(any(windows, ext_presenter)), allow(dead_code))]
    fn place_above(
        caret_x: i32,
        caret_y: i32,
        caret_h: i32,
        h: u32,
        offset: (i32, i32),
    ) -> (i32, i32) {
        let (ax, _, above_y) = Self::caret_anchors(caret_x, caret_y, caret_h, h as i32, offset.0);
        (ax, Self::apply_offset_y(above_y, true, offset.1))
    }

    #[cfg_attr(not(windows), allow(unused_variables, unused_mut))]
    fn place_window(
        caret_x: i32,
        caret_y: i32,
        caret_h: i32,
        w: u32,
        h: u32,
        sticky_above: bool,
        offset: (i32, i32),
    ) -> (i32, i32, bool) {
        let (wi, hi) = (w as i32, h as i32);
        let (ax, below_y, above_y) = Self::caret_anchors(caret_x, caret_y, caret_h, hi, offset.0);
        let (mut x, mut y) = (ax, Self::apply_offset_y(below_y, false, offset.1));
        let mut above = false;
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::POINT;
            use windows::Win32::Graphics::Gdi::{
                GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromPoint,
            };
            unsafe {
                let pt = POINT {
                    x: caret_x,
                    y: caret_y,
                };
                let mon = MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST);
                let mut mi = MONITORINFO {
                    cbSize: std::mem::size_of::<MONITORINFO>() as u32,
                    ..Default::default()
                };
                if GetMonitorInfoW(mon, &mut mi).as_bool() {
                    let wa = if wind_keys::foreground::foreground_covers_monitor(&mi.rcMonitor) {
                        mi.rcMonitor
                    } else {
                        mi.rcWork
                    };
                    let below_ok = below_y + hi <= wa.bottom;
                    let above_ok = above_y >= wa.top;
                    above = if sticky_above {
                        above_ok
                    } else {
                        !below_ok && above_ok
                    };
                    if above {
                        (x, y) = Self::place_above(caret_x, caret_y, caret_h, h, offset);
                    }
                    if above {
                        if y < wa.top {
                            y = wa.top;
                        }
                    } else if y + hi > wa.bottom {
                        y = wa.bottom - hi;
                        if y < wa.top {
                            y = wa.top;
                        }
                    }
                    if x + wi > wa.right {
                        x = wa.right - wi;
                    }
                    if x < wa.left {
                        x = wa.left;
                    }
                }
            }
        }
        (x, y, above)
    }

    fn position_offset_px(&self) -> (i32, i32) {
        let v = &self.theme.views;
        let px = |d: Option<wind_theme::schema::Dim>| {
            d.map(|x| x.resolve(self.scale, 0.0)).unwrap_or(0.0).round() as i32
        };
        (px(v.window_offset_x), px(v.window_offset_y))
    }

    fn clamp_caret(text: &str, caret: usize) -> usize {
        let mut c = caret.min(text.len());
        while c > 0 && !text.is_char_boundary(c) {
            c -= 1;
        }
        c
    }

    pub fn hide(&mut self) {
        self.window.hide();
        #[cfg(windows)]
        {
            self.presented = None;
        }
        if self.visible {
            self.pixel_release.hidden(Instant::now());
        }
        self.preedit_view = None;
        self.visible = false;
        #[cfg(not(windows))]
        {
            self.last_present_ok = false;
        }
        self.last_content_pos = None;
        self.placed_above = false;
        self.report_flip_state();
        {
            let mut m = self.mouse.borrow_mut();
            m.reset_hover();
            m.reset_drag();
        }
    }

    /// host-render 分流专用：仅隐藏本地 Win32 窗口，保留落位状态。
    #[cfg(windows)]
    pub fn hide_local_window_only(&mut self) {
        self.window.hide();
        self.presented = None;
    }

    /// UI 循环每轮调用：推进悬停防抖与隐藏后像素释放。
    pub fn tick(&mut self) {
        let now = Instant::now();
        if self.release_idle_pixels_at(now) {
            tracing::debug!("UI: 候选窗隐藏已久，释放像素缓冲");
        }
        self.mouse.borrow_mut().flush(now);
    }

    pub(crate) fn release_idle_pixels_at(&mut self, now: Instant) -> bool {
        if !self.pixel_release.take_due(now) {
            return false;
        }
        self.window.release_buffer();
        #[cfg(windows)]
        self.text_renderer.release_surface();
        true
    }

    pub fn next_deadline(&self) -> Option<Instant> {
        let m = self.mouse.borrow();
        [m.engage_deadline(), self.pixel_release.deadline()]
            .into_iter()
            .flatten()
            .min()
    }

    pub fn is_visible(&self) -> bool {
        self.visible
    }

    pub fn did_present(&self) -> bool {
        #[cfg(windows)]
        {
            self.visible && self.presented.is_some()
        }
        #[cfg(not(windows))]
        {
            self.visible && self.last_present_ok
        }
    }

    #[cfg(windows)]
    pub fn hover(&self) -> i32 {
        self.hover
    }

    pub fn candidates(&self) -> &[CandidateItem] {
        &self.candidates
    }

    pub fn hwnd(&self) -> HWND {
        self.window.hwnd()
    }
}

/// 候选窗鼠标处理器：命中候选 → 选词，悬停 → 高亮，滚轮 → 翻页，右键 → 菜单。
pub struct CandidateMouse {
    hit_rects: Vec<(i32, Rect)>,
    events: Sender<UiEvent>,
    last_hover: i32,
    last_cursor: (i32, i32),
    engaged: bool,
    engage_at: Option<Instant>,
    pending_raw: i32,
    engage_delay_ms: u64,
    hwnd: HWND,
    dragging: bool,
    pressed: Option<i32>,
    drag_anchor: (i32, i32),
    drag_origin: (i32, i32),
    drag_pin: Option<(i32, i32)>,
    drag_pin_margin: (i32, i32),
    margin: (i32, i32, i32, i32),
}

impl CandidateMouse {
    fn engage_deadline(&self) -> Option<Instant> {
        if self.engaged {
            return None;
        }
        self.engage_at
    }

    fn flush(&mut self, now: Instant) {
        if self.engaged {
            return;
        }
        if let Some(at) = self.engage_at
            && now >= at
        {
            self.engaged = true;
            self.engage_at = None;
            if self.pending_raw != self.last_hover {
                self.last_hover = self.pending_raw;
                let _ = self.events.send(UiEvent::Hover(self.pending_raw));
            }
        }
    }

    fn right_click(&mut self, x: f32, y: f32, (sx, sy): (i32, i32)) {
        let i = self.hit(x, y);
        if (0..TAG_PAGE_PREV).contains(&i) {
            let _ = self.events.send(UiEvent::RequestCandidateMenu {
                page_local: i as usize,
                x: sx,
                y: sy,
            });
        } else {
            let _ = self
                .events
                .send(UiEvent::RequestMainMenu(MenuAnchor::at_point(sx, sy)));
        }
    }

    fn reset_hover(&mut self) {
        self.last_hover = -1;
        self.engaged = false;
        self.engage_at = None;
        self.pending_raw = -1;
        let (sx, sy) = unsafe {
            let mut p = POINT::default();
            let _ = GetCursorPos(&mut p);
            (p.x, p.y)
        };
        self.last_cursor = (sx, sy);
    }

    fn window_origin(&self) -> Option<(i32, i32)> {
        let mut r = RECT::default();
        unsafe {
            if GetWindowRect(self.hwnd, &mut r).is_ok() {
                return Some((r.left, r.top));
            }
        }
        None
    }

    fn window_size(&self) -> (u32, u32) {
        let mut r = RECT::default();
        unsafe {
            if GetWindowRect(self.hwnd, &mut r).is_ok() {
                return ((r.right - r.left) as u32, (r.bottom - r.top) as u32);
            }
        }
        (0, 0)
    }

    fn reset_drag(&mut self) {
        self.dragging = false;
        self.drag_pin = None;
        self.pressed = None;
    }

    fn hit(&self, x: f32, y: f32) -> i32 {
        for (tag, r) in &self.hit_rects {
            if r.contains(x, y) {
                return *tag;
            }
        }
        -1
    }
}

fn click_on_release(pressed: Option<i32>, hit: i32) -> Option<i32> {
    pressed.filter(|&p| p == hit)
}

fn mouse_pos(lparam: LPARAM) -> (f32, f32) {
    let v = lparam.0 as u32;
    let x = (v & 0xFFFF) as i16 as f32;
    let y = ((v >> 16) & 0xFFFF) as i16 as f32;
    (x, y)
}

impl WindowMouse for CandidateMouse {
    fn on_message(
        &mut self,
        _hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<LRESULT> {
        match msg {
            WM_LBUTTONDOWN => {
                let (x, y) = mouse_pos(lparam);
                let i = self.hit(x, y);
                if i >= 0 || i == TAG_PAGE_PREV || i == TAG_PAGE_NEXT {
                    self.pressed = Some(i);
                    unsafe {
                        SetCapture(self.hwnd);
                    }
                } else {
                    let mut p = POINT::default();
                    unsafe {
                        let _ = GetCursorPos(&mut p);
                    }
                    self.drag_anchor = (p.x, p.y);
                    self.drag_origin = self.window_origin().unwrap_or((p.x, p.y));
                    self.dragging = true;
                    unsafe {
                        SetCapture(self.hwnd);
                    }
                }
                Some(LRESULT(0))
            }
            WM_LBUTTONUP => {
                if self.dragging {
                    self.dragging = false;
                    unsafe {
                        let _ = ReleaseCapture();
                    }
                    if let Some(pos) = self.window_origin() {
                        self.drag_pin = Some(pos);
                        self.drag_pin_margin = (self.margin.0, self.margin.1);
                    }
                } else {
                    unsafe {
                        let _ = ReleaseCapture();
                    }
                    let (x, y) = mouse_pos(lparam);
                    if let Some(p) = click_on_release(self.pressed.take(), self.hit(x, y)) {
                        let ev = match p {
                            TAG_PAGE_PREV => UiEvent::PageClick(-1),
                            TAG_PAGE_NEXT => UiEvent::PageClick(1),
                            i => UiEvent::CandidateSelect(i as usize),
                        };
                        let _ = self.events.send(ev);
                    }
                }
                Some(LRESULT(0))
            }
            WM_MOUSEMOVE if self.dragging => {
                let mut p = POINT::default();
                unsafe {
                    let _ = GetCursorPos(&mut p);
                }
                let nx = self.drag_origin.0 + (p.x - self.drag_anchor.0);
                let ny = self.drag_origin.1 + (p.y - self.drag_anchor.1);
                let (w, h) = self.window_size();
                let (cx, cy) = clamp_content_to_monitor(nx, ny, w, h, self.margin);
                self.drag_pin = Some((cx, cy));
                self.drag_pin_margin = (self.margin.0, self.margin.1);
                unsafe {
                    let _ = SetWindowPos(
                        self.hwnd,
                        HWND_TOPMOST,
                        cx,
                        cy,
                        0,
                        0,
                        SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOZORDER,
                    );
                }
                Some(LRESULT(0))
            }
            WM_MOUSEMOVE => {
                let (sx, sy) = unsafe {
                    let mut p = POINT::default();
                    let _ = GetCursorPos(&mut p);
                    (p.x, p.y)
                };
                if (sx, sy) == self.last_cursor {
                    return Some(LRESULT(0));
                }
                self.last_cursor = (sx, sy);
                let (x, y) = mouse_pos(lparam);
                let raw = self.hit(x, y);
                self.pending_raw = raw;
                if crate::popup_menu::menu_visible() {
                    return Some(LRESULT(0));
                }
                if self.engaged {
                    if raw != self.last_hover {
                        self.last_hover = raw;
                        let _ = self.events.send(UiEvent::Hover(raw));
                    }
                } else if self.engage_at.is_none() {
                    self.engage_at =
                        Some(Instant::now() + Duration::from_millis(self.engage_delay_ms));
                }
                Some(LRESULT(0))
            }
            WM_RBUTTONDOWN => {
                if crate::popup_menu::menu_visible() {
                    return Some(LRESULT(0));
                }
                let (x, y) = mouse_pos(lparam);
                let screen = unsafe {
                    let mut p = POINT::default();
                    let _ = GetCursorPos(&mut p);
                    (p.x, p.y)
                };
                self.right_click(x, y, screen);
                Some(LRESULT(0))
            }
            WM_MOUSEWHEEL => {
                let delta = ((wparam.0 >> 16) & 0xFFFF) as u16 as i16;
                let dir = if delta > 0 { -1 } else { 1 };
                let _ = self.events.send(UiEvent::Page(dir));
                Some(LRESULT(0))
            }
            WM_SETCURSOR => {
                unsafe {
                    let cur = if self.dragging {
                        IDC_SIZEALL
                    } else {
                        IDC_ARROW
                    };
                    if let Ok(c) = LoadCursorW(None, cur) {
                        SetCursor(c);
                    }
                }
                Some(LRESULT(1))
            }
            _ => None,
        }
    }
}

#[cfg(all(test, mock_text))]
mod pixel_release_tests {
    use super::*;
    use crate::window::HIDDEN_RELEASE_AFTER;

    fn shown() -> CandidateWindow {
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut w = CandidateWindow::new(CandidateWindowConfig::default(), tx).unwrap();
        let items = ["一", "二", "三"]
            .iter()
            .map(|t| CandidateItem {
                text: t.to_string(),
                ..Default::default()
            })
            .collect();
        w.update("abc", 3, "", items, 0, -1, 1, 1);
        w.show();
        assert!(!w.window.buffer().is_empty(), "前提：画出来了");
        w
    }

    #[test]
    fn hidden_window_releases_pixels_and_redraws_identically() {
        let mut w = shown();
        let before = w.window.buffer().to_vec();
        let size = w.window.size();
        let t0 = Instant::now();
        w.hide();
        assert!(w.next_deadline().is_some(), "隐藏后要求在到期时刻唤醒");
        assert!(!w.release_idle_pixels_at(t0 + HIDDEN_RELEASE_AFTER - Duration::from_secs(1)));
        assert!(!w.window.buffer().is_empty(), "未到期不放");
        assert!(w.release_idle_pixels_at(Instant::now() + HIDDEN_RELEASE_AFTER));
        assert!(w.window.buffer().is_empty(), "到期释放像素缓冲");
        assert_eq!(w.next_deadline(), None, "放过之后不再要求唤醒");
        w.show();
        assert_eq!(w.window.size(), size);
        assert_eq!(w.window.buffer(), &before[..], "按需重建，画出来一致");
    }

    #[test]
    fn shown_again_within_window_keeps_pixels() {
        let mut w = shown();
        w.hide();
        w.show();
        assert!(!w.release_idle_pixels_at(Instant::now() + HIDDEN_RELEASE_AFTER * 2));
        assert!(!w.window.buffer().is_empty(), "期间又显示过 ⇒ 不放");
    }
}

#[cfg(all(test, mock_text))]
mod truncate_text_tests {
    use super::*;

    fn win() -> CandidateWindow {
        let (tx, _rx) = std::sync::mpsc::channel();
        CandidateWindow::new(CandidateWindowConfig::default(), tx).unwrap()
    }

    fn st() -> TextStyle<'static> {
        TextStyle::new(10.0)
    }

    #[test]
    fn fits_within_budget_returns_unchanged() {
        let w = win();
        assert_eq!(
            w.scene_input(false)
                .truncate_text_for_width("abcde", &st(), 30.0),
            "abcde"
        );
    }

    #[test]
    fn exceeds_budget_truncates_with_ellipsis() {
        let w = win();
        let out = w
            .scene_input(false)
            .truncate_text_for_width("abcdefghij", &st(), 25.0);
        assert_eq!(out, "abc…");
        assert!(w.text_renderer.measure(&out, &st()).width <= 25.0);
    }

    #[test]
    fn tiny_budget_keeps_at_least_one_char() {
        let w = win();
        assert_eq!(
            w.scene_input(false)
                .truncate_text_for_width("abcdefghij", &st(), 1.0),
            "a…"
        );
    }

    #[test]
    fn non_positive_budget_truncates_to_minimum() {
        let w = win();
        assert_eq!(
            w.scene_input(false)
                .truncate_text_for_width("abcdefghij", &st(), 0.0),
            "a…"
        );
        assert_eq!(
            w.scene_input(false)
                .truncate_text_for_width("abcdefghij", &st(), -50.0),
            "a…"
        );
    }

    #[test]
    fn empty_text_returns_unchanged() {
        let w = win();
        assert_eq!(
            w.scene_input(false)
                .truncate_text_for_width("", &st(), 25.0),
            ""
        );
        assert_eq!(
            w.scene_input(false).truncate_text_for_width("", &st(), 0.0),
            ""
        );
    }

    #[test]
    fn works_with_cjk_text() {
        let w = win();
        assert_eq!(
            w.scene_input(false)
                .truncate_text_for_width("一二三四五六", &st(), 25.0),
            "一二三…"
        );
    }

    #[test]
    fn exact_fit_boundary_is_not_truncated() {
        let w = win();
        assert_eq!(
            w.scene_input(false)
                .truncate_text_for_width("abcd", &st(), 24.0),
            "abcd"
        );
    }

    #[test]
    fn measure_style_mirrors_view_leaf_normalization() {
        assert_eq!(CandidateScene::measure_style(10.0, 0, None).weight, 0);
        assert_eq!(CandidateScene::measure_style(10.0, -1, None).weight, 0);
        assert_eq!(CandidateScene::measure_style(10.0, 700, None).weight, 700);
        assert_eq!(
            CandidateScene::measure_style(10.0, 0, Some("")).family,
            None
        );
        assert_eq!(
            CandidateScene::measure_style(10.0, 0, Some("   ")).family,
            None
        );
        assert_eq!(
            CandidateScene::measure_style(10.0, 0, Some("宋体")).family,
            Some("宋体")
        );
    }
}

#[cfg(test)]
#[path = "candidate_window_width_budget_tests.rs"]
mod width_budget_tests;

#[cfg(test)]
#[path = "candidate_window_tests.rs"]
mod tests;
