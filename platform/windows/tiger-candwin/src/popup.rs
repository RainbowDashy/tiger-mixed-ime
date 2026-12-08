#[cfg(windows)]
mod imp {
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    use tiger_types::SessionSnapshot;
    use windows::core::{s, w, HSTRING, PCWSTR};
    use windows::Win32::Foundation::{
        ERROR_CLASS_ALREADY_EXISTS, GetLastError, HINSTANCE, HMODULE, HWND, LPARAM, LRESULT, RECT,
        WPARAM,
    };
    use windows::Win32::Graphics::Direct2D::Common::{
        D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT, D2D_RECT_F, D2D_SIZE_U,
    };
    use windows::Win32::Graphics::Direct2D::{
        D2D1CreateFactory, ID2D1Factory, ID2D1HwndRenderTarget, ID2D1SolidColorBrush,
        D2D1_DRAW_TEXT_OPTIONS, D2D1_DRAW_TEXT_OPTIONS_CLIP, D2D1_DRAW_TEXT_OPTIONS_NONE,
        D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_HWND_RENDER_TARGET_PROPERTIES,
        D2D1_PRESENT_OPTIONS_IMMEDIATELY, D2D1_RENDER_TARGET_PROPERTIES, D2D1_ROUNDED_RECT,
    };
    use windows::Win32::Graphics::DirectWrite::{
        DWriteCreateFactory, IDWriteFactory, IDWriteTextFormat, DWRITE_FACTORY_TYPE_SHARED,
        DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT,
        DWRITE_FONT_WEIGHT_BOLD, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
        DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_ALIGNMENT_TRAILING,
        DWRITE_WORD_WRAPPING_NO_WRAP,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
    use windows::Win32::Graphics::Gdi::{
        BeginPaint, EndPaint, GetMonitorInfoW, InvalidateRect, MonitorFromRect, UpdateWindow,
        MONITORINFO, MONITOR_DEFAULTTONEAREST, PAINTSTRUCT,
    };
    use windows::Win32::System::LibraryLoader::{
        GetModuleHandleExW, GetModuleHandleW, GetProcAddress,
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, GetSystemMetrics, GetWindowLongPtrW,
        IsWindow, KillTimer, LoadCursorW, RegisterClassExW, SetTimer, SetWindowLongPtrW,
        SetWindowPos, ShowWindow, UnregisterClassW, CS_HREDRAW, CS_VREDRAW, GWLP_USERDATA,
        HWND_TOPMOST, IDC_ARROW, SM_CXSCREEN, SM_CYSCREEN, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
        SWP_SHOWWINDOW, SW_HIDE, WM_ERASEBKGND, WM_MOUSEACTIVATE, WM_PAINT, WM_TIMER, WNDCLASSEXW,
        WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
    };

    use crate::layout::{
        compute_popup_position, estimate_text_width, CandWinLayout, ScreenRect, PAGE_FOOTER_HEIGHT,
    };
    use crate::theme::{CandWinTheme, ColorRgba};

    const CLASS_NAME: PCWSTR = w!("TigerMixedImeCandidateWindow");
    const MA_NOACTIVATE: isize = 3;
    const POLL_TIMER_ID: usize = 1;

    static WINDOW_CLASS_POPUP_COUNT: Mutex<usize> = Mutex::new(0);
    static WINDOW_CLASS_REGISTERED: AtomicBool = AtomicBool::new(false);

    pub fn has_registered_window_class() -> bool {
        WINDOW_CLASS_REGISTERED.load(Ordering::Acquire)
    }

    struct D2DResources {
        d2d_factory: ID2D1Factory,
        render_target: Option<ID2D1HwndRenderTarget>,
        brush: Option<ID2D1SolidColorBrush>,
        target_size: (u32, u32),
        target_dpi: f32,
        fmt_candidate: IDWriteTextFormat,
        fmt_candidate_bold: IDWriteTextFormat,
        fmt_comment: IDWriteTextFormat,
    }

    impl D2DResources {
        fn new(theme: &CandWinTheme) -> Result<Self, String> {
            let d2d_factory: ID2D1Factory = unsafe {
                D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)
                    .map_err(|e| format!("D2D1CreateFactory failed: {e}"))?
            };
            let dwrite: IDWriteFactory = unsafe {
                DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)
                    .map_err(|e| format!("DWriteCreateFactory failed: {e}"))?
            };
            let font = HSTRING::from(&theme.font_family);
            let fmt_candidate =
                make_text_format(&dwrite, &font, theme.candidate_font_size, DWRITE_FONT_WEIGHT_NORMAL)?;
            let fmt_candidate_bold =
                make_text_format(&dwrite, &font, theme.candidate_font_size, DWRITE_FONT_WEIGHT_BOLD)?;
            let fmt_comment =
                make_text_format(&dwrite, &font, theme.comment_font_size, DWRITE_FONT_WEIGHT_NORMAL)?;
            unsafe {
                let _ = fmt_comment.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_TRAILING);
            }
            Ok(Self {
                d2d_factory,
                render_target: None,
                brush: None,
                target_size: (0, 0),
                target_dpi: 96.0,
                fmt_candidate,
                fmt_candidate_bold,
                fmt_comment,
            })
        }

        fn discard_target(&mut self) {
            self.render_target = None;
            self.brush = None;
            self.target_size = (0, 0);
            self.target_dpi = 96.0;
        }

        fn ensure_target(
            &mut self,
            hwnd: HWND,
            width: u32,
            height: u32,
            dpi: f32,
            initial_color: &D2D1_COLOR_F,
        ) -> Result<(ID2D1HwndRenderTarget, ID2D1SolidColorBrush), String> {
            let (w, h) = (width.max(1), height.max(1));
            let dpi = if dpi.is_finite() && dpi >= 48.0 { dpi } else { 96.0 };

            if self.render_target.is_none() {
                let rt_props = D2D1_RENDER_TARGET_PROPERTIES {
                    pixelFormat: D2D1_PIXEL_FORMAT {
                        format: DXGI_FORMAT_B8G8R8A8_UNORM,
                        alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
                    },
                    dpiX: dpi,
                    dpiY: dpi,
                    ..Default::default()
                };
                let hwnd_props = D2D1_HWND_RENDER_TARGET_PROPERTIES {
                    hwnd,
                    pixelSize: D2D_SIZE_U { width: w, height: h },
                    // Present without waiting for DWM VSync so typing on the host UI thread stays sub-ms.
                    presentOptions: D2D1_PRESENT_OPTIONS_IMMEDIATELY,
                };
                let rt = unsafe {
                    self.d2d_factory
                        .CreateHwndRenderTarget(&rt_props, &hwnd_props)
                        .map_err(|e| format!("CreateHwndRenderTarget failed: {e}"))?
                };
                let brush = unsafe {
                    rt.CreateSolidColorBrush(initial_color, None)
                        .map_err(|e| format!("CreateSolidColorBrush failed: {e}"))?
                };
                self.render_target = Some(rt);
                self.brush = Some(brush);
                self.target_size = (w, h);
                self.target_dpi = dpi;
            }
            let rt = self.render_target.as_ref().unwrap().clone();
            let brush = self.brush.as_ref().unwrap().clone();
            if (self.target_dpi - dpi).abs() > 0.5 {
                unsafe { rt.SetDpi(dpi, dpi) };
                self.target_dpi = dpi;
            }
            if self.target_size != (w, h) {
                unsafe {
                    let _ = rt.Resize(&D2D_SIZE_U { width: w, height: h });
                }
                self.target_size = (w, h);
            }
            Ok((rt, brush))
        }
    }

    fn make_text_format(
        dwrite: &IDWriteFactory,
        font_family: &HSTRING,
        size: f32,
        weight: DWRITE_FONT_WEIGHT,
    ) -> Result<IDWriteTextFormat, String> {
        let fmt = unsafe {
            dwrite
                .CreateTextFormat(
                    font_family,
                    None,
                    weight,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    size,
                    w!("zh-CN"),
                )
                .map_err(|e| format!("CreateTextFormat failed: {e}"))?
        };
        unsafe {
            let _ = fmt.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
            let _ = fmt.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_LEADING);
            let _ = fmt.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
        }
        Ok(fmt)
    }

    unsafe fn draw_str_opts(
        rt: &ID2D1HwndRenderTarget,
        brush: &ID2D1SolidColorBrush,
        fmt: &IDWriteTextFormat,
        color: ColorRgba,
        text: &str,
        rect: D2D_RECT_F,
        options: D2D1_DRAW_TEXT_OPTIONS,
    ) {
        brush.SetColor(&color.to_d2d());
        let utf16: Vec<u16> = text.encode_utf16().collect();
        rt.DrawText(&utf16, fmt, &rect, brush, options, Default::default());
    }

    unsafe fn draw_str(
        rt: &ID2D1HwndRenderTarget,
        brush: &ID2D1SolidColorBrush,
        fmt: &IDWriteTextFormat,
        color: ColorRgba,
        text: &str,
        rect: D2D_RECT_F,
    ) {
        draw_str_opts(rt, brush, fmt, color, text, rect, D2D1_DRAW_TEXT_OPTIONS_NONE);
    }

    struct PopupState {
        theme: CandWinTheme,
        follow_system_theme: bool,
        layout: Option<CandWinLayout>,
        dpi: f32,
        pixel_size: (u32, u32),
        d2d: D2DResources,
    }

    struct WindowContext {
        state: RefCell<PopupState>,
        on_timer: RefCell<Option<Rc<dyn Fn()>>>,
    }

    impl PopupState {
        fn paint(&mut self, hwnd: HWND) {
            let Some(layout) = self.layout.clone() else { return };
            let dpi = if self.dpi.is_finite() && self.dpi >= 48.0 { self.dpi } else { 96.0 };
            let (w, h) = if self.pixel_size.0 > 0 && self.pixel_size.1 > 0 {
                self.pixel_size
            } else {
                let s = dpi / 96.0;
                ((layout.width * s).ceil().max(1.0) as u32, (layout.height * s).ceil().max(1.0) as u32)
            };
            let bg_d2d = self.theme.background.to_d2d();
            let Ok((rt, brush)) = self.d2d.ensure_target(hwnd, w, h, dpi, &bg_d2d) else { return };

            let theme = &self.theme;
            unsafe {
                rt.BeginDraw();
                rt.Clear(Some(&bg_d2d));

                let outer = D2D1_ROUNDED_RECT {
                    rect: D2D_RECT_F {
                        left: 0.5,
                        top: 0.5,
                        right: layout.width - 0.5,
                        bottom: layout.height - 0.5,
                    },
                    radiusX: theme.corner_radius,
                    radiusY: theme.corner_radius,
                };
                brush.SetColor(&bg_d2d);
                rt.FillRoundedRectangle(&outer, &brush);
                brush.SetColor(&theme.border.to_d2d());
                rt.DrawRoundedRectangle(&outer, &brush, 1.0, None);

                for row in &layout.candidates {
                    let bottom = row.y_top + row.height;
                    if row.is_selected {
                        let pill = D2D1_ROUNDED_RECT {
                            rect: D2D_RECT_F {
                                left: theme.padding_x - 4.0,
                                top: row.y_top,
                                right: layout.width - theme.padding_x + 4.0,
                                bottom,
                            },
                            radiusX: 5.0,
                            radiusY: 5.0,
                        };
                        brush.SetColor(&theme.highlight_bg.to_d2d());
                        rt.FillRoundedRectangle(&pill, &brush);
                        brush.SetColor(&theme.highlight_border.to_d2d());
                        rt.DrawRoundedRectangle(&pill, &brush, 1.0, None);
                    }

                    let idx_col = if row.is_selected { theme.highlight_index_color } else { theme.index_color };
                    draw_str(
                        &rt,
                        &brush,
                        &self.d2d.fmt_candidate_bold,
                        idx_col,
                        &format!("{}.", row.index),
                        D2D_RECT_F { left: theme.padding_x + 2.0, top: row.y_top, right: theme.padding_x + 24.0, bottom },
                    );

                    let text_left = theme.padding_x + 26.0;
                    let text_right = layout.width - theme.padding_x - 4.0;
                    let (text_col, text_fmt) = if row.is_selected {
                        (theme.text_primary, &self.d2d.fmt_candidate_bold)
                    } else {
                        (theme.text_secondary, &self.d2d.fmt_candidate)
                    };
                    let comment_bounds = row.comment.as_deref().map(|comment| {
                        let span = (text_right - text_left).max(32.0);
                        let comment_w = (estimate_text_width(comment, theme.comment_font_size) + 6.0)
                            .clamp(24.0, span * 0.45);
                        let comment_left = (text_right - comment_w).max(text_left + 20.0);
                        (comment, comment_left)
                    });
                    let candidate_right = match comment_bounds {
                        Some((_, comment_left)) => (comment_left - 6.0).max(text_left),
                        None => text_right,
                    };
                    draw_str_opts(
                        &rt,
                        &brush,
                        text_fmt,
                        text_col,
                        &row.text,
                        D2D_RECT_F { left: text_left, top: row.y_top, right: candidate_right, bottom },
                        D2D1_DRAW_TEXT_OPTIONS_CLIP,
                    );

                    if let Some((comment, comment_left)) = comment_bounds {
                        draw_str_opts(
                            &rt,
                            &brush,
                            &self.d2d.fmt_comment,
                            theme.text_muted,
                            comment,
                            D2D_RECT_F { left: comment_left, top: row.y_top, right: text_right, bottom },
                            D2D1_DRAW_TEXT_OPTIONS_CLIP,
                        );
                    }
                }

                if let Some(page) = &layout.page_indicator {
                    let bottom = layout.height - theme.padding_y + 2.0;
                    draw_str(
                        &rt,
                        &brush,
                        &self.d2d.fmt_comment,
                        theme.text_muted,
                        page,
                        D2D_RECT_F {
                            left: theme.padding_x,
                            top: bottom - PAGE_FOOTER_HEIGHT,
                            right: layout.width - theme.padding_x - 4.0,
                            bottom,
                        },
                    );
                }

                if rt.EndDraw(None, None).is_err() {
                    self.d2d.discard_target();
                }
            }
        }
    }

    /// Pin `WindowContext` on the stack for the duration of a Win32 message so a reentrant
    /// `CandidatePopup::drop` (e.g. `Deactivate` during `WM_TIMER`) cannot free it mid-callback.
    ///
    /// SAFETY: `GWLP_USERDATA` is always populated via `Rc::as_ptr(&ctx)` and cleared to `0`
    /// before `CandidatePopup` drops `ctx`, and Win32 delivers messages strictly on the creator STA thread.
    unsafe fn pin_window_context(hwnd: HWND) -> Option<Rc<WindowContext>> {
        let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const WindowContext;
        if ptr.is_null() {
            return None;
        }
        Rc::increment_strong_count(ptr);
        Some(Rc::from_raw(ptr))
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        match msg {
            WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE),
            WM_ERASEBKGND => LRESULT(1),
            WM_PAINT => {
                let mut ps = PAINTSTRUCT::default();
                let _ = BeginPaint(hwnd, &mut ps);
                if let Some(ctx) = pin_window_context(hwnd) {
                    if let Ok(mut state) = ctx.state.try_borrow_mut() {
                        state.paint(hwnd);
                    }
                }
                let _ = EndPaint(hwnd, &ps);
                LRESULT(0)
            }
            WM_TIMER if wparam.0 == POLL_TIMER_ID => {
                if let Some(ctx) = pin_window_context(hwnd) {
                    let cb = ctx.on_timer.try_borrow().ok().and_then(|opt| opt.clone());
                    if let Some(cb) = cb {
                        cb();
                    }
                }
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    fn module_hinstance() -> HINSTANCE {
        let mut hmod = HMODULE::default();
        let addr = wnd_proc as *const () as *const u16;
        let flags =
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
        let ok = unsafe { GetModuleHandleExW(flags, PCWSTR(addr), &mut hmod) }.is_ok()
            && !hmod.is_invalid();
        if ok {
            hmod.into()
        } else {
            unsafe { GetModuleHandleW(None).unwrap_or_default().into() }
        }
    }

    fn acquire_window_class() -> Result<(), String> {
        let mut count = WINDOW_CLASS_POPUP_COUNT.lock().unwrap_or_else(|p| p.into_inner());
        if !WINDOW_CLASS_REGISTERED.load(Ordering::Acquire) {
            let hinstance = module_hinstance();
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(wnd_proc),
                hInstance: hinstance,
                hCursor: unsafe { LoadCursorW(None, IDC_ARROW).unwrap_or_default() },
                lpszClassName: CLASS_NAME,
                ..Default::default()
            };
            let atom = unsafe { RegisterClassExW(&wc) };
            if atom == 0 && unsafe { GetLastError() } != ERROR_CLASS_ALREADY_EXISTS {
                return Err("RegisterClassExW failed for TigerMixedImeCandidateWindow".to_string());
            }
            WINDOW_CLASS_REGISTERED.store(true, Ordering::Release);
        }
        *count = count.saturating_add(1);
        Ok(())
    }

    fn release_window_class() {
        let mut count = WINDOW_CLASS_POPUP_COUNT.lock().unwrap_or_else(|p| p.into_inner());
        *count = count.saturating_sub(1);
        if *count == 0 && WINDOW_CLASS_REGISTERED.load(Ordering::Acquire) {
            let hinstance = module_hinstance();
            if unsafe { UnregisterClassW(CLASS_NAME, hinstance) }.is_ok() {
                WINDOW_CLASS_REGISTERED.store(false, Ordering::Release);
            }
        }
    }

    fn window_dpi(hwnd: HWND) -> f32 {
        type GetDpiForWindowFn = unsafe extern "system" fn(HWND) -> u32;
        unsafe {
            if let Ok(user32) = GetModuleHandleW(w!("user32.dll")) {
                if let Some(proc) = GetProcAddress(user32, s!("GetDpiForWindow")) {
                    let func: GetDpiForWindowFn = std::mem::transmute(proc);
                    let dpi = func(hwnd);
                    if dpi >= 48 {
                        return dpi as f32;
                    }
                }
            }
        }
        96.0
    }

    fn work_area_for_anchor(anchor: ScreenRect) -> ScreenRect {
        let query_rect = RECT {
            left: anchor.left.min(anchor.right),
            top: anchor.top.min(anchor.bottom),
            right: anchor.left.max(anchor.right).max(anchor.left.min(anchor.right).saturating_add(1)),
            bottom: anchor.top.max(anchor.bottom).max(anchor.top.min(anchor.bottom).saturating_add(1)),
        };
        unsafe {
            let hmon = MonitorFromRect(&query_rect, MONITOR_DEFAULTTONEAREST);
            if !hmon.is_invalid() {
                let mut mi = MONITORINFO {
                    cbSize: std::mem::size_of::<MONITORINFO>() as u32,
                    ..Default::default()
                };
                if GetMonitorInfoW(hmon, &mut mi).as_bool() {
                    return ScreenRect::new(mi.rcWork.left, mi.rcWork.top, mi.rcWork.right, mi.rcWork.bottom);
                }
            }
            ScreenRect::new(0, 0, GetSystemMetrics(SM_CXSCREEN).max(640), GetSystemMetrics(SM_CYSCREEN).max(480))
        }
    }

    fn normalize_owner(owner: Option<HWND>) -> Option<HWND> {
        owner.filter(|h| !h.is_invalid() && unsafe { IsWindow(*h).as_bool() })
    }

    fn create_popup_hwnd(owner: Option<HWND>, raw_ptr: isize) -> Result<(HWND, Option<HWND>), String> {
        let hinstance = module_hinstance();
        let create = |parent: HWND| unsafe {
            CreateWindowExW(
                WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST,
                CLASS_NAME,
                w!("tiger-mixed-ime"),
                WS_POPUP,
                0,
                0,
                320,
                200,
                parent,
                None,
                hinstance,
                None,
            )
        };
        // Bind to same-process top-level owner so Win32 places the popup in the host's Z-order band.
        let (hwnd, effective_owner) = match normalize_owner(owner) {
            Some(owner_hwnd) => match create(owner_hwnd) {
                Ok(h) => (h, Some(owner_hwnd)),
                Err(_) => (create(HWND::default()).map_err(|e| format!("CreateWindowExW failed: {e}"))?, None),
            },
            None => (create(HWND::default()).map_err(|e| format!("CreateWindowExW failed: {e}"))?, None),
        };
        unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, raw_ptr) };
        Ok((hwnd, effective_owner))
    }

    pub struct CandidatePopup {
        hwnd: HWND,
        owner: Option<HWND>,
        ctx: Rc<WindowContext>,
        visible: bool,
        last_rect: (i32, i32, i32, i32),
        timer_interval_ms: Option<u32>,
    }

    impl CandidatePopup {
        pub fn new(theme: CandWinTheme) -> Result<Self, String> {
            Self::create(theme, false, None)
        }

        pub fn new_with_owner(theme: CandWinTheme, owner: Option<HWND>) -> Result<Self, String> {
            Self::create(theme, true, owner)
        }

        fn create(
            theme: CandWinTheme,
            follow_system_theme: bool,
            owner: Option<HWND>,
        ) -> Result<Self, String> {
            acquire_window_class()?;
            let d2d = match D2DResources::new(&theme) {
                Ok(res) => res,
                Err(e) => {
                    release_window_class();
                    return Err(e);
                }
            };
            let ctx = Rc::new(WindowContext {
                state: RefCell::new(PopupState {
                    theme,
                    follow_system_theme,
                    layout: None,
                    dpi: 96.0,
                    pixel_size: (320, 200),
                    d2d,
                }),
                on_timer: RefCell::new(None),
            });
            let raw_ptr = Rc::as_ptr(&ctx) as isize;
            let (hwnd, effective_owner) = match create_popup_hwnd(owner, raw_ptr) {
                Ok(pair) => pair,
                Err(e) => {
                    release_window_class();
                    return Err(e);
                }
            };
            Ok(Self {
                hwnd,
                owner: effective_owner,
                ctx,
                visible: false,
                last_rect: (0, 0, 320, 200),
                timer_interval_ms: None,
            })
        }

        fn is_hwnd_alive(&self) -> bool {
            !self.hwnd.is_invalid() && unsafe { IsWindow(self.hwnd).as_bool() }
        }

        fn ensure_window_for_owner(&mut self, desired_owner: Option<HWND>) -> bool {
            let valid_desired = normalize_owner(desired_owner);
            let alive = self.is_hwnd_alive();
            if alive && !(valid_desired.is_some() && self.owner != valid_desired) {
                return true;
            }

            let saved_timer = self.timer_interval_ms.take();
            if alive {
                unsafe {
                    if saved_timer.is_some() {
                        let _ = KillTimer(self.hwnd, POLL_TIMER_ID);
                    }
                    SetWindowLongPtrW(self.hwnd, GWLP_USERDATA, 0);
                    let _ = DestroyWindow(self.hwnd);
                }
            }
            if let Ok(mut st) = self.ctx.state.try_borrow_mut() {
                st.d2d.discard_target();
            }

            let raw_ptr = Rc::as_ptr(&self.ctx) as isize;
            let target_owner = valid_desired.or_else(|| normalize_owner(self.owner));
            let Ok((new_hwnd, effective_owner)) = create_popup_hwnd(target_owner, raw_ptr) else {
                self.hwnd = HWND::default();
                self.owner = None;
                self.visible = false;
                return false;
            };

            self.hwnd = new_hwnd;
            self.owner = effective_owner;
            self.visible = false;
            self.last_rect = (0, 0, 0, 0);
            if let Some(interval_ms) = saved_timer {
                self.start_poll_timer(interval_ms);
            }
            true
        }

        pub fn update_and_show(&mut self, x: i32, y: i32, snapshot: &SessionSnapshot) {
            self.update_and_show_for_anchor(ScreenRect::from_point(x, y), None, snapshot);
        }

        pub fn update_and_show_for_anchor(
            &mut self,
            anchor: ScreenRect,
            owner: Option<HWND>,
            snapshot: &SessionSnapshot,
        ) {
            if !CandWinLayout::should_show(snapshot) {
                self.hide();
                return;
            }
            if !self.ensure_window_for_owner(owner) {
                return;
            }

            let (dip_w, dip_h) = {
                let Ok(mut st) = self.ctx.state.try_borrow_mut() else { return };
                if st.follow_system_theme {
                    st.theme = CandWinTheme::system_default();
                }
                let layout = CandWinLayout::from_snapshot(snapshot, &st.theme);
                let dims = (layout.width, layout.height);
                st.layout = Some(layout);
                dims
            };

            let work_area = work_area_for_anchor(anchor);
            let compute_rect = |dpi_val: f32| -> (i32, i32, i32, i32) {
                let s = dpi_val / 96.0;
                let (w, h) = ((dip_w * s).ceil().max(1.0) as i32, (dip_h * s).ceil().max(1.0) as i32);
                let gap = (4.0 * s).round().max(2.0) as i32;
                let (x, y) = compute_popup_position(anchor, w, h, work_area, gap);
                (x, y, w, h)
            };

            let mut dpi = window_dpi(self.hwnd);
            let mut next_rect = compute_rect(dpi);
            {
                let Ok(mut st) = self.ctx.state.try_borrow_mut() else { return };
                st.dpi = dpi;
                st.pixel_size = (next_rect.2 as u32, next_rect.3 as u32);
            }

            unsafe {
                let apply_pos = |hwnd: HWND, visible: bool, prev: (i32, i32, i32, i32), r: (i32, i32, i32, i32)| {
                    let mut flags = SWP_NOACTIVATE;
                    if !visible {
                        flags |= SWP_SHOWWINDOW;
                    } else {
                        if prev.0 == r.0 && prev.1 == r.1 { flags |= SWP_NOMOVE; }
                        if prev.2 == r.2 && prev.3 == r.3 { flags |= SWP_NOSIZE; }
                    }
                    let _ = SetWindowPos(hwnd, HWND_TOPMOST, r.0, r.1, r.2, r.3, flags);
                };

                apply_pos(self.hwnd, self.visible, self.last_rect, next_rect);
                self.visible = true;
                self.last_rect = next_rect;

                let new_dpi = window_dpi(self.hwnd);
                if (new_dpi - dpi).abs() > 0.5 {
                    dpi = new_dpi;
                    next_rect = compute_rect(dpi);
                    if let Ok(mut st) = self.ctx.state.try_borrow_mut() {
                        st.dpi = dpi;
                        st.pixel_size = (next_rect.2 as u32, next_rect.3 as u32);
                    }
                    apply_pos(self.hwnd, true, self.last_rect, next_rect);
                    self.last_rect = next_rect;
                }

                let _ = InvalidateRect(self.hwnd, None::<*const RECT>, false);
                let _ = UpdateWindow(self.hwnd);
            }
        }

        pub fn hide(&mut self) {
            self.stop_poll_timer();
            if self.visible {
                if self.is_hwnd_alive() {
                    unsafe {
                        let _ = ShowWindow(self.hwnd, SW_HIDE);
                    }
                }
                self.visible = false;
            }
        }

        pub fn set_poll_timer_callback<F: Fn() + 'static>(&mut self, cb: F) {
            if let Ok(mut slot) = self.ctx.on_timer.try_borrow_mut() {
                *slot = Some(Rc::new(cb));
            }
        }

        pub fn start_poll_timer(&mut self, interval_ms: u32) {
            let interval = interval_ms.max(1);
            if self.timer_interval_ms.is_none() && self.is_hwnd_alive() {
                unsafe {
                    if SetTimer(self.hwnd, POLL_TIMER_ID, interval, None) != 0 {
                        self.timer_interval_ms = Some(interval);
                    }
                }
            }
        }

        pub fn stop_poll_timer(&mut self) {
            if self.timer_interval_ms.take().is_some() && self.is_hwnd_alive() {
                unsafe {
                    let _ = KillTimer(self.hwnd, POLL_TIMER_ID);
                }
            }
        }
    }

    impl Drop for CandidatePopup {
        fn drop(&mut self) {
            self.stop_poll_timer();
            if let Ok(mut cb) = self.ctx.on_timer.try_borrow_mut() {
                *cb = None;
            }
            if self.is_hwnd_alive() {
                unsafe {
                    SetWindowLongPtrW(self.hwnd, GWLP_USERDATA, 0);
                    let _ = DestroyWindow(self.hwnd);
                }
            }
            release_window_class();
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use tiger_types::SessionSnapshot;

    use crate::layout::{CandWinLayout, ScreenRect};
    use crate::theme::CandWinTheme;

    pub fn has_registered_window_class() -> bool {
        false
    }

    pub struct CandidatePopup(CandWinTheme);

    impl CandidatePopup {
        pub fn new(theme: CandWinTheme) -> Result<Self, String> {
            Ok(Self(theme))
        }

        pub fn update_and_show(&mut self, x: i32, y: i32, snapshot: &SessionSnapshot) {
            self.update_and_show_for_anchor(ScreenRect::from_point(x, y), (), snapshot);
        }

        pub fn update_and_show_for_anchor(&mut self, _: ScreenRect, _: (), snapshot: &SessionSnapshot) {
            if CandWinLayout::should_show(snapshot) {
                let _ = CandWinLayout::from_snapshot(snapshot, &self.0);
            }
        }

        pub fn hide(&mut self) {}
        pub fn set_poll_timer_callback<F: Fn() + 'static>(&mut self, _cb: F) {}
        pub fn start_poll_timer(&mut self, _interval_ms: u32) {}
        pub fn stop_poll_timer(&mut self) {}
    }
}

pub use imp::{has_registered_window_class, CandidatePopup};
