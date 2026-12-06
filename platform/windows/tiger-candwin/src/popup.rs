//! Non-activating Win32 + Direct2D/DirectWrite candidate popup window.

#[cfg(windows)]
mod imp {
    use std::cell::RefCell;
    use std::sync::Once;

    use tiger_types::SessionSnapshot;
    use windows::core::{w, HSTRING, PCWSTR};
    use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
    use windows::Win32::Graphics::Direct2D::Common::{
        D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_PIXEL_FORMAT, D2D_POINT_2F, D2D_RECT_F, D2D_SIZE_U,
    };
    use windows::Win32::Graphics::Direct2D::{
        D2D1CreateFactory, ID2D1Factory, ID2D1HwndRenderTarget, ID2D1SolidColorBrush,
        D2D1_DRAW_TEXT_OPTIONS_NONE, D2D1_FACTORY_TYPE_SINGLE_THREADED,
        D2D1_HWND_RENDER_TARGET_PROPERTIES, D2D1_PRESENT_OPTIONS_IMMEDIATELY,
        D2D1_RENDER_TARGET_PROPERTIES, D2D1_ROUNDED_RECT,
    };
    use windows::Win32::Graphics::DirectWrite::{
        DWriteCreateFactory, IDWriteFactory, IDWriteTextFormat, DWRITE_FACTORY_TYPE_SHARED,
        DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT_BOLD,
        DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
        DWRITE_TEXT_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_ALIGNMENT_TRAILING,
        DWRITE_WORD_WRAPPING_NO_WRAP,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
    use windows::Win32::Graphics::Gdi::{
        BeginPaint, EndPaint, InvalidateRect, UpdateWindow, PAINTSTRUCT,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, GetWindowLongPtrW, KillTimer, LoadCursorW,
        RegisterClassExW, SetTimer, SetWindowLongPtrW, SetWindowPos, ShowWindow, CS_HREDRAW,
        CS_VREDRAW, GWLP_USERDATA, HWND_TOPMOST, IDC_ARROW, SWP_NOACTIVATE, SWP_NOMOVE,
        SWP_NOSIZE, SWP_NOZORDER, SWP_SHOWWINDOW, SW_HIDE, WM_ERASEBKGND, WM_MOUSEACTIVATE,
        WM_PAINT, WM_TIMER, WNDCLASSEXW, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
        WS_POPUP,
    };

    use crate::layout::{estimate_text_width, CandWinLayout};
    use crate::theme::CandWinTheme;

    const CLASS_NAME: PCWSTR = w!("TigerMixedImeCandidateWindow");
    const MA_NOACTIVATE: isize = 3;
    const POLL_TIMER_ID: usize = 1;

    static REGISTER_CLASS: Once = Once::new();

    struct D2DResources {
        d2d_factory: ID2D1Factory,
        dwrite_factory: IDWriteFactory,
        render_target: Option<ID2D1HwndRenderTarget>,
        brush: Option<ID2D1SolidColorBrush>,
        target_size: (u32, u32),
        fmt_preedit: IDWriteTextFormat,
        fmt_candidate: IDWriteTextFormat,
        fmt_candidate_bold: IDWriteTextFormat,
        fmt_comment: IDWriteTextFormat,
        fmt_badge: IDWriteTextFormat,
    }

    impl D2DResources {
        fn new(theme: &CandWinTheme) -> Result<Self, String> {
            let d2d_factory: ID2D1Factory = unsafe {
                D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)
                    .map_err(|e| format!("D2D1CreateFactory failed: {e}"))?
            };
            let dwrite_factory: IDWriteFactory = unsafe {
                DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)
                    .map_err(|e| format!("DWriteCreateFactory failed: {e}"))?
            };

            let font = HSTRING::from(&theme.font_family);
            let fmt_preedit =
                make_text_format(&dwrite_factory, &font, theme.preedit_font_size, DWRITE_FONT_WEIGHT_SEMI_BOLD)?;
            let fmt_candidate =
                make_text_format(&dwrite_factory, &font, theme.candidate_font_size, DWRITE_FONT_WEIGHT_NORMAL)?;
            let fmt_candidate_bold =
                make_text_format(&dwrite_factory, &font, theme.candidate_font_size, DWRITE_FONT_WEIGHT_BOLD)?;
            let fmt_comment =
                make_text_format(&dwrite_factory, &font, theme.comment_font_size, DWRITE_FONT_WEIGHT_NORMAL)?;
            let fmt_badge =
                make_text_format(&dwrite_factory, &font, theme.badge_font_size, DWRITE_FONT_WEIGHT_SEMI_BOLD)?;

            unsafe {
                let _ = fmt_badge.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER);
            }

            Ok(Self {
                d2d_factory,
                dwrite_factory,
                render_target: None,
                brush: None,
                target_size: (0, 0),
                fmt_preedit,
                fmt_candidate,
                fmt_candidate_bold,
                fmt_comment,
                fmt_badge,
            })
        }

        fn ensure_target(
            &mut self,
            hwnd: HWND,
            width: u32,
            height: u32,
            initial_color: &windows::Win32::Graphics::Direct2D::Common::D2D1_COLOR_F,
        ) -> Result<(ID2D1HwndRenderTarget, ID2D1SolidColorBrush), String> {
            let w = width.max(1);
            let h = height.max(1);
            if self.render_target.is_none() {
                let rt_props = D2D1_RENDER_TARGET_PROPERTIES {
                    pixelFormat: D2D1_PIXEL_FORMAT {
                        format: DXGI_FORMAT_B8G8R8A8_UNORM,
                        alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
                    },
                    ..Default::default()
                };
                let hwnd_props = D2D1_HWND_RENDER_TARGET_PROPERTIES {
                    hwnd,
                    pixelSize: D2D_SIZE_U {
                        width: w,
                        height: h,
                    },
                    // Never block the host application's UI thread waiting for DWM VSync.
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
            }
            let rt = self
                .render_target
                .as_ref()
                .expect("render_target just initialized")
                .clone();
            if self.brush.is_none() {
                let brush = unsafe {
                    rt.CreateSolidColorBrush(initial_color, None)
                        .map_err(|e| format!("CreateSolidColorBrush failed: {e}"))?
                };
                self.brush = Some(brush);
            }
            let brush = self
                .brush
                .as_ref()
                .expect("brush just initialized")
                .clone();
            if self.target_size != (w, h) {
                let size = D2D_SIZE_U {
                    width: w,
                    height: h,
                };
                unsafe {
                    let _ = rt.Resize(&size);
                }
                self.target_size = (w, h);
            }
            Ok((rt, brush))
        }

        fn rebuild_formats(&mut self, theme: &CandWinTheme) {
            let font = HSTRING::from(&theme.font_family);
            if let Ok(f) = make_text_format(&self.dwrite_factory, &font, theme.preedit_font_size, DWRITE_FONT_WEIGHT_SEMI_BOLD) {
                self.fmt_preedit = f;
            }
            if let Ok(f) = make_text_format(&self.dwrite_factory, &font, theme.candidate_font_size, DWRITE_FONT_WEIGHT_NORMAL) {
                self.fmt_candidate = f;
            }
            if let Ok(f) = make_text_format(&self.dwrite_factory, &font, theme.candidate_font_size, DWRITE_FONT_WEIGHT_BOLD) {
                self.fmt_candidate_bold = f;
            }
            if let Ok(f) = make_text_format(&self.dwrite_factory, &font, theme.comment_font_size, DWRITE_FONT_WEIGHT_NORMAL) {
                self.fmt_comment = f;
            }
            if let Ok(f) = make_text_format(&self.dwrite_factory, &font, theme.badge_font_size, DWRITE_FONT_WEIGHT_SEMI_BOLD) {
                unsafe {
                    let _ = f.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER);
                }
                self.fmt_badge = f;
            }
        }
    }

    fn make_text_format(
        dwrite: &IDWriteFactory,
        font_family: &HSTRING,
        size: f32,
        weight: windows::Win32::Graphics::DirectWrite::DWRITE_FONT_WEIGHT,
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

    struct PopupState {
        theme: CandWinTheme,
        layout: Option<CandWinLayout>,
        d2d: D2DResources,
    }

    struct WindowContext {
        state: RefCell<PopupState>,
        on_timer: RefCell<Option<Box<dyn FnMut()>>>,
    }

    impl PopupState {
        fn paint(&mut self, hwnd: HWND) {
            let Some(layout) = self.layout.clone() else {
                return;
            };
            let w = layout.width.ceil() as u32;
            let h = layout.height.ceil() as u32;
            let bg_d2d = self.theme.background.to_d2d();

            let Ok((rt, brush)) = self.d2d.ensure_target(hwnd, w, h, &bg_d2d) else {
                return;
            };

            let theme = &self.theme;
            unsafe {
                rt.BeginDraw();
                rt.Clear(Some(&bg_d2d));

                // Rounded outer frame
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

                // Preedit line
                let mut cursor_x = theme.padding_x;
                let preedit_top = theme.padding_y;
                let preedit_bottom = preedit_top + theme.preedit_height;

                for run in &layout.preedit_runs {
                    let color = theme.color_for_style(&run.style, run.frozen);
                    let run_w = estimate_text_width(&run.display, theme.preedit_font_size) + 4.0;
                    brush.SetColor(&color.to_d2d());
                    let text_u16: Vec<u16> = run.display.encode_utf16().collect();
                    let rect = D2D_RECT_F {
                        left: cursor_x,
                        top: preedit_top,
                        right: (cursor_x + run_w + 16.0).min(layout.width - theme.padding_x),
                        bottom: preedit_bottom,
                    };
                    rt.DrawText(
                        &text_u16,
                        &self.d2d.fmt_preedit,
                        &rect,
                        &brush,
                        D2D1_DRAW_TEXT_OPTIONS_NONE,
                        Default::default(),
                    );

                    // Subtle underline for active (non-frozen) spans
                    if !run.frozen {
                        rt.DrawLine(
                            D2D_POINT_2F {
                                x: cursor_x,
                                y: preedit_bottom - 2.0,
                            },
                            D2D_POINT_2F {
                                x: (cursor_x + run_w - 2.0).min(layout.width - theme.padding_x),
                                y: preedit_bottom - 2.0,
                            },
                            &brush,
                            1.25,
                            None,
                        );
                    }
                    cursor_x += run_w;

                    // Optional badge pill (#2, EN, 拼)
                    if let Some(badge) = &run.badge {
                        let badge_w = estimate_text_width(badge, theme.badge_font_size) + 10.0;
                        let pill_rect = D2D1_ROUNDED_RECT {
                            rect: D2D_RECT_F {
                                left: cursor_x,
                                top: preedit_top + 6.0,
                                right: cursor_x + badge_w,
                                bottom: preedit_bottom - 6.0,
                            },
                            radiusX: 4.0,
                            radiusY: 4.0,
                        };
                        let bg_col = theme.badge_bg_for(badge);
                        brush.SetColor(&bg_col.to_d2d());
                        rt.FillRoundedRectangle(&pill_rect, &brush);
                        brush.SetColor(&theme.badge_fg.to_d2d());
                        let badge_u16: Vec<u16> = badge.encode_utf16().collect();
                        rt.DrawText(
                            &badge_u16,
                            &self.d2d.fmt_badge,
                            &pill_rect.rect,
                            &brush,
                            D2D1_DRAW_TEXT_OPTIONS_NONE,
                            Default::default(),
                        );
                        cursor_x += badge_w + 4.0;
                    }
                }

                // Right-aligned mode pill
                if !layout.mode_label.is_empty() {
                    let mode_w = estimate_text_width(&layout.mode_label, theme.badge_font_size) + 12.0;
                    let pill_left = (layout.width - theme.padding_x - mode_w).max(cursor_x + 6.0);
                    if pill_left + 20.0 < layout.width - theme.padding_x {
                        let pill_rect = D2D1_ROUNDED_RECT {
                            rect: D2D_RECT_F {
                                left: pill_left,
                                top: preedit_top + 6.0,
                                right: layout.width - theme.padding_x,
                                bottom: preedit_bottom - 6.0,
                            },
                            radiusX: 4.0,
                            radiusY: 4.0,
                        };
                        brush.SetColor(&theme.badge_bg.to_d2d());
                        rt.FillRoundedRectangle(&pill_rect, &brush);
                        brush.SetColor(&theme.text_muted.to_d2d());
                        let mode_u16: Vec<u16> = layout.mode_label.encode_utf16().collect();
                        rt.DrawText(
                            &mode_u16,
                            &self.d2d.fmt_badge,
                            &pill_rect.rect,
                            &brush,
                            D2D1_DRAW_TEXT_OPTIONS_NONE,
                            Default::default(),
                        );
                    }
                }

                // Divider between preedit and candidates
                if !layout.candidates.is_empty() {
                    brush.SetColor(&theme.divider.to_d2d());
                    rt.DrawLine(
                        D2D_POINT_2F {
                            x: theme.padding_x,
                            y: layout.divider_y,
                        },
                        D2D_POINT_2F {
                            x: layout.width - theme.padding_x,
                            y: layout.divider_y,
                        },
                        &brush,
                        1.0,
                        None,
                    );
                }

                // Candidate rows #1..#8
                for row in &layout.candidates {
                    let row_left = theme.padding_x - 4.0;
                    let row_right = layout.width - theme.padding_x + 4.0;
                    let row_rect = D2D_RECT_F {
                        left: row_left,
                        top: row.y_top,
                        right: row_right,
                        bottom: row.y_top + row.height,
                    };

                    if row.is_selected {
                        let pill = D2D1_ROUNDED_RECT {
                            rect: row_rect,
                            radiusX: 5.0,
                            radiusY: 5.0,
                        };
                        brush.SetColor(&theme.highlight_bg.to_d2d());
                        rt.FillRoundedRectangle(&pill, &brush);
                        brush.SetColor(&theme.highlight_border.to_d2d());
                        rt.DrawRoundedRectangle(&pill, &brush, 1.0, None);
                    }

                    // Candidate index (`1.`..`8.`)
                    let idx_color = if row.is_selected {
                        theme.highlight_index_color
                    } else {
                        theme.index_color
                    };
                    brush.SetColor(&idx_color.to_d2d());
                    let idx_str = format!("{}.", row.index);
                    let idx_u16: Vec<u16> = idx_str.encode_utf16().collect();
                    let idx_rect = D2D_RECT_F {
                        left: theme.padding_x + 2.0,
                        top: row.y_top,
                        right: theme.padding_x + 24.0,
                        bottom: row.y_top + row.height,
                    };
                    rt.DrawText(
                        &idx_u16,
                        &self.d2d.fmt_candidate_bold,
                        &idx_rect,
                        &brush,
                        D2D1_DRAW_TEXT_OPTIONS_NONE,
                        Default::default(),
                    );

                    // Candidate text
                    let text_color = if row.is_selected {
                        theme.text_primary
                    } else {
                        theme.text_secondary
                    };
                    let text_left = theme.padding_x + 26.0;
                    let text_fmt = if row.is_selected {
                        &self.d2d.fmt_candidate_bold
                    } else {
                        &self.d2d.fmt_candidate
                    };
                    brush.SetColor(&text_color.to_d2d());
                    let text_u16: Vec<u16> = row.text.encode_utf16().collect();
                    let text_rect = D2D_RECT_F {
                        left: text_left,
                        top: row.y_top,
                        right: layout.width - theme.padding_x - 4.0,
                        bottom: row.y_top + row.height,
                    };
                    rt.DrawText(
                        &text_u16,
                        text_fmt,
                        &text_rect,
                        &brush,
                        D2D1_DRAW_TEXT_OPTIONS_NONE,
                        Default::default(),
                    );

                    // Optional right-aligned comment/annotation
                    if let Some(comment) = &row.comment {
                        brush.SetColor(&theme.text_muted.to_d2d());
                        let _ = self
                            .d2d
                            .fmt_comment
                            .SetTextAlignment(DWRITE_TEXT_ALIGNMENT_TRAILING);
                        let comment_u16: Vec<u16> = comment.encode_utf16().collect();
                        let comment_rect = D2D_RECT_F {
                            left: text_left + 40.0,
                            top: row.y_top,
                            right: layout.width - theme.padding_x - 4.0,
                            bottom: row.y_top + row.height,
                        };
                        rt.DrawText(
                            &comment_u16,
                            &self.d2d.fmt_comment,
                            &comment_rect,
                            &brush,
                            D2D1_DRAW_TEXT_OPTIONS_NONE,
                            Default::default(),
                        );
                        let _ = self
                            .d2d
                            .fmt_comment
                            .SetTextAlignment(DWRITE_TEXT_ALIGNMENT_LEADING);
                    }
                }

                if rt.EndDraw(None, None).is_err() {
                    // Discard device-dependent resources on D2DERR_RECREATE_TARGET
                    self.d2d.render_target = None;
                    self.d2d.brush = None;
                    self.d2d.target_size = (0, 0);
                }
            }
        }
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE),
            WM_ERASEBKGND => LRESULT(1),
            WM_PAINT => {
                let mut ps = PAINTSTRUCT::default();
                let _ = BeginPaint(hwnd, &mut ps);
                let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const WindowContext;
                if !ptr.is_null() {
                    if let Ok(mut state) = (*ptr).state.try_borrow_mut() {
                        state.paint(hwnd);
                    }
                }
                let _ = EndPaint(hwnd, &ps);
                LRESULT(0)
            }
            WM_TIMER if wparam.0 == POLL_TIMER_ID => {
                let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const WindowContext;
                if !ptr.is_null() {
                    if let Ok(mut cb_opt) = (*ptr).on_timer.try_borrow_mut() {
                        if let Some(cb) = cb_opt.as_mut() {
                            cb();
                        }
                    }
                }
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    fn ensure_window_class() {
        REGISTER_CLASS.call_once(|| unsafe {
            let hinstance = GetModuleHandleW(None).unwrap_or_default();
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(wnd_proc),
                hInstance: hinstance.into(),
                hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
                lpszClassName: CLASS_NAME,
                ..Default::default()
            };
            let _ = RegisterClassExW(&wc);
        });
    }

    /// Win32 non-activating Direct2D candidate popup handle.
    pub struct CandidatePopup {
        hwnd: HWND,
        ctx: Box<WindowContext>,
        visible: bool,
        last_rect: (i32, i32, i32, i32),
        timer_active: bool,
    }

    impl CandidatePopup {
        /// Create a hidden, non-activating, topmost Direct2D candidate popup window.
        pub fn new(theme: CandWinTheme) -> Result<Self, String> {
            ensure_window_class();
            let d2d = D2DResources::new(&theme)?;
            let ctx = Box::new(WindowContext {
                state: RefCell::new(PopupState {
                    theme,
                    layout: None,
                    d2d,
                }),
                on_timer: RefCell::new(None),
            });

            let hinstance = unsafe { GetModuleHandleW(None).unwrap_or_default() };
            let hwnd = unsafe {
                CreateWindowExW(
                    WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST,
                    CLASS_NAME,
                    w!("tiger-mixed-ime"),
                    WS_POPUP,
                    0,
                    0,
                    320,
                    200,
                    None,
                    None,
                    hinstance,
                    None,
                )
                .map_err(|e| format!("CreateWindowExW failed: {e}"))?
            };

            let raw_ptr = &*ctx as *const WindowContext as isize;
            unsafe {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, raw_ptr);
            }

            Ok(Self {
                hwnd,
                ctx,
                visible: false,
                last_rect: (0, 0, 320, 200),
                timer_active: false,
            })
        }

        /// Update contents from `snapshot` and position the popup near screen coordinates `(x, y)`.
        pub fn update_and_show(&mut self, x: i32, y: i32, snapshot: &SessionSnapshot) {
            if !CandWinLayout::should_show(snapshot) {
                self.hide();
                return;
            }
            let (w, h) = {
                let mut st = self.ctx.state.borrow_mut();
                let layout = CandWinLayout::from_snapshot(snapshot, &st.theme);
                let dims = (layout.width.ceil() as i32, layout.height.ceil() as i32);
                st.layout = Some(layout);
                dims
            };

            let next_rect = (x, y, w, h);
            unsafe {
                if !self.visible {
                    let _ = SetWindowPos(
                        self.hwnd,
                        HWND_TOPMOST,
                        x,
                        y,
                        w,
                        h,
                        SWP_NOACTIVATE | SWP_SHOWWINDOW,
                    );
                    self.visible = true;
                    self.last_rect = next_rect;
                } else if self.last_rect != next_rect {
                    let mut flags = SWP_NOACTIVATE | SWP_NOZORDER;
                    if self.last_rect.0 == x && self.last_rect.1 == y {
                        flags |= SWP_NOMOVE;
                    }
                    if self.last_rect.2 == w && self.last_rect.3 == h {
                        flags |= SWP_NOSIZE;
                    }
                    let _ = SetWindowPos(self.hwnd, HWND_TOPMOST, x, y, w, h, flags);
                    self.last_rect = next_rect;
                }
                let _ = InvalidateRect(self.hwnd, None::<*const RECT>, false);
                // Present immediately on the current turn (D2D1_PRESENT_OPTIONS_IMMEDIATELY makes
                // paint sub-millisecond) so heavy host apps do not delay candidate redraws.
                let _ = UpdateWindow(self.hwnd);
            }
        }

        /// Hide the candidate popup without disturbing host application focus.
        pub fn hide(&mut self) {
            self.stop_poll_timer();
            if self.visible {
                unsafe {
                    let _ = ShowWindow(self.hwnd, SW_HIDE);
                }
                self.visible = false;
            }
        }

        /// Register an STA-thread callback invoked when the Win32 refinement poll timer fires.
        pub fn set_poll_timer_callback<F>(&mut self, cb: F)
        where
            F: FnMut() + 'static,
        {
            *self.ctx.on_timer.borrow_mut() = Some(Box::new(cb));
        }

        /// Start (or keep running) the lightweight Win32 poll timer on this popup's `HWND`.
        pub fn start_poll_timer(&mut self, interval_ms: u32) {
            if !self.timer_active {
                unsafe {
                    if SetTimer(self.hwnd, POLL_TIMER_ID, interval_ms.max(1), None) != 0 {
                        self.timer_active = true;
                    }
                }
            }
        }

        /// Stop the refinement poll timer if running.
        pub fn stop_poll_timer(&mut self) {
            if self.timer_active {
                unsafe {
                    let _ = KillTimer(self.hwnd, POLL_TIMER_ID);
                }
                self.timer_active = false;
            }
        }

        /// Replace the active visual theme and trigger a repaint on next update.
        pub fn set_theme(&mut self, theme: CandWinTheme) {
            let mut st = self.ctx.state.borrow_mut();
            st.d2d.rebuild_formats(&theme);
            st.theme = theme;
        }

        /// Access the underlying Win32 `HWND`.
        pub fn hwnd(&self) -> HWND {
            self.hwnd
        }
    }

    impl Drop for CandidatePopup {
        fn drop(&mut self) {
            self.stop_poll_timer();
            unsafe {
                SetWindowLongPtrW(self.hwnd, GWLP_USERDATA, 0);
                let _ = DestroyWindow(self.hwnd);
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use tiger_types::SessionSnapshot;

    use crate::layout::CandWinLayout;
    use crate::theme::CandWinTheme;

    /// Non-Windows stub so `tiger-candwin` compiles and passes unit tests on macOS/Linux.
    pub struct CandidatePopup {
        theme: CandWinTheme,
        last_layout: Option<CandWinLayout>,
        visible: bool,
    }

    impl CandidatePopup {
        pub fn new(theme: CandWinTheme) -> Result<Self, String> {
            Ok(Self {
                theme,
                last_layout: None,
                visible: false,
            })
        }

        pub fn update_and_show(&mut self, _x: i32, _y: i32, snapshot: &SessionSnapshot) {
            if !CandWinLayout::should_show(snapshot) {
                self.hide();
                return;
            }
            self.last_layout = Some(CandWinLayout::from_snapshot(snapshot, &self.theme));
            self.visible = true;
        }

        pub fn hide(&mut self) {
            self.visible = false;
        }

        pub fn set_theme(&mut self, theme: CandWinTheme) {
            self.theme = theme;
        }

        pub fn set_poll_timer_callback<F>(&mut self, _cb: F)
        where
            F: FnMut() + 'static,
        {
        }

        pub fn start_poll_timer(&mut self, _interval_ms: u32) {}

        pub fn stop_poll_timer(&mut self) {}
    }
}

pub use imp::CandidatePopup;
