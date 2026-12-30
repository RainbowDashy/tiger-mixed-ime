//! Win32 Layered Window 封装（跨平台；非 Windows 为持 BGRA 缓冲的 mock）。

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::sys::{HWND, LPARAM, LRESULT, WPARAM};

static SYSTEM_COLOR_CHANGED: AtomicBool = AtomicBool::new(false);

pub fn take_system_color_changed() -> bool {
    SYSTEM_COLOR_CHANGED.swap(false, Ordering::Relaxed)
}

type SessionEndHook = Box<dyn Fn() + Send + Sync>;
static SESSION_END_HOOK: std::sync::OnceLock<SessionEndHook> = std::sync::OnceLock::new();
static SESSION_END_RAN: AtomicBool = AtomicBool::new(false);

pub fn set_session_end_hook(h: SessionEndHook) {
    let _ = SESSION_END_HOOK.set(h);
}

pub fn run_session_end_hook() {
    if !SESSION_END_RAN.swap(true, Ordering::SeqCst)
        && let Some(h) = SESSION_END_HOOK.get()
    {
        h();
    }
}

#[cfg(windows)]
pub(crate) fn window_at(hwnd: HWND, x: i32, y: i32) -> bool {
    use windows::Win32::Foundation::POINT;
    use windows::Win32::UI::WindowsAndMessaging::WindowFromPoint;
    unsafe { WindowFromPoint(POINT { x, y }) == hwnd }
}

#[cfg(not(windows))]
pub(crate) fn window_at(_hwnd: HWND, _x: i32, _y: i32) -> bool {
    false
}

pub trait WindowMouse {
    fn on_message(&mut self, hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> Option<LRESULT>;
}

#[cfg(windows)]
mod platform {
    use super::{Rc, RefCell, WindowMouse};
    use std::collections::HashMap;
    use windows::Win32::Foundation::*;
    use windows::Win32::Graphics::Gdi::*;
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::WindowsAndMessaging::*;

    thread_local! {
        static MOUSE_HANDLERS: RefCell<HashMap<isize, Rc<RefCell<dyn WindowMouse>>>> = RefCell::new(HashMap::new());
    }

    fn is_immersive_color_set(lparam: LPARAM) -> bool {
        if lparam.0 == 0 {
            return false;
        }
        let p = lparam.0 as *const u16;
        "ImmersiveColorSet".encode_utf16().chain(std::iter::once(0))
            .enumerate()
            .all(|(i, c)| unsafe { *p.add(i) == c })
    }

    pub struct LayeredWindow {
        hwnd: HWND,
        width: u32,
        height: u32,
        buffer: Vec<u8>,
        class_name: String,
        geometry_logged: std::cell::Cell<bool>,
        headless: bool,
    }

    impl LayeredWindow {
        pub fn create(parent: Option<HWND>, width: u32, height: u32, class_name: &str) -> Result<Self, String> {
            unsafe {
                let instance = GetModuleHandleW(None).map_err(|e| format!("GetModuleHandleW: {e}"))?;
                let class_wide: Vec<u16> = class_name.encode_utf16().chain(std::iter::once(0)).collect();
                let wc = WNDCLASSEXW {
                    cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                    style: CS_HREDRAW | CS_VREDRAW,
                    lpfnWndProc: Some(Self::wnd_proc),
                    hInstance: instance.into(),
                    lpszClassName: windows::core::PCWSTR(class_wide.as_ptr()),
                    hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
                    ..Default::default()
                };
                RegisterClassExW(&wc);
                let hwnd = CreateWindowExW(
                    WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                    windows::core::PCWSTR(class_wide.as_ptr()),
                    windows::core::PCWSTR(class_wide.as_ptr()),
                    WS_POPUP,
                    0, 0, width as i32, height as i32,
                    parent.unwrap_or_default(), HMENU::default(), instance, None,
                )
                .map_err(|e| format!("CreateWindowExW: {e}"))?;
                Ok(Self {
                    hwnd, width, height,
                    buffer: vec![0u8; (width * height * 4) as usize],
                    class_name: class_name.to_string(),
                    geometry_logged: std::cell::Cell::new(false),
                    headless: false,
                })
            }
        }

        pub fn create_headless(width: u32, height: u32) -> Self {
            Self {
                hwnd: HWND::default(), width, height,
                buffer: vec![0u8; (width * height * 4) as usize],
                class_name: String::new(),
                geometry_logged: std::cell::Cell::new(true),
                headless: true,
            }
        }

        pub fn hwnd(&self) -> HWND { self.hwnd }
        pub fn buffer(&self) -> &[u8] { &self.buffer }
        pub fn buffer_mut(&mut self) -> &mut [u8] { &mut self.buffer }
        pub fn size(&self) -> (u32, u32) { (self.width, self.height) }
        pub fn clear(&mut self) { self.buffer.fill(0); }

        pub fn register_mouse(&self, handler: Rc<RefCell<dyn WindowMouse>>) {
            if !self.headless {
                MOUSE_HANDLERS.with(|m| { m.borrow_mut().insert(self.hwnd.0 as isize, handler); });
            }
        }

        pub fn resize(&mut self, width: u32, height: u32) {
            self.width = width;
            self.height = height;
            self.buffer.resize((width * height * 4) as usize, 0);
        }

        pub fn release_buffer(&mut self) {
            self.buffer = Vec::new();
            self.width = 0;
            self.height = 0;
        }

        pub fn update(&self) -> Result<(), String> {
            if self.headless { return Ok(()); }
            unsafe {
                let hdc_screen = GetDC(HWND::default());
                if hdc_screen.is_invalid() { return Err("GetDC(screen) returned null".into()); }
                let hdc_mem = CreateCompatibleDC(hdc_screen);
                if hdc_mem.is_invalid() {
                    ReleaseDC(HWND::default(), hdc_screen);
                    return Err("CreateCompatibleDC returned null".into());
                }
                let bmi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: self.width as i32,
                        biHeight: -(self.height as i32),
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB.0,
                        ..Default::default()
                    },
                    ..std::mem::zeroed()
                };
                let mut bits_ptr = std::ptr::null_mut();
                let hbitmap = match CreateDIBSection(hdc_mem, &bmi, DIB_RGB_COLORS, &mut bits_ptr, None, 0) {
                    Ok(h) => h,
                    Err(e) => {
                        let _ = DeleteDC(hdc_mem);
                        ReleaseDC(HWND::default(), hdc_screen);
                        return Err(format!("CreateDIBSection: {e}"));
                    }
                };
                std::ptr::copy_nonoverlapping(self.buffer.as_ptr(), bits_ptr as *mut u8, self.buffer.len());
                let old_bmp = SelectObject(hdc_mem, hbitmap);
                let size = SIZE { cx: self.width as i32, cy: self.height as i32 };
                let source = POINT { x: 0, y: 0 };
                let blend = BLENDFUNCTION {
                    BlendOp: AC_SRC_OVER as u8,
                    BlendFlags: 0,
                    SourceConstantAlpha: 255,
                    AlphaFormat: AC_SRC_ALPHA as u8,
                };
                let result = UpdateLayeredWindow(
                    self.hwnd, hdc_screen, None, Some(&size), hdc_mem, Some(&source),
                    COLORREF(0), Some(&blend), ULW_ALPHA,
                );
                SelectObject(hdc_mem, old_bmp);
                let _ = DeleteObject(hbitmap);
                let _ = DeleteDC(hdc_mem);
                ReleaseDC(HWND::default(), hdc_screen);
                result.map_err(|e| format!("UpdateLayeredWindow: {e:?}"))
            }
        }

        pub fn show(&self, x: i32, y: i32) {
            if self.headless { return; }
            unsafe {
                if let Err(e) = SetWindowPos(self.hwnd, HWND_TOPMOST, x, y, self.width as i32, self.height as i32, SWP_NOACTIVATE | SWP_SHOWWINDOW) {
                    tracing::warn!("{}: SetWindowPos failed: {e}", self.class_name);
                }
                if !self.geometry_logged.replace(true) {
                    let mut rect = RECT::default();
                    let ok = GetWindowRect(self.hwnd, &mut rect).is_ok();
                    tracing::debug!(
                        "win-show {} req=({x},{y}) {}x{} ok={ok} visible={}",
                        self.class_name, self.width, self.height, IsWindowVisible(self.hwnd).as_bool(),
                    );
                }
            }
        }

        pub fn hide(&self) {
            if !self.headless {
                unsafe { let _ = ShowWindow(self.hwnd, SW_HIDE); }
            }
        }

        unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
            if msg == WM_SETTINGCHANGE && is_immersive_color_set(lparam) {
                super::SYSTEM_COLOR_CHANGED.store(true, super::Ordering::Relaxed);
            }
            if msg == crate::sys::WM_ENDSESSION && wparam.0 != 0 {
                super::run_session_end_hook();
            }
            if msg == crate::sys::WM_CLOSE {
                super::run_session_end_hook();
                return LRESULT(0);
            }
            if msg == WM_MOUSEACTIVATE {
                return LRESULT(MA_NOACTIVATE as isize);
            }
            if msg == WM_NCHITTEST {
                return LRESULT(HTCLIENT as isize);
            }
            if matches!(
                msg,
                WM_LBUTTONDOWN | WM_LBUTTONUP | WM_RBUTTONDOWN | crate::sys::WM_MBUTTONUP
                    | WM_MOUSEMOVE | crate::sys::WM_MOUSELEAVE | WM_MOUSEWHEEL | WM_SETCURSOR | crate::sys::WM_TIMER
            ) {
                let handler = MOUSE_HANDLERS.with(|m| m.borrow().get(&(hwnd.0 as isize)).cloned());
                if let Some(h) = handler && let Some(lr) = h.borrow_mut().on_message(hwnd, msg, wparam, lparam) {
                    return lr;
                }
            }
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
    }

    impl Drop for LayeredWindow {
        fn drop(&mut self) {
            if !self.headless {
                MOUSE_HANDLERS.with(|m| { m.borrow_mut().remove(&(self.hwnd.0 as isize)); });
                unsafe { let _ = DestroyWindow(self.hwnd); }
            }
        }
    }
}

#[cfg(not(windows))]
mod platform {
    use super::{HWND, Rc, RefCell, WindowMouse};

    pub struct LayeredWindow {
        width: u32,
        height: u32,
        buffer: Vec<u8>,
        _mouse: RefCell<Option<Rc<RefCell<dyn WindowMouse>>>>,
    }

    impl LayeredWindow {
        pub fn create(_parent: Option<HWND>, width: u32, height: u32, _class_name: &str) -> Result<Self, String> {
            Ok(Self::create_headless(width, height))
        }
        pub fn create_headless(width: u32, height: u32) -> Self {
            Self { width, height, buffer: vec![0u8; (width * height * 4) as usize], _mouse: RefCell::new(None) }
        }
        pub fn hwnd(&self) -> HWND { HWND::default() }
        pub fn register_mouse(&self, handler: Rc<RefCell<dyn WindowMouse>>) { *self._mouse.borrow_mut() = Some(handler); }
        pub fn buffer(&self) -> &[u8] { &self.buffer }
        pub fn buffer_mut(&mut self) -> &mut [u8] { &mut self.buffer }
        pub fn resize(&mut self, width: u32, height: u32) {
            self.width = width;
            self.height = height;
            self.buffer.resize((width * height * 4) as usize, 0);
        }
        pub fn update(&self) -> Result<(), String> { Ok(()) }
        pub fn show(&self, _x: i32, _y: i32) {}
        pub fn hide(&self) {}
        pub fn clear(&mut self) { self.buffer.fill(0); }
        pub fn release_buffer(&mut self) { self.buffer = Vec::new(); self.width = 0; self.height = 0; }
        pub fn size(&self) -> (u32, u32) { (self.width, self.height) }
    }
}

pub use platform::LayeredWindow;

pub(crate) const HIDDEN_RELEASE_AFTER: std::time::Duration = std::time::Duration::from_secs(30);

#[derive(Debug, Default)]
pub(crate) struct HiddenRelease {
    since: Option<std::time::Instant>,
}

impl HiddenRelease {
    pub(crate) fn shown(&mut self) { self.since = None; }
    pub(crate) fn hidden(&mut self, now: std::time::Instant) { self.since.get_or_insert(now); }
    pub(crate) fn deadline(&self) -> Option<std::time::Instant> { self.since.map(|t| t + HIDDEN_RELEASE_AFTER) }
    pub(crate) fn take_due(&mut self, now: std::time::Instant) -> bool {
        if self.deadline().is_some_and(|d| now >= d) {
            self.since = None;
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};

    #[test]
    fn session_end_hook_and_hidden_release() {
        static N: AtomicUsize = AtomicUsize::new(0);
        set_session_end_hook(Box::new(|| { N.fetch_add(1, Ordering::SeqCst); }));
        run_session_end_hook();
        run_session_end_hook();
        assert_eq!(N.load(Ordering::SeqCst), 1);

        let t0 = Instant::now();
        let mut r = HiddenRelease::default();
        assert_eq!(r.deadline(), None);
        r.hidden(t0);
        r.hidden(t0 + Duration::from_secs(20));
        assert_eq!(r.deadline(), Some(t0 + HIDDEN_RELEASE_AFTER));
        assert!(!r.take_due(t0 + HIDDEN_RELEASE_AFTER - Duration::from_millis(1)));
        assert!(r.take_due(t0 + HIDDEN_RELEASE_AFTER));
        assert!(!r.take_due(t0 + HIDDEN_RELEASE_AFTER * 3));
        r.hidden(t0);
        r.shown();
        assert!(!r.take_due(t0 + HIDDEN_RELEASE_AFTER * 2));
    }

    #[cfg(not(windows))]
    #[test]
    fn mock_window_buffer_contract() {
        let mut w = LayeredWindow::create(None, 10, 4, "test").unwrap();
        assert_eq!((w.size(), w.buffer().len()), ((10, 4), 160));
        w.resize(20, 5);
        assert_eq!((w.size(), w.buffer().len()), ((20, 5), 400));
        w.buffer_mut()[0] = 0xAB;
        w.clear();
        assert!(w.buffer().iter().all(|&b| b == 0) && w.update().is_ok());
        w.show(1, 1);
        w.hide();
    }
}
