//! 平台基础类型/常量/光标与显示器查询的统一入口（跨平台 shim）。

#[cfg(windows)]
mod imp {
    pub use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
    pub use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, ReleaseCapture, SetCapture, VK_CONTROL, VK_LBUTTON, VK_MBUTTON,
        VK_RBUTTON,
    };
    pub use windows::Win32::UI::WindowsAndMessaging::{
        GetCursorPos, GetWindowRect, HWND_TOPMOST, IDC_ARROW, IDC_SIZEALL, LoadCursorW, SW_HIDE,
        SWP_NOACTIVATE, SWP_NOSIZE, SWP_NOZORDER, SetCursor, SetCursorPos, SetWindowPos,
        ShowWindow, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MBUTTONUP, WM_MOUSEMOVE, WM_MOUSEWHEEL,
        WM_RBUTTONDOWN, WM_SETCURSOR, WM_TIMER,
    };
    pub const WM_MOUSELEAVE: u32 = 0x02A3;
    pub const WM_CLOSE: u32 = 0x0010;
    pub const WM_QUERYENDSESSION: u32 = 0x0011;
    pub const WM_ENDSESSION: u32 = 0x0016;
}

#[cfg(not(windows))]
#[allow(non_snake_case, non_camel_case_types, clippy::missing_safety_doc, clippy::result_unit_err)]
mod imp {
    #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
    pub struct HWND(pub isize);
    #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
    pub struct WPARAM(pub usize);
    #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
    pub struct LPARAM(pub isize);
    #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
    pub struct LRESULT(pub isize);
    #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
    pub struct HCURSOR(pub isize);
    #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
    pub struct HINSTANCE(pub isize);
    #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
    pub struct POINT { pub x: i32, pub y: i32 }
    #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
    pub struct RECT { pub left: i32, pub top: i32, pub right: i32, pub bottom: i32 }
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct CursorName(pub usize);
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct VIRTUAL_KEY(pub u16);

    pub const VK_LBUTTON: VIRTUAL_KEY = VIRTUAL_KEY(0x01);
    pub const VK_RBUTTON: VIRTUAL_KEY = VIRTUAL_KEY(0x02);
    pub const VK_MBUTTON: VIRTUAL_KEY = VIRTUAL_KEY(0x04);
    pub const VK_CONTROL: VIRTUAL_KEY = VIRTUAL_KEY(0x11);
    pub const IDC_ARROW: CursorName = CursorName(32512);
    pub const IDC_SIZEALL: CursorName = CursorName(32646);
    pub const SW_HIDE: i32 = 0;
    pub const HWND_TOPMOST: HWND = HWND(-1);
    pub const SWP_NOSIZE: u32 = 0x0001;
    pub const SWP_NOZORDER: u32 = 0x0004;
    pub const SWP_NOACTIVATE: u32 = 0x0010;
    pub const WM_LBUTTONDOWN: u32 = 0x0201;
    pub const WM_LBUTTONUP: u32 = 0x0202;
    pub const WM_RBUTTONDOWN: u32 = 0x0204;
    pub const WM_MBUTTONUP: u32 = 0x0208;
    pub const WM_MOUSEMOVE: u32 = 0x0200;
    pub const WM_MOUSEWHEEL: u32 = 0x020A;
    pub const WM_SETCURSOR: u32 = 0x0020;
    pub const WM_MOUSELEAVE: u32 = 0x02A3;
    pub const WM_TIMER: u32 = 0x0113;
    pub const WM_CLOSE: u32 = 0x0010;
    pub const WM_QUERYENDSESSION: u32 = 0x0011;
    pub const WM_ENDSESSION: u32 = 0x0016;

    pub unsafe fn GetCursorPos(_: *mut POINT) -> Result<(), ()> { Ok(()) }
    pub unsafe fn LoadCursorW(_: Option<HINSTANCE>, _: CursorName) -> Result<HCURSOR, ()> { Ok(HCURSOR(0)) }
    pub unsafe fn SetCursor(_: HCURSOR) -> HCURSOR { HCURSOR(0) }
    pub unsafe fn SetCapture(_: HWND) -> HWND { HWND(0) }
    pub unsafe fn ReleaseCapture() -> Result<(), ()> { Ok(()) }
    pub unsafe fn GetAsyncKeyState(_: i32) -> i16 { 0 }
    pub unsafe fn GetWindowRect(_: HWND, _: *mut RECT) -> Result<(), ()> { Ok(()) }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn SetWindowPos(_: HWND, _: HWND, _: i32, _: i32, _: i32, _: i32, _: u32) -> Result<(), ()> { Ok(()) }
    pub unsafe fn ShowWindow(_: HWND, _: i32) -> bool { true }
}

pub use imp::*;

#[cfg(windows)]
pub(crate) fn monitor_info_at(x: i32, y: i32) -> Option<windows::Win32::Graphics::Gdi::MONITORINFO> {
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromPoint,
    };
    unsafe {
        let mon = MonitorFromPoint(POINT { x, y }, MONITOR_DEFAULTTONEAREST);
        let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
        GetMonitorInfoW(mon, &mut mi).as_bool().then_some(mi)
    }
}

#[cfg_attr(not(windows), allow(unused_variables))]
pub fn clamp_content_to_monitor(x: i32, y: i32, w: u32, h: u32, margin: (i32, i32, i32, i32)) -> (i32, i32) {
    #[cfg(windows)]
    {
        let (ml, mt, mr, mb) = margin;
        let (cw, ch) = (w as i32 - ml - mr, h as i32 - mt - mb);
        if cw <= 0 || ch <= 0 {
            return clamp_to_work_area(x, y, w, h);
        }
        if let Some(mi) = monitor_info_at(x + ml + cw / 2, y + mt + ch / 2) {
            let m = mi.rcMonitor;
            return clamp_content_in_bounds(x, y, margin, (cw, ch), (m.left, m.top, m.right, m.bottom));
        }
    }
    (x, y)
}

#[cfg_attr(not(windows), allow(dead_code))]
fn clamp_content_in_bounds(x: i32, y: i32, margin: (i32, i32, i32, i32), content: (i32, i32), bounds: (i32, i32, i32, i32)) -> (i32, i32) {
    let ((ml, mt, _, _), (cw, ch), (bl, bt, br, bb)) = (margin, content, bounds);
    let nx = (x + ml).min(br - cw).max(bl);
    let ny = (y + mt).min(bb - ch).max(bt);
    (nx - ml, ny - mt)
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn clamp_rect_in_bounds(x: i32, y: i32, w: u32, h: u32, bounds: (i32, i32, i32, i32)) -> (i32, i32) {
    let (bl, bt, br, bb) = bounds;
    let nx = x.min(br - w as i32).max(bl);
    let ny = y.min(bb - h as i32).max(bt);
    (nx, ny)
}

#[cfg_attr(not(windows), allow(unused_variables))]
pub fn clamp_to_work_area(x: i32, y: i32, w: u32, h: u32) -> (i32, i32) {
    #[cfg(windows)]
    if let Some(wa) = work_area_at(x, y) {
        return clamp_rect_in_bounds(x, y, w, h, wa);
    }
    (x, y)
}

#[cfg_attr(not(windows), allow(unused_variables))]
pub fn work_area_at(x: i32, y: i32) -> Option<(i32, i32, i32, i32)> {
    #[cfg(windows)]
    {
        let wa = monitor_info_at(x, y)?.rcWork;
        return Some((wa.left, wa.top, wa.right, wa.bottom));
    }
    #[cfg(not(windows))]
    None
}

pub fn monitor_work_area_width_at(x: i32, y: i32) -> Option<u32> {
    work_area_at(x, y).map(|(l, _, r, _)| (r - l).max(0) as u32)
}

pub fn monitor_work_area_height_at(x: i32, y: i32) -> Option<u32> {
    work_area_at(x, y).map(|(_, t, _, b)| (b - t).max(0) as u32)
}

#[cfg(test)]
mod tests {
    use super::{clamp_content_in_bounds, clamp_rect_in_bounds};

    #[test]
    fn clamp_content_and_rect_edges_and_negative_monitors() {
        const M: (i32, i32, i32, i32) = (29, 29, 29, 33);
        const C: (i32, i32) = (420, 44);
        const S: (i32, i32, i32, i32) = (0, 0, 1920, 1080);
        assert_eq!(clamp_content_in_bounds(-200, -200, M, C, S), (-29, -29));
        let (wx, wy) = clamp_content_in_bounds(9999, 9999, M, C, S);
        assert_eq!((wx + M.0 + C.0, wy + M.1 + C.1), (1920, 1080));
        assert_eq!(clamp_content_in_bounds(500, 400, M, C, S), (500, 400));
        let (lx, ly) = clamp_content_in_bounds(-9999, 500, M, C, (-1920, 0, 0, 1080));
        assert_eq!((lx + M.0, ly), (-1920, 500));
        assert_eq!(clamp_content_in_bounds(100, 100, M, C, (0, 0, 300, 30)), (-29, -29));
        let (nx, ny) = clamp_content_in_bounds(100, 400, M, C, (0, 0, 300, 1080));
        assert_eq!((nx + M.0, ny), (0, 400));

        assert_eq!(clamp_rect_in_bounds(2512, 1156, 48, 212, (0, 0, 2560, 1368)), (2512, 1156));
        let damaged = clamp_rect_in_bounds(2512, 1156, 64, 282, (0, 0, 2560, 1368));
        assert_eq!(damaged, (2496, 1086));
        assert_eq!(clamp_rect_in_bounds(damaged.0, damaged.1, 48, 212, (0, 0, 2560, 1368)), damaged);
        assert_eq!(clamp_rect_in_bounds(-64, 1422, 64, 282, (-2048, 0, 0, 1704)), (-64, 1422));
    }
}
