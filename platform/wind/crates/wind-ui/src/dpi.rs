//! DPI 缩放：按目标显示器实时计算。

#[cfg(windows)]
pub fn scale_for_point(x: i32, y: i32) -> f32 {
    use windows::Win32::Foundation::POINT;
    use windows::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONEAREST, MonitorFromPoint};
    use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};
    unsafe {
        let mon = MonitorFromPoint(POINT { x, y }, MONITOR_DEFAULTTONEAREST);
        let (mut dx, mut dy) = (0u32, 0u32);
        if GetDpiForMonitor(mon, MDT_EFFECTIVE_DPI, &mut dx, &mut dy).is_ok() && dy > 0 {
            return dy as f32 / 96.0;
        }
    }
    1.0
}

#[cfg(target_os = "macos")]
pub fn scale_for_point(x: i32, y: i32) -> f32 {
    use core_graphics::display::CGDisplay;
    use core_graphics::geometry::CGPoint;
    let display = CGDisplay::displays_with_point(CGPoint::new(x as f64, y as f64), 1)
        .ok()
        .and_then(|(ids, _)| ids.first().copied())
        .map(CGDisplay::new)
        .unwrap_or_else(CGDisplay::main);
    if let Some(mode) = display.display_mode() {
        let pt = mode.width() as f64;
        if pt > 0.0 {
            let s = (mode.pixel_width() as f64 / pt) as f32;
            if s >= 1.0 {
                return s;
            }
        }
    }
    1.0
}

#[cfg(all(not(windows), not(target_os = "macos")))]
mod host_scale {
    use std::sync::atomic::{AtomicU32, Ordering};
    static BITS: AtomicU32 = AtomicU32::new(0x3f80_0000);
    pub fn set(scale: f32) {
        if scale.is_finite() {
            BITS.store(scale.clamp(1.0, 4.0).to_bits(), Ordering::Relaxed);
        }
    }
    pub fn get() -> f32 { f32::from_bits(BITS.load(Ordering::Relaxed)) }
}

#[cfg(all(not(windows), not(target_os = "macos")))]
pub use host_scale::set as set_host_scale;

#[cfg(all(not(windows), not(target_os = "macos")))]
pub fn scale_for_point(_x: i32, _y: i32) -> f32 { host_scale::get() }

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(not(windows), not(target_os = "macos")))]
    #[test]
    fn host_scale_clamps_and_ignores_nan() {
        set_host_scale(1.5);
        assert_eq!(scale_for_point(0, 0), 1.5);
        set_host_scale(0.75);
        assert_eq!(scale_for_point(0, 0), 1.0);
        set_host_scale(99.0);
        assert_eq!(scale_for_point(0, 0), 4.0);
        set_host_scale(f32::NAN);
        assert_eq!(scale_for_point(0, 0), 4.0);
        set_host_scale(1.0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn scale_for_point_at_least_one() {
        assert!(scale_for_point(0, 0) >= 1.0);
    }
}
