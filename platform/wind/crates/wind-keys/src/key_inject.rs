//! 系统按键状态查询（Windows `GetKeyState`）。

/// 查询当前系统 CapsLock 开关状态（Windows 上读 `GetKeyState(VK_CAPITAL) & 1`）。
/// 非 Windows 平台返回 `None`，由按键事件里的 `TOGGLE_CAPSLOCK` 标志追踪。
pub fn query_caps_lock_state() -> Option<bool> {
    #[cfg(windows)]
    {
        use windows::Win32::UI::Input::KeyboardAndMouse::{GetKeyState, VK_CAPITAL};
        Some(unsafe { (GetKeyState(i32::from(VK_CAPITAL.0)) & 1) != 0 })
    }
    #[cfg(not(windows))]
    {
        None
    }
}
