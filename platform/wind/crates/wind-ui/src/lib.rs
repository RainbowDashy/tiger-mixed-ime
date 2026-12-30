//! wind-ui: 桌面 UI 渲染层（tiny-skia 渲染、Layered Window、宿主浮层与平台系统钩子）。

pub mod candidate_window;
pub mod dpi;
mod host_menu;
pub mod langbar_icon;
pub mod manager;
#[cfg(ext_presenter)]
pub mod manager_macos;
#[cfg(ext_presenter)]
mod menu_host;
#[cfg(ext_presenter)]
mod overlay_host;
pub mod popup_menu;
pub mod sys;
#[cfg(target_os = "macos")]
pub mod system_theme_macos;
#[cfg(test)]
pub(crate) mod test_fixtures;
pub mod text;
pub mod toast;
pub mod view;
pub mod wake;
pub mod window;

pub use manager::UiManager;

/// Install OS termination handler (`SIGTERM`/`SIGINT`/`SIGHUP` on Unix; `WM_ENDSESSION`, `WM_CLOSE`,
/// `SetConsoleCtrlHandler`, and hidden `TigerWindServiceCtrl[_dev]` control window on Windows).
pub fn install_shutdown_signal_handler_with_flush(
    shutdown_tx: std::sync::mpsc::Sender<()>,
    on_flush: Option<std::sync::Arc<dyn Fn() + Send + Sync>>,
    dev: bool,
) {
    #[cfg(unix)]
    {
        let _ = dev;
        use std::sync::Once;
        use std::sync::atomic::{AtomicI32, Ordering};
        static WRITE_FD: AtomicI32 = AtomicI32::new(-1);
        static ONCE: Once = Once::new();

        extern "C" fn on_sig(_sig: libc::c_int) {
            let fd = WRITE_FD.load(Ordering::Relaxed);
            if fd >= 0 {
                let byte = [1u8; 1];
                unsafe { let _ = libc::write(fd, byte.as_ptr().cast(), 1); }
            }
        }

        ONCE.call_once(move || unsafe {
            let mut fds = [-1i32; 2];
            if libc::pipe(fds.as_mut_ptr()) != 0 { return; }
            let (rfd, wfd) = (fds[0], fds[1]);
            let _ = libc::fcntl(rfd, libc::F_SETFD, libc::FD_CLOEXEC);
            let _ = libc::fcntl(wfd, libc::F_SETFD, libc::FD_CLOEXEC);
            let flags = libc::fcntl(wfd, libc::F_GETFL);
            if flags >= 0 { let _ = libc::fcntl(wfd, libc::F_SETFL, flags | libc::O_NONBLOCK); }
            WRITE_FD.store(wfd, Ordering::Release);

            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = on_sig as *const () as usize;
            libc::sigemptyset(&mut sa.sa_mask);
            sa.sa_flags = libc::SA_RESTART;
            for sig in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
                let _ = libc::sigaction(sig, &sa, std::ptr::null_mut());
            }

            let _ = std::thread::Builder::new().name("tiger-signal-waiter".into()).spawn(move || {
                let mut buf = [0u8; 1];
                loop {
                    let n = libc::read(rfd, buf.as_mut_ptr().cast(), 1);
                    if n > 0 {
                        if let Some(ref flush) = on_flush { flush(); }
                        let _ = shutdown_tx.send(());
                        break;
                    }
                    if n == 0 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                        break;
                    }
                }
            });
        });
    }
    #[cfg(windows)]
    {
        use std::sync::Once;
        use windows::Win32::Foundation::{BOOL, HWND, LPARAM, LRESULT, WPARAM};
        use windows::Win32::Graphics::Gdi::HBRUSH;
        use windows::Win32::System::Console::SetConsoleCtrlHandler;
        use windows::Win32::System::LibraryLoader::GetModuleHandleW;
        use windows::Win32::UI::WindowsAndMessaging::{
            CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetMessageW, HCURSOR,
            HICON, MSG, PostQuitMessage, RegisterClassExW, TranslateMessage, WNDCLASSEXW,
            WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_POPUP,
        };
        use windows::core::PCWSTR;
        static WIN_CTRL_ONCE: Once = Once::new();

        window::set_session_end_hook(Box::new(move || {
            if let Some(ref flush) = on_flush { flush(); }
            let _ = shutdown_tx.send(());
        }));
        unsafe extern "system" fn on_console_ctrl(_: u32) -> BOOL {
            window::run_session_end_hook();
            BOOL(1)
        }
        unsafe extern "system" fn ctrl_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
            if msg == crate::sys::WM_QUERYENDSESSION { return LRESULT(1); }
            if msg == crate::sys::WM_ENDSESSION && wparam.0 != 0 {
                window::run_session_end_hook();
                return LRESULT(0);
            }
            if msg == crate::sys::WM_CLOSE {
                window::run_session_end_hook();
                unsafe { let _ = DestroyWindow(hwnd); PostQuitMessage(0); }
                return LRESULT(0);
            }
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }

        WIN_CTRL_ONCE.call_once(move || {
            unsafe { let _ = SetConsoleCtrlHandler(Some(on_console_ctrl), true); }
            let class_name = if dev { "TigerWindServiceCtrl_dev" } else { "TigerWindServiceCtrl" };
            let _ = std::thread::Builder::new().name("tiger-ctrl-window".into()).spawn(move || unsafe {
                let Ok(instance) = GetModuleHandleW(None) else { return };
                let class_wide: Vec<u16> = class_name.encode_utf16().chain(std::iter::once(0)).collect();
                let wc = WNDCLASSEXW {
                    cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                    lpfnWndProc: Some(ctrl_wnd_proc),
                    hInstance: instance.into(),
                    hbrBackground: HBRUSH::default(),
                    lpszMenuName: PCWSTR::null(),
                    lpszClassName: PCWSTR(class_wide.as_ptr()),
                    hIcon: HICON::default(),
                    hIconSm: HICON::default(),
                    hCursor: HCURSOR::default(),
                    ..Default::default()
                };
                RegisterClassExW(&wc);
                if CreateWindowExW(
                    WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                    PCWSTR(class_wide.as_ptr()), PCWSTR(class_wide.as_ptr()),
                    WS_POPUP, 0, 0, 0, 0, None, None, instance, None,
                ).is_err() {
                    return;
                }
                let mut msg = MSG::default();
                while GetMessageW(&mut msg, HWND::default(), 0, 0).as_bool() {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            });
        });
    }
}

pub fn install_shutdown_signal_handler(shutdown_tx: std::sync::mpsc::Sender<()>) {
    install_shutdown_signal_handler_with_flush(shutdown_tx, None, false);
}

pub fn detect_windows_dark_mode() -> bool {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::ERROR_SUCCESS;
        use windows::Win32::System::Registry::{HKEY_CURRENT_USER, RRF_RT_REG_DWORD, RegGetValueW};
        use windows::core::PCWSTR;
        let subkey: Vec<u16> = "Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize\0".encode_utf16().collect();
        let val: Vec<u16> = "AppsUseLightTheme\0".encode_utf16().collect();
        let (mut value, mut size) = (1u32, std::mem::size_of::<u32>() as u32);
        let status = unsafe {
            RegGetValueW(
                HKEY_CURRENT_USER, PCWSTR(subkey.as_ptr()), PCWSTR(val.as_ptr()),
                RRF_RT_REG_DWORD, None, Some((&mut value as *mut u32).cast()), Some(&mut size),
            )
        };
        return status == ERROR_SUCCESS && value == 0;
    }
    #[cfg(not(windows))]
    false
}

pub fn read_windows_install_dir(dev: bool) -> Option<std::path::PathBuf> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::ERROR_SUCCESS;
        use windows::Win32::System::Registry::{
            HKEY, HKEY_LOCAL_MACHINE, KEY_READ, KEY_WOW64_64KEY, REG_EXPAND_SZ, REG_SZ,
            REG_VALUE_TYPE, RegCloseKey, RegOpenKeyExW, RegQueryValueExW,
        };
        use windows::core::PCWSTR;
        let subkey: Vec<u16> = (if dev { "Software\\TigerMixedIMEDev\0" } else { "Software\\TigerMixedIME\0" }).encode_utf16().collect();
        let val: Vec<u16> = "InstallDir\0".encode_utf16().collect();
        let mut hkey = HKEY::default();
        if unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, PCWSTR(subkey.as_ptr()), 0, KEY_READ | KEY_WOW64_64KEY, &mut hkey) } != ERROR_SUCCESS {
            return None;
        }
        let (mut vtype, mut blen) = (REG_VALUE_TYPE::default(), 0u32);
        let ok = unsafe { RegQueryValueExW(hkey, PCWSTR(val.as_ptr()), None, Some(&mut vtype), None, Some(&mut blen)) } == ERROR_SUCCESS
            && blen >= 2 && (vtype == REG_SZ || vtype == REG_EXPAND_SZ);
        if !ok {
            unsafe { let _ = RegCloseKey(hkey); }
            return None;
        }
        let mut buf = vec![0u16; (blen as usize).div_ceil(2)];
        let mut actual = (buf.len() * 2) as u32;
        let status = unsafe { RegQueryValueExW(hkey, PCWSTR(val.as_ptr()), None, Some(&mut vtype), Some(buf.as_mut_ptr().cast()), Some(&mut actual)) };
        unsafe { let _ = RegCloseKey(hkey); }
        if status != ERROR_SUCCESS || (vtype != REG_SZ && vtype != REG_EXPAND_SZ) {
            return None;
        }
        let used = (actual as usize / 2).min(buf.len());
        let nul = buf[..used].iter().position(|&c| c == 0).unwrap_or(used);
        let s = String::from_utf16_lossy(&buf[..nul]);
        let cleaned = s.trim_end_matches(['\\', '/']);
        (!cleaned.is_empty()).then(|| std::path::PathBuf::from(cleaned))
    }
    #[cfg(not(windows))]
    {
        let _ = dev;
        None
    }
}
