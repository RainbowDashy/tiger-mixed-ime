//! Native Win32 system tray icon for `tiger-mixed-ime-daemon`.

#![cfg(windows)]

use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::ptr;
use std::sync::{Arc, OnceLock};
use std::thread;

use tiger_core::AsyncEngineHost;
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Shell::{
    ShellExecuteW, Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NOTIFYICONDATAW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyMenu, DestroyWindow,
    DispatchMessageW, GetCursorPos, GetMessageW, LoadIconW, PostQuitMessage, RegisterClassW,
    SetForegroundWindow, TrackPopupMenu, TranslateMessage, IDI_APPLICATION, MF_SEPARATOR, MF_STRING,
    MSG, SW_SHOWNORMAL, TPM_BOTTOMALIGN, TPM_LEFTALIGN, TPM_RIGHTBUTTON, WM_APP, WM_COMMAND,
    WM_CONTEXTMENU, WM_DESTROY, WM_LBUTTONDBLCLK, WM_RBUTTONUP, WNDCLASSW,
};

const TRAY_ICON_ID: u32 = 1;
const WM_TRAY_CALLBACK: u32 = WM_APP + 1;
const IDM_OPEN_SETTINGS: usize = 1001;
const IDM_OPEN_FOLDER: usize = 1002;
const IDM_RELOAD_ENGINE: usize = 1003;
const IDM_EXIT: usize = 1004;

struct TrayContext {
    host: Arc<AsyncEngineHost>,
    settings_url: Option<String>,
    data_folder: PathBuf,
}

static TRAY_CTX: OnceLock<TrayContext> = OnceLock::new();

fn to_wide_null(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
}

fn open_shell_target(target: &str) {
    let (verb, target_w) = (to_wide_null("open"), to_wide_null(target));
    unsafe { ShellExecuteW(ptr::null_mut(), verb.as_ptr(), target_w.as_ptr(), ptr::null(), ptr::null(), SW_SHOWNORMAL) };
}

unsafe fn show_context_menu(hwnd: HWND) {
    let hmenu = CreatePopupMenu();
    if hmenu.is_null() { return; }
    if TRAY_CTX.get().is_some_and(|c| c.settings_url.is_some()) {
        AppendMenuW(hmenu, MF_STRING, IDM_OPEN_SETTINGS, to_wide_null("打开设置 (Settings)").as_ptr());
    }
    AppendMenuW(hmenu, MF_STRING, IDM_OPEN_FOLDER, to_wide_null("打开数据与模型目录 (Data / Models)").as_ptr());
    AppendMenuW(hmenu, MF_STRING, IDM_RELOAD_ENGINE, to_wide_null("热重载引擎与模型 (Reload)").as_ptr());
    AppendMenuW(hmenu, MF_SEPARATOR, 0, ptr::null());
    AppendMenuW(hmenu, MF_STRING, IDM_EXIT, to_wide_null("退出 tiger-mixed-ime (Exit)").as_ptr());
    let mut pt: POINT = std::mem::zeroed();
    GetCursorPos(&mut pt);
    SetForegroundWindow(hwnd);
    TrackPopupMenu(hmenu, TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, ptr::null());
    DestroyMenu(hmenu);
}

unsafe fn remove_tray_icon(hwnd: HWND) {
    let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
    nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
    nid.hWnd = hwnd;
    nid.uID = TRAY_ICON_ID;
    Shell_NotifyIconW(NIM_DELETE, &nid);
}

unsafe extern "system" fn tray_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_TRAY_CALLBACK => {
            match (lparam as u32) & 0xFFFF {
                WM_RBUTTONUP | WM_CONTEXTMENU => show_context_menu(hwnd),
                WM_LBUTTONDBLCLK => if let Some(url) = TRAY_CTX.get().and_then(|c| c.settings_url.as_deref()) { open_shell_target(url); },
                _ => {}
            }
            0
        }
        WM_COMMAND => {
            if let Some(ctx) = TRAY_CTX.get() {
                match wparam & 0xFFFF {
                    IDM_OPEN_SETTINGS => if let Some(url) = &ctx.settings_url { open_shell_target(url); },
                    IDM_OPEN_FOLDER => {
                        let _ = std::fs::create_dir_all(&ctx.data_folder);
                        open_shell_target(&ctx.data_folder.to_string_lossy());
                    }
                    IDM_RELOAD_ENGINE => {
                        let host = Arc::clone(&ctx.host);
                        let _ = thread::Builder::new().name("tiger-tray-reload".into()).spawn(move || { let _ = host.reload_engine(); });
                    }
                    IDM_EXIT => { remove_tray_icon(hwnd); DestroyWindow(hwnd); }
                    _ => {}
                }
            }
            0
        }
        WM_DESTROY => { remove_tray_icon(hwnd); PostQuitMessage(0); 0 }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

pub fn run_tray_loop(host: Arc<AsyncEngineHost>, settings_url: Option<String>, data_folder: PathBuf) {
    let _ = TRAY_CTX.set(TrayContext { host, settings_url, data_folder });
    unsafe {
        let hinstance = GetModuleHandleW(ptr::null());
        let (class_name, wnd_title) = (to_wide_null("TigerMixedImeTrayWindow"), to_wide_null("tiger-mixed-ime"));
        let mut wc: WNDCLASSW = std::mem::zeroed();
        wc.lpfnWndProc = Some(tray_wnd_proc);
        wc.hInstance = hinstance;
        wc.lpszClassName = class_name.as_ptr();
        RegisterClassW(&wc);

        let hwnd = CreateWindowExW(0, class_name.as_ptr(), wnd_title.as_ptr(), 0, 0, 0, 0, 0, ptr::null_mut(), ptr::null_mut(), hinstance, ptr::null());
        if hwnd.is_null() { loop { thread::park(); } }

        let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = hwnd;
        nid.uID = TRAY_ICON_ID;
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        nid.uCallbackMessage = WM_TRAY_CALLBACK;
        nid.hIcon = LoadIconW(ptr::null_mut(), IDI_APPLICATION);
        let tip = to_wide_null("tiger-mixed-ime");
        let n = tip.len().min(nid.szTip.len());
        nid.szTip[..n].copy_from_slice(&tip[..n]);
        Shell_NotifyIconW(NIM_ADD, &nid);

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        remove_tray_icon(hwnd);
    }
}
