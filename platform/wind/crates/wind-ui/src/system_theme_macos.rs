//! macOS 系统明暗变更监听（`AppleInterfaceThemeChangedNotification`）与纯 CoreFoundation 主循环。
//!
//! 对位 Windows 的 `WM_SETTINGCHANGE`（见 `manager.rs` 消息泵里
//! `take_system_color_changed` → [`UiEvent::SystemThemeChanged`]）。
//! 使用 `CFNotificationCenterGetDistributedCenter` 与 `CFRunLoopRun` / `CFRunLoopStop`，
//! 无需链接 AppKit 或 Carbon。

use crate::manager::UiEvent;
use core_foundation_sys::base::{CFIndex, kCFAllocatorDefault};
use core_foundation_sys::dictionary::CFDictionaryRef;
use core_foundation_sys::notification_center::{
    CFNotificationCenterAddObserver, CFNotificationCenterGetDistributedCenter,
    CFNotificationCenterRef, CFNotificationName,
    CFNotificationSuspensionBehaviorDeliverImmediately,
};
use core_foundation_sys::runloop::{
    CFRunLoopAddSource, CFRunLoopGetMain, CFRunLoopRun, CFRunLoopSourceContext,
    CFRunLoopSourceCreate, CFRunLoopStop, CFRunLoopWakeUp, kCFRunLoopCommonModes,
};
use core_foundation_sys::string::{CFStringCreateWithBytes, kCFStringEncodingUTF8};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Mutex, OnceLock};

static EV_TX: Mutex<Option<Sender<UiEvent>>> = Mutex::new(None);
static INSTALLED: OnceLock<()> = OnceLock::new();
static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

const NOTIFICATION: &[u8] = b"AppleInterfaceThemeChangedNotification";

extern "C" fn keepalive_perform(_info: *const c_void) {}

/// 注册系统明暗变更观察者（幂等）。**必须在主线程调用**。
pub fn ensure_installed(ev_tx: Sender<UiEvent>) {
    *EV_TX.lock().unwrap_or_else(|e| e.into_inner()) = Some(ev_tx);
    if INSTALLED.get().is_some() {
        return;
    }
    unsafe {
        let name = CFStringCreateWithBytes(
            kCFAllocatorDefault,
            NOTIFICATION.as_ptr(),
            NOTIFICATION.len() as isize,
            kCFStringEncodingUTF8,
            false as u8,
        );
        if name.is_null() {
            tracing::warn!("系统明暗监听: 构造通知名失败，「跟随系统」将不会随系统实时切换");
            return;
        }
        CFNotificationCenterAddObserver(
            CFNotificationCenterGetDistributedCenter(),
            std::ptr::null(),
            on_theme_changed,
            name,
            std::ptr::null(),
            CFNotificationSuspensionBehaviorDeliverImmediately,
        );
        let _ = INSTALLED.set(());
        tracing::info!(
            "系统明暗监听: 已注册 {}",
            String::from_utf8_lossy(NOTIFICATION)
        );
    }
}

/// 在主线程运行 CoreFoundation RunLoop 以投递分发通知，直到 [`stop_main_loop`] 被调用。
pub fn run_main_loop() {
    if STOP_REQUESTED.load(Ordering::Acquire) {
        return;
    }
    unsafe {
        let mut ctx = CFRunLoopSourceContext {
            version: 0 as CFIndex,
            info: std::ptr::null_mut(),
            retain: None,
            release: None,
            copyDescription: None,
            equal: None,
            hash: None,
            schedule: None,
            cancel: None,
            perform: keepalive_perform,
        };
        let src = CFRunLoopSourceCreate(kCFAllocatorDefault, 0 as CFIndex, &mut ctx);
        if !src.is_null() {
            CFRunLoopAddSource(CFRunLoopGetMain(), src, kCFRunLoopCommonModes);
        }
        if !STOP_REQUESTED.load(Ordering::Acquire) {
            CFRunLoopRun();
        }
    }
}

/// 停止主线程 RunLoop（可从任意后台线程调用，如信号等待线程）。
pub fn stop_main_loop() {
    STOP_REQUESTED.store(true, Ordering::Release);
    unsafe {
        let rl = CFRunLoopGetMain();
        CFRunLoopStop(rl);
        CFRunLoopWakeUp(rl);
    }
}

extern "C" fn on_theme_changed(
    _center: CFNotificationCenterRef,
    _observer: *mut c_void,
    _name: CFNotificationName,
    _object: *const c_void,
    _info: CFDictionaryRef,
) {
    tracing::debug!("系统明暗设置变更 → 通知协调器");
    if let Some(tx) = EV_TX.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        let _ = tx.send(UiEvent::SystemThemeChanged);
    }
}
