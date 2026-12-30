//! macOS 系统明暗变更监听（`AppleInterfaceThemeChangedNotification`）与纯 CoreFoundation 主循环。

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

pub fn ensure_installed(ev_tx: Sender<UiEvent>) {
    *EV_TX.lock().unwrap_or_else(|e| e.into_inner()) = Some(ev_tx);
    if INSTALLED.get().is_some() { return; }
    unsafe {
        let name = CFStringCreateWithBytes(kCFAllocatorDefault, NOTIFICATION.as_ptr(), NOTIFICATION.len() as isize, kCFStringEncodingUTF8, 0);
        if name.is_null() {
            tracing::warn!("系统明暗监听: 构造通知名失败");
            return;
        }
        CFNotificationCenterAddObserver(
            CFNotificationCenterGetDistributedCenter(), std::ptr::null(), on_theme_changed,
            name, std::ptr::null(), CFNotificationSuspensionBehaviorDeliverImmediately,
        );
        let _ = INSTALLED.set(());
    }
}

pub fn run_main_loop() {
    if STOP_REQUESTED.load(Ordering::Acquire) { return; }
    unsafe {
        let mut ctx = CFRunLoopSourceContext {
            version: 0 as CFIndex, info: std::ptr::null_mut(),
            retain: None, release: None, copyDescription: None, equal: None, hash: None,
            schedule: None, cancel: None, perform: keepalive_perform,
        };
        let src = CFRunLoopSourceCreate(kCFAllocatorDefault, 0 as CFIndex, &mut ctx);
        if !src.is_null() {
            CFRunLoopAddSource(CFRunLoopGetMain(), src, kCFRunLoopCommonModes);
        }
        if !STOP_REQUESTED.load(Ordering::Acquire) { CFRunLoopRun(); }
    }
}

pub fn stop_main_loop() {
    STOP_REQUESTED.store(true, Ordering::Release);
    unsafe {
        let rl = CFRunLoopGetMain();
        CFRunLoopStop(rl);
        CFRunLoopWakeUp(rl);
    }
}

extern "C" fn on_theme_changed(_: CFNotificationCenterRef, _: *mut c_void, _: CFNotificationName, _: *const c_void, _: CFDictionaryRef) {
    if let Some(tx) = EV_TX.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        let _ = tx.send(UiEvent::SystemThemeChanged);
    }
}
