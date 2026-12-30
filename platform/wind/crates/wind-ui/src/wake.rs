//! UI 线程唤醒原语（Windows auto-reset Event + MsgWait / 非 Windows Condvar）。

#[cfg(windows)]
mod imp {
    use std::sync::Arc;
    use std::time::Duration;
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, SetEvent};
    use windows::Win32::UI::WindowsAndMessaging::{
        MWMO_INPUTAVAILABLE, MsgWaitForMultipleObjectsEx, QS_ALLINPUT,
    };

    const FALLBACK_POLL: Duration = Duration::from_millis(8);
    struct OwnedEvent(HANDLE);
    unsafe impl Send for OwnedEvent {}
    unsafe impl Sync for OwnedEvent {}
    impl Drop for OwnedEvent {
        fn drop(&mut self) { unsafe { let _ = CloseHandle(self.0); } }
    }

    #[derive(Clone)]
    pub struct UiWaker(Option<Arc<OwnedEvent>>);
    pub struct UiWaitPort(Option<Arc<OwnedEvent>>);

    pub fn channel() -> (UiWaker, UiWaitPort) {
        match unsafe { CreateEventW(None, false, false, None) } {
            Ok(h) => {
                let s = Arc::new(OwnedEvent(h));
                (UiWaker(Some(s.clone())), UiWaitPort(Some(s)))
            }
            Err(e) => {
                tracing::error!("UI 唤醒事件创建失败，退回轮询: {e}");
                (UiWaker(None), UiWaitPort(None))
            }
        }
    }

    impl UiWaker {
        pub fn wake(&self) {
            if let Some(ev) = &self.0 {
                unsafe { let _ = SetEvent(ev.0); }
            }
        }
    }

    impl UiWaitPort {
        pub fn wait(&self, timeout: Option<Duration>) {
            let Some(ev) = &self.0 else {
                std::thread::sleep(timeout.unwrap_or(FALLBACK_POLL).min(FALLBACK_POLL));
                return;
            };
            let ms = timeout.map_or(INFINITE, |d| u32::try_from(d.as_millis()).unwrap_or(u32::MAX).max(1));
            unsafe { MsgWaitForMultipleObjectsEx(Some(&[ev.0]), ms, QS_ALLINPUT, MWMO_INPUTAVAILABLE); }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Duration;

    struct Shared { signaled: Mutex<bool>, cv: Condvar }
    #[derive(Clone)]
    pub struct UiWaker(Arc<Shared>);
    pub struct UiWaitPort(Arc<Shared>);

    pub fn channel() -> (UiWaker, UiWaitPort) {
        let s = Arc::new(Shared { signaled: Mutex::new(false), cv: Condvar::new() });
        (UiWaker(s.clone()), UiWaitPort(s))
    }

    impl UiWaker {
        pub fn wake(&self) {
            let mut g = self.0.signaled.lock().unwrap_or_else(|e| e.into_inner());
            *g = true;
            self.0.cv.notify_one();
        }
    }

    impl UiWaitPort {
        pub fn wait(&self, timeout: Option<Duration>) {
            let mut g = self.0.signaled.lock().unwrap_or_else(|e| e.into_inner());
            if !*g {
                g = match timeout {
                    Some(d) => self.0.cv.wait_timeout(g, d).unwrap_or_else(|e| e.into_inner()).0,
                    None => self.0.cv.wait(g).unwrap_or_else(|e| e.into_inner()),
                };
            }
            *g = false;
        }
    }
}

pub use imp::{UiWaitPort, UiWaker, channel};

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn wake_before_wait_consumed_once_timeout_and_cross_thread() {
        let (waker, port) = channel();
        waker.wake();
        let t0 = Instant::now();
        port.wait(Some(Duration::from_secs(5)));
        assert!(t0.elapsed() < Duration::from_secs(1));

        let t1 = Instant::now();
        port.wait(Some(Duration::from_millis(80)));
        assert!(t1.elapsed() >= Duration::from_millis(50));

        let w2 = waker.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            w2.wake();
        });
        let t2 = Instant::now();
        port.wait(Some(Duration::from_secs(5)));
        assert!(t2.elapsed() < Duration::from_secs(1));
    }
}
