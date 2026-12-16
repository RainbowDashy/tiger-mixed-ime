//! Cross-platform compute worker thread priority and QoS helper.
//!
//! Used by `tiger-wind-service` to keep `tiger-core`'s Stage-2 neural worker threads
//! responsive on hybrid Windows CPUs without leaking platform `unsafe` code into
//! `tiger-core` or `tiger-wind-service`.

/// Elevates the current compute worker thread and disables Windows EcoQoS power throttling
/// so hybrid-CPU Thread Director keeps Stage-2 neural inference on P-cores while remaining
/// strictly below `bridge-client`'s `THREAD_PRIORITY_HIGHEST` keystroke dispatch thread.
///
/// Errors are ignored silently (e.g. older Windows 10 kernels without `ThreadPowerThrottling`).
/// On non-Windows platforms this is a no-op.
#[cfg(windows)]
pub fn boost_compute_worker_thread() {
    use core::ffi::c_void;
    use core::mem::size_of;
    use windows::Win32::System::Threading::{
        GetCurrentThread, SetThreadInformation, SetThreadPriority,
        THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_EXECUTION_SPEED,
        THREAD_POWER_THROTTLING_STATE, THREAD_PRIORITY_ABOVE_NORMAL, ThreadPowerThrottling,
    };

    unsafe {
        let thread = GetCurrentThread();
        let _ = SetThreadPriority(thread, THREAD_PRIORITY_ABOVE_NORMAL);
        let state = THREAD_POWER_THROTTLING_STATE {
            Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: 0,
        };
        let _ = SetThreadInformation(
            thread,
            ThreadPowerThrottling,
            std::ptr::from_ref(&state).cast::<c_void>(),
            size_of::<THREAD_POWER_THROTTLING_STATE>() as u32,
        );
    }
}

/// No-op on non-Windows targets.
#[cfg(not(windows))]
pub fn boost_compute_worker_thread() {}

#[cfg(test)]
mod tests {
    use super::boost_compute_worker_thread;
    use std::sync::Arc;

    #[test]
    fn boost_compute_worker_thread_is_safe_callback() {
        let hook: Arc<dyn Fn() + Send + Sync> = Arc::new(boost_compute_worker_thread);
        hook();
    }
}
