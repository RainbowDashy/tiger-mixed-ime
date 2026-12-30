//! View 盒模型再导出（`wind_scene::view`）与带闲置回收的 mpsc 接收辅助。

pub use wind_scene::view::*;

#[derive(Debug, PartialEq, Eq)]
pub enum Recv<T> {
    Cmd(T),
    Timeout,
    Disconnected,
}

pub fn recv_evicting_idle<T>(rx: &std::sync::mpsc::Receiver<T>) -> Option<T> {
    match recv_evicting_idle_until(rx, None) {
        Recv::Cmd(cmd) => Some(cmd),
        Recv::Timeout | Recv::Disconnected => None,
    }
}

pub fn recv_evicting_idle_until<T>(
    rx: &std::sync::mpsc::Receiver<T>,
    until: Option<std::time::Instant>,
) -> Recv<T> {
    use std::sync::mpsc::RecvTimeoutError;
    loop {
        let now = std::time::Instant::now();
        paint_cache_evict_if_idle(now);
        if until.is_some_and(|u| now >= u) {
            return Recv::Timeout;
        }
        let Some(deadline) = [paint_cache_next_deadline(), until].into_iter().flatten().min() else {
            return rx.recv().map_or(Recv::Disconnected, Recv::Cmd);
        };
        match rx.recv_timeout(deadline.saturating_duration_since(now)) {
            Ok(cmd) => return Recv::Cmd(cmd),
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => return Recv::Disconnected,
        }
    }
}
