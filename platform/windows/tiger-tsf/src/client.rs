//! Lazy-reconnecting Named Pipe client bridge to `tiger-mixed-ime-daemon`.
//!
//! Designed to never panic, block indefinitely, or crash the host application:
//! if `tiger-mixed-ime-daemon` is not running, calls fail fast with a short reconnect
//! cooldown and return `None` so TSF gracefully passes keystrokes through.

use std::time::{Duration, Instant};

use tiger_ipc::{default_ipc_endpoint, IpcClient, IpcRequest, IpcResponse};
use tiger_types::{KeyAction, SessionSnapshot};

/// Default cooldown before attempting to reconnect after a failed pipe open.
const DEFAULT_RETRY_COOLDOWN: Duration = Duration::from_secs(2);

/// Per-TSF-instance IPC bridge holding a single `tiger-mixed-ime-daemon` session.
pub struct DaemonBridge {
    endpoint: String,
    app_id: Option<String>,
    client: Option<IpcClient>,
    session_id: Option<u64>,
    last_connect_fail: Option<Instant>,
    retry_cooldown: Duration,
}

impl DaemonBridge {
    /// Create a bridge targeting the default platform IPC endpoint (`\\.\pipe\tiger-mixed-ime` on Windows).
    pub fn new(app_id: Option<String>) -> Self {
        Self::with_endpoint(default_ipc_endpoint(), app_id)
    }

    /// Create a bridge targeting an explicit Named Pipe / socket endpoint.
    pub fn with_endpoint(endpoint: impl Into<String>, app_id: Option<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            app_id,
            client: None,
            session_id: None,
            last_connect_fail: None,
            retry_cooldown: DEFAULT_RETRY_COOLDOWN,
        }
    }

    /// Return the active `tiger-mixed-ime-daemon` session id, if connected.
    pub fn session_id(&self) -> Option<u64> {
        self.session_id
    }

    /// Return `true` if a live connection + session is currently established.
    pub fn is_connected(&self) -> bool {
        self.client.is_some() && self.session_id.is_some()
    }

    /// Returns `true` if we are either already connected or eligible to attempt
    /// a lazy reconnect (i.e. not inside the failure cooldown window).
    pub fn can_attempt_call(&self) -> bool {
        if self.is_connected() {
            return true;
        }
        match self.last_connect_fail {
            None => true,
            Some(ts) => ts.elapsed() >= self.retry_cooldown,
        }
    }

    /// Ensure we have an open `IpcClient` and valid `session_id`.
    fn ensure_session(&mut self) -> Option<u64> {
        if let (Some(_), Some(sid)) = (&self.client, self.session_id) {
            return Some(sid);
        }
        if !self.can_attempt_call() {
            return None;
        }

        let mut client = match IpcClient::connect(&self.endpoint) {
            Ok(c) => c,
            Err(_) => {
                self.last_connect_fail = Some(Instant::now());
                return None;
            }
        };

        let create_req = IpcRequest::CreateSession {
            app_id: self.app_id.clone(),
            config: None,
        };
        match client.call(&create_req) {
            Ok(IpcResponse::SessionCreated { session_id }) => {
                self.client = Some(client);
                self.session_id = Some(session_id);
                self.last_connect_fail = None;
                Some(session_id)
            }
            _ => {
                self.last_connect_fail = Some(Instant::now());
                None
            }
        }
    }

    /// Drop the current connection state after a transport failure.
    fn reset_connection(&mut self) {
        self.client = None;
        self.session_id = None;
    }

    /// Send a synchronous `KeyAction` to `tiger-mixed-ime-daemon`. Returns `None` if the daemon is
    /// unreachable so the TSF shell can pass the keystroke through untouched.
    pub fn process_key(
        &mut self,
        action: KeyAction,
        secure_input: bool,
    ) -> Option<SessionSnapshot> {
        self.send_key(action, secure_input, false)
    }

    /// Two-phase fast keystroke dispatch (`IpcRequest::ProcessKeyFast`): returns Stage-1 results
    /// immediately on typing keys (`neural_pending == true`) and preempts any stale background
    /// Stage-2 work, while still running full Stage-2 synchronously on commit keys.
    pub fn process_key_fast(
        &mut self,
        action: KeyAction,
        secure_input: bool,
    ) -> Option<SessionSnapshot> {
        self.send_key(action, secure_input, true)
    }

    fn send_key(
        &mut self,
        action: KeyAction,
        secure_input: bool,
        fast: bool,
    ) -> Option<SessionSnapshot> {
        for attempt in 0..2 {
            let sid = self.ensure_session()?;
            let req = if fast {
                IpcRequest::ProcessKeyFast {
                    session_id: sid,
                    action: action.clone(),
                    secure_input,
                }
            } else {
                IpcRequest::ProcessKey {
                    session_id: sid,
                    action: action.clone(),
                    secure_input,
                }
            };
            let result = self.client.as_mut().and_then(|c| c.call(&req).ok());
            match result {
                Some(IpcResponse::Snapshot { snapshot }) => return Some(snapshot),
                Some(IpcResponse::Error { .. }) => {
                    // Session may have been evicted after daemon restart; retry once.
                    self.reset_connection();
                    if attempt == 1 {
                        return None;
                    }
                }
                _ => {
                    self.reset_connection();
                    if attempt == 1 {
                        self.last_connect_fail = Some(Instant::now());
                        return None;
                    }
                }
            }
        }
        None
    }

    /// Non-blocking poll for a completed background Stage-2 refinement on the active session.
    /// Never attempts to reconnect if offline.
    pub fn poll_refined(&mut self, after_revision: u64) -> Option<SessionSnapshot> {
        let sid = self.session_id?;
        let req = IpcRequest::PollRefined {
            session_id: sid,
            after_revision,
        };
        match self.client.as_mut().map(|c| c.call(&req)) {
            Some(Ok(IpcResponse::RefinedSnapshot { snapshot })) => snapshot,
            Some(Ok(IpcResponse::Error { .. })) | Some(Err(_)) => {
                self.reset_connection();
                None
            }
            _ => None,
        }
    }

    /// Push surrounding left-context text from the host editor into `tiger-mixed-ime-daemon`.
    pub fn sync_context(&mut self, surrounding_left: String) -> bool {
        let Some(sid) = self.ensure_session() else {
            return false;
        };
        let req = IpcRequest::SyncContext {
            session_id: sid,
            surrounding_left,
        };
        match self.client.as_mut().map(|c| c.call(&req)) {
            Some(Ok(IpcResponse::Ok)) => true,
            _ => {
                self.reset_connection();
                false
            }
        }
    }

    /// Best-effort teardown of the daemon session when TSF deactivates.
    pub fn destroy_session(&mut self) {
        if let (Some(mut client), Some(sid)) = (self.client.take(), self.session_id.take()) {
            let _ = client.call(&IpcRequest::DestroySession { session_id: sid });
        }
    }
}

impl Drop for DaemonBridge {
    fn drop(&mut self) {
        self.destroy_session();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graceful_passthrough_when_daemon_offline() {
        let mut bridge = DaemonBridge::with_endpoint(
            r"\\.\pipe\tiger-mixed-ime-nonexistent-test",
            Some("notepad.exe".to_string()),
        );
        assert!(!bridge.is_connected());
        let res = bridge.process_key(KeyAction::Char { ch: 't' }, false);
        assert!(res.is_none());
        assert!(!bridge.is_connected());
        // Cooldown prevents immediate retry storm
        assert!(!bridge.can_attempt_call());
    }
}
