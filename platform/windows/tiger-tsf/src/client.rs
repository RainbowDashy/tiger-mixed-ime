use std::time::{Duration, Instant};

use tiger_ipc::{default_ipc_endpoint, IpcClient, IpcRequest, IpcResponse};
use tiger_types::{KeyAction, SessionSnapshot};

const DEFAULT_RETRY_COOLDOWN: Duration = Duration::from_secs(2);

pub struct DaemonBridge {
    endpoint: String,
    client: Option<IpcClient>,
    session_id: Option<u64>,
    last_connect_fail: Option<Instant>,
    retry_cooldown: Duration,
}

impl Default for DaemonBridge {
    fn default() -> Self { Self::new() }
}

impl DaemonBridge {
    pub fn new() -> Self { Self::with_endpoint(default_ipc_endpoint()) }

    pub fn with_endpoint(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            client: None,
            session_id: None,
            last_connect_fail: None,
            retry_cooldown: DEFAULT_RETRY_COOLDOWN,
        }
    }

    pub fn is_connected(&self) -> bool {
        self.client.is_some() && self.session_id.is_some()
    }

    pub fn can_attempt_call(&self) -> bool {
        self.is_connected()
            || self.last_connect_fail.is_none_or(|ts| ts.elapsed() >= self.retry_cooldown)
    }

    fn ensure_session(&mut self) -> Option<u64> {
        if let (Some(_), Some(sid)) = (&self.client, self.session_id) {
            return Some(sid);
        }
        if !self.can_attempt_call() {
            return None;
        }
        let Ok(mut client) = IpcClient::connect(&self.endpoint) else {
            self.last_connect_fail = Some(Instant::now());
            return None;
        };
        match client.call(&IpcRequest::CreateSession { config: None }) {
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

    fn reset_connection(&mut self) {
        self.client = None;
        self.session_id = None;
    }

    pub fn process_key(&mut self, action: KeyAction, secure_input: bool) -> Option<SessionSnapshot> {
        self.send_key(action, secure_input, false)
    }

    pub fn process_key_fast(&mut self, action: KeyAction, secure_input: bool) -> Option<SessionSnapshot> {
        self.send_key(action, secure_input, true)
    }

    fn send_key(&mut self, action: KeyAction, secure_input: bool, fast: bool) -> Option<SessionSnapshot> {
        for attempt in 0..2 {
            let session_id = self.ensure_session()?;
            let req = if fast {
                IpcRequest::ProcessKeyFast { session_id, action: action.clone(), secure_input }
            } else {
                IpcRequest::ProcessKey { session_id, action: action.clone(), secure_input }
            };
            match self.client.as_mut().and_then(|c| c.call(&req).ok()) {
                Some(IpcResponse::Snapshot { snapshot }) => return Some(snapshot),
                Some(IpcResponse::Error { .. }) => {
                    self.reset_connection();
                    if attempt == 1 { return None; }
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

    pub fn poll_refined(&mut self, after_revision: u64) -> Option<SessionSnapshot> {
        let session_id = self.session_id?;
        let req = IpcRequest::PollRefined { session_id, after_revision };
        match self.client.as_mut().map(|c| c.call(&req)) {
            Some(Ok(IpcResponse::RefinedSnapshot { snapshot })) => snapshot,
            Some(Ok(IpcResponse::Error { .. })) | Some(Err(_)) => {
                self.reset_connection();
                None
            }
            _ => None,
        }
    }

    pub fn sync_context(&mut self, surrounding_left: String) -> bool {
        let Some(session_id) = self.ensure_session() else { return false };
        let req = IpcRequest::SyncContext { session_id, surrounding_left };
        if matches!(self.client.as_mut().map(|c| c.call(&req)), Some(Ok(IpcResponse::Ok))) {
            true
        } else {
            self.reset_connection();
            false
        }
    }

    pub fn destroy_session(&mut self) {
        if let (Some(mut client), Some(session_id)) = (self.client.take(), self.session_id.take()) {
            let _ = client.call(&IpcRequest::DestroySession { session_id });
        }
    }
}

impl Drop for DaemonBridge {
    fn drop(&mut self) { self.destroy_session(); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graceful_passthrough_when_daemon_offline() {
        let mut bridge = DaemonBridge::with_endpoint(r"\\.\pipe\tiger-mixed-ime-nonexistent-test");
        assert!(!bridge.is_connected());
        assert!(bridge.process_key(KeyAction::Char { ch: 't' }, false).is_none());
        assert!(!bridge.is_connected());
        assert!(!bridge.can_attempt_call());
    }
}
