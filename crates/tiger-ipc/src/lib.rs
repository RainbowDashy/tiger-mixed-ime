//! Cross-platform 4-byte length-prefixed JSON IPC protocol and transport
//! between thin OS IME shells (Windows TSF / Linux fcitx5 / macOS IMK) and `tiger-mixed-ime-daemon`.

pub mod framing;
pub mod transport;

use serde::{Deserialize, Serialize};
use tiger_types::{
    DecodeConfig, KeyAction, SessionSnapshot, UserSyncImportReport, UserSyncSnapshot,
};

pub use framing::{read_frame, write_frame, MAX_FRAME_BYTES};
pub use transport::{default_ipc_endpoint, IpcClient, IpcServer};

/// Protocol version spoken by `tiger-ipc`.
pub const PROTOCOL_VERSION: u32 = 1;

/// Request sent from an OS IME shell to `tiger-mixed-ime-daemon`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum IpcRequest {
    Ping,
    CreateSession {
        #[serde(default)]
        app_id: Option<String>,
        #[serde(default)]
        config: Option<DecodeConfig>,
    },
    DestroySession {
        session_id: u64,
    },
    ProcessKey {
        session_id: u64,
        action: KeyAction,
        #[serde(default)]
        secure_input: bool,
    },
    ProcessKeyFast {
        session_id: u64,
        action: KeyAction,
        #[serde(default)]
        secure_input: bool,
    },
    PollRefined {
        session_id: u64,
        #[serde(default)]
        after_revision: u64,
    },
    SyncContext {
        session_id: u64,
        surrounding_left: String,
    },
    IngestLiveContext {
        text: String,
    },
    ClearLiveContext,
    GetConfig {
        session_id: u64,
    },
    SetConfig {
        session_id: u64,
        config: DecodeConfig,
    },
    ExportSync,
    ImportSync {
        snapshot: UserSyncSnapshot,
    },
}

/// Response returned from `tiger-mixed-ime-daemon` to an OS IME shell.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum IpcResponse {
    Pong {
        protocol_version: u32,
        has_fivegram: bool,
        active_sessions: usize,
    },
    SessionCreated {
        session_id: u64,
    },
    Ok,
    Snapshot {
        snapshot: SessionSnapshot,
    },
    RefinedSnapshot {
        snapshot: Option<SessionSnapshot>,
    },
    LiveContextIngested {
        count: usize,
    },
    Config {
        config: DecodeConfig,
    },
    SyncSnapshot {
        snapshot: UserSyncSnapshot,
    },
    SyncImported {
        report: UserSyncImportReport,
    },
    Error {
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn async_ipc_variants_serde_roundtrip_and_defaults() {
        let req_fast: IpcRequest = serde_json::from_str(
            r#"{"op":"process_key_fast","session_id":7,"action":{"type":"char","ch":"j"}}"#,
        )
        .expect("deserialize ProcessKeyFast with default secure_input");
        match req_fast {
            IpcRequest::ProcessKeyFast {
                session_id,
                action,
                secure_input,
            } => {
                assert_eq!(session_id, 7);
                assert!(matches!(action, KeyAction::Char { ch: 'j' }));
                assert!(!secure_input);
            }
            other => panic!("unexpected variant: {other:?}"),
        }

        let req_poll: IpcRequest =
            serde_json::from_str(r#"{"op":"poll_refined","session_id":7}"#)
                .expect("deserialize PollRefined with default after_revision");
        match req_poll {
            IpcRequest::PollRefined {
                session_id,
                after_revision,
            } => {
                assert_eq!(session_id, 7);
                assert_eq!(after_revision, 0);
            }
            other => panic!("unexpected variant: {other:?}"),
        }

        let resp_none = IpcResponse::RefinedSnapshot { snapshot: None };
        let resp_json = serde_json::to_string(&resp_none).expect("serialize RefinedSnapshot");
        assert!(resp_json.contains(r#""status":"refined_snapshot""#));
        let roundtrip: IpcResponse =
            serde_json::from_str(&resp_json).expect("deserialize RefinedSnapshot");
        assert!(matches!(
            roundtrip,
            IpcResponse::RefinedSnapshot { snapshot: None }
        ));
    }
}
