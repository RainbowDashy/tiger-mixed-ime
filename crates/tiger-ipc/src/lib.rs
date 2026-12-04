//! Cross-platform 4-byte length-prefixed JSON IPC protocol and transport
//! between thin OS IME shells (Windows TSF / Linux fcitx5 / macOS IMK) and `tiger-daemon`.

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

/// Request sent from an OS IME shell to `tiger-daemon`.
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

/// Response returned from `tiger-daemon` to an OS IME shell.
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
