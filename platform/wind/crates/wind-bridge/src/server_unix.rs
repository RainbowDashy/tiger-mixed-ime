//! UDS 请求-响应服务器（macOS / Linux）
//!
//! Modified 2026-12-14 for tiger-mixed-ime: add synchronous bind startup notification,
//! 0700 parent DirBuilder + checked 0600 socket permissions, fail-closed peer UID verification
//! on all Unix targets, `MAX_UDS_CLIENTS` concurrent connection cap, per-frame payload/response
//! I/O timeouts (`request_timeout_ms`), and `CMD_INPUT_STATE_REPORT` post-response dispatch.
//!
//! 与 Go `internal/bridge/server_darwin.go` 对齐：每连接一线程，
//! 阻塞读 8 字节 header + payload，dispatch_command 复用平台无关逻辑。
use crate::handler::*;
use crate::server::{ClientCtx, dispatch_command};
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::SyncSender;
use std::time::Duration;
use tracing::{debug, info, warn};
use wind_ipc::codec::{
    decode_diag_snapshot, decode_focus_gained, decode_header, decode_input_state_report,
};
use wind_ipc::protocol::*;

/// UDS 最大并发客户端连接数，防止恶意或失控进程耗尽文件描述符与线程。
pub(crate) const MAX_UDS_CLIENTS: usize = 256;

struct ConnGuard(Arc<AtomicUsize>);

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub fn run_uds_server(socket_path: PathBuf, handler: Arc<dyn MessageHandler>) {
    run_uds_server_with_ready(socket_path, handler, 1000, None);
}

pub(crate) fn run_uds_server_with_ready(
    socket_path: PathBuf,
    handler: Arc<dyn MessageHandler>,
    request_timeout_ms: u64,
    ready_tx: Option<SyncSender<Result<(), String>>>,
) {
    if let Some(parent) = socket_path.parent()
        && !parent.as_os_str().is_empty()
    {
        match std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)
        {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => {
                let msg = format!("create socket parent {:?} failed: {e}", parent);
                warn!("{msg}");
                if let Some(tx) = ready_tx {
                    let _ = tx.send(Err(msg));
                }
                return;
            }
        }
    }
    let _ = std::fs::remove_file(&socket_path); // 清理残留 socket 文件
    let listener = match UnixListener::bind(&socket_path) {
        Ok(l) => l,
        Err(e) => {
            let msg = format!("bind {:?} failed: {e}", socket_path);
            warn!("{msg}");
            if let Some(tx) = ready_tx {
                let _ = tx.send(Err(msg));
            }
            return;
        }
    };
    if let Err(e) = std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600)) {
        let msg = format!("set_permissions(0600) on {:?} failed: {e}", socket_path);
        warn!("{msg}");
        let _ = std::fs::remove_file(&socket_path);
        if let Some(tx) = ready_tx {
            let _ = tx.send(Err(msg));
        }
        return;
    }
    info!("Bridge UDS listening on {:?}", socket_path);
    if let Some(tx) = ready_tx {
        let _ = tx.send(Ok(()));
    }

    let active_clients = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let prev = active_clients.fetch_add(1, Ordering::AcqRel);
                if prev >= MAX_UDS_CLIENTS {
                    active_clients.fetch_sub(1, Ordering::AcqRel);
                    warn!(
                        "Bridge UDS client limit ({MAX_UDS_CLIENTS}) reached; dropping connection"
                    );
                    drop(s);
                    continue;
                }
                let guard = ConnGuard(active_clients.clone());
                let handler = handler.clone();
                if let Err(e) = std::thread::Builder::new()
                    .name("bridge-client".into())
                    .spawn(move || {
                        let _guard = guard;
                        handle_uds_client(s, handler, request_timeout_ms);
                    })
                {
                    warn!("spawn bridge-client failed: {e}");
                }
            }
            Err(e) => warn!("accept failed: {}", e),
        }
    }
}

fn handle_uds_client(
    mut stream: UnixStream,
    handler: Arc<dyn MessageHandler>,
    request_timeout_ms: u64,
) {
    // 只服务本用户的进程：别的用户连进来就能发按键、开菜单、拉起设置程序。
    if !crate::endpoint::peer_is_current_user(&stream) {
        warn!("bridge client 不是本用户的进程，拒绝");
        return;
    }
    set_nosigpipe(&stream);
    let io_timeout = (request_timeout_ms > 0).then(|| Duration::from_millis(request_timeout_ms));

    let mut header_buf = [0u8; IpcHeader::SIZE];
    loop {
        // 空闲等待下一帧 8 字节头时不设读超时，避免长连接空闲断连。
        if io_timeout.is_some() && stream.set_read_timeout(None).is_err() {
            break;
        }
        if stream.read_exact(&mut header_buf).is_err() {
            debug!("bridge client disconnected");
            break;
        }
        let header = match decode_header(&header_buf) {
            Ok(h) => h,
            Err(e) => {
                warn!("bridge client sent invalid IPC header: {e}");
                break;
            }
        };
        let payload_len = header.length as usize;
        let mut payload = vec![0u8; payload_len];
        if payload_len > 0 {
            if let Some(timeout) = io_timeout
                && stream.set_read_timeout(Some(timeout)).is_err()
            {
                break;
            }
            let read_res = stream.read_exact(&mut payload);
            if io_timeout.is_some() && stream.set_read_timeout(None).is_err() {
                break;
            }
            if read_res.is_err() {
                break;
            }
        }
        // unix 无连接身份语义（host-render 仅 Windows），传 {0,0} 占位。
        let ctx = ClientCtx { conn_id: 0, pid: 0 };
        let response = dispatch_command(&handler, header.command, header.is_async(), &payload, ctx);
        if let Some(resp) = response {
            if let Some(timeout) = io_timeout
                && stream.set_write_timeout(Some(timeout)).is_err()
            {
                break;
            }
            if stream.write_all(&resp).is_err() {
                break;
            }
        }
        // FOCUS_GAINED 重型段延后到响应写出之后（对齐 server.rs handle_client）
        if header.command == CMD_FOCUS_GAINED
            && let Ok(fg) = decode_focus_gained(&payload)
        {
            handler.handle_focus_gained(&FocusData {
                x: fg.caret.x,
                y: fg.caret.y,
                height: fg.caret.height,
                composition_start_x: fg.caret.composition_start_x,
                composition_start_y: fg.caret.composition_start_y,
                client_token: fg.client_token,
                input_scope_mask: fg.input_scope_mask,
                disabled: fg.disabled != 0,
                reason: fg.reason,
                caret_source: fg.caret_source,
                bundle_id: wind_ipc::codec::decode_focus_gained_bundle_id(&payload).to_string(),
                window_class: wind_ipc::codec::decode_focus_gained_window_class(&payload)
                    .to_string(),
                window_title: wind_ipc::codec::decode_focus_gained_window_title(&payload)
                    .to_string(),
            });
        }
        if header.command == CMD_INPUT_STATE_REPORT
            && let Ok(r) = decode_input_state_report(&payload)
        {
            handler.handle_input_state_report(
                r.pid,
                r.disabled != 0,
                r.reason,
                r.input_scope_mask,
            );
        }
        if header.command == CMD_DIAG_SNAPSHOT
            && let Ok(snap) = decode_diag_snapshot(&payload)
        {
            handler.handle_diag_snapshot(&snap);
        }
    }
    handler.handle_client_disconnected();
}

/// macOS：设 SO_NOSIGPIPE 防对端断开触发 SIGPIPE 杀进程。
/// Linux 无此 socket 选项，靠 service 启动时 signal(SIGPIPE, SIG_IGN) 兜底（见 W9）。
#[cfg(target_os = "macos")]
pub(crate) fn set_nosigpipe(stream: &UnixStream) {
    use std::os::unix::io::AsRawFd;
    let one: libc::c_int = 1;
    unsafe {
        libc::setsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_NOSIGPIPE,
            &one as *const _ as *const libc::c_void,
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
}
#[cfg(not(target_os = "macos"))]
pub(crate) fn set_nosigpipe(_stream: &UnixStream) {}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::handler::{
        CaretData, CommitRequestData, CommitResultData, FocusData, KeyAction, KeyEventData,
        MessageHandler, StatusUpdateData,
    };
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;
    use std::sync::{Arc, Mutex};
    use wind_ipc::protocol::{
        CMD_INPUT_STATE_REPORT, CMD_KEY_EVENT, CMD_PASS_THROUGH, IpcHeader,
        InputStateReportPayload,
    };

    #[derive(Default)]
    struct EchoHandler {
        state_reports: Mutex<Vec<(u32, bool, u8, u64)>>,
    }
    impl MessageHandler for EchoHandler {
        fn handle_key_event(&self, _d: &KeyEventData) -> KeyAction {
            KeyAction::PassThrough
        }
        fn handle_focus_gained(&self, _data: &FocusData) -> Option<StatusUpdateData> {
            None
        }
        fn handle_focus_lost(&self, _client_token: u64, _reason: FocusLostReason) {}
        fn handle_ime_activated(&self, _client_token: u64) -> Option<StatusUpdateData> {
            None
        }
        fn handle_ime_deactivated(&self, _client_token: u64) {}
        fn handle_mode_notify(&self, _flags: u32) {}
        fn handle_toggle_mode(&self) -> (Option<StatusUpdateData>, String) {
            (None, String::new())
        }
        fn handle_system_mode_switch(
            &self,
            _chinese_mode: bool,
            _source: wind_ipc::protocol::ModeSwitchSource,
            _ctrl_held: bool,
        ) -> (Option<StatusUpdateData>, String) {
            (None, String::new())
        }
        fn handle_menu_command(&self, _command: &str) -> Option<StatusUpdateData> {
            None
        }
        fn handle_composition_terminated(&self) {}
        fn handle_caret_update(&self, _data: &CaretData) {}
        fn handle_focus_gained_caret(&self, _data: &CaretData) {}
        fn handle_caret_probe(&self, _data: &CaretData) {}
        fn handle_caret_pending(&self) {}
        fn handle_selection_changed(&self, _prev_char: u16) {}
        fn handle_commit_request(&self, _data: &CommitRequestData) -> Option<CommitResultData> {
            None
        }
        fn handle_input_state_report(
            &self,
            pid: u32,
            disabled: bool,
            reason: u8,
            input_scope_mask: u64,
        ) {
            self.state_reports
                .lock()
                .unwrap()
                .push((pid, disabled, reason, input_scope_mask));
        }
    }

    #[test]
    fn uds_key_event_roundtrip_and_input_state_report() {
        let dir = std::env::temp_dir().join(format!("wind_uds_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("bridge.sock");
        let p2 = path.clone();
        let echo = Arc::new(EchoHandler::default());
        let handler: Arc<dyn MessageHandler> = echo.clone();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::spawn(move || run_uds_server_with_ready(p2, handler, 200, Some(tx)));
        rx.recv().unwrap().expect("bind bridge.sock synchronously");

        let dir_mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700, "DirBuilder must create 0700 parent dir");
        let sock_mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(sock_mode, 0o600, "socket must be 0600");

        let mut stream = UnixStream::connect(&path).expect("connect immediately after ready_tx");

        // 空闲超过 request_timeout_ms（200ms）不断连，随后照常处理帧
        std::thread::sleep(Duration::from_millis(260));
        let payload = [0u8; 18];
        let header = IpcHeader::new(CMD_KEY_EVENT, payload.len() as u32).to_bytes();
        stream.write_all(&header).unwrap();
        stream.write_all(&payload).unwrap();

        let mut resp = [0u8; 8];
        stream.read_exact(&mut resp).unwrap();
        let rh = IpcHeader::from_bytes(&resp);
        let cmd = rh.command;
        assert_eq!(cmd, CMD_PASS_THROUGH);

        // CMD_INPUT_STATE_REPORT 异步上报后置派发
        let rep = InputStateReportPayload {
            pid: 4242,
            disabled: 1,
            reason: 2,
            input_scope_mask: 1u64 << 31,
        };
        let rep_bytes = rep.to_bytes();
        let rep_hdr =
            IpcHeader::new_async(CMD_INPUT_STATE_REPORT, rep_bytes.len() as u32).to_bytes();
        stream.write_all(&rep_hdr).unwrap();
        stream.write_all(&rep_bytes).unwrap();
        for _ in 0..50 {
            if !echo.state_reports.lock().unwrap().is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            *echo.state_reports.lock().unwrap(),
            vec![(4242, true, 2, 1u64 << 31)]
        );

        // 发了帧头却卡在半截 payload：必须在 request_timeout_ms 后超时断连
        let partial_hdr = IpcHeader::new(CMD_KEY_EVENT, 18).to_bytes();
        stream.write_all(&partial_hdr).unwrap();
        stream.write_all(&[0u8; 4]).unwrap(); // 故意只写 4/18 字节
        let mut eof = [0u8; 1];
        assert!(stream.read_exact(&mut eof).is_err());

        // 超大帧（> MAX_PAYLOAD_SIZE）必须被拒绝并断连，绝不 OOM 分配。
        let mut stream2 = UnixStream::connect(&path).unwrap();
        let bad = IpcHeader::new(CMD_KEY_EVENT, u32::MAX).to_bytes();
        stream2.write_all(&bad).unwrap();
        assert!(stream2.read_exact(&mut eof).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn uds_server_reports_bind_failure_synchronously() {
        let dir = std::env::temp_dir().join(format!("wind_uds_bindfail_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)
            .unwrap();
        // 把 socket_path 预先建成非空目录，使 remove_file 与 bind 必然失败
        let sock_dir = dir.join("bridge.sock");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&sock_dir)
            .unwrap();
        std::fs::write(sock_dir.join("keep"), b"x").unwrap();

        let handler: Arc<dyn MessageHandler> = Arc::new(EchoHandler::default());
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let p2 = sock_dir.clone();
        std::thread::spawn(move || run_uds_server_with_ready(p2, handler, 200, Some(tx)));
        let res = rx.recv().unwrap();
        assert!(res.is_err(), "bind 失败必须同步上报 Err");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
