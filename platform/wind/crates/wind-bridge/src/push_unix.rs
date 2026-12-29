//! UDS 推送服务器（macOS / Linux）
//!
//! Modified 2026-12-14 for tiger-mixed-ime: add synchronous bind startup notification,
//! 0700 parent DirBuilder + checked 0600 socket permissions, fail-closed peer UID check on
//! all Unix targets, `MAX_UDS_CLIENTS` concurrent connection cap, and `write_timeout_ms` wiring.
//!
//! 与 Go `internal/bridge/server_push_darwin.go` 对齐：连接即发 SERVICE_READY，
//! 服务端发号登记客户端，writer 线程经 mpsc 把帧写回。

use crate::push::{ClientConnectedHook, PushClient, claim_connected_hook};
use crate::server_unix::MAX_UDS_CLIENTS;
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tracing::{debug, info, warn};
use wind_ipc::protocol::*;

/// 服务端自生成的 push 客户端 token（仅用于 clients 列表去重）。
/// darwin/Linux UDS push 协议不做 token 握手（见 handle_push_conn 说明），故由服务端发号。
static NEXT_PUSH_TOKEN: AtomicU64 = AtomicU64::new(1);

struct PushConnGuard(Arc<AtomicUsize>);

impl Drop for PushConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
pub(crate) fn run_uds_push_server(
    socket_path: PathBuf,
    clients: Arc<Mutex<Vec<PushClient>>>,
    hook: Arc<Mutex<Option<ClientConnectedHook>>>,
) {
    run_uds_push_server_with_ready(socket_path, clients, hook, 30_000, None);
}

pub(crate) fn run_uds_push_server_with_ready(
    socket_path: PathBuf,
    clients: Arc<Mutex<Vec<PushClient>>>,
    hook: Arc<Mutex<Option<ClientConnectedHook>>>,
    write_timeout_ms: u64,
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
                let msg = format!("create push socket parent {:?} failed: {e}", parent);
                warn!("{msg}");
                if let Some(tx) = ready_tx {
                    let _ = tx.send(Err(msg));
                }
                return;
            }
        }
    }
    let _ = std::fs::remove_file(&socket_path);
    let listener = match UnixListener::bind(&socket_path) {
        Ok(l) => l,
        Err(e) => {
            let msg = format!("bind push {:?} failed: {e}", socket_path);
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
    info!("Push UDS listening on {:?}", socket_path);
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
                        "Push UDS client limit ({MAX_UDS_CLIENTS}) reached; dropping connection"
                    );
                    drop(s);
                    continue;
                }
                let guard = PushConnGuard(active_clients.clone());
                let clients = clients.clone();
                let hook = hook.clone();
                if let Err(e) = std::thread::Builder::new()
                    .name("push-conn".into())
                    .spawn(move || {
                        let _guard = guard;
                        handle_push_conn(s, clients, hook, write_timeout_ms);
                    })
                {
                    warn!("spawn push-conn failed: {e}");
                }
            }
            Err(e) => warn!("push accept failed: {}", e),
        }
    }
}

fn handle_push_conn(
    mut stream: UnixStream,
    clients: Arc<Mutex<Vec<PushClient>>>,
    hook: Arc<Mutex<Option<ClientConnectedHook>>>,
    write_timeout_ms: u64,
) {
    // 推送里有上屏文本、按键合成、候选内容：只推给本用户的进程。
    if !crate::endpoint::peer_is_current_user(&stream) {
        warn!("push client 不是本用户的进程，拒绝");
        return;
    }
    crate::server_unix::set_nosigpipe(&stream);
    if write_timeout_ms > 0
        && let Err(e) = stream.set_write_timeout(Some(Duration::from_millis(write_timeout_ms)))
    {
        warn!("push set_write_timeout failed: {e}");
        return;
    }

    // 1. 发 SERVICE_READY
    let ready = IpcHeader::new(CMD_SERVICE_READY, 0).to_bytes();
    if stream.write_all(&ready).is_err() {
        return;
    }
    // 2. accept 即注册（UDS push 协议：服务端只写、客户端只读，不做 token 握手）。
    let token = NEXT_PUSH_TOKEN.fetch_add(1, Ordering::Relaxed);
    info!("Push client registered (token=0x{:016X})", token);
    // 3. 注册
    let (tx, rx) = crate::push::push_ack_channel();
    {
        let mut c = clients.lock().unwrap();
        c.push(PushClient {
            token,
            tx,
            hooked: false,
            ready_sent: true,
        });
    }
    // 3b. connected_hook：只有 Linux addon 形态注册（渲染端补推可见的工具栏 / 软键盘），macOS 不挂。
    {
        let guard = hook.lock().unwrap();
        if let Some(h) = guard.as_ref()
            && claim_connected_hook(&clients, token)
        {
            h(token);
        }
    }
    // 4. writer loop
    let mut writer = stream;
    while let Ok(msg) = rx.recv() {
        let ok = writer.write_all(&msg.data).is_ok();
        if let Some(ack) = msg.ack {
            let _ = ack.try_send(ok);
        }
        if !ok {
            break;
        }
    }
    drop(rx);
    drop(writer);
    let mut c = clients.lock().unwrap();
    c.retain(|x| x.token != token);
    debug!("Push client 0x{:016X} disconnected", token);
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::push::{PushConfig, PushServer};
    use std::io::Read;
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use wind_ipc::protocol::{CMD_SERVICE_READY, CMD_STATE_PUSH, IpcHeader};

    #[test]
    fn uds_push_fanout_delivers_to_client() {
        let dir = std::env::temp_dir().join(format!("wind_push_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("bridge_push.sock");
        let server = Arc::new(PushServer::new(PushConfig {
            suffix: String::new(),
            write_timeout_ms: 1000,
        }));
        let clients = server.clients_for_test();
        let hook = server.connected_hook_for_test();
        let p2 = path.clone();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::spawn(move || {
            run_uds_push_server_with_ready(p2, clients, hook, 1000, Some(tx))
        });
        rx.recv().unwrap().expect("bind push socket synchronously");

        let dir_mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
        let sock_mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(sock_mode, 0o600);

        let mut stream = UnixStream::connect(&path).expect("connect push");

        // 读 SERVICE_READY（服务端连接即发）
        let mut ready = [0u8; 8];
        stream.read_exact(&mut ready).unwrap();
        let cmd_ready = IpcHeader::from_bytes(&ready).command;
        assert_eq!(cmd_ready, CMD_SERVICE_READY);

        for _ in 0..100 {
            if server.client_count() == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        // 服务端 fanout 一帧
        let msg = IpcHeader::new(CMD_STATE_PUSH, 0).to_bytes().to_vec();
        server.push_to_active(&msg);

        let mut got = [0u8; 8];
        stream.read_exact(&mut got).unwrap();
        let cmd_got = IpcHeader::from_bytes(&got).command;
        assert_eq!(cmd_got, CMD_STATE_PUSH);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn uds_push_connection_fires_connected_hook_once() {
        use std::sync::Mutex;
        let dir = std::env::temp_dir().join(format!("wind_push_hook_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("bridge_push.sock");
        let server = Arc::new(PushServer::new(PushConfig {
            suffix: String::new(),
            write_timeout_ms: 1000,
        }));
        let fired = Arc::new(Mutex::new(Vec::<u64>::new()));
        let clients = server.clients_for_test();
        let hook = server.connected_hook_for_test();
        let p2 = path.clone();
        std::thread::spawn(move || run_uds_push_server(p2, clients, hook));

        let connect = || {
            for _ in 0..100 {
                if let Ok(mut s) = UnixStream::connect(&path) {
                    let mut ready = [0u8; 8];
                    s.read_exact(&mut ready).unwrap();
                    return s;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("connect push");
        };
        let wait_registered = |n: usize| {
            for _ in 0..100 {
                if server.clients_for_test().lock().unwrap().len() == n {
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("push 客户端没有注册");
        };

        // 先连后挂 hook：注册时补跑一次。
        let _a = connect();
        wait_registered(1);
        let f = fired.clone();
        server.set_client_connected_hook(Box::new(move |t| f.lock().unwrap().push(t)));
        assert_eq!(fired.lock().unwrap().len(), 1, "hook 注册时补跑早到的连接");

        // 再连一条：连上即触发，前一条不再重复。
        let _b = connect();
        wait_registered(2);
        for _ in 0..100 {
            if fired.lock().unwrap().len() >= 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let got = fired.lock().unwrap().clone();
        assert_eq!(got.len(), 2, "每条连接各一次：{got:?}");
        assert_ne!(got[0], got[1]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn uds_try_push_frame_returns_false_after_peer_closes_before_writer_notices() {
        use crate::host_render_sink::HostRenderSink;

        let dir = std::env::temp_dir().join(format!(
            "wind_push_closed_ack_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("bridge_push.sock");
        let server = Arc::new(PushServer::new(PushConfig {
            suffix: String::new(),
            write_timeout_ms: 1000,
        }));
        let clients = server.clients_for_test();
        let hook = server.connected_hook_for_test();
        let p2 = path.clone();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::spawn(move || {
            run_uds_push_server_with_ready(p2, clients, hook, 1000, Some(tx))
        });
        rx.recv().unwrap().expect("bind push socket synchronously");

        let mut stream = UnixStream::connect(&path).expect("connect push");
        let mut ready = [0u8; 8];
        stream.read_exact(&mut ready).unwrap();
        for _ in 0..100 {
            if server.client_count() == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(server.client_count(), 1);

        // Connected peer receives frame and returns `true`.
        let msg1 = IpcHeader::new(CMD_STATE_PUSH, 0).to_bytes().to_vec();
        assert!(
            server.try_push_frame(&msg1),
            "live UDS client must confirm delivery"
        );
        let mut got = [0u8; 8];
        stream.read_exact(&mut got).unwrap();
        let got_cmd = IpcHeader::from_bytes(&got).command;
        assert_eq!(got_cmd, CMD_STATE_PUSH);

        // Close peer socket while server writer is idle in `rx.recv()` (client is STILL in table!).
        drop(stream);
        assert_eq!(
            server.client_count(),
            1,
            "writer thread is still idle and has not yet detected peer closure"
        );

        // `try_push_frame` must await real socket write confirmation, discover EPIPE, and return false.
        let msg2 = IpcHeader::new(CMD_STATE_PUSH, 0).to_bytes().to_vec();
        assert!(
            !server.try_push_frame(&msg2),
            "disconnected UDS client must NEVER confirm frame delivery"
        );
        for _ in 0..100 {
            if server.client_count() == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(server.client_count(), 0, "dead UDS client must be pruned");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
