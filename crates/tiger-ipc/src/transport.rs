//! Cross-platform IPC transport (Unix domain socket on Unix, Named Pipe on Windows).

use std::io::{Read, Write};

use crate::framing::{read_frame, write_frame};
use crate::{IpcRequest, IpcResponse};

pub fn default_ipc_endpoint() -> String {
    #[cfg(windows)]
    {
        r"\\.\pipe\tiger-mixed-ime".to_string()
    }
    #[cfg(not(windows))]
    {
        if let Ok(dir) = std::env::var("XDG_RUNTIME_DIR") {
            let trimmed = dir.trim();
            if !trimmed.is_empty() {
                return format!("{}/tiger-mixed-ime.sock", trimmed.trim_end_matches('/'));
            }
        }
        "/tmp/tiger-mixed-ime.sock".to_string()
    }
}

fn serve_connection<R, W, F>(mut reader: R, mut writer: W, handler: &F)
where
    R: Read,
    W: Write,
    F: Fn(IpcRequest) -> IpcResponse,
{
    while let Ok(Some(req)) = read_frame::<_, IpcRequest>(&mut reader) {
        if write_frame(&mut writer, &handler(req)).is_err() {
            break;
        }
    }
}

#[cfg(unix)]
mod imp {
    use std::io::{BufReader, BufWriter, ErrorKind};
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Duration;

    use super::{default_ipc_endpoint, serve_connection};
    use crate::framing::{read_frame, write_frame};
    use crate::{IpcRequest, IpcResponse};

    const IO_TIMEOUT: Duration = Duration::from_secs(5);

    pub struct IpcClient {
        reader: BufReader<UnixStream>,
        writer: BufWriter<UnixStream>,
    }

    impl IpcClient {
        pub fn connect(endpoint: &str) -> Result<Self, String> {
            let stream = UnixStream::connect(endpoint)
                .map_err(|e| format!("Failed to connect to IPC socket {endpoint}: {e}"))?;
            stream.set_read_timeout(Some(IO_TIMEOUT)).map_err(|e| format!("IPC read timeout: {e}"))?;
            stream.set_write_timeout(Some(IO_TIMEOUT)).map_err(|e| format!("IPC write timeout: {e}"))?;
            let write_stream = stream.try_clone().map_err(|e| format!("IPC stream clone: {e}"))?;
            Ok(Self {
                reader: BufReader::new(stream),
                writer: BufWriter::new(write_stream),
            })
        }

        pub fn connect_default() -> Result<Self, String> {
            Self::connect(&default_ipc_endpoint())
        }

        pub fn call(&mut self, req: &IpcRequest) -> Result<IpcResponse, String> {
            write_frame(&mut self.writer, req)?;
            read_frame::<_, IpcResponse>(&mut self.reader)?
                .ok_or_else(|| "IPC server closed connection before sending response".to_string())
        }
    }

    pub struct IpcServer {
        listener: UnixListener,
        endpoint: PathBuf,
    }

    impl IpcServer {
        pub fn bind(endpoint: &str) -> Result<Self, String> {
            let path = Path::new(endpoint);
            match std::fs::symlink_metadata(path) {
                Ok(meta) => {
                    if !meta.file_type().is_socket() {
                        return Err(format!(
                            "Refusing to remove non-socket file at IPC endpoint: {endpoint}"
                        ));
                    }
                    if UnixStream::connect(path).is_ok() {
                        return Err(format!("IPC endpoint is already active: {endpoint}"));
                    }
                    std::fs::remove_file(path)
                        .map_err(|e| format!("Failed to remove stale IPC socket {endpoint}: {e}"))?;
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(format!("Failed to inspect IPC endpoint {endpoint}: {e}")),
            }
            let listener = UnixListener::bind(path)
                .map_err(|e| format!("Failed to bind IPC socket {endpoint}: {e}"))?;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
                .map_err(|e| format!("Failed to set 0600 permissions on {endpoint}: {e}"))?;
            Ok(Self { listener, endpoint: path.to_path_buf() })
        }

        pub fn serve_forever<F>(&self, handler: F) -> Result<(), String>
        where
            F: Fn(IpcRequest) -> IpcResponse + Send + Sync + 'static,
        {
            let handler = Arc::new(handler);
            for incoming in self.listener.incoming() {
                match incoming {
                    Ok(stream) => {
                        let handler = Arc::clone(&handler);
                        if let Err(err) = std::thread::Builder::new()
                            .name("tiger-ipc-conn".to_string())
                            .spawn(move || {
                                serve_connection(
                                    BufReader::new(&stream),
                                    BufWriter::new(&stream),
                                    handler.as_ref(),
                                );
                            })
                        {
                            eprintln!("[tiger-ipc] Failed to spawn IPC connection thread: {err}");
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) => return Err(format!("IPC accept error: {e}")),
                }
            }
            Ok(())
        }
    }

    impl Drop for IpcServer {
        fn drop(&mut self) {
            if std::fs::symlink_metadata(&self.endpoint).is_ok_and(|m| m.file_type().is_socket()) {
                let _ = std::fs::remove_file(&self.endpoint);
            }
        }
    }
}

#[cfg(windows)]
mod imp {
    use std::ffi::OsStr;
    use std::fs::{File, OpenOptions};
    use std::io::{BufReader, BufWriter};
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, RawHandle};
    use std::sync::{Arc, Mutex};

    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, LocalFree, ERROR_PIPE_BUSY, ERROR_PIPE_CONNECTED, FALSE, HANDLE,
        INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::Security::Authorization::{
        ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
    };
    use windows_sys::Win32::Security::{PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES};
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_FIRST_PIPE_INSTANCE, PIPE_ACCESS_DUPLEX,
    };
    use windows_sys::Win32::System::Pipes::{
        ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, WaitNamedPipeW,
        PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES,
        PIPE_WAIT,
    };

    use super::{default_ipc_endpoint, serve_connection};
    use crate::framing::{read_frame, write_frame};
    use crate::{IpcRequest, IpcResponse};

    const PIPE_BUFFER_SIZE: u32 = 64 * 1024;
    /// Grants Named Pipe access to SYSTEM, Admins, Interactive Users, AppContainer (`S-1-15-2-1`),
    /// and LPAC (`S-1-15-2-2`) with Low Mandatory Integrity Label (`LW`).
    const PIPE_SDDL_FULL: &str =
        "D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;IU)(A;;GRGW;;;S-1-15-2-1)(A;;GRGW;;;S-1-15-2-2)S:(ML;;NW;;;LW)";
    const PIPE_SDDL_FALLBACK: &str =
        "D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;IU)(A;;GRGW;;;S-1-15-2-1)S:(ML;;NW;;;LW)";

    fn to_wide_null(s: &str) -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
    }

    struct SendHandle(HANDLE);
    // SAFETY: Pipe HANDLE ownership is uniquely held by `SendHandle`.
    unsafe impl Send for SendHandle {}

    struct PipeSecurityDescriptor(PSECURITY_DESCRIPTOR);

    impl PipeSecurityDescriptor {
        fn build_for_appcontainer() -> Option<Self> {
            for sddl in [PIPE_SDDL_FULL, PIPE_SDDL_FALLBACK] {
                let wide = to_wide_null(sddl);
                let mut sd: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
                let ok = unsafe {
                    ConvertStringSecurityDescriptorToSecurityDescriptorW(
                        wide.as_ptr(),
                        SDDL_REVISION_1,
                        &mut sd,
                        std::ptr::null_mut(),
                    )
                };
                if ok != FALSE && !sd.is_null() {
                    return Some(Self(sd));
                }
            }
            None
        }
    }

    impl Drop for PipeSecurityDescriptor {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { LocalFree(self.0); }
            }
        }
    }

    fn create_pipe_instance(wide_name: &[u16], first_instance: bool) -> Result<SendHandle, String> {
        let sd_guard = PipeSecurityDescriptor::build_for_appcontainer();
        let sa = sd_guard.as_ref().map(|sd| SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: sd.0,
            bInheritHandle: FALSE,
        });
        let sa_ptr = sa.as_ref().map_or(std::ptr::null(), |a| a as *const SECURITY_ATTRIBUTES);
        let open_mode = if first_instance {
            PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE
        } else {
            PIPE_ACCESS_DUPLEX
        };
        let pipe_mode = PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS;
        let handle = unsafe {
            CreateNamedPipeW(
                wide_name.as_ptr(),
                open_mode,
                pipe_mode,
                PIPE_UNLIMITED_INSTANCES,
                PIPE_BUFFER_SIZE,
                PIPE_BUFFER_SIZE,
                0,
                sa_ptr,
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            return Err(format!("CreateNamedPipeW failed with Win32 error {}", unsafe { GetLastError() }));
        }
        Ok(SendHandle(handle))
    }

    pub struct IpcClient {
        reader: BufReader<File>,
        writer: BufWriter<File>,
    }

    impl IpcClient {
        pub fn connect(endpoint: &str) -> Result<Self, String> {
            let wide_name = to_wide_null(endpoint);
            let mut last_err = None;
            let mut opened = None;
            for attempt in 0..4 {
                match OpenOptions::new().read(true).write(true).open(endpoint) {
                    Ok(file) => {
                        opened = Some(file);
                        break;
                    }
                    Err(e) if e.raw_os_error() == Some(ERROR_PIPE_BUSY as i32) && attempt < 3 => {
                        unsafe { let _ = WaitNamedPipeW(wide_name.as_ptr(), 50); }
                    }
                    Err(e) => {
                        last_err = Some(e);
                        break;
                    }
                }
            }
            let file = opened.ok_or_else(|| {
                format!("Failed to connect to named pipe {endpoint}: {}", last_err.expect("open err"))
            })?;
            let write_file = file.try_clone().map_err(|e| format!("Failed to clone pipe handle: {e}"))?;
            Ok(Self {
                reader: BufReader::new(file),
                writer: BufWriter::new(write_file),
            })
        }

        pub fn connect_default() -> Result<Self, String> {
            Self::connect(&default_ipc_endpoint())
        }

        pub fn call(&mut self, req: &IpcRequest) -> Result<IpcResponse, String> {
            write_frame(&mut self.writer, req)?;
            read_frame::<_, IpcResponse>(&mut self.reader)?
                .ok_or_else(|| "IPC server closed pipe before sending response".to_string())
        }
    }

    pub struct IpcServer {
        wide_name: Vec<u16>,
        initial_handle: Mutex<Option<SendHandle>>,
    }

    impl IpcServer {
        pub fn bind(endpoint: &str) -> Result<Self, String> {
            if endpoint.trim().is_empty() {
                return Err("IPC pipe endpoint must not be empty".to_string());
            }
            let wide_name = to_wide_null(endpoint);
            let initial = create_pipe_instance(&wide_name, true)?;
            Ok(Self { wide_name, initial_handle: Mutex::new(Some(initial)) })
        }

        pub fn serve_forever<F>(&self, handler: F) -> Result<(), String>
        where
            F: Fn(IpcRequest) -> IpcResponse + Send + Sync + 'static,
        {
            let handler = Arc::new(handler);
            loop {
                let pipe = self
                    .initial_handle
                    .lock()
                    .map_err(|_| "IPC server lock poisoned".to_string())?
                    .take();
                let pipe = match pipe {
                    Some(h) => h,
                    None => create_pipe_instance(&self.wide_name, false)?,
                };
                if unsafe { ConnectNamedPipe(pipe.0, std::ptr::null_mut()) } == 0 {
                    let err = unsafe { GetLastError() };
                    if err != ERROR_PIPE_CONNECTED {
                        unsafe { CloseHandle(pipe.0); }
                        return Err(format!("ConnectNamedPipe failed with Win32 error {err}"));
                    }
                }
                // SAFETY: `pipe.0` is a valid, uniquely owned connected named pipe HANDLE.
                let file = unsafe { File::from_raw_handle(pipe.0 as RawHandle) };
                let handler = Arc::clone(&handler);
                if let Err(err) = std::thread::Builder::new()
                    .name("tiger-ipc-conn".to_string())
                    .spawn(move || {
                        serve_connection(BufReader::new(&file), BufWriter::new(&file), handler.as_ref());
                        unsafe { DisconnectNamedPipe(file.as_raw_handle() as HANDLE); }
                    })
                {
                    eprintln!("[tiger-ipc] Failed to spawn IPC connection thread: {err}");
                }
            }
        }
    }

    impl Drop for IpcServer {
        fn drop(&mut self) {
            if let Ok(mut guard) = self.initial_handle.lock() {
                if let Some(handle) = guard.take() {
                    unsafe { CloseHandle(handle.0); }
                }
            }
        }
    }
}

pub use imp::{IpcClient, IpcServer};

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::PROTOCOL_VERSION;
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    fn temp_socket_path(label: &str) -> String {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir()
            .join(format!("tiger-ipc-test-{label}-{}-{id}.sock", std::process::id()))
            .to_string_lossy()
            .into_owned()
    }

    #[test]
    fn unix_server_sets_0600_permissions_and_cleans_up_on_drop() {
        let endpoint = temp_socket_path("perms");
        {
            let _server = IpcServer::bind(&endpoint).expect("bind server");
            let mode = std::fs::metadata(&endpoint).expect("socket metadata").permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        assert!(!std::path::Path::new(&endpoint).exists());
    }

    #[test]
    fn unix_server_replaces_stale_socket_rejects_active_and_preserves_non_sockets() {
        let reg_file = temp_socket_path("regular");
        std::fs::write(&reg_file, b"keep-me").expect("write regular file");
        let reg_err = IpcServer::bind(&reg_file).err().expect("non-socket regular file must fail");
        assert!(reg_err.contains("non-socket"), "got: {reg_err}");
        assert_eq!(std::fs::read(&reg_file).expect("regular file preserved"), b"keep-me");
        let _ = std::fs::remove_file(&reg_file);

        let sym_target = temp_socket_path("sym-target");
        let sym_path = temp_socket_path("symlink");
        std::fs::write(&sym_target, b"target").expect("write target");
        std::os::unix::fs::symlink(&sym_target, &sym_path).expect("create symlink");
        let sym_err = IpcServer::bind(&sym_path).err().expect("symlink must fail");
        assert!(sym_err.contains("non-socket"), "got: {sym_err}");
        assert!(std::path::Path::new(&sym_path).symlink_metadata().is_ok());
        assert_eq!(std::fs::read(&sym_target).expect("symlink target preserved"), b"target");
        let _ = std::fs::remove_file(&sym_path);
        let _ = std::fs::remove_file(&sym_target);

        let endpoint = temp_socket_path("stale");
        {
            // Dropping a raw UnixListener leaves a stale socket node on disk.
            let _stale_listener =
                std::os::unix::net::UnixListener::bind(&endpoint).expect("create raw socket");
        }
        assert!(std::path::Path::new(&endpoint).symlink_metadata().is_ok());
        let server = IpcServer::bind(&endpoint).expect("bind should replace stale socket");
        let err = IpcServer::bind(&endpoint).err().expect("active bind must fail");
        assert!(err.contains("already active"), "got: {err}");
        drop(server);
        assert!(!std::path::Path::new(&endpoint).exists());
    }

    #[test]
    fn unix_client_server_round_trip_and_concurrent_clients() {
        let endpoint = temp_socket_path("roundtrip");
        let server = IpcServer::bind(&endpoint).expect("bind server");
        let next_id = Arc::new(AtomicU64::new(1));
        let next_id_srv = Arc::clone(&next_id);

        std::thread::spawn(move || {
            let _ = server.serve_forever(move |req| match req {
                IpcRequest::Ping => IpcResponse::Pong {
                    protocol_version: PROTOCOL_VERSION,
                    has_fivegram: true,
                    active_sessions: next_id_srv.load(Ordering::Relaxed) as usize - 1,
                },
                IpcRequest::CreateSession { .. } => IpcResponse::SessionCreated {
                    session_id: next_id_srv.fetch_add(1, Ordering::Relaxed),
                },
                IpcRequest::DestroySession { .. } => IpcResponse::Ok,
                other => IpcResponse::Error { message: format!("unsupported: {other:?}") },
            });
        });

        let mut client = IpcClient::connect(&endpoint).expect("connect client");
        match client.call(&IpcRequest::Ping).expect("ping") {
            IpcResponse::Pong { protocol_version, has_fivegram, active_sessions } => {
                assert_eq!(protocol_version, PROTOCOL_VERSION);
                assert!(has_fivegram);
                assert_eq!(active_sessions, 0);
            }
            other => panic!("expected Pong, got {other:?}"),
        }
        match client.call(&IpcRequest::CreateSession { config: None }).expect("create session") {
            IpcResponse::SessionCreated { session_id } => assert_eq!(session_id, 1),
            other => panic!("expected SessionCreated, got {other:?}"),
        }

        let handles: Vec<_> = (0..6)
            .map(|_| {
                let ep = endpoint.clone();
                std::thread::spawn(move || {
                    let mut c = IpcClient::connect(&ep).expect("concurrent connect");
                    assert!(matches!(c.call(&IpcRequest::Ping).unwrap(), IpcResponse::Pong { .. }));
                    match c.call(&IpcRequest::CreateSession { config: None }).unwrap() {
                        IpcResponse::SessionCreated { session_id } => session_id,
                        other => panic!("expected SessionCreated, got {other:?}"),
                    }
                })
            })
            .collect();
        let mut ids: Vec<u64> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![2, 3, 4, 5, 6, 7]);
        let _ = std::fs::remove_file(&endpoint);
    }
}
