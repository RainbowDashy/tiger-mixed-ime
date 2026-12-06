//! Cross-platform IPC transport (Unix domain socket on Unix, Named Pipe on Windows).

use std::io::{Read, Write};

use crate::framing::{read_frame, write_frame};
use crate::{IpcRequest, IpcResponse};

/// Default platform-specific IPC endpoint.
pub fn default_ipc_endpoint() -> String {
    #[cfg(windows)]
    {
        r"\\.\pipe\tiger-mixed-ime".to_string()
    }
    #[cfg(not(windows))]
    {
        if let Ok(dir) = std::env::var("XDG_RUNTIME_DIR") {
            if !dir.trim().is_empty() {
                return format!("{}/tiger-mixed-ime.sock", dir.trim_end_matches('/'));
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
    loop {
        match read_frame::<_, IpcRequest>(&mut reader) {
            Ok(Some(req)) => {
                let resp = handler(req);
                if write_frame(&mut writer, &resp).is_err() {
                    break;
                }
            }
            Ok(None) => break,
            Err(_) => break,
        }
    }
}

#[cfg(unix)]
mod imp {
    use std::io::{BufReader, BufWriter};
    use std::os::unix::fs::PermissionsExt;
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
            stream
                .set_read_timeout(Some(IO_TIMEOUT))
                .map_err(|e| format!("Failed to set IPC read timeout: {e}"))?;
            stream
                .set_write_timeout(Some(IO_TIMEOUT))
                .map_err(|e| format!("Failed to set IPC write timeout: {e}"))?;
            let write_stream = stream
                .try_clone()
                .map_err(|e| format!("Failed to clone IPC socket stream: {e}"))?;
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
            match read_frame::<_, IpcResponse>(&mut self.reader)? {
                Some(resp) => Ok(resp),
                None => Err("IPC server closed connection before sending response".to_string()),
            }
        }
    }

    pub struct IpcServer {
        listener: UnixListener,
        endpoint: PathBuf,
    }

    impl IpcServer {
        pub fn bind(endpoint: &str) -> Result<Self, String> {
            let path = Path::new(endpoint);
            if path.symlink_metadata().is_ok() {
                if UnixStream::connect(path).is_ok() {
                    return Err(format!("IPC endpoint is already active: {endpoint}"));
                }
                std::fs::remove_file(path)
                    .map_err(|e| format!("Failed to remove stale IPC socket {endpoint}: {e}"))?;
            }

            let listener = UnixListener::bind(path)
                .map_err(|e| format!("Failed to bind IPC socket {endpoint}: {e}"))?;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
                .map_err(|e| format!("Failed to set 0600 permissions on {endpoint}: {e}"))?;

            Ok(Self {
                listener,
                endpoint: path.to_path_buf(),
            })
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
                        std::thread::spawn(move || {
                            let reader = BufReader::new(&stream);
                            let writer = BufWriter::new(&stream);
                            serve_connection(reader, writer, handler.as_ref());
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(format!("IPC accept error: {e}")),
                }
            }
            Ok(())
        }
    }

    impl Drop for IpcServer {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.endpoint);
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
    use windows_sys::Win32::Storage::FileSystem::PIPE_ACCESS_DUPLEX;
    use windows_sys::Win32::System::Pipes::{
        ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, WaitNamedPipeW,
        PIPE_READMODE_BYTE, PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES, PIPE_WAIT,
    };

    use super::{default_ipc_endpoint, serve_connection};
    use crate::framing::{read_frame, write_frame};
    use crate::{IpcRequest, IpcResponse};

    const PIPE_BUFFER_SIZE: u32 = 64 * 1024;

    fn to_wide_null(s: &str) -> Vec<u16> {
        OsStr::new(s)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    struct SendHandle(HANDLE);

    // SAFETY: Windows pipe HANDLEs can be transferred across threads safely when
    // ownership is uniquely held by this wrapper.
    unsafe impl Send for SendHandle {}

    /// SDDL granting Named Pipe access to SYSTEM, Administrators, Interactive Users,
    /// ALL APPLICATION PACKAGES (`S-1-15-2-1`, UWP / Win11 Notepad / Windows Search),
    /// and ALL RESTRICTED APPLICATION PACKAGES (`S-1-15-2-2`, LPAC browsers), plus a
    /// Low Mandatory Integrity Label (`LW`) so AppContainer clients are not blocked by MIC.
    const PIPE_SDDL_FULL: &str =
        "D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;IU)(A;;GRGW;;;S-1-15-2-1)(A;;GRGW;;;S-1-15-2-2)S:(ML;;NW;;;LW)";

    /// Fallback SDDL for older Windows builds without `S-1-15-2-2`.
    const PIPE_SDDL_FALLBACK: &str =
        "D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;IU)(A;;GRGW;;;S-1-15-2-1)S:(ML;;NW;;;LW)";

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
                unsafe {
                    LocalFree(self.0);
                }
            }
        }
    }

    fn create_pipe_instance(wide_name: &[u16]) -> Result<SendHandle, String> {
        let sd_guard = PipeSecurityDescriptor::build_for_appcontainer();
        let sa = sd_guard.as_ref().map(|sd| SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: sd.0,
            bInheritHandle: FALSE,
        });
        let sa_ptr = sa
            .as_ref()
            .map(|attrs| attrs as *const SECURITY_ATTRIBUTES)
            .unwrap_or(std::ptr::null());

        let handle = unsafe {
            CreateNamedPipeW(
                wide_name.as_ptr(),
                PIPE_ACCESS_DUPLEX,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
                PIPE_UNLIMITED_INSTANCES,
                PIPE_BUFFER_SIZE,
                PIPE_BUFFER_SIZE,
                0,
                sa_ptr,
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            let err = unsafe { GetLastError() };
            return Err(format!("CreateNamedPipeW failed with Win32 error {err}"));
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
                    Err(e) => {
                        if e.raw_os_error() == Some(ERROR_PIPE_BUSY as i32) && attempt < 3 {
                            unsafe {
                                let _ = WaitNamedPipeW(wide_name.as_ptr(), 50);
                            }
                            continue;
                        }
                        last_err = Some(e);
                        break;
                    }
                }
            }
            let file = match opened {
                Some(f) => f,
                None => {
                    let e = last_err.expect("open error recorded");
                    return Err(format!("Failed to connect to named pipe {endpoint}: {e}"));
                }
            };
            let write_file = file
                .try_clone()
                .map_err(|e| format!("Failed to clone named pipe handle: {e}"))?;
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
            match read_frame::<_, IpcResponse>(&mut self.reader)? {
                Some(resp) => Ok(resp),
                None => Err("IPC server closed pipe before sending response".to_string()),
            }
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
            let initial = create_pipe_instance(&wide_name)?;
            Ok(Self {
                wide_name,
                initial_handle: Mutex::new(Some(initial)),
            })
        }

        pub fn serve_forever<F>(&self, handler: F) -> Result<(), String>
        where
            F: Fn(IpcRequest) -> IpcResponse + Send + Sync + 'static,
        {
            let handler = Arc::new(handler);
            loop {
                let pipe = {
                    let mut guard = self
                        .initial_handle
                        .lock()
                        .map_err(|_| "IPC server lock poisoned".to_string())?;
                    guard.take()
                };
                let pipe = match pipe {
                    Some(h) => h,
                    None => create_pipe_instance(&self.wide_name)?,
                };

                let connected = unsafe { ConnectNamedPipe(pipe.0, std::ptr::null_mut()) };
                if connected == 0 {
                    let err = unsafe { GetLastError() };
                    if err != ERROR_PIPE_CONNECTED {
                        unsafe {
                            CloseHandle(pipe.0);
                        }
                        return Err(format!("ConnectNamedPipe failed with Win32 error {err}"));
                    }
                }

                // SAFETY: `pipe.0` is a valid, uniquely owned connected named pipe HANDLE.
                let file = unsafe { File::from_raw_handle(pipe.0 as RawHandle) };
                let handler = Arc::clone(&handler);
                std::thread::spawn(move || {
                    {
                        let reader = BufReader::new(&file);
                        let writer = BufWriter::new(&file);
                        serve_connection(reader, writer, handler.as_ref());
                    }
                    unsafe {
                        DisconnectNamedPipe(file.as_raw_handle() as HANDLE);
                    }
                    drop(file);
                });
            }
        }
    }

    impl Drop for IpcServer {
        fn drop(&mut self) {
            if let Ok(mut guard) = self.initial_handle.lock() {
                if let Some(handle) = guard.take() {
                    unsafe {
                        CloseHandle(handle.0);
                    }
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
        let pid = std::process::id();
        std::env::temp_dir()
            .join(format!("tiger-ipc-test-{label}-{pid}-{id}.sock"))
            .to_string_lossy()
            .into_owned()
    }

    #[test]
    fn unix_server_sets_0600_permissions_and_cleans_up_on_drop() {
        let endpoint = temp_socket_path("perms");
        {
            let _server = IpcServer::bind(&endpoint).expect("bind server");
            let meta = std::fs::metadata(&endpoint).expect("socket metadata");
            let mode = meta.permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "socket permissions must be 0600");
        }
        assert!(
            !std::path::Path::new(&endpoint).exists(),
            "socket file should be removed on Drop"
        );
    }

    #[test]
    fn unix_server_replaces_stale_socket_and_rejects_active_socket() {
        let endpoint = temp_socket_path("stale");
        // Create a stale file at the socket path.
        std::fs::write(&endpoint, b"stale").expect("write stale file");

        let server = IpcServer::bind(&endpoint).expect("bind should remove stale path");

        // Binding a second server while the first is active must fail.
        let err = IpcServer::bind(&endpoint).err().expect("active bind must fail");
        assert!(err.contains("already active"), "got: {err}");

        drop(server);
        assert!(!std::path::Path::new(&endpoint).exists());
    }

    #[test]
    fn unix_client_server_round_trip_and_concurrent_clients() {
        let endpoint = temp_socket_path("roundtrip");
        let server = IpcServer::bind(&endpoint).expect("bind server");
        let next_session_id = Arc::new(AtomicU64::new(1));
        let next_session_id_srv = Arc::clone(&next_session_id);

        std::thread::spawn(move || {
            let _ = server.serve_forever(move |req| match req {
                IpcRequest::Ping => IpcResponse::Pong {
                    protocol_version: PROTOCOL_VERSION,
                    has_fivegram: true,
                    active_sessions: next_session_id_srv.load(Ordering::Relaxed) as usize - 1,
                },
                IpcRequest::CreateSession { .. } => {
                    let id = next_session_id_srv.fetch_add(1, Ordering::Relaxed);
                    IpcResponse::SessionCreated { session_id: id }
                }
                IpcRequest::DestroySession { .. } => IpcResponse::Ok,
                other => IpcResponse::Error {
                    message: format!("unsupported: {other:?}"),
                },
            });
        });

        // Single client, multiple sequential requests.
        let mut client = IpcClient::connect(&endpoint).expect("connect client");
        match client.call(&IpcRequest::Ping).expect("ping") {
            IpcResponse::Pong {
                protocol_version,
                has_fivegram,
                active_sessions,
            } => {
                assert_eq!(protocol_version, PROTOCOL_VERSION);
                assert!(has_fivegram);
                assert_eq!(active_sessions, 0);
            }
            other => panic!("expected Pong, got {other:?}"),
        }

        let created_id = match client
            .call(&IpcRequest::CreateSession {
                app_id: Some("test-app".to_string()),
                config: None,
            })
            .expect("create session")
        {
            IpcResponse::SessionCreated { session_id } => session_id,
            other => panic!("expected SessionCreated, got {other:?}"),
        };
        assert_eq!(created_id, 1);

        // Concurrent clients calling Ping + CreateSession in parallel.
        let mut handles = Vec::new();
        for i in 0..6 {
            let ep = endpoint.clone();
            handles.push(std::thread::spawn(move || {
                let mut c = IpcClient::connect(&ep).expect("concurrent connect");
                let pong = c.call(&IpcRequest::Ping).expect("concurrent ping");
                assert!(matches!(pong, IpcResponse::Pong { .. }));
                let created = c
                    .call(&IpcRequest::CreateSession {
                        app_id: Some(format!("worker-{i}")),
                        config: None,
                    })
                    .expect("concurrent create");
                match created {
                    IpcResponse::SessionCreated { session_id } => session_id,
                    other => panic!("expected SessionCreated, got {other:?}"),
                }
            }));
        }

        let mut ids: Vec<u64> = handles
            .into_iter()
            .map(|h| h.join().expect("worker join"))
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![2, 3, 4, 5, 6, 7]);

        // Clean up the socket file left by the detached server thread.
        let _ = std::fs::remove_file(&endpoint);
    }
}
