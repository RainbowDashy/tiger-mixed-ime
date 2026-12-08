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
    use std::fs::File;
    use std::io::{self, BufReader, BufWriter, Read, Write};
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, RawHandle};
    use std::sync::{Arc, Mutex};

    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, LocalFree, ERROR_BROKEN_PIPE, ERROR_IO_PENDING,
        ERROR_PIPE_BUSY, ERROR_PIPE_CONNECTED, FALSE, GENERIC_READ, GENERIC_WRITE, HANDLE,
        INVALID_HANDLE_VALUE, TRUE, WAIT_OBJECT_0,
    };
    use windows_sys::Win32::Security::Authorization::{
        ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
    };
    use windows_sys::Win32::Security::{PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, ReadFile, WriteFile, FILE_FLAG_FIRST_PIPE_INSTANCE, FILE_FLAG_OVERLAPPED,
        OPEN_EXISTING, PIPE_ACCESS_DUPLEX,
    };
    use windows_sys::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
    use windows_sys::Win32::System::Pipes::{
        ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, WaitNamedPipeW,
        PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES,
        PIPE_WAIT,
    };
    use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject};

    use super::{default_ipc_endpoint, serve_connection};
    use crate::framing::{read_frame, write_frame};
    use crate::{IpcRequest, IpcResponse};

    const PIPE_BUFFER_SIZE: u32 = 64 * 1024;
    /// Per-operation overlapped I/O timeout so a stalled daemon cannot freeze host UI threads.
    const CLIENT_IO_TIMEOUT_MS: u32 = 250;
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

    struct OverlappedPipe {
        handle: HANDLE,
        event: HANDLE,
        timeout_ms: u32,
    }

    // SAFETY: `handle` and `event` are uniquely owned by `OverlappedPipe` and only used under `&mut self`.
    unsafe impl Send for OverlappedPipe {}

    impl OverlappedPipe {
        fn new(handle: HANDLE, timeout_ms: u32) -> Result<Self, String> {
            let event = unsafe { CreateEventW(std::ptr::null(), TRUE, FALSE, std::ptr::null()) };
            if event.is_null() {
                let err = unsafe { GetLastError() };
                unsafe { let _ = CloseHandle(handle); }
                return Err(format!("CreateEventW failed with Win32 error {err}"));
            }
            Ok(Self { handle, event, timeout_ms })
        }

        fn wait_overlapped(&self, ov: &mut OVERLAPPED) -> io::Result<usize> {
            let wait = unsafe { WaitForSingleObject(self.event, self.timeout_ms) };
            if wait == WAIT_OBJECT_0 {
                let mut transferred = 0u32;
                let ok = unsafe { GetOverlappedResult(self.handle, ov, &mut transferred, FALSE) };
                if ok == FALSE {
                    let err = unsafe { GetLastError() };
                    if err == ERROR_BROKEN_PIPE {
                        return Ok(0);
                    }
                    return Err(io::Error::from_raw_os_error(err as i32));
                }
                return Ok(transferred as usize);
            }
            // Cancel and wait for the IRP to finish before stack-allocated `ov` and caller's buffer drop.
            unsafe {
                let _ = CancelIoEx(self.handle, ov);
                let mut transferred = 0u32;
                let _ = GetOverlappedResult(self.handle, ov, &mut transferred, TRUE);
            }
            Err(io::Error::new(io::ErrorKind::TimedOut, "Windows named pipe IPC I/O timed out"))
        }
    }

    impl Drop for OverlappedPipe {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.event);
                let _ = CloseHandle(self.handle);
            }
        }
    }

    impl Read for OverlappedPipe {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            unsafe { let _ = ResetEvent(self.event); }
            let mut ov: OVERLAPPED = unsafe { std::mem::zeroed() };
            ov.hEvent = self.event;
            let mut transferred = 0u32;
            let to_read = buf.len().min(u32::MAX as usize) as u32;
            let ok = unsafe {
                ReadFile(self.handle, buf.as_mut_ptr(), to_read, &mut transferred, &mut ov)
            };
            if ok != FALSE {
                return Ok(transferred as usize);
            }
            let err = unsafe { GetLastError() };
            match err {
                ERROR_IO_PENDING => self.wait_overlapped(&mut ov),
                ERROR_BROKEN_PIPE => Ok(0),
                _ => Err(io::Error::from_raw_os_error(err as i32)),
            }
        }
    }

    impl Write for OverlappedPipe {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            unsafe { let _ = ResetEvent(self.event); }
            let mut ov: OVERLAPPED = unsafe { std::mem::zeroed() };
            ov.hEvent = self.event;
            let mut transferred = 0u32;
            let to_write = buf.len().min(u32::MAX as usize) as u32;
            let ok = unsafe {
                WriteFile(self.handle, buf.as_ptr(), to_write, &mut transferred, &mut ov)
            };
            if ok != FALSE {
                return Ok(transferred as usize);
            }
            let err = unsafe { GetLastError() };
            if err == ERROR_IO_PENDING {
                self.wait_overlapped(&mut ov)
            } else {
                Err(io::Error::from_raw_os_error(err as i32))
            }
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    pub struct IpcClient {
        reader: BufReader<OverlappedPipe>,
    }

    impl IpcClient {
        pub fn connect(endpoint: &str) -> Result<Self, String> {
            let wide_name = to_wide_null(endpoint);
            let mut last_err = 0u32;
            let mut opened = None;
            for attempt in 0..4 {
                let handle = unsafe {
                    CreateFileW(
                        wide_name.as_ptr(),
                        GENERIC_READ | GENERIC_WRITE,
                        0,
                        std::ptr::null(),
                        OPEN_EXISTING,
                        FILE_FLAG_OVERLAPPED,
                        std::ptr::null_mut(),
                    )
                };
                if handle != INVALID_HANDLE_VALUE {
                    opened = Some(handle);
                    break;
                }
                let err = unsafe { GetLastError() };
                if err == ERROR_PIPE_BUSY && attempt < 3 {
                    unsafe { let _ = WaitNamedPipeW(wide_name.as_ptr(), 50); }
                } else {
                    last_err = err;
                    break;
                }
            }
            let handle = opened.ok_or_else(|| {
                format!(
                    "Failed to connect to named pipe {endpoint}: {}",
                    io::Error::from_raw_os_error(last_err as i32)
                )
            })?;
            let pipe = OverlappedPipe::new(handle, CLIENT_IO_TIMEOUT_MS)?;
            Ok(Self { reader: BufReader::new(pipe) })
        }

        pub fn connect_default() -> Result<Self, String> {
            Self::connect(&default_ipc_endpoint())
        }

        pub fn call(&mut self, req: &IpcRequest) -> Result<IpcResponse, String> {
            write_frame(&mut BufWriter::new(self.reader.get_mut()), req)?;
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
