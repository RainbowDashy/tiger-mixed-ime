//! UDS / SHM 端点路径与单实例服务锁（macOS / Linux / Windows）
//!
//! Modified 2026-12-14 for tiger-mixed-ime: add cross-platform `ServiceLock`
//! (`flock` / `CreateMutexW`), unify UID-scoped POSIX SHM naming (`/TigerIME{variant}.{uid}`,
//! capped <= 26 base / <= 30 overlay for macOS `PSHMNAMLEN`), enforce `0700` +
//! `check_private_dir` across all Unix runtime dirs using `geteuid()`, support Linux
//! `XDG_RUNTIME_DIR` regardless of `ext_presenter`, and fail closed in `peer_is_current_user`.

use std::path::PathBuf;

/// 把**管道后缀**（`""` / `"_dev"`）映射成**变体后缀**（`""` / `"Dev"`）。
///
/// 未知后缀（测试用的 `_debug` 等）原样透传，不静默改名。
fn variant_suffix(pipe_suffix: &str) -> &str {
    match pipe_suffix {
        "_dev" => "Dev",
        other => other,
    }
}

/// 单实例服务锁句柄（进程存活期间持有；Drop 时自动释放）。
pub struct ServiceLock {
    #[cfg(unix)]
    _file: std::fs::File,
    #[cfg(windows)]
    handle: windows::Win32::Foundation::HANDLE,
    #[cfg(not(any(unix, windows)))]
    _priv: (),
}

#[cfg(windows)]
// SAFETY: 命名互斥体句柄仅在 Drop 时 CloseHandle，不做跨线程非同步可变访问。
unsafe impl Send for ServiceLock {}
#[cfg(windows)]
unsafe impl Sync for ServiceLock {}

#[cfg(windows)]
impl Drop for ServiceLock {
    fn drop(&mut self) {
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.handle);
        }
    }
}

/// 获取单实例服务锁：
/// - Unix：`ensure_runtime_dir(suffix)` 下以 `0600` 打开 `service.lock` 并执行非阻塞 `flock(LOCK_EX | LOCK_NB)`。
/// - Windows：创建 `Local\TigerMixedIMEService{suffix}` 命名互斥体，若 `ERROR_ALREADY_EXISTS` 则关闭并返回 `AlreadyExists`。
pub fn acquire_service_lock(suffix: &str) -> std::io::Result<ServiceLock> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        use std::os::unix::io::AsRawFd;

        let dir = ensure_runtime_dir(suffix)?;
        let lock_path = dir.join("service.lock");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&lock_path)?;
        std::fs::set_permissions(&lock_path, std::fs::Permissions::from_mode(0o600))?;

        loop {
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if rc == 0 {
                return Ok(ServiceLock { _file: file });
            }
            let err = std::io::Error::last_os_error();
            match err.raw_os_error() {
                Some(libc::EINTR) => continue,
                Some(code) if code == libc::EWOULDBLOCK || code == libc::EAGAIN => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::AlreadyExists,
                        format!(
                            "another tiger-wind-service instance holds {}",
                            lock_path.display()
                        ),
                    ));
                }
                _ if err.kind() == std::io::ErrorKind::WouldBlock => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::AlreadyExists,
                        format!(
                            "another tiger-wind-service instance holds {}",
                            lock_path.display()
                        ),
                    ));
                }
                _ => return Err(err),
            }
        }
    }

    #[cfg(windows)]
    {
        use windows::Win32::Foundation::{CloseHandle, ERROR_ALREADY_EXISTS, GetLastError};
        use windows::Win32::System::Threading::CreateMutexW;

        let name = format!("Local\\TigerMixedIMEService{suffix}");
        let name_w: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        let handle = unsafe {
            CreateMutexW(None, false, windows::core::PCWSTR(name_w.as_ptr()))
        }
        .map_err(|_| std::io::Error::last_os_error())?;

        if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
            unsafe {
                let _ = CloseHandle(handle);
            }
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!("another tiger-wind-service instance holds {name}"),
            ));
        }

        Ok(ServiceLock { handle })
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = suffix;
        Ok(ServiceLock { _priv: () })
    }
}

/// runtime 目录：
/// `TIGER_WIND_RUNTIME_DIR` 覆盖 →
/// Linux / BSD: `$XDG_RUNTIME_DIR/TigerMixedIME{变体后缀}` →
/// macOS: `~/Library/Application Support/TigerMixedIME{变体后缀}` →
/// `/tmp` 兜底（见 [`tmp_fallback_dir`]）。
pub fn runtime_dir(suffix: &str) -> PathBuf {
    if let Ok(env) = std::env::var("TIGER_WIND_RUNTIME_DIR")
        && !env.is_empty()
    {
        return PathBuf::from(env);
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    if let Some(rt) = std::env::var_os("XDG_RUNTIME_DIR")
        && !rt.is_empty()
    {
        return PathBuf::from(rt).join(format!("TigerMixedIME{}", variant_suffix(suffix)));
    }
    #[cfg(target_os = "macos")]
    if let Some(home) = std::env::var_os("HOME")
        && !home.is_empty()
    {
        let dir = variant_suffix(suffix);
        return PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join(format!("TigerMixedIME{dir}"));
    }
    tmp_fallback_dir(suffix)
}

/// 无会话目录时的 `/tmp` 兜底：所有 Unix 平台均带 `-<uid>`，并由 [`ensure_runtime_dir`]
/// 建成 0700 且通过 [`check_private_dir`] 校验，防止多用户环境下 `/tmp` socket 抢占。
pub fn tmp_fallback_dir(suffix: &str) -> PathBuf {
    #[cfg(unix)]
    return PathBuf::from(format!("/tmp/tiger_wind{suffix}-{}", current_uid()));
    #[cfg(not(unix))]
    PathBuf::from(format!("/tmp/tiger_wind{suffix}"))
}

/// 建好运行时目录并返回其路径（服务启动、bind socket、建单例锁之前调）。
///
/// 对所有运行时目录（含 `TIGER_WIND_RUNTIME_DIR`、`$XDG_RUNTIME_DIR`、`Application Support`
/// 与 `/tmp` 兜底）统一以 `0700` 创建；若目录已存在且属主为当前 euid（且不是符号链接），
/// 显式收紧权限为 `0700`，最后一律执行 [`check_private_dir`] 校验。
#[cfg(unix)]
pub fn ensure_runtime_dir(suffix: &str) -> std::io::Result<PathBuf> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};

    let uid = current_uid();
    let dir = runtime_dir(suffix);
    if dir == tmp_fallback_dir(suffix) {
        match std::fs::DirBuilder::new().mode(0o700).create(&dir) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    } else {
        match std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)
        {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }

    // 若目录已存在且由本用户拥有（绝不跟符号链接），收紧为 0700。
    if let Ok(meta) = std::fs::symlink_metadata(&dir)
        && !meta.file_type().is_symlink()
        && meta.is_dir()
        && meta.uid() == uid
        && (meta.permissions().mode() & 0o077) != 0
    {
        // 通过 O_NOFOLLOW | O_DIRECTORY 打开再 fchmod，彻底规避 lstat→chmod 之间的符号链接替换竞态。
        let c_path = std::ffi::CString::new(
            <std::ffi::OsStr as std::os::unix::ffi::OsStrExt>::as_bytes(dir.as_os_str()),
        )
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
        let fd = unsafe {
            libc::open(
                c_path.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd >= 0 {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(fd, &mut st) } == 0
                && (st.st_mode & libc::S_IFMT) == libc::S_IFDIR
                && st.st_uid == uid
            {
                let _ = unsafe { libc::fchmod(fd, 0o700) };
            }
            unsafe {
                libc::close(fd);
            }
        } else {
            let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
        }
    }

    check_private_dir(&dir, uid)?;
    Ok(dir)
}

/// 目录是否「本用户私有」：`lstat` 是目录（不跟符号链接）、属主 = `uid`、组与其他人无任何权限。
/// 与 addon `Bridge.cpp::privateDirProblem` 同一规则。
#[cfg(unix)]
pub fn check_private_dir(dir: &std::path::Path, uid: u32) -> std::io::Result<()> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let bad = |why: String| {
        Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!("运行时目录 {} 不可信：{why}", dir.display()),
        ))
    };
    let meta = std::fs::symlink_metadata(dir)?;
    if meta.file_type().is_symlink() {
        return bad("是符号链接".into());
    }
    if !meta.is_dir() {
        return bad("不是目录".into());
    }
    if meta.uid() != uid {
        return bad(format!("属主是 uid {}", meta.uid()));
    }
    let mode = meta.permissions().mode() & 0o7777;
    if mode & 0o077 != 0 {
        return bad(format!("权限 {mode:04o}，组或其他人可访问"));
    }
    Ok(())
}

/// 连上来的对端是不是本用户的进程（Linux `SO_PEERCRED` / macOS & BSD `getpeereid`）。
/// 取不到身份或未知 Unix 平台一律 fail-closed 返回 `false`。
#[cfg(unix)]
pub fn peer_is_current_user(stream: &std::os::unix::net::UnixStream) -> bool {
    peer_uid(stream) == Some(current_uid())
}

#[cfg(target_os = "linux")]
fn peer_uid(stream: &std::os::unix::net::UnixStream) -> Option<u32> {
    use std::os::unix::io::AsRawFd;
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: fd 在 stream 存活期内有效；cred / len 指向本栈上大小匹配的缓冲。
    let rc = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            &mut cred as *mut libc::ucred as *mut libc::c_void,
            &mut len,
        )
    };
    (rc == 0 && len as usize == std::mem::size_of::<libc::ucred>()).then_some(cred.uid)
}

#[cfg(any(
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly",
))]
fn peer_uid(stream: &std::os::unix::net::UnixStream) -> Option<u32> {
    use std::os::unix::io::AsRawFd;
    let mut euid: libc::uid_t = 0;
    let mut egid: libc::gid_t = 0;
    // SAFETY: fd 在 stream 存活期内有效；euid / egid 指向栈上可写标量。
    let rc = unsafe { libc::getpeereid(stream.as_raw_fd(), &mut euid, &mut egid) };
    (rc == 0).then_some(euid as u32)
}

#[cfg(all(
    unix,
    not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
    ))
))]
fn peer_uid(_stream: &std::os::unix::net::UnixStream) -> Option<u32> {
    None
}

pub fn request_socket_path(suffix: &str) -> PathBuf {
    runtime_dir(suffix).join("bridge.sock")
}

pub fn push_socket_path(suffix: &str) -> PathBuf {
    runtime_dir(suffix).join("bridge_push.sock")
}

/// POSIX SHM 基名长度上限：26 字节 + 4 字节浮层后缀（`_DEC` / `_MN0`）= 30 字节
/// （加结尾 NUL 恰好满足 macOS `PSHMNAMLEN = 31` 上限）。
const MAX_SHM_BASE_LEN: usize = 26;

/// POSIX shm 名（macOS 与 Linux 统一为 `/TigerIME{变体后缀}.<uid>`，基名 `<= 26` 字节，
/// 连浮层后缀 `<= 30` 字节）。
pub fn shm_name(suffix: &str) -> String {
    #[cfg(unix)]
    return shm_name_for_uid(suffix, current_uid());
    #[cfg(not(unix))]
    shm_name_for_uid(suffix, 0)
}

/// 按显式 `uid` 构造 POSIX SHM 基名：`/TigerIME{变体后缀}.<uid>`。
///
/// 若测试传入超长 `suffix` 导致基名超过 [`MAX_SHM_BASE_LEN`]（26 字节），自动截断后缀段，
/// 确保追加 4 字节层后缀（`_DEC` / `_MN5` / `_SKB`）后总长恒 `<= 30` 字节。
pub fn shm_name_for_uid(suffix: &str, uid: u32) -> String {
    let prefix = "/TigerIME";
    let uid_part = format!(".{uid}");
    let var = variant_suffix(suffix);
    let max_var_len = MAX_SHM_BASE_LEN.saturating_sub(prefix.len() + uid_part.len());
    let var_trunc = if var.len() <= max_var_len {
        var
    } else {
        let mut end = max_var_len;
        while end > 0 && !var.is_char_boundary(end) {
            end -= 1;
        }
        &var[..end]
    };
    let name = format!("{prefix}{var_trunc}{uid_part}");
    debug_assert!(
        name.len() <= MAX_SHM_BASE_LEN,
        "shm base name too long: {name}"
    );
    name
}

#[cfg(unix)]
fn current_uid() -> u32 {
    // SAFETY: geteuid 无参数、总是成功。
    unsafe { libc::geteuid() }
}

/// 光栅浮层（`CMD_OVERLAY_FRAME`）各层的 SHM 名：候选窗基名 + 层后缀（总长恒 `<= 30` 字节）。
/// 未知层返回 `None`。
pub fn overlay_shm_name(suffix: &str, kind: u32) -> Option<String> {
    let name = format!("{}{}", shm_name(suffix), overlay_tail(kind)?);
    debug_assert!(name.len() <= 30, "overlay shm name too long: {name}");
    Some(name)
}

/// 层后缀：`_TIP` / `_STS` / `_TST` / `_MN<k>` / `_TB` / `_SKB` / `_DEC`。
fn overlay_tail(kind: u32) -> Option<String> {
    use wind_ipc::protocol::overlay::*;
    let tail = match kind {
        OVERLAY_KIND_TOOLTIP => "_TIP".to_string(),
        OVERLAY_KIND_STATUS => "_STS".to_string(),
        OVERLAY_KIND_TOAST => "_TST".to_string(),
        OVERLAY_KIND_TOOLBAR => "_TB".to_string(),
        OVERLAY_KIND_SOFTKEYBOARD => "_SKB".to_string(),
        OVERLAY_KIND_DECOR => "_DEC".to_string(),
        // 菜单每级一段：`_MN0`、`_MN1`…
        k if (OVERLAY_KIND_MENU..OVERLAY_KIND_MENU + OVERLAY_MENU_LEVELS).contains(&k) => {
            format!("_MN{}", k - OVERLAY_KIND_MENU)
        }
        _ => return None,
    };
    Some(tail)
}

#[cfg(test)]
#[path = "endpoint_tests.rs"]
mod tests;
