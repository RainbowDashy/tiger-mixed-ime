//! Named Pipe / Shared Memory 安全描述符工具（SDDL）
//!
//! Modified 2026-12-14 for tiger-mixed-ime: remove `WD` (`Everyone`) completely,
//! scope full access (`GA`) to the current user SID (`pipe_scope::current_user_sid()`,
//! falling back to `OW`), `SY`, and `BA`, restrict `AC` (AppContainer) to `GRGW` on
//! pipes/events (never `GA` / `FILE_CREATE_PIPE_INSTANCE`), and add `SDDL_SHM`
//! (`create_shm_security_attributes`) restricting `AC` to `GR` (`FILE_MAP_READ` only).

#[cfg(windows)]
use tracing::error;

/// 取不到进程令牌 SID 时的管道 SDDL 兜底（Owner + SYSTEM + Administrators 完全访问，
/// AppContainer 仅 `GRGW` 读写、无 `FILE_CREATE_PIPE_INSTANCE`，移除 `WD`）。
pub(crate) const SDDL_PIPE_FALLBACK: &str =
    "D:P(A;;GA;;;OW)(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;AC)S:(ML;;NW;;;LW)";

/// 取不到进程令牌 SID 时的共享内存只读 SDDL 兜底（AppContainer 仅 `GR` = `FILE_MAP_READ`，绝不可写）。
pub(crate) const SDDL_SHM: &str =
    "D:P(A;;GA;;;OW)(A;;GA;;;SY)(A;;GA;;;BA)(A;;GR;;;AC)S:(ML;;NW;;;LW)";

/// SDDL_REVISION_1 = 1
#[cfg(windows)]
const SDDL_REVISION_1: u32 = 1;

fn is_valid_sid_token(sid: &str) -> bool {
    sid.starts_with("S-1-")
        && sid
            .bytes()
            .all(|b| b.is_ascii_digit() || b == b'-' || b == b'S')
}

/// 按当前用户 SID 动态构造命名管道 SDDL：
/// - 移除 `WD`（Everyone）；
/// - 当前用户 SID（或 `OW` 兜底）、`SY`、`BA` 赋予 `GA`；
/// - `AC`（AppContainer）仅赋予 `GRGW`（绝不给 `GA` / `FILE_CREATE_PIPE_INSTANCE`）；
/// - `S:(ML;;NW;;;LW)` 允许本用户的低完整性/UWP 进程打开。
pub(crate) fn pipe_sddl_for_sid(sid: Option<&str>) -> String {
    match sid.filter(|s| is_valid_sid_token(s)) {
        Some(sid) => {
            format!("D:P(A;;GA;;;{sid})(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;AC)S:(ML;;NW;;;LW)")
        }
        None => SDDL_PIPE_FALLBACK.to_string(),
    }
}

/// 按当前用户 SID 动态构造共享内存 SDDL：
/// - `AC`（AppContainer）仅赋予 `GR`（`FILE_MAP_READ`，绝不允许映射写入）；
/// - 移除 `WD`（Everyone）。
pub(crate) fn shm_sddl_for_sid(sid: Option<&str>) -> String {
    match sid.filter(|s| is_valid_sid_token(s)) {
        Some(sid) => {
            format!("D:P(A;;GA;;;{sid})(A;;GA;;;SY)(A;;GA;;;BA)(A;;GR;;;AC)S:(ML;;NW;;;LW)")
        }
        None => SDDL_SHM.to_string(),
    }
}

/// 解析后的安全描述符（RAII 封装）
pub struct SecurityDescriptor {
    bytes: Vec<u8>,
}

impl SecurityDescriptor {
    #[cfg(not(windows))]
    pub(crate) fn from_sddl(_sddl: &str) -> Option<Self> {
        None
    }

    #[cfg(windows)]
    pub(crate) fn from_sddl(sddl: &str) -> Option<Self> {
        use windows::Win32::Security::Authorization::ConvertStringSecurityDescriptorToSecurityDescriptorA;

        let sddl_c = match std::ffi::CString::new(sddl) {
            Ok(s) => s,
            Err(_) => return None,
        };

        let mut psd = windows::Win32::Security::PSECURITY_DESCRIPTOR(std::ptr::null_mut());
        let mut sd_len: u32 = 0;

        let ok = unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorA(
                windows::core::PCSTR(sddl_c.as_ptr() as *const u8),
                SDDL_REVISION_1,
                &mut psd,
                Some(&mut sd_len),
            )
        };

        if ok.is_err() || psd.0.is_null() {
            error!("Failed to parse SDDL security descriptor: {sddl}");
            return None;
        }

        let bytes =
            unsafe { std::slice::from_raw_parts(psd.0 as *const u8, sd_len as usize) }.to_vec();
        unsafe {
            windows::Win32::Foundation::LocalFree(windows::Win32::Foundation::HLOCAL(psd.0));
        }

        Some(Self { bytes })
    }

    /// 获取安全描述符指针（用于 SECURITY_ATTRIBUTES）
    pub fn as_ptr(&self) -> *const std::ffi::c_void {
        self.bytes.as_ptr() as *const std::ffi::c_void
    }
}

/// 供命名内核对象（如管道、事件）复用的当前用户作用域安全描述符。
pub fn shared_object_security_descriptor() -> Option<SecurityDescriptor> {
    let sid = crate::pipe_scope::current_user_sid();
    let sddl = pipe_sddl_for_sid(sid.as_deref());
    SecurityDescriptor::from_sddl(&sddl)
}

/// 创建命名管道安全属性（无 `WD`，`AC` 仅 `GRGW`）。
#[cfg(windows)]
pub(crate) fn create_pipe_security_attributes() -> Option<SecurityDescriptor> {
    shared_object_security_descriptor()
}

/// 创建共享内存安全属性（无 `WD`，`AC` 仅 `GR` 只读映射）。
#[cfg(windows)]
pub(crate) fn create_shm_security_attributes() -> Option<SecurityDescriptor> {
    let sid = crate::pipe_scope::current_user_sid();
    let sddl = shm_sddl_for_sid(sid.as_deref());
    SecurityDescriptor::from_sddl(&sddl)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipe_sddl_removes_everyone_and_caps_appcontainer_to_grgw() {
        let with_sid = pipe_sddl_for_sid(Some("S-1-5-21-100-200-300-1001"));
        assert!(!with_sid.contains("WD"), "must not grant Everyone: {with_sid}");
        assert!(!with_sid.contains("GA;;;AC"), "AC must not get GA: {with_sid}");
        assert!(with_sid.contains("(A;;GA;;;S-1-5-21-100-200-300-1001)"));
        assert!(with_sid.contains("(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;AC)S:(ML;;NW;;;LW)"));

        let fallback = pipe_sddl_for_sid(None);
        assert_eq!(fallback, SDDL_PIPE_FALLBACK);
        assert!(!fallback.contains("WD"));
        assert!(fallback.contains("(A;;GA;;;OW)"));
        assert!(fallback.contains("(A;;GRGW;;;AC)"));
    }

    #[test]
    fn shm_sddl_grants_appcontainer_read_only() {
        let with_sid = shm_sddl_for_sid(Some("S-1-5-21-100-200-300-1001"));
        assert!(!with_sid.contains("WD"), "must not grant Everyone: {with_sid}");
        assert!(!with_sid.contains("GW;;;AC"), "AC must not get write on SHM: {with_sid}");
        assert!(!with_sid.contains("GA;;;AC"), "AC must not get GA on SHM: {with_sid}");
        assert!(with_sid.contains("(A;;GR;;;AC)S:(ML;;NW;;;LW)"));

        let fallback = shm_sddl_for_sid(None);
        assert_eq!(fallback, SDDL_SHM);
        assert!(!fallback.contains("WD"));
        assert!(fallback.contains("(A;;GR;;;AC)"));
    }
}
