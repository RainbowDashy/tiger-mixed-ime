// Modified 2026-12-14 for tiger-mixed-ime: test unified UID-scoped SHM names,
// `PSHMNAMLEN` truncation, `ServiceLock`, and universal `ensure_runtime_dir` hardening.
use super::*;
use std::sync::Mutex;

// 串行化所有动 env 的测试（env 是进程全局，默认并行会互扰）
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// 保存并在 Drop 时恢复指定 env 变量（panic-safe）
struct EnvRestore {
    keys: Vec<(&'static str, Option<std::ffi::OsString>)>,
}
impl EnvRestore {
    fn capture(keys: &[&'static str]) -> Self {
        Self {
            keys: keys.iter().map(|k| (*k, std::env::var_os(k))).collect(),
        }
    }
}
impl Drop for EnvRestore {
    fn drop(&mut self) {
        for (k, v) in &self.keys {
            match v {
                Some(val) => unsafe { std::env::set_var(k, val) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
    }
}

#[test]
fn runtime_dir_honors_env_override() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = EnvRestore::capture(&[
        "TIGER_WIND_RUNTIME_DIR",
        "WIND_INPUT_RUNTIME_DIR",
        "XDG_RUNTIME_DIR",
        "HOME",
    ]);
    unsafe { std::env::set_var("TIGER_WIND_RUNTIME_DIR", "/tmp/wind_test_rt") };
    assert_eq!(
        runtime_dir(""),
        std::path::PathBuf::from("/tmp/wind_test_rt")
    );
    assert_eq!(
        request_socket_path(""),
        std::path::PathBuf::from("/tmp/wind_test_rt/bridge.sock")
    );
    assert_eq!(
        push_socket_path(""),
        std::path::PathBuf::from("/tmp/wind_test_rt/bridge_push.sock")
    );
}

/// Linux / BSD（不论是否开 ext_presenter）：优先 `$XDG_RUNTIME_DIR/TigerMixedIME[Dev]`，绝不退到 macOS 式 HOME 路径。
#[cfg(all(unix, not(target_os = "macos")))]
#[test]
fn linux_runtime_dir_uses_xdg_runtime_dir() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = EnvRestore::capture(&["TIGER_WIND_RUNTIME_DIR", "XDG_RUNTIME_DIR", "HOME"]);
    unsafe { std::env::remove_var("TIGER_WIND_RUNTIME_DIR") };
    unsafe { std::env::set_var("XDG_RUNTIME_DIR", "/run/user/1000") };
    unsafe { std::env::set_var("HOME", "/home/tester") };
    assert_eq!(
        runtime_dir(""),
        std::path::PathBuf::from("/run/user/1000/TigerMixedIME")
    );
    assert_eq!(
        request_socket_path("_dev"),
        std::path::PathBuf::from("/run/user/1000/TigerMixedIMEDev/bridge.sock")
    );
    // 没有 XDG_RUNTIME_DIR 时退到 /tmp（带 euid，各用户各一个），而不是 HOME 下的 macOS 式路径。
    unsafe { std::env::remove_var("XDG_RUNTIME_DIR") };
    let uid = unsafe { libc::geteuid() };
    assert_eq!(
        runtime_dir("_dev"),
        std::path::PathBuf::from(format!("/tmp/tiger_wind_dev-{uid}"))
    );
}

/// 私有目录校验：0700 的本用户目录通过；放开权限、符号链接、普通文件、别人的（换个期望 uid
/// 模拟）一律拒绝。
#[cfg(unix)]
#[test]
fn check_private_dir_rejects_unsafe_dirs() {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    let root = std::env::temp_dir().join(format!("wind_priv_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let uid = unsafe { libc::geteuid() };
    let ok = root.join("ok");
    std::fs::DirBuilder::new().mode(0o700).create(&ok).unwrap();
    assert!(check_private_dir(&ok, uid).is_ok());
    assert!(
        check_private_dir(&ok, uid + 1).is_err(),
        "属主不是期望的 uid"
    );
    let loose = root.join("loose");
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&loose)
        .unwrap();
    std::fs::set_permissions(&loose, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(check_private_dir(&loose, uid).is_err());
    std::fs::set_permissions(&loose, std::fs::Permissions::from_mode(0o701)).unwrap();
    assert!(check_private_dir(&loose, uid).is_err());
    let link = root.join("link");
    std::os::unix::fs::symlink(&ok, &link).unwrap();
    assert!(check_private_dir(&link, uid).is_err(), "符号链接不跟");
    let file = root.join("file");
    std::fs::write(&file, b"x").unwrap();
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
    assert!(check_private_dir(&file, uid).is_err());
    assert!(check_private_dir(&root.join("missing"), uid).is_err());
    let _ = std::fs::remove_dir_all(&root);
}

/// 所有运行时目录（含 `/tmp` 兜底与 `TIGER_WIND_RUNTIME_DIR`）：
/// - 新建即 0700；
/// - 本用户已有的宽松目录自动收紧回 0700；
/// - 符号链接或非目录一律拒绝（不跟符号链接改权限、不在不可信路径下 bind）。
#[cfg(unix)]
#[test]
fn ensure_runtime_dir_hardens_and_validates_all_runtime_dirs() {
    use std::os::unix::fs::PermissionsExt;
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = EnvRestore::capture(&["TIGER_WIND_RUNTIME_DIR", "XDG_RUNTIME_DIR", "HOME"]);
    unsafe { std::env::remove_var("TIGER_WIND_RUNTIME_DIR") };
    unsafe { std::env::remove_var("XDG_RUNTIME_DIR") };
    unsafe { std::env::remove_var("HOME") };
    let suffix = format!("_t{}", std::process::id());
    let dir = tmp_fallback_dir(&suffix);
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(ensure_runtime_dir(&suffix).unwrap(), dir);
    let mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o700);

    // 本用户已存在的 0755 目录会被自动收紧回 0700 并通过校验
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(ensure_runtime_dir(&suffix).unwrap(), dir);
    let mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o700);

    // 被替换成符号链接时拒绝启动且不跟链 chmod
    let target = std::env::temp_dir().join(format!("wind_sym_target_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&target);
    std::fs::create_dir_all(&target).unwrap();
    std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    std::os::unix::fs::symlink(&target, &dir).unwrap();
    let err = ensure_runtime_dir(&suffix).unwrap_err();
    assert!(err.to_string().contains("不可信"), "{err}");
    assert_eq!(
        std::fs::metadata(&target).unwrap().permissions().mode() & 0o777,
        0o755,
        "不得跟符号链接修改目标目录权限"
    );
    let _ = std::fs::remove_file(&dir);
    let _ = std::fs::remove_dir_all(&target);

    // TIGER_WIND_RUNTIME_DIR 指向符号链接同样被 check_private_dir 拦截
    let env_root = std::env::temp_dir().join(format!("wind_env_rt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&env_root);
    std::fs::create_dir_all(&env_root).unwrap();
    let real_rt = env_root.join("real");
    std::fs::create_dir_all(&real_rt).unwrap();
    std::fs::set_permissions(&real_rt, std::fs::Permissions::from_mode(0o755)).unwrap();
    unsafe { std::env::set_var("TIGER_WIND_RUNTIME_DIR", &real_rt) };
    assert_eq!(ensure_runtime_dir("").unwrap(), real_rt);
    assert_eq!(
        std::fs::metadata(&real_rt).unwrap().permissions().mode() & 0o777,
        0o700
    );

    let sym_rt = env_root.join("sym");
    std::os::unix::fs::symlink(&real_rt, &sym_rt).unwrap();
    unsafe { std::env::set_var("TIGER_WIND_RUNTIME_DIR", &sym_rt) };
    let err = ensure_runtime_dir("").unwrap_err();
    assert!(err.to_string().contains("不可信"), "{err}");
    let _ = std::fs::remove_dir_all(&env_root);
}

#[test]
fn service_lock_prevents_second_instance_until_dropped() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = EnvRestore::capture(&["TIGER_WIND_RUNTIME_DIR"]);
    let rt = std::env::temp_dir().join(format!("tiger_svclock_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&rt);
    unsafe { std::env::set_var("TIGER_WIND_RUNTIME_DIR", &rt) };

    let suffix = format!("_lck{}", std::process::id());
    let first = acquire_service_lock(&suffix).expect("首次获取单例锁应成功");
    let second = acquire_service_lock(&suffix);
    assert!(second.is_err(), "持有期间第二次获取必须失败");
    assert_eq!(
        second.err().unwrap().kind(),
        std::io::ErrorKind::AlreadyExists
    );

    drop(first);
    let third = acquire_service_lock(&suffix).expect("释放后重新获取应成功");
    drop(third);
    let _ = std::fs::remove_dir_all(&rt);
}

/// 对端 uid：socketpair 两端都是本进程。
#[cfg(unix)]
#[test]
fn peer_uid_of_socketpair_is_us() {
    let (a, _b) = std::os::unix::net::UnixStream::pair().unwrap();
    assert!(peer_is_current_user(&a));
}

#[cfg(unix)]
#[test]
fn runtime_dir_tmp_fallback_with_suffix() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = EnvRestore::capture(&["TIGER_WIND_RUNTIME_DIR", "XDG_RUNTIME_DIR", "HOME"]);
    unsafe { std::env::remove_var("TIGER_WIND_RUNTIME_DIR") };
    unsafe { std::env::remove_var("XDG_RUNTIME_DIR") };
    unsafe { std::env::remove_var("HOME") };
    let uid = unsafe { libc::geteuid() };
    assert_eq!(
        runtime_dir("_debug"),
        std::path::PathBuf::from(format!("/tmp/tiger_wind_debug-{uid}"))
    );
    assert_eq!(
        request_socket_path("_debug"),
        std::path::PathBuf::from(format!("/tmp/tiger_wind_debug-{uid}/bridge.sock"))
    );
    assert_eq!(
        push_socket_path("_debug"),
        std::path::PathBuf::from(format!("/tmp/tiger_wind_debug-{uid}/bridge_push.sock"))
    );
}

/// macOS 与 Linux 统一 SHM 名：`/TigerIME{variant}.<uid>`。
/// 样例与 `wind_linux/tests/bridge_test.cpp`（`shmNameForUid`）逐字对齐。
#[cfg(unix)]
#[test]
fn unix_shm_name_carries_uid_and_fits_pshmnamlen() {
    use wind_ipc::protocol::overlay::*;
    assert_eq!(shm_name_for_uid("", 1000), "/TigerIME.1000");
    assert_eq!(
        format!(
            "{}{}",
            shm_name_for_uid("", 1000),
            overlay_tail(OVERLAY_KIND_STATUS).unwrap()
        ),
        "/TigerIME.1000_STS"
    );
    let longest = format!(
        "{}{}",
        shm_name_for_uid("_dev", u32::MAX),
        overlay_tail(OVERLAY_KIND_MENU + OVERLAY_MENU_LEVELS - 1).unwrap()
    );
    assert_eq!(longest, "/TigerIMEDev.4294967295_MN5");
    assert!(longest.len() <= 30);
    assert_eq!(
        format!(
            "{}{}",
            shm_name_for_uid("_dev", u32::MAX),
            overlay_tail(OVERLAY_KIND_SOFTKEYBOARD).unwrap()
        ),
        "/TigerIMEDev.4294967295_SKB"
    );
    assert_eq!(
        format!(
            "{}{}",
            shm_name_for_uid("", 1000),
            overlay_tail(OVERLAY_KIND_TOOLBAR).unwrap()
        ),
        "/TigerIME.1000_TB"
    );
    let uid = unsafe { libc::geteuid() };
    assert_eq!(shm_name(""), format!("/TigerIME.{uid}"));
    assert_eq!(shm_name("_dev"), format!("/TigerIMEDev.{uid}"));
    assert_eq!(
        overlay_shm_name("", OVERLAY_KIND_TOAST).as_deref(),
        Some(format!("/TigerIME.{uid}_TST").as_str())
    );
    assert!(
        overlay_shm_name("_dev", OVERLAY_KIND_DECOR)
            .unwrap()
            .len()
            <= 30
    );
}

#[test]
fn shm_name_truncates_long_test_suffix_within_macos_pshmnamlen() {
    use wind_ipc::protocol::overlay::*;
    let base = shm_name_for_uid("_very_long_test_suffix_1234567890", u32::MAX);
    assert!(base.len() <= 26, "base too long ({}): {base}", base.len());
    assert!(base.ends_with(".4294967295"), "uid must be preserved: {base}");
    let over = overlay_shm_name("_very_long_test_suffix_1234567890", OVERLAY_KIND_DECOR).unwrap();
    assert!(
        over.len() <= 30,
        "overlay shm name exceeds 30-char macOS PSHMNAMLEN budget ({}): {over}",
        over.len()
    );
}

#[cfg(target_os = "macos")]
#[test]
fn dev_runtime_dir_uses_app_dir_style_suffix() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore =
        EnvRestore::capture(&["TIGER_WIND_RUNTIME_DIR", "WIND_INPUT_RUNTIME_DIR", "HOME"]);
    unsafe { std::env::remove_var("TIGER_WIND_RUNTIME_DIR") };
    unsafe { std::env::remove_var("WIND_INPUT_RUNTIME_DIR") };
    unsafe { std::env::set_var("HOME", "/Users/tester") };

    assert_eq!(
        runtime_dir("_dev"),
        std::path::PathBuf::from("/Users/tester/Library/Application Support/TigerMixedIMEDev")
    );
    assert_eq!(
        request_socket_path("_dev"),
        std::path::PathBuf::from(
            "/Users/tester/Library/Application Support/TigerMixedIMEDev/bridge.sock"
        )
    );
    assert_eq!(
        push_socket_path("_dev"),
        std::path::PathBuf::from(
            "/Users/tester/Library/Application Support/TigerMixedIMEDev/bridge_push.sock"
        )
    );
}

#[cfg(target_os = "macos")]
#[test]
fn release_runtime_dir_unchanged() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore =
        EnvRestore::capture(&["TIGER_WIND_RUNTIME_DIR", "WIND_INPUT_RUNTIME_DIR", "HOME"]);
    unsafe { std::env::remove_var("TIGER_WIND_RUNTIME_DIR") };
    unsafe { std::env::remove_var("WIND_INPUT_RUNTIME_DIR") };
    unsafe { std::env::set_var("HOME", "/Users/tester") };

    assert_eq!(
        runtime_dir(""),
        std::path::PathBuf::from("/Users/tester/Library/Application Support/TigerMixedIME")
    );
}

#[cfg(unix)]
#[test]
fn overlay_shm_name_appends_kind_suffix() {
    use wind_ipc::protocol::overlay::*;
    let uid = unsafe { libc::geteuid() };
    assert_eq!(
        overlay_shm_name("_dev", OVERLAY_KIND_STATUS).as_deref(),
        Some(format!("/TigerIMEDev.{uid}_STS").as_str())
    );
    assert_eq!(
        overlay_shm_name("", OVERLAY_KIND_TOOLTIP).as_deref(),
        Some(format!("/TigerIME.{uid}_TIP").as_str())
    );
    assert_eq!(
        overlay_shm_name("", OVERLAY_KIND_TOAST).as_deref(),
        Some(format!("/TigerIME.{uid}_TST").as_str())
    );
    assert_eq!(overlay_shm_name("", 0), None, "候选窗那段不归本函数");
    assert_eq!(
        overlay_shm_name("_dev", OVERLAY_KIND_MENU + 2).as_deref(),
        Some(format!("/TigerIMEDev.{uid}_MN2").as_str())
    );
    assert_eq!(
        overlay_shm_name("", OVERLAY_KIND_MENU + OVERLAY_MENU_LEVELS).as_deref(),
        Some(format!("/TigerIME.{uid}_TB").as_str()),
        "菜单级数上限之外紧接着是工具栏那层，不会出 _MN6"
    );
    assert_eq!(
        overlay_shm_name("_dev", OVERLAY_KIND_TOOLBAR).as_deref(),
        Some(format!("/TigerIMEDev.{uid}_TB").as_str())
    );
    assert_eq!(
        overlay_shm_name("_dev", OVERLAY_KIND_SOFTKEYBOARD).as_deref(),
        Some(format!("/TigerIMEDev.{uid}_SKB").as_str())
    );
    assert_eq!(
        overlay_shm_name("_dev", OVERLAY_KIND_DECOR).as_deref(),
        Some(format!("/TigerIMEDev.{uid}_DEC").as_str())
    );
    assert!(
        overlay_shm_name("_dev", OVERLAY_KIND_DECOR)
            .unwrap()
            .len()
            <= 30
    );
}
