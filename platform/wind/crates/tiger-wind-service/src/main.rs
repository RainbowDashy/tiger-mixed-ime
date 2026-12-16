//! `tiger-wind-service`: Cross-platform WindInput-frontend service backed by `tiger-core`.
//!
//! Bridges `wind_tsf` (Windows), `wind_macos` (macOS), and `wind_linux` (Linux Fcitx5)
//! to `tiger_core::AsyncEngineHost` while reusing `wind-ui`'s native / SHM theme renderer.

#![forbid(unsafe_code)]
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod coordinator;
mod key_map;

use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};

use anyhow::Result;
use tiger_core::AsyncEngineHost;
#[cfg(not(ext_presenter))]
use tracing::warn;
use tracing::{error, info};
use tracing_subscriber::filter::{LevelFilter, Targets};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use wind_bridge::deferred::DeferredHandler;
use wind_bridge::push::{PushConfig, PushServer};
use wind_bridge::server::{BridgeConfig, BridgeServer};
use wind_ui_types::UiCommand;
#[cfg(ext_presenter)]
use wind_ui_types::UiEvent;

use crate::coordinator::{TigerCoordinator, UiSender};

struct CliArgs {
    data_dir: Option<PathBuf>,
    user_dir: Option<PathBuf>,
    themes_dir: Option<PathBuf>,
    theme: Option<String>,
    dev: bool,
}

fn parse_args() -> CliArgs {
    let mut args = CliArgs {
        data_dir: std::env::var_os("TIGER_DATA_DIR").map(PathBuf::from),
        user_dir: std::env::var_os("TIGER_USER_DIR").map(PathBuf::from),
        themes_dir: std::env::var_os("TIGER_THEMES_DIR").map(PathBuf::from),
        theme: std::env::var("TIGER_THEME").ok().filter(|v| !v.is_empty()),
        dev: std::env::var("TIGER_WIND_DEV")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "dev" | "DEV")),
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--data-dir" => {
                if let Some(v) = it.next() {
                    args.data_dir = Some(PathBuf::from(v));
                }
            }
            "--user-dir" => {
                if let Some(v) = it.next() {
                    args.user_dir = Some(PathBuf::from(v));
                }
            }
            "--themes-dir" => {
                if let Some(v) = it.next() {
                    args.themes_dir = Some(PathBuf::from(v));
                }
            }
            "--theme" => {
                if let Some(v) = it.next() {
                    args.theme = Some(v);
                }
            }
            "--dev" => args.dev = true,
            "-h" | "--help" => {
                println!(
                    "tiger-wind-service — Tiger Mixed IME service for WindInput desktop shells\n\
                     \n\
                     OPTIONS:\n  \
                       --data-dir <PATH>    Directory containing core.tigerdict & models\n  \
                       --user-dir <PATH>    Persistent user SQLite & config directory\n  \
                       --themes-dir <PATH>  Directory containing wind-theme themes\n  \
                       --theme <NAME>       Theme name (default: default)\n  \
                       --dev                Use dev runtime endpoints (_dev / Dev)\n"
                );
                std::process::exit(0);
            }
            _ => {}
        }
    }
    args
}

fn has_core_dict(dir: &Path) -> bool {
    dir.join("core.tigerdict").exists()
        || dir.join("tigress.dict.yaml").exists()
        || dir.join("tiger.dict.yaml").exists()
}

fn find_data_dir_with_fallback(
    explicit: Option<PathBuf>,
    exe_dir: Option<&Path>,
    cwd: Option<&Path>,
    install_dir: Option<&Path>,
) -> PathBuf {
    if let Some(d) = explicit
        && d.exists()
    {
        return d;
    }
    if let Some(dir) = exe_dir {
        for rel in [
            "data",
            "../Resources/data",
            "../data",
            "../../data",
            "../../../data",
            "../../../../data",
        ] {
            let cand = dir.join(rel);
            if has_core_dict(&cand) {
                return cand;
            }
        }
    }
    if let Some(cwd) = cwd {
        for rel in ["data", "../../data"] {
            let cand = cwd.join(rel);
            if has_core_dict(&cand) {
                return cand;
            }
        }
    }
    if let Some(root) = install_dir {
        for cand in [root.join("data"), root.to_path_buf()] {
            if has_core_dict(&cand) {
                return cand;
            }
        }
    }
    PathBuf::from("data")
}

fn find_data_dir(explicit: Option<PathBuf>, dev: bool) -> PathBuf {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let cwd = std::env::current_dir().ok();
    let install_dir = wind_ui::read_windows_install_dir(dev);
    find_data_dir_with_fallback(
        explicit,
        exe_dir.as_deref(),
        cwd.as_deref(),
        install_dir.as_deref(),
    )
}

fn find_theme_dirs_with_fallback(
    explicit: Option<PathBuf>,
    user_dir: &Path,
    exe_dir: Option<&Path>,
    cwd: Option<&Path>,
    install_dir: Option<&Path>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let user_themes = user_dir.join("themes");
    if user_themes.exists() {
        dirs.push(user_themes);
    }
    if let Some(d) = explicit
        && d.exists()
    {
        dirs.push(d);
    }
    if let Some(dir) = exe_dir {
        for rel in [
            "themes",
            "data/themes",
            "../Resources/themes",
            "../data/themes",
            "../../data/themes",
            "../../platform/wind/data/themes",
        ] {
            let cand = dir.join(rel);
            if cand.exists() && !dirs.contains(&cand) {
                dirs.push(cand);
            }
        }
    }
    if let Some(cwd) = cwd {
        for rel in ["platform/wind/data/themes", "data/themes"] {
            let cand = cwd.join(rel);
            if cand.exists() && !dirs.contains(&cand) {
                dirs.push(cand);
            }
        }
    }
    if let Some(root) = install_dir {
        for rel in ["themes", "data/themes"] {
            let cand = root.join(rel);
            if cand.exists() && !dirs.contains(&cand) {
                dirs.push(cand);
            }
        }
    }
    dirs
}

fn find_theme_dirs(explicit: Option<PathBuf>, user_dir: &Path, dev: bool) -> Vec<PathBuf> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let cwd = std::env::current_dir().ok();
    let install_dir = wind_ui::read_windows_install_dir(dev);
    find_theme_dirs_with_fallback(
        explicit,
        user_dir,
        exe_dir.as_deref(),
        cwd.as_deref(),
        install_dir.as_deref(),
    )
}

/// Detect portable-mode marker next to the executable (matching `wind_tsf/src/InstallPaths.cpp`
/// `WindIsPortableRoot`: `portable_mode` or legacy `wind_portable_mode` file).
fn detect_portable_user_dir(exe_dir: &Path) -> Option<PathBuf> {
    const MARKERS: [&str; 2] = ["portable_mode", "wind_portable_mode"];
    if MARKERS.iter().any(|name| exe_dir.join(name).is_file()) {
        Some(exe_dir.join("user"))
    } else {
        None
    }
}

fn default_user_dir_from(
    exe_dir: Option<&Path>,
    install_dir: Option<&Path>,
    data_local_dir: Option<&Path>,
    dev: bool,
    check_portable: bool,
) -> PathBuf {
    if check_portable
        && let Some(portable_user) = exe_dir
            .and_then(detect_portable_user_dir)
            .or_else(|| install_dir.and_then(detect_portable_user_dir))
    {
        return portable_user;
    }
    let base = data_local_dir.unwrap_or_else(|| Path::new("."));
    if dev {
        base.join("TigerMixedIMEDev").join("user")
    } else {
        base.join("TigerMixedIME").join("user")
    }
}

fn default_user_dir(dev: bool) -> PathBuf {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let install_dir = wind_ui::read_windows_install_dir(dev);
    let local_dir = dirs::data_local_dir();
    default_user_dir_from(
        exe_dir.as_deref(),
        install_dir.as_deref(),
        local_dir.as_deref(),
        dev,
        cfg!(windows),
    )
}

#[cfg(windows)]
fn default_host_render_whitelist() -> Vec<String> {
    let mut list = vec![
        "SearchHost.exe".to_string(),
        "SearchApp.exe".to_string(),
        "SearchUI.exe".to_string(),
        "StartMenuExperienceHost.exe".to_string(),
        "ShellExperienceHost.exe".to_string(),
        "TextInputHost.exe".to_string(),
        "WindowsInternal.ComposableShell.Experiences.TextInput.InputApp.exe".to_string(),
        "LockApp.exe".to_string(),
        "ApplicationFrameHost.exe".to_string(),
    ];
    if let Ok(extra) = std::env::var("TIGER_HOST_RENDER_WHITELIST") {
        for item in extra.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if !list.iter().any(|x| x.eq_ignore_ascii_case(item)) {
                list.push(item.to_string());
            }
        }
    }
    list
}

pub(crate) fn detect_system_dark_mode() -> bool {
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("defaults")
            .args(["read", "-g", "AppleInterfaceStyle"])
            .output()
            .ok()
            .is_some_and(|o| {
                o.status.success()
                    && String::from_utf8_lossy(&o.stdout)
                        .trim()
                        .eq_ignore_ascii_case("Dark")
            })
    }
    #[cfg(windows)]
    {
        wind_ui::detect_windows_dark_mode()
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        false
    }
}

fn default_log_targets() -> Targets {
    Targets::new()
        .with_default(LevelFilter::INFO)
        .with_target("tiger_core", LevelFilter::INFO)
        .with_target("wind_bridge", LevelFilter::INFO)
        .with_target("wind_ui", LevelFilter::WARN)
}

fn parse_log_targets(spec: &str) -> Targets {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return default_log_targets();
    }
    trimmed.parse::<Targets>().unwrap_or_else(|_| default_log_targets())
}

fn init_logging() {
    let filter = std::env::var("RUST_LOG")
        .ok()
        .map(|spec| parse_log_targets(&spec))
        .unwrap_or_else(default_log_targets);
    let _ = tracing_subscriber::registry()
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_ansi(false)
                .with_target(true),
        )
        .try_init();
}

fn main() -> Result<()> {
    init_logging();
    let args = parse_args();
    let pipe_suffix = if args.dev { "_dev" } else { "" };

    let data_dir = find_data_dir(args.data_dir, args.dev);
    let user_dir = args.user_dir.unwrap_or_else(|| default_user_dir(args.dev));
    let _ = std::fs::create_dir_all(&user_dir);
    let theme_dirs = find_theme_dirs(args.themes_dir, &user_dir, args.dev);

    info!(
        data_dir = %data_dir.display(),
        user_dir = %user_dir.display(),
        theme = ?args.theme,
        suffix = %pipe_suffix,
        "Starting tiger-wind-service"
    );

    // 1. Ensure private runtime dir (0700 on /tmp fallback), acquire the cross-platform
    //    single-instance lock, and start Push & Bridge servers early behind DeferredHandler
    //    so OS shells never stall.
    #[cfg(unix)]
    wind_bridge::endpoint::ensure_runtime_dir(pipe_suffix)?;
    let _service_lock = match wind_bridge::endpoint::acquire_service_lock(pipe_suffix) {
        Ok(lock) => lock,
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            info!("Another tiger-wind-service instance is already running ({e}); exiting");
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    let deferred = DeferredHandler::new();
    let push_server = Arc::new(PushServer::new(PushConfig {
        suffix: pipe_suffix.to_string(),
        write_timeout_ms: 30_000,
    }));
    push_server.start()?;

    #[cfg(windows)]
    let host_render = wind_bridge::host_render_windows::HostRenderManager::new(
        pipe_suffix,
        default_host_render_whitelist(),
    );

    let bridge = BridgeServer::new(
        BridgeConfig {
            suffix: pipe_suffix.to_string(),
            request_timeout_ms: 1000,
        },
        deferred.clone(),
    );
    #[cfg(windows)]
    let bridge = bridge.with_host_render(host_render.clone());
    bridge.start()?;

    // 2. Load tiger-core AsyncEngineHost (core.tigerdict + 5-gram + TGRNN neural reranker).
    // Register the platform thread-QoS hook before spawning neural worker / ComputeTeam threads.
    tiger_core::neural::set_worker_thread_init(Arc::new(wind_bridge::boost_compute_worker_thread));
    let host = match AsyncEngineHost::from_dirs(data_dir.clone(), Some(user_dir.clone())) {
        Ok(h) => Arc::new(h),
        Err(e) => {
            error!("Failed to load tiger-core from {}: {e}", data_dir.display());
            return Err(anyhow::anyhow!("failed to load tiger-core: {e}"));
        }
    };
    let stats = host.engine().stats();
    info!(
        chars = stats.tiger_char_count,
        en_words = stats.en_word_count,
        fivegram = ?stats.fivegram_model,
        neural = ?stats.neural_model,
        "tiger-core engine ready"
    );

    // 3. Start wind-ui renderer (external SHM forwarder on macOS/Linux-host, native LayeredWindow on Windows).
    #[cfg(ext_presenter)]
    let (ui_tx, event_rx) = {
        let (tx, rx) = mpsc::channel::<UiCommand>();
        let (ev_tx, ev_rx) = mpsc::channel::<UiEvent>();
        #[cfg(target_os = "macos")]
        wind_ui::system_theme_macos::ensure_installed(ev_tx.clone());
        let sink: Arc<dyn wind_bridge::HostRenderSink> = push_server.clone();
        let suffix = push_server.suffix().to_string();
        std::thread::Builder::new()
            .name("tiger-ui-forwarder".into())
            .spawn(move || wind_ui::manager_macos::forwarder_thread(rx, ev_tx, sink, suffix))?;
        (UiSender::new(tx, None), Some(ev_rx))
    };

    #[cfg(not(ext_presenter))]
    let (_ui_guard, ui_tx, event_rx) = match wind_ui::manager::UiManager::new() {
        Ok(mut ui) => {
            let waker = ui.waker();
            let tx = UiSender::new(ui.sender(), Some(Arc::new(move || waker.wake())));
            #[cfg(windows)]
            tx.send(UiCommand::SetHostRender(wind_ui::manager::HostRenderArc(
                host_render.clone(),
            )));
            let rx = ui.take_event_rx();
            (Some(ui), tx, rx)
        }
        Err(e) => {
            warn!("UiManager init failed ({e}); running headless");
            let (tx, _rx) = mpsc::channel::<UiCommand>();
            (None, UiSender::new(tx, None), None)
        }
    };

    let (restart_tx, restart_rx) = mpsc::channel::<()>();
    let host_for_flush = host.clone();
    let flush_host = host_for_flush.clone();
    wind_ui::install_shutdown_signal_handler_with_flush(
        restart_tx.clone(),
        Some(Arc::new(move || {
            flush_host.engine().flush_user_store();
        })),
        args.dev,
    );
    let is_dark = detect_system_dark_mode();
    let coord = TigerCoordinator::new(
        host,
        push_server.clone(),
        ui_tx,
        user_dir,
        theme_dirs,
        args.theme,
        is_dark,
        Some(restart_tx),
    );
    #[cfg(windows)]
    coord.set_host_render(host_render);

    // 4. Pump reverse UiEvent channel (mouse clicks, hovers, system dark-mode changes).
    if let Some(ev_rx) = event_rx {
        let c = coord.clone();
        std::thread::Builder::new()
            .name("tiger-ui-events".into())
            .spawn(move || {
                while let Ok(ev) = ev_rx.recv() {
                    c.handle_ui_event(ev);
                }
            })?;
    }

    // 5. Promote DeferredHandler -> TigerCoordinator and announce SERVICE_READY.
    deferred.set_ready(coord.clone());
    push_server.mark_ready();
    #[cfg(windows)]
    {
        let c = coord.clone();
        push_server.set_client_connected_hook(Box::new(move |token| {
            c.on_push_client_connected(token);
        }));
    }
    info!("tiger-wind-service ready");

    // 6. Main thread event loop.
    #[cfg(target_os = "macos")]
    {
        std::thread::Builder::new()
            .name("tiger-restart-waiter".into())
            .spawn(move || {
                let _ = restart_rx.recv();
                wind_ui::global_hotkey_macos::stop_main_loop();
            })?;
        wind_ui::softkeyboard_host_macos::install_on_main();
        wind_ui::global_hotkey_macos::run_main_loop();
        info!("tiger-wind-service shutting down; flushing user store");
        host_for_flush.engine().flush_user_store();
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = restart_rx.recv();
        info!("tiger-wind-service shutting down; flushing user store");
        host_for_flush.engine().flush_user_store();
        Ok(())
    }
}

#[cfg(test)]
mod path_discovery_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "tiger_wind_paths_{label}_{}_{seq}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn portable_marker_selects_exe_adjacent_user_dir() {
        let exe_dir = TempDirGuard::new("portable");
        let install_dir = TempDirGuard::new("portable_install");
        let local_dir = TempDirGuard::new("local");

        // Without marker, uses data_local_dir/TigerMixedIME[Dev]/user.
        assert_eq!(
            default_user_dir_from(Some(&exe_dir.0), Some(&install_dir.0), Some(&local_dir.0), false, true),
            local_dir.0.join("TigerMixedIME").join("user")
        );
        assert_eq!(
            default_user_dir_from(Some(&exe_dir.0), Some(&install_dir.0), Some(&local_dir.0), true, true),
            local_dir.0.join("TigerMixedIMEDev").join("user")
        );

        // Directory named portable_mode is NOT a marker file (matches WindIsPortableRoot).
        std::fs::create_dir_all(exe_dir.0.join("portable_mode")).unwrap();
        assert_eq!(
            default_user_dir_from(Some(&exe_dir.0), Some(&install_dir.0), Some(&local_dir.0), false, true),
            local_dir.0.join("TigerMixedIME").join("user")
        );
        std::fs::remove_dir(exe_dir.0.join("portable_mode")).unwrap();

        // Fallback to InstallDir portable_mode when exe_dir has no marker (e.g. --dev target/release).
        std::fs::write(install_dir.0.join("portable_mode"), b"").unwrap();
        assert_eq!(
            default_user_dir_from(Some(&exe_dir.0), Some(&install_dir.0), Some(&local_dir.0), true, true),
            install_dir.0.join("user")
        );
        std::fs::remove_file(install_dir.0.join("portable_mode")).unwrap();

        // File portable_mode next to exe activates portable user dir (takes precedence over install_dir).
        std::fs::write(exe_dir.0.join("portable_mode"), b"").unwrap();
        assert_eq!(
            default_user_dir_from(Some(&exe_dir.0), Some(&install_dir.0), Some(&local_dir.0), false, true),
            exe_dir.0.join("user")
        );

        // Legacy wind_portable_mode marker also activates portable user dir.
        std::fs::remove_file(exe_dir.0.join("portable_mode")).unwrap();
        std::fs::write(exe_dir.0.join("wind_portable_mode"), b"stopped=0\n").unwrap();
        assert_eq!(
            default_user_dir_from(Some(&exe_dir.0), Some(&install_dir.0), Some(&local_dir.0), true, true),
            exe_dir.0.join("user")
        );
    }

    #[test]
    fn has_core_dict_recognizes_yaml_and_binary_dicts() {
        let dir = TempDirGuard::new("dict_yaml");
        assert!(!has_core_dict(&dir.0));
        std::fs::write(dir.0.join("tigress.dict.yaml"), b"# yaml\n").unwrap();
        assert!(has_core_dict(&dir.0));
        std::fs::remove_file(dir.0.join("tigress.dict.yaml")).unwrap();
        std::fs::write(dir.0.join("tiger.dict.yaml"), b"# yaml\n").unwrap();
        assert!(has_core_dict(&dir.0));
    }

    #[test]
    fn install_dir_fallback_resolves_data_and_themes() {
        let empty_exe = TempDirGuard::new("empty_exe");
        let empty_cwd = TempDirGuard::new("empty_cwd");
        let user_dir = TempDirGuard::new("user");
        let install_dir = TempDirGuard::new("install");

        let install_data = install_dir.0.join("data");
        let install_themes = install_dir.0.join("themes");
        std::fs::create_dir_all(&install_data).unwrap();
        std::fs::create_dir_all(&install_themes).unwrap();
        std::fs::write(install_data.join("core.tigerdict"), b"stub").unwrap();

        let resolved_data = find_data_dir_with_fallback(
            None,
            Some(&empty_exe.0),
            Some(&empty_cwd.0),
            Some(&install_dir.0),
        );
        assert_eq!(resolved_data, install_data);

        let resolved_themes = find_theme_dirs_with_fallback(
            None,
            &user_dir.0,
            Some(&empty_exe.0),
            Some(&empty_cwd.0),
            Some(&install_dir.0),
        );
        assert!(resolved_themes.contains(&install_themes));
    }

    #[test]
    fn parse_log_targets_handles_levels_targets_and_invalid_specs() {
        assert_eq!(parse_log_targets(""), default_log_targets());
        assert_eq!(parse_log_targets("   "), default_log_targets());
        assert_eq!(
            parse_log_targets("debug"),
            Targets::new().with_default(LevelFilter::DEBUG)
        );
        assert_eq!(
            parse_log_targets("warn,tiger_core=debug,wind_ui=error"),
            Targets::new()
                .with_default(LevelFilter::WARN)
                .with_target("tiger_core", LevelFilter::DEBUG)
                .with_target("wind_ui", LevelFilter::ERROR)
        );
        // Exotic EnvFilter span/regex syntax falls back gracefully to defaults.
        assert_eq!(
            parse_log_targets("tiger_core[foo{bar=^baz$}]=trace"),
            default_log_targets()
        );
    }
}
