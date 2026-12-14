//! `tiger-wind-service`: Cross-platform WindInput-frontend service backed by `tiger-core`.
//!
//! Bridges `wind_tsf` (Windows), `wind_macos` (macOS), and `wind_linux` (Linux Fcitx5)
//! to `tiger_core::AsyncEngineHost` while reusing `wind-ui`'s native / SHM theme renderer.

#![forbid(unsafe_code)]
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod coordinator;
mod key_map;

use std::path::PathBuf;
use std::sync::{Arc, mpsc};

use anyhow::Result;
use tiger_core::AsyncEngineHost;
#[cfg(not(ext_presenter))]
use tracing::warn;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;
use wind_bridge::deferred::DeferredHandler;
use wind_bridge::push::{PushConfig, PushServer};
use wind_bridge::server::{BridgeConfig, BridgeServer};
use wind_ui_types::{UiCommand, UiEvent};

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

fn find_data_dir(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(d) = explicit
        && d.exists()
    {
        return d;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for rel in [
            "data",
            "../Resources/data",
            "../data",
            "../../data",
            "../../../data",
            "../../../../data",
        ] {
            let cand = dir.join(rel);
            if cand.join("core.tigerdict").exists() || cand.join("tiger.tsv").exists() {
                return cand;
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for rel in ["data", "../../data"] {
            let cand = cwd.join(rel);
            if cand.join("core.tigerdict").exists() || cand.join("tiger.tsv").exists() {
                return cand;
            }
        }
    }
    PathBuf::from("data")
}

fn find_theme_dirs(explicit: Option<PathBuf>, user_dir: &PathBuf) -> Vec<PathBuf> {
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
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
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
    if let Ok(cwd) = std::env::current_dir() {
        for rel in ["platform/wind/data/themes", "data/themes"] {
            let cand = cwd.join(rel);
            if cand.exists() && !dirs.contains(&cand) {
                dirs.push(cand);
            }
        }
    }
    dirs
}

fn default_user_dir(dev: bool) -> PathBuf {
    let base = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from("."));
    if dev {
        base.join("TigerMixedIMEDev").join("user")
    } else {
        base.join("TigerMixedIME").join("user")
    }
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
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

fn init_logging() {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,tiger_core=info,wind_bridge=info,wind_ui=warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(true)
        .try_init();
}

fn main() -> Result<()> {
    init_logging();
    let args = parse_args();
    let pipe_suffix = if args.dev { "_dev" } else { "" };

    let data_dir = find_data_dir(args.data_dir);
    let user_dir = args.user_dir.unwrap_or_else(|| default_user_dir(args.dev));
    let _ = std::fs::create_dir_all(&user_dir);
    let theme_dirs = find_theme_dirs(args.themes_dir, &user_dir);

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

    let bridge = BridgeServer::new(
        BridgeConfig {
            suffix: pipe_suffix.to_string(),
            request_timeout_ms: 1000,
        },
        deferred.clone(),
    );
    bridge.start()?;

    // 2. Load tiger-core AsyncEngineHost (core.tigerdict + 5-gram + TGRNN neural reranker).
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
    wind_ui::install_shutdown_signal_handler(restart_tx.clone());
    let is_dark = detect_system_dark_mode();
    let host_for_flush = host.clone();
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
    deferred.set_ready(coord);
    push_server.mark_ready();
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
