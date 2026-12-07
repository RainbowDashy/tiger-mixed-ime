#![cfg_attr(not(windows), forbid(unsafe_code))]
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

//! Production background daemon (`tiger-mixed-ime-daemon`) for `tiger-mixed-ime`.

#[cfg(windows)]
mod tray;

use std::env;
use std::net::TcpListener;
use std::sync::Arc;
#[cfg(windows)]
use std::thread;

use tiger_core::AsyncEngineHost;
use tiger_server::http::{
    format_bind_addr, locate_data_dir, locate_user_data_dir, serve_http_loop,
    validate_request_security, CommonServerArgs, HttpRequest, HttpResponse, SecurityPolicy,
};
use tiger_server::{ipc_server, routes};

const EMBEDDED_SETTINGS_HTML: &str = include_str!("../static/settings.html");

struct DaemonState {
    host: Arc<AsyncEngineHost>,
    security: SecurityPolicy,
}

fn parse_cli_args_from(args: Vec<String>) -> Result<CommonServerArgs, String> {
    let mut common = CommonServerArgs::from_env()?;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--help" || args[i] == "-h" {
            println!("Usage: tiger-mixed-ime-daemon [--host 127.0.0.1] [--port 4399] [--data-dir ./data] [--user-dir <dir>] [--ipc <endpoint>] [--no-ipc] [--no-http] [--allow-origin <origin>]");
            std::process::exit(0);
        }
        if !common.consume_arg(&args, &mut i, true)? {
            return Err(format!("Unknown CLI argument: {}", args[i]));
        }
        i += 1;
    }
    Ok(common)
}

fn parse_cli_args() -> Result<CommonServerArgs, String> {
    parse_cli_args_from(env::args().skip(1).collect())
}

fn route_request(state: &DaemonState, req: &HttpRequest) -> HttpResponse {
    if let Some(denied) = validate_request_security(req, &state.security) {
        return denied;
    }
    if req.method == "OPTIONS" {
        return HttpResponse::no_content();
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => HttpResponse::html(EMBEDDED_SETTINGS_HTML),
        ("POST", "/api/config") => match routes::apply_default_config(&state.host, &req.body) {
            Ok(saved) => HttpResponse::json(200, "OK", &saved),
            Err(resp) => resp,
        },
        _ => routes::dispatch_shared_api(&state.host, req).unwrap_or_else(|| {
            HttpResponse::error(404, "Not Found", &format!("Unknown endpoint: {} {}", req.method, req.path))
        }),
    }
}

fn main() {
    let cli = parse_cli_args().unwrap_or_else(|err| {
        eprintln!("[tiger-mixed-ime-daemon] Argument error: {err}");
        std::process::exit(2);
    });

    let data_dir = locate_data_dir(cli.data_dir);
    let user_data_dir = locate_user_data_dir(cli.user_dir, &data_dir);
    println!(
        "[tiger-mixed-ime-daemon] Loading engine from data dir: {} (user dir: {})",
        data_dir.display(),
        user_data_dir.as_deref().unwrap_or(&data_dir).display()
    );

    let host = Arc::new(AsyncEngineHost::from_dirs(data_dir.clone(), user_data_dir.clone()).unwrap_or_else(|err| {
        eprintln!("[tiger-mixed-ime-daemon] Failed to load engine from {}: {err}", data_dir.display());
        std::process::exit(1);
    }));

    let stats = host.engine().stats();
    println!(
        "[tiger-mixed-ime-daemon] Engine ready (5-gram: {}, neural: {}): {} Tiger chars, {} EN words",
        stats.fivegram_model.as_deref().unwrap_or("off"),
        stats.neural_model.as_deref().unwrap_or("off"),
        stats.tiger_char_count,
        stats.en_word_count,
    );

    let ipc_handle = ipc_server::start_optional_ipc(
        "tiger-mixed-ime-daemon",
        cli.no_ipc,
        cli.ipc_endpoint,
        cli.no_http,
        Arc::clone(&host),
    );

    let settings_url = if cli.no_http {
        println!("[tiger-mixed-ime-daemon] Settings HTTP UI disabled (--no-http)");
        None
    } else {
        let bind_addr = format_bind_addr(&cli.host, cli.port);
        match TcpListener::bind(&bind_addr) {
            Ok(listener) => {
                let url = format!("http://{bind_addr}");
                println!("[tiger-mixed-ime-daemon] Settings UI listening on {url}");
                let state = Arc::new(DaemonState {
                    host: Arc::clone(&host),
                    security: SecurityPolicy::from_config(&cli.host, &cli.allowed_origins),
                });
                #[cfg(windows)]
                {
                    let _ = thread::Builder::new()
                        .name("tiger-settings-http".to_string())
                        .spawn(move || serve_http_loop(listener, state, |s| &s.security, route_request));
                    Some(url)
                }
                #[cfg(not(windows))]
                {
                    serve_http_loop(listener, state, |s| &s.security, route_request);
                    Some(url)
                }
            }
            Err(err) => {
                eprintln!("[tiger-mixed-ime-daemon] Warning: Settings UI failed to bind {bind_addr}: {err}");
                None
            }
        }
    };

    #[cfg(windows)]
    {
        tray::run_tray_loop(Arc::clone(&host), settings_url, user_data_dir.unwrap_or(data_dir));
        std::process::exit(0);
    }
    #[cfg(not(windows))]
    {
        let _ = settings_url;
        if let Some(h) = ipc_handle { let _ = h.join(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tiger_types::{RuntimeStatus, UserStoreSummary};

    fn req(method: &str, path: &str, body: &[u8]) -> HttpRequest {
        HttpRequest {
            method: method.into(),
            path: path.into(),
            content_type: (!body.is_empty()).then(|| "application/json".into()),
            body: body.to_vec(),
            ..Default::default()
        }
    }

    #[test]
    fn settings_routes_persist_config_reload_and_manage_phrases() {
        let root = std::env::temp_dir().join(format!("tiger-daemon-test-{}", std::process::id()));
        let (data_dir, user_dir) = (root.join("data"), root.join("user"));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&data_dir).unwrap();
        fs::write(data_dir.join("tigress.dict.yaml"), "...\n我\t2302420\tt\ttu\n").unwrap();
        fs::write(data_dir.join("en_lexicon.tsv"), "rust\tRust\t-7.6\t1\n").unwrap();
        fs::write(data_dir.join("zh_lm.tsv"), "U\t我\t-4.7\n").unwrap();
        assert!(locate_user_data_dir(None, &data_dir).is_some());

        let host = Arc::new(AsyncEngineHost::from_dirs(data_dir, Some(user_dir)).unwrap());
        let state = DaemonState { host, security: SecurityPolicy::default() };
        let sid = state.host.create_session_default();

        let r_html = route_request(&state, &req("GET", "/", b""));
        assert_eq!(r_html.status, 200);
        let html = String::from_utf8(r_html.body).unwrap();
        assert!(html.contains("tiger-mixed-ime") && html.contains("window.TigerBridge"));

        let status: RuntimeStatus = serde_json::from_slice(&route_request(&state, &req("GET", "/api/status", b"")).body).unwrap();
        assert!(status.active_sessions == 1 && status.models_dir.is_some());

        let mut cfg = status.default_config;
        cfg.enable_1jian_stem2 = true;
        cfg.page_size = 6;
        assert_eq!(route_request(&state, &req("POST", "/api/config", &serde_json::to_vec(&cfg).unwrap())).status, 200);
        assert_eq!((state.host.get_config(sid).unwrap().page_size, state.host.get_config(sid).unwrap().enable_1jian_stem2), (6, true));

        let reloaded: RuntimeStatus = serde_json::from_slice(&route_request(&state, &req("POST", "/api/reload", b"")).body).unwrap();
        assert_eq!((reloaded.active_sessions, reloaded.default_config.page_size), (1, 6));

        let summary: UserStoreSummary = serde_json::from_slice(&route_request(&state, &req("POST", "/api/phrases/upsert", br#"{"code":"/hi","content":"hello"}"#)).body).unwrap();
        assert!(summary.custom_phrases.iter().any(|p| p.code == "/hi"));
        assert_eq!(route_request(&state, &req("GET", "/api/packs", b"")).status, 200);
        assert_eq!(route_request(&state, &req("POST", "/api/packs/toggle", br#"{"id":"nonexistent","enabled":true}"#)).status, 400);
        assert_eq!(route_request(&state, &req("POST", "/api/habits/forget", br#"{"query":"test"}"#)).status, 200);
        assert!(parse_cli_args_from(vec!["--unknown-flag".into()]).is_err());

        let _ = fs::remove_dir_all(&root);
    }
}
