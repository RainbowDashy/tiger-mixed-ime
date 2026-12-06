#![cfg_attr(not(windows), forbid(unsafe_code))]
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

//! Production background daemon (`tiger-mixed-ime-daemon`) for `tiger-mixed-ime`.
//!
//! Responsibilities:
//! - Serves cross-platform IPC (Windows Named Pipe `\\.\pipe\tiger-mixed-ime` / Unix socket
//!   `tiger-mixed-ime.sock`) against a shared, hot-reloadable `AsyncEngineHost`.
//! - Persists global `DecodeConfig` in `<user_dir>/config.json` and broadcasts updates live to
//!   all active TSF / Fcitx5 input sessions.
//! - Hosts a minimal, cross-platform Settings Web UI on `127.0.0.1:4399` (disableable with
//!   `--no-http`) without bundling the developer tuning sandbox (`tiger-sandbox`).
//! - On Windows, displays a lightweight native Win32 system tray icon (Open Settings / Open
//!   Data & Models Folder / Reload Engine / Exit).

mod ipc_server;
#[cfg(windows)]
mod tray;

use std::env;
use std::fs;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::json;
use tiger_core::AsyncEngineHost;
use tiger_types::{DecodeConfig, UpsertPhraseRequest, UserSyncSnapshot};

const EMBEDDED_SETTINGS_HTML: &str = include_str!("../static/settings.html");
const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 4399;
const MAX_HEADER_LINES: usize = 128;
const MAX_LINE_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

struct DaemonState {
    host: Arc<AsyncEngineHost>,
}

#[derive(Debug, Deserialize)]
struct DeletePhraseRequest {
    id: i64,
}

#[derive(Debug, Deserialize)]
struct ClearHabitsRequest {
    #[serde(default)]
    clear_phrases: bool,
    #[serde(default)]
    clear_notebook: bool,
}

struct CliArgs {
    host: String,
    port: u16,
    data_dir: Option<PathBuf>,
    user_dir: Option<PathBuf>,
    ipc_endpoint: Option<String>,
    no_ipc: bool,
    no_http: bool,
}

fn parse_cli_args() -> Result<CliArgs, String> {
    let mut host = env::var("HOST").unwrap_or_else(|_| DEFAULT_HOST.to_string());
    let mut port = match env::var("TIGER_PORT").or_else(|_| env::var("PORT")) {
        Ok(val) if !val.trim().is_empty() => val
            .trim()
            .parse::<u16>()
            .map_err(|_| format!("Invalid PORT/TIGER_PORT env var: {val}"))?,
        _ => DEFAULT_PORT,
    };
    let mut data_dir = env::var("TIGER_DATA_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let mut user_dir = env::var("TIGER_USER_DATA_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let mut ipc_endpoint: Option<String> = None;
    let mut no_ipc = false;
    let mut no_http = false;

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--port" || arg == "-p" {
            i += 1;
            let val = args
                .get(i)
                .ok_or_else(|| "Missing value after --port".to_string())?;
            port = val
                .parse::<u16>()
                .map_err(|_| format!("Invalid port value: {val}"))?;
        } else if let Some(val) = arg.strip_prefix("--port=") {
            port = val
                .parse::<u16>()
                .map_err(|_| format!("Invalid port value: {val}"))?;
        } else if arg == "--host" {
            i += 1;
            let val = args
                .get(i)
                .ok_or_else(|| "Missing value after --host".to_string())?;
            host = val.clone();
        } else if let Some(val) = arg.strip_prefix("--host=") {
            host = val.to_string();
        } else if arg == "--data-dir" || arg == "-d" {
            i += 1;
            let val = args
                .get(i)
                .ok_or_else(|| "Missing value after --data-dir".to_string())?;
            data_dir = Some(PathBuf::from(val));
        } else if let Some(val) = arg.strip_prefix("--data-dir=") {
            data_dir = Some(PathBuf::from(val));
        } else if arg == "--user-dir" {
            i += 1;
            let val = args
                .get(i)
                .ok_or_else(|| "Missing value after --user-dir".to_string())?;
            user_dir = Some(PathBuf::from(val));
        } else if let Some(val) = arg.strip_prefix("--user-dir=") {
            user_dir = Some(PathBuf::from(val));
        } else if arg == "--ipc" {
            i += 1;
            let val = args
                .get(i)
                .ok_or_else(|| "Missing value after --ipc".to_string())?;
            ipc_endpoint = Some(val.clone());
        } else if let Some(val) = arg.strip_prefix("--ipc=") {
            ipc_endpoint = Some(val.to_string());
        } else if arg == "--no-ipc" {
            no_ipc = true;
        } else if arg == "--no-http" {
            no_http = true;
        } else if arg == "--help" || arg == "-h" {
            println!(
                "Usage: tiger-mixed-ime-daemon [--host 127.0.0.1] [--port 4399] [--data-dir ./data] [--user-dir <dir>] [--ipc <endpoint>] [--no-ipc] [--no-http]"
            );
            std::process::exit(0);
        }
        i += 1;
    }

    Ok(CliArgs {
        host,
        port,
        data_dir,
        user_dir,
        ipc_endpoint,
        no_ipc,
        no_http,
    })
}

fn locate_data_dir(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(dir) = explicit {
        return dir;
    }

    let mut candidates = vec![
        PathBuf::from("./data"),
        PathBuf::from("../data"),
        PathBuf::from("../../data"),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data"),
    ];

    if let Ok(exe) = env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            candidates.push(exe_dir.join("data"));
            candidates.push(exe_dir.join("../data"));
            candidates.push(exe_dir.join("../../data"));
            candidates.push(exe_dir.join("../../../data"));
        }
    }

    for candidate in candidates {
        if candidate.is_dir() {
            return candidate;
        }
    }

    PathBuf::from("./data")
}

fn locate_user_data_dir(explicit: Option<PathBuf>, data_dir: &Path) -> Option<PathBuf> {
    if let Some(dir) = explicit {
        return Some(dir);
    }

    #[cfg(windows)]
    {
        let _ = data_dir;
        if let Ok(local_app_data) = env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed).join("tiger-mixed-ime"));
            }
        }
        None
    }

    #[cfg(not(windows))]
    {
        if is_dir_writable(data_dir) {
            return None;
        }
        if let Ok(xdg) = env::var("XDG_DATA_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed).join("tiger-mixed-ime"));
            }
        }
        if let Ok(home) = env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Some(
                    PathBuf::from(trimmed)
                        .join(".local")
                        .join("share")
                        .join("tiger-mixed-ime"),
                );
            }
        }
        None
    }
}

#[cfg(not(windows))]
fn is_dir_writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".tiger-write-probe-{}", std::process::id()));
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

#[derive(Debug)]
struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
    close_after: bool,
}

struct HttpResponse {
    status: u16,
    reason: &'static str,
    content_type: &'static str,
    body: Vec<u8>,
}

impl HttpResponse {
    fn json<T: Serialize>(status: u16, reason: &'static str, payload: &T) -> Self {
        match serde_json::to_vec(payload) {
            Ok(body) => Self {
                status,
                reason,
                content_type: "application/json; charset=utf-8",
                body,
            },
            Err(err) => Self::error(
                500,
                "Internal Server Error",
                &format!("JSON serialization failed: {err}"),
            ),
        }
    }

    fn html(html: &'static str) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type: "text/html; charset=utf-8",
            body: html.as_bytes().to_vec(),
        }
    }

    fn no_content() -> Self {
        Self {
            status: 204,
            reason: "No Content",
            content_type: "text/plain; charset=utf-8",
            body: Vec::new(),
        }
    }

    fn error(status: u16, reason: &'static str, message: &str) -> Self {
        let body = serde_json::to_vec(&json!({ "error": message }))
            .unwrap_or_else(|_| b"{\"error\":\"internal error\"}".to_vec());
        Self {
            status,
            reason,
            content_type: "application/json; charset=utf-8",
            body,
        }
    }
}

enum ParseOutcome {
    Request(HttpRequest),
    Closed,
    BadRequest(u16, &'static str, String),
}

fn read_bounded_line<R: BufRead>(reader: &mut R, buf: &mut String) -> Result<usize, String> {
    buf.clear();
    let bytes = reader
        .take((MAX_LINE_BYTES + 1) as u64)
        .read_line(buf)
        .map_err(|e| {
            if matches!(
                e.kind(),
                ErrorKind::WouldBlock
                    | ErrorKind::TimedOut
                    | ErrorKind::ConnectionReset
                    | ErrorKind::ConnectionAborted
                    | ErrorKind::UnexpectedEof
            ) {
                String::new()
            } else {
                format!("Failed reading line: {e}")
            }
        })?;
    if bytes > MAX_LINE_BYTES {
        return Err("HTTP header line exceeds maximum length".to_string());
    }
    Ok(bytes)
}

fn parse_http_request<R: BufRead>(reader: &mut R) -> ParseOutcome {
    let mut line = String::new();
    let first_bytes = match read_bounded_line(reader, &mut line) {
        Ok(n) => n,
        Err(msg) => {
            if msg.is_empty() {
                return ParseOutcome::Closed;
            }
            return ParseOutcome::BadRequest(400, "Bad Request", msg);
        }
    };
    if first_bytes == 0 {
        return ParseOutcome::Closed;
    }

    let request_line = line.trim_end_matches(&['\r', '\n'][..]);
    let mut parts = request_line.split_whitespace();
    let method = match parts.next() {
        Some(m) => m.to_ascii_uppercase(),
        None => return ParseOutcome::BadRequest(400, "Bad Request", "Empty request line".into()),
    };
    let raw_target = match parts.next() {
        Some(t) => t,
        None => return ParseOutcome::BadRequest(400, "Bad Request", "Missing request path".into()),
    };
    let version = parts.next().unwrap_or("HTTP/1.1");
    let path = raw_target.split('?').next().unwrap_or("/").to_string();

    let mut content_length: Option<usize> = None;
    let mut close_after = version.eq_ignore_ascii_case("HTTP/1.0");

    for _ in 0..MAX_HEADER_LINES {
        let n = match read_bounded_line(reader, &mut line) {
            Ok(n) => n,
            Err(msg) => {
                if msg.is_empty() {
                    return ParseOutcome::Closed;
                }
                return ParseOutcome::BadRequest(400, "Bad Request", msg);
            }
        };
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((name, val)) = line.split_once(':') {
            let name = name.trim();
            let val = val.trim();
            if name.eq_ignore_ascii_case("content-length") {
                match val.parse::<usize>() {
                    Ok(len) => content_length = Some(len),
                    Err(_) => {
                        return ParseOutcome::BadRequest(
                            400,
                            "Bad Request",
                            format!("Invalid Content-Length: {val}"),
                        )
                    }
                }
            } else if name.eq_ignore_ascii_case("connection") {
                if val.eq_ignore_ascii_case("close") {
                    close_after = true;
                } else if val.eq_ignore_ascii_case("keep-alive") {
                    close_after = false;
                }
            }
        }
    }

    let body = if let Some(len) = content_length {
        if len > MAX_BODY_BYTES {
            return ParseOutcome::BadRequest(413, "Payload Too Large", "Body too large".into());
        }
        let mut buf = vec![0u8; len];
        if let Err(err) = reader.read_exact(&mut buf) {
            return ParseOutcome::BadRequest(
                400,
                "Bad Request",
                format!("Incomplete request body: {err}"),
            );
        }
        buf
    } else {
        Vec::new()
    };

    ParseOutcome::Request(HttpRequest {
        method,
        path,
        body,
        close_after,
    })
}

fn route_request(state: &DaemonState, req: &HttpRequest) -> HttpResponse {
    if req.method == "OPTIONS" {
        return HttpResponse::no_content();
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => HttpResponse::html(EMBEDDED_SETTINGS_HTML),
        ("GET", "/api/status") => HttpResponse::json(200, "OK", &state.host.runtime_status()),
        ("GET", "/api/config") => HttpResponse::json(200, "OK", &state.host.default_config()),
        ("POST", "/api/config") => {
            let cfg: DecodeConfig = match serde_json::from_slice(&req.body) {
                Ok(c) => c,
                Err(err) => {
                    return HttpResponse::error(
                        400,
                        "Bad Request",
                        &format!("Invalid DecodeConfig JSON: {err}"),
                    )
                }
            };
            match state.host.update_default_config(cfg) {
                Ok(saved) => HttpResponse::json(200, "OK", &saved),
                Err(msg) => HttpResponse::error(500, "Internal Server Error", &msg),
            }
        }
        ("POST", "/api/config/reset") => {
            match state.host.update_default_config(DecodeConfig::default()) {
                Ok(saved) => HttpResponse::json(200, "OK", &saved),
                Err(msg) => HttpResponse::error(500, "Internal Server Error", &msg),
            }
        }
        ("POST", "/api/reload") => match state.host.reload_engine() {
            Ok(_) => HttpResponse::json(200, "OK", &state.host.runtime_status()),
            Err(msg) => HttpResponse::error(500, "Internal Server Error", &msg),
        },
        ("GET", "/api/user_store") => {
            let summary = state.host.engine().user_store_summary();
            HttpResponse::json(200, "OK", &summary)
        }
        ("POST", "/api/phrases/upsert") => {
            let upsert_req: UpsertPhraseRequest = match serde_json::from_slice(&req.body) {
                Ok(r) => r,
                Err(err) => {
                    return HttpResponse::error(
                        400,
                        "Bad Request",
                        &format!("Invalid UpsertPhraseRequest JSON: {err}"),
                    )
                }
            };
            match state.host.engine().upsert_custom_phrase(upsert_req) {
                Ok(summary) => HttpResponse::json(200, "OK", &summary),
                Err(msg) => HttpResponse::error(400, "Bad Request", &msg),
            }
        }
        ("POST", "/api/phrases/delete") => {
            let del_req: DeletePhraseRequest = match serde_json::from_slice(&req.body) {
                Ok(r) => r,
                Err(err) => {
                    return HttpResponse::error(
                        400,
                        "Bad Request",
                        &format!("Invalid DeletePhraseRequest JSON: {err}"),
                    )
                }
            };
            match state.host.engine().delete_custom_phrase(del_req.id) {
                Ok(summary) => HttpResponse::json(200, "OK", &summary),
                Err(msg) => HttpResponse::error(400, "Bad Request", &msg),
            }
        }
        ("POST", "/api/habits/clear") => {
            let clear_req: ClearHabitsRequest = if req.body.is_empty() {
                ClearHabitsRequest {
                    clear_phrases: false,
                    clear_notebook: false,
                }
            } else {
                match serde_json::from_slice(&req.body) {
                    Ok(r) => r,
                    Err(err) => {
                        return HttpResponse::error(
                            400,
                            "Bad Request",
                            &format!("Invalid ClearHabitsRequest JSON: {err}"),
                        )
                    }
                }
            };
            match state
                .host
                .engine()
                .clear_user_habits(clear_req.clear_phrases, clear_req.clear_notebook)
            {
                Ok(summary) => HttpResponse::json(200, "OK", &summary),
                Err(msg) => HttpResponse::error(500, "Internal Server Error", &msg),
            }
        }
        ("GET", "/api/sync/export") => {
            let snapshot = state.host.engine().export_sync_snapshot();
            HttpResponse::json(200, "OK", &snapshot)
        }
        ("POST", "/api/sync/import") => {
            let snapshot: UserSyncSnapshot = match serde_json::from_slice(&req.body) {
                Ok(s) => s,
                Err(err) => {
                    return HttpResponse::error(
                        400,
                        "Bad Request",
                        &format!("Invalid UserSyncSnapshot JSON: {err}"),
                    )
                }
            };
            match state.host.engine().import_sync_snapshot(&snapshot) {
                Ok(report) => HttpResponse::json(200, "OK", &report),
                Err(msg) => HttpResponse::error(400, "Bad Request", &msg),
            }
        }
        _ => HttpResponse::error(
            404,
            "Not Found",
            &format!("Unknown endpoint: {} {}", req.method, req.path),
        ),
    }
}

fn write_http_response<W: Write>(
    writer: &mut W,
    resp: &HttpResponse,
    close_after: bool,
) -> std::io::Result<()> {
    let conn_val = if close_after { "close" } else { "keep-alive" };
    let header = format!(
        "HTTP/1.1 {} {}\r\n\
         Content-Type: {}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Connection: {}\r\n\r\n",
        resp.status,
        resp.reason,
        resp.content_type,
        resp.body.len(),
        conn_val
    );
    writer.write_all(header.as_bytes())?;
    if !resp.body.is_empty() {
        writer.write_all(&resp.body)?;
    }
    writer.flush()
}

fn handle_client(stream: TcpStream, state: Arc<DaemonState>) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

    let mut writer = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut reader = BufReader::with_capacity(16 * 1024, stream);

    loop {
        match parse_http_request(&mut reader) {
            ParseOutcome::Closed => break,
            ParseOutcome::BadRequest(status, reason, msg) => {
                let resp = HttpResponse::error(status, reason, &msg);
                let _ = write_http_response(&mut writer, &resp, true);
                break;
            }
            ParseOutcome::Request(req) => {
                let close = req.close_after;
                let resp = route_request(&state, &req);
                if write_http_response(&mut writer, &resp, close).is_err() || close {
                    break;
                }
            }
        }
    }
}

fn serve_http_loop(listener: TcpListener, state: Arc<DaemonState>) {
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let state_clone = Arc::clone(&state);
                thread::spawn(move || handle_client(stream, state_clone));
            }
            Err(err) => {
                eprintln!("[tiger-mixed-ime-daemon] Settings HTTP accept error: {err}");
            }
        }
    }
}

fn main() {
    let cli = match parse_cli_args() {
        Ok(c) => c,
        Err(err) => {
            eprintln!("[tiger-mixed-ime-daemon] Argument error: {err}");
            std::process::exit(2);
        }
    };

    let data_dir = locate_data_dir(cli.data_dir);
    let user_data_dir = locate_user_data_dir(cli.user_dir, &data_dir);
    println!(
        "[tiger-mixed-ime-daemon] Loading tiger-mixed-ime engine from data dir: {} (user dir: {})",
        data_dir.display(),
        user_data_dir.as_deref().unwrap_or(&data_dir).display()
    );

    let host = match AsyncEngineHost::from_dirs(data_dir.clone(), user_data_dir.clone()) {
        Ok(h) => Arc::new(h),
        Err(err) => {
            eprintln!(
                "[tiger-mixed-ime-daemon] Failed to load engine from {}: {err}",
                data_dir.display()
            );
            std::process::exit(1);
        }
    };

    let stats = host.engine().stats();
    println!(
        "[tiger-mixed-ime-daemon] Engine ready (5-gram: {}, neural: {}): {} Tiger chars, {} EN words",
        stats.fivegram_model.as_deref().unwrap_or("off"),
        stats.neural_model.as_deref().unwrap_or("off"),
        stats.tiger_char_count,
        stats.en_word_count,
    );

    let _ipc_handle = if cli.no_ipc {
        println!("[tiger-mixed-ime-daemon] IPC listener disabled (--no-ipc)");
        None
    } else {
        let ipc_endpoint = cli
            .ipc_endpoint
            .unwrap_or_else(tiger_ipc::default_ipc_endpoint);
        match ipc_server::spawn_ipc_listener(ipc_endpoint.clone(), Arc::clone(&host)) {
            Ok(handle) => {
                println!("[tiger-mixed-ime-daemon] IPC daemon listening on {ipc_endpoint}");
                Some(handle)
            }
            Err(err) => {
                eprintln!(
                    "[tiger-mixed-ime-daemon] Failed to bind IPC listener on {ipc_endpoint}: {err}"
                );
                if cli.no_http {
                    std::process::exit(1);
                }
                None
            }
        }
    };

    let settings_url = if cli.no_http {
        println!("[tiger-mixed-ime-daemon] Settings HTTP UI disabled (--no-http)");
        None
    } else {
        let bind_addr = format!("{}:{}", cli.host, cli.port);
        match TcpListener::bind(&bind_addr) {
            Ok(listener) => {
                let url = format!("http://{bind_addr}");
                println!("[tiger-mixed-ime-daemon] Settings UI listening on {url}");
                let state = Arc::new(DaemonState {
                    host: Arc::clone(&host),
                });
                #[cfg(windows)]
                {
                    let _ = thread::Builder::new()
                        .name("tiger-settings-http".to_string())
                        .spawn(move || serve_http_loop(listener, state));
                    Some(url)
                }
                #[cfg(not(windows))]
                {
                    serve_http_loop(listener, state);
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
        let open_folder = user_data_dir.unwrap_or(data_dir);
        tray::run_tray_loop(Arc::clone(&host), settings_url, open_folder);
        std::process::exit(0);
    }

    #[cfg(not(windows))]
    {
        let _ = settings_url;
        if let Some(handle) = _ipc_handle {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiger_types::{RuntimeStatus, UserStoreSummary};

    fn make_temp_state(tag: &str) -> (DaemonState, PathBuf) {
        let pid = std::process::id();
        let root = std::env::temp_dir().join(format!("tiger-daemon-test-{tag}-{pid}"));
        let data_dir = root.join("data");
        let user_dir = root.join("user");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&data_dir).expect("create data_dir");
        fs::write(data_dir.join("tigress.dict.yaml"), "...\n我\t2302420\tt\ttu\n")
            .expect("write dict");
        fs::write(data_dir.join("en_lexicon.tsv"), "rust\tRust\t-7.6\t1\n").expect("write en");
        fs::write(data_dir.join("zh_lm.tsv"), "U\t我\t-4.7\n").expect("write lm");
        let host =
            Arc::new(AsyncEngineHost::from_dirs(data_dir, Some(user_dir)).expect("load host"));
        (DaemonState { host }, root)
    }

    #[test]
    fn settings_routes_persist_config_reload_and_manage_phrases() {
        let (state, root) = make_temp_state("settings");
        let sid = state.host.create_session_default(Some("notepad.exe".into()));

        // 1. GET / returns clean Settings HTML (not sandbox)
        let r_html = route_request(
            &state,
            &HttpRequest {
                method: "GET".into(),
                path: "/".into(),
                body: Vec::new(),
                close_after: false,
            },
        );
        assert_eq!(r_html.status, 200);
        let html = String::from_utf8(r_html.body).unwrap();
        assert!(html.contains("tiger-mixed-ime"));
        assert!(html.contains("window.TigerBridge"));

        // 2. GET /api/status
        let r_status = route_request(
            &state,
            &HttpRequest {
                method: "GET".into(),
                path: "/api/status".into(),
                body: Vec::new(),
                close_after: false,
            },
        );
        assert_eq!(r_status.status, 200);
        let status: RuntimeStatus = serde_json::from_slice(&r_status.body).unwrap();
        assert_eq!(status.active_sessions, 1);
        assert!(status.models_dir.is_some());

        // 3. POST /api/config persists config.json and broadcasts to active session
        let mut cfg = status.default_config;
        cfg.enable_1jian_stem2 = true;
        cfg.page_size = 6;
        let r_cfg = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/config".into(),
                body: serde_json::to_vec(&cfg).unwrap(),
                close_after: false,
            },
        );
        assert_eq!(r_cfg.status, 200);
        assert_eq!(state.host.get_config(sid).unwrap().page_size, 6);
        assert!(state.host.get_config(sid).unwrap().enable_1jian_stem2);

        // 4. POST /api/reload hot-reloads without dropping session
        let r_reload = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/reload".into(),
                body: Vec::new(),
                close_after: false,
            },
        );
        assert_eq!(r_reload.status, 200);
        let reloaded: RuntimeStatus = serde_json::from_slice(&r_reload.body).unwrap();
        assert_eq!(reloaded.active_sessions, 1);
        assert_eq!(reloaded.default_config.page_size, 6);

        // 5. Upsert & delete custom phrase
        let r_upsert = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/phrases/upsert".into(),
                body: br#"{"code":"/hi","content":"hello"}"#.to_vec(),
                close_after: false,
            },
        );
        assert_eq!(r_upsert.status, 200);
        let summary: UserStoreSummary = serde_json::from_slice(&r_upsert.body).unwrap();
        assert!(summary.custom_phrases.iter().any(|p| p.code == "/hi"));

        let _ = fs::remove_dir_all(&root);
    }
}
