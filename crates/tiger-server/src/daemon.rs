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
use tiger_types::{DecodeConfig, PackInfo, UpsertPhraseRequest, UserStoreSummary, UserSyncSnapshot};

const EMBEDDED_SETTINGS_HTML: &str = include_str!("../static/settings.html");
const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 4399;
const MAX_HEADER_LINES: usize = 128;
const MAX_LINE_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

struct DaemonState {
    host: Arc<AsyncEngineHost>,
    security: SecurityPolicy,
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

#[derive(Debug, Deserialize)]
struct TogglePackRequest {
    id: String,
    enabled: bool,
}

#[derive(Debug, Serialize)]
struct TogglePackResponse {
    packs: Vec<PackInfo>,
    enabled_packs: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct ForgetHabitRequest {
    query: String,
}

#[derive(Debug, Serialize)]
struct ForgetHabitResponse {
    deleted: usize,
    summary: UserStoreSummary,
}

struct CliArgs {
    host: String,
    port: u16,
    data_dir: Option<PathBuf>,
    user_dir: Option<PathBuf>,
    ipc_endpoint: Option<String>,
    no_ipc: bool,
    no_http: bool,
    allowed_origins: Vec<String>,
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
    let mut allowed_origins: Vec<String> = env::var("TIGER_ALLOWED_ORIGINS")
        .ok()
        .map(|v| {
            v.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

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
        } else if arg == "--allow-origin" {
            i += 1;
            let val = args
                .get(i)
                .ok_or_else(|| "Missing value after --allow-origin".to_string())?;
            for item in val.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                allowed_origins.push(item.to_string());
            }
        } else if let Some(val) = arg.strip_prefix("--allow-origin=") {
            for item in val.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                allowed_origins.push(item.to_string());
            }
        } else if arg == "--help" || arg == "-h" {
            println!(
                "Usage: tiger-mixed-ime-daemon [--host 127.0.0.1] [--port 4399] [--data-dir ./data] [--user-dir <dir>] [--ipc <endpoint>] [--no-ipc] [--no-http] [--allow-origin <origin>]"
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
        allowed_origins,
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
        if let Ok(local_app_data) = env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed).join("tiger-mixed-ime"));
            }
        }
        if is_dir_writable(data_dir) {
            return Some(data_dir.to_path_buf());
        }
        None
    }

    #[cfg(not(windows))]
    {
        if is_dir_writable(data_dir) {
            return Some(data_dir.to_path_buf());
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

#[derive(Debug, Default)]
struct HttpRequest {
    method: String,
    path: String,
    host: Option<String>,
    origin: Option<String>,
    sec_fetch_site: Option<String>,
    content_type: Option<String>,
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
    let mut host_header: Option<String> = None;
    let mut origin_header: Option<String> = None;
    let mut sec_fetch_site: Option<String> = None;
    let mut content_type: Option<String> = None;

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
            } else if name.eq_ignore_ascii_case("host") {
                if host_header.is_some() {
                    return ParseOutcome::BadRequest(
                        400,
                        "Bad Request",
                        "Duplicate Host header".into(),
                    );
                }
                host_header = Some(val.to_string());
            } else if name.eq_ignore_ascii_case("origin") {
                if origin_header.is_some() {
                    return ParseOutcome::BadRequest(
                        400,
                        "Bad Request",
                        "Duplicate Origin header".into(),
                    );
                }
                origin_header = Some(val.to_string());
            } else if name.eq_ignore_ascii_case("sec-fetch-site") {
                let lowered = val.to_ascii_lowercase();
                if sec_fetch_site.as_deref() != Some("cross-site") {
                    sec_fetch_site = Some(lowered);
                }
            } else if name.eq_ignore_ascii_case("content-type") {
                content_type = Some(val.to_string());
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
        host: host_header,
        origin: origin_header,
        sec_fetch_site,
        content_type,
        body,
        close_after,
    })
}

#[derive(Debug, Clone, Default)]
struct SecurityPolicy {
    bind_hosts: Vec<String>,
    allowed_hosts: Vec<String>,
    allowed_origins: Vec<String>,
}

impl SecurityPolicy {
    fn from_config(bind_host: &str, extra_origins: &[String]) -> Self {
        let mut policy = Self::default();
        let trimmed_bind = bind_host.trim();
        let is_wildcard_or_loopback = trimmed_bind.is_empty()
            || trimmed_bind == "0.0.0.0"
            || trimmed_bind == "::"
            || trimmed_bind == "[::]"
            || trimmed_bind == "::1"
            || is_loopback_host(trimmed_bind);
        if !is_wildcard_or_loopback {
            let normalized_bind = if trimmed_bind.contains(':') && !trimmed_bind.starts_with('[') {
                format!("[{trimmed_bind}]")
            } else {
                trimmed_bind.to_ascii_lowercase()
            };
            policy.bind_hosts.push(normalized_bind.clone());
            policy.allowed_hosts.push(normalized_bind);
        }

        for raw in extra_origins {
            if let Some(norm) = normalize_origin(raw) {
                if let Some(rest) = norm
                    .strip_prefix("http://")
                    .or_else(|| norm.strip_prefix("https://"))
                {
                    if let Some((host_name, _)) = split_host_and_port(rest) {
                        let host_lower = host_name.to_ascii_lowercase();
                        if !policy.allowed_hosts.iter().any(|h| h == &host_lower) {
                            policy.allowed_hosts.push(host_lower);
                        }
                    }
                }
                if !policy.allowed_origins.iter().any(|o| o == &norm) {
                    policy.allowed_origins.push(norm);
                }
            }
        }
        policy
    }

    fn is_allowed_host(&self, host: &str) -> bool {
        if is_loopback_host(host) {
            return true;
        }
        let Some((name, _port)) = split_host_and_port(host) else {
            return false;
        };
        self.allowed_hosts
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case(name))
    }

    fn is_allowed_origin(&self, origin: &str) -> bool {
        if is_loopback_origin(origin) {
            return true;
        }
        let Some(norm) = normalize_origin(origin) else {
            return false;
        };
        if self.allowed_origins.iter().any(|allowed| allowed == &norm) {
            return true;
        }
        if let Some(rest) = norm.strip_prefix("http://") {
            if let Some((name, _port)) = split_host_and_port(rest) {
                if self
                    .bind_hosts
                    .iter()
                    .any(|b| b.eq_ignore_ascii_case(name))
                {
                    return true;
                }
            }
        }
        false
    }
}

fn is_valid_port(port: &str) -> bool {
    !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok()
}

fn split_host_and_port(host: &str) -> Option<(&str, Option<&str>)> {
    let host = host.trim();
    if host.is_empty() || host.contains(char::is_whitespace) || host.contains('/') {
        return None;
    }
    if host.starts_with('[') {
        let end = host.find(']')?;
        let name = &host[..=end];
        let rest = &host[end + 1..];
        if rest.is_empty() {
            return Some((name, None));
        }
        let port = rest.strip_prefix(':')?;
        if !is_valid_port(port) {
            return None;
        }
        return Some((name, Some(port)));
    }
    match host.rsplit_once(':') {
        Some((n, p)) if !n.contains(':') => {
            if n.is_empty() || !is_valid_port(p) {
                return None;
            }
            Some((n, Some(p)))
        }
        Some(_) => None,
        None => Some((host, None)),
    }
}

fn normalize_origin(origin: &str) -> Option<String> {
    let origin = origin.trim().trim_end_matches('/');
    let (scheme, rest) = if origin
        .as_bytes()
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"http://"))
    {
        ("http://", &origin[7..])
    } else if origin
        .as_bytes()
        .get(..8)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"https://"))
    {
        ("https://", &origin[8..])
    } else {
        return None;
    };
    let (name, port) = split_host_and_port(rest)?;
    let lower_name = name.to_ascii_lowercase();
    match port {
        Some(p) => Some(format!("{scheme}{lower_name}:{p}")),
        None => Some(format!("{scheme}{lower_name}")),
    }
}

fn is_loopback_host(host: &str) -> bool {
    let Some((name, _port)) = split_host_and_port(host) else {
        return false;
    };
    name == "[::1]" || name.eq_ignore_ascii_case("localhost") || name == "127.0.0.1"
}

fn is_loopback_origin(origin: &str) -> bool {
    let origin = origin.trim();
    if !origin
        .as_bytes()
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"http://"))
    {
        return false;
    }
    is_loopback_host(&origin[7..])
}

fn is_disallowed_csrf_content_type(content_type: &str) -> bool {
    let mime = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    matches!(
        mime.as_str(),
        "application/x-www-form-urlencoded" | "multipart/form-data" | "text/plain"
    )
}

fn cors_origin_for_request<'a>(req: &'a HttpRequest, policy: &SecurityPolicy) -> Option<&'a str> {
    req.origin
        .as_deref()
        .map(str::trim)
        .filter(|o| policy.is_allowed_origin(o))
}

fn validate_request_security(req: &HttpRequest, policy: &SecurityPolicy) -> Option<HttpResponse> {
    if let Some(host) = req.host.as_deref() {
        if !policy.is_allowed_host(host) {
            return Some(HttpResponse::error(
                403,
                "Forbidden",
                "Forbidden non-loopback Host header",
            ));
        }
    }
    let is_state_mutating = matches!(req.method.as_str(), "POST" | "DELETE" | "PUT");
    let is_sensitive_read = matches!(
        req.path.as_str(),
        "/api/sync/export" | "/api/user_store" | "/api/init" | "/api/status"
    );
    if (is_state_mutating || is_sensitive_read)
        && req
            .sec_fetch_site
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("cross-site"))
    {
        return Some(HttpResponse::error(
            403,
            "Forbidden",
            "Forbidden cross-site request",
        ));
    }
    if is_state_mutating || req.method == "OPTIONS" || is_sensitive_read {
        if let Some(origin) = req.origin.as_deref() {
            if !policy.is_allowed_origin(origin) {
                return Some(HttpResponse::error(
                    403,
                    "Forbidden",
                    "Forbidden cross-origin request",
                ));
            }
        }
    }
    if req.method == "POST" {
        if let Some(ct) = req.content_type.as_deref() {
            if is_disallowed_csrf_content_type(ct) {
                return Some(HttpResponse::error(
                    415,
                    "Unsupported Media Type",
                    "Unsupported Content-Type for POST endpoint; expected application/json",
                ));
            }
        }
    }
    None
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
        ("GET", "/api/packs") => {
            let packs = state.host.engine().list_packs();
            HttpResponse::json(200, "OK", &packs)
        }
        ("POST", "/api/packs/toggle") => {
            let toggle_req: TogglePackRequest = match serde_json::from_slice(&req.body) {
                Ok(r) => r,
                Err(err) => {
                    return HttpResponse::error(
                        400,
                        "Bad Request",
                        &format!("Invalid pack toggle JSON: {err}"),
                    )
                }
            };
            let id = toggle_req.id.trim().to_string();
            if id.is_empty() {
                return HttpResponse::error(400, "Bad Request", "Pack id must not be empty");
            }
            let known_packs = state.host.engine().list_packs();
            if !known_packs.iter().any(|p| p.id == id) {
                return HttpResponse::error(
                    400,
                    "Bad Request",
                    &format!("Unknown pack id: {id}"),
                );
            }
            let mut cfg = state.host.default_config();
            if toggle_req.enabled {
                if !cfg.enabled_packs.iter().any(|p| p == &id) {
                    cfg.enabled_packs.push(id);
                }
            } else {
                cfg.enabled_packs.retain(|p| p != &id);
            }
            let saved = match state.host.update_default_config(cfg) {
                Ok(c) => c,
                Err(msg) => return HttpResponse::error(500, "Internal Server Error", &msg),
            };
            let packs = state.host.engine().set_enabled_packs(&saved.enabled_packs);
            HttpResponse::json(
                200,
                "OK",
                &TogglePackResponse {
                    packs,
                    enabled_packs: saved.enabled_packs,
                },
            )
        }
        ("POST", "/api/habits/forget") => {
            let forget_req: ForgetHabitRequest = match serde_json::from_slice(&req.body) {
                Ok(r) => r,
                Err(err) => {
                    return HttpResponse::error(
                        400,
                        "Bad Request",
                        &format!("Invalid forget habit JSON: {err}"),
                    )
                }
            };
            let query = forget_req.query.trim();
            if query.is_empty() {
                return HttpResponse::error(400, "Bad Request", "Forget query must not be empty");
            }
            match state.host.engine().forget_user_habit(query) {
                Ok(deleted) => {
                    let summary = state.host.engine().user_store_summary();
                    HttpResponse::json(200, "OK", &ForgetHabitResponse { deleted, summary })
                }
                Err(msg) => HttpResponse::error(400, "Bad Request", &msg),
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
    allowed_origin: Option<&str>,
    close_after: bool,
) -> std::io::Result<()> {
    let conn_val = if close_after { "close" } else { "keep-alive" };
    let cors_headers = match allowed_origin {
        Some(origin) => format!(
            "Access-Control-Allow-Origin: {origin}\r\n\
             Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n\
             Access-Control-Allow-Headers: Content-Type\r\n\
             Vary: Origin\r\n"
        ),
        None => "Vary: Origin\r\n".to_string(),
    };
    let header = format!(
        "HTTP/1.1 {} {}\r\n\
         Content-Type: {}\r\n\
         Content-Length: {}\r\n\
         {}\
         Cache-Control: no-store\r\n\
         Connection: {}\r\n\r\n",
        resp.status,
        resp.reason,
        resp.content_type,
        resp.body.len(),
        cors_headers,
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
                let _ = write_http_response(&mut writer, &resp, None, true);
                break;
            }
            ParseOutcome::Request(req) => {
                let close = req.close_after;
                let resp = route_request(&state, &req);
                let allowed_origin = if resp.status != 403 && resp.status != 415 {
                    cors_origin_for_request(&req, &state.security)
                } else {
                    None
                };
                if write_http_response(&mut writer, &resp, allowed_origin, close).is_err() || close
                {
                    break;
                }
            }
        }
    }
}

fn format_bind_addr(host: &str, port: u16) -> String {
    let host = host.trim();
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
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
        let bind_addr = format_bind_addr(&cli.host, cli.port);
        match TcpListener::bind(&bind_addr) {
            Ok(listener) => {
                let url = format!("http://{bind_addr}");
                println!("[tiger-mixed-ime-daemon] Settings UI listening on {url}");
                let security = SecurityPolicy::from_config(&cli.host, &cli.allowed_origins);
                let state = Arc::new(DaemonState {
                    host: Arc::clone(&host),
                    security,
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
        (
            DaemonState {
                host,
                security: SecurityPolicy::default(),
            },
            root,
        )
    }

    #[test]
    fn settings_routes_persist_config_reload_and_manage_phrases() {
        let (state, root) = make_temp_state("settings");
        let sid = state.host.create_session_default();

        // 1. GET / returns clean Settings HTML (not sandbox)
        let r_html = route_request(
            &state,
            &HttpRequest {
                method: "GET".into(),
                path: "/".into(),
                body: Vec::new(),
                host: None,
                origin: None,
                sec_fetch_site: None,
                content_type: None,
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
                host: None,
                origin: None,
                sec_fetch_site: None,
                content_type: None,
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
                host: None,
                origin: None,
                sec_fetch_site: None,
                content_type: None,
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
                host: None,
                origin: None,
                sec_fetch_site: None,
                content_type: None,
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
                host: None,
                origin: None,
                sec_fetch_site: None,
                content_type: None,
                close_after: false,
            },
        );
        assert_eq!(r_upsert.status, 200);
        let summary: UserStoreSummary = serde_json::from_slice(&r_upsert.body).unwrap();
        assert!(summary.custom_phrases.iter().any(|p| p.code == "/hi"));

        // 6. Packs & forget endpoints (unknown pack id -> 400)
        let r_packs = route_request(
            &state,
            &HttpRequest {
                method: "GET".into(),
                path: "/api/packs".into(),
                body: Vec::new(),
                host: None,
                origin: None,
                sec_fetch_site: None,
                content_type: None,
                close_after: false,
            },
        );
        assert_eq!(r_packs.status, 200);

        let r_bad_pack = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/packs/toggle".into(),
                body: br#"{"id":"nonexistent","enabled":true}"#.to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
                content_type: None,
                close_after: false,
            },
        );
        assert_eq!(r_bad_pack.status, 400);

        let r_forget = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/habits/forget".into(),
                body: br#"{"query":"test"}"#.to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
                content_type: None,
                close_after: false,
            },
        );
        assert_eq!(r_forget.status, 200);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn enforces_loopback_host_csrf_origin_and_writable_user_dir_fallback() {
        let (state, root) = make_temp_state("security");

        // Writable data_dir resolves to Some(data_dir) when explicit user_dir is None
        let resolved = locate_user_data_dir(None, &root.join("data"));
        assert!(resolved.is_some());

        // Non-loopback Host -> 403
        let r_bad_host = route_request(
            &state,
            &HttpRequest {
                method: "GET".into(),
                path: "/api/status".into(),
                host: Some("evil.example:4399".into()),
                origin: None,
                body: Vec::new(),
                sec_fetch_site: None,
                content_type: None,
                close_after: false,
            },
        );
        assert_eq!(r_bad_host.status, 403);

        // Cross-origin Origin on POST and sensitive reads -> 403
        for (method, path) in [
            ("POST", "/api/config/reset"),
            ("GET", "/api/sync/export"),
            ("GET", "/api/user_store"),
            ("GET", "/api/init"),
            ("GET", "/api/status"),
        ] {
            let r = route_request(
                &state,
                &HttpRequest {
                    method: method.into(),
                    path: path.into(),
                    host: Some("127.0.0.1:4399".into()),
                    origin: Some("https://evil.example".into()),
                    body: Vec::new(),
                    sec_fetch_site: None,
                content_type: None,
                close_after: false,
                },
            );
            assert_eq!(r.status, 403, "expected 403 for {method} {path}");
        }

        // Loopback Host + Origin -> 200 and echoed origin (no wildcard `*`)
        let ok_req = HttpRequest {
            method: "GET".into(),
            path: "/api/user_store".into(),
            host: Some("localhost:4399".into()),
            origin: Some("http://127.0.0.1:4399".into()),
            body: Vec::new(),
            ..Default::default()
        };
        let r_ok = route_request(&state, &ok_req);
        assert_eq!(r_ok.status, 200);
        let mut wire = Vec::new();
        write_http_response(
            &mut wire,
            &r_ok,
            cors_origin_for_request(&ok_req, &state.security),
            true,
        )
        .unwrap();
        let wire_str = String::from_utf8(wire).unwrap();
        assert!(!wire_str.contains("Access-Control-Allow-Origin: *"));
        assert!(wire_str.contains("Access-Control-Allow-Origin: http://127.0.0.1:4399\r\n"));

        // P0-1: Non-ASCII Origin must not panic on UTF-8 boundary slicing -> 403
        assert!(!is_loopback_origin("虎虎虎"));
        let r_utf8 = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/config/reset".into(),
                host: Some("127.0.0.1:4399".into()),
                origin: Some("虎虎虎".into()),
                ..Default::default()
            },
        );
        assert_eq!(r_utf8.status, 403);

        // P1-5: Duplicate Origin header -> 400 Bad Request
        let dup_raw = concat!(
            "POST /api/config/reset HTTP/1.1\r\n",
            "Host: 127.0.0.1:4399\r\n",
            "Origin: http://127.0.0.1:4399\r\n",
            "Origin: https://evil.example\r\n",
            "Content-Length: 0\r\n\r\n"
        );
        let mut reader = BufReader::new(std::io::Cursor::new(dup_raw.as_bytes()));
        match parse_http_request(&mut reader) {
            ParseOutcome::BadRequest(400, _, msg) => assert!(msg.contains("Duplicate Origin")),
            _ => panic!("expected 400 Bad Request on duplicate Origin header"),
        }

        // P1-5: Sec-Fetch-Site: cross-site -> 403
        for (method, path) in [
            ("POST", "/api/config/reset"),
            ("GET", "/api/sync/export"),
            ("GET", "/api/user_store"),
            ("GET", "/api/init"),
            ("GET", "/api/status"),
        ] {
            let r = route_request(
                &state,
                &HttpRequest {
                    method: method.into(),
                    path: path.into(),
                    host: Some("127.0.0.1:4399".into()),
                    sec_fetch_site: Some("cross-site".into()),
                    ..Default::default()
                },
            );
            assert_eq!(r.status, 403);
        }

        // P1-5: Browser form CSRF Content-Type -> 415
        let r_form = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/config/reset".into(),
                host: Some("127.0.0.1:4399".into()),
                content_type: Some("text/plain".into()),
                ..Default::default()
            },
        );
        assert_eq!(r_form.status, 415);

        // P1-5: Configured --allow-origin / --host allows proxied & LAN origins
        let (mut lan_state, lan_root) = make_temp_state("lan_security");
        lan_state.security = SecurityPolicy::from_config(
            "192.168.1.50",
            &["https://p0ny.getbb.app".to_string()],
        );
        let r_proxy = route_request(
            &lan_state,
            &HttpRequest {
                method: "GET".into(),
                path: "/api/user_store".into(),
                host: Some("p0ny.getbb.app".into()),
                origin: Some("https://p0ny.getbb.app".into()),
                ..Default::default()
            },
        );
        assert_eq!(r_proxy.status, 200);
        let _ = fs::remove_dir_all(&lan_root);

        assert_eq!(format_bind_addr("::1", 4399), "[::1]:4399");
        assert_eq!(format_bind_addr("[::1]", 4399), "[::1]:4399");
        assert_eq!(format_bind_addr("127.0.0.1", 4399), "127.0.0.1:4399");

        let _ = fs::remove_dir_all(&root);
    }
}
