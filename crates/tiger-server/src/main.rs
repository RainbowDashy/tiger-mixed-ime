#![forbid(unsafe_code)]

mod ipc_server;

use std::env;
use std::fs;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tiger_core::{AsyncEngineHost, Engine, ModelSelection};
use tiger_types::{
    CharCodeInfo, DecodeConfig, EngineStats, KeyAction, PackInfo, SessionSnapshot,
    UpsertPhraseRequest, UserStoreSummary, UserSyncSnapshot,
};

const EMBEDDED_INDEX_HTML: &str = include_str!("../static/index.html");
const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 4399;
const MAX_HEADER_LINES: usize = 128;
const MAX_LINE_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Demo site default model priority: compact `TGRLM04` (37.79 MB) + `Tiger-Qwen-BPE-8L` (28.77 MB).
const DEMO_FIVEGRAM_CANDIDATES: &[&str] = &[
    "tiger-fivegram-trie35m.bin",
    "tiger-fivegram-trie135m.bin",
    "sentence-fivegram-mobile.bin",
];
const DEMO_NEURAL_CANDIDATES: &[&str] = &[
    "tiger-qwen-bpe-8l.tgrnn",
    "tiger-qwen3-0.6b-16l.tgrnn",
    "tiger-qwen3-0.6b-28l.tgrnn",
    "tiger-micro-6l.tgrnn",
    "tiger-micro-4l.tgrnn",
];

struct AppState {
    host: Arc<AsyncEngineHost>,
    sandbox_session_id: u64,
    data_dir: PathBuf,
    user_dir: Option<PathBuf>,
    security: SecurityPolicy,
    static_index_candidates: Vec<PathBuf>,
}

#[derive(Debug, Serialize)]
struct InitResponse {
    stats: EngineStats,
    snapshot: SessionSnapshot,
    scenarios: Value,
    user_store: UserStoreSummary,
}

#[derive(Debug, Deserialize)]
struct BatchKeysRequest {
    sequence: String,
    #[serde(default)]
    reset_first: bool,
    #[serde(default)]
    commit_at_end: bool,
}

#[derive(Debug, Serialize)]
struct BatchKeysResponse {
    steps: Vec<SessionSnapshot>,
    final_snapshot: SessionSnapshot,
}

#[derive(Debug, Deserialize)]
struct ResetRequest {
    #[serde(default)]
    clear_history: bool,
}

#[derive(Debug, Deserialize)]
struct LookupRequest {
    text: String,
    #[serde(default)]
    enable_stem2: Option<bool>,
}

#[derive(Debug, Serialize)]
struct LookupResponse {
    chars: Vec<CharCodeInfo>,
    hint: String,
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

#[derive(Debug, Deserialize)]
struct LiveContextRequest {
    text: String,
}

#[derive(Debug, Serialize)]
struct LiveContextResponse {
    count: usize,
    total: usize,
}

#[derive(Debug, Default, Deserialize)]
struct PollRefinedRequest {
    #[serde(default)]
    after_revision: u64,
}

#[derive(Debug, Serialize)]
struct PollRefinedResponse {
    ready: bool,
    snapshot: Option<SessionSnapshot>,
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

    fn html(html: String) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type: "text/html; charset=utf-8",
            body: html.into_bytes(),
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

struct CliArgs {
    host: String,
    port: u16,
    data_dir: Option<PathBuf>,
    user_dir: Option<PathBuf>,
    fivegram_path: Option<PathBuf>,
    no_fivegram: bool,
    neural_path: Option<PathBuf>,
    no_neural: bool,
    ipc_endpoint: Option<String>,
    no_ipc: bool,
    allowed_origins: Vec<String>,
}

fn parse_cli_args() -> Result<CliArgs, String> {
    parse_cli_args_from(env::args().skip(1).collect())
}

fn parse_cli_args_from(args: Vec<String>) -> Result<CliArgs, String> {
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
    let mut fivegram_path: Option<PathBuf> = None;
    let mut no_fivegram = false;
    let mut neural_path: Option<PathBuf> = None;
    let mut no_neural = false;
    let mut ipc_endpoint: Option<String> = None;
    let mut no_ipc = false;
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
        } else if arg == "--fivegram" {
            i += 1;
            let val = args
                .get(i)
                .ok_or_else(|| "Missing value after --fivegram".to_string())?;
            fivegram_path = Some(PathBuf::from(val));
            no_fivegram = false;
        } else if let Some(val) = arg.strip_prefix("--fivegram=") {
            fivegram_path = Some(PathBuf::from(val));
            no_fivegram = false;
        } else if arg == "--no-fivegram" {
            no_fivegram = true;
            fivegram_path = None;
        } else if arg == "--neural" {
            i += 1;
            let val = args
                .get(i)
                .ok_or_else(|| "Missing value after --neural".to_string())?;
            neural_path = Some(PathBuf::from(val));
            no_neural = false;
        } else if let Some(val) = arg.strip_prefix("--neural=") {
            neural_path = Some(PathBuf::from(val));
            no_neural = false;
        } else if arg == "--no-neural" {
            no_neural = true;
            neural_path = None;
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
                "Usage: tiger-sandbox [--host 127.0.0.1] [--port 4399] [--data-dir ./data] [--user-dir <dir>] [--fivegram <path> | --no-fivegram] [--neural <path> | --no-neural] [--ipc <endpoint>] [--no-ipc] [--allow-origin <origin>]"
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
        fivegram_path,
        no_fivegram,
        neural_path,
        no_neural,
        ipc_endpoint,
        no_ipc,
        allowed_origins,
    })
}

/// Resolve the writable per-user data directory (`user_habits.db`, optional `models/`).
///
/// On Windows, defaults to `%LOCALAPPDATA%\tiger-mixed-ime` so `Program Files\tiger-mixed-ime\data`
/// can remain read-only. On Unix, uses `--user-dir` / `TIGER_USER_DATA_DIR` when provided, and
/// falls back to `$XDG_DATA_HOME/tiger-mixed-ime` (`~/.local/share/tiger-mixed-ime`) if `data_dir`
/// is not writable (e.g. system-wide `/usr/share/tiger-mixed-ime`).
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

fn build_static_index_candidates() -> Vec<PathBuf> {
    let mut paths = vec![
        PathBuf::from("./crates/tiger-server/static/index.html"),
        PathBuf::from("./static/index.html"),
        PathBuf::from("../tiger-server/static/index.html"),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("static/index.html"),
    ];
    if let Ok(exe) = env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            paths.push(exe_dir.join("static/index.html"));
            paths.push(exe_dir.join("../../crates/tiger-server/static/index.html"));
        }
    }
    paths
}

fn load_index_html(candidates: &[PathBuf]) -> String {
    for path in candidates {
        if path.is_file() {
            if let Ok(contents) = fs::read_to_string(path) {
                if !contents.trim().is_empty() {
                    return contents;
                }
            }
        }
    }
    EMBEDDED_INDEX_HTML.to_string()
}

fn load_demo_scenarios(data_dir: &Path) -> Value {
    let path = data_dir.join("demo_sentences.json");
    match fs::read_to_string(&path) {
        Ok(raw) => serde_json::from_str::<Value>(&raw).unwrap_or_else(|_| json!([])),
        Err(_) => json!([]),
    }
}

fn map_sequence_char(ch: char) -> Option<KeyAction> {
    match ch {
        '\r' => None,
        ' ' => Some(KeyAction::Space),
        '⌫' | '\u{0008}' => Some(KeyAction::Backspace),
        '\n' => Some(KeyAction::Enter),
        '\u{001b}' => Some(KeyAction::Escape),
        c => Some(KeyAction::Char { ch: c }),
    }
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

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut line = String::new();
    loop {
        let n = read_bounded_line(reader, &mut line)?;
        if n == 0 {
            return Err("Unexpected EOF inside chunked request body".to_string());
        }
        let size_hex = line.trim().split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("Invalid chunk size: {size_hex}"))?;
        if chunk_size == 0 {
            loop {
                let trailer_n = read_bounded_line(reader, &mut line)?;
                if trailer_n == 0 || line == "\r\n" || line == "\n" {
                    break;
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_size) > MAX_BODY_BYTES {
            return Err("Chunked request body exceeds maximum allowed size".to_string());
        }
        let prev_len = out.len();
        out.resize(prev_len + chunk_size, 0);
        reader
            .read_exact(&mut out[prev_len..])
            .map_err(|e| format!("Failed reading chunk payload: {e}"))?;
        let _ = read_bounded_line(reader, &mut line)?;
    }
    Ok(out)
}

enum ParseOutcome {
    Request(HttpRequest),
    Closed,
    BadRequest(u16, &'static str, String),
}

fn parse_http_request<R: BufRead>(reader: &mut R) -> ParseOutcome {
    let mut request_line = String::new();
    loop {
        match read_bounded_line(reader, &mut request_line) {
            Ok(0) => return ParseOutcome::Closed,
            Ok(_) => {
                if request_line == "\r\n" || request_line == "\n" {
                    continue;
                }
                break;
            }
            Err(msg) if msg.is_empty() => return ParseOutcome::Closed,
            Err(msg) => return ParseOutcome::BadRequest(400, "Bad Request", msg),
        }
    }

    let trimmed = request_line.trim_end_matches(&['\r', '\n'][..]);
    let mut parts = trimmed.split_whitespace();
    let method = match parts.next() {
        Some(m) => m.to_ascii_uppercase(),
        None => {
            return ParseOutcome::BadRequest(
                400,
                "Bad Request",
                "Malformed HTTP request line".to_string(),
            )
        }
    };
    let raw_target = match parts.next() {
        Some(t) => t,
        None => {
            return ParseOutcome::BadRequest(
                400,
                "Bad Request",
                "Missing request target".to_string(),
            )
        }
    };
    let version = parts.next().unwrap_or("HTTP/1.1");
    let path = raw_target.split('?').next().unwrap_or(raw_target).to_string();

    let mut content_length: usize = 0;
    let mut is_chunked = false;
    let mut connection_header: Option<String> = None;
    let mut host_header: Option<String> = None;
    let mut origin_header: Option<String> = None;
    let mut sec_fetch_site: Option<String> = None;
    let mut content_type: Option<String> = None;
    let mut line = String::new();

    for _ in 0..MAX_HEADER_LINES {
        match read_bounded_line(reader, &mut line) {
            Ok(0) => {
                return ParseOutcome::BadRequest(
                    400,
                    "Bad Request",
                    "Unexpected EOF while reading HTTP headers".to_string(),
                )
            }
            Ok(_) => {
                if line == "\r\n" || line == "\n" {
                    break;
                }
                if let Some((raw_name, raw_val)) = line.split_once(':') {
                    let name = raw_name.trim().to_ascii_lowercase();
                    let val = raw_val.trim();
                    match name.as_str() {
                        "content-length" => match val.parse::<usize>() {
                            Ok(len) if len <= MAX_BODY_BYTES => content_length = len,
                            Ok(_) => {
                                return ParseOutcome::BadRequest(
                                    413,
                                    "Payload Too Large",
                                    "Content-Length exceeds 16 MiB limit".to_string(),
                                )
                            }
                            Err(_) => {
                                return ParseOutcome::BadRequest(
                                    400,
                                    "Bad Request",
                                    format!("Invalid Content-Length header: {val}"),
                                )
                            }
                        },
                        "transfer-encoding" => {
                            if val.to_ascii_lowercase().contains("chunked") {
                                is_chunked = true;
                            }
                        }
                        "connection" => {
                            connection_header = Some(val.to_ascii_lowercase());
                        }
                        "host" => {
                            if host_header.is_some() {
                                return ParseOutcome::BadRequest(
                                    400,
                                    "Bad Request",
                                    "Duplicate Host header".to_string(),
                                );
                            }
                            host_header = Some(val.to_string());
                        }
                        "origin" => {
                            if origin_header.is_some() {
                                return ParseOutcome::BadRequest(
                                    400,
                                    "Bad Request",
                                    "Duplicate Origin header".to_string(),
                                );
                            }
                            origin_header = Some(val.to_string());
                        }
                        "sec-fetch-site" => {
                            let lowered = val.to_ascii_lowercase();
                            if sec_fetch_site.as_deref() != Some("cross-site") {
                                sec_fetch_site = Some(lowered);
                            }
                        }
                        "content-type" => {
                            content_type = Some(val.to_string());
                        }
                        _ => {}
                    }
                }
            }
            Err(msg) if msg.is_empty() => return ParseOutcome::Closed,
            Err(msg) => return ParseOutcome::BadRequest(400, "Bad Request", msg),
        }
    }

    let body = if is_chunked {
        match read_chunked_body(reader) {
            Ok(b) => b,
            Err(msg) => return ParseOutcome::BadRequest(400, "Bad Request", msg),
        }
    } else if content_length > 0 {
        let mut buf = vec![0u8; content_length];
        if let Err(err) = reader.read_exact(&mut buf) {
            return ParseOutcome::BadRequest(
                400,
                "Bad Request",
                format!("Incomplete request body (expected {content_length} bytes): {err}"),
            );
        }
        buf
    } else {
        Vec::new()
    };

    let close_after = match connection_header.as_deref() {
        Some(v) if v.contains("close") => true,
        Some(v) if v.contains("keep-alive") => false,
        _ => version.eq_ignore_ascii_case("HTTP/1.0"),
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

fn route_request(state: &AppState, req: &HttpRequest) -> HttpResponse {
    if let Some(denied) = validate_request_security(req, &state.security) {
        return denied;
    }
    if req.method == "OPTIONS" {
        return HttpResponse::no_content();
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => {
            let html = load_index_html(&state.static_index_candidates);
            HttpResponse::html(html)
        }
        ("GET", "/api/init") => {
            let scenarios = load_demo_scenarios(&state.data_dir);
            let Some(snapshot) = state.host.snapshot(state.sandbox_session_id) else {
                return HttpResponse::error(500, "Internal Server Error", "Sandbox session missing");
            };
            let payload = InitResponse {
                stats: state.host.engine().stats(),
                snapshot,
                scenarios,
                user_store: state.host.engine().user_store_summary(),
            };
            HttpResponse::json(200, "OK", &payload)
        }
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
                        &format!("Invalid delete phrase JSON: {err}"),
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
                            &format!("Invalid clear habits JSON: {err}"),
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
                Err(msg) => HttpResponse::error(400, "Bad Request", &msg),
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
            if let Some(ref udir) = state.user_dir {
                if let Err(msg) = tiger_core::save_persisted_config(udir, &saved) {
                    return HttpResponse::error(500, "Internal Server Error", &msg);
                }
            }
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
        ("POST", "/api/key") => {
            let action: KeyAction = match serde_json::from_slice(&req.body) {
                Ok(a) => a,
                Err(err) => {
                    return HttpResponse::error(
                        400,
                        "Bad Request",
                        &format!("Invalid KeyAction JSON: {err}"),
                    )
                }
            };
            match state.host.process_key(state.sandbox_session_id, action, false) {
                Some(snapshot) => HttpResponse::json(200, "OK", &snapshot),
                None => HttpResponse::error(500, "Internal Server Error", "Sandbox session missing"),
            }
        }
        ("POST", "/api/key_fast") => {
            let action: KeyAction = match serde_json::from_slice(&req.body) {
                Ok(a) => a,
                Err(err) => {
                    return HttpResponse::error(
                        400,
                        "Bad Request",
                        &format!("Invalid KeyAction JSON: {err}"),
                    )
                }
            };
            match state
                .host
                .process_key_fast(state.sandbox_session_id, action, false)
            {
                Some(snapshot) => HttpResponse::json(200, "OK", &snapshot),
                None => HttpResponse::error(500, "Internal Server Error", "Sandbox session missing"),
            }
        }
        ("POST", "/api/poll_refined") => {
            let poll_req: PollRefinedRequest = if req.body.is_empty() {
                PollRefinedRequest::default()
            } else {
                match serde_json::from_slice(&req.body) {
                    Ok(r) => r,
                    Err(err) => {
                        return HttpResponse::error(
                            400,
                            "Bad Request",
                            &format!("Invalid poll_refined JSON: {err}"),
                        )
                    }
                }
            };
            let snapshot = state
                .host
                .poll_refined(state.sandbox_session_id, poll_req.after_revision);
            HttpResponse::json(
                200,
                "OK",
                &PollRefinedResponse {
                    ready: snapshot.is_some(),
                    snapshot,
                },
            )
        }
        ("POST", "/api/batch_keys") => {
            let batch: BatchKeysRequest = match serde_json::from_slice(&req.body) {
                Ok(b) => b,
                Err(err) => {
                    return HttpResponse::error(
                        400,
                        "Bad Request",
                        &format!("Invalid batch_keys JSON: {err}"),
                    )
                }
            };
            if batch.reset_first {
                let _ = state.host.reset_session(state.sandbox_session_id, false);
            }
            let mut steps = Vec::new();
            for ch in batch.sequence.chars() {
                if let Some(action) = map_sequence_char(ch) {
                    if let Some(snap) =
                        state.host.process_key(state.sandbox_session_id, action, false)
                    {
                        steps.push(snap);
                    }
                }
            }
            if batch.commit_at_end {
                if let Some(snap) = state.host.process_key(
                    state.sandbox_session_id,
                    KeyAction::Space,
                    false,
                ) {
                    steps.push(snap);
                }
            }
            let final_snapshot = match steps.last().cloned() {
                Some(snap) => snap,
                None => match state.host.snapshot(state.sandbox_session_id) {
                    Some(snap) => snap,
                    None => {
                        return HttpResponse::error(
                            500,
                            "Internal Server Error",
                            "Sandbox session missing",
                        )
                    }
                },
            };
            let payload = BatchKeysResponse {
                steps,
                final_snapshot,
            };
            HttpResponse::json(200, "OK", &payload)
        }
        ("POST", "/api/config") => {
            let config: DecodeConfig = match serde_json::from_slice(&req.body) {
                Ok(c) => c,
                Err(err) => {
                    return HttpResponse::error(
                        400,
                        "Bad Request",
                        &format!("Invalid DecodeConfig JSON: {err}"),
                    )
                }
            };
            let saved = match state.host.update_default_config(config) {
                Ok(c) => c,
                Err(msg) => return HttpResponse::error(500, "Internal Server Error", &msg),
            };
            if let Some(ref udir) = state.user_dir {
                if let Err(msg) = tiger_core::save_persisted_config(udir, &saved) {
                    return HttpResponse::error(500, "Internal Server Error", &msg);
                }
            }
            match state.host.snapshot(state.sandbox_session_id) {
                Some(snapshot) => HttpResponse::json(200, "OK", &snapshot),
                None => HttpResponse::error(500, "Internal Server Error", "Sandbox session missing"),
            }
        }
        ("POST", "/api/reset") => {
            let reset_req: ResetRequest = if req.body.is_empty() {
                ResetRequest {
                    clear_history: false,
                }
            } else {
                match serde_json::from_slice(&req.body) {
                    Ok(r) => r,
                    Err(err) => {
                        return HttpResponse::error(
                            400,
                            "Bad Request",
                            &format!("Invalid reset JSON: {err}"),
                        )
                    }
                }
            };
            match state
                .host
                .reset_session(state.sandbox_session_id, reset_req.clear_history)
            {
                Some(snapshot) => HttpResponse::json(200, "OK", &snapshot),
                None => HttpResponse::error(500, "Internal Server Error", "Sandbox session missing"),
            }
        }
        ("POST", "/api/lookup") => {
            let lookup_req: LookupRequest = match serde_json::from_slice(&req.body) {
                Ok(l) => l,
                Err(err) => {
                    return HttpResponse::error(
                        400,
                        "Bad Request",
                        &format!("Invalid lookup JSON: {err}"),
                    )
                }
            };
            let enable_stem2 = match lookup_req.enable_stem2 {
                Some(flag) => flag,
                None => state
                    .host
                    .get_config(state.sandbox_session_id)
                    .map(|c| c.enable_1jian_stem2)
                    .unwrap_or(false),
            };
            let chars = state
                .host
                .engine()
                .lookup_chars(&lookup_req.text, enable_stem2);
            let hint = state
                .host
                .engine()
                .encode_sentence_hint(&lookup_req.text, enable_stem2);
            let payload = LookupResponse { chars, hint };
            HttpResponse::json(200, "OK", &payload)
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
        ("POST", "/api/live_context") => {
            let live_req: LiveContextRequest = match serde_json::from_slice(&req.body) {
                Ok(r) => r,
                Err(err) => {
                    return HttpResponse::error(
                        400,
                        "Bad Request",
                        &format!("Invalid live_context JSON: {err}"),
                    )
                }
            };
            let count = state.host.ingest_live_context_text(&live_req.text);
            let total = state.host.live_entity_count();
            HttpResponse::json(200, "OK", &LiveContextResponse { count, total })
        }
        ("DELETE", "/api/live_context") => {
            state.host.clear_live_context();
            HttpResponse::json(200, "OK", &json!({ "ok": true }))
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

fn handle_client(stream: TcpStream, state: Arc<AppState>) {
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

fn main() {
    let cli = match parse_cli_args() {
        Ok(c) => c,
        Err(err) => {
            eprintln!("[tiger-sandbox] Argument error: {err}");
            std::process::exit(2);
        }
    };

    let data_dir = locate_data_dir(cli.data_dir);
    let user_data_dir = locate_user_data_dir(cli.user_dir, &data_dir);
    println!(
        "[tiger-sandbox] Loading tiger-mixed-ime engine from data dir: {} (user dir: {})",
        data_dir.display(),
        user_data_dir
            .as_deref()
            .unwrap_or(&data_dir)
            .display()
    );

    let fg_selection = if cli.no_fivegram {
        ModelSelection::Disabled
    } else if let Some(ref p) = cli.fivegram_path {
        ModelSelection::Path(p.as_path())
    } else {
        ModelSelection::Auto
    };
    let nn_selection = if cli.no_neural {
        ModelSelection::Disabled
    } else if let Some(ref p) = cli.neural_path {
        ModelSelection::Path(p.as_path())
    } else {
        ModelSelection::Auto
    };

    let engine = match Engine::load_from_dir_with_options(
        &data_dir,
        user_data_dir.as_deref(),
        fg_selection,
        DEMO_FIVEGRAM_CANDIDATES,
        nn_selection,
        DEMO_NEURAL_CANDIDATES,
    ) {
        Ok(eng) => eng,
        Err(err) => {
            eprintln!(
                "[tiger-sandbox] Failed to load engine from {}: {err}",
                data_dir.display()
            );
            std::process::exit(1);
        }
    };

    let stats = engine.stats();
    let initial_scenarios = load_demo_scenarios(&data_dir);
    let scenario_count = initial_scenarios
        .as_array()
        .map(|a| a.len())
        .or_else(|| {
            initial_scenarios
                .get("scenarios")
                .and_then(|s| s.as_array())
                .map(|a| a.len())
        })
        .unwrap_or(0);

    let fg_label = stats
        .fivegram_model
        .as_deref()
        .unwrap_or(if stats.has_fivegram { "ACTIVE" } else { "off (3-gram)" });
    let nn_label = stats
        .neural_model
        .as_deref()
        .unwrap_or(if stats.has_neural { "ACTIVE" } else { "off" });

    println!(
        "[tiger-sandbox] Engine ready (5-gram: {} | Stage-2 neural: {}): {} Tiger chars ({} code entries), {} EN words, {} bigrams, {} trigrams, {} phrases ({} demo scenarios)",
        fg_label,
        nn_label,
        stats.tiger_char_count,
        stats.tiger_code_entries,
        stats.en_word_count,
        stats.zh_bigram_count,
        stats.zh_trigram_count,
        stats.zh_phrase_count,
        scenario_count,
    );
    if (!stats.has_fivegram && !cli.no_fivegram) || (!stats.has_neural && !cli.no_neural) {
        println!(
            "[tiger-sandbox] Tip: download demo default models (TGRLM04 + Tiger-Qwen-BPE-8L):\n  hf download p0ny/tiger-mixed-ime tiger-fivegram-trie35m.bin tiger-qwen-bpe-8l.tgrnn --local-dir {}",
            data_dir.display()
        );
    }

    let bind_addr = format_bind_addr(&cli.host, cli.port);
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(err) => {
            eprintln!("[tiger-sandbox] Failed to bind http://{bind_addr}: {err}");
            std::process::exit(1);
        }
    };

    let persisted_cfg = user_data_dir
        .as_deref()
        .map(tiger_core::load_persisted_config)
        .unwrap_or_default();
    if !persisted_cfg.enabled_packs.is_empty() {
        engine.set_enabled_packs(&persisted_cfg.enabled_packs);
    }

    let host = Arc::new(AsyncEngineHost::new(Arc::new(engine)));
    let _ = host.update_default_config(persisted_cfg.clone());
    let sandbox_session_id = host.create_session(persisted_cfg);

    let _ipc_handle = if cli.no_ipc {
        println!("[tiger-sandbox] IPC listener disabled (--no-ipc)");
        None
    } else {
        let ipc_endpoint = cli
            .ipc_endpoint
            .unwrap_or_else(tiger_ipc::default_ipc_endpoint);
        match ipc_server::spawn_ipc_listener(ipc_endpoint.clone(), Arc::clone(&host)) {
            Ok(handle) => {
                println!("[tiger-sandbox] IPC daemon listening on {ipc_endpoint}");
                Some(handle)
            }
            Err(err) => {
                eprintln!(
                    "[tiger-sandbox] Warning: failed to bind IPC listener on {ipc_endpoint}: {err} (continuing with HTTP sandbox only)"
                );
                None
            }
        }
    };

    let security = SecurityPolicy::from_config(&cli.host, &cli.allowed_origins);
    let state = Arc::new(AppState {
        host,
        sandbox_session_id,
        data_dir,
        user_dir: user_data_dir,
        security,
        static_index_candidates: build_static_index_candidates(),
    });

    println!("[tiger-sandbox] Listening on http://{bind_addr}");

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let state_clone = Arc::clone(&state);
                thread::spawn(move || handle_client(stream, state_clone));
            }
            Err(err) => {
                eprintln!("[tiger-sandbox] Connection accept error: {err}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct SmallChunkReader {
        data: Vec<u8>,
        pos: usize,
        chunk_size: usize,
    }

    impl Read for SmallChunkReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let limit = buf.len().min(self.chunk_size).min(self.data.len() - self.pos);
            buf[..limit].copy_from_slice(&self.data[self.pos..self.pos + limit]);
            self.pos += limit;
            Ok(limit)
        }
    }

    #[test]
    fn parses_body_across_tiny_tcp_chunks() {
        let payload = r#"{"sequence":"tupg 'go' ;","reset_first":true,"commit_at_end":false}"#;
        let raw_http = format!(
            "POST /api/batch_keys HTTP/1.1\r\nHost: 127.0.0.1:4399\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            payload.len(),
            payload
        );
        let chunked_stream = SmallChunkReader {
            data: raw_http.into_bytes(),
            pos: 0,
            chunk_size: 3,
        };
        let mut reader = BufReader::with_capacity(5, chunked_stream);
        match parse_http_request(&mut reader) {
            ParseOutcome::Request(req) => {
                assert_eq!(req.method, "POST");
                assert_eq!(req.path, "/api/batch_keys");
                assert_eq!(req.body, payload.as_bytes());
                assert!(!req.close_after);
            }
            _ => panic!("Expected valid parsed request"),
        }
    }

    #[test]
    fn maps_batch_sequence_chars_accurately() {
        assert!(matches!(map_sequence_char(' '), Some(KeyAction::Space)));
        assert!(matches!(map_sequence_char('⌫'), Some(KeyAction::Backspace)));
        assert!(matches!(map_sequence_char('\n'), Some(KeyAction::Enter)));
        assert!(matches!(
            map_sequence_char(';'),
            Some(KeyAction::Char { ch: ';' })
        ));
        assert!(matches!(
            map_sequence_char('\''),
            Some(KeyAction::Char { ch: '\'' })
        ));
        assert!(map_sequence_char('\r').is_none());
    }

    #[test]
    fn handles_keep_alive_multiple_requests() {
        let reqs = concat!(
            "GET /api/init HTTP/1.1\r\nHost: localhost\r\n\r\n",
            "POST /api/reset HTTP/1.1\r\nHost: localhost\r\nContent-Length: 22\r\nConnection: close\r\n\r\n{\"clear_history\":true}"
        );
        let mut reader = BufReader::new(Cursor::new(reqs.as_bytes()));
        match parse_http_request(&mut reader) {
            ParseOutcome::Request(r1) => {
                assert_eq!(r1.method, "GET");
                assert_eq!(r1.path, "/api/init");
                assert!(!r1.close_after);
            }
            _ => panic!("Expected first request"),
        }
        match parse_http_request(&mut reader) {
            ParseOutcome::Request(r2) => {
                assert_eq!(r2.method, "POST");
                assert_eq!(r2.path, "/api/reset");
                assert_eq!(std::str::from_utf8(&r2.body).unwrap(), "{\"clear_history\":true}");
                assert!(r2.close_after);
            }
            _ => panic!("Expected second request"),
        }
    }

    fn build_in_memory_test_state() -> AppState {
        let mini_yaml = "\
name: tigress
version: \"2026.08.14\"
sort: by_weight
columns:
  - text
  - weight
  - code
  - stem
...
我\t2302420\tt\ttu
我\t256\ttupg
虎\t150000\tzh
虎\t256\tzhhv
码\t19839\tmn
码\t256\tmnm
";
        let mini_en = "rust\tRust\t-7.6\t1\ngo\tgo\t-5.8\t1\n";
        let mini_lm = "U\t我\t-4.7\nU\t虎\t-6.5\nU\t码\t-7.0\nB\t虎码\t-0.9\nW\t虎码\t2.0\n";
        let engine = Engine::from_parts(mini_yaml, mini_en, mini_lm).expect("in-memory engine");
        let host = Arc::new(AsyncEngineHost::new(Arc::new(engine)));
        let sandbox_session_id = host.create_session(DecodeConfig::default());
        AppState {
            host,
            sandbox_session_id,
            data_dir: locate_data_dir(None),
            user_dir: None,
            security: SecurityPolicy::default(),
            static_index_candidates: build_static_index_candidates(),
        }
    }

    #[test]
    fn routes_all_api_endpoints_cleanly() {
        let state = build_in_memory_test_state();

        // 1. GET /
        let r_root = route_request(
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
        assert_eq!(r_root.status, 200);
        assert!(r_root.content_type.starts_with("text/html"));
        assert!(!r_root.body.is_empty());

        // 2. GET /api/init (includes user_store summary)
        let r_init = route_request(
            &state,
            &HttpRequest {
                method: "GET".into(),
                path: "/api/init".into(),
                body: Vec::new(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_init.status, 200);
        let init_val: Value = serde_json::from_slice(&r_init.body).unwrap();
        assert!(init_val.get("stats").is_some());
        assert!(init_val.get("snapshot").is_some());
        assert!(init_val.get("scenarios").is_some());
        assert!(init_val.get("user_store").is_some());
        assert!(init_val["user_store"].get("wal_enabled").is_some());

        // 3. POST /api/key
        let r_key = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/key".into(),
                body: br#"{"type":"char","ch":"t"}"#.to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_key.status, 200);

        // 4. POST /api/batch_keys
        let r_batch = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/batch_keys".into(),
                body: r#"{"sequence":"tu'go';⌫\n","reset_first":true,"commit_at_end":true}"#
                    .as_bytes()
                    .to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_batch.status, 200);
        let batch_val: Value = serde_json::from_slice(&r_batch.body).unwrap();
        assert_eq!(batch_val["steps"].as_array().unwrap().len(), 10);
        assert!(batch_val.get("final_snapshot").is_some());

        // 5. POST /api/config
        let cfg_bytes = serde_json::to_vec(&DecodeConfig::default()).unwrap();
        let r_cfg = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/config".into(),
                body: cfg_bytes,
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_cfg.status, 200);

        // 6. POST /api/reset
        let r_rst = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/reset".into(),
                body: br#"{"clear_history":true}"#.to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_rst.status, 200);

        // 7. POST /api/lookup
        let r_lkp = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/lookup".into(),
                body: r#"{"text":"虎码Rust"}"#.as_bytes().to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_lkp.status, 200);
        let lkp_val: Value = serde_json::from_slice(&r_lkp.body).unwrap();
        assert!(lkp_val.get("chars").is_some());
        assert!(lkp_val.get("hint").is_some());
    }

    #[test]
    fn routes_user_store_and_companion_endpoints() {
        let state = build_in_memory_test_state();

        // 1. GET /api/user_store
        let r_store = route_request(
            &state,
            &HttpRequest {
                method: "GET".into(),
                path: "/api/user_store".into(),
                body: Vec::new(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_store.status, 200);
        let store_summary: UserStoreSummary = serde_json::from_slice(&r_store.body).unwrap();
        assert!(!store_summary.db_path.is_empty());

        // 2. POST /api/phrases/upsert — malformed JSON returns 400
        let r_upsert_bad_json = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/phrases/upsert".into(),
                body: b"{not_json}".to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_upsert_bad_json.status, 400);
        let bad_json_val: Value = serde_json::from_slice(&r_upsert_bad_json.body).unwrap();
        assert!(bad_json_val.get("error").is_some());

        // 3. POST /api/phrases/upsert — validation error (empty code/content) returns 400 { "error": ... }
        let r_upsert_invalid = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/phrases/upsert".into(),
                body: br#"{"code":"","content":"","comment":"invalid"}"#.to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_upsert_invalid.status, 400);
        let invalid_val: Value = serde_json::from_slice(&r_upsert_invalid.body).unwrap();
        assert!(invalid_val["error"].as_str().is_some_and(|s| !s.is_empty()));

        // 4. POST /api/phrases/upsert — valid phrase payload returns 200 UserStoreSummary
        let r_upsert_ok = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/phrases/upsert".into(),
                body: r#"{"code":"/mail","content":"dev@tiger.io","comment":"邮箱","sort_order":1,"enabled":true}"#
                    .as_bytes()
                    .to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_upsert_ok.status, 200);
        let upserted: UserStoreSummary = serde_json::from_slice(&r_upsert_ok.body).unwrap();
        assert!(upserted.custom_phrase_count >= 1);
        let found = upserted
            .custom_phrases
            .iter()
            .find(|p| p.code == "/mail")
            .expect("upserted /mail phrase should exist");
        assert_eq!(found.content, "dev@tiger.io");
        let created_id = found.id;

        // 5. POST /api/phrases/delete — malformed JSON -> 400, valid id -> 200 UserStoreSummary
        let r_del_bad = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/phrases/delete".into(),
                body: b"{}".to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_del_bad.status, 400);

        let r_del_ok = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/phrases/delete".into(),
                body: serde_json::to_vec(&json!({ "id": created_id })).unwrap(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_del_ok.status, 200);
        let after_del: UserStoreSummary = serde_json::from_slice(&r_del_ok.body).unwrap();
        assert!(after_del.custom_phrases.iter().all(|p| p.id != created_id));

        // 6. POST /api/habits/clear — malformed JSON -> 400, valid JSON & empty body -> 200 UserStoreSummary
        let r_clr_bad = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/habits/clear".into(),
                body: b"invalid".to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_clr_bad.status, 400);

        let r_clr_ok = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/habits/clear".into(),
                body: br#"{"clear_phrases":true,"clear_notebook":true}"#.to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_clr_ok.status, 200);
        let after_clr: UserStoreSummary = serde_json::from_slice(&r_clr_ok.body).unwrap();
        assert_eq!(after_clr.habit_count, 0);

        let r_clr_empty = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/habits/clear".into(),
                body: Vec::new(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_clr_empty.status, 200);
    }

    #[test]
    fn routes_sync_and_live_context_endpoints() {
        let state = build_in_memory_test_state();

        // 1. GET /api/sync/export
        let r_export = route_request(
            &state,
            &HttpRequest {
                method: "GET".into(),
                path: "/api/sync/export".into(),
                body: Vec::new(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_export.status, 200);
        let mut exported: UserSyncSnapshot = serde_json::from_slice(&r_export.body).unwrap();
        assert_eq!(exported.version, 2);

        // Add a synthetic habit to verify POST /api/sync/import merges it cleanly
        exported.habits.push(tiger_types::UserSyncHabit {
            raw_code: "zh".to_string(),
            context_prev: String::new(),
            surface: "虎".to_string(),
            pos_hits: 3,
            locked_hits: 1,
            neg_hits: 0,
            updated_at: exported.exported_at_secs.max(1000),
            effective_weight: None,
        });

        // 2. POST /api/sync/import — malformed JSON -> 400
        let r_import_bad = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/sync/import".into(),
                body: b"{bad".to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_import_bad.status, 400);

        // 3. POST /api/sync/import — valid snapshot -> 200 UserSyncImportReport
        let r_import_ok = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/sync/import".into(),
                body: serde_json::to_vec(&exported).unwrap(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_import_ok.status, 200);
        let report_val: Value = serde_json::from_slice(&r_import_ok.body).unwrap();
        assert_eq!(report_val["habits_merged"].as_u64(), Some(1));
        assert!(report_val["total_habits"].as_u64().unwrap() >= 1);

        // 4. POST /api/live_context — malformed JSON -> 400
        let r_live_bad = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/live_context".into(),
                body: b"{}".to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_live_bad.status, 400);

        // 5. POST /api/live_context — valid text -> 200 { count, total }
        let r_live_ok = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/live_context".into(),
                body: r#"{"text":"虎码输入法 TigerEngine"}"#.as_bytes().to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_live_ok.status, 200);
        let live_val: Value = serde_json::from_slice(&r_live_ok.body).unwrap();
        assert!(live_val["count"].as_u64().unwrap() >= 2);
        assert!(live_val["total"].as_u64().unwrap() >= 2);

        // 6. DELETE /api/live_context -> 200 { ok: true } and clears pool
        let r_live_del = route_request(
            &state,
            &HttpRequest {
                method: "DELETE".into(),
                path: "/api/live_context".into(),
                body: Vec::new(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_live_del.status, 200);
        let del_val: Value = serde_json::from_slice(&r_live_del.body).unwrap();
        assert_eq!(del_val["ok"], Value::Bool(true));
        assert_eq!(state.host.live_entity_count(), 0);
    }

    #[test]
    fn routes_async_key_fast_and_poll_refined_endpoints() {
        use std::time::Instant;
        use tiger_core::neural::TinyTransformerLm;

        let mini_yaml = "\
...\n\
人\t2289348\tjr\n\
仅\t92355\tjr\n\
写\t109315\twf\n\
";
        let mini_en = "rust\tRust\t-7.6\t1\n";
        let mini_lm = "U\t人\t-4.7\nU\t仅\t-6.0\nU\t写\t-7.3\nB\t写人\t-2.0\nB\t写仅\t-2.4\n";
        let mut engine = Engine::from_parts(mini_yaml, mini_en, mini_lm).expect("in-memory engine");
        let nn_bytes =
            ipc_server::build_test_tgrnn01_bytes(&['写', '人', '仅'], &[(6, 0.0), (7, 0.0), (8, 8.0)]);
        engine.set_neural(TinyTransformerLm::from_bytes(nn_bytes).expect("synthetic nn"));

        let host = Arc::new(AsyncEngineHost::new(Arc::new(engine)));
        let mut cfg = DecodeConfig::default();
        cfg.enable_user_learning = false;
        let sandbox_session_id = host.create_session(cfg);
        let state = AppState {
            host,
            sandbox_session_id,
            data_dir: locate_data_dir(None),
            user_dir: None,
            security: SecurityPolicy::default(),
            static_index_candidates: build_static_index_candidates(),
        };

        // 1. Malformed JSON returns 400 on both endpoints
        let r_bad_fast = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/key_fast".into(),
                body: b"{bad".to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_bad_fast.status, 400);

        let r_bad_poll = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/poll_refined".into(),
                body: b"{bad".to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_bad_poll.status, 400);

        // 2. Empty poll before typing returns 200 { ready: false, snapshot: null }
        let r_empty_poll = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/poll_refined".into(),
                body: Vec::new(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_empty_poll.status, 200);
        let empty_val: Value = serde_json::from_slice(&r_empty_poll.body).unwrap();
        assert_eq!(empty_val["ready"], Value::Bool(false));
        assert!(empty_val["snapshot"].is_null());

        // 3. Rapid burst via POST /api/key_fast (`jr`) -> Stage-1 "人", neural_pending=true
        let mut last_snap: Option<SessionSnapshot> = None;
        for ch in ['j', 'r'] {
            let r = route_request(
                &state,
                &HttpRequest {
                    method: "POST".into(),
                    path: "/api/key_fast".into(),
                    body: serde_json::to_vec(&KeyAction::Char { ch }).unwrap(),
                    host: None,
                    origin: None,
                    sec_fetch_site: None,
            content_type: None,
            close_after: false,
                },
            );
            assert_eq!(r.status, 200);
            let snap: SessionSnapshot = serde_json::from_slice(&r.body).unwrap();
            assert!(snap.neural_pending);
            last_snap = Some(snap);
        }
        let fast = last_snap.unwrap();
        assert_eq!(fast.candidates[0].text, "人");

        // 4. POST /api/poll_refined delivers Stage-2 "仅"
        let deadline = Instant::now() + Duration::from_secs(3);
        let refined = loop {
            let r = route_request(
                &state,
                &HttpRequest {
                    method: "POST".into(),
                    path: "/api/poll_refined".into(),
                    body: serde_json::to_vec(&json!({ "after_revision": fast.revision })).unwrap(),
                    host: None,
                    origin: None,
                    sec_fetch_site: None,
            content_type: None,
            close_after: false,
                },
            );
            assert_eq!(r.status, 200);
            let v: Value = serde_json::from_slice(&r.body).unwrap();
            if v["ready"] == Value::Bool(true) {
                let s: SessionSnapshot = serde_json::from_value(v["snapshot"].clone()).unwrap();
                break s;
            }
            assert!(Instant::now() < deadline, "timed out polling /api/poll_refined");
            thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(refined.revision, fast.revision);
        assert!(!refined.neural_pending);
        assert_eq!(refined.candidates[0].text, "仅");

        // 5. Space commit immediately after fast preedit commits Stage-2 "仅"
        let _ = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/reset".into(),
                body: br#"{"clear_history":true}"#.to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        for ch in ['j', 'r'] {
            let _ = route_request(
                &state,
                &HttpRequest {
                    method: "POST".into(),
                    path: "/api/key_fast".into(),
                    body: serde_json::to_vec(&KeyAction::Char { ch }).unwrap(),
                    host: None,
                    origin: None,
                    sec_fetch_site: None,
            content_type: None,
            close_after: false,
                },
            );
        }
        let r_commit = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/key_fast".into(),
                body: serde_json::to_vec(&KeyAction::Space).unwrap(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_commit.status, 200);
        let commit_snap: SessionSnapshot = serde_json::from_slice(&r_commit.body).unwrap();
        assert!(!commit_snap.neural_pending);
        assert_eq!(commit_snap.committed.as_deref(), Some("仅"));
    }

    #[test]
    fn demo_defaults_prefer_tgrlm04_and_qwen_bpe_8l_and_cli_overrides_parse() {
        assert_eq!(DEMO_FIVEGRAM_CANDIDATES[0], "tiger-fivegram-trie35m.bin");
        assert_eq!(DEMO_NEURAL_CANDIDATES[0], "tiger-qwen-bpe-8l.tgrnn");

        let parsed = parse_cli_args_from(vec![
            "--fivegram".into(),
            "data/tiger-fivegram-trie35m.bin".into(),
            "--neural=data/tiger-qwen-bpe-8l.tgrnn".into(),
        ])
        .expect("cli args should parse");
        assert_eq!(
            parsed.fivegram_path.as_deref(),
            Some(Path::new("data/tiger-fivegram-trie35m.bin"))
        );
        assert!(!parsed.no_fivegram);
        assert_eq!(
            parsed.neural_path.as_deref(),
            Some(Path::new("data/tiger-qwen-bpe-8l.tgrnn"))
        );
        assert!(!parsed.no_neural);

        let disabled = parse_cli_args_from(vec!["--no-fivegram".into(), "--no-neural".into()])
            .expect("disable flags should parse");
        assert!(disabled.no_fivegram);
        assert!(disabled.fivegram_path.is_none());
        assert!(disabled.no_neural);
        assert!(disabled.neural_path.is_none());
    }

    #[test]
    fn routes_packs_and_habit_forget_endpoints() {
        let state = build_in_memory_test_state();

        // 1. GET /api/packs returns JSON array of PackInfo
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
        let packs: Vec<PackInfo> = serde_json::from_slice(&r_packs.body).unwrap();
        assert!(packs.iter().all(|p| !p.id.is_empty()));

        // 2. POST /api/packs/toggle — malformed JSON and empty id -> 400
        let r_toggle_bad = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/packs/toggle".into(),
                body: b"{bad".to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_toggle_bad.status, 400);

        let r_toggle_empty = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/packs/toggle".into(),
                body: br#"{"id":"  ","enabled":true}"#.to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_toggle_empty.status, 400);

        // 3. POST /api/packs/toggle — unknown pack id -> 400
        let r_toggle_unknown = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/packs/toggle".into(),
                body: br#"{"id":"nonexistent_pack","enabled":true}"#.to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_toggle_unknown.status, 400);
        let unknown_val: Value = serde_json::from_slice(&r_toggle_unknown.body).unwrap();
        assert!(unknown_val["error"]
            .as_str()
            .is_some_and(|s| s.contains("Unknown pack id")));

        // 3b. POST /api/packs/toggle — enable then disable a real discovered pack ("developer")
        let pid = std::process::id();
        let pack_root = std::env::temp_dir().join(format!("tiger-server-pack-test-{pid}"));
        let pack_data_dir = pack_root.join("data");
        let pack_dev_dir = pack_data_dir.join("packs").join("developer");
        let _ = fs::remove_dir_all(&pack_root);
        fs::create_dir_all(&pack_dev_dir).expect("create pack dir");
        fs::write(pack_data_dir.join("tigress.dict.yaml"), "...\n我\t2302420\tt\ttu\n")
            .expect("write dict");
        fs::write(pack_data_dir.join("en_lexicon.tsv"), "rust\tRust\t-7.6\t1\n")
            .expect("write en");
        fs::write(pack_data_dir.join("zh_lm.tsv"), "U\t我\t-4.7\n").expect("write lm");
        fs::write(
            pack_dev_dir.join("manifest.json"),
            r#"{"id":"developer","name":"Developer","version":"1.0.0","description":"Dev terms","en_lexicon":"en_words.tsv"}"#,
        )
        .expect("write manifest.json");
        fs::write(pack_dev_dir.join("en_words.tsv"), "kubectl\tkubectl\t-7.5\t1\n")
            .expect("write pack en");

        let pack_user_dir = locate_user_data_dir(None, &pack_data_dir);
        assert!(
            pack_user_dir.is_some(),
            "writable data_dir should resolve to Some(user_dir) for config persistence"
        );
        let pack_engine = Engine::load_from_dir_with_options(
            &pack_data_dir,
            pack_user_dir.as_deref(),
            ModelSelection::Disabled,
            &[],
            ModelSelection::Disabled,
            &[],
        )
        .expect("load pack engine");
        let pack_host = Arc::new(AsyncEngineHost::new(Arc::new(pack_engine)));
        let pack_sid = pack_host.create_session(DecodeConfig::default());
        let pack_state = AppState {
            host: pack_host,
            sandbox_session_id: pack_sid,
            data_dir: pack_data_dir.clone(),
            user_dir: pack_user_dir.clone(),
            security: SecurityPolicy::default(),
            static_index_candidates: build_static_index_candidates(),
        };

        // Updating session config via POST /api/config must persist & not be clobbered by /api/packs/toggle
        let mut custom_cfg = DecodeConfig::default();
        custom_cfg.page_size = 6;
        let r_custom_cfg = route_request(
            &pack_state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/config".into(),
                body: serde_json::to_vec(&custom_cfg).unwrap(),
                ..Default::default()
            },
        );
        assert_eq!(r_custom_cfg.status, 200);
        assert_eq!(
            pack_state
                .host
                .get_config(pack_sid)
                .unwrap()
                .page_size,
            6
        );

        let r_enable = route_request(
            &pack_state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/packs/toggle".into(),
                body: br#"{"id":"developer","enabled":true}"#.to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_enable.status, 200);
        let enable_val: Value = serde_json::from_slice(&r_enable.body).unwrap();
        assert!(enable_val["packs"].is_array());
        assert_eq!(enable_val["enabled_packs"], json!(["developer"]));
        let persisted = tiger_core::load_persisted_config(pack_user_dir.as_deref().unwrap());
        assert_eq!(persisted.enabled_packs, vec!["developer".to_string()]);
        assert_eq!(
            persisted.page_size, 6,
            "POST /api/packs/toggle must preserve page_size set via POST /api/config"
        );
        assert_eq!(
            pack_state
                .host
                .get_config(pack_sid)
                .unwrap()
                .page_size,
            6
        );

        let r_disable = route_request(
            &pack_state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/packs/toggle".into(),
                body: br#"{"id":"developer","enabled":false}"#.to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_disable.status, 200);
        let disable_val: Value = serde_json::from_slice(&r_disable.body).unwrap();
        assert!(disable_val["packs"].is_array());
        assert_eq!(disable_val["enabled_packs"], json!([]));
        let _ = fs::remove_dir_all(&pack_root);

        // 4. POST /api/habits/forget — malformed JSON and empty query -> 400
        let r_forget_bad = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/habits/forget".into(),
                body: b"{bad".to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_forget_bad.status, 400);

        let r_forget_empty = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/habits/forget".into(),
                body: br#"{"query":"   "}"#.to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_forget_empty.status, 400);

        // 5. Seed a habit via sync/import then forget it via POST /api/habits/forget
        let seed_snap = UserSyncSnapshot {
            version: 2,
            exported_at_secs: 2000,
            cleared_before_epoch: 0,
            habits: vec![tiger_types::UserSyncHabit {
                raw_code: "zh".to_string(),
                context_prev: String::new(),
                surface: "虎".to_string(),
                pos_hits: 2,
                locked_hits: 1,
                neg_hits: 0,
                updated_at: 2000,
                effective_weight: None,
            }],
            bigrams: Vec::new(),
            negative_feedback: Vec::new(),
            personal_entities: Vec::new(),
        };
        let r_seed = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/sync/import".into(),
                body: serde_json::to_vec(&seed_snap).unwrap(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_seed.status, 200);

        let r_forget_ok = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/habits/forget".into(),
                body: r#"{"query":"虎"}"#.as_bytes().to_vec(),
                host: None,
                origin: None,
                sec_fetch_site: None,
            content_type: None,
            close_after: false,
            },
        );
        assert_eq!(r_forget_ok.status, 200);
        let forget_val: Value = serde_json::from_slice(&r_forget_ok.body).unwrap();
        assert!(forget_val["deleted"].as_u64().unwrap() >= 1);
        let summary: UserStoreSummary =
            serde_json::from_value(forget_val["summary"].clone()).unwrap();
        assert_eq!(summary.habit_count, 0);
    }

    #[test]
    fn enforces_loopback_host_csrf_origin_and_no_wildcard_cors() {
        let state = build_in_memory_test_state();

        // Non-loopback Host (DNS rebinding) -> 403
        for bad_host in ["evil.com", "localhost.evil.com:4399", "127.0.0.1.evil.com"] {
            let r = route_request(
                &state,
                &HttpRequest {
                    method: "GET".into(),
                    path: "/api/init".into(),
                    host: Some(bad_host.into()),
                    origin: None,
                    body: Vec::new(),
                    sec_fetch_site: None,
            content_type: None,
            close_after: false,
                },
            );
            assert_eq!(r.status, 403, "expected 403 for Host: {bad_host}");
        }

        // Loopback Host -> 200
        for ok_host in ["localhost", "127.0.0.1:4399", "[::1]:4399"] {
            let r = route_request(
                &state,
                &HttpRequest {
                    method: "GET".into(),
                    path: "/api/init".into(),
                    host: Some(ok_host.into()),
                    origin: None,
                    body: Vec::new(),
                    sec_fetch_site: None,
            content_type: None,
            close_after: false,
                },
            );
            assert_eq!(r.status, 200, "expected 200 for Host: {ok_host}");
        }

        // Cross-origin Origin on POST and sensitive GET reads -> 403
        for (method, path) in [
            ("POST", "/api/reset"),
            ("DELETE", "/api/live_context"),
            ("GET", "/api/sync/export"),
            ("GET", "/api/user_store"),
            ("GET", "/api/init"),
            ("GET", "/api/status"),
        ] {
            for bad_origin in ["https://evil.com", "http://evil.com:4399", "null"] {
                let r = route_request(
                    &state,
                    &HttpRequest {
                        method: method.into(),
                        path: path.into(),
                        host: Some("127.0.0.1:4399".into()),
                        origin: Some(bad_origin.into()),
                        body: Vec::new(),
                        sec_fetch_site: None,
            content_type: None,
            close_after: false,
                    },
                );
                assert_eq!(
                    r.status, 403,
                    "expected 403 for {method} {path} with Origin: {bad_origin}"
                );
            }
        }

        // Loopback Origin -> 200 and echoed verbatim (never `*`)
        let loopback_req = HttpRequest {
            method: "POST".into(),
            path: "/api/reset".into(),
            host: Some("127.0.0.1:4399".into()),
            origin: Some("http://localhost:4399".into()),
            body: br#"{"clear_history":false}"#.to_vec(),
            sec_fetch_site: None,
            content_type: None,
            close_after: false,
        };
        let resp = route_request(&state, &loopback_req);
        assert_eq!(resp.status, 200);
        let mut wire = Vec::new();
        write_http_response(
            &mut wire,
            &resp,
            cors_origin_for_request(&loopback_req, &state.security),
            true,
        )
        .unwrap();
        let wire_str = String::from_utf8(wire).unwrap();
        assert!(!wire_str.contains("Access-Control-Allow-Origin: *"));
        assert!(wire_str.contains("Access-Control-Allow-Origin: http://localhost:4399\r\n"));

        // Same-origin / no Origin header -> no Access-Control-Allow-Origin header at all
        let mut wire_no_origin = Vec::new();
        write_http_response(&mut wire_no_origin, &resp, None, true).unwrap();
        let wire_no_origin_str = String::from_utf8(wire_no_origin).unwrap();
        assert!(!wire_no_origin_str.contains("Access-Control-Allow-Origin:"));

        // P0-1: Non-ASCII Origin (e.g. "虎虎虎") must never panic on UTF-8 boundary slicing -> 403
        assert!(!is_loopback_origin("虎虎虎"));
        assert!(!is_loopback_origin("http://虎虎虎"));
        let r_utf8_origin = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/reset".into(),
                host: Some("127.0.0.1:4399".into()),
                origin: Some("虎虎虎".into()),
                ..Default::default()
            },
        );
        assert_eq!(r_utf8_origin.status, 403);

        // P1-5: Duplicate Origin header -> 400 Bad Request from HTTP parser
        let dup_origin_raw = concat!(
            "POST /api/reset HTTP/1.1\r\n",
            "Host: 127.0.0.1:4399\r\n",
            "Origin: http://127.0.0.1:4399\r\n",
            "Origin: https://evil.com\r\n",
            "Content-Length: 2\r\n\r\n{}"
        );
        let mut dup_reader = BufReader::new(Cursor::new(dup_origin_raw.as_bytes()));
        match parse_http_request(&mut dup_reader) {
            ParseOutcome::BadRequest(400, _, msg) => {
                assert!(msg.contains("Duplicate Origin"));
            }
            _ => panic!("expected 400 Bad Request on duplicate Origin header"),
        }

        // P1-5: Sec-Fetch-Site: cross-site -> 403 on state-mutating and sensitive read endpoints
        for (method, path) in [
            ("POST", "/api/reset"),
            ("DELETE", "/api/live_context"),
            ("PUT", "/api/config"),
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
            assert_eq!(
                r.status, 403,
                "expected 403 for {method} {path} with Sec-Fetch-Site: cross-site"
            );
        }

        // P1-5: Browser form CSRF Content-Types on POST -> 415 Unsupported Media Type
        for bad_ct in [
            "text/plain",
            "text/plain; charset=utf-8",
            "application/x-www-form-urlencoded",
            "multipart/form-data; boundary=----abc",
        ] {
            let r = route_request(
                &state,
                &HttpRequest {
                    method: "POST".into(),
                    path: "/api/reset".into(),
                    host: Some("127.0.0.1:4399".into()),
                    content_type: Some(bad_ct.into()),
                    body: br#"{"clear_history":false}"#.to_vec(),
                    ..Default::default()
                },
            );
            assert_eq!(
                r.status, 415,
                "expected 415 for POST with Content-Type: {bad_ct}"
            );
        }

        // application/json POST succeeds
        let r_json_post = route_request(
            &state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/reset".into(),
                host: Some("127.0.0.1:4399".into()),
                content_type: Some("application/json; charset=utf-8".into()),
                body: br#"{"clear_history":false}"#.to_vec(),
                ..Default::default()
            },
        );
        assert_eq!(r_json_post.status, 200);

        // P1-5: Explicit non-loopback --host & --allow-origin allow configured hosts/origins
        let mut lan_state = build_in_memory_test_state();
        lan_state.security = SecurityPolicy::from_config(
            "192.168.1.50",
            &["https://p0ny.getbb.app".to_string()],
        );
        let r_lan = route_request(
            &lan_state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/reset".into(),
                host: Some("192.168.1.50:4399".into()),
                origin: Some("http://192.168.1.50:4399".into()),
                content_type: Some("application/json".into()),
                body: br#"{"clear_history":false}"#.to_vec(),
                ..Default::default()
            },
        );
        assert_eq!(r_lan.status, 200);

        let r_proxy = route_request(
            &lan_state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/reset".into(),
                host: Some("p0ny.getbb.app".into()),
                origin: Some("https://p0ny.getbb.app".into()),
                content_type: Some("application/json".into()),
                body: br#"{"clear_history":false}"#.to_vec(),
                ..Default::default()
            },
        );
        assert_eq!(r_proxy.status, 200);
        assert_eq!(
            cors_origin_for_request(
                &HttpRequest {
                    origin: Some("https://p0ny.getbb.app".into()),
                    ..Default::default()
                },
                &lan_state.security
            ),
            Some("https://p0ny.getbb.app")
        );

        let r_unlisted = route_request(
            &lan_state,
            &HttpRequest {
                method: "POST".into(),
                path: "/api/reset".into(),
                host: Some("192.168.1.50:4399".into()),
                origin: Some("https://evil.com".into()),
                ..Default::default()
            },
        );
        assert_eq!(format_bind_addr("::1", 4399), "[::1]:4399");
        assert_eq!(format_bind_addr("[::1]", 4399), "[::1]:4399");
        assert_eq!(format_bind_addr("127.0.0.1", 4399), "127.0.0.1:4399");

        assert_eq!(r_unlisted.status, 403);
    }
}
